"""
DVMP detector: dual-branch graph-level OOD scoring.

  Semantic branch (s_sem):
      prototype distance in LDM-refined / GVAE latent (and optional clf emb)
  Perturbation branch (s_rsp):
      class-conditional Mahalanobis on 4 head-only VMP response stats
      (JS prob, logit dispersion, representation deviation, prediction flip)
  Fusion:
      S_ood = λ · s̃_sem + (1-λ) · s̃_rsp

Legacy S1/S2/S3 candidates are retained for auto_select / ablations.
"""

from __future__ import annotations

import torch
from torch_geometric.loader import DataLoader

from .latent_scoring import (
    augmentation_consistency_score,
    calibrate_vmp_score,
    classifier_embedding_vmp,
    encode_graph_latent,
    head_response_raw,
    perturbation_uncertainty_score,
)
from .prototype import PrototypeBank
from .vmp import response_mahalanobis


class DVMP:
    FUSION_PRESETS = {
        "s2_heavy": (0.05, 0.85, 0.10),
        "balanced": (0.15, 0.55, 0.30),
        "s2_only": (0.0, 1.0, 0.0),
        "vmp_proto": (0.40, 0.60, 0.0),
    }

    def __init__(
        self,
        gvae,
        ldm,
        device: torch.device,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        classifier=None,
        num_prototypes: int = 10,
        num_classes: int = 2,
        prototype_mode: str = "kmeans",
        vmp_samples: int = 10,
        vmp_std: float = 0.005,
        vmp_seed: int | None = None,
        aug_noise_scale: float = 0.15,
        prototype_metric: str = "cosine",
        alpha: float = 0.05,
        beta: float = 0.85,
        gamma: float = 0.10,
        dual_prototype: bool = True,
        dual_proto_weight: float = 0.35,
        calibrate_vmp: bool = True,
        use_classifier_vmp: bool = True,
        vmp_proto_weight: float = 0.35,
        auto_select: bool = False,
        score_type: str = "dual",
        invert_score: bool = False,
        lambda_ood: float = 0.5,
        use_ldm_semantic_bank: bool = True,
        rsp_eps: float = 1e-6,
    ):
        self.gvae = gvae
        self.ldm = ldm
        self.classifier = classifier
        self.device = device
        self.vmp_samples = vmp_samples
        self.vmp_std = vmp_std
        self.vmp_seed = vmp_seed
        self.aug_noise_scale = aug_noise_scale
        self.prototype_metric = prototype_metric
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.prototype_mode = prototype_mode
        self.num_classes = num_classes
        self.dual_prototype = dual_prototype and classifier is not None
        self.dual_proto_weight = dual_proto_weight
        self.calibrate_vmp = calibrate_vmp
        self.use_classifier_vmp = use_classifier_vmp and classifier is not None
        self.vmp_proto_weight = vmp_proto_weight
        self.auto_select = auto_select
        self.score_type = score_type
        self.invert_score = invert_score
        self.lambda_ood = float(lambda_ood)
        self.use_ldm_semantic_bank = use_ldm_semantic_bank
        self.rsp_eps = rsp_eps
        self.id_vmp_mean: float | None = None
        self.id_vmp_std: float | None = None
        # Dual-branch standardization (fit on ID train)
        self.sem_mean: float | None = None
        self.sem_std: float | None = None
        self.rsp_mean: float | None = None
        self.rsp_std: float | None = None
        self.raw_rsp_mean: torch.Tensor | None = None
        self.raw_rsp_std: torch.Tensor | None = None
        self.class_rsp_mu: dict[int, torch.Tensor] = {}
        self.class_rsp_var: dict[int, torch.Tensor] = {}
        self.latent_prototypes = PrototypeBank(num_prototypes, latent_dim, device)
        self.emb_prototypes = (
            PrototypeBank(num_prototypes, hidden_dim, device) if self.dual_prototype else None
        )

    def fit_prototypes(self, train_loader: DataLoader):
        self.latent_prototypes.build_from_gvae(
            self.gvae, train_loader, self.device,
            mode=self.prototype_mode, num_classes=self.num_classes,
            ldm=self.ldm if self.use_ldm_semantic_bank else None,
            aug_noise_scale=self.aug_noise_scale,
        )
        if self.emb_prototypes is not None:
            self.emb_prototypes.build_from_classifier(
                self.classifier, train_loader, self.device,
                mode=self.prototype_mode, num_classes=self.num_classes,
            )
        if self.calibrate_vmp:
            self._calibrate_vmp_on_id(train_loader)
        if self.classifier is not None:
            self._fit_response_stats(train_loader)
            self._fit_branch_standardization(train_loader)

    @torch.no_grad()
    def _calibrate_vmp_on_id(self, id_loader: DataLoader):
        """Fit VMP statistics on ID train — OOD graphs deviate more (larger bias)."""
        raw_scores = []
        for batch_idx, batch in enumerate(id_loader):
            batch = batch.to(self.device)
            seed = None if self.vmp_seed is None else int(self.vmp_seed) + batch_idx * 1000
            raw_scores.append(
                perturbation_uncertainty_score(
                    self.gvae, batch, self.vmp_samples, self.vmp_std, seed=seed,
                ).cpu()
            )
        s1 = torch.cat(raw_scores)
        self.id_vmp_mean = float(s1.mean())
        self.id_vmp_std = float(s1.std()) + 1e-6

    @torch.no_grad()
    def _fit_response_stats(self, id_loader: DataLoader):
        """Fit class-wise mean/var of standardized head-VMP response vectors."""
        raw_list, label_list = [], []
        for batch_idx, batch in enumerate(id_loader):
            batch = batch.to(self.device)
            seed = None if self.vmp_seed is None else int(self.vmp_seed) + batch_idx * 1000
            raw = head_response_raw(
                self.classifier, batch, self.vmp_samples, self.vmp_std, seed=seed,
            )
            raw_list.append(raw.cpu())
            y = batch.y
            if y is None:
                label_list.append(torch.zeros(raw.size(0), dtype=torch.long))
            else:
                if y.dim() > 1:
                    y = y.argmax(dim=-1) if y.size(-1) > 1 else y.view(-1)
                label_list.append(y.cpu().view(-1).long())
        raw_all = torch.cat(raw_list, dim=0)
        labels = torch.cat(label_list, dim=0)
        self.raw_rsp_mean = raw_all.mean(dim=0)
        self.raw_rsp_std = raw_all.std(dim=0).clamp_min(1e-6)
        r_std = (raw_all - self.raw_rsp_mean) / (self.raw_rsp_std + 1e-6)

        self.class_rsp_mu = {}
        self.class_rsp_var = {}
        for c in labels.unique().tolist():
            mask = labels == int(c)
            if mask.sum() < 2:
                continue
            rc = r_std[mask]
            self.class_rsp_mu[int(c)] = rc.mean(dim=0)
            self.class_rsp_var[int(c)] = rc.var(dim=0).clamp_min(1e-6)
        # Global fallback
        self.class_rsp_mu[-1] = r_std.mean(dim=0)
        self.class_rsp_var[-1] = r_std.var(dim=0).clamp_min(1e-6)

    @torch.no_grad()
    def _fit_branch_standardization(self, id_loader: DataLoader):
        """Standardize semantic / response branch scores on ID train."""
        sem_scores, rsp_scores = [], []
        for batch_idx, batch in enumerate(id_loader):
            batch = batch.to(self.device)
            out = self.score_batch(batch, batch_idx=batch_idx, fit_mode=True)
            sem_scores.append(out["s_sem"].cpu())
            if out.get("s_rsp") is not None:
                rsp_scores.append(out["s_rsp"].cpu())
        sem = torch.cat(sem_scores)
        self.sem_mean = float(sem.mean())
        self.sem_std = float(sem.std()) + 1e-6
        if rsp_scores:
            rsp = torch.cat(rsp_scores)
            self.rsp_mean = float(rsp.mean())
            self.rsp_std = float(rsp.std()) + 1e-6

    @staticmethod
    def _normalize(scores: torch.Tensor) -> torch.Tensor:
        lo, hi = scores.min(), scores.max()
        if (hi - lo).abs() < 1e-8:
            return torch.zeros_like(scores)
        return (scores - lo) / (hi - lo)

    def fuse_scores(self, s1, s2, s3, alpha=None, beta=None, gamma=None) -> torch.Tensor:
        a = self.alpha if alpha is None else alpha
        b = self.beta if beta is None else beta
        g = self.gamma if gamma is None else gamma
        s1, s2, s3 = self._normalize(s1), self._normalize(s2), self._normalize(s3)
        return a * s1 + b * s2 + g * s3

    def fuse_vmp_proto(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        w = self.vmp_proto_weight
        return (1 - w) * self._normalize(s1) + w * self._normalize(s2)

    def fuse_dual(self, s_sem: torch.Tensor, s_rsp: torch.Tensor) -> torch.Tensor:
        """λ · s̃_sem + (1-λ) · s̃_rsp with ID-train z-score when available."""
        if self.sem_mean is not None:
            s_sem = (s_sem - self.sem_mean) / (self.sem_std + 1e-6)
        else:
            s_sem = self._normalize(s_sem)
        if self.rsp_mean is not None:
            s_rsp = (s_rsp - self.rsp_mean) / (self.rsp_std + 1e-6)
        else:
            s_rsp = self._normalize(s_rsp)
        lam = self.lambda_ood
        return lam * s_sem + (1.0 - lam) * s_rsp

    @torch.no_grad()
    def _compute_s2(self, data, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        s2_z = self.latent_prototypes.distance_score(z, self.prototype_metric)
        s2_emb = None
        s2_dual = None
        if self.emb_prototypes is not None:
            emb = self.classifier.encode_graph(data.x, data.edge_index, data.batch)
            s2_emb = self.emb_prototypes.distance_score(emb, self.prototype_metric)
            w = self.dual_proto_weight
            s2_dual = (1 - w) * s2_z + w * s2_emb
        return s2_z, s2_emb, s2_dual

    @torch.no_grad()
    def _response_score(self, data, batch_idx: int = 0) -> torch.Tensor | None:
        if self.classifier is None or self.raw_rsp_mean is None:
            return None
        seed = None if self.vmp_seed is None else int(self.vmp_seed) + batch_idx * 1000
        raw = head_response_raw(
            self.classifier, data, self.vmp_samples, self.vmp_std, seed=seed,
        )
        r = (raw - self.raw_rsp_mean.to(raw.device)) / (
            self.raw_rsp_std.to(raw.device) + 1e-6
        )
        # Condition on base predicted class
        logits0 = self.classifier(data)
        pred = logits0.argmax(dim=-1)
        scores = []
        for i in range(r.size(0)):
            c = int(pred[i].item())
            mu = self.class_rsp_mu.get(c, self.class_rsp_mu[-1]).to(r.device)
            var = self.class_rsp_var.get(c, self.class_rsp_var[-1]).to(r.device)
            scores.append(response_mahalanobis(r[i : i + 1], mu, var, eps=self.rsp_eps))
        return torch.cat(scores, dim=0)

    @torch.no_grad()
    def score_batch(self, data, batch_idx: int = 0, fit_mode: bool = False) -> dict[str, torch.Tensor]:
        self.gvae.eval()
        self.ldm.eval()
        if self.classifier is not None:
            self.classifier.eval()
        data = data.to(self.device)

        z = encode_graph_latent(self.gvae, data, use_mu=True)
        vmp_seed = None if self.vmp_seed is None else int(self.vmp_seed) + batch_idx * 1000
        s1_raw = perturbation_uncertainty_score(
            self.gvae, data, self.vmp_samples, self.vmp_std, seed=vmp_seed,
        )
        if self.calibrate_vmp and self.id_vmp_mean is not None:
            s1 = calibrate_vmp_score(s1_raw, self.id_vmp_mean, self.id_vmp_std)
        else:
            s1 = s1_raw

        s1_cls = None
        if self.use_classifier_vmp:
            s1_cls = classifier_embedding_vmp(
                self.classifier, data, self.vmp_samples, self.vmp_std, seed=vmp_seed,
            )

        s2_z, s2_emb, s2_dual = self._compute_s2(data, z)
        s_sem = s2_dual if s2_dual is not None else s2_z
        s3 = augmentation_consistency_score(self.gvae, self.ldm, data, self.aug_noise_scale)

        s_rsp = None
        if not fit_mode or self.raw_rsp_mean is not None:
            s_rsp = self._response_score(data, batch_idx=batch_idx)
        elif self.classifier is not None and self.raw_rsp_mean is None:
            # During response-stat fitting we only need raw; skip Mahalanobis here
            pass

        return {
            "s1": s1,
            "s1_raw": s1_raw,
            "s1_cls": s1_cls,
            "s2": s2_z,
            "s2_z": s2_z,
            "s2_dual": s2_dual,
            "s2_emb": s2_emb,
            "s3": s3,
            "s_sem": s_sem,
            "s_rsp": s_rsp,
            "z": z,
        }

    def collect_all_scores(self, loader: DataLoader) -> dict[str, torch.Tensor]:
        buckets = {"s1": [], "s2": [], "s2_z": [], "s3": [], "s_sem": []}
        s1_raw_list, s1_cls_list = [], []
        s2_emb_list, s2_dual_list = [], []
        s_rsp_list = []
        labels = []
        for batch_idx, batch in enumerate(loader):
            batch = batch.to(self.device)
            out = self.score_batch(batch, batch_idx=batch_idx)
            for k in ("s1", "s2", "s2_z", "s3", "s_sem"):
                buckets[k].append(out[k].cpu())
            s1_raw_list.append(out["s1_raw"].cpu())
            if out["s1_cls"] is not None:
                s1_cls_list.append(out["s1_cls"].cpu())
            if out["s2_emb"] is not None:
                s2_emb_list.append(out["s2_emb"].cpu())
            if out["s2_dual"] is not None:
                s2_dual_list.append(out["s2_dual"].cpu())
            if out["s_rsp"] is not None:
                s_rsp_list.append(out["s_rsp"].cpu())
            if hasattr(batch, "is_ood"):
                labels.append(batch.is_ood.cpu().view(-1))

        s1 = torch.cat(buckets["s1"])
        s2 = torch.cat(buckets["s2"])
        s2_z = torch.cat(buckets["s2_z"])
        s3 = torch.cat(buckets["s3"])
        s_sem = torch.cat(buckets["s_sem"])
        s1_raw = torch.cat(s1_raw_list)
        s1_cls = torch.cat(s1_cls_list) if s1_cls_list else None
        s2_emb = torch.cat(s2_emb_list) if s2_emb_list else None
        s2_dual = torch.cat(s2_dual_list) if s2_dual_list else None
        s_rsp = torch.cat(s_rsp_list) if s_rsp_list else None
        s2_fuse = s2_dual if s2_dual is not None else s2

        vmp_proto = self.fuse_vmp_proto(s1, s2)
        candidates = {
            "fused": self.fuse_scores(s1, s2_fuse, s3),
            "vmp_proto": vmp_proto,
            "s2": s2,
            "s2_z": s2_z,
            "s_sem": s_sem,
            "max_s2_s3": torch.max(self._normalize(s2_fuse), self._normalize(s3)),
            "max_vmp_proto": torch.max(self._normalize(s1), self._normalize(s2)),
        }
        if s_rsp is not None:
            candidates["s_rsp"] = s_rsp
            candidates["dual"] = self.fuse_dual(s_sem, s_rsp)
        if s1_cls is not None:
            candidates["s1_cls"] = s1_cls
            candidates["vmp_proto_cls"] = self.fuse_vmp_proto(s1_cls, s2)
        if s2_emb is not None:
            candidates["s2_emb"] = s2_emb
        if s2_dual is not None:
            candidates["s2_dual"] = s2_dual

        for name, (a, b, g) in self.FUSION_PRESETS.items():
            if name != "s2_only":
                candidates[f"fused_{name}"] = self.fuse_scores(s1, s2_fuse, s3, a, b, g)

        chosen = self.score_type if self.score_type in candidates else (
            "dual" if "dual" in candidates else "s2"
        )
        if self.auto_select and labels:
            from src.eval.metrics import compute_auc
            y = torch.cat(labels).numpy().astype(int)
            best_auc, chosen = -1.0, chosen
            for name, sc in candidates.items():
                auc = compute_auc(sc.numpy(), y)
                if auc > best_auc:
                    best_auc, chosen = auc, name

        result = {
            "s1": s1, "s1_raw": s1_raw, "s2": s2, "s2_z": s2_z, "s3": s3,
            "s_sem": s_sem,
            "fused": candidates["fused"],
            "vmp_proto": vmp_proto,
            "final": candidates[chosen],
            "chosen": chosen,
            "labels": torch.cat(labels) if labels else torch.tensor([]),
        }
        if self.invert_score and not self.auto_select:
            result["final"] = -self._normalize(result["final"])
        if s_rsp is not None:
            result["s_rsp"] = s_rsp
            result["dual"] = candidates["dual"]
        if s1_cls is not None:
            result["s1_cls"] = s1_cls
        if s2_emb is not None:
            result["s2_emb"] = s2_emb
        if s2_dual is not None:
            result["s2_dual"] = s2_dual
        result["proto"] = result["s2"]
        result["vmp"] = result["s1"]
        return result

    def evaluate_loader(self, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor, str]:
        all_scores = self.collect_all_scores(loader)
        return all_scores["final"], all_scores["labels"], all_scores["chosen"]

# Backward-compatible alias
DVMPDetector = DVMP
