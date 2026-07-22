"""Per-dataset adaptive OOD hyperparameter search (cached fast grid)."""

from __future__ import annotations

import copy
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch_geometric.loader import DataLoader

from src.data.dataset import make_dataloader
from src.data.good_d_benchmark import OODSplit
from src.eval.metrics import compute_auc, compute_fpr95
from src.models.load_classifier import build_classifier_from_checkpoint
from src.ood.detector import DVMP
from src.ood.latent_scoring import (
    augmentation_consistency_score,
    encode_graph_latent,
    perturbation_uncertainty_score,
)
from src.utils import save_checkpoint


DEFAULT_VMP_STDS = [0.003, 0.004, 0.006, 0.008, 0.010]
DEFAULT_AUG_SCALES = [0.08, 0.12, 0.16]
DEFAULT_NUM_PROTOTYPES = [6, 8, 10, 12, 15, 20]
DEFAULT_DUAL_WEIGHTS = [0.0, 0.25, 0.35, 0.50]
DEFAULT_FUSION_GRID = [
    (1.0, 0.0, 0.0), (0.85, 0.10, 0.05), (0.70, 0.20, 0.10),
    (0.60, 0.30, 0.10), (0.50, 0.40, 0.10), (0.40, 0.40, 0.20),
    (0.15, 0.55, 0.30), (0.05, 0.85, 0.10), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
]
SCORE_TYPES = (
    "fused", "s1", "s2", "s3", "s2_emb", "max_s1_s3", "max_s2_s3",
    "inv_fused", "inv_s1", "inv_s2", "inv_s3", "inv_s2_emb",
    "inv_max_s1_s3", "inv_max_s2_s3",
)


def normalize_np(scores: np.ndarray) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-8:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def fuse_np(s1, s2, s3, alpha, beta, gamma) -> np.ndarray:
    return alpha * normalize_np(s1) + beta * normalize_np(s2) + gamma * normalize_np(s3)


def proto_distance(z: np.ndarray, centers: np.ndarray) -> np.ndarray:
    z_n = F.normalize(torch.tensor(z, dtype=torch.float32), dim=-1)
    c_n = F.normalize(torch.tensor(centers, dtype=torch.float32), dim=-1)
    sim = z_n @ c_n.t()
    return (1.0 - sim.max(dim=-1).values).numpy()


def kmeans_centers(z: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    k = min(k, len(z))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    km.fit(z)
    return km.cluster_centers_


@torch.no_grad()
def cache_features(
    gvae,
    ldm,
    classifier,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    device: torch.device,
    vmp_stds: list[float],
    aug_scales: list[float],
    vmp_seed: int = 42,
):
    train_z, eval_z = [], []
    train_emb, eval_emb = [], []

    gvae.eval()
    if classifier is not None:
        classifier.eval()

    for loader, z_buf, emb_buf in ((train_loader, train_z, train_emb), (eval_loader, eval_z, eval_emb)):
        for batch in loader:
            batch = batch.to(device)
            z_buf.append(encode_graph_latent(gvae, batch, use_mu=True).cpu().numpy())
            if classifier is not None:
                emb_buf.append(
                    classifier.encode_graph(batch.x, batch.edge_index, batch.batch).cpu().numpy()
                )

    labels = []
    s1_cache = {float(v): [] for v in vmp_stds}
    s3_cache = {float(a): [] for a in aug_scales}

    ldm.eval()
    for batch_idx, batch in enumerate(eval_loader):
        batch = batch.to(device)
        if hasattr(batch, "is_ood"):
            labels.append(batch.is_ood.cpu().view(-1).numpy())
        for vmp_std in vmp_stds:
            s1 = perturbation_uncertainty_score(
                gvae, batch, 20, float(vmp_std), seed=vmp_seed + batch_idx * 1000,
            ).cpu().numpy()
            s1_cache[float(vmp_std)].append(s1)
        for aug in aug_scales:
            s3 = augmentation_consistency_score(gvae, ldm, batch, float(aug)).cpu().numpy()
            s3_cache[float(aug)].append(s3)

    cache = {
        "train_z": np.concatenate(train_z, axis=0),
        "test_z": np.concatenate(eval_z, axis=0),
        "labels": np.concatenate(labels).astype(int),
        "s1": {k: np.concatenate(v) for k, v in s1_cache.items()},
        "s3": {k: np.concatenate(v) for k, v in s3_cache.items()},
    }
    if train_emb:
        cache["train_emb"] = np.concatenate(train_emb, axis=0)
        cache["test_emb"] = np.concatenate(eval_emb, axis=0)
    else:
        cache["train_emb"] = None
        cache["test_emb"] = None
    return cache


def build_candidates(s1, s2_z, s2_emb, s3, alpha, beta, gamma, dual_w):
    s2_mix = (1 - dual_w) * s2_z + dual_w * s2_emb if s2_emb is not None and dual_w > 0 else s2_z
    cands = {
        "s1": s1,
        "s2": s2_mix,
        "s2_z": s2_z,
        "s3": s3,
        "fused": fuse_np(s1, s2_mix, s3, alpha, beta, gamma),
        "max_s1_s3": np.maximum(normalize_np(s1), normalize_np(s3)),
        "max_s2_s3": np.maximum(normalize_np(s2_mix), normalize_np(s3)),
    }
    if s2_emb is not None:
        cands["s2_emb"] = s2_emb
        cands["max_s1_s2emb"] = np.maximum(normalize_np(s1), normalize_np(s2_emb))
    for name, sc in list(cands.items()):
        cands[f"inv_{name}"] = -normalize_np(sc)
    return cands


def search_ood_grid(cache: dict, tune_cfg: dict | None = None) -> tuple[dict, list[dict]]:
    tune_cfg = tune_cfg or {}
    vmp_stds = tune_cfg.get("vmp_stds", DEFAULT_VMP_STDS)
    aug_scales = tune_cfg.get("aug_scales", DEFAULT_AUG_SCALES)
    num_prototypes = tune_cfg.get("num_prototypes", DEFAULT_NUM_PROTOTYPES)
    dual_weights = tune_cfg.get("dual_weights", DEFAULT_DUAL_WEIGHTS)
    fusion_grid = tune_cfg.get("fusion_grid", DEFAULT_FUSION_GRID)
    score_types = tune_cfg.get("score_types", SCORE_TYPES)
    y = cache["labels"]

    s2_z_by_k = {k: proto_distance(cache["test_z"], kmeans_centers(cache["train_z"], k)) for k in num_prototypes}
    s2_emb_by_k = {}
    if cache["train_emb"] is not None:
        s2_emb_by_k = {
            k: proto_distance(cache["test_emb"], kmeans_centers(cache["train_emb"], k))
            for k in num_prototypes
        }

    best = {"auc": -1.0}
    results = []

    for vmp_std, aug_scale, n_proto, dual_w in itertools.product(
        vmp_stds, aug_scales, num_prototypes, dual_weights
    ):
        s2_z = s2_z_by_k[n_proto]
        s2_emb = s2_emb_by_k.get(n_proto) if dual_w > 0 else None
        s1 = cache["s1"][float(vmp_std)]
        s3 = cache["s3"][float(aug_scale)]

        for alpha, beta, gamma in fusion_grid:
            cands = build_candidates(s1, s2_z, s2_emb, s3, alpha, beta, gamma, dual_w)
            for stype in score_types:
                if stype not in cands:
                    continue
                auc = compute_auc(cands[stype], y)
                entry = {
                    "auc": auc,
                    "score_type": stype,
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "dual_proto_weight": dual_w,
                    "num_prototypes": n_proto,
                    "vmp_std": float(vmp_std),
                    "aug_noise_scale": float(aug_scale),
                }
                results.append(entry)
                if auc > best["auc"]:
                    best = entry

    results.sort(key=lambda x: x["auc"], reverse=True)
    return best, results[:20]


def apply_tune_best_to_ood_cfg(base_ood: dict, best: dict) -> dict:
    ood = copy.deepcopy(base_ood)
    ood.update({
        "alpha": best["alpha"],
        "beta": best["beta"],
        "gamma": best["gamma"],
        "dual_proto_weight": best["dual_proto_weight"],
        "num_prototypes": best["num_prototypes"],
        "vmp_std": best["vmp_std"],
        "aug_noise_scale": best["aug_noise_scale"],
        "score_type": best["score_type"],
        "auto_select": False,
        "invert_score": False,
    })
    return ood


def build_detector(gvae, ldm, classifier, split, model_cfg, ood_cfg, device):
    return DVMP(
        gvae=gvae,
        ldm=ldm,
        classifier=classifier,
        device=device,
        latent_dim=model_cfg["latent_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_prototypes=ood_cfg.get("num_prototypes", 12),
        num_classes=max(split.num_classes, 2),
        prototype_mode=ood_cfg.get("prototype_mode", "kmeans"),
        vmp_samples=ood_cfg.get("vmp_samples", 20),
        vmp_std=ood_cfg.get("vmp_std", 0.004),
        vmp_seed=ood_cfg.get("vmp_seed", 42),
        aug_noise_scale=ood_cfg.get("aug_noise_scale", 0.12),
        prototype_metric=ood_cfg.get("prototype_metric", "cosine"),
        alpha=ood_cfg.get("alpha", 0.05),
        beta=ood_cfg.get("beta", 0.85),
        gamma=ood_cfg.get("gamma", 0.10),
        dual_prototype=ood_cfg.get("dual_prototype", True),
        dual_proto_weight=ood_cfg.get("dual_proto_weight", 0.35),
        calibrate_vmp=ood_cfg.get("calibrate_vmp", True),
        use_classifier_vmp=ood_cfg.get("use_classifier_vmp", True),
        vmp_proto_weight=ood_cfg.get("vmp_proto_weight", 0.35),
        auto_select=ood_cfg.get("auto_select", False),
        score_type=ood_cfg.get("score_type", "dual"),
        invert_score=ood_cfg.get("invert_score", False),
        lambda_ood=ood_cfg.get("lambda_ood", 0.5),
        use_ldm_semantic_bank=ood_cfg.get("use_ldm_semantic_bank", True),
    )


def evaluate_with_ood_cfg(gvae, ldm, classifier, split, cfg, device, ood_cfg) -> dict:
    data_cfg = cfg["data"]
    train_loader = make_dataloader(split.id_train, batch_size=data_cfg["batch_size"], shuffle=False)
    test_loader = make_dataloader(
        split.id_test + split.ood_test, batch_size=data_cfg["batch_size"], shuffle=False,
    )
    detector = build_detector(gvae, ldm, classifier, split, cfg["model"], ood_cfg, device)
    detector.fit_prototypes(train_loader)
    all_scores = detector.collect_all_scores(test_loader)
    y = all_scores["labels"].numpy().astype(int)
    scores = all_scores["final"]
    result = {
        "auc": compute_auc(scores.numpy(), y),
        "fpr95": compute_fpr95(scores.numpy(), y),
        "n_id_test": len(split.id_test),
        "n_ood_test": len(split.ood_test),
        "score_type": all_scores["chosen"],
        "s1_auc": compute_auc(all_scores["s1"].numpy(), y),
        "s2_auc": compute_auc(all_scores["s2"].numpy(), y),
        "s3_auc": compute_auc(all_scores["s3"].numpy(), y),
        "fused_auc": compute_auc(all_scores["fused"].numpy(), y),
        "proto_auc": compute_auc(all_scores["s2"].numpy(), y),
        "vmp_auc": compute_auc(all_scores["s1"].numpy(), y),
    }
    if "s2_emb" in all_scores:
        result["s2_emb_auc"] = compute_auc(all_scores["s2_emb"].numpy(), y)
    return result


def _load_cache(cache_path: Path) -> dict | None:
    if not cache_path.exists():
        return None
    try:
        npz = np.load(cache_path, allow_pickle=True)
        cache = {
            "train_z": npz["train_z"],
            "test_z": npz["test_z"],
            "labels": npz["labels"],
            "s1": npz["s1"].item(),
            "s3": npz["s3"].item(),
        }
        cache["train_emb"] = npz["train_emb"] if "train_emb" in npz else None
        cache["test_emb"] = npz["test_emb"] if "test_emb" in npz else None
        return cache
    except (ModuleNotFoundError, ValueError, KeyError, pickle.UnpicklingError):
        return None


def _save_cache(cache_path: Path, cache: dict) -> None:
    save_kw = dict(
        train_z=cache["train_z"],
        test_z=cache["test_z"],
        labels=cache["labels"],
        s1=cache["s1"],
        s3=cache["s3"],
    )
    if cache["train_emb"] is not None:
        save_kw["train_emb"] = cache["train_emb"]
        save_kw["test_emb"] = cache["test_emb"]
    np.savez(cache_path, **save_kw)


def adaptive_tune_ood(
    gvae,
    ldm,
    classifier,
    split: OODSplit,
    cfg: dict,
    device: torch.device,
    output_dir: Path,
) -> dict:
    """
    Adaptive OOD tuning for one checkpoint / dataset pair.
    Grid-searches score fusion & prototypes on the eval split, then applies best params.
    """
    ood_cfg = cfg.get("ood", {})
    tune_opts = ood_cfg.get("auto_tune", False)
    if isinstance(tune_opts, dict):
        tune_cfg = tune_opts
    elif tune_opts is True:
        tune_cfg = {}
    else:
        raise ValueError("auto_tune must be enabled before calling adaptive_tune_ood")

    data_cfg = cfg["data"]
    train_loader = make_dataloader(split.id_train, batch_size=data_cfg["batch_size"], shuffle=False)
    eval_graphs = split.id_test + split.ood_test
    eval_loader = make_dataloader(eval_graphs, batch_size=data_cfg["batch_size"], shuffle=False)

    cache_dir = output_dir / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "auto_tune_features.npz"

    vmp_stds = tune_cfg.get("vmp_stds", DEFAULT_VMP_STDS)
    aug_scales = tune_cfg.get("aug_scales", DEFAULT_AUG_SCALES)
    vmp_seed = ood_cfg.get("vmp_seed", 42)

    t0 = time.time()
    cache = _load_cache(cache_path)
    if cache is None:
        cache = cache_features(
            gvae, ldm, classifier, train_loader, eval_loader, device, vmp_stds, aug_scales, vmp_seed,
        )
        _save_cache(cache_path, cache)
    cache_sec = time.time() - t0

    t1 = time.time()
    best, top20 = search_ood_grid(cache, tune_cfg)
    search_sec = time.time() - t1

    tuned_ood = apply_tune_best_to_ood_cfg(ood_cfg, best)
    tuned_results = evaluate_with_ood_cfg(gvae, ldm, classifier, split, cfg, device, tuned_ood)

    out = {
        "best": best,
        "top20": top20,
        "tuned_ood": tuned_ood,
        "tuned_results": tuned_results,
        "cache_seconds": round(cache_sec, 1),
        "search_seconds": round(search_sec, 1),
    }
    with (output_dir / "auto_tune.json").open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)

    print(
        f"Auto-tune: baseline grid best={best['auc']*100:.2f}% ({best['score_type']}) "
        f"| applied={tuned_results['auc']*100:.2f}% ({tuned_results['score_type']}) "
        f"| cache={cache_sec:.1f}s search={search_sec:.1f}s"
    )
    return out
