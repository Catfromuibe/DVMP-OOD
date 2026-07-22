"""OOD detector evaluation (shared by final eval and classifier mid-training checks)."""

from __future__ import annotations

import torch

from src.data.dataset import make_dataloader
from src.data.good_d_benchmark import OODSplit
from src.eval.metrics import compute_auc, compute_fpr95
from src.ood.detector import DVMP


def build_test_loader(split: OODSplit, batch_size: int, num_workers: int = 0):
    return make_dataloader(split.id_test + split.ood_test, batch_size, shuffle=False, num_workers=num_workers)


S2_AUC_KEYS = ("s2", "s2_z", "s2_emb", "s2_dual")


def append_s2_aucs(results: dict, all_scores: dict, y) -> dict[str, float]:
    """Compute AUC for every S2-related score (GVAE z / clf emb / dual)."""
    s2_aucs: dict[str, float] = {}
    for key in S2_AUC_KEYS:
        if key not in all_scores:
            continue
        tensor = all_scores[key]
        if tensor is None:
            continue
        field = "s2_auc" if key == "s2" else f"{key}_auc"
        auc = compute_auc(tensor.numpy(), y)
        s2_aucs[field] = auc
        results[field] = auc
    return s2_aucs


def format_s2_auc_line(s2_aucs: dict[str, float]) -> str:
    order = ("s2_auc", "s2_z_auc", "s2_emb_auc", "s2_dual_auc")
    parts = [f"{k}={s2_aucs[k]:.4f}" for k in order if k in s2_aucs]
    return ", ".join(parts)


def evaluate_ood_detector(
    gvae,
    ldm,
    classifier,
    split: OODSplit,
    cfg: dict,
    device: torch.device,
    *,
    auto_select: bool | None = None,
) -> dict:
    """Run DVMP on ID test + OOD test and return metric dict."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    ood_cfg = cfg["ood"]

    train_loader = make_dataloader(
        split.id_train,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
    )
    test_loader = build_test_loader(
        split, data_cfg["batch_size"], data_cfg.get("num_workers", 0),
    )

    if auto_select is None:
        auto_select = ood_cfg.get("auto_select", False)

    detector = DVMP(
        gvae=gvae,
        ldm=ldm,
        classifier=classifier,
        device=device,
        latent_dim=model_cfg["latent_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_prototypes=ood_cfg.get("num_prototypes", 10),
        num_classes=max(split.num_classes, 2),
        prototype_mode=ood_cfg.get("prototype_mode", "kmeans"),
        vmp_samples=ood_cfg.get("vmp_samples", 20),
        vmp_std=ood_cfg.get("vmp_std", 0.005),
        vmp_seed=ood_cfg.get("vmp_seed"),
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
        auto_select=auto_select,
        score_type=ood_cfg.get("score_type", "dual"),
        invert_score=ood_cfg.get("invert_score", False),
        lambda_ood=ood_cfg.get("lambda_ood", 0.5),
        use_ldm_semantic_bank=ood_cfg.get("use_ldm_semantic_bank", True),
    )
    detector.fit_prototypes(train_loader)

    all_scores = detector.collect_all_scores(test_loader)
    y = all_scores["labels"].numpy().astype(int)
    scores = all_scores["final"]
    chosen = all_scores["chosen"]

    results = {
        "auc": compute_auc(scores.numpy(), y),
        "fpr95": compute_fpr95(scores.numpy(), y),
        "n_id_test": len(split.id_test),
        "n_ood_test": len(split.ood_test),
        "score_type": chosen,
        "s3_auc": compute_auc(all_scores["s3"].numpy(), y),
        "fused_auc": compute_auc(all_scores["fused"].numpy(), y),
        "vmp_auc": compute_auc(all_scores["s1"].numpy(), y),
        "vmp_proto_auc": compute_auc(all_scores["vmp_proto"].numpy(), y),
        "s1_auc": compute_auc(all_scores["s1"].numpy(), y),
    }
    s2_aucs = append_s2_aucs(results, all_scores, y)
    results["proto_auc"] = s2_aucs.get("s2_auc", results.get("s2_auc"))
    results["s2_auc_report"] = format_s2_auc_line(s2_aucs)
    if "s1_cls" in all_scores:
        results["s1_cls_auc"] = compute_auc(all_scores["s1_cls"].numpy(), y)
    if "s_sem" in all_scores:
        results["s_sem_auc"] = compute_auc(all_scores["s_sem"].numpy(), y)
    if "s_rsp" in all_scores:
        results["s_rsp_auc"] = compute_auc(all_scores["s_rsp"].numpy(), y)
    if "dual" in all_scores:
        results["dual_auc"] = compute_auc(all_scores["dual"].numpy(), y)
    return results
