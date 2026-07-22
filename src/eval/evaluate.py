"""End-to-end evaluation: GVAE+LDM pretrain → v3+ multi-source OOD scoring."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data.good_d_benchmark import OODSplit
from src.eval.clinic_checkpoint import apply_clinic_best_if_available, save_if_beats_clinic
from src.eval.ood_eval import evaluate_ood_detector
from src.models.gvae import GVAE
from src.models.latent_diffusion import LatentDiffusionModel
from src.models.load_classifier import build_classifier_from_checkpoint
from src.train.train_classifier import train_classifier
from src.train.pretrain_ldm import pretrain_ldm
from src.utils import load_checkpoint, save_checkpoint


def _load_gvae_ldm(ckpt, model_cfg, diff_cfg, device):
    gvae = GVAE(
        in_dim=ckpt["in_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        latent_dim=model_cfg["latent_dim"],
        num_layers=model_cfg["num_gnn_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)
    ldm = LatentDiffusionModel(
        latent_dim=model_cfg["latent_dim"],
        hidden_dim=model_cfg["hidden_dim"] * 2,
        cond_dim=model_cfg["latent_dim"],
        timesteps=diff_cfg["timesteps"],
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
    ).to(device)
    if ckpt.get("use_ema") and "gvae_ema" in ckpt:
        gvae.load_state_dict(ckpt["gvae_ema"])
        ldm.load_state_dict(ckpt["ldm_ema"])
    else:
        gvae.load_state_dict(ckpt["gvae"])
        ldm.load_state_dict(ckpt["ldm"])
    gvae.eval()
    ldm.eval()
    return gvae, ldm


def run_single_experiment(
    split: OODSplit,
    cfg: dict,
    device: torch.device,
    output_dir: Path,
    skip_pretrain: bool = False,
    seed: int | None = None,
    run_id: int | None = None,
    config_path: str | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    ood_cfg = cfg["ood"]
    cls_cfg = cfg.get("classifier", {})
    diff_cfg = cfg["diffusion"]

    clinic_loaded = apply_clinic_best_if_available(split.pair_name, output_dir, cfg)
    effective_skip = skip_pretrain or clinic_loaded

    pretrain_path = output_dir / "pretrain.pt"
    if effective_skip and pretrain_path.exists():
        ckpt = load_checkpoint(pretrain_path, map_location=device)
    else:
        pretrain_ldm(split, cfg, device, output_dir)
        ckpt = load_checkpoint(pretrain_path, map_location=device)

    gvae, ldm = _load_gvae_ldm(ckpt, model_cfg, diff_cfg, device)

    classifier = None
    classifier_path = output_dir / "classifier.pt"
    if cls_cfg.get("train_classifier", True):
        if clinic_loaded and classifier_path.exists():
            pass
        elif not classifier_path.exists() or cfg.get("force_retrain", False):
            train_classifier(
                split, cfg, device, output_dir,
                gvae=gvae, ldm=ldm, seed=seed,
            )
        classifier = build_classifier_from_checkpoint(
            classifier_path, model_cfg, cls_cfg, device, use_ema=True,
        )

    baseline_ood = dict(ood_cfg)
    baseline_ood["auto_select"] = False
    baseline_results = None

    auto_tune = ood_cfg.get("auto_tune", False)
    auto_tune_enabled = auto_tune is True or (isinstance(auto_tune, dict) and auto_tune.get("enabled", True))

    if auto_tune_enabled:
        from src.tuning.adaptive_ood import adaptive_tune_ood, evaluate_with_ood_cfg

        tune_out = adaptive_tune_ood(gvae, ldm, classifier, split, cfg, device, output_dir)
        baseline_results = evaluate_with_ood_cfg(gvae, ldm, classifier, split, cfg, device, baseline_ood)
        results = tune_out["tuned_results"]
        results["baseline_auc"] = baseline_results["auc"]
        results["baseline_score_type"] = baseline_results["score_type"]
        results["auto_tune"] = tune_out["best"]
    else:
        results = evaluate_ood_detector(gvae, ldm, classifier, split, cfg, device)

    save_checkpoint(output_dir / "results.pt", **results)
    save_if_beats_clinic(
        split.pair_name,
        output_dir,
        results,
        cfg,
        seed=seed,
        run_id=run_id,
        config_path=config_path,
    )
    return results
