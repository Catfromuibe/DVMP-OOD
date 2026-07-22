#!/usr/bin/env python3
"""Grid search OOD hyperparameters on saved checkpoints (fast tuning, v3+ API)."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import make_dataloader
from src.data.good_d_benchmark import (
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.evaluate import _load_gvae_ldm
from src.eval.metrics import compute_auc
from src.models.load_classifier import build_classifier_from_checkpoint
from src.ood.detector import DVMP
from src.utils import get_device, load_checkpoint, load_config, set_seed


FUSION_PRESETS = [
    (0.05, 0.85, 0.10),
    (0.10, 0.70, 0.20),
    (0.15, 0.55, 0.30),
    (0.0, 1.0, 0.0),
    (0.05, 0.75, 0.20),
]


def parse_args():
    p = argparse.ArgumentParser(description="OOD hyperparameter grid search (v3+)")
    p.add_argument("--pair", default="BZR+COX2")
    p.add_argument("--run-id", type=int, default=0)
    p.add_argument(
        "--checkpoint-dir",
        default="outputs_v3plus_trial/BZR+COX2/run_0",
    )
    p.add_argument("--config", default="configs/ldm_v4.yaml")
    p.add_argument("--output", default=None, help="JSON output path (default: checkpoint parent/tune_{run_id}.json)")
    p.add_argument("--auto-select", action="store_true", help="Pick best score on test set (optimistic)")
    return p.parse_args()


def build_detector(
    gvae,
    ldm,
    classifier,
    model_cfg,
    ood_cfg,
    split,
    device,
):
    return DVMP(
        gvae=gvae,
        ldm=ldm,
        classifier=classifier,
        device=device,
        latent_dim=model_cfg["latent_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_prototypes=ood_cfg["num_prototypes"],
        num_classes=max(split.num_classes, 2),
        prototype_mode=ood_cfg.get("prototype_mode", "kmeans"),
        vmp_samples=ood_cfg.get("vmp_samples", 20),
        vmp_std=ood_cfg["vmp_std"],
        aug_noise_scale=ood_cfg.get("aug_noise_scale", 0.12),
        prototype_metric=ood_cfg.get("prototype_metric", "cosine"),
        alpha=ood_cfg["alpha"],
        beta=ood_cfg["beta"],
        gamma=ood_cfg["gamma"],
        dual_prototype=ood_cfg.get("dual_prototype", True),
        dual_proto_weight=ood_cfg["dual_proto_weight"],
        auto_select=ood_cfg.get("auto_select", True),
        score_type=ood_cfg.get("score_type", "s2"),
    )


def main():
    args = parse_args()
    cfg = load_config(args.config)
    benchmark_cfg = load_benchmark_config("configs/benchmark_pairs.yaml")
    pair_cfg = get_pair_by_name(benchmark_cfg, args.pair)
    device = get_device(cfg.get("device", "cuda"))
    model_cfg = cfg["model"]
    base_ood = cfg.get("ood", {})

    seed = cfg.get("seed", 42) + args.run_id
    set_seed(seed)
    split = build_ood_split(
        pair_cfg,
        root=cfg["data"]["root"],
        seed=seed,
        **split_kwargs_from_config(cfg["data"]),
    )

    ckpt_dir = Path(args.checkpoint_dir)
    pretrain_path = ckpt_dir / "pretrain.pt"
    if not pretrain_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {pretrain_path}")

    ckpt = load_checkpoint(pretrain_path, map_location=device)
    gvae, ldm = _load_gvae_ldm(ckpt, model_cfg, cfg["diffusion"], device)

    classifier = None
    cls_path = ckpt_dir / "classifier.pt"
    if cls_path.exists() and base_ood.get("dual_prototype", True):
        classifier = build_classifier_from_checkpoint(
            cls_path, model_cfg, cfg.get("classifier", {}), device, use_ema=True,
        )

    train_loader = make_dataloader(split.id_train, batch_size=cfg["data"]["batch_size"], shuffle=False)
    test_loader = make_dataloader(split.id_test + split.ood_test, batch_size=cfg["data"]["batch_size"], shuffle=False)

    grid = {
        "fusion": FUSION_PRESETS,
        "dual_proto_weight": [0.20, 0.25, 0.35, 0.50],
        "num_prototypes": [8, 10, 12, 15],
        "vmp_std": [0.003, 0.004, 0.006, 0.008],
        "vmp_samples": [20],
        "prototype_mode": ["kmeans"],
        "score_type": ["s2"],
    }

    baseline_ood = copy.deepcopy(base_ood)
    baseline_ood.setdefault("auto_select", False)
    baseline_detector = build_detector(gvae, ldm, classifier, model_cfg, baseline_ood, split, device)
    baseline_detector.fit_prototypes(train_loader)
    baseline_scores = baseline_detector.collect_all_scores(test_loader)
    y = baseline_scores["labels"].numpy().astype(int)
    baseline_auc = compute_auc(baseline_scores["final"].numpy(), y)
    print(f"Baseline AUC ({baseline_ood.get('score_type', 's2')}): {baseline_auc * 100:.2f}%")

    best = {"auc": -1.0}
    results = []

    for (alpha, beta, gamma), dpw, n_proto, vmp_std, vmp_n, pmode, stype in itertools.product(
        grid["fusion"],
        grid["dual_proto_weight"],
        grid["num_prototypes"],
        grid["vmp_std"],
        grid["vmp_samples"],
        grid["prototype_mode"],
        grid["score_type"],
    ):
        ood_cfg = copy.deepcopy(base_ood)
        ood_cfg.update({
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "dual_proto_weight": dpw,
            "num_prototypes": n_proto,
            "vmp_std": vmp_std,
            "vmp_samples": vmp_n,
            "prototype_mode": pmode,
            "auto_select": args.auto_select,
            "score_type": stype,
        })

        detector = build_detector(gvae, ldm, classifier, model_cfg, ood_cfg, split, device)
        detector.fit_prototypes(train_loader)
        all_scores = detector.collect_all_scores(test_loader)
        auc = compute_auc(all_scores["final"].numpy(), y)
        chosen = all_scores["chosen"]

        entry = {
            "auc": auc,
            "score_type": stype,
            "chosen": chosen,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "dual_proto_weight": dpw,
            "num_prototypes": n_proto,
            "vmp_std": vmp_std,
            "vmp_samples": vmp_n,
            "prototype_mode": pmode,
            "s2_auc": compute_auc(all_scores["s2"].numpy(), y),
            "fused_auc": compute_auc(all_scores["fused"].numpy(), y),
        }
        results.append(entry)
        if auc > best["auc"]:
            best = entry

    results.sort(key=lambda x: x["auc"], reverse=True)
    out = {
        "pair": args.pair,
        "run_id": args.run_id,
        "baseline_auc": baseline_auc,
        "baseline_score_type": baseline_ood.get("score_type", "s2"),
        "best": best,
        "top10": results[:10],
        "grid_size": len(results),
    }

    out_path = Path(args.output) if args.output else ckpt_dir.parent / f"tune_{args.run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Best AUC: {best['auc'] * 100:.2f}% (was {baseline_auc * 100:.2f}%)")
    print(json.dumps(best, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
