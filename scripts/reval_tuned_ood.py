#!/usr/bin/env python3
"""Re-evaluate saved checkpoints with tuned OOD hyperparameters."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import make_dataloader
from src.data.good_d_benchmark import (
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.metrics import compute_auc, compute_fpr95
from src.eval.evaluate import _load_gvae_ldm
from src.models.load_classifier import build_classifier_from_checkpoint
from src.ood.detector import DVMP
from src.utils import get_device, load_config, load_checkpoint, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", default="BZR+COX2")
    p.add_argument("--checkpoint-root", default="outputs/BZR+COX2")
    p.add_argument("--config", default="configs/ldm_v4.yaml")
    p.add_argument("--num-runs", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    ood_cfg = cfg["ood"]
    model_cfg = cfg["model"]
    device = get_device(cfg.get("device", "cuda"))
    benchmark_cfg = load_benchmark_config("configs/benchmark_pairs.yaml")
    pair_cfg = get_pair_by_name(benchmark_cfg, args.pair)

    run_results = []
    for run_id in range(args.num_runs):
        ckpt_dir = Path(args.checkpoint_root) / f"run_{run_id}"
        pretrain_path = ckpt_dir / "pretrain.pt"
        if not pretrain_path.exists():
            print(f"Skip run {run_id}: no pretrain.pt")
            continue

        seed = cfg.get("seed", 42) + run_id
        set_seed(seed)
        split = build_ood_split(
            pair_cfg,
            root=cfg["data"]["root"],
            seed=seed,
            **split_kwargs_from_config(cfg["data"]),
        )

        ckpt = load_checkpoint(pretrain_path, map_location=device)
        gvae, ldm = _load_gvae_ldm(ckpt, model_cfg, cfg["diffusion"], device)

        classifier = None
        cls_path = ckpt_dir / "classifier.pt"
        if cls_path.exists() and ood_cfg.get("dual_prototype", True):
            classifier = build_classifier_from_checkpoint(
                cls_path, model_cfg, cfg.get("classifier", {}), device, use_ema=True,
            )

        train_loader = make_dataloader(split.id_train, batch_size=cfg["data"]["batch_size"], shuffle=False)
        test_loader = make_dataloader(split.id_test + split.ood_test, batch_size=cfg["data"]["batch_size"], shuffle=False)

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
            vmp_seed=ood_cfg.get("vmp_seed", 42),
            aug_noise_scale=ood_cfg.get("aug_noise_scale", 0.12),
            prototype_metric=ood_cfg.get("prototype_metric", "cosine"),
            alpha=ood_cfg.get("alpha", 0.05),
            beta=ood_cfg.get("beta", 0.85),
            gamma=ood_cfg.get("gamma", 0.10),
            dual_prototype=ood_cfg.get("dual_prototype", True),
            dual_proto_weight=ood_cfg.get("dual_proto_weight", 0.35),
            auto_select=ood_cfg.get("auto_select", False),
            score_type=ood_cfg.get("score_type", "s2"),
            invert_score=ood_cfg.get("invert_score", False),
        )
        detector.fit_prototypes(train_loader)
        all_scores = detector.collect_all_scores(test_loader)
        y = all_scores["labels"].numpy().astype(int)
        chosen = all_scores["chosen"]
        scores = all_scores["final"]

        result = {
            "run_id": run_id,
            "auc": compute_auc(scores.numpy(), y),
            "fpr95": compute_fpr95(scores.numpy(), y),
            "score_type": chosen,
            "s1_auc": compute_auc(all_scores["s1"].numpy(), y),
            "s2_auc": compute_auc(all_scores["s2"].numpy(), y),
            "s3_auc": compute_auc(all_scores["s3"].numpy(), y),
            "fused_auc": compute_auc(all_scores["fused"].numpy(), y),
            "proto_auc": compute_auc(all_scores["s2"].numpy(), y),
            "vmp_auc": compute_auc(all_scores["s1"].numpy(), y),
        }
        if "s2_emb" in all_scores:
            result["s2_emb_auc"] = compute_auc(all_scores["s2_emb"].numpy(), y)
        run_results.append(result)
        print(
            f"Run {run_id}: AUC={result['auc']:.4f} ({chosen}), "
            f"S2={result['s2_auc']:.3f}, fused={result['fused_auc']:.3f}"
        )

    aucs = [r["auc"] for r in run_results]
    summary = {
        "pair": args.pair,
        "method": "tuned_ood_reval",
        "num_runs": len(run_results),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "runs": run_results,
        "ood_config": ood_cfg,
    }
    out_path = Path(args.checkpoint_root) / "summary_tuned_ood.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nTuned OOD re-eval: AUC = {summary['auc_mean']*100:.1f} ± {summary['auc_std']*100:.1f}%")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
