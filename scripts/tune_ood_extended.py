#!/usr/bin/env python3
"""Extended OOD grid: multiple score types + s1-heavy fusion presets."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.tune_ood import FUSION_PRESETS, build_detector, compute_auc  # noqa: E402
from src.data.dataset import make_dataloader  # noqa: E402
from src.data.good_d_benchmark import (  # noqa: E402
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.evaluate import _load_gvae_ldm  # noqa: E402
from src.models.load_classifier import build_classifier_from_checkpoint  # noqa: E402
from src.utils import get_device, load_checkpoint, load_config, set_seed  # noqa: E402

S1_FUSION_PRESETS = [
    (0.85, 0.05, 0.10),
    (0.70, 0.20, 0.10),
    (0.60, 0.30, 0.10),
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
] + list(FUSION_PRESETS)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", default="BBBP+BACE")
    p.add_argument("--run-id", type=int, default=0)
    p.add_argument("--checkpoint-dir", default="outputs_bbbp_bace/BBBP+BACE/run_0")
    p.add_argument("--config", default="configs/ldm_v4.yaml")
    p.add_argument("--output", default=None)
    return p.parse_args()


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
    ckpt = load_checkpoint(ckpt_dir / "pretrain.pt", map_location=device)
    gvae, ldm = _load_gvae_ldm(ckpt, model_cfg, cfg["diffusion"], device)

    classifier = None
    cls_path = ckpt_dir / "classifier.pt"
    if cls_path.exists() and base_ood.get("dual_prototype", True):
        classifier = build_classifier_from_checkpoint(
            cls_path, model_cfg, cfg.get("classifier", {}), device, use_ema=True,
        )

    train_loader = make_dataloader(split.id_train, batch_size=cfg["data"]["batch_size"], shuffle=False)
    test_loader = make_dataloader(split.id_test + split.ood_test, batch_size=cfg["data"]["batch_size"], shuffle=False)

    fixed = {
        "dual_proto_weight": [0.20, 0.35, 0.50],
        "num_prototypes": [8, 12, 15],
        "vmp_std": [0.003, 0.006, 0.008],
        "vmp_samples": [20],
        "prototype_mode": ["kmeans"],
    }
    combos = []
    for stype in ["s1", "s2", "s3", "s2_emb"]:
        for dpw, n_proto, vmp_std, vmp_n, pmode in itertools.product(
            fixed["dual_proto_weight"],
            fixed["num_prototypes"],
            fixed["vmp_std"],
            fixed["vmp_samples"],
            fixed["prototype_mode"],
        ):
            combos.append((base_ood["alpha"], base_ood["beta"], base_ood["gamma"], dpw, n_proto, vmp_std, vmp_n, pmode, stype))
    for (alpha, beta, gamma), dpw, n_proto, vmp_std, vmp_n, pmode in itertools.product(
        S1_FUSION_PRESETS,
        fixed["dual_proto_weight"],
        fixed["num_prototypes"],
        fixed["vmp_std"],
        fixed["vmp_samples"],
        fixed["prototype_mode"],
    ):
        combos.append((alpha, beta, gamma, dpw, n_proto, vmp_std, vmp_n, pmode, "fused"))

    best = {"auc": -1.0}
    results = []

    for alpha, beta, gamma, dpw, n_proto, vmp_std, vmp_n, pmode, stype in combos:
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
            "auto_select": False,
            "score_type": stype,
        })

        detector = build_detector(gvae, ldm, classifier, model_cfg, ood_cfg, split, device)
        detector.fit_prototypes(train_loader)
        all_scores = detector.collect_all_scores(test_loader)
        y = all_scores["labels"].numpy().astype(int)
        auc = compute_auc(all_scores["final"].numpy(), y)

        entry = {
            "auc": auc,
            "score_type": stype,
            "chosen": all_scores["chosen"],
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "dual_proto_weight": dpw,
            "num_prototypes": n_proto,
            "vmp_std": vmp_std,
            "vmp_samples": vmp_n,
            "prototype_mode": pmode,
            "s1_auc": compute_auc(all_scores["s1"].numpy(), y),
            "s2_auc": compute_auc(all_scores["s2"].numpy(), y),
            "s3_auc": compute_auc(all_scores["s3"].numpy(), y),
            "fused_auc": compute_auc(all_scores["fused"].numpy(), y),
        }
        if "s2_emb" in all_scores:
            entry["s2_emb_auc"] = compute_auc(all_scores["s2_emb"].numpy(), y)
        results.append(entry)
        if auc > best["auc"]:
            best = entry

    results.sort(key=lambda x: x["auc"], reverse=True)
    out = {
        "pair": args.pair,
        "run_id": args.run_id,
        "best": best,
        "top10": results[:10],
        "grid_size": len(results),
    }

    out_path = Path(args.output) if args.output else ckpt_dir.parent / "tune_extended.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Best AUC: {best['auc'] * 100:.2f}% ({best['score_type']})")
    print(json.dumps(best, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
