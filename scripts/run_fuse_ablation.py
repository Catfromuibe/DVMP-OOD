#!/usr/bin/env python3
"""
Fuse ablation: evaluate S1/S2/S3 fusion combinations on existing checkpoints.

Variants (alpha, beta, gamma on normalized S1/S2/S3):
  s1      -> (1, 0, 0)
  s2      -> (0, 1, 0)
  s3      -> (0, 0, 1)
  s1_s2   -> (0.5, 0.5, 0)
  s2_s3   -> (0, 0.5, 0.5)
  s1_s3   -> (0.5, 0, 0.5)

Triple fusion (s1+s2+s3) is skipped; pull from --baseline-root summaries.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.good_d_benchmark import (
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.baselines import format_auc_mean_std
from src.eval.evaluate import _load_gvae_ldm
from src.eval.ood_eval import evaluate_ood_detector
from src.models.load_classifier import build_classifier_from_checkpoint
from src.utils import get_device, load_config, load_checkpoint, set_seed

PAIRS = [
    ("BZR+COX2", "configs/ldm_v4_bzr_cox2.yaml", "outputs_ldm_v4_bzr"),
    ("PTC-MR+MUTAG", "configs/ldm_v4_ptcmr_mutag.yaml", "outputs_ldm_v4_ptcmr"),
    ("AIDS+DHFR", "configs/ldm_v4_aids_dhfr.yaml", "outputs_ldm_v4_aids_dhfr"),
    ("ENZYMES+PROTEINS", "configs/ldm_v4_enzymes_proteins.yaml", "outputs_ldm_v4_enzymes_proteins"),
    ("FreeSolv+ToxCast", "configs/ldm_v4_freesolv_toxcast.yaml", "outputs_ldm_v4_freesolv_toxcast"),
]

VARIANTS = {
    "s1": (1.0, 0.0, 0.0),
    "s2": (0.0, 1.0, 0.0),
    "s3": (0.0, 0.0, 1.0),
    "s1_s2": (0.5, 0.5, 0.0),
    "s2_s3": (0.0, 0.5, 0.5),
    "s1_s3": (0.5, 0.0, 0.5),
}


def parse_args():
    p = argparse.ArgumentParser(description="Fuse ablation on saved checkpoints")
    p.add_argument("--output-dir", default="outputs_fuse_ablation")
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--pairs", nargs="*", default=[p[0] for p in PAIRS])
    p.add_argument("--num-runs", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--collect-only", action="store_true", help="Only aggregate existing results")
    return p.parse_args()


def pair_lookup():
    return {name: (cfg, ckpt_root) for name, cfg, ckpt_root in PAIRS}


def apply_fuse_override(cfg: dict, variant: str) -> dict:
    cfg = copy.deepcopy(cfg)
    alpha, beta, gamma = VARIANTS[variant]
    cfg.setdefault("ood", {})
    cfg["ood"]["alpha"] = alpha
    cfg["ood"]["beta"] = beta
    cfg["ood"]["gamma"] = gamma
    cfg["ood"]["score_type"] = "fused"
    cfg["ood"]["auto_select"] = False
    cfg.setdefault("clinic_checkpoint", {})["auto_load"] = False
    cfg["clinic_checkpoint"]["enabled"] = False
    return cfg


def eval_variant_pair(
    pair: str,
    variant: str,
    cfg_path: str,
    ckpt_root: str,
    num_runs: int,
    device,
) -> dict:
    cfg = load_config(cfg_path)
    cfg = apply_fuse_override(cfg, variant)
    benchmark_cfg = load_benchmark_config("configs/benchmark_pairs.yaml")
    pair_cfg = get_pair_by_name(benchmark_cfg, pair)

    run_results = []
    for run_id in range(num_runs):
        ckpt_dir = Path(ckpt_root) / pair / f"run_{run_id}"
        pretrain_path = ckpt_dir / "pretrain.pt"
        if not pretrain_path.exists():
            print(f"  skip run {run_id}: missing {pretrain_path}")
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
        gvae, ldm = _load_gvae_ldm(ckpt, cfg["model"], cfg["diffusion"], device)

        classifier = None
        cls_path = ckpt_dir / "classifier.pt"
        if cls_path.exists() and cfg.get("classifier", {}).get("train_classifier", True):
            classifier = build_classifier_from_checkpoint(
                cls_path, cfg["model"], cfg.get("classifier", {}), device, use_ema=True,
            )

        result = evaluate_ood_detector(gvae, ldm, classifier, split, cfg, device)
        result["run_id"] = run_id
        result["alpha"] = cfg["ood"]["alpha"]
        result["beta"] = cfg["ood"]["beta"]
        result["gamma"] = cfg["ood"]["gamma"]
        run_results.append(result)
        print(
            f"  run {run_id}: AUC={result['auc']:.4f} "
            f"(S1={result['s1_auc']:.3f}, S2={result.get('s2_auc', 0):.3f}, S3={result['s3_auc']:.3f})"
        )

    aucs = [r["auc"] for r in run_results]
    summary = {
        "pair": pair,
        "variant": variant,
        "fusion": VARIANTS[variant],
        "num_runs": len(run_results),
        "auc_mean": float(np.mean(aucs)) if aucs else 0.0,
        "auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "auc_report": format_auc_mean_std(float(np.mean(aucs)), float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0)
        if aucs
        else "N/A",
        "runs": run_results,
    }
    return summary


def load_baseline_triple(ckpt_root: str, pair: str) -> dict | None:
    path = Path(ckpt_root) / pair / "summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "pair": pair,
        "variant": "s1_s2_s3",
        "fusion": "baseline_auto_select",
        "num_runs": data.get("num_runs", 0),
        "auc_mean": data.get("auc_mean", 0.0),
        "auc_std": data.get("auc_std", 0.0),
        "auc_report": data.get("auc_report", "N/A"),
        "source": str(path),
    }


def collect_table(output_dir: Path) -> dict:
    rows = {v: {} for v in list(VARIANTS) + ["s1_s2_s3"]}
    lookup = pair_lookup()

    for variant in VARIANTS:
        for pair in lookup:
            summary_path = output_dir / variant / pair / "summary.json"
            if summary_path.exists():
                with open(summary_path, encoding="utf-8") as f:
                    rows[variant][pair] = json.load(f)

    for pair, (_, ckpt_root) in lookup.items():
        baseline = load_baseline_triple(ckpt_root, pair)
        if baseline:
            rows["s1_s2_s3"][pair] = baseline

    table_path = output_dir / "ablation_table.json"
    with open(table_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    pair_order = [p[0] for p in PAIRS]
    variant_order = ["s1", "s2", "s3", "s1_s2", "s2_s3", "s1_s3", "s1_s2_s3"]
    lines = [
        "Fuse Ablation (AUROC mean±std)",
        "variant\t" + "\t".join(pair_order),
    ]
    for variant in variant_order:
        cells = [variant]
        for pair in pair_order:
            entry = rows.get(variant, {}).get(pair)
            cells.append(entry["auc_report"] if entry else "—")
        lines.append("\t".join(cells))

    md_path = output_dir / "ablation_table.md"
    md_lines = ["| variant | " + " | ".join(pair_order) + " |", "|---|" + "---|" * len(pair_order)]
    for variant in variant_order:
        cells = []
        for pair in pair_order:
            entry = rows.get(variant, {}).get(pair)
            cells.append(entry["auc_report"] if entry else "—")
        md_lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    txt_path = output_dir / "ablation_table.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {table_path}\n{md_path}\n{txt_path}")
    return rows


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lookup = pair_lookup()
    device = get_device(args.device)

    if not args.collect_only:
        for variant in args.variants:
            if variant not in VARIANTS:
                raise ValueError(f"Unknown variant: {variant}")
            for pair in args.pairs:
                if pair not in lookup:
                    raise ValueError(f"Unknown pair: {pair}")
                cfg_path, ckpt_root = lookup[pair]
                print(f"\n=== {variant} | {pair} ===")
                summary = eval_variant_pair(
                    pair, variant, cfg_path, ckpt_root, args.num_runs, device,
                )
                out_path = output_dir / variant / pair / "summary.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                print(f"  => {summary['auc_report']}  saved to {out_path}")

    collect_table(output_dir)


if __name__ == "__main__":
    main()
