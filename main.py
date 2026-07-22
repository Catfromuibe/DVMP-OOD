#!/usr/bin/env python3
"""
DVMP: Dual-branch graph OOD detection
  (a) multi-hop neighborhood-conditioned LDM → semantic prototypes
  (b) frozen-encoder head VMP → perturbation / response score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.good_d_benchmark import (
    build_anomaly_split,
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.evaluate import run_single_experiment
from src.utils import get_device, load_config, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="DVMP Graph OOD Detection")
    parser.add_argument("--config", type=str, default="configs/ldm_v4.yaml")
    parser.add_argument("--benchmark", type=str, default="configs/benchmark_pairs.yaml")
    parser.add_argument("--pair", type=str, default="BZR+COX2", help="Benchmark pair name")
    parser.add_argument("--mode", type=str, choices=["ood", "anomaly"], default="ood")
    parser.add_argument("--anomaly-dataset", type=str, default=None, help="TU dataset for anomaly mode")
    parser.add_argument("--run-id", type=int, default=0, help="Single run index (0-4)")
    parser.add_argument("--num-runs", type=int, default=None, help="Override config num_runs")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--no-clinic-load", action="store_true", help="Do not auto-load clinic-best checkpoint")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.no_clinic_load:
        cfg.setdefault("clinic_checkpoint", {})["auto_load"] = False

    benchmark_cfg = load_benchmark_config(args.benchmark)

    num_runs = args.num_runs or cfg.get("num_runs", 5)
    device = get_device(args.device or cfg.get("device", "cuda"))
    output_root = Path(args.output_dir or cfg.get("output_dir", "./outputs"))
    output_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "anomaly":
        dataset_name = args.anomaly_dataset or "PROTEINS_full"
        run_results = []
        for run_id in range(num_runs):
            seed = cfg.get("seed", 42) + run_id
            set_seed(seed)
            print(f"\n========== Run {run_id} | anomaly={dataset_name} | seed={seed} ==========", flush=True)
            split = build_anomaly_split(
                dataset_name,
                root=cfg["data"]["root"],
                seed=seed,
                train_ratio=cfg["data"].get("id_train_ratio", 0.9),
            )
            out_dir = output_root / f"anomaly_{dataset_name}" / f"run_{run_id}"
            result = run_single_experiment(
                split, cfg, device, out_dir, args.skip_pretrain,
                seed=seed, run_id=run_id, config_path=args.config,
            )
            result["run_id"] = run_id
            run_results.append(result)
            print(f"Run {run_id}: AUC={result['auc']:.4f}, FPR95={result['fpr95']:.4f}, score={result.get('score_type', 'fused')}")
            if result.get("s1_auc") is not None:
                extra = (
                    f"  S1={result['s1_auc']:.3f}, S2={result['s2_auc']:.3f}, "
                    f"S3={result['s3_auc']:.3f}, fused={result.get('fused_auc', 0):.3f}"
                )
                if result.get("s2_auc_report"):
                    print(f"  S2 AUCs: {result['s2_auc_report']}")
                print(extra)
    else:
        pair_cfg = get_pair_by_name(benchmark_cfg, args.pair)
        run_results = []
        for run_id in range(num_runs):
            seed = cfg.get("seed", 42) + run_id
            set_seed(seed)
            print(f"\n========== Run {run_id} | pair={args.pair} | seed={seed} ==========", flush=True)
            split = build_ood_split(
                pair_cfg,
                root=cfg["data"]["root"],
                seed=seed,
                **split_kwargs_from_config(cfg["data"]),
            )
            out_dir = output_root / args.pair / f"run_{run_id}"
            result = run_single_experiment(
                split, cfg, device, out_dir, args.skip_pretrain,
                seed=seed, run_id=run_id, config_path=args.config,
            )
            result["run_id"] = run_id
            run_results.append(result)
            print(f"Run {run_id}: AUC={result['auc']:.4f}, FPR95={result['fpr95']:.4f}, score={result.get('score_type', 'fused')}")
            if result.get("s1_auc") is not None:
                extra = (
                    f"  S1={result['s1_auc']:.3f}, S2={result['s2_auc']:.3f}, "
                    f"S3={result['s3_auc']:.3f}, fused={result.get('fused_auc', 0):.3f}"
                )
                if result.get("s2_auc_report"):
                    print(f"  S2 AUCs: {result['s2_auc_report']}")
                print(extra)

    aucs = [r["auc"] for r in run_results]
    auc_mean = float(np.mean(aucs))
    auc_std = float(np.std(aucs, ddof=1)) if num_runs > 1 else 0.0
    from src.eval.baselines import format_auc_mean_std

    summary = {
        "pair": args.pair if args.mode == "ood" else args.anomaly_dataset,
        "mode": args.mode,
        "num_runs": num_runs,
        "auc_mean": auc_mean,
        "auc_std": auc_std,
        "auc_mean_pct": auc_mean * 100,
        "auc_std_pct": auc_std * 100,
        "auc_report": format_auc_mean_std(auc_mean, auc_std),
        "runs": run_results,
    }
    summary_path = output_root / (args.pair if args.mode == "ood" else f"anomaly_{args.anomaly_dataset}") / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nOurs:  {summary['auc_report']}")
    print(f"Results saved to {summary_path}")

    if args.mode == "ood":
        from src.eval.baselines import compare_with_baselines, format_clinic_ref
        clinic_ref = format_clinic_ref(args.pair)
        if clinic_ref is not None:
            print(f"CLINIC: {clinic_ref}")


if __name__ == "__main__":
    main()
