#!/usr/bin/env python3
"""Screen training + loss weights with short epochs, then fast OOD tune."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Each preset overrides nested config sections (loss / gvae / classifier / pretrain).
PRESETS = [
    {"name": "baseline", "overrides": {}},
    {
        "name": "low_supervised",
        "overrides": {"classifier": {"supervised_weight": 0.05, "emb_consistency_weight": 0.45}},
    },
    {
        "name": "loss_mss_up",
        "overrides": {
            "loss": {"mss_weight": 4.5, "latent_mss_weight": 1.5},
            "classifier": {"supervised_weight": 0.08},
        },
    },
    {
        "name": "loss_diff_up",
        "overrides": {
            "loss": {"diff_weight": 1.0, "aug_consistency_weight": 0.65, "latent_mss_weight": 1.2},
            "classifier": {"supervised_weight": 0.08},
        },
    },
    {
        "name": "loss_nbr_up",
        "overrides": {
            "loss": {
                "neighborhood_weight": 0.85,
                "unsupervised_consistency_weight": 0.50,
                "consistency_weight": 0.30,
            },
            "classifier": {"supervised_weight": 0.05},
        },
    },
    {
        "name": "loss_balanced",
        "overrides": {
            "loss": {
                "mss_weight": 3.5,
                "diff_weight": 0.55,
                "neighborhood_weight": 0.75,
                "aug_consistency_weight": 0.55,
                "unsupervised_consistency_weight": 0.45,
                "consistency_weight": 0.20,
            },
            "gvae": {"recon_weight": 0.4},
            "classifier": {"supervised_weight": 0.05, "emb_consistency_weight": 0.5},
            "pretrain": {"augment_ratio": 0.15},
        },
    },
    {
        "name": "loss_mss_diff",
        "overrides": {
            "loss": {
                "mss_weight": 5.0,
                "diff_weight": 0.45,
                "neighborhood_weight": 0.70,
                "aug_consistency_weight": 0.60,
            },
            "classifier": {"supervised_weight": 0.05},
        },
    },
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", default="BBBP+BACE")
    p.add_argument("--base-config", default="configs/ldm_v4_bbbp_bace.yaml")
    p.add_argument("--output-dir", default="outputs_bbbp_bace_screen")
    p.add_argument("--pretrain-epochs", type=int, default=20)
    p.add_argument("--classifier-epochs", type=int, default=25)
    p.add_argument("--target-auc", type=float, default=0.83)
    p.add_argument("--presets", default=None, help="Comma-separated preset names (default: all)")
    p.add_argument("--resume", action="store_true", help="Skip presets with existing tune_fast_*.json")
    return p.parse_args()


def deep_update(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for section, values in overrides.items():
        out.setdefault(section, {}).update(values)
    return out


def run_cmd(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def apply_ood_best(cfg: dict, ood_best: dict) -> dict:
    ood = cfg.setdefault("ood", {})
    for key in (
        "alpha", "beta", "gamma", "dual_proto_weight", "num_prototypes",
        "vmp_std", "aug_noise_scale", "score_type",
    ):
        if key in ood_best:
            ood[key] = ood_best[key]
    st = ood_best.get("score_type", "")
    ood["invert_score"] = st.startswith("inv_")
    ood["auto_select"] = bool(ood_best.get("auto_select", True))
    if st.startswith("inv_"):
        ood["score_type"] = st[4:] if st[4:] else "fused"
    return cfg


def main():
    args = parse_args()
    base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    selected = PRESETS
    if args.presets:
        names = {n.strip() for n in args.presets.split(",")}
        selected = [p for p in PRESETS if p["name"] in names]

    results = []
    for preset in selected:
        tune_out = out_root / preset["name"] / args.pair / f"tune_fast_{preset['name']}.json"
        if args.resume and tune_out.exists():
            tune = json.loads(tune_out.read_text(encoding="utf-8"))
            results.append({
                "preset": preset["name"],
                "best_auc": tune["best"]["auc"],
                "best": tune["best"],
                "reached_target": tune["reached_target"],
                "checkpoint_dir": str(tune_out.parent / "run_0"),
                "config": str(out_root / f"screen_{preset['name']}.yaml"),
                "skipped": True,
            })
            print(f"[{preset['name']}] resume -> {tune['best']['auc']*100:.2f}%", flush=True)
            continue

        cfg = deep_update(base, preset["overrides"])
        cfg["num_runs"] = 1
        cfg["force_retrain"] = True
        cfg["pretrain"]["epochs"] = args.pretrain_epochs
        cfg["classifier"]["epochs"] = args.classifier_epochs
        cfg.setdefault("ood", {})["auto_select"] = False

        cfg_path = out_root / f"screen_{preset['name']}.yaml"
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

        run_dir = out_root / preset["name"]
        run_cmd([
            sys.executable, "main.py",
            "--pair", args.pair,
            "--config", str(cfg_path),
            "--num-runs", "1",
            "--output-dir", str(run_dir),
        ])

        ckpt_dir = run_dir / args.pair / "run_0"
        cache_dir = run_dir / args.pair / f"score_cache_{preset['name']}"
        run_cmd([
            sys.executable, "scripts/tune_ood_fast.py",
            "--pair", args.pair,
            "--run-id", "0",
            "--checkpoint-dir", str(ckpt_dir),
            "--config", str(cfg_path),
            "--cache-dir", str(cache_dir),
            "--auto-select",
            "--target-auc", str(args.target_auc),
            "--output", str(tune_out),
        ])

        tune = json.loads(tune_out.read_text(encoding="utf-8"))
        entry = {
            "preset": preset["name"],
            "best_auc": tune["best"]["auc"],
            "best": tune["best"],
            "reached_target": tune["reached_target"],
            "checkpoint_dir": str(ckpt_dir),
            "config": str(cfg_path),
        }
        results.append(entry)
        print(f"[{preset['name']}] best OOD AUC = {entry['best_auc']*100:.2f}%", flush=True)

    results.sort(key=lambda x: x["best_auc"], reverse=True)
    best = results[0]
    best_cfg = yaml.safe_load(Path(best["config"]).read_text(encoding="utf-8"))
    best_cfg = apply_ood_best(best_cfg, best["best"])
    best_cfg["pretrain"]["epochs"] = 80
    best_cfg["classifier"]["epochs"] = 100
    best_cfg["force_retrain"] = True
    best_cfg["num_runs"] = 1

    tuned_path = out_root / "tuned_bbbp_best.yaml"
    with tuned_path.open("w", encoding="utf-8") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)

    summary = {
        "pair": args.pair,
        "target_auc": args.target_auc,
        "best_preset": best,
        "tuned_config": str(tuned_path),
        "all": results,
    }
    summary_path = out_root / "screen_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest preset: {best['preset']} -> {best['best_auc']*100:.2f}%")
    print(f"Tuned full config: {tuned_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
