#!/usr/bin/env python3
"""Full-epoch loss-weight grid search for BBBP+BACE, then OOD tune + optional 3-run eval."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Grid around baseline winner (short screen: baseline 78.56%, nbr_heavy 77.95%)
LOSS_GRID = {
    "mss_weight": [4.0, 4.5, 5.0],
    "neighborhood_weight": [0.55, 0.65],
    "unsupervised_consistency_weight": [0.28, 0.35],
}

# Coupled tweaks when mss_weight shifts
LATENT_MSS_BY_MSS = {4.0: 1.3, 4.5: 1.5, 5.0: 1.7}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", default="BBBP+BACE")
    p.add_argument("--base-config", default="configs/ldm_v4_bbbp_bace.yaml")
    p.add_argument("--output-dir", default="outputs_bbbp_loss_grid_full")
    p.add_argument("--pretrain-epochs", type=int, default=80)
    p.add_argument("--classifier-epochs", type=int, default=100)
    p.add_argument("--target-auc", type=float, default=0.84)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-final", action="store_true", help="Only grid search, no 3-run eval")
    p.add_argument("--final-runs", type=int, default=3)
    return p.parse_args()


def build_grid_entries() -> list[dict]:
    entries = []
    for mss, nbr, unsup in itertools.product(
        LOSS_GRID["mss_weight"],
        LOSS_GRID["neighborhood_weight"],
        LOSS_GRID["unsupervised_consistency_weight"],
    ):
        name = f"mss{mss}_nbr{nbr}_unsup{unsup}".replace(".", "p")
        entries.append({
            "name": name,
            "overrides": {
                "loss": {
                    "mss_weight": mss,
                    "latent_mss_weight": LATENT_MSS_BY_MSS[mss],
                    "neighborhood_weight": nbr,
                    "unsupervised_consistency_weight": unsup,
                },
            },
            "grid": {"mss_weight": mss, "neighborhood_weight": nbr, "unsupervised_consistency_weight": unsup},
        })
    return entries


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
        "alpha", "beta", "gamma", "dual_proto_weight", "vmp_proto_weight",
        "num_prototypes", "vmp_std", "aug_noise_scale", "score_type",
    ):
        if key in ood_best:
            ood[key] = ood_best[key]
    st = ood_best.get("score_type", ood.get("score_type", "fused"))
    ood["invert_score"] = st.startswith("inv_")
    ood["auto_select"] = bool(ood_best.get("auto_select", False))
    ood["calibrate_vmp"] = True
    ood["use_classifier_vmp"] = True
    if st.startswith("inv_"):
        ood["score_type"] = st[4:] if len(st) > 4 else "fused"
    else:
        ood["score_type"] = st
    return cfg


def main():
    args = parse_args()
    base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    for entry in build_grid_entries():
        tune_out = out_root / entry["name"] / args.pair / f"tune_{entry['name']}.json"
        if args.resume and tune_out.exists():
            tune = json.loads(tune_out.read_text(encoding="utf-8"))
            results.append({
                "name": entry["name"],
                "grid": entry["grid"],
                "best_auc": tune["best"]["auc"],
                "best": tune["best"],
                "checkpoint_dir": str(tune_out.parent / "run_0"),
                "config": str(out_root / f"grid_{entry['name']}.yaml"),
                "skipped": True,
            })
            print(f"[{entry['name']}] resume -> {tune['best']['auc']*100:.2f}%", flush=True)
            continue

        cfg = deep_update(base, entry["overrides"])
        cfg["num_runs"] = 1
        cfg["force_retrain"] = True
        cfg["pretrain"]["epochs"] = args.pretrain_epochs
        cfg["classifier"]["epochs"] = args.classifier_epochs
        cfg.setdefault("ood", {})["auto_select"] = False

        cfg_path = out_root / f"grid_{entry['name']}.yaml"
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

        run_dir = out_root / entry["name"]
        run_cmd([
            sys.executable, "main.py",
            "--pair", args.pair,
            "--config", str(cfg_path),
            "--num-runs", "1",
            "--output-dir", str(run_dir),
        ])

        ckpt_dir = run_dir / args.pair / "run_0"
        cache_dir = run_dir / args.pair / f"score_cache_{entry['name']}"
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
        row = {
            "name": entry["name"],
            "grid": entry["grid"],
            "best_auc": tune["best"]["auc"],
            "best": tune["best"],
            "checkpoint_dir": str(ckpt_dir),
            "config": str(cfg_path),
        }
        results.append(row)
        print(f"[{entry['name']}] best OOD AUC = {row['best_auc']*100:.2f}%", flush=True)

    results.sort(key=lambda x: x["best_auc"], reverse=True)
    best = results[0]
    best_cfg = yaml.safe_load(Path(best["config"]).read_text(encoding="utf-8"))
    best_cfg = apply_ood_best(best_cfg, best["best"])
    best_cfg["pretrain"]["epochs"] = args.pretrain_epochs
    best_cfg["classifier"]["epochs"] = args.classifier_epochs
    best_cfg["force_retrain"] = True
    best_cfg["num_runs"] = args.final_runs
    best_cfg["output_dir"] = "./outputs_ldm_v4_bbbp_bace"

    tuned_path = out_root / "tuned_loss_grid_best.yaml"
    with tuned_path.open("w", encoding="utf-8") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)

    final_cfg_path = ROOT / "configs" / "ldm_v4_bbbp_bace_tuned.yaml"
    with final_cfg_path.open("w", encoding="utf-8") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)

    summary = {
        "pair": args.pair,
        "grid": LOSS_GRID,
        "pretrain_epochs": args.pretrain_epochs,
        "classifier_epochs": args.classifier_epochs,
        "best": best,
        "tuned_config": str(tuned_path),
        "final_config": str(final_cfg_path),
        "all": results,
    }
    summary_path = out_root / "grid_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nGrid best: {best['name']} -> {best['best_auc']*100:.2f}%")
    print(f"Loss: {best['grid']}")
    print(f"Tuned config: {tuned_path}")

    if not args.skip_final:
        final_out = ROOT / "outputs_ldm_v4_bbbp_bace"
        run_cmd([
            sys.executable, "main.py",
            "--pair", args.pair,
            "--config", str(final_cfg_path),
            "--num-runs", str(args.final_runs),
            "--output-dir", str(final_out),
        ])
        print(f"Final {args.final_runs}-run results: {final_out / args.pair / 'summary.json'}")


if __name__ == "__main__":
    main()
