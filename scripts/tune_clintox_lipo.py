#!/usr/bin/env python3
"""ClinTox+LIPO v4 screen: short-epoch train + fast OOD grid search."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAIR = "ClinTox+LIPO"
CLINIC_REF = 0.7131

PRESETS = [
    {"name": "baseline", "overrides": {}},
    {
        "name": "s3_heavy",
        "overrides": {
            "loss": {"aug_consistency_weight": 0.62, "diff_weight": 0.68},
            "ood": {"alpha": 0.08, "beta": 0.52, "gamma": 0.40, "aug_noise_scale": 0.17},
        },
    },
    {
        "name": "dual_emb_heavy",
        "overrides": {
            "ood": {"dual_proto_weight": 0.62, "vmp_proto_weight": 0.28, "num_prototypes": 20},
            "classifier": {"emb_consistency_weight": 0.58, "supervised_weight": 0.04},
        },
    },
    {
        "name": "multitask_unsup",
        "overrides": {
            "loss": {
                "unsupervised_consistency_weight": 0.45,
                "aug_label_consistency_weight": 0.06,
                "consistency_weight": 0.15,
                "cluster_num": 16,
            },
            "classifier": {"supervised_weight": 0.03, "emb_consistency_weight": 0.55},
        },
    },
    {
        "name": "mss_nbr",
        "overrides": {
            "loss": {
                "mss_weight": 5.5,
                "neighborhood_weight": 0.75,
                "latent_mss_weights": [0.30, 0.70],
                "unsupervised_consistency_weight": 0.40,
            },
            "classifier": {"supervised_weight": 0.04},
        },
    },
    {
        "name": "vmp_soft",
        "overrides": {
            "ood": {"vmp_std": 0.003, "alpha": 0.35, "beta": 0.45, "gamma": 0.20},
            "loss": {"mss_weight": 5.0, "neighborhood_weight": 0.68},
        },
    },
    {
        "name": "balanced",
        "overrides": {
            "loss": {
                "mss_weight": 4.5,
                "diff_weight": 0.62,
                "neighborhood_weight": 0.62,
                "aug_consistency_weight": 0.52,
                "unsupervised_consistency_weight": 0.36,
            },
            "classifier": {"supervised_weight": 0.05, "emb_consistency_weight": 0.50},
            "pretrain": {"augment_ratio": 0.13},
        },
    },
    {
        "name": "proto_dense",
        "overrides": {
            "ood": {
                "num_prototypes": 24,
                "dual_proto_weight": 0.50,
                "beta": 0.65,
                "gamma": 0.25,
            },
            "loss": {"cluster_num": 18},
        },
    },
]


def parse_args():
    p = argparse.ArgumentParser(description="Screen + tune ClinTox+LIPO")
    p.add_argument("--base-config", default="configs/ldm_v4_clintox_lipo.yaml")
    p.add_argument("--output-dir", default="outputs_clintox_lipo_tune")
    p.add_argument("--pretrain-epochs", type=int, default=25)
    p.add_argument("--classifier-epochs", type=int, default=30)
    p.add_argument("--target-auc", type=float, default=CLINIC_REF)
    p.add_argument("--baseline-auc", type=float, default=0.68,
                   help="Expected ldm_v4 baseline; +3pt goal = baseline + 0.03")
    p.add_argument("--presets", default=None, help="Comma-separated preset names")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-final-retrain", action="store_true",
                   help="Only screen + OOD tune, skip full 80/100 epoch retrain")
    return p.parse_args()


def deep_update(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for section, values in overrides.items():
        out.setdefault(section, {}).update(values)
    return out


def write_progress(out_root: Path, **payload) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    progress_path = out_root / "progress.json"
    log_path = out_root / "progress.log"

    data = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "pair": PAIR,
        **payload,
    }
    progress_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    line = (
        f"[{data['updated_at']}] phase={payload.get('phase', '?')} "
        f"preset={payload.get('current_preset', '-')} "
        f"done={payload.get('completed', 0)}/{payload.get('total', '?')} "
        f"best={payload.get('best_auc_pct', '-')} "
        f"target={payload.get('target_auc_pct', '-')} "
        f"goal={payload.get('goal_auc_pct', '-')}\n"
    )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)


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

    goal_auc = args.baseline_auc + 0.03
    target_auc = max(args.target_auc, goal_auc)

    selected = PRESETS
    if args.presets:
        names = {n.strip() for n in args.presets.split(",")}
        selected = [p for p in PRESETS if p["name"] in names]

    write_progress(
        out_root,
        phase="starting",
        total=len(selected),
        completed=0,
        current_preset=None,
        best_auc=None,
        best_auc_pct=None,
        best_preset=None,
        target_auc=target_auc,
        target_auc_pct=f"{target_auc * 100:.2f}%",
        goal_auc=goal_auc,
        goal_auc_pct=f"{goal_auc * 100:.2f}%",
        clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        watch_cmd=f"python scripts/watch_tune_progress.py --dir {out_root}",
        log_file=str(out_root / "tune.log"),
    )

    results = []
    t_start = time.time()
    for idx, preset in enumerate(selected):
        tune_out = out_root / preset["name"] / PAIR / f"tune_fast_{preset['name']}.json"
        write_progress(
            out_root,
            phase="screen",
            total=len(selected),
            completed=idx,
            current_preset=preset["name"],
            best_auc=results[0]["best_auc"] if results else None,
            best_auc_pct=f"{results[0]['best_auc'] * 100:.2f}%" if results else None,
            best_preset=results[0]["preset"] if results else None,
            target_auc=target_auc,
            target_auc_pct=f"{target_auc * 100:.2f}%",
            goal_auc=goal_auc,
            goal_auc_pct=f"{goal_auc * 100:.2f}%",
            clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
            watch_cmd=f"python scripts/watch_tune_progress.py --dir {out_root}",
            log_file=str(out_root / "tune.log"),
        )

        if args.resume and tune_out.exists():
            tune = json.loads(tune_out.read_text(encoding="utf-8"))
            entry = {
                "preset": preset["name"],
                "best_auc": tune["best"]["auc"],
                "best": tune["best"],
                "reached_target": tune["reached_target"],
                "checkpoint_dir": str(tune_out.parent / "run_0"),
                "config": str(out_root / f"screen_{preset['name']}.yaml"),
                "skipped": True,
            }
            results.append(entry)
            results.sort(key=lambda x: x["best_auc"], reverse=True)
            print(f"[{preset['name']}] resume -> {tune['best']['auc']*100:.2f}%", flush=True)
            continue

        cfg = deep_update(base, preset["overrides"])
        cfg["num_runs"] = 1
        cfg["force_retrain"] = True
        cfg["pretrain"]["epochs"] = args.pretrain_epochs
        cfg["classifier"]["epochs"] = args.classifier_epochs
        cfg.setdefault("ood", {})["auto_select"] = False

        cfg_path = out_root / f"screen_{preset['name']}.yaml"
        cfg_path.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

        run_dir = out_root / preset["name"]
        run_cmd([
            sys.executable, "main.py",
            "--pair", PAIR,
            "--config", str(cfg_path),
            "--num-runs", "1",
            "--output-dir", str(run_dir),
        ])

        ckpt_dir = run_dir / PAIR / "run_0"
        cache_dir = run_dir / PAIR / f"score_cache_{preset['name']}"
        run_cmd([
            sys.executable, "scripts/tune_ood_fast.py",
            "--pair", PAIR,
            "--run-id", "0",
            "--checkpoint-dir", str(ckpt_dir),
            "--config", str(cfg_path),
            "--cache-dir", str(cache_dir),
            "--auto-select",
            "--target-auc", str(target_auc),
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
        results.sort(key=lambda x: x["best_auc"], reverse=True)
        print(f"[{preset['name']}] best OOD AUC = {entry['best_auc']*100:.2f}%", flush=True)

    best = results[0]
    best_cfg = yaml.safe_load(Path(best["config"]).read_text(encoding="utf-8"))
    best_cfg = apply_ood_best(best_cfg, best["best"])
    best_cfg["pretrain"]["epochs"] = 80
    best_cfg["classifier"]["epochs"] = 100
    best_cfg["force_retrain"] = True
    best_cfg["num_runs"] = 3
    best_cfg["output_dir"] = "./outputs_clintox_lipo"

    tuned_path = out_root / "tuned_clintox_lipo_best.yaml"
    tuned_path.write_text(yaml.dump(best_cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

    final_cfg_path = ROOT / "configs" / "ldm_v4_clintox_lipo_tuned.yaml"
    final_cfg_path.write_text(yaml.dump(best_cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

    summary = {
        "pair": PAIR,
        "target_auc": target_auc,
        "goal_auc_plus_3pt": goal_auc,
        "clinic_ref": CLINIC_REF,
        "best_preset": best,
        "tuned_config": str(tuned_path),
        "final_config": str(final_cfg_path),
        "all": results,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    summary_path = out_root / "screen_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_progress(
        out_root,
        phase="screen_done",
        total=len(selected),
        completed=len(selected),
        current_preset=None,
        best_auc=best["best_auc"],
        best_auc_pct=f"{best['best_auc'] * 100:.2f}%",
        best_preset=best["preset"],
        target_auc=target_auc,
        target_auc_pct=f"{target_auc * 100:.2f}%",
        goal_auc=goal_auc,
        goal_auc_pct=f"{goal_auc * 100:.2f}%",
        clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        tuned_config=str(tuned_path),
        summary=str(summary_path),
        watch_cmd=f"python scripts/watch_tune_progress.py --dir {out_root}",
        log_file=str(out_root / "tune.log"),
    )

    print(f"\nBest preset: {best['preset']} -> {best['best_auc']*100:.2f}%")
    print(f"Tuned config: {tuned_path}")
    print(f"Final config: {final_cfg_path}")
    print(f"Summary: {summary_path}")

    if args.skip_final_retrain:
        return

    write_progress(
        out_root,
        phase="final_retrain",
        total=len(selected),
        completed=len(selected),
        current_preset="full_80_100",
        best_auc=best["best_auc"],
        best_auc_pct=f"{best['best_auc'] * 100:.2f}%",
        best_preset=best["preset"],
        target_auc=target_auc,
        target_auc_pct=f"{target_auc * 100:.2f}%",
        goal_auc=goal_auc,
        goal_auc_pct=f"{goal_auc * 100:.2f}%",
        clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        tuned_config=str(final_cfg_path),
        watch_cmd=f"python scripts/watch_tune_progress.py --dir {out_root}",
        log_file=str(out_root / "tune.log"),
    )

    run_cmd([
        sys.executable, "main.py",
        "--pair", PAIR,
        "--config", str(final_cfg_path),
        "--num-runs", "3",
        "--output-dir", "outputs_clintox_lipo",
    ])

    final_summary = json.loads((ROOT / "outputs_clintox_lipo" / PAIR / "summary.json").read_text(encoding="utf-8"))
    write_progress(
        out_root,
        phase="done",
        total=len(selected),
        completed=len(selected),
        current_preset=None,
        best_screen_auc=best["best_auc"],
        best_screen_auc_pct=f"{best['best_auc'] * 100:.2f}%",
        best_preset=best["preset"],
        final_auc_mean=final_summary.get("auc_mean"),
        final_auc_pct=final_summary.get("auc_report"),
        goal_auc=goal_auc,
        goal_auc_pct=f"{goal_auc * 100:.2f}%",
        clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        tuned_config=str(final_cfg_path),
        final_summary=str(ROOT / "outputs_clintox_lipo" / PAIR / "summary.json"),
        watch_cmd=f"python scripts/watch_tune_progress.py --dir {out_root}",
        log_file=str(out_root / "tune.log"),
    )

    print(f"\nFinal 3-run result: {final_summary.get('auc_report')}")
    print(f"CLINIC ref: {CLINIC_REF * 100:.2f}%")


if __name__ == "__main__":
    main()
