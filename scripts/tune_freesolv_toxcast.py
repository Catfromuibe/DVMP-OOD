#!/usr/bin/env python3
"""FreeSolv+ToxCast v4 full-epoch screen + OOD tune + final 3-run eval."""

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
PAIR = "FreeSolv+ToxCast"
CLINIC_REF = 0.82

PRESETS = [
    {"name": "baseline", "overrides": {}},
    {
        "name": "vmp_heavy",
        "overrides": {
            "ood": {
                "alpha": 0.65,
                "beta": 0.20,
                "gamma": 0.15,
                "vmp_proto_weight": 0.58,
                "vmp_std": 0.004,
                "score_type": "vmp_proto",
            },
            "classifier": {"supervised_weight": 0.06, "emb_consistency_weight": 0.48},
        },
    },
    {
        "name": "s1_cls_heavy",
        "overrides": {
            "ood": {
                "alpha": 0.72,
                "beta": 0.18,
                "gamma": 0.10,
                "vmp_proto_weight": 0.50,
                "vmp_std": 0.005,
            },
            "classifier": {
                "supervised_weight": 0.04,
                "emb_consistency_weight": 0.55,
                "view_dropout": 0.08,
            },
        },
    },
    {
        "name": "dual_emb_heavy",
        "overrides": {
            "ood": {
                "dual_proto_weight": 0.55,
                "beta": 0.45,
                "gamma": 0.20,
                "num_prototypes": 18,
                "vmp_proto_weight": 0.40,
            },
            "classifier": {"emb_consistency_weight": 0.58, "supervised_weight": 0.05},
        },
    },
    {
        "name": "mss_nbr",
        "overrides": {
            "loss": {
                "mss_weight": 4.5,
                "neighborhood_weight": 0.72,
                "latent_mss_weights": [0.35, 0.65],
                "unsupervised_consistency_weight": 0.32,
            },
            "classifier": {"supervised_weight": 0.05},
            "ood": {"alpha": 0.55, "beta": 0.30, "gamma": 0.15},
        },
    },
    {
        "name": "s3_aug_heavy",
        "overrides": {
            "loss": {"aug_consistency_weight": 0.58, "diff_weight": 0.65},
            "ood": {"gamma": 0.32, "aug_noise_scale": 0.14, "alpha": 0.50, "beta": 0.30},
        },
    },
    {
        "name": "unsup_domain",
        "overrides": {
            "loss": {
                "unsupervised_consistency_weight": 0.38,
                "consistency_weight": 0.12,
                "aug_label_consistency_weight": 0.08,
                "cluster_num": 14,
            },
            "classifier": {"supervised_weight": 0.04, "emb_consistency_weight": 0.52},
            "ood": {"alpha": 0.60, "beta": 0.25, "gamma": 0.15},
        },
    },
    {
        "name": "balanced",
        "overrides": {
            "loss": {
                "mss_weight": 4.0,
                "neighborhood_weight": 0.65,
                "aug_consistency_weight": 0.52,
                "unsupervised_consistency_weight": 0.28,
            },
            "classifier": {"supervised_weight": 0.06, "emb_consistency_weight": 0.48},
            "ood": {
                "dual_proto_weight": 0.45,
                "alpha": 0.50,
                "beta": 0.35,
                "gamma": 0.15,
                "vmp_proto_weight": 0.45,
            },
        },
    },
]


def parse_args():
    p = argparse.ArgumentParser(description="Full-epoch screen + tune FreeSolv+ToxCast")
    p.add_argument("--base-config", default="configs/ldm_v4_freesolv_toxcast.yaml")
    p.add_argument("--output-dir", default="outputs_freesolv_toxcast_tune")
    p.add_argument("--pretrain-epochs", type=int, default=80)
    p.add_argument("--classifier-epochs", type=int, default=100)
    p.add_argument("--target-auc", type=float, default=CLINIC_REF)
    p.add_argument("--presets", default=None, help="Comma-separated preset names")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-final", action="store_true", help="Skip final 3-run eval")
    return p.parse_args()


def deep_update(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for section, values in overrides.items():
        out.setdefault(section, {}).update(values)
    return out


def write_progress(out_root: Path, **payload) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    data = {"updated_at": datetime.now(timezone.utc).isoformat(), "pair": PAIR, **payload}
    (out_root / "progress.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    line = (
        f"[{data['updated_at']}] phase={payload.get('phase', '?')} "
        f"preset={payload.get('current_preset', '-')} "
        f"done={payload.get('completed', 0)}/{payload.get('total', '?')} "
        f"best={payload.get('best_auc_pct', '-')} "
        f"target={payload.get('target_auc_pct', '-')}\n"
    )
    with (out_root / "progress.log").open("a", encoding="utf-8") as f:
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

    selected = PRESETS
    if args.presets:
        names = {n.strip() for n in args.presets.split(",")}
        selected = [p for p in PRESETS if p["name"] in names]

    write_progress(
        out_root,
        phase="starting",
        total=len(selected),
        completed=0,
        target_auc=args.target_auc,
        target_auc_pct=f"{args.target_auc * 100:.2f}%",
        clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        watch_cmd=f"python scripts/watch_tune_progress.py --dir {out_root}",
        log_file=str(out_root / "tune.log"),
    )

    results = []
    t_start = time.time()
    for idx, preset in enumerate(selected):
        tune_out = out_root / preset["name"] / PAIR / f"tune_{preset['name']}.json"
        write_progress(
            out_root,
            phase="screen",
            total=len(selected),
            completed=idx,
            current_preset=preset["name"],
            best_auc=results[0]["best_auc"] if results else None,
            best_auc_pct=f"{results[0]['best_auc'] * 100:.2f}%" if results else None,
            best_preset=results[0]["preset"] if results else None,
            target_auc=args.target_auc,
            target_auc_pct=f"{args.target_auc * 100:.2f}%",
            clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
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
        results.sort(key=lambda x: x["best_auc"], reverse=True)
        write_progress(
            out_root,
            phase="screen",
            total=len(selected),
            completed=idx + 1,
            current_preset=preset["name"],
            best_auc=results[0]["best_auc"],
            best_auc_pct=f"{results[0]['best_auc'] * 100:.2f}%",
            best_preset=results[0]["preset"],
            target_auc=args.target_auc,
            target_auc_pct=f"{args.target_auc * 100:.2f}%",
            clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        )
        print(f"[{preset['name']}] best OOD AUC = {entry['best_auc']*100:.2f}%", flush=True)

    best = results[0]
    best_cfg = yaml.safe_load(Path(best["config"]).read_text(encoding="utf-8"))
    best_cfg = apply_ood_best(best_cfg, best["best"])
    best_cfg["pretrain"]["epochs"] = args.pretrain_epochs
    best_cfg["classifier"]["epochs"] = args.classifier_epochs
    best_cfg["force_retrain"] = True
    best_cfg["num_runs"] = 3
    best_cfg["output_dir"] = "./outputs_ldm_v4_freesolv_toxcast"

    tuned_path = out_root / "tuned_freesolv_toxcast_best.yaml"
    tuned_path.write_text(yaml.dump(best_cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

    final_cfg_path = ROOT / "configs" / "ldm_v4_freesolv_toxcast_tuned.yaml"
    final_cfg_path.write_text(yaml.dump(best_cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

    summary = {
        "pair": PAIR,
        "target_auc": args.target_auc,
        "clinic_ref": CLINIC_REF,
        "pretrain_epochs": args.pretrain_epochs,
        "classifier_epochs": args.classifier_epochs,
        "best_preset": best,
        "tuned_config": str(tuned_path),
        "final_config": str(final_cfg_path),
        "all": results,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    (out_root / "screen_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nBest preset: {best['preset']} -> {best['best_auc']*100:.2f}%")
    print(f"Final config: {final_cfg_path}")

    if args.skip_final:
        write_progress(out_root, phase="screen_done", best_preset=best["preset"],
                       best_auc_pct=f"{best['best_auc'] * 100:.2f}%")
        return

    write_progress(out_root, phase="final_3run", best_preset=best["preset"],
                   best_auc_pct=f"{best['best_auc'] * 100:.2f}%")
    run_cmd([
        sys.executable, "main.py",
        "--pair", PAIR,
        "--config", str(final_cfg_path),
        "--num-runs", "3",
        "--output-dir", "outputs_ldm_v4_freesolv_toxcast",
    ])
    final = json.loads(
        (ROOT / "outputs_ldm_v4_freesolv_toxcast" / PAIR / "summary.json").read_text(encoding="utf-8")
    )
    write_progress(
        out_root,
        phase="done",
        best_preset=best["preset"],
        best_screen_auc_pct=f"{best['best_auc'] * 100:.2f}%",
        final_auc_report=final.get("auc_report"),
        clinic_ref_pct=f"{CLINIC_REF * 100:.2f}%",
        final_summary=str(ROOT / "outputs_ldm_v4_freesolv_toxcast" / PAIR / "summary.json"),
    )
    print(f"\nFinal 3-run: {final.get('auc_report')}  (CLINIC {CLINIC_REF*100:.2f}%)")


if __name__ == "__main__":
    main()
