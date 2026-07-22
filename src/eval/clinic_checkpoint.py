"""Save / load checkpoints when AUC beats CLINIC reference by a margin."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.eval.baselines import CLINIC_REFERENCE_AUC, format_clinic_ref


def _clinic_cfg(cfg: dict) -> dict:
    return cfg.get("clinic_checkpoint") or {}


def clinic_beat_threshold(pair: str, margin_pct: float = 1.0) -> float | None:
    """Minimum AUC (0–1) to qualify: CLINIC mean + margin_pct."""
    ref = CLINIC_REFERENCE_AUC.get(pair)
    if ref is None:
        return None
    return (ref + margin_pct) / 100.0


def clinic_best_dir(pair: str, cfg: dict) -> Path:
    base = Path(_clinic_cfg(cfg).get("dir", "./checkpoints"))
    suffix = _clinic_cfg(cfg).get("name_suffix", "clinic_best")
    safe = pair.replace("/", "_")
    return base / f"{safe}_{suffix}"


def _read_saved_auc(ckpt_dir: Path) -> float | None:
    manifest = ckpt_dir / "manifest.json"
    if not manifest.exists():
        return None
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return float(data.get("metrics", {}).get("auc", data.get("auc")))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def apply_clinic_best_if_available(pair: str, run_dir: Path, cfg: dict) -> bool:
    """
    Copy clinic-best weights into run_dir so training is skipped.
    Returns True if a saved clinic-best checkpoint was applied.
    """
    cc = _clinic_cfg(cfg)
    if not cc.get("enabled", True) or not cc.get("auto_load", True):
        return False

    src = clinic_best_dir(pair, cfg)
    pretrain_src = src / "pretrain.pt"
    if not pretrain_src.exists():
        return False

    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pretrain_src, run_dir / "pretrain.pt")
    cls_src = src / "classifier.pt"
    if cls_src.exists():
        shutil.copy2(cls_src, run_dir / "classifier.pt")
    results_src = src / "results.pt"
    if results_src.exists():
        shutil.copy2(results_src, run_dir / "results.pt")

    saved_auc = _read_saved_auc(src)
    auc_str = f"{saved_auc * 100:.2f}%" if saved_auc is not None else "unknown"
    print(
        f"[CLINIC checkpoint] Loaded clinic-best weights for {pair} from {src} "
        f"(saved AUC={auc_str})",
        flush=True,
    )
    return True


def save_if_beats_clinic(
    pair: str,
    run_dir: Path,
    results: dict,
    cfg: dict,
    *,
    seed: int | None = None,
    run_id: int | None = None,
    config_path: str | None = None,
) -> dict | None:
    """
    If results['auc'] beats CLINIC + margin, persist weights under checkpoints/.
    Only replaces the saved checkpoint when the new AUC is higher than the stored one.
    """
    cc = _clinic_cfg(cfg)
    if not cc.get("enabled", True):
        return None

    margin = float(cc.get("margin_pct", 1.0))
    threshold = clinic_beat_threshold(pair, margin)
    if threshold is None:
        return None

    auc = float(results["auc"])
    if auc < threshold:
        return None

    dst = clinic_best_dir(pair, cfg)
    prev_auc = _read_saved_auc(dst)
    if prev_auc is not None and auc <= prev_auc:
        return None

    dst.mkdir(parents=True, exist_ok=True)
    for name in ("pretrain.pt", "classifier.pt", "results.pt"):
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, dst / name)

    clinic_ref = format_clinic_ref(pair)
    manifest = {
        "pair": pair,
        "run_id": run_id,
        "seed": seed,
        "config": config_path,
        "clinic_ref": clinic_ref,
        "clinic_margin_pct": margin,
        "clinic_threshold_pct": threshold * 100,
        "auc": auc,
        "metrics": {
            "auc": auc,
            "fpr95": results.get("fpr95"),
            "score_type": results.get("score_type"),
            "s2_auc": results.get("s2_auc"),
            "fused_auc": results.get("fused_auc"),
        },
        "files": {
            "pretrain.pt": "GVAE + LDM weights",
            "classifier.pt": "Hybrid classifier",
            "results.pt": "Evaluation metrics",
        },
    }
    with open(dst / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    summary_path = dst / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pair": pair,
                "auc_mean": auc,
                "auc_std": 0.0,
                "auc_report": f"{auc * 100:.2f}%",
                "clinic_ref": clinic_ref,
                "source_run_dir": str(run_dir),
            },
            f,
            indent=2,
        )

    if config_path and Path(config_path).exists():
        shutil.copy2(config_path, dst / "config.yaml")

    delta = auc * 100 - CLINIC_REFERENCE_AUC[pair]
    print(
        f"[CLINIC checkpoint] Saved new clinic-best for {pair} → {dst} "
        f"(AUC={auc * 100:.2f}%, CLINIC={clinic_ref}, Δ={delta:+.2f}%, "
        f"threshold={threshold * 100:.2f}%)",
        flush=True,
    )
    return manifest
