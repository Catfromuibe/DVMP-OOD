#!/usr/bin/env python3
"""Live dashboard for ClinTox+LIPO (or any) tune screen progress."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def _bar(ratio: float, width: int = 28) -> str:
    ratio = max(0.0, min(1.0, ratio))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def render(progress: dict, log_tail: list[str]) -> str:
    lines = []
    lines.append(_c("=" * 72, "1;36"))
    lines.append(_c(f"  ClinTox+LIPO 调参进度  |  phase={progress.get('phase', '?')}", "1;36"))
    lines.append(_c("=" * 72, "1;36"))

    total = progress.get("total") or 1
    done = progress.get("completed") or 0
    lines.append(f"  进度: {_bar(done / total)}  {done}/{total} presets")
    if progress.get("current_preset"):
        lines.append(f"  当前: {progress['current_preset']}")

    lines.append("")
    lines.append(f"  当前最佳 (screen): {progress.get('best_auc_pct', '—')}  preset={progress.get('best_preset', '—')}")
    lines.append(f"  +3pt 目标:         {progress.get('goal_auc_pct', '—')}")
    lines.append(f"  CLINIC 参考:       {progress.get('clinic_ref_pct', '71.31%')}")

    if progress.get("final_auc_pct"):
        lines.append(f"  最终 3-run:        {progress['final_auc_pct']}")

    lines.append("")
    lines.append(f"  更新: {progress.get('updated_at', '—')}")
    if progress.get("tuned_config"):
        lines.append(f"  配置: {progress['tuned_config']}")
    if progress.get("final_summary"):
        lines.append(f"  结果: {progress['final_summary']}")

    if log_tail:
        lines.append("")
        lines.append(_c("  最近日志:", "36"))
        for row in log_tail[-8:]:
            lines.append(f"    {row.rstrip()}")

    lines.append(_c("=" * 72, "1;36"))
    lines.append("  Ctrl+C 退出监控（后台任务不受影响）")
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="Watch hyperparameter tuning progress")
    p.add_argument("--dir", default="outputs_clintox_lipo_tune", help="Tune output directory")
    p.add_argument("--interval", type=float, default=3.0, help="Refresh seconds")
    p.add_argument("--once", action="store_true", help="Print once and exit")
    return p.parse_args()


def main():
    args = parse_args()
    tune_dir = Path(args.dir)
    if not tune_dir.is_absolute():
        tune_dir = ROOT / tune_dir

    progress_path = tune_dir / "progress.json"
    log_path = tune_dir / "progress.log"
    tune_log = tune_dir / "tune.log"

    if not progress_path.exists() and not args.once:
        print(f"等待 {progress_path} ...", flush=True)
        while not progress_path.exists():
            time.sleep(1.0)

    while True:
        progress = {}
        if progress_path.exists():
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                progress = {"phase": "loading"}

        log_tail = []
        if log_path.exists():
            log_tail = log_path.read_text(encoding="utf-8").splitlines()
        elif tune_log.exists():
            log_tail = tune_log.read_text(encoding="utf-8").splitlines()[-12:]

        if sys.stdout.isatty():
            os.system("clear" if os.name != "nt" else "cls")
        print(render(progress, log_tail), flush=True)

        if args.once or progress.get("phase") == "done":
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
