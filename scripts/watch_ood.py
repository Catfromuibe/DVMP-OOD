#!/usr/bin/env python3
"""Stream OOD detection decisions to the terminal, one graph at a time."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import get_graph_label, make_dataloader
from src.data.good_d_benchmark import (
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.evaluate import _load_gvae_ldm
from src.models.load_classifier import build_classifier_from_checkpoint
from src.ood.detector import DVMP
from src.utils import get_device, load_checkpoint, load_config, set_seed


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def _bar(value: float, width: int = 20) -> str:
    value = max(0.0, min(1.0, float(value)))
    filled = int(round(value * width))
    return "█" * filled + "░" * (width - filled)


def _threshold_from_id_train(detector: DVMP, train_loader) -> tuple[float, str]:
    train_scores = detector.collect_all_scores(train_loader)
    s2 = train_scores["s2"].numpy()
    thr = float(s2.max())
    return thr, "max(ID_train S2)"


def parse_args():
    p = argparse.ArgumentParser(description="Watch OOD detection graph-by-graph")
    p.add_argument("--pair", default="PTC-MR+MUTAG")
    p.add_argument("--checkpoint", default="checkpoints/PTC-MR+MUTAG_v3plus_trial_run0")
    p.add_argument("--config", default="configs/ldm_v4.yaml")
    p.add_argument("--benchmark", default="configs/benchmark_pairs.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--delay", type=float, default=0.35, help="Seconds between graphs")
    p.add_argument("--device", default=None)
    p.add_argument("--auto-select", action="store_true", help="Pick best score on test (default: off)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(args.seed)
    device = get_device(args.device or cfg.get("device", "cuda"))

    benchmark = load_benchmark_config(args.benchmark)
    pair = get_pair_by_name(benchmark, args.pair)
    split = build_ood_split(
        pair,
        root=cfg["data"]["root"],
        seed=args.seed,
        **split_kwargs_from_config(cfg["data"]),
    )

    ckpt_dir = Path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_dir / "pretrain.pt", map_location=device)
    gvae, ldm = _load_gvae_ldm(ckpt, cfg["model"], cfg["diffusion"], device)
    classifier = None
    cls_path = ckpt_dir / "classifier.pt"
    if cls_path.exists():
        classifier = build_classifier_from_checkpoint(
            cls_path, cfg["model"], cfg["classifier"], device, use_ema=True,
        )

    ood_cfg = cfg["ood"]
    train_loader = make_dataloader(split.id_train, batch_size=32, shuffle=False)
    test_graphs = split.id_test + split.ood_test

    detector = DVMP(
        gvae=gvae,
        ldm=ldm,
        classifier=classifier,
        device=device,
        latent_dim=cfg["model"]["latent_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_prototypes=ood_cfg.get("num_prototypes", 12),
        num_classes=max(split.num_classes, 2),
        prototype_mode=ood_cfg.get("prototype_mode", "kmeans"),
        vmp_samples=ood_cfg.get("vmp_samples", 20),
        vmp_std=ood_cfg.get("vmp_std", 0.004),
        aug_noise_scale=ood_cfg.get("aug_noise_scale", 0.12),
        prototype_metric=ood_cfg.get("prototype_metric", "cosine"),
        alpha=ood_cfg.get("alpha", 0.05),
        beta=ood_cfg.get("beta", 0.85),
        gamma=ood_cfg.get("gamma", 0.10),
        dual_prototype=ood_cfg.get("dual_prototype", True),
        dual_proto_weight=ood_cfg.get("dual_proto_weight", 0.35),
        auto_select=args.auto_select,
    )

    print(_c("=" * 72, "1;36"))
    print(_c(f"  OOD 实时检测  |  pair={args.pair}  seed={args.seed}", "1;36"))
    print(_c(f"  checkpoint: {ckpt_dir}", "36"))
    print(_c(f"  ID train={len(split.id_train)}  ID test={len(split.id_test)}  OOD test={len(split.ood_test)}", "36"))
    print(_c("=" * 72, "1;36"))
    print("正在拟合 prototype ...", flush=True)
    detector.fit_prototypes(train_loader)
    threshold, thr_name = _threshold_from_id_train(detector, train_loader)
    print(f"决策阈值: S2 > {threshold:.6f}  ({thr_name})\n", flush=True)

    correct = 0
    total = len(test_graphs)

    for idx, graph in enumerate(test_graphs):
        is_ood = bool(getattr(graph, "is_ood", torch.tensor([0])).item())
        gt = "OOD" if is_ood else "ID"
        gt_color = "31" if is_ood else "32"

        batch = Batch.from_data_list([graph]).to(device)
        out = detector.score_batch(batch)
        s1 = float(out["s1"][0])
        s2 = float(out["s2"][0])
        s2_z = float(out["s2_z"][0])
        s3 = float(out["s3"][0])
        s2_emb = float(out["s2_emb"][0]) if out["s2_emb"] is not None else None

        pred_ood = s2 > threshold
        pred = "OOD" if pred_ood else "ID"
        ok = pred_ood == is_ood
        correct += int(ok)

        cls_line = ""
        if classifier is not None:
            with torch.no_grad():
                logits = classifier(batch)
                prob = torch.softmax(logits, dim=-1)[0]
                pred_cls = int(prob.argmax().item())
                cls_line = f"  classifier: class={pred_cls}  prob={prob[pred_cls].item():.3f}"

        graph_label = get_graph_label(graph)
        label_str = f"label={graph_label}" if graph_label is not None else "label=?"
        status = _c("✓", "32") if ok else _c("✗", "31")

        print(
            f"[{idx + 1:02d}/{total}] graph#{idx:03d}  "
            f"nodes={graph.num_nodes:3d} edges={graph.num_edges:3d}  {label_str}",
            flush=True,
        )
        print(
            f"  GT={_c(gt, gt_color)}  PRED={_c(pred, '31' if pred_ood else '32')}  {status}",
            flush=True,
        )
        print(f"  S1={s1:.6f}  {_bar(s1)}", flush=True)
        print(f"  S2={s2:.6f}  {_bar(s2)}  (z={s2_z:.6f}" + (f", emb={s2_emb:.6f})" if s2_emb is not None else ")"), flush=True)
        print(f"  S3={s3:.6f}  {_bar(s3)}", flush=True)
        if cls_line:
            print(cls_line, flush=True)
        print(flush=True)

        if args.delay > 0 and idx + 1 < total:
            time.sleep(args.delay)

    acc = correct / total if total else 0.0
    print(_c("=" * 72, "1;36"))
    print(_c(f"  完成: {correct}/{total} 正确  (阈值分类准确率 {acc * 100:.1f}%)", "1;33"))
    print(_c("  说明: 决策规则 = S2 > max(ID_train S2); AUROC 用全体分数排序计算", "36"))
    print(_c("=" * 72, "1;36"), flush=True)


if __name__ == "__main__":
    main()
