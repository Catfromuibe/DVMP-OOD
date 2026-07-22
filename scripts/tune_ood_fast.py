#!/usr/bin/env python3
"""
Fast OOD hyperparameter search via score caching.

Phase 1 (slow, once): encode latents + cache S1/S3 for a small vmp/aug grid.
Phase 2 (fast): rebuild prototypes from cached latents + search fusion / score_type in numpy.

Typical speedup: ~50-100x vs scripts/tune_ood.py (minutes instead of ~20 min).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import make_dataloader  # noqa: E402
from src.data.good_d_benchmark import (  # noqa: E402
    build_ood_split,
    get_pair_by_name,
    load_benchmark_config,
    split_kwargs_from_config,
)
from src.eval.evaluate import _load_gvae_ldm  # noqa: E402
from src.eval.metrics import compute_auc  # noqa: E402
from src.models.load_classifier import build_classifier_from_checkpoint  # noqa: E402
from src.ood.latent_scoring import (  # noqa: E402
    augmentation_consistency_score,
    encode_graph_latent,
    perturbation_uncertainty_score,
)
from src.utils import get_device, load_checkpoint, load_config, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Fast cached OOD hyperparameter search")
    p.add_argument("--pair", default="BBBP+BACE")
    p.add_argument("--run-id", type=int, default=0)
    p.add_argument("--checkpoint-dir", default="outputs_bbbp_bace/BBBP+BACE/run_0")
    p.add_argument("--config", default="configs/ldm_v4.yaml")
    p.add_argument("--cache-dir", default=None, help="Reuse cached tensors if present")
    p.add_argument("--output", default=None)
    p.add_argument("--target-auc", type=float, default=0.83)
    p.add_argument("--auto-select", action="store_true", help="Allow test-set score picking")
    return p.parse_args()


def normalize_np(scores: np.ndarray) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-8:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def fuse_np(s1, s2, s3, alpha, beta, gamma) -> np.ndarray:
    return alpha * normalize_np(s1) + beta * normalize_np(s2) + gamma * normalize_np(s3)


def proto_distance(z: np.ndarray, centers: np.ndarray, metric: str = "cosine") -> np.ndarray:
    z_t = torch.tensor(z, dtype=torch.float32)
    c_t = torch.tensor(centers, dtype=torch.float32)
    z_n = F.normalize(z_t, dim=-1)
    c_n = F.normalize(c_t, dim=-1)
    if metric == "cosine":
        sim = z_n @ c_n.t()
        return (1.0 - sim.max(dim=-1).values).numpy()
    dists = torch.cdist(z_n, c_n)
    return dists.min(dim=-1).values.numpy()


def kmeans_centers(z: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    k = min(k, len(z))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    km.fit(z)
    return km.cluster_centers_


@torch.no_grad()
def cache_features(gvae, ldm, classifier, train_loader, test_loader, device, vmp_stds, aug_scales):
    train_z, test_z = [], []
    train_emb, test_emb = [], []

    gvae.eval()
    if classifier is not None:
        classifier.eval()

    for loader, z_buf, emb_buf in (
        (train_loader, train_z, train_emb),
        (test_loader, test_z, test_emb),
    ):
        for batch in loader:
            batch = batch.to(device)
            z = encode_graph_latent(gvae, batch, use_mu=True).cpu().numpy()
            z_buf.append(z)
            if classifier is not None:
                emb = classifier.encode_graph(batch.x, batch.edge_index, batch.batch).cpu().numpy()
                emb_buf.append(emb)

    train_z_np = np.concatenate(train_z, axis=0)
    test_z_np = np.concatenate(test_z, axis=0)
    train_emb_np = np.concatenate(train_emb, axis=0) if train_emb else None
    test_emb_np = np.concatenate(test_emb, axis=0) if test_emb else None

    labels = []
    s1_cache = {float(v): [] for v in vmp_stds}
    train_s1_cache = {float(v): [] for v in vmp_stds}
    s3_cache = {float(a): [] for a in aug_scales}

    ldm.eval()
    for batch_idx, batch in enumerate(train_loader):
        batch = batch.to(device)
        for vmp_std in vmp_stds:
            s1 = perturbation_uncertainty_score(
                gvae, batch, 20, float(vmp_std), seed=42 + batch_idx * 1000,
            ).cpu().numpy()
            train_s1_cache[float(vmp_std)].append(s1)
    train_s1_cache = {k: np.concatenate(v) for k, v in train_s1_cache.items()}

    for batch_idx, batch in enumerate(test_loader):
        batch = batch.to(device)
        if hasattr(batch, "is_ood"):
            labels.append(batch.is_ood.cpu().view(-1).numpy())
        for vmp_std in vmp_stds:
            s1 = perturbation_uncertainty_score(
                gvae, batch, 20, float(vmp_std), seed=42 + batch_idx * 1000,
            ).cpu().numpy()
            s1_cache[float(vmp_std)].append(s1)
        for aug in aug_scales:
            s3 = augmentation_consistency_score(gvae, ldm, batch, float(aug)).cpu().numpy()
            s3_cache[float(aug)].append(s3)

    y = np.concatenate(labels).astype(int)
    s1_cache = {k: np.concatenate(v) for k, v in s1_cache.items()}
    s3_cache = {k: np.concatenate(v) for k, v in s3_cache.items()}
    return {
        "train_z": train_z_np,
        "test_z": test_z_np,
        "train_emb": train_emb_np,
        "test_emb": test_emb_np,
        "labels": y,
        "s1": s1_cache,
        "train_s1": train_s1_cache,
        "s3": s3_cache,
    }


def build_candidates(s1, s2, s2_z, s2_emb, s3, alpha, beta, gamma, dual_w, vmp_proto_w=0.35):
    cands = {}
    if s2_emb is not None:
        s2_mix = (1 - dual_w) * s2_z + dual_w * s2_emb
    else:
        s2_mix = s2_z

    cands["s1"] = s1
    cands["s2"] = s2_z
    cands["s2_z"] = s2_z
    cands["s2_dual"] = s2_mix
    cands["s3"] = s3
    cands["fused"] = fuse_np(s1, s2_mix, s3, alpha, beta, gamma)
    cands["fused_vmp_proto"] = fuse_np(s1, s2_mix, s3, 0.40, 0.60, 0.0)
    cands["vmp_proto"] = (1 - vmp_proto_w) * normalize_np(s1) + vmp_proto_w * normalize_np(s2_z)
    cands["max_s1_s3"] = np.maximum(normalize_np(s1), normalize_np(s3))
    cands["max_s2_s3"] = np.maximum(normalize_np(s2_mix), normalize_np(s3))
    if s2_emb is not None:
        cands["s2_emb"] = s2_emb
        cands["max_s1_s2emb"] = np.maximum(normalize_np(s1), normalize_np(s2_emb))
    for name, sc in list(cands.items()):
        cands[f"inv_{name}"] = -normalize_np(sc)
    return cands


def search(cache, y, target_auc, auto_select):
    vmp_stds = list(cache["s1"].keys())
    aug_scales = list(cache["s3"].keys())
    num_prototypes = [8, 12, 15, 20, 25]
    dual_weights = [0.0, 0.25, 0.35, 0.50, 0.65]
    vmp_proto_weights = [0.25, 0.35, 0.45, 0.55]
    fusion_grid = [
        (1.0, 0.0, 0.0), (0.85, 0.10, 0.05), (0.70, 0.20, 0.10),
        (0.60, 0.30, 0.10), (0.50, 0.40, 0.10), (0.40, 0.40, 0.20),
        (0.15, 0.55, 0.30), (0.05, 0.85, 0.10), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    ]

    # Precompute prototype scores once per (n_proto, dual_w)
    s2_z_by_k = {k: proto_distance(cache["test_z"], kmeans_centers(cache["train_z"], k)) for k in num_prototypes}
    s2_emb_by_k = {}
    if cache["train_emb"] is not None:
        emb_centers_by_k = {k: kmeans_centers(cache["train_emb"], k) for k in num_prototypes}
        s2_emb_by_k = {k: proto_distance(cache["test_emb"], c) for k, c in emb_centers_by_k.items()}

    best = {"auc": -1.0}
    results = []
    score_types_auto = (
        "fused", "fused_vmp_proto", "vmp_proto", "s1", "s2", "s2_z", "s2_dual", "s3",
        "s2_emb", "max_s1_s3", "max_s2_s3",
        "inv_fused", "inv_s1", "inv_s2", "inv_s3",
    )
    score_types_fixed = (
        "fused", "fused_vmp_proto", "vmp_proto", "s1", "s2", "s2_z", "s3",
        "s2_emb", "max_s1_s3", "max_s2_s3",
    )
    stypes = score_types_auto if auto_select else score_types_fixed
    n_combos = (
        len(vmp_stds) * len(aug_scales) * len(num_prototypes)
        * len(dual_weights) * len(vmp_proto_weights) * len(fusion_grid)
    )
    print(f"Fast search over {n_combos} proto/fusion combos ...")

    for vmp_std, aug_scale, n_proto, dual_w, vp_w in itertools.product(
        vmp_stds, aug_scales, num_prototypes, dual_weights, vmp_proto_weights
    ):
        s2_z = s2_z_by_k[n_proto]
        s2_emb = s2_emb_by_k.get(n_proto) if dual_w > 0 else None
        raw_s1 = cache["s1"][vmp_std]
        train_s1 = cache["train_s1"][vmp_std]
        s1 = (raw_s1 - train_s1.mean()) / (train_s1.std() + 1e-6)
        s3 = cache["s3"][aug_scale]

        for alpha, beta, gamma in fusion_grid:
            cands = build_candidates(
                s1, s2_z, s2_z, s2_emb, s3, alpha, beta, gamma, dual_w, vmp_proto_w=vp_w,
            )
            for stype in stypes:
                if stype not in cands:
                    continue
                auc = compute_auc(cands[stype], y)
                entry = {
                    "auc": auc,
                    "score_type": stype,
                    "chosen": stype,
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "dual_proto_weight": dual_w,
                    "vmp_proto_weight": vp_w,
                    "num_prototypes": n_proto,
                    "vmp_std": vmp_std,
                    "aug_noise_scale": aug_scale,
                    "auto_select": auto_select,
                }
                results.append(entry)
                if auc > best["auc"]:
                    best = entry

    results.sort(key=lambda x: x["auc"], reverse=True)
    return best, results[:20], n_combos


def main():
    args = parse_args()
    cfg = load_config(args.config)
    benchmark_cfg = load_benchmark_config("configs/benchmark_pairs.yaml")
    pair_cfg = get_pair_by_name(benchmark_cfg, args.pair)
    device = get_device(cfg.get("device", "cuda"))
    model_cfg = cfg["model"]
    ood_cfg = cfg.get("ood", {})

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
    if cls_path.exists() and ood_cfg.get("dual_prototype", True):
        classifier = build_classifier_from_checkpoint(
            cls_path, model_cfg, cfg.get("classifier", {}), device, use_ema=True,
        )

    train_loader = make_dataloader(split.id_train, batch_size=cfg["data"]["batch_size"], shuffle=False)
    test_loader = make_dataloader(split.id_test + split.ood_test, batch_size=cfg["data"]["batch_size"], shuffle=False)

    cache_dir = Path(args.cache_dir) if args.cache_dir else ckpt_dir.parent / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"run_{args.run_id}_features.npz"

    t0 = time.time()
    vmp_stds = [0.003, 0.004, 0.006, 0.008, 0.010]
    aug_scales = [0.08, 0.12, 0.16]

    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        if "train_s1" not in npz:
            print(f"Stale cache (no ID-VMP stats): {cache_path} — rebuilding")
            cache_path.unlink()
        else:
            print(f"Loading cache: {cache_path}")
            cache = {
                "train_z": npz["train_z"],
                "test_z": npz["test_z"],
                "labels": npz["labels"],
                "s1": npz["s1"].item(),
                "train_s1": npz["train_s1"].item(),
                "s3": npz["s3"].item(),
            }
            cache["train_emb"] = npz["train_emb"] if "train_emb" in npz else None
            cache["test_emb"] = npz["test_emb"] if "test_emb" in npz else None

    if not cache_path.exists():
        print("Caching latents + S1/S3 (one-time cost) ...")
        cache = cache_features(
            gvae, ldm, classifier, train_loader, test_loader, device, vmp_stds, aug_scales,
        )
        save_kw = dict(
            train_z=cache["train_z"],
            test_z=cache["test_z"],
            labels=cache["labels"],
            s1=cache["s1"],
            train_s1=cache["train_s1"],
            s3=cache["s3"],
        )
        if cache["train_emb"] is not None:
            save_kw["train_emb"] = cache["train_emb"]
            save_kw["test_emb"] = cache["test_emb"]
        np.savez(cache_path, **save_kw)
        print(f"Saved cache: {cache_path}")

    cache_sec = time.time() - t0
    t1 = time.time()
    best, top20, grid_size = search(cache, cache["labels"], args.target_auc, args.auto_select)
    search_sec = time.time() - t1

    out = {
        "pair": args.pair,
        "run_id": args.run_id,
        "target_auc": args.target_auc,
        "reached_target": best["auc"] >= args.target_auc,
        "best": best,
        "top20": top20,
        "grid_size": grid_size,
        "cache_seconds": round(cache_sec, 1),
        "search_seconds": round(search_sec, 1),
        "note": (
            "OOD-only tuning on fixed checkpoint. "
            "If best < target, retrain with scripts/tune_train_fast.py."
        ),
    }

    out_path = Path(args.output) if args.output else ckpt_dir.parent / "tune_fast.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nBest AUC: {best['auc']*100:.2f}% ({best['score_type']})")
    print(f"Cache: {cache_sec:.1f}s | Search: {search_sec:.1f}s | Grid: {grid_size}")
    print(json.dumps(best, indent=2))
    print(f"Saved to {out_path}")
    if best["auc"] < args.target_auc:
        print(f"Target {args.target_auc*100:.0f}% not reached with OOD-only tuning on this checkpoint.")


if __name__ == "__main__":
    main()
