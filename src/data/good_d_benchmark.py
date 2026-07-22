"""Benchmark splits for graph-level OOD detection (v3 native loading + random OOD sample)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import yaml
from torch_geometric.data import Data

from .dataset import (
    align_edge_attributes,
    align_node_features,
    cast_graph_tensors,
    ensure_node_features,
    get_graph_label,
    load_raw_dataset,
)


@dataclass
class OODSplit:
    """Train/test split for one ID/OOD dataset pair."""

    pair_name: str
    id_name: str
    ood_name: str
    id_train: list[Data]
    id_test: list[Data]
    ood_test: list[Data]
    num_classes: int


def load_benchmark_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_kwargs_from_config(data_cfg: dict) -> dict:
    return {"id_train_ratio": data_cfg.get("id_train_ratio", 0.9)}


def _id_train_test_split(n: int, train_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """90/10 ID split with seeded shuffle."""
    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=gen).tolist()
    n_train = int(n * train_ratio)
    return indices[:n_train], indices[n_train:]


def _sample_ood_graphs(ood_graphs: list[Data], n_ood: int, seed: int) -> list[Data]:
    """Randomly sample n_ood graphs from the OOD dataset (v3 default)."""
    n_ood = min(n_ood, len(ood_graphs))
    gen = torch.Generator().manual_seed(seed + 1)
    pick = torch.randperm(len(ood_graphs), generator=gen)[:n_ood].tolist()
    return [ood_graphs[i] for i in pick]


def _mark_id_ood(graphs: list[Data], is_ood: bool) -> None:
    for g in graphs:
        g.is_id = torch.tensor([0 if is_ood else 1])
        g.is_ood = torch.tensor([1 if is_ood else 0])


def _strip_task_labels(graphs: list[Data]) -> None:
    """Drop task labels on eval graphs so ID/OOD sets from different OGB tasks can batch."""
    for g in graphs:
        g.y = None


def build_ood_split(
    pair_cfg: dict,
    root: str = "./data",
    id_train_ratio: float = 0.9,
    seed: int = 42,
    max_ood_test: Optional[int] = None,
) -> OODSplit:
    """
    v3 split protocol:
      - 90% ID train / 10% ID test: seeded shuffle
      - OOD test: random sample of n graphs (n = |ID test|), same seed family
    Native PyG node/edge features are preserved.
    """
    id_cfg = pair_cfg["id"]
    ood_cfg = pair_cfg["ood"]

    id_dataset = ensure_node_features(load_raw_dataset(id_cfg["name"], id_cfg["source"], root))
    ood_dataset = ensure_node_features(load_raw_dataset(ood_cfg["name"], ood_cfg["source"], root))

    id_graphs = [cast_graph_tensors(id_dataset[i].clone()) for i in range(len(id_dataset))]
    ood_graphs = [cast_graph_tensors(ood_dataset[i].clone()) for i in range(len(ood_dataset))]

    train_idx, test_idx = _id_train_test_split(len(id_graphs), id_train_ratio, seed)
    id_train = [id_graphs[i] for i in train_idx]
    id_test = [id_graphs[i] for i in test_idx]

    n_ood = len(id_test) if max_ood_test is None else min(max_ood_test, len(id_test))
    ood_test = _sample_ood_graphs(ood_graphs, n_ood, seed)

    _mark_id_ood(id_train, is_ood=False)
    _mark_id_ood(id_test, is_ood=False)
    _mark_id_ood(ood_test, is_ood=True)
    _strip_task_labels(id_test)
    _strip_task_labels(ood_test)

    all_graphs = id_train + id_test + ood_test
    align_node_features(all_graphs)
    align_edge_attributes(all_graphs)

    labels = [get_graph_label(g) for g in id_train if get_graph_label(g) is not None]
    num_classes = max(labels) + 1 if labels else getattr(id_dataset, "_num_classes", getattr(id_dataset, "num_classes", 1)) or 1

    return OODSplit(
        pair_name=pair_cfg.get("name", f"{id_cfg['name']}+{ood_cfg['name']}"),
        id_name=id_cfg["name"],
        ood_name=ood_cfg["name"],
        id_train=id_train,
        id_test=id_test,
        ood_test=ood_test,
        num_classes=num_classes,
    )


def get_pair_by_name(config: dict, pair_name: str) -> dict:
    for pair in config["pairs"]:
        if pair["name"] == pair_name:
            return pair
    available = [p["name"] for p in config["pairs"]]
    raise ValueError(f"Unknown pair '{pair_name}'. Available: {available}")


def build_anomaly_split(
    dataset_name: str,
    root: str = "./data",
    seed: int = 42,
    train_ratio: float = 0.9,
) -> OODSplit:
    """Anomaly detection split: minority/anomalous class as OOD, majority as ID train."""
    from .tox21_anomaly import TOX21_ANOMALY_NAMES, build_tox21_anomaly_split

    if dataset_name in TOX21_ANOMALY_NAMES:
        return build_tox21_anomaly_split(dataset_name, root=root, seed=seed)

    dataset = ensure_node_features(load_raw_dataset(dataset_name, "tu", root))
    graphs = [cast_graph_tensors(dataset[i].clone()) for i in range(len(dataset))]
    labels = [get_graph_label(g) for g in graphs]

    if any(l is None for l in labels):
        raise ValueError(f"Dataset {dataset_name} has missing labels for anomaly split.")

    from collections import Counter

    counts = Counter(labels)
    anomaly_label = min(counts, key=counts.get)

    normal = [g for g, l in zip(graphs, labels) if l != anomaly_label]
    anomaly = [g for g, l in zip(graphs, labels) if l == anomaly_label]

    train_idx, test_idx = _id_train_test_split(len(normal), train_ratio, seed)
    id_train = [normal[i] for i in train_idx]
    id_test = [normal[i] for i in test_idx]
    ood_test = anomaly

    _mark_id_ood(id_train, is_ood=False)
    _mark_id_ood(id_test, is_ood=False)
    _mark_id_ood(ood_test, is_ood=True)
    all_graphs = id_train + id_test + ood_test
    align_node_features(all_graphs)
    align_edge_attributes(all_graphs)

    return OODSplit(
        pair_name=f"anomaly_{dataset_name}",
        id_name=dataset_name,
        ood_name=f"{dataset_name}_anomaly",
        id_train=id_train,
        id_test=id_test,
        ood_test=ood_test,
        num_classes=len(counts) - 1,
    )
