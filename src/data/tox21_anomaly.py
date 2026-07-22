"""
Tox21 graph anomaly datasets (HSE, MMP, p53, PPAR-gamma).

Follows CLINIC / GLocalKD layout:
  data/Tox21_HSE_training/Tox21_HSE_training_A.txt
  data/Tox21_HSE_testing/Tox21_HSE_testing_A.txt

Split protocol (get_ad_dataset_Tox21):
  - ID train: training graphs with label=1
  - ID test:  testing graphs with label=0
  - OOD test: testing graphs with label=1
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx

from .dataset import cast_graph_tensors, ensure_num_nodes

GLOCALKD_DATASET_API = (
    "https://api.github.com/repos/RongrongMa/GLocalKD/contents/dataset"
)

TOX21_ANOMALY_NAMES = {
    "HSE": "Tox21_HSE",
    "MMP": "Tox21_MMP",
    "p53": "Tox21_p53",
    "PPAR-gamma": "Tox21_PPAR-gamma",
}

_REQUIRED_SUFFIXES = ("_A.txt", "_graph_indicator.txt", "_graph_labels.txt")


def _folder_ready(root: Path, folder: str) -> bool:
    prefix = root / folder / folder
    return all(Path(str(prefix) + suf).exists() for suf in _REQUIRED_SUFFIXES)


def _download_file(url: str, dst: Path, retries: int = 5) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)
            return
        except (urllib.error.URLError, ConnectionResetError, TimeoutError) as exc:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries - 1:
                raise RuntimeError(f"Failed to download {url}") from exc
            time.sleep(2 ** attempt)


def _download_tox21_folder(data_root: Path, folder: str) -> None:
    """Fetch one Tox21 folder from GLocalKD via GitHub API (no git required)."""
    api_url = f"{GLOCALKD_DATASET_API}/{folder}?ref=main"
    with urllib.request.urlopen(api_url) as resp:
        entries = json.load(resp)

    dst_dir = data_root / folder
    dst_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if entry.get("type") != "file":
            continue
        dst = dst_dir / entry["name"]
        expected_size = entry.get("size")
        if dst.exists() and (
            not expected_size or dst.stat().st_size == expected_size
        ):
            continue
        if dst.exists():
            dst.unlink()
        _download_file(entry["download_url"], dst)


def ensure_tox21_folders(root: str) -> Path:
    """Download Tox21 train/test folders from GLocalKD if missing."""
    data_root = Path(root)
    data_root.mkdir(parents=True, exist_ok=True)

    needed = []
    for base in TOX21_ANOMALY_NAMES.values():
        needed.extend([f"{base}_training", f"{base}_testing"])

    for folder in needed:
        if not _folder_ready(data_root, folder):
            _download_tox21_folder(data_root, folder)

    missing = [f for f in needed if not _folder_ready(data_root, f)]
    if missing:
        raise RuntimeError(f"Tox21 folders still incomplete: {missing}")
    return data_root


def read_graph_file(ds_name: str, root: Path) -> list[Data]:
    """
    Read TU-format graphs from data/{ds_name}/{ds_name}_*.txt
    (same layout as CLINIC/GLocalKD read_graph_file).
    """
    prefix = os.path.join(root, ds_name, ds_name)

    graph_indic: dict[int, int] = {}
    with open(prefix + "_graph_indicator.txt") as f:
        for i, line in enumerate(f, start=1):
            graph_indic[i] = int(line.strip())

    graph_labels: list[int] = []
    label_vals: list[int] = []
    with open(prefix + "_graph_labels.txt") as f:
        for line in f:
            val = int(line.strip())
            if val not in label_vals:
                label_vals.append(val)
            graph_labels.append(val)
    label_map = {val: i for i, val in enumerate(label_vals)}
    graph_labels = [label_map[l] for l in graph_labels]

    adj_list: dict[int, list[tuple[int, int]]] = {i: [] for i in range(1, len(graph_labels) + 1)}
    with open(prefix + "_A.txt") as f:
        for line in f:
            e0, e1 = (int(x.strip()) for x in line.strip().split(","))
            adj_list[graph_indic[e0]].append((e0, e1))

    graphs: list[Data] = []
    for i in range(1, len(adj_list) + 1):
        g_nx = nx.from_edgelist(adj_list[i])
        mapping = {n: j for j, n in enumerate(g_nx.nodes)}
        g_pyg = from_networkx(nx.relabel_nodes(g_nx, mapping))
        g_pyg.y = torch.tensor([graph_labels[i - 1]], dtype=torch.long)
        g_pyg.x = torch.ones((g_pyg.num_nodes, 1), dtype=torch.float)
        if g_pyg.num_nodes > 0:
            graphs.append(cast_graph_tensors(ensure_num_nodes(g_pyg)))

    return graphs


def build_tox21_anomaly_split(
    name: str,
    root: str = "./data",
    seed: int = 42,
):
    del seed
    from .good_d_benchmark import OODSplit, _mark_id_ood, align_edge_attributes, align_node_features

    if name not in TOX21_ANOMALY_NAMES:
        raise ValueError(f"Unknown Tox21 dataset: {name}")

    data_root = ensure_tox21_folders(root)
    base = TOX21_ANOMALY_NAMES[name]

    train_raw = read_graph_file(f"{base}_training", data_root)
    test_raw = read_graph_file(f"{base}_testing", data_root)

    id_train = [g for g in train_raw if int(g.y.item()) == 1]
    id_test = [g for g in test_raw if int(g.y.item()) == 0]
    ood_test = [g for g in test_raw if int(g.y.item()) == 1]

    if not id_train:
        raise ValueError(f"{name}: empty ID train (label=1 in {base}_training)")
    if not id_test or not ood_test:
        raise ValueError(f"{name}: empty ID test or OOD test in {base}_testing")

    _mark_id_ood(id_train, is_ood=False)
    _mark_id_ood(id_test, is_ood=False)
    _mark_id_ood(ood_test, is_ood=True)

    all_graphs = id_train + id_test + ood_test
    align_node_features(all_graphs)
    align_edge_attributes(all_graphs)

    return OODSplit(
        pair_name=f"anomaly_{name}",
        id_name=name,
        ood_name=f"{name}_anomaly",
        id_train=id_train,
        id_test=id_test,
        ood_test=ood_test,
        num_classes=1,
    )
