"""Dataset loading utilities for TU and OGB graph datasets."""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

try:
    from ogb.graphproppred import PygGraphPropPredDataset
except ImportError:
    PygGraphPropPredDataset = None


DatasetSource = Literal["tu", "ogb"]

TU_NAME_ALIASES = {
    "PROTEINS_full": "PROTEINS",
    "PROTEINS-full": "PROTEINS",
    "IMDB-B": "IMDB-BINARY",
    "IMDB-M": "IMDB-MULTI",
    "REDDIT-B": "REDDIT-BINARY",
}


def resolve_tu_name(name: str) -> str:
    return TU_NAME_ALIASES.get(name, name)


def load_raw_dataset(
    name: str,
    source: DatasetSource,
    root: str = "./data",
) -> InMemoryDataset:
    """Load a graph dataset from TU or OGB with native PyG features."""
    if source == "tu":
        return TUDataset(root=root, name=resolve_tu_name(name))
    if source == "ogb":
        if PygGraphPropPredDataset is None:
            raise ImportError("ogb is required for OGB datasets. Install with: pip install ogb")
        return PygGraphPropPredDataset(name=name, root=root)
    raise ValueError(f"Unknown dataset source: {source}")


def cast_graph_tensors(g: Data) -> Data:
    """Cast node/edge tensors to float for GNN training (OGB mol graphs use long)."""
    if g.x is not None:
        g.x = g.x.float()
    if getattr(g, "edge_attr", None) is not None:
        g.edge_attr = g.edge_attr.float()
    return ensure_num_nodes(g)


def ensure_num_nodes(g: Data) -> Data:
    """PyG Batch collation requires num_nodes in each graph's store (not just inferred)."""
    if g.x is not None:
        g.num_nodes = int(g.x.size(0))
    return g


def _infer_num_nodes(data: Data) -> int:
    if getattr(data, "num_nodes", None) is not None:
        return int(data.num_nodes)
    if data.x is not None:
        return int(data.x.size(0))
    if data.edge_index is not None and data.edge_index.numel() > 0:
        return int(data.edge_index.max().item()) + 1
    return 1


def ensure_node_features(dataset: InMemoryDataset) -> InMemoryDataset:
    """Add constant node features if the dataset has none (e.g. IMDB-BINARY / IMDB-MULTI)."""
    if dataset.num_node_features > 0:
        return dataset

    num_classes = getattr(dataset, "num_classes", None)
    data_list = []
    for data in dataset:
        data = data.clone()
        n = _infer_num_nodes(data)
        data.num_nodes = n
        data.x = torch.ones((n, 1), dtype=torch.float)
        data_list.append(data)

    processed = InMemoryDataset.__new__(InMemoryDataset)
    processed._data_list = None
    processed.data, processed.slices = dataset.collate(data_list)
    processed._indices = getattr(dataset, "_indices", None)
    processed.transform = getattr(dataset, "transform", None)
    processed.pre_transform = getattr(dataset, "pre_transform", None)
    if num_classes is not None:
        processed._num_classes = num_classes  # PyG 2.x: num_classes is read-only on InMemoryDataset
    return processed


def get_graph_label(data: Data) -> Optional[int]:
    """Extract a single graph-level label from a PyG Data object."""
    if hasattr(data, "y") and data.y is not None:
        y = data.y
        if y.dim() == 0:
            return int(y.item())
        if y.dim() == 1 and y.numel() == 1:
            return int(y.item())
        if y.dim() == 2:
            active = (y == 1).nonzero(as_tuple=False)
            if active.numel() > 0:
                return int(active[0, 1].item())
            return 0
    return None


def align_node_features(graphs: list[Data], target_dim: int | None = None) -> int:
    """Pad node features to a common dimension across graphs. Returns final dim."""
    if not graphs:
        return 0
    max_dim = target_dim or max(g.x.size(-1) for g in graphs)
    for g in graphs:
        feat_dim = g.x.size(-1)
        if feat_dim < max_dim:
            pad = torch.zeros(g.num_nodes, max_dim - feat_dim, dtype=g.x.dtype)
            g.x = torch.cat([g.x, pad], dim=-1)
        elif feat_dim > max_dim:
            g.x = g.x[:, :max_dim]
    return max_dim


def align_edge_attributes(graphs: list[Data]) -> int:
    """Ensure every graph has the same edge_attr width (TU pairs e.g. AIDS+DHFR)."""
    if not graphs:
        return 0
    max_dim = 0
    for g in graphs:
        ea = getattr(g, "edge_attr", None)
        if ea is not None and ea.numel() > 0:
            max_dim = max(max_dim, int(ea.size(-1)))

    if max_dim == 0:
        for g in graphs:
            if hasattr(g, "edge_attr"):
                del g.edge_attr
        return 0

    for g in graphs:
        ei = g.edge_index
        num_edges = int(ei.size(1)) if ei is not None and ei.numel() > 0 else 0
        ea = getattr(g, "edge_attr", None)
        if ea is None or ea.numel() == 0:
            g.edge_attr = torch.zeros((num_edges, max_dim), dtype=torch.float)
        else:
            g.edge_attr = ea.float()
            feat_dim = int(g.edge_attr.size(-1))
            if feat_dim < max_dim:
                pad = torch.zeros(num_edges, max_dim - feat_dim, dtype=torch.float)
                g.edge_attr = torch.cat([g.edge_attr, pad], dim=-1)
            elif feat_dim > max_dim:
                g.edge_attr = g.edge_attr[:, :max_dim]
    return max_dim


def make_dataloader(
    graphs: list[Data],
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    if graphs:
        for g in graphs:
            ensure_num_nodes(g)
        align_node_features(graphs)
        align_edge_attributes(graphs)
    return DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
