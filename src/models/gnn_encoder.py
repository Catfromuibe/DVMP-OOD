"""GNN encoder backbone for graph representation learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool
from torch_geometric.utils import add_self_loops, degree


class GINEncoder(nn.Module):
    """Multi-layer GIN encoder with graph-level readout."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_layers: int = 5,
        dropout: float = 0.1,
        pool: str = "mean",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.pool = pool

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            in_channels = in_dim if i == 0 else hidden_dim
            mlp = nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.node_proj = nn.Linear(hidden_dim, out_dim)
        self.graph_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, batch):
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        node_emb = self.node_proj(h)
        pool_fn = global_mean_pool if self.pool == "mean" else global_add_pool
        graph_emb = pool_fn(h, batch)
        graph_emb = self.graph_proj(graph_emb)
        return node_emb, graph_emb


def propagate_k_hop(x, edge_index, batch, k: int) -> torch.Tensor:
    """Compute k-hop smoothed node features via normalized mean aggregation."""
    row, col = edge_index
    num_nodes = x.size(0)
    deg = degree(col, num_nodes, dtype=x.dtype).clamp(min=1.0)

    h = x
    for _ in range(k):
        out = torch.zeros_like(h)
        out.index_add_(0, col, h[row] / deg[col].unsqueeze(-1))
        h = out
    return h


def graph_smooth_features(x, edge_index, batch, scales: list[int]) -> torch.Tensor:
    """Multi-scale smoothed graph features by concatenating k-hop aggregations."""
    feats = []
    for k in scales:
        smooth = propagate_k_hop(x, edge_index, batch, k)
        graph_feat = global_mean_pool(smooth, batch)
        feats.append(graph_feat)
    return torch.cat(feats, dim=-1)
