"""Graph classifier / encoder with projection head for contrastive learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gnn_encoder import GINEncoder


class GraphClassifier(nn.Module):
    """
    GNN encoder + optional classification head + projection head.
    OOD detection uses encoder embeddings; contrastive training uses projections.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 2,
        num_layers: int = 5,
        dropout: float = 0.1,
        proj_dim: int = 128,
        use_projection: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_projection = use_projection

        self.encoder = GINEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim),
        ) if use_projection else nn.Identity()

    def encode_graph(self, x, edge_index, batch) -> torch.Tensor:
        _, graph_emb = self.encoder(x, edge_index, batch)
        return graph_emb

    def project(self, graph_emb: torch.Tensor) -> torch.Tensor:
        if not self.use_projection:
            return graph_emb
        return self.projector(graph_emb)

    def forward(self, data, return_emb: bool = False, return_proj: bool = False):
        graph_emb = self.encode_graph(data.x, data.edge_index, data.batch)
        logits = self.classifier(graph_emb)
        if return_proj:
            proj = self.project(graph_emb)
            if return_emb:
                return logits, graph_emb, proj
            return logits, proj
        if return_emb:
            return logits, graph_emb
        return logits

    def predict_proba(self, data) -> torch.Tensor:
        return F.softmax(self.forward(data), dim=-1)

    def load_encoder_from_gvae(self, gvae: nn.Module):
        """Warm-start encoder from pretrained GVAE."""
        self.encoder.load_state_dict(gvae.encoder.state_dict())
