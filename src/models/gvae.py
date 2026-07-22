"""Graph Variational Autoencoder (GVAE) for latent space encoding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_adj

from .gnn_encoder import GINEncoder, graph_smooth_features


class GVAE(nn.Module):
    """Encode graphs to continuous latent vectors and reconstruct adjacency/features."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        num_layers: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = GINEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

        self.latent_dim = latent_dim
        self.neighbor_scales = [1, 2]
        smooth_dim = hidden_dim * len(self.neighbor_scales)
        self.neighbor_proj = nn.Linear(smooth_dim, latent_dim)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.node_decoder = nn.Linear(hidden_dim, in_dim)
        self.edge_decoder = nn.Bilinear(hidden_dim, hidden_dim, 1)

    def encode(self, x, edge_index, batch):
        _, graph_h = self.encoder(x, edge_index, batch)
        mu = self.mu_head(graph_h)
        logvar = self.logvar_head(graph_h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z, num_nodes_list, edge_index, batch):
        h = self.decoder_mlp(z)
        node_h = h[batch]
        x_recon = self.node_decoder(node_h)

        row, col = edge_index
        edge_logits = self.edge_decoder(node_h[row], node_h[col]).squeeze(-1)
        return x_recon, edge_logits

    def neighborhood_cond(self, data) -> torch.Tensor:
        """Neighborhood-smoothed graph summary for diffusion conditioning."""
        node_emb, _ = self.encoder(data.x, data.edge_index, data.batch)
        smooth = graph_smooth_features(node_emb, data.edge_index, data.batch, self.neighbor_scales)
        return self.neighbor_proj(smooth)

    def encode_latent(self, data, use_mu: bool = False):
        mu, logvar = self.encode(data.x, data.edge_index, data.batch)
        if use_mu or not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, data):
        mu, logvar = self.encode(data.x, data.edge_index, data.batch)
        z = self.reparameterize(mu, logvar)

        num_nodes_list = torch.bincount(data.batch).tolist()
        x_recon, edge_logits = self.decode(z, num_nodes_list, data.edge_index, data.batch)

        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "x_recon": x_recon,
            "edge_logits": edge_logits,
        }

    @staticmethod
    def kl_loss(mu, logvar):
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    @staticmethod
    def recon_loss(data, x_recon, edge_logits):
        node_loss = F.mse_loss(x_recon, data.x)

        adj = to_dense_adj(data.edge_index, batch=data.batch).reshape(-1)
        edge_target = torch.zeros_like(edge_logits)
        edge_target[: edge_logits.size(0)] = 1.0
        edge_loss = F.binary_cross_entropy_with_logits(edge_logits, edge_target[: edge_logits.size(0)])

        return node_loss + 0.1 * edge_loss
