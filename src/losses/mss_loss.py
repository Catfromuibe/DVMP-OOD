"""Multi-Scale Smooth (MSS) loss from SDMG with scale weighting."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from ..models.gnn_encoder import propagate_k_hop


def cosine_similarity_loss(feat_a: torch.Tensor, feat_b: torch.Tensor) -> torch.Tensor:
    feat_a = F.normalize(feat_a, dim=-1)
    feat_b = F.normalize(feat_b, dim=-1)
    cos_sim = (feat_a * feat_b).sum(dim=-1)
    return (1.0 - cos_sim).mean()


def mss_loss(
    x_orig,
    x_recon,
    edge_index,
    batch,
    scales: list[int] | None = None,
    scale_weights: list[float] | None = None,
) -> torch.Tensor:
    """Scale-weighted MSS: lower-hop (global structure) scales receive higher weight."""
    scales = scales or [1, 2, 3]
    if scale_weights is None:
        scale_weights = [1.0 / k for k in scales]
        scale_weights = [w / sum(scale_weights) for w in scale_weights]

    total = x_orig.new_tensor(0.0)
    for k, w in zip(scales, scale_weights):
        smooth_orig = global_mean_pool(propagate_k_hop(x_orig, edge_index, batch, k), batch)
        smooth_recon = global_mean_pool(propagate_k_hop(x_recon, edge_index, batch, k), batch)
        total = total + w * cosine_similarity_loss(smooth_orig, smooth_recon)
    return total


def latent_mss_loss(
    z: torch.Tensor,
    mu: torch.Tensor,
    neighbor_summary: torch.Tensor | None = None,
    z_aug: torch.Tensor | None = None,
    scale_weights: list[float] | None = None,
) -> torch.Tensor:
    """
    Multi-scale smooth loss in latent space:
      - local (z ↔ μ)
      - neighborhood/global (z ↔ cond)
      - augmented view (z ↔ z_aug) when available
    """
    targets: list[torch.Tensor] = [mu]
    default_weights = [0.45, 0.35, 0.20]
    if neighbor_summary is not None:
        targets.append(neighbor_summary)
    if z_aug is not None:
        targets.append(z_aug)

    if scale_weights is None:
        scale_weights = default_weights[: len(targets)]
    else:
        scale_weights = scale_weights[: len(targets)]

    w_sum = sum(scale_weights)
    if w_sum <= 0:
        return z.new_tensor(0.0)

    total = z.new_tensor(0.0)
    for t, w in zip(targets, scale_weights):
        total = total + (w / w_sum) * cosine_similarity_loss(z, t)
    return total
