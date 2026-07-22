"""Latent diffusion based graph augmentation (aligned with pretrain / S3 scoring)."""

from __future__ import annotations

import torch
from torch_geometric.data import Batch, Data

from ..models.gvae import GVAE
from ..models.latent_diffusion import LatentDiffusionModel
from ..ood.latent_scoring import diffusion_augment_latent
from .dataset import ensure_num_nodes


@torch.no_grad()
def augment_graphs_with_ldm(
    graphs: list,
    gvae: GVAE,
    ldm: LatentDiffusionModel,
    device: torch.device,
    noise_scale: float = 0.3,
) -> list:
    """
    LDM augmentation: μ → full neighborhood-conditioned denoise → decode.
    Matches pretrain augment + test-time S3 consistency path.
    """
    gvae.eval()
    ldm.eval()
    augmented = []

    for g in graphs:
        ensure_num_nodes(g)
        batch = Batch.from_data_list([g]).to(device)
        mixed_z = diffusion_augment_latent(gvae, ldm, batch, noise_scale=noise_scale)

        num_nodes_list = torch.bincount(batch.batch).tolist()
        x_recon, _ = gvae.decode(mixed_z, num_nodes_list, batch.edge_index, batch.batch)

        num_nodes = int(g.num_nodes) if hasattr(g, "num_nodes") else x_recon.size(0)
        aug_g = Data(
            x=x_recon.detach().cpu(),
            edge_index=g.edge_index.clone(),
            y=g.y.clone() if g.y is not None else None,
            num_nodes=num_nodes,
        )
        if getattr(g, "edge_attr", None) is not None:
            aug_g.edge_attr = g.edge_attr.clone()
        if getattr(g, "edge_weight", None) is not None:
            aug_g.edge_weight = g.edge_weight.clone()
        if hasattr(g, "is_id"):
            aug_g.is_id = g.is_id.clone()
        if hasattr(g, "is_ood"):
            aug_g.is_ood = g.is_ood.clone()
        augmented.append(aug_g)

    return graphs + augmented
