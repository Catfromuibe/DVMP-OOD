"""Latent-space OOD scoring: perturbation uncertainty & augmentation consistency."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .vmp import head_vmp_response_vector, perturbed_head_weights, perturbed_weights


@torch.no_grad()
def encode_graph_latent(gvae, data, use_mu: bool = True) -> torch.Tensor:
    """Graph-level latent z from GVAE (μ for stability at test time)."""
    mu, logvar = gvae.encode(data.x, data.edge_index, data.batch)
    if use_mu or not gvae.training:
        return mu
    std = torch.exp(0.5 * logvar)
    return mu + std * torch.randn_like(std)


@torch.no_grad()
def classifier_embedding_vmp(
    classifier,
    data,
    num_samples: int = 10,
    perturb_std: float = 0.005,
    seed: int | None = None,
) -> torch.Tensor:
    """
    Head-only VMP on the frozen-encoder classifier:
    Var(projected semantic emb) under prediction-head weight noise.
    """
    classifier.eval()
    embs = []
    with torch.no_grad():
        base = classifier.encode_graph(data.x, data.edge_index, data.batch)
        embs.append(classifier.project(base))
        for i in range(num_samples - 1):
            if seed is not None:
                torch.manual_seed(int(seed) + i)
            with perturbed_head_weights(classifier, std=perturb_std):
                # Encoder frozen; only head weights change projected / class outputs.
                emb = classifier.encode_graph(data.x, data.edge_index, data.batch)
                embs.append(classifier.project(emb))
    stacked = torch.stack(embs, dim=0)
    return stacked.var(dim=0).mean(dim=-1)


@torch.no_grad()
def head_response_raw(
    classifier,
    data,
    num_samples: int = 10,
    perturb_std: float = 0.005,
    seed: int | None = None,
) -> torch.Tensor:
    """Raw 4-D response vector under head-only variational perturbations."""
    return head_vmp_response_vector(
        classifier, data, num_samples=num_samples, perturb_std=perturb_std, seed=seed,
    )


def calibrate_vmp_score(
    raw_scores: torch.Tensor,
    id_mean: float,
    id_std: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """ID-aligned VMP: OOD samples show larger deviation from ID train statistics."""
    return (raw_scores - id_mean) / (id_std + eps)


@torch.no_grad()
def perturbation_uncertainty_score(
    gvae,
    data,
    num_samples: int = 10,
    perturb_std: float = 0.005,
    seed: int | None = None,
) -> torch.Tensor:
    """
    S1: Bayesian-style representation uncertainty.
    Var(z) under weight perturbations θ ~ q(θ).
    """
    gvae.eval()
    latents = []
    with torch.no_grad():
        latents.append(encode_graph_latent(gvae, data, use_mu=True))
        for i in range(num_samples - 1):
            if seed is not None:
                torch.manual_seed(int(seed) + i)
            with perturbed_weights(gvae, std=perturb_std):
                latents.append(encode_graph_latent(gvae, data, use_mu=True))
    stacked = torch.stack(latents, dim=0)
    return stacked.var(dim=0).mean(dim=-1)


@torch.no_grad()
def diffusion_augment_latent(gvae, ldm, data, noise_scale: float = 0.15) -> torch.Tensor:
    """z_aug via neighborhood-conditioned latent diffusion."""
    gvae.eval()
    ldm.eval()
    mu, _ = gvae.encode(data.x, data.edge_index, data.batch)
    cond = gvae.neighborhood_cond(data)
    t_val = ldm.timesteps // 3
    t = torch.full((mu.size(0),), t_val, device=mu.device, dtype=torch.long)
    zt, _ = ldm.q_sample(mu, t)
    zi = zt
    for step in range(t_val, -1, -1):
        zi = ldm.p_sample(zi, step, cond=cond)
    return (1 - noise_scale) * mu + noise_scale * zi


@torch.no_grad()
def augmentation_consistency_score(
    gvae,
    ldm,
    data,
    noise_scale: float = 0.15,
) -> torch.Tensor:
    """
    S3: Consistency gap ||z - z_aug|| after diffusion augmentation.
    OOD graphs shift more under generative perturbation.
    """
    z = encode_graph_latent(gvae, data, use_mu=True)
    z_aug = diffusion_augment_latent(gvae, ldm, data, noise_scale=noise_scale)
    return torch.norm(z - z_aug, p=2, dim=-1)
