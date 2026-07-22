"""Label and unsupervised consistency losses (SDMG / same-label contrastive)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def same_label_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Supervised contrastive loss: pull same-label pairs, push different labels.
    SDMG-style same-class consistency (OpenReview lNyaQIJ5Z7 family).
    """
    labels = labels.view(-1)
    if labels.unique().numel() <= 1:
        return embeddings.new_tensor(0.0)

    emb = F.normalize(embeddings, dim=-1)
    sim = emb @ emb.t() / temperature
    n = emb.size(0)
    self_mask = torch.eye(n, device=emb.device, dtype=torch.bool)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)

    total = embeddings.new_tensor(0.0)
    count = 0
    for i in range(n):
        pos_mask = label_eq[i] & ~self_mask[i]
        if not pos_mask.any():
            continue
        logits = sim[i].clone()
        logits[self_mask[i]] = -1e9
        pos_logits = logits[pos_mask]
        denom = torch.logsumexp(logits, dim=0)
        total = total + (-(pos_logits - denom).mean())
        count += 1
    return total / count if count > 0 else embeddings.new_tensor(0.0)


def same_label_consistency_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Backward-compatible alias → supervised contrastive."""
    return same_label_contrastive_loss(embeddings, labels, temperature)


def same_label_augment_consistency_loss(
    z: torch.Tensor,
    z_aug: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Same-label consistency between original and diffusion-augmented latents."""
    labels = labels.view(-1)
    stacked = torch.cat([z, z_aug], dim=0)
    stacked_labels = torch.cat([labels, labels], dim=0)
    return same_label_contrastive_loss(stacked, stacked_labels, temperature)


def unsupervised_cluster_consistency_loss(
    embeddings: torch.Tensor,
    num_clusters: int = 5,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Unsupervised same-cluster compactness via soft k-means assignments."""
    if embeddings.size(0) < num_clusters:
        num_clusters = max(2, embeddings.size(0) // 2)

    emb = F.normalize(embeddings, dim=-1)
    n = emb.size(0)
    k = num_clusters

    idx = [torch.randint(0, n, (1,)).item()]
    for _ in range(k - 1):
        centers = emb[idx]
        dist = 1.0 - emb @ centers.t()
        idx.append(dist.max(dim=-1).values.argmax().item())
    centroids = F.normalize(emb[idx].clone(), dim=-1)

    for _ in range(3):
        sim = emb @ centroids.t() / temperature
        assign = F.softmax(sim, dim=-1)
        centroids = F.normalize(assign.t() @ emb, dim=-1)

    sim = emb @ centroids.t() / temperature
    assign_hard = F.softmax(sim, dim=-1)
    target_centroids = assign_hard @ centroids
    target_centroids = F.normalize(target_centroids, dim=-1)
    return (1.0 - (emb * target_centroids).sum(dim=-1)).mean()


def neighborhood_latent_consistency_loss(
    z: torch.Tensor,
    neighbor_summary: torch.Tensor,
) -> torch.Tensor:
    """Align graph latent z with neighborhood-smoothed summary."""
    z_n = F.normalize(z, dim=-1)
    n_n = F.normalize(neighbor_summary, dim=-1)
    return (1.0 - (z_n * n_n).sum(dim=-1)).mean()


def latent_augment_consistency_loss(z: torch.Tensor, z_aug: torch.Tensor) -> torch.Tensor:
    """Training-time consistency: augmented latent should stay close to original."""
    return F.mse_loss(z, z_aug)


def cross_view_consistency_loss(emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
    """Align two augmented views in embedding space."""
    a = F.normalize(emb_a, dim=-1)
    b = F.normalize(emb_b, dim=-1)
    return (1.0 - (a * b).sum(dim=-1)).mean()
