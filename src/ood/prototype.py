"""Class prototype learning and distance-based OOD scoring."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader


class PrototypeBank:
    """Store class or cluster prototypes in embedding space."""

    def __init__(self, num_prototypes: int, emb_dim: int, device: torch.device):
        self.num_prototypes = num_prototypes
        self.device = device
        self.prototypes = torch.zeros(num_prototypes, emb_dim, device=device)
        self.counts = torch.zeros(num_prototypes, device=device)

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, labels: torch.Tensor):
        labels = labels.view(-1)
        for c in range(self.num_prototypes):
            mask = labels == c
            if mask.any():
                self.prototypes[c] += embeddings[mask].sum(dim=0)
                self.counts[c] += mask.sum()

    @torch.no_grad()
    def finalize(self):
        for c in range(self.num_prototypes):
            if self.counts[c] > 0:
                self.prototypes[c] /= self.counts[c]
        valid = self.counts > 0
        if valid.any():
            self.prototypes[valid] = F.normalize(self.prototypes[valid], dim=-1)

    def build_supervised(self, model, loader: DataLoader, device: torch.device, num_classes: int):
        """Build prototypes from graph labels (when available)."""
        self.num_prototypes = num_classes
        self.prototypes = torch.zeros(num_classes, self.prototypes.size(-1), device=self.device)
        self.counts = torch.zeros(num_classes, device=self.device)
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                _, emb = model(batch, return_emb=True)
                labels = batch.y
                if labels.dim() > 1:
                    labels = labels.argmax(dim=-1) if labels.size(-1) > 1 else labels.view(-1)
                else:
                    labels = labels.view(-1)
                self.update(emb, labels)
        self.finalize()

    def build_from_classifier(self, classifier, loader: DataLoader, device: torch.device, mode: str = "kmeans", num_classes: int = 2):
        """Build prototypes in classifier graph embedding space."""
        classifier.eval()
        latents, labels_all = [], []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                emb = classifier.encode_graph(batch.x, batch.edge_index, batch.batch)
                latents.append(emb.cpu())
                if mode == "supervised" and batch.y is not None:
                    y = batch.y.view(-1) if batch.y.dim() == 1 else batch.y.argmax(dim=-1)
                    labels_all.append(y.cpu())
        all_z = torch.cat(latents, dim=0)
        emb_dim = all_z.size(-1)
        self.prototypes = torch.zeros(self.num_prototypes, emb_dim, device=self.device)
        if mode == "supervised" and labels_all:
            self.num_prototypes = num_classes
            self.prototypes = torch.zeros(num_classes, emb_dim, device=self.device)
            self.counts = torch.zeros(num_classes, device=self.device)
            labels = torch.cat(labels_all, dim=0)
            for i, z in enumerate(all_z):
                c = int(labels[i].item())
                if c < num_classes:
                    self.prototypes[c] += z.to(self.device)
                    self.counts[c] += 1
            self.finalize()
            return
        self._fit_kmeans(all_z)

    def build_from_gvae(
        self,
        gvae,
        loader: DataLoader,
        device: torch.device,
        mode: str = "kmeans",
        num_classes: int = 2,
        ldm=None,
        aug_noise_scale: float = 0.12,
    ):
        """
        Build class-wise / cluster semantic prototypes in GVAE latent space.

        When ``ldm`` is provided, neighborhood-conditioned diffusion views are
        appended to the semantic bank (paper: original + augmented views → Z^sem).
        """
        from .latent_scoring import diffusion_augment_latent, encode_graph_latent

        gvae.eval()
        if ldm is not None:
            ldm.eval()
        latents = []
        labels_all = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                z = encode_graph_latent(gvae, batch, use_mu=True)
                latents.append(z.cpu())
                y = None
                if batch.y is not None:
                    y = batch.y
                    if y.dim() > 1:
                        y = y.argmax(dim=-1) if y.size(-1) > 1 else y.view(-1)
                    y = y.cpu().view(-1)
                if mode == "supervised" and y is not None:
                    labels_all.append(y)
                if ldm is not None:
                    z_aug = diffusion_augment_latent(gvae, ldm, batch, noise_scale=aug_noise_scale)
                    latents.append(z_aug.cpu())
                    if mode == "supervised" and y is not None:
                        labels_all.append(y)

        all_z = torch.cat(latents, dim=0)
        if mode == "supervised" and labels_all:
            self.num_prototypes = num_classes
            self.prototypes = torch.zeros(num_classes, all_z.size(-1), device=self.device)
            self.counts = torch.zeros(num_classes, device=self.device)
            labels = torch.cat(labels_all, dim=0)
            for i, z in enumerate(all_z):
                c = int(labels[i].item())
                if c < num_classes:
                    self.prototypes[c] += z.to(self.device)
                    self.counts[c] += 1
            self.finalize()
            return

        self._fit_kmeans(all_z)

    def _fit_kmeans(self, all_z: torch.Tensor):
        from sklearn.cluster import KMeans
        n_clusters = min(self.num_prototypes, len(all_z))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(all_z.numpy())
        centers = torch.tensor(kmeans.cluster_centers_, device=self.device, dtype=torch.float32)
        self.num_prototypes = n_clusters
        self.prototypes = F.normalize(centers, dim=-1)
        self.counts = torch.ones(n_clusters, device=self.device)

    def distance_score(self, embeddings: torch.Tensor, metric: str = "cosine") -> torch.Tensor:
        """Higher score => more OOD-like."""
        emb = F.normalize(embeddings, dim=-1)
        if metric == "cosine":
            sim = emb @ self.prototypes.t()
            max_sim, _ = sim.max(dim=-1)
            return 1.0 - max_sim
        dists = torch.cdist(emb, self.prototypes)
        min_dist, _ = dists.min(dim=-1)
        return min_dist
