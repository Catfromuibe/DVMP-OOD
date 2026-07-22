"""Latent diffusion model with optional neighborhood conditioning."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def linear_beta_schedule(timesteps: int, beta_start: float, beta_end: float):
    return torch.linspace(beta_start, beta_end, timesteps)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class LatentDiffusionModel(nn.Module):
    """DDPM denoiser in graph latent space, conditioned on neighborhood summary."""

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        cond_dim: int = 0,
        timesteps: int = 200,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.timesteps = timesteps

        betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)
        in_dim = latent_dim + hidden_dim + cond_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def predict_noise(
        self,
        zt: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        parts = [zt, t_emb]
        if self.cond_dim > 0:
            if cond is None:
                cond = torch.zeros(zt.size(0), self.cond_dim, device=zt.device, dtype=zt.dtype)
            parts.append(cond)
        return self.net(torch.cat(parts, dim=-1))

    def q_sample(self, z0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(z0)
        sqrt_ac = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_ac * z0 + sqrt_om * noise, noise

    def p_sample(self, zt: torch.Tensor, t: int, cond: torch.Tensor | None = None) -> torch.Tensor:
        t_batch = torch.full((zt.size(0),), t, device=zt.device, dtype=torch.long)
        pred_noise = self.predict_noise(zt, t_batch, cond=cond)
        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        alpha_cumprod_t = self.alphas_cumprod[t]
        coef1 = 1.0 / torch.sqrt(alpha_t)
        coef2 = beta_t / torch.sqrt(1.0 - alpha_cumprod_t)
        mean = coef1 * (zt - coef2 * pred_noise)
        if t > 0:
            noise = torch.randn_like(zt)
            return mean + torch.sqrt(beta_t) * noise
        return mean

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        device: torch.device,
        latent_dim: int | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dim = latent_dim or self.latent_dim
        z = torch.randn(batch_size, dim, device=device)
        for t in reversed(range(self.timesteps)):
            z = self.p_sample(z, t, cond=cond)
        return z

    def forward(self, z0: torch.Tensor, cond: torch.Tensor | None = None):
        batch_size = z0.size(0)
        t = torch.randint(0, self.timesteps, (batch_size,), device=z0.device)
        zt, noise = self.q_sample(z0, t)
        pred_noise = self.predict_noise(zt, t, cond=cond)
        loss = nn.functional.mse_loss(pred_noise, noise)
        return {"loss": loss, "zt": zt, "t": t}
