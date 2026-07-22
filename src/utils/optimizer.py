"""AdamW optimizer with cosine warmup scheduler and gradient clipping."""

from __future__ import annotations

import math

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def build_adamw(
    params,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
):
    return AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)


def build_cosine_warmup_scheduler(
    optimizer,
    total_epochs: int,
    warmup_epochs: int = 10,
    min_lr_ratio: float = 0.01,
):
    """Cosine decay with linear warmup."""

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def clip_gradients(params, max_norm: float = 1.0) -> float:
    return torch.nn.utils.clip_grad_norm_(params, max_norm).item()
