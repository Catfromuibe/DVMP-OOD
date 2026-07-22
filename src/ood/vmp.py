"""Variational Model Perturbation (VMP) for dual-branch OOD scoring.

Perturbs only the prediction head (projection / classifier), keeping the
graph encoder frozen — matching the paper's variational weight perturbation.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    return (p * (p.log() - q.log())).sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric Jensen–Shannon divergence between two probability vectors."""
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m, eps=eps) + 0.5 * kl_divergence(q, m, eps=eps)


def _collect_head_params(model: nn.Module) -> list[nn.Parameter]:
    """Collect Linear weights in projection / classification heads only."""
    params: list[nn.Parameter] = []
    for name, module in (
        ("classifier", getattr(model, "classifier", None)),
        ("projector", getattr(model, "projector", None)),
    ):
        if module is None or isinstance(module, nn.Identity):
            continue
        for p in module.parameters():
            if p.requires_grad is False and p.dim() == 0:
                continue
            if p.dim() >= 1:
                params.append(p)
    if not params:
        # Fallback: perturb everything except named encoder.*
        for n, p in model.named_parameters():
            if n.startswith("encoder."):
                continue
            params.append(p)
    return params


@contextmanager
def perturbed_weights(model, std: float = 0.01):
    """Temporarily add Gaussian noise to all model parameters."""
    backups = []
    for param in model.parameters():
        noise = torch.randn_like(param) * std
        backups.append((param, param.data.clone()))
        param.data.add_(noise)
    try:
        yield
    finally:
        for param, backup in backups:
            param.data.copy_(backup)


@contextmanager
def perturbed_head_weights(model, std: float = 0.01, rho: dict[str, torch.Tensor] | None = None):
    """
    Temporarily perturb only prediction-head weights (encoder frozen).

    If ``rho`` is provided (name → row-wise log-variance), noise scale follows
    the paper:  ΔW = E ⊙ [exp(ρ/2) 1^T]  (row-wise variational scale).
    Otherwise a fixed isotropic std is used.
    """
    head_params = _collect_head_params(model)
    backups = []
    for param in head_params:
        backups.append((param, param.data.clone()))
        if rho is not None and param.dim() == 2:
            # Match row-wise log-variance when shapes align with stored ρ
            key = f"{param.shape[0]}x{param.shape[1]}"
            if key in rho:
                scale = torch.exp(0.5 * rho[key]).unsqueeze(1)  # (out, 1)
                noise = torch.randn_like(param) * scale
            else:
                noise = torch.randn_like(param) * std
        else:
            noise = torch.randn_like(param) * std
        param.data.add_(noise)
    try:
        yield
    finally:
        for param, backup in backups:
            param.data.copy_(backup)


def vmp_score(
    model,
    data,
    num_samples: int = 10,
    perturb_std: float = 0.01,
) -> torch.Tensor:
    """
    Compute VMP sensitivity score: higher means more likely OOD.
    Measures output distribution shift under weight perturbation.
    """
    model.eval()
    with torch.no_grad():
        base_probs = F.softmax(model(data), dim=-1)

    scores = []
    for _ in range(num_samples):
        with torch.no_grad():
            with perturbed_weights(model, std=perturb_std):
                pert_probs = F.softmax(model(data), dim=-1)
            kl = kl_divergence(base_probs, pert_probs)
            scores.append(kl)

    return torch.stack(scores, dim=0).mean(dim=0)


@torch.no_grad()
def head_vmp_response_vector(
    classifier: nn.Module,
    data,
    num_samples: int = 10,
    perturb_std: float = 0.01,
    seed: int | None = None,
    rho: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Four response statistics under head-only VMP (B, 4):

      r_prob  — mean JS(p⁰, pᵐ)
      r_logit — mean ||ℓᵐ − mean_ℓ||² / C
      r_repr  — mean (1 − cos(z̄⁰, z̄ᵐ))  on projected semantic reps
      r_flip  — prediction flip rate vs unperturbed argmax
    """
    classifier.eval()
    # Unperturbed forward: logits, graph emb, projection (semantic z)
    out0 = classifier(data, return_emb=True, return_proj=True)
    if isinstance(out0, tuple) and len(out0) == 3:
        logits0, _emb0, proj0 = out0
    else:
        logits0, emb0 = classifier(data, return_emb=True)
        proj0 = emb0
    probs0 = F.softmax(logits0, dim=-1)
    z0 = F.normalize(proj0, dim=-1)
    pred0 = probs0.argmax(dim=-1)
    c = logits0.size(-1)

    js_list, logit_devs, repr_devs, flips = [], [], [], []
    logit_stack = []

    for i in range(num_samples):
        if seed is not None:
            torch.manual_seed(int(seed) + i)
        with perturbed_head_weights(classifier, std=perturb_std, rho=rho):
            out_m = classifier(data, return_emb=True, return_proj=True)
            if isinstance(out_m, tuple) and len(out_m) == 3:
                logits_m, _emb_m, proj_m = out_m
            else:
                logits_m, emb_m = classifier(data, return_emb=True)
                proj_m = emb_m
        probs_m = F.softmax(logits_m, dim=-1)
        z_m = F.normalize(proj_m, dim=-1)
        pred_m = probs_m.argmax(dim=-1)

        js_list.append(js_divergence(probs0, probs_m))
        logit_stack.append(logits_m)
        repr_devs.append(1.0 - (z0 * z_m).sum(dim=-1))
        flips.append((pred_m != pred0).float())

    logits_all = torch.stack(logit_stack, dim=0)  # (M, B, C)
    mean_logit = logits_all.mean(dim=0)
    r_prob = torch.stack(js_list, dim=0).mean(dim=0)
    r_logit = ((logits_all - mean_logit.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0) / max(c, 1)
    r_repr = torch.stack(repr_devs, dim=0).mean(dim=0)
    r_flip = torch.stack(flips, dim=0).mean(dim=0)
    return torch.stack([r_prob, r_logit, r_repr, r_flip], dim=-1)


def response_mahalanobis(
    r: torch.Tensor,
    mu: torch.Tensor,
    var: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Diagonal Mahalanobis distance of response vector to class stats."""
    return torch.sqrt((((r - mu) ** 2) / (var + eps)).sum(dim=-1))


def batch_vmp_score(model, loader, device, num_samples: int = 10, perturb_std: float = 0.01):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            scores = vmp_score(model, batch, num_samples, perturb_std)
            all_scores.append(scores.cpu())
            if hasattr(batch, "is_ood"):
                all_labels.append(batch.is_ood.cpu().view(-1))
    return torch.cat(all_scores), torch.cat(all_labels)
