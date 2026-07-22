"""Load trained classifier with optional EMA weights."""

from __future__ import annotations

import torch

from src.models.classifier import GraphClassifier
from src.utils import load_checkpoint


def build_classifier_from_checkpoint(
    ckpt_path,
    model_cfg: dict,
    cls_cfg: dict,
    device: torch.device,
    use_ema: bool = True,
) -> GraphClassifier:
    cls_ckpt = load_checkpoint(ckpt_path, map_location=device)
    model = GraphClassifier(
        in_dim=cls_ckpt["in_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_classes=cls_ckpt["num_classes"],
        num_layers=model_cfg["num_gnn_layers"],
        dropout=model_cfg["dropout"],
        proj_dim=cls_cfg.get("proj_dim", model_cfg["hidden_dim"]),
        use_projection=cls_cfg.get("use_projection", True),
    ).to(device)

    if use_ema and cls_ckpt.get("use_ema") and "ema" in cls_ckpt:
        model.load_state_dict(cls_ckpt["ema"])
    else:
        model.load_state_dict(cls_ckpt["classifier"])
    model.eval()
    return model
