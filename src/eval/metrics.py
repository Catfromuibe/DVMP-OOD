"""Evaluation metrics for OOD detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, roc_curve


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute AUROC for OOD detection.
    labels: 1 = OOD, 0 = ID
    scores: higher = more OOD-like
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(auc(fpr, tpr))


def compute_fpr95(scores: np.ndarray, labels: np.ndarray) -> float:
    """FPR at 95% TPR."""
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(tpr, 0.95)
    idx = min(idx, len(fpr) - 1)
    return float(fpr[idx])
