"""CLINIC reference baselines for graph-level OOD detection (Table 1)."""

from __future__ import annotations

# CLINIC — mean AUC % ± std (Table 1)
CLINIC_REFERENCE = {
    "BZR+COX2": (96.32, 1.16),
    "PTC-MR+MUTAG": (82.60, 2.14),
    "AIDS+DHFR": (99.42, 0.16),
    "ENZYMES+PROTEINS": (64.86, 2.48),
    "IMDB-B+IMDB-M": (82.44, 1.76),
    "Tox21+SIDER": (70.69, 0.42),
    "FreeSolv+ToxCast": (82.00, 1.16),
    "BBBP+BACE": (84.21, 1.07),
    "ClinTox+LIPO": (71.31, 2.10),
    "Esol+MUV": (93.11, 1.06),
}

CLINIC_REFERENCE_AUC = {k: v[0] for k, v in CLINIC_REFERENCE.items()}


def format_auc_mean_std(mean_auc: float, std_auc: float) -> str:
    """Paper-style report: 96.32±1.16% (input mean/std as fractions 0–1)."""
    return f"{mean_auc * 100:.2f}±{std_auc * 100:.2f}%"


def format_clinic_ref(pair: str) -> str | None:
    if pair not in CLINIC_REFERENCE:
        return None
    mean_pct, std_pct = CLINIC_REFERENCE[pair]
    return f"{mean_pct:.2f}±{std_pct:.2f}%"


def compare_with_baselines(pair_name: str, our_auc: float) -> dict:
    """Compare our AUC with CLINIC reference."""
    our_pct = our_auc * 100
    clinic = CLINIC_REFERENCE.get(pair_name)
    return {
        "pair": pair_name,
        "our_auc_pct": our_pct,
        "clinic_ref_pct": clinic[0] if clinic else None,
        "clinic_ref_std": clinic[1] if clinic else None,
        "delta_vs_clinic": our_pct - clinic[0] if clinic else None,
    }
