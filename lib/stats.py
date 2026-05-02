"""
lib/stats.py — Statistical helpers.

Pure numpy/scipy/statsmodels. No plotting, no IO, no side effects.
"""

from __future__ import annotations

import numpy as np
from statsmodels.stats.multitest import multipletests


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Pooled Cohen's d between two independent groups."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std < 1e-12:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled_std)


def cohens_dz(diffs: np.ndarray) -> float:
    """Cohen's dz for paired differences: mean(diff) / std(diff, ddof=1).

    If all diffs are zero: returns 0.0 (no effect).
    If std is ~0 but mean is nonzero (perfectly consistent shift): returns large value.
    """
    mean = float(np.mean(diffs))
    std = float(np.std(diffs, ddof=1))
    if std < 1e-12:
        return 0.0 if abs(mean) < 1e-12 else float(np.sign(mean) * 1e6)
    return float(mean / std)


def fdr_correct(
    p_values: np.ndarray,
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> np.ndarray:
    """
    Apply FDR correction to an array of p-values.

    Returns q-values (BH-corrected p-values) as a numpy array of the same length.
    If all p-values are 1.0 (e.g., all inactive), returns the input unchanged.
    """
    if len(p_values) == 0:
        return p_values.copy()
    _, pvals_corrected, _, _ = multipletests(p_values, method=method, alpha=alpha)
    return pvals_corrected.astype(np.float64)
