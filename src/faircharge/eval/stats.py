"""Statistics for the comparison (Playbook 2.6).

Owner: C (task C1). Contracts: Team Playbook v2.1, Section 3.

Seeds are the unit for confidence intervals (one number per training seed); scenarios are the unit for
paired tests (the same scenario list for both methods). The report's section V says which is which.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def bootstrap_ci(values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap (1 - alpha) CI of the mean. `values` = one number per seed.

    With a single value there is no spread to resample: the interval collapses to that value.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_wilcoxon(a, b) -> dict:
    """Wilcoxon signed-rank test on paired per-scenario values (a[i] and b[i] are the same scenario).

    Returns n (pairs used), median_diff (median of a - b), statistic and the two-sided p_value. If every
    difference is zero the methods are identical on these scenarios: p_value = 1.0.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired test needs equal lengths, got {a.shape} and {b.shape}")
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    out = {"n": int(d.size), "median_diff": float(np.median(d)) if d.size else float("nan")}
    if d.size == 0 or np.all(d == 0):
        return {**out, "statistic": 0.0, "p_value": 1.0}
    res = sps.wilcoxon(d, alternative="two-sided")
    return {**out, "statistic": float(res.statistic), "p_value": float(res.pvalue)}
