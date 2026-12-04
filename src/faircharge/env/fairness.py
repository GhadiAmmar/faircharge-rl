"""Fairness measures: Jain's index, Gini, on-track ratio (Playbook 2.3, 2.6).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""
import numpy as np


def jain(x) -> float:
    """Jain's index J = (sum x)^2 / (n * sum x^2): 1/n when one car gets everything, 1 when all are equal.

    Fewer than 2 cars -> 1 (Playbook 2.3). All zeros -> 1: every car is equally starved, which the unmet-energy
    term already punishes, so the fairness term should not count it twice.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 2:
        return 1.0
    sum_sq = float(np.dot(x, x))
    if sum_sq == 0.0:
        return 1.0
    return float(x.sum() ** 2 / (n * sum_sq))


def gini(x) -> float:
    """Gini coefficient of final served ratios: 0 when all are equal, (n-1)/n when one car gets everything."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    total = x.sum()
    if n < 2 or total == 0.0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float(2.0 * np.dot(ranks, x) / (n * total) - (n + 1) / n)


def on_track_ratio(delivered_kwh, requested_kwh, elapsed_share) -> np.ndarray:
    """x_j = min(1, e_j / (E_j * elapsed share of the car's stay)).

    Compares each car with where it should be by now. A car that has just arrived (elapsed share 0) or requested
    nothing counts as on track (x = 1), so it is never reported as starved.
    """
    e = np.asarray(delivered_kwh, dtype=np.float64)
    expected = np.asarray(requested_kwh, dtype=np.float64) * np.asarray(elapsed_share, dtype=np.float64)
    safe = np.where(expected > 0.0, expected, 1.0)
    return np.where(expected > 0.0, np.minimum(1.0, e / safe), 1.0)
