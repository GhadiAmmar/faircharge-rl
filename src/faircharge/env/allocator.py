"""Safe allocator: turns a ranking plus a power budget into feasible powers (Playbook 2.3, 3.3).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""
import numpy as np


def allocate(need_kw: np.ndarray, priority: np.ndarray, budget_kw: float, rate_kw: float) -> np.ndarray:
    """Water-fill in priority order.

    Inputs: need_kw[j] = min(rate_kw, kwh_left[j] / dt_h) for occupied slots (0 for empty), priority[j],
    budget_kw = u * P_max.

    Ties: the sort is stable, so equal priorities are served in slot order. Slots are sorted by laxity
    (most urgent first), so slot order already breaks ties by laxity, then by slot index.

    Guarantees: sum(p) <= budget_kw <= P_max and 0 <= p[j] <= need_kw[j] <= rate_kw.
    """
    need = np.clip(np.asarray(need_kw, dtype=np.float64), 0.0, rate_kw)
    budget = max(0.0, float(budget_kw))
    order = np.argsort(-np.asarray(priority, dtype=np.float64), kind="stable")

    need_sorted = need[order]
    given_before = np.cumsum(need_sorted) - need_sorted          # power promised to higher-priority cars
    given = np.clip(budget - given_before, 0.0, need_sorted)     # each car gets what is left, up to its need

    p = np.zeros_like(need)
    p[order] = given
    return p
