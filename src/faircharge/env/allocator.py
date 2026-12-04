"""Safe allocator: turns a ranking plus a power budget into feasible powers (Playbook 2.3, 3.3).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np


def allocate(need_kw: np.ndarray, priority: np.ndarray, budget_kw: float, rate_kw: float) -> np.ndarray:
    """Water-fill in priority order.

    Inputs: need_kw[j] = min(rate_kw, kwh_left[j] / dt_h) for occupied slots (0 for empty), priority[j],
    budget_kw = u * P_max. Ties are broken by laxity, then by slot index (deterministic).

    Guarantees: sum(p) <= budget_kw <= P_max and 0 <= p[j] <= need_kw[j] <= rate_kw.
    Pure function, fully unit-tested in tests/test_allocator.py.
    """
    raise NotImplementedError("TODO(A1)")
