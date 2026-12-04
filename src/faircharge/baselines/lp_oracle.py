"""Perfect-foresight LP oracle (Playbook 2.5, 9.1) and power_to_priority (9.3).

Owner: D (task D1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

# NOTE for D: Playbook 3.4 lists solve_oracle(scenario, cfg) and power_to_priority(p_slots), while the tested code
# in 9.1 and 9.3 uses the signatures below. Settle one version with the team before M1.


def solve_oracle(cars, price, cfg, w=(1.0, 6.0, 0.5)) -> dict:
    """cars: list of (arr_step, dep_step, req_kwh); price: (96,) EUR/kWh.

    Returns {"p": (n_cars, 96), "unmet", "z", "cost_eur"}.
    """
    wc, wu, wf = w
    T, dt, P, r = cfg.steps_per_day, cfg.dt_h, cfg.p_max_kw, cfg.rate_kw
    c_ref = price.mean() * P * dt

    # Decision variables
    idx = [(j, t) for j, (a, d, e) in enumerate(cars)
           for t in range(a, min(d, T))]

    nP, nJ = len(idx), len(cars)
    nV = nP + nJ + 1

    # Initialize objective and constraints
    c = np.zeros(nV)
    A = lil_matrix((T + 3 * nJ, nV))
    b = np.zeros(T + 3 * nJ)

    for k, (j, t) in enumerate(idx):
        c[k] = wc * price[t] * dt / c_ref
        A[t, k] = 1.0
        A[T + j, k] = dt
        A[T + nJ + j, k] = -dt
        A[T + 2 * nJ + j, k] = -dt / cars[j][2]

    c[nP:nP + nJ] = wu / cfg.e_norm_kwh
    c[-1] = -wf * T

    b[:T] = P
    for j, (a, d, e) in enumerate(cars):
        b[T + j] = e
        A[T + nJ + j, nP + j] = -1.0
        b[T + nJ + j] = -e
        A[T + 2 * nJ + j, -1] = 1.0

    # Variable bounds
    bounds = [(0, r)] * nP + [(0, None)] * nJ + [(0, 1)]

    # Solve the LP
    res = linprog(c, A_ub=A.tocsr(), b_ub=b,
                  bounds=bounds, method="highs")
    assert res.status == 0, res.message

    # Reconstruct charging schedule
    p = np.zeros((nJ, T))
    for k, (j, t) in enumerate(idx):
        p[j, t] = res.x[k]

    return {
        "p": p,
        "unmet": res.x[nP:nP + nJ],
        "z": res.x[-1],
        "cost_eur": float((p.sum(0) * price * dt).sum())
    }


def power_to_priority(p_slots, cfg) -> np.ndarray:
    """Oracle powers in slot order -> 17-dim priority action (budget + 16 priorities), for behaviour cloning."""
    raise NotImplementedError("TODO(D2)")
