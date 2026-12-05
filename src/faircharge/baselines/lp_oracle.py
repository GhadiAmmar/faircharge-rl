"""Perfect-foresight LP oracle (Playbook 2.5, 9.1) and power_to_priority (9.3).

Owner: D (task D1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from faircharge.baselines.rules import afap
from faircharge.env.obs import OCC, PORT

# NOTE for D: Playbook 3.4 lists solve_oracle(scenario, cfg) and power_to_priority(p_slots), while the tested code
# in 9.1 and 9.3 uses the signatures below. Settle one version with the team before M1.


def solve_oracle(cars, price, cfg, w=None) -> dict:
    """cars: list of (arr_step, dep_step, req_kwh); price: (96,) EUR/kWh.

    If w is omitted, use the reward weights from cfg.
    Returns {"p": (n_cars, 96), "unmet", "z", "cost_eur"}.
    """
    wc, wu, wf = (cfg.w_c, cfg.w_u, cfg.w_f) if w is None else w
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


def _collect_oracle_inputs(env, scenario):
    """Run AFAP and return admitted session rows and LP tuples in the same order."""
    if env.action_mode != "priority":
        raise ValueError("AFAP admission requires a priority-mode environment")

    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    while True:
        obs, _, terminated, truncated, _ = env.step(afap(obs, env))
        if terminated or truncated:
            break

    log = env.episode_log()
    admitted = log.loc[~log["blocked"]].reset_index(drop=True)
    cars = list(admitted[["arr_step", "dep_step", "req_kwh"]].itertuples(index=False, name=None))
    return admitted, cars


def _oracle_replay_policy(admitted, powers, cfg):
    """Build a power-mode policy for the same scenario used during admission."""
    by_port = np.zeros((cfg.steps_per_day, cfg.n_ports), dtype=np.float32)
    intervals = admitted[["port", "arr_step", "dep_step"]].itertuples(index=False, name=None)
    for (port, start, end), row in zip(intervals, powers, strict=True):
        by_port[start:end, port] = row[start:end]

    def policy(obs, env):
        table = env.ev_table()
        occupied = table[:, OCC] > 0
        ports = table[occupied, PORT].astype(int)
        action = np.zeros(cfg.n_ports, dtype=np.float32)
        action[occupied] = by_port[env.t, ports]
        return action

    return policy


def power_to_priority(p_slots, cfg) -> np.ndarray:
    """Oracle powers in slot order -> 17-dim priority action (budget + 16 priorities), for behaviour cloning."""
    raise NotImplementedError("TODO(D2)")
