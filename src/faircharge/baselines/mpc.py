"""MPC: the oracle LP solved each step on the cars present now (Playbook 2.5, 9).

Owner: D (task D1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np

from faircharge.baselines.lp_oracle import solve_oracle
from faircharge.env.obs import EST_DEP_STEP, KWH_LEFT, OCC

_ENERGY_TOL_KWH = 1e-9  # 4e-9 kW over 15 min; omit round-off residuals from the LP's inverse-demand term.


def mpc_policy(obs, env) -> np.ndarray:
    """16 powers (power mode). Uses only the cars present and their estimated departures."""
    cfg = env.cfg
    table = env.ev_table()
    slots = np.flatnonzero((table[:, OCC] > 0) & (table[:, KWH_LEFT] > _ENERGY_TOL_KWH))
    action = np.zeros(cfg.n_ports, dtype=np.float32)
    if not slots.size:
        return action

    t = env.t
    cars = [
        (t, max(t + 1, int(table[slot, EST_DEP_STEP])), float(table[slot, KWH_LEFT]))
        for slot in slots
    ]
    # The environment selects this known day-ahead curve at reset. Public access is pending Member A's confirmation.
    weights = (cfg.w_c, cfg.w_u, cfg.w_f)
    schedule = solve_oracle(cars, env._price, cfg, w=weights)["p"]
    action[slots] = schedule[:, t]
    return action
