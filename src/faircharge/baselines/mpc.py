"""MPC: the oracle LP solved each step on the cars present now (Playbook 2.5, 9).

Owner: D (task D1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np


def mpc_policy(obs, env) -> np.ndarray:
    """16 powers (power mode). Uses only the cars present and their estimated departures."""
    raise NotImplementedError("TODO(D1)")
