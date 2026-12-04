"""Masked PPO: sb3-contrib MaskablePPO with an urgency action mask on the meta action (Playbook 9.2).

Owner: D (task D4). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np

BUDGETS = [0.25, 0.5, 0.75, 1.0]  # meta action k = 1..16: rule (k-1)//4 (0 = LLF), budget (k-1)%4


def mask_fn(env) -> np.ndarray:
    """17 booleans, True = allowed. Reads only env.ev_table() (the present), never real departures."""
    raise NotImplementedError("TODO(D4)")
