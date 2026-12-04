"""Perfect-foresight LP oracle (Playbook 2.5, 9.1) and power_to_priority (9.3).

Owner: D (task D1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np

# NOTE for D: Playbook 3.4 lists solve_oracle(scenario, cfg) and power_to_priority(p_slots), while the tested code
# in 9.1 and 9.3 uses the signatures below. Settle one version with the team before M1.


def solve_oracle(cars, price, cfg, w=(1.0, 6.0, 0.5)) -> dict:
    """cars: list of (arr_step, dep_step, req_kwh); price: (96,) EUR/kWh.

    Returns {"p": (n_cars, 96), "unmet", "z", "cost_eur"}. Start from the tested code in Playbook 9.1.
    """
    raise NotImplementedError("TODO(D1)")


def power_to_priority(p_slots, cfg) -> np.ndarray:
    """Oracle powers in slot order -> 17-dim priority action (budget + 16 priorities), for behaviour cloning."""
    raise NotImplementedError("TODO(D2)")
