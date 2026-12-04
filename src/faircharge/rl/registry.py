"""Registry: every member registers a trainer and a loader for each algorithm (Playbook 3.4).

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.
"""

from typing import Callable

import numpy as np

# (obs, env) -> action. Rules and MPC may read env.ev_table() instead of obs.
PolicyFn = Callable[[np.ndarray, object], "np.ndarray | int"]

# Keys: "d3qn", "qrdqn", "ppo", "percar_ppo", "sac", "td3", "pref_sac", "masked_ppo", "bc"
TRAINERS: dict[str, Callable] = {}   # (cfg, env_fns, run_dir) -> None
LOADERS: dict[str, Callable] = {}    # (run_dir) -> PolicyFn


def load_policy(run_dir) -> PolicyFn:
    """Reads config.yaml["algo"] and dispatches to LOADERS; deterministic."""
    raise NotImplementedError("TODO(A2)")


def priorities(run_dir, obs) -> np.ndarray:
    """Budget + slot priorities (or the meta action), for the replay tool."""
    raise NotImplementedError("TODO(A2)")
