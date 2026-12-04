"""EVChargeEnv: the capacity-limited charging-station environment (Playbook 2.3, 3.3).

Owner: A (task A1, env v1 due Fri 18:00). Contracts: Team Playbook v2.1, Section 3.
"""

from __future__ import annotations

import gymnasium
import numpy as np
import pandas as pd

from faircharge.utils.config import EnvConfig

# "priority": Box(17) | "meta": Discrete(17) | "power": Box(16) for MPC, the oracle and AB4
ACTION_MODES = ("priority", "meta", "power")


class EVChargeEnv(gymnasium.Env):
    """16 ports, 50 kW station limit, 15-minute steps, one day per episode.

    observation_space = Box(-1.0, 5.0, shape=(121 [+3 if cfg.pref_cond],), dtype=np.float32);
    price ratios are clipped to 5. The index layout is in faircharge.env.obs.
    Keep step() pure NumPy: no pandas and no Python loops over sessions.
    """

    def __init__(self, cfg: EnvConfig, sessions: pd.DataFrame, prices: pd.DataFrame, split: str,
                 action_mode: str = "priority",
                 scenarios: list | None = None,   # fixed list for evaluation; None = random sampling for training
                 seed: int | None = None):
        raise NotImplementedError("TODO(A1)")

    def reset(self, *, seed=None, options=None):
        """options = {"scenario": {...}, "weights": (w_c, w_u, w_f)}.

        Returns obs, {"day", "thin_seed", "price_day"}.
        """
        raise NotImplementedError("TODO(A1)")

    def step(self, action):
        """Returns obs, reward, terminated, False, info.

        info keys: "cost_eur", "energy_kwh", "unmet_kwh_departed", "jain_t", "power_kw" (array 16), "slot_ids",
        "reward_terms": {"cost", "unmet", "fair"}, "blocked".
        """
        raise NotImplementedError("TODO(A1)")

    def ev_table(self) -> np.ndarray:
        """(16, k) raw per-slot state in SORTED order, for rules, MPC, D's mask and the replay tool.

        Column indices are exported as constants in faircharge.env.obs (OCC, KWH_LEFT, LAXITY_H, ...).
        """
        raise NotImplementedError("TODO(A1)")

    def episode_log(self) -> pd.DataFrame:
        """One row per car: arrival, departure, req, delivered, served ratio, urgent flag."""
        raise NotImplementedError("TODO(A1)")
