"""EVChargeEnv: the capacity-limited charging-station environment (Playbook 2.3, 3.3).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import gymnasium
import numpy as np
import pandas as pd
from gymnasium import spaces

from faircharge.env import obs as O
from faircharge.env.allocator import allocate
from faircharge.env.fairness import jain, on_track_ratio
from faircharge.env.reward import step_reward
from faircharge.utils.config import EnvConfig

# "priority": Box(17) | "meta": Discrete(17) | "power": Box(16) for MPC, the oracle and AB4
ACTION_MODES = ("priority", "meta", "power")
# meta action k = 0: pause; k = 1..16: rule (k-1)//4, budget (k-1)%4  (same order as D's mask)
META_RULES = ("llf", "edf", "least_served", "largest_need")
META_BUDGETS = (0.25, 0.5, 0.75, 1.0)
PREF_GRID_W_C = (0.5, 1.0, 2.0)   # Playbook 2.6
PREF_GRID_W_F = (0.0, 0.5, 2.0)
URGENT_LAXITY_H = 2.0             # "urgent" = laxity on arrival under 2 h (Playbook 2.6)


def _key(day) -> str:
    return pd.Timestamp(day).strftime("%Y-%m-%d")


class EVChargeEnv(gymnasium.Env):
    """16 ports, 50 kW station limit, 15-minute steps, one day per episode.

    observation_space = Box(-1.0, 5.0, shape=(121 [+3 if cfg.pref_cond],), dtype=np.float32);
    price ratios are clipped to 5. The index layout is in faircharge.env.obs.
    Every action is indexed by SORTED slot (slot 0 = most urgent car); info["slot_ids"] maps slots to ports.
    Keep step() pure NumPy: pandas is only used in __init__ and episode_log().
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig, sessions: pd.DataFrame, prices: pd.DataFrame, split: str,
                 action_mode: str = "priority",
                 scenarios: list | None = None,   # fixed list for evaluation; None = random sampling for training
                 seed: int | None = None):
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {action_mode!r}")
        self.cfg, self.split, self.action_mode = cfg, split, action_mode
        self.N, self.T = cfg.n_ports, cfg.steps_per_day
        self.scenarios = list(scenarios) if scenarios is not None else None
        self._scenario_idx = 0
        self._pending_seed = seed

        # Index the data once, so step() never touches pandas.
        s = sessions[sessions["split"] == split]
        self._days = {}
        for day, g in s.groupby(s["day"].map(_key), sort=True):
            g = g.sort_values(["arr_step", "session_id"], kind="stable")
            self._days[day] = {
                "ids": g["session_id"].to_numpy(),
                "arr": g["arr_step"].to_numpy(np.int64),
                "dep": np.minimum(g["dep_step"].to_numpy(np.int64), self.T),
                "est": np.clip(g["est_dep_step"].to_numpy(np.int64), g["arr_step"].to_numpy(np.int64) + 1, self.T),
                "req": g["req_kwh"].to_numpy(np.float64),
            }
        p_split = prices[prices["split"] == split] if "split" in prices.columns else prices
        self._prices = {}
        for day, g in p_split.groupby(p_split["price_day"].map(_key), sort=True):
            curve = g.sort_values("step")["eur_per_kwh"].to_numpy(np.float64)
            if curve.size != self.T:
                raise ValueError(f"price day {day} has {curve.size} steps, expected {self.T}")
            self._prices[day] = curve
        if not self._days or not self._prices:
            raise ValueError(f"no sessions or prices for split {split!r}")
        self._day_keys, self._price_keys = list(self._days), list(self._prices)
        is_train = prices["split"] == "train" if "split" in prices.columns else None
        ref = prices[is_train] if is_train is not None and is_train.any() else prices
        # Observation scale only: one constant for every split, so agents see absolute price levels.
        self.mean_price = float(ref["eur_per_kwh"].mean())
        if not self.mean_price > 0:
            raise ValueError("mean price must be positive")
        self.c_ref = None   # reward scale: set per episode from that day's mean price (see reset)

        obs_dim = O.OBS_DIM + (3 if cfg.pref_cond else 0)
        self.observation_space = spaces.Box(O.OBS_LOW, O.OBS_HIGH, shape=(obs_dim,), dtype=np.float32)
        if action_mode == "priority":
            self.action_space = spaces.Box(0.0, 1.0, shape=(self.N + 1,), dtype=np.float32)
        elif action_mode == "meta":
            self.action_space = spaces.Discrete(1 + len(META_RULES) * len(META_BUDGETS))
        else:
            self.action_space = spaces.Box(0.0, cfg.rate_kw, shape=(self.N,), dtype=np.float32)

        # Per-port state (fixed-size arrays).
        N = self.N
        self._occ = np.zeros(N, dtype=bool)
        self._car = np.full(N, -1, dtype=np.int64)       # index of the car (session) at each port
        self._p_arr = np.zeros(N, dtype=np.int64)
        self._p_est = np.zeros(N, dtype=np.int64)
        self._p_dep = np.zeros(N, dtype=np.int64)        # real departure: used for transitions only, never shown
        self._p_req = np.zeros(N, dtype=np.float64)
        self._p_e = np.zeros(N, dtype=np.float64)        # delivered so far
        self.t = 0

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        """options = {"scenario": {...}, "weights": (w_c, w_u, w_f)}.

        Returns obs, {"day", "thin_seed", "price_day"}.
        """
        if seed is None and self._pending_seed is not None:
            seed, self._pending_seed = self._pending_seed, None
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        sc = options.get("scenario")
        if sc is None and self.scenarios is not None:
            sc = self.scenarios[self._scenario_idx % len(self.scenarios)]
            self._scenario_idx += 1
        if sc is None:
            sc = {"day": self._day_keys[rng.integers(len(self._day_keys))],
                  "thin_seed": int(rng.integers(2**31 - 1)),
                  "price_day": self._price_keys[rng.integers(len(self._price_keys))]}
        day, price_day, thin_seed = _key(sc["day"]), _key(sc["price_day"]), int(sc["thin_seed"])

        d = self._days[day]
        keep = np.random.default_rng(thin_seed).random(d["arr"].size) < self.cfg.thin_q   # thinning (Playbook 2.1)
        self._s = {k: v[keep] for k, v in d.items()}
        self._price = self._prices[price_day]
        # C_ref = that day's mean price x P_bar x dt: the same scale as the oracle (Playbook 9.1) and the one
        # the weight rule w_u > 4.8 w_c assumes (daily max/mean price ratio, Playbook 2.3).
        self.c_ref = float(self._price.mean()) * self.cfg.p_max_kw * self.cfg.dt_h
        if not self.c_ref > 0:
            raise ValueError(f"price day {price_day}: mean price must be positive for C_ref")

        w = options.get("weights")
        if w is None:
            if self.cfg.pref_cond:
                w = (rng.choice(PREF_GRID_W_C), self.cfg.w_u, rng.choice(PREF_GRID_W_F))
            else:
                w = (self.cfg.w_c, self.cfg.w_u, self.cfg.w_f)
        self._w = tuple(float(x) for x in w)

        n = self._s["arr"].size
        self._e = np.zeros(n)                       # delivered per car (final once it leaves)
        self._port_of = np.full(n, -1, dtype=np.int64)
        self._blocked = np.zeros(n, dtype=bool)
        self._occ[:] = False
        self._car[:] = -1
        self._p_e[:] = 0.0
        self._next = 0
        self.t = 0
        self._last_power = 0.0
        self._admit_arrivals()
        self._refresh()
        return self._obs(), {"day": day, "thin_seed": thin_seed, "price_day": price_day}

    def step(self, action):
        """Returns obs, reward, terminated, False, info.

        info keys: "cost_eur", "energy_kwh", "unmet_kwh_departed", "jain_t", "power_kw" (array 16, slot order),
        "slot_ids" (port of each slot, -1 if empty), "reward_terms": {"cost", "unmet", "fair", "overload"},
        "blocked" (arrivals turned away this step), "overload_kw" (power mode only).
        """
        cfg, tab, t = self.cfg, self._table, self.t
        occ = tab[:, O.OCC] > 0
        need = np.where(occ, np.minimum(cfg.rate_kw, tab[:, O.KWH_LEFT] / cfg.dt_h), 0.0)
        overload_kw = 0.0

        if self.action_mode == "power":
            p = np.minimum(np.clip(np.asarray(action, dtype=np.float64).reshape(-1), 0.0, cfg.rate_kw), need)
            total = p.sum()
            if total > cfg.p_max_kw:                          # physical limit: scale down to 50 kW (AB4)
                overload_kw = total - cfg.p_max_kw
                p *= cfg.p_max_kw / total
        else:
            if self.action_mode == "priority":
                a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), 0.0, 1.0)
                budget_kw, priority = a[0] * cfg.p_max_kw, a[1:]
            else:
                k = int(action)
                if k == 0:
                    budget_kw, priority = 0.0, np.zeros(self.N)
                else:
                    budget_kw = META_BUDGETS[(k - 1) % len(META_BUDGETS)] * cfg.p_max_kw
                    priority = self._rule_priority((k - 1) // len(META_BUDGETS))
            if cfg.urgency_shield:
                priority = self._shield(priority)
            p = allocate(need, priority, budget_kw, cfg.rate_kw)

        # Charge: slot powers go to the ports behind the slots.
        ports = self._order
        kwh = p * cfg.dt_h
        self._p_e[ports] += kwh
        energy_kwh = float(kwh.sum())
        cost_eur = float(self._price[t] * energy_kwh)
        self._last_power = float(p.sum())

        # Fairness after charging, among the cars present during this step.
        if occ.sum() >= 2:
            stay = np.maximum(self._p_est - self._p_arr, 1)
            elapsed = np.clip((t + 1 - self._p_arr) / stay, 0.0, 1.0)
            x = on_track_ratio(self._p_e, self._p_req, elapsed)[self._occ]
            jain_t = jain(x)
        else:
            jain_t = 1.0

        # Time moves on: departures (real time; at midnight everyone leaves), then arrivals.
        self.t = t + 1
        unmet = self._depart()
        blocked = self._admit_arrivals() if self.t < self.T else 0
        terminated = self.t >= self.T

        reward, terms = step_reward(cost_eur, unmet, jain_t, overload_kw, self._w, self.c_ref,
                                    cfg.e_norm_kwh, cfg.p_max_kw, cfg.overload_penalty)
        slot_ids = np.where(occ, ports, -1)
        self._refresh()
        info = {"cost_eur": cost_eur, "energy_kwh": energy_kwh, "unmet_kwh_departed": unmet, "jain_t": jain_t,
                "power_kw": p, "slot_ids": slot_ids, "reward_terms": terms, "blocked": blocked,
                "overload_kw": overload_kw}
        return self._obs(), reward, terminated, False, info

    def ev_table(self) -> np.ndarray:
        """(16, k) raw per-slot state in SORTED order, for rules, MPC, D's mask and the replay tool.

        Column indices are exported as constants in faircharge.env.obs (OCC, KWH_LEFT, LAXITY_H, ...).
        """
        return self._table.copy()

    def episode_log(self) -> pd.DataFrame:
        """One row per car: arrival, departure, req, delivered, served ratio, urgent flag.

        Blocked arrivals are included with blocked=True and nothing delivered; filter them out for the oracle.
        """
        s, e = self._s, self._e.copy()
        present = self._occ & (self._car >= 0)
        e[self._car[present]] = self._p_e[present]
        req = s["req"]
        laxity_on_arrival = (s["est"] - s["arr"]) * self.cfg.dt_h - req / self.cfg.rate_kw
        served = np.divide(e, req, out=np.ones_like(e), where=req > 0)
        return pd.DataFrame({
            "session_id": s["ids"], "port": self._port_of, "arr_step": s["arr"], "dep_step": s["dep"],
            "est_dep_step": s["est"], "req_kwh": req, "delivered_kwh": e, "served_ratio": served,
            "urgent": laxity_on_arrival < URGENT_LAXITY_H, "blocked": self._blocked,
        })

    # ------------------------------------------------------------------ internals
    def _admit_arrivals(self) -> int:
        s, blocked = self._s, 0
        while self._next < s["arr"].size and s["arr"][self._next] <= self.t:
            j = self._next
            free = np.flatnonzero(~self._occ)
            if free.size:
                port = free[0]
                self._occ[port] = True
                self._car[port] = j
                self._p_arr[port], self._p_est[port], self._p_dep[port] = s["arr"][j], s["est"][j], s["dep"][j]
                self._p_req[port], self._p_e[port] = s["req"][j], 0.0
                self._port_of[j] = port
            else:
                self._blocked[j] = True
                blocked += 1
            self._next += 1
        return blocked

    def _depart(self) -> float:
        leaving = self._occ & ((self._p_dep <= self.t) | (self.t >= self.T))
        if not leaving.any():
            return 0.0
        unmet = float(np.maximum(self._p_req[leaving] - self._p_e[leaving], 0.0).sum())
        self._e[self._car[leaving]] = self._p_e[leaving]
        self._occ[leaving] = False
        self._car[leaving] = -1
        return unmet

    def _refresh(self):
        """Rebuild the sorted per-slot table for the current time step."""
        cfg, t, occ = self.cfg, self.t, self._occ
        kwh_left = np.where(occ, np.maximum(self._p_req - self._p_e, 0.0), 0.0)
        hours_left = np.where(occ, np.maximum(self._p_est - t, 0) * cfg.dt_h, 0.0)
        laxity = np.where(occ, hours_left - kwh_left / cfg.rate_kw, 0.0)
        served = np.where(occ, np.divide(self._p_e, self._p_req, out=np.ones(self.N), where=self._p_req > 0), 0.0)
        elapsed = np.clip((t - self._p_arr) / np.maximum(self._p_est - self._p_arr, 1), 0.0, 1.0)
        on_track = np.where(occ, on_track_ratio(self._p_e, self._p_req, elapsed), 0.0)
        rate_needed = np.where(occ, kwh_left / np.maximum(hours_left, cfg.dt_h), 0.0)

        key = laxity if cfg.sort_slots_by == "laxity" else self._p_arr.astype(np.float64)
        order = np.lexsort((np.arange(self.N), np.where(occ, key, np.inf)))   # by key, then port; empty last

        tab = np.zeros((self.N, O.EV_TABLE_COLS))
        tab[:, O.OCC] = occ
        tab[:, O.KWH_LEFT] = kwh_left
        tab[:, O.HOURS_LEFT] = hours_left
        tab[:, O.LAXITY_H] = laxity
        tab[:, O.SERVED_RATIO] = served
        tab[:, O.ON_TRACK] = on_track
        tab[:, O.RATE_NEEDED_KW] = rate_needed
        tab[:, O.ARR_STEP] = np.where(occ, self._p_arr, 0)
        tab[:, O.EST_DEP_STEP] = np.where(occ, self._p_est, 0)
        tab[:, O.REQ_KWH] = np.where(occ, self._p_req, 0.0)
        tab[:, O.DELIVERED_KWH] = np.where(occ, self._p_e, 0.0)
        tab[:, O.PORT] = np.arange(self.N)
        self._order = order
        self._table = tab[order]

    def _obs(self) -> np.ndarray:
        cfg, tab, T = self.cfg, self._table, self.T
        x = np.zeros(self.observation_space.shape, dtype=np.float64)
        slots = np.column_stack([
            tab[:, O.OCC],
            tab[:, O.KWH_LEFT] / cfg.e_norm_kwh,
            tab[:, O.HOURS_LEFT] / cfg.t_norm_h,
            np.clip(tab[:, O.LAXITY_H] / cfg.t_norm_h, -1.0, 1.0),
            tab[:, O.SERVED_RATIO],
            tab[:, O.ON_TRACK],
            tab[:, O.RATE_NEEDED_KW] / cfg.rate_kw,
        ])
        x[:O.N_SLOTS * O.SLOT_DIM] = slots.ravel()

        ti, price, m = min(self.t, T - 1), self._price, self.mean_price
        look = max(1, int(round(cfg.price_lookahead_h / cfg.dt_h)))     # 0 h look-ahead (AB2) = price now only
        w1, w4 = price[ti:ti + min(4, look)], price[ti:ti + look]
        x[O.PRICE_NOW] = price[ti] / m
        x[O.PRICE_NEXT_1H] = w1.mean() / m
        x[O.PRICE_NEXT_4H] = w4.mean() / m
        x[O.MIN_PRICE_NEXT_4H] = w4.min() / m
        x[O.PRICE_RANK_IN_DAY] = (price < price[ti]).sum() / (T - 1)
        x[O.SIN_TOD] = np.sin(2 * np.pi * self.t / T)
        x[O.COS_TOD] = np.cos(2 * np.pi * self.t / T)
        x[O.OCCUPANCY] = self._occ.sum() / self.N
        x[O.LAST_POWER] = self._last_power / cfg.p_max_kw
        if cfg.pref_cond:
            x[O.PREF_WEIGHTS] = np.asarray(self._w) / np.asarray(O.PREF_SCALE)
        return np.clip(x, O.OBS_LOW, O.OBS_HIGH).astype(np.float32)

    def _rule_priority(self, rule: int) -> np.ndarray:
        """Higher = served first. Rules read the sorted table, so ties fall back to laxity order."""
        tab = self._table
        if rule == 0:
            return -tab[:, O.LAXITY_H]          # least laxity first
        if rule == 1:
            return -tab[:, O.EST_DEP_STEP]      # earliest (estimated) departure first
        if rule == 2:
            return -tab[:, O.SERVED_RATIO]      # least served first
        return tab[:, O.KWH_LEFT]               # largest remaining need first

    def _shield(self, priority: np.ndarray) -> np.ndarray:
        """AB5: cars with laxity under one step are always served first, most urgent first."""
        tab = self._table
        critical = (tab[:, O.OCC] > 0) & (tab[:, O.LAXITY_H] < self.cfg.dt_h)
        if not critical.any():
            return priority
        top = float(np.max(np.abs(priority))) + 1.0 if priority.size else 1.0
        return np.where(critical, top + self.cfg.t_norm_h - tab[:, O.LAXITY_H], priority)


if __name__ == "__main__":
    # Speed check (task A1 done-when: >= 2,000 steps/s per core). Usage: python -m faircharge.env.ev_env
    import time

    from faircharge.env.fixtures import busy_days, busy_prices

    env = EVChargeEnv(EnvConfig(), busy_days(n_days=5), busy_prices(n_days=5), "train", seed=0)
    env.reset()
    n, start = 20_000, time.perf_counter()
    for _ in range(n):
        _, _, done, _, _ = env.step(env.action_space.sample())
        if done:
            env.reset()
    rate = n / (time.perf_counter() - start)
    print(f"EVChargeEnv priority mode: {rate:,.0f} steps/s on one core")
