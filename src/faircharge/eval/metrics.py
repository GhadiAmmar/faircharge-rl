"""All metrics of Playbook 2.6 (urgent = laxity under 2 h on arrival).

Owner: C (task C1). Contracts: Team Playbook v2.1, Section 3.

One finished day (one scenario) goes in, one dict of numbers comes out. Every method (learned
agents, rules, MPC, oracle) is scored by this same function, so the formulas cannot differ.

Inputs, both produced by A's environment (Playbook 3.3):
  * log   = env.episode_log(): one row per car (columns: see the COL_* names below). Blocked arrivals
            (blocked=True) are left out of the per-car metrics and only counted in "blocked".
  * infos = the `info` dict returned by env.step() at every step of the day, with the keys
            "cost_eur", "energy_kwh", "power_kw" (array of 16), "blocked".
  * rewards = the reward of every step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Column names of episode_log(). The playbook names the content (arrival, departure, req, delivered,
# served ratio, urgent flag) but not the exact column names, so they are set in ONE place here.
# These match A's EVChargeEnv.episode_log() (checked against ev_env.py on main).
COL_REQ = "req_kwh"
COL_DELIVERED = "delivered_kwh"
COL_RATIO = "served_ratio"
COL_URGENT = "urgent"
COL_BLOCKED = "blocked"   # True for arrivals that found every port busy (A's episode_log lists them too)

SERVED_THRESHOLD = 0.95   # a car counts as "served" if it got at least 95% of its requested energy
P_MAX_KW = 50.0           # station limit (configs/station.yaml)
_TOL = 1e-6               # float tolerance for the limit and threshold checks


def jain(x) -> float:
    """Jain's fairness index: (sum x)^2 / (n * sum x^2).

    From 1/n (one car gets everything) to 1 (all equal). Convention: if all values are 0 they are
    equal, so the index is 1 (otherwise it would be 0/0).
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan")
    denom = x.size * np.sum(x ** 2)
    if denom == 0.0:
        return 1.0
    return float(np.sum(x) ** 2 / denom)


def gini(x) -> float:
    """Gini coefficient: mean absolute difference between all pairs / (2 * mean).

    0 = perfectly equal; (n-1)/n = one car gets everything. Convention: all zeros -> 0.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan")
    total = np.sum(x)
    if total == 0.0:
        return 0.0
    diffs = np.abs(x[:, None] - x[None, :]).sum()
    return float(diffs / (2.0 * x.size * total))


def episode_metrics(log: pd.DataFrame, infos: list[dict], rewards, p_max_kw: float = P_MAX_KW) -> dict:
    """Metrics of one finished day. Keys follow the summary keys of Playbook 3.4.

    Raises ValueError if the station limit was ever exceeded (a bug by the playbook's rules).
    """
    # --- per-step quantities (money, energy, power, blocked arrivals, return) ---
    cost_eur = float(sum(i["cost_eur"] for i in infos))
    energy_kwh = float(sum(i["energy_kwh"] for i in infos))
    blocked = int(sum(i["blocked"] for i in infos))
    station_kw = np.array([np.sum(i["power_kw"]) for i in infos], dtype=float)
    peak_kw = float(station_kw.max()) if station_kw.size else 0.0
    if peak_kw > p_max_kw + _TOL:
        raise ValueError(f"Station limit exceeded: peak {peak_kw:.3f} kW > {p_max_kw} kW")
    ep_return = float(np.sum(rewards))  # undiscounted sum of rewards

    # --- per-car quantities (service and fairness) ---
    # Blocked arrivals never got a port. They are counted in `blocked` above, not as unserved cars: otherwise
    # a crowded day would also look unfair and "unmet" for cars the station never accepted.
    if COL_BLOCKED in log.columns:
        log = log[~log[COL_BLOCKED].to_numpy(dtype=bool)]
    req = log[COL_REQ].to_numpy(dtype=float)
    delivered = log[COL_DELIVERED].to_numpy(dtype=float)
    ratio = log[COL_RATIO].to_numpy(dtype=float)
    urgent = log[COL_URGENT].to_numpy(dtype=bool)

    served = ratio >= SERVED_THRESHOLD - _TOL
    nan = float("nan")  # "not defined" (e.g. no urgent car that day), never silently 0
    return {
        "cost_eur_day": cost_eur,
        "cost_per_kwh": cost_eur / energy_kwh if energy_kwh > 0 else nan,
        "energy_kwh": energy_kwh,
        "unmet_kwh": float(np.sum(req - delivered)),
        "delivered_pct": 100.0 * float(np.sum(delivered)) / float(np.sum(req)) if np.sum(req) > 0 else nan,
        "served95_pct": 100.0 * float(np.mean(served)) if served.size else nan,
        "urgent_served_pct": 100.0 * float(np.mean(served[urgent])) if urgent.any() else nan,
        "jain": jain(ratio),
        "gini": gini(ratio),
        "min_served": float(ratio.min()) if ratio.size else nan,
        "blocked": blocked,
        "peak_kw": peak_kw,
        "return": ep_return,
    }
