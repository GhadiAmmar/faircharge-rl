"""Stress transforms (Playbook 2.6): the same five for every member's frozen methods.

Owner: C (task C2). Contracts: Team Playbook v2.1, Section 3.

Each transform takes the sessions, prices and EnvConfig an environment is built from and returns changed
copies; the inputs are never modified. Build the environment from the returned objects, and pass the returned
cfg to evaluate() (the 50 kW check there uses cfg.p_max_kw).

    arrivals_x1.5        50% more arrivals: a seeded random half of each day's sessions is duplicated
    limit_35kw           station limit 35 kW instead of 50 kW
    price_spikes         price days with spikes: a few 1-hour windows at 3x the price (evaluated split only)
    perfect_departures   estimated departure = real departure
    noisy_departures     estimated departure = real departure + noise of up to +-1 h (4 steps)

The numbers inside each transform (spike count, width, factor, noise size) are not fixed by the playbook: they
are the defaults of STRESS_DEFAULTS below, overridable from configs/eval.yaml (`stress:`) and listed in the
report's section V.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from faircharge.utils.config import EnvConfig

STRESS_NAMES = ("arrivals_x1.5", "limit_35kw", "price_spikes", "perfect_departures", "noisy_departures")

STRESS_DEFAULTS = {
    "arrival_factor": 1.5,
    "station_limit_kw": 35.0,
    "price_spike": {"n_spikes": 2, "width_steps": 4, "factor": 3.0, "earliest_step": 24, "latest_step": 88},
    "departure_noise_steps": 4,   # +-1 h on the 15-minute grid
}


def _params(overrides: dict | None) -> dict:
    out = {**STRESS_DEFAULTS, "price_spike": dict(STRESS_DEFAULTS["price_spike"])}
    for key, value in (overrides or {}).items():
        if key == "price_spike":
            out["price_spike"].update(value)
        else:
            out[key] = value
    return out


def _more_arrivals(sessions: pd.DataFrame, factor: float, seed: int) -> pd.DataFrame:
    """Duplicate a seeded random share (factor - 1) of each day's sessions, with new session ids."""
    if factor < 1.0:
        raise ValueError("arrival_factor must be at least 1")
    extra = []
    for k, (_, day) in enumerate(sessions.groupby(sessions["day"].astype(str), sort=True)):
        n_extra = int(round((factor - 1.0) * len(day)))
        if n_extra == 0:
            continue
        rng = np.random.default_rng([seed, k])
        pick = day.iloc[np.sort(rng.choice(len(day), size=n_extra, replace=False))].copy()
        pick["session_id"] = pick["session_id"].astype(str) + "_x"
        extra.append(pick)
    return pd.concat([sessions, *extra], ignore_index=True)


def _price_spikes(prices: pd.DataFrame, spec: dict, seed: int) -> pd.DataFrame:
    prices = prices.copy()
    for k, (_, idx) in enumerate(prices.groupby(prices["price_day"].astype(str), sort=True).groups.items()):
        rng = np.random.default_rng([seed, k])
        steps = prices.loc[idx, "step"].to_numpy()
        spike = np.zeros(steps.size, dtype=bool)
        last_start = spec["latest_step"] - spec["width_steps"]
        for start in rng.integers(spec["earliest_step"], last_start + 1, size=spec["n_spikes"]):
            spike |= (steps >= start) & (steps < start + spec["width_steps"])
        values = prices.loc[idx, "eur_per_kwh"].to_numpy(dtype=float)
        prices.loc[idx, "eur_per_kwh"] = np.where(spike, values * spec["factor"], values).astype(
            prices["eur_per_kwh"].dtype)
    return prices


def apply_stress(name: str, sessions: pd.DataFrame, prices: pd.DataFrame, cfg: EnvConfig, seed: int = 0,
                 params: dict | None = None, split: str | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, EnvConfig]:
    """Returns changed copies (sessions, prices, cfg) for the stress called `name` (see STRESS_NAMES).

    split: the split that will be evaluated. price_spikes then changes only that split's price days. The
    environment scales its price features by the mean price of the TRAINING days, so spiking those too would shift
    the prices the agent sees even outside the spikes. None spikes every day (only for tests).
    """
    if name not in STRESS_NAMES:
        raise KeyError(f"unknown stress {name!r}; known: {STRESS_NAMES}")
    p = _params(params)
    sessions, prices = sessions.copy(), prices.copy()
    if name == "arrivals_x1.5":
        sessions = _more_arrivals(sessions, p["arrival_factor"], seed)
    elif name == "limit_35kw":
        cfg = replace(cfg, p_max_kw=float(p["station_limit_kw"]))
    elif name == "price_spikes":
        if split is not None and "split" in prices.columns:
            rows = prices.index[prices["split"] == split]
            prices.loc[rows, "eur_per_kwh"] = _price_spikes(prices.loc[rows], p["price_spike"], seed)["eur_per_kwh"]
        else:
            prices = _price_spikes(prices, p["price_spike"], seed)
    elif name == "perfect_departures":
        sessions["est_dep_step"] = sessions["dep_step"]
    else:  # noisy_departures
        rng = np.random.default_rng([seed, 99])
        k = int(p["departure_noise_steps"])
        noisy = sessions["dep_step"].to_numpy(np.int64) + rng.integers(-k, k + 1, size=len(sessions))
        arr = sessions["arr_step"].to_numpy(np.int64)
        sessions["est_dep_step"] = np.clip(noisy, arr + 1, cfg.steps_per_day).astype(sessions["est_dep_step"].dtype)
    return sessions, prices, cfg
