"""D2 oracle demonstrations and the archive contract used by D3."""
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.baselines.lp_oracle import (
    _charging_oracle_inputs,
    _collect_oracle_inputs,
    _oracle_replay_policy,
    _scenario_price_curve,
    power_to_priority,
    solve_oracle,
)
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.obs import N_SLOTS, OBS_DIM

_STEPS_PER_DAY = 96
_DEFAULT_WEIGHTS = (1.0, 6.0, 0.5)


def _training_dates(frame, column):
    dates = pd.to_datetime(frame[column]).dt.date
    is_train = frame["split"].eq("train").fillna(False)
    return set(dates[is_train]) - set(dates[~is_train])


def _build_expert_dataset(cfg, sessions, prices, scenarios):
    """Return the four archive arrays and the deterministic scenario corresponding to each day index."""
    if cfg.pref_cond or cfg.n_ports != N_SLOTS or cfg.steps_per_day != _STEPS_PER_DAY:
        raise ValueError("Expert demonstrations require 121 features, 16 ports, and 96 steps per day")
    day_scenarios = sorted(scenarios, key=lambda scenario: pd.Timestamp(scenario["day"]))
    days = [pd.Timestamp(scenario["day"]).date() for scenario in day_scenarios]
    if not days or len(set(days)) != len(days):
        raise ValueError("Expert scenarios require distinct training session days")
    if not set(days).issubset(_training_dates(sessions, "day")):
        raise ValueError("Each expert session day must belong exclusively to the training split")
    price_days = {pd.Timestamp(scenario["price_day"]).date() for scenario in day_scenarios}
    if not price_days.issubset(_training_dates(prices, "price_day")):
        raise ValueError("Each expert price day must belong exclusively to the training split")

    train_sessions = sessions.loc[sessions["split"] == "train"]
    train_prices = prices.loc[prices["split"] == "train"]
    afap_env = EVChargeEnv(cfg, train_sessions, train_prices, "train", action_mode="priority")
    power_env = EVChargeEnv(cfg, train_sessions, train_prices, "train", action_mode="power")
    n_days = len(day_scenarios)
    n_rows = n_days * _STEPS_PER_DAY
    arrays = {
        "obs": np.empty((n_rows, OBS_DIM), dtype=np.float32),
        "action": np.empty((n_rows, N_SLOTS + 1), dtype=np.float32),
        "day_idx": np.repeat(np.arange(n_days, dtype=np.int32), _STEPS_PER_DAY),
        "step": np.tile(np.arange(_STEPS_PER_DAY, dtype=np.int32), n_days),
    }

    for day_idx, scenario in enumerate(day_scenarios):
        admitted, cars = _collect_oracle_inputs(afap_env, scenario)
        needs_energy, charging_cars = _charging_oracle_inputs(admitted, cars)
        price = _scenario_price_curve(train_prices, "train", scenario)
        plan = solve_oracle(charging_cars, price, cfg, w=_DEFAULT_WEIGHTS)
        replay = _oracle_replay_policy(admitted.loc[needs_energy], plan["p"], cfg)
        obs, _ = power_env.reset(seed=0, options={"scenario": scenario, "weights": _DEFAULT_WEIGHTS})

        for step in range(_STEPS_PER_DAY):
            row = day_idx * _STEPS_PER_DAY + step
            powers = replay(obs, power_env)
            arrays["obs"][row] = obs
            arrays["action"][row] = power_to_priority(powers, cfg)
            obs, _, terminated, truncated, _ = power_env.step(powers)
            if truncated or terminated != (step == _STEPS_PER_DAY - 1):
                raise ValueError(f"Expert replay did not complete exactly 96 steps for {scenario!r}")

    _validate_expert_arrays(arrays)
    return arrays, day_scenarios


def _validate_expert_arrays(arrays):
    """Check the Section 3.2 schema and one complete timestep sequence per day."""
    if set(arrays) != {"obs", "action", "day_idx", "step"}:
        raise ValueError("Expert archive must contain exactly obs, action, day_idx, and step")
    obs, actions, days, steps = (arrays[key] for key in ("obs", "action", "day_idx", "step"))
    n_rows = obs.shape[0] if obs.ndim else 0
    if not n_rows or n_rows % _STEPS_PER_DAY:
        raise ValueError("Expert archive must contain complete, nonempty 96-step days")

    for name, values, width in (("obs", obs, OBS_DIM), ("action", actions, N_SLOTS + 1)):
        if values.shape != (n_rows, width) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Expert {name} must be finite float32 with shape ({n_rows}, {width})")
    if np.any((actions < 0.0) | (actions > 1.0)):
        raise ValueError("Expert actions must stay within [0, 1]")
    for name, values in (("day_idx", days), ("step", steps)):
        if values.shape != (n_rows,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Expert {name} must be a one-dimensional integer array")

    n_days = n_rows // _STEPS_PER_DAY
    if not np.array_equal(days, np.repeat(np.arange(n_days), _STEPS_PER_DAY)):
        raise ValueError("Expert day indices must identify consecutive complete day groups")
    if not np.array_equal(steps, np.tile(np.arange(_STEPS_PER_DAY), n_days)):
        raise ValueError("Each expert day must contain ordered steps 0 through 95")


def _save_expert_archive(path, arrays):
    """Write a validated archive at a new path, preserving any existing file."""
    _validate_expert_arrays(arrays)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _load_expert_archive(path):
    """Reload and validate the archive before D3 uses its arrays."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    _validate_expert_arrays(arrays)
    return arrays


def _split_expert_days(day_idx):
    """Return fitting and internal validation masks that keep whole source days together."""
    days = np.unique(day_idx)
    if days.size < 2:
        raise ValueError("An internal BC split requires at least two expert days")
    cutoff = int(0.8 * days.size)
    fit = np.isin(day_idx, days[:cutoff])
    return fit, ~fit
