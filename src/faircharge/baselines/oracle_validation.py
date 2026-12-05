"""D2 validation of the oracle weight grid and default-weight MPC."""
from itertools import product

import numpy as np
import pandas as pd

from faircharge.baselines.lp_oracle import (
    _charging_oracle_inputs,
    _collect_oracle_inputs,
    _oracle_replay_policy,
    _scenario_price_curve,
    solve_oracle,
)
from faircharge.baselines.mpc import mpc_policy
from faircharge.env.ev_env import EVChargeEnv
from faircharge.eval.evaluate import evaluate
from faircharge.utils.io import REPO_ROOT, load_yaml

_WEIGHT_KEYS = ("w_c", "w_u", "w_f")


def _actual_min_served(log):
    """Minimum delivered/requested ratio over admitted cars, following the shared zero-need convention."""
    admitted = log.loc[~log["blocked"]]
    requested = admitted["req_kwh"].to_numpy(dtype=float)
    delivered = admitted["delivered_kwh"].to_numpy(dtype=float)
    ratios = np.divide(delivered, requested, out=np.ones_like(requested), where=requested > 0)
    return float(ratios.min()) if ratios.size else float("nan")


def _score_scenario(policy, env, scenario, method, weights):
    table, _ = evaluate(policy, [scenario], env.cfg, "power", method, env=env, weights=weights)
    row = table.iloc[0].to_dict()
    min_served = _actual_min_served(env.episode_log())
    if not np.isclose(row["min_served"], min_served, atol=1e-9, rtol=0, equal_nan=True):
        raise ValueError(f"Minimum served ratio disagrees with the shared evaluator for {scenario!r}")
    return {**row, "method": method, **dict(zip(_WEIGHT_KEYS, weights)), "min_served": min_served}


def _run_oracle_validation(cfg, sessions, prices, scenarios):
    """Evaluate explicit validation inputs and return per-scenario rows and grouped results."""
    if not scenarios:
        raise ValueError("D2 validation requires a nonempty fixed scenario list")
    opt = load_yaml(REPO_ROOT / "configs" / "opt.yaml")["oracle"]
    grid = list(product(opt["grid_w_c"], [opt["w_u"]], opt["grid_w_f"]))
    mpc_weights = (cfg.w_c, cfg.w_u, cfg.w_f)
    afap_env = EVChargeEnv(cfg, sessions, prices, "val", action_mode="priority")
    power_env = EVChargeEnv(cfg, sessions, prices, "val", action_mode="power")
    rows = []

    for scenario in scenarios:
        admitted, cars = _collect_oracle_inputs(afap_env, scenario)
        needs_energy, charging_cars = _charging_oracle_inputs(admitted, cars)
        price = _scenario_price_curve(prices, "val", scenario)

        for weights in grid:
            plan = solve_oracle(charging_cars, price, cfg, w=weights)
            policy = _oracle_replay_policy(admitted.loc[needs_energy], plan["p"], cfg)
            row = _score_scenario(policy, power_env, scenario, "oracle", weights)
            actual = [row["cost_eur_day"], row["unmet_kwh"], row["energy_kwh"]]
            expected = [plan["cost_eur"], plan["unmet"].sum(), plan["p"].sum() * cfg.dt_h]
            # The float32 power action can accumulate small rounding differences over a full day.
            if not np.allclose(actual, expected, atol=1e-4, rtol=0):
                raise ValueError(f"Oracle replay differs from the LP for {scenario!r} at weights {weights!r}")
            rows.append(row)

        rows.append(_score_scenario(mpc_policy, power_env, scenario, "mpc", mpc_weights))

    per_scenario = pd.DataFrame(rows)
    summary = per_scenario.groupby(["method", *_WEIGHT_KEYS], as_index=False).agg(
        n_scenarios=("day", "size"),
        cost_eur_day=("cost_eur_day", "mean"),
        unmet_kwh=("unmet_kwh", "mean"),
        jain=("jain", "mean"),
        min_served=("min_served", "mean"),
        peak_kw=("peak_kw", "max"),
    )
    return per_scenario, summary
