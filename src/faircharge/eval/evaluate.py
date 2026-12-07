"""Deterministic evaluation of any PolicyFn on a fixed scenario list (Playbook 2.6, 3.4).

Owner: C (task C1, evaluate() due Fri 19:00). Contracts: Team Playbook v2.1, Section 3.

How it works: for every scenario, reset the environment to that exact day, let the policy act for the
whole day (96 steps), score the finished day with metrics.episode_metrics, and collect one row per
scenario. The summary averages those rows.
"""

import numpy as np
import pandas as pd

from faircharge.eval.metrics import episode_metrics

SUMMARY_KEYS = (
    "method", "algo", "owner", "tag", "seed", "split", "n_scenarios", "cost_eur_day", "cost_per_kwh",
    "energy_kwh", "unmet_kwh", "delivered_pct", "served95_pct", "urgent_served_pct", "jain", "gini",
    "min_served", "blocked", "peak_kw", "return", "env_steps", "expert_labels", "wallclock_min",
)

_ACTION_MODES = ("priority", "meta", "power")
# Averaged over scenarios (mean of the per-scenario values; NaN days are skipped).
_MEAN_KEYS = (
    "cost_eur_day", "cost_per_kwh", "energy_kwh", "unmet_kwh", "delivered_pct", "served95_pct",
    "urgent_served_pct", "jain", "gini", "min_served", "blocked", "return",
)


def _play_one_day(policy, env, scenario, weights) -> tuple[list[dict], list[float]]:
    # seed=0 so that any randomness inside the environment is the same on every call
    obs, _ = env.reset(seed=0, options={"scenario": scenario, "weights": weights})
    infos, rewards = [], []
    done = False
    while not done:
        action = policy(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        infos.append(info)
        rewards.append(reward)
        done = bool(terminated or truncated)
    return infos, rewards


def evaluate(policy, scenarios, cfg, action_mode, name, *, env=None, weights=None,
             car_logs=None) -> tuple[pd.DataFrame, dict]:
    """Returns (per-scenario table, summary dict with SUMMARY_KEYS).

    policy: PolicyFn, (obs, env) -> action; must itself be deterministic.
    cfg: EnvConfig (its p_max_kw is used for the station-limit check).
    env: an EVChargeEnv (or anything with the same interface) built with action_mode=action_mode. The
        Section 3.4 signature does not say where sessions and prices come from, so every caller passes the
        environment it already built (agreed with A, used by the training harness).
    weights: (w_c, w_u, w_f) of the reward, set at every reset. Default: the main weights of cfg. Without this a
        preference-conditioned environment would draw random weights; pass one of the Pareto grid points to
        score it at that setting (C5).
    car_logs: optional list; if given, the per-car log of every day (env.episode_log() plus the scenario keys) is
        appended to it, one DataFrame per scenario (C6 stores them). Does not change the table or the summary.

    Columns that describe the run rather than the day (algo, owner, tag, seed, split, env_steps,
    expert_labels, wallclock_min) are None here; the caller (train.py, run_test.py) fills them in.
    """
    if action_mode not in _ACTION_MODES:
        raise ValueError(f"action_mode must be one of {_ACTION_MODES}, got {action_mode!r}")
    if len(scenarios) == 0:
        raise ValueError("evaluate() needs at least one scenario")
    if env is None:
        raise NotImplementedError(
            "evaluate() needs the environment passed as env=... (it does not build one itself)."
        )
    env_mode = getattr(env, "action_mode", action_mode)
    if env_mode != action_mode:
        raise ValueError(f"env was built with action_mode={env_mode!r} but evaluate() got {action_mode!r}")

    weights = (cfg.w_c, cfg.w_u, cfg.w_f) if weights is None else tuple(float(w) for w in weights)
    rows = []
    for scenario in scenarios:
        infos, rewards = _play_one_day(policy, env, scenario, weights)
        log = env.episode_log()
        metrics = episode_metrics(log, infos, rewards, p_max_kw=cfg.p_max_kw)
        rows.append({**scenario, **metrics})
        if car_logs is not None:
            car_logs.append(log.assign(**{k: v for k, v in scenario.items()}))
    table = pd.DataFrame(rows)

    summary = {key: None for key in SUMMARY_KEYS}
    summary["method"] = name
    summary["n_scenarios"] = len(table)
    for key in _MEAN_KEYS:
        summary[key] = float(table[key].mean())
    summary["peak_kw"] = float(table["peak_kw"].max())  # the worst day, not the average
    return table, summary
