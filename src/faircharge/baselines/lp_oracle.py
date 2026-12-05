"""Perfect-foresight LP oracle (Playbook 2.5, 9.1) and power_to_priority (9.3).

Owner: D (task D1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from faircharge.baselines.rules import afap
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.obs import OCC, PORT
from faircharge.eval.metrics import episode_metrics

# NOTE for D: Playbook 3.4 lists solve_oracle(scenario, cfg) and power_to_priority(p_slots), while the tested code
# in 9.1 and 9.3 uses the signatures below. Settle one version with the team before M1.


def solve_oracle(cars, price, cfg, w=None) -> dict:
    """cars: list of (arr_step, dep_step, req_kwh); price: (96,) EUR/kWh.

    If w is omitted, use the reward weights from cfg.
    Returns {"p": (n_cars, 96), "unmet", "z", "cost_eur"}.
    """
    wc, wu, wf = (cfg.w_c, cfg.w_u, cfg.w_f) if w is None else w
    T, dt, P, r = cfg.steps_per_day, cfg.dt_h, cfg.p_max_kw, cfg.rate_kw
    c_ref = price.mean() * P * dt

    # Decision variables
    idx = [(j, t) for j, (a, d, e) in enumerate(cars)
           for t in range(a, min(d, T))]

    nP, nJ = len(idx), len(cars)
    nV = nP + nJ + 1

    # Initialize objective and constraints
    c = np.zeros(nV)
    A = lil_matrix((T + 3 * nJ, nV))
    b = np.zeros(T + 3 * nJ)

    for k, (j, t) in enumerate(idx):
        c[k] = wc * price[t] * dt / c_ref
        A[t, k] = 1.0
        A[T + j, k] = dt
        A[T + nJ + j, k] = -dt
        A[T + 2 * nJ + j, k] = -dt / cars[j][2]

    c[nP:nP + nJ] = wu / cfg.e_norm_kwh
    c[-1] = -wf * T

    b[:T] = P
    for j, (a, d, e) in enumerate(cars):
        b[T + j] = e
        A[T + nJ + j, nP + j] = -1.0
        b[T + nJ + j] = -e
        A[T + 2 * nJ + j, -1] = 1.0

    # Variable bounds
    bounds = [(0, r)] * nP + [(0, None)] * nJ + [(0, 1)]

    # Solve the LP
    res = linprog(c, A_ub=A.tocsr(), b_ub=b,
                  bounds=bounds, method="highs")
    assert res.status == 0, res.message

    # Reconstruct charging schedule
    p = np.zeros((nJ, T))
    for k, (j, t) in enumerate(idx):
        p[j, t] = res.x[k]

    return {
        "p": p,
        "unmet": res.x[nP:nP + nJ],
        "z": res.x[-1],
        "cost_eur": float((p.sum(0) * price * dt).sum())
    }


def _collect_oracle_inputs(env, scenario):
    """Run AFAP and return admitted session rows and LP tuples in the same order."""
    if env.action_mode != "priority":
        raise ValueError("AFAP admission requires a priority-mode environment")

    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    while True:
        obs, _, terminated, truncated, _ = env.step(afap(obs, env))
        if terminated or truncated:
            break

    log = env.episode_log()
    admitted = log.loc[~log["blocked"]].reset_index(drop=True)
    cars = list(admitted[["arr_step", "dep_step", "req_kwh"]].itertuples(index=False, name=None))
    return admitted, cars


def _charging_oracle_inputs(admitted, cars):
    """Keep zero-request sessions out of the LP's inverse-demand fairness constraints."""
    needs_energy = admitted["req_kwh"] > 0
    charging_cars = [car for car, needs in zip(cars, needs_energy, strict=True) if needs]
    return needs_energy, charging_cars


def _oracle_replay_policy(admitted, powers, cfg):
    """Build a power-mode policy for the same scenario used during admission."""
    by_port = np.zeros((cfg.steps_per_day, cfg.n_ports), dtype=np.float32)
    intervals = admitted[["port", "arr_step", "dep_step"]].itertuples(index=False, name=None)
    for (port, start, end), row in zip(intervals, powers, strict=True):
        by_port[start:end, port] = row[start:end]

    def policy(obs, env):
        table = env.ev_table()
        occupied = table[:, OCC] > 0
        ports = table[occupied, PORT].astype(int)
        action = np.zeros(cfg.n_ports, dtype=np.float32)
        action[occupied] = by_port[env.t, ports]
        return action

    return policy


def power_to_priority(p_slots, cfg) -> np.ndarray:
    """Oracle powers in slot order -> 17-dim priority action (budget + 16 priorities), for behaviour cloning."""
    action = np.zeros(17, dtype=np.float32)
    action[0] = min(1.0, p_slots.sum() / cfg.p_max_kw)
    action[1:] = p_slots / cfg.rate_kw
    return action


def _scenario_price_curve(prices, split, scenario):
    """Select the known price day in step order, as the environment does at reset."""
    split_prices = prices.loc[prices["split"] == split] if "split" in prices else prices
    price_day = pd.Timestamp(scenario["price_day"]).date()
    day_rows = split_prices.loc[pd.to_datetime(split_prices["price_day"]).dt.date == price_day]
    return day_rows.sort_values("step")["eur_per_kwh"].to_numpy(dtype=np.float64)


def _paired_oracle_replay(cfg, sessions, prices, split, scenario):
    """Replay one LP plan in both modes and compare their measured daily outcomes."""
    power_env = EVChargeEnv(cfg, sessions, prices, split, action_mode="power")
    priority_env = EVChargeEnv(cfg, sessions, prices, split, action_mode="priority")
    admitted, cars = _collect_oracle_inputs(priority_env, scenario)
    needs_energy, charging_cars = _charging_oracle_inputs(admitted, cars)
    weights = (cfg.w_c, cfg.w_u, cfg.w_f)
    price = _scenario_price_curve(prices, split, scenario)
    plan = solve_oracle(charging_cars, price, cfg, w=weights)
    if not needs_energy.all():
        # Keep the plan rows aligned with the full admission log for replay and diagnostics.
        powers = np.zeros((len(admitted), cfg.steps_per_day))
        unmet = np.zeros(len(admitted))
        powers[needs_energy] = plan["p"]
        unmet[needs_energy] = plan["unmet"]
        plan = {**plan, "p": powers, "unmet": unmet}
    replay_policy = _oracle_replay_policy(admitted, plan["p"], cfg)

    replays = {}
    options = {"scenario": scenario, "weights": weights}
    for env in (power_env, priority_env):
        obs, reset_info = env.reset(seed=0, options=options)
        steps, infos, rewards = [], [], []
        while True:
            table = env.ev_table()
            planned = replay_policy(obs, env)
            action = power_to_priority(planned, cfg) if env.action_mode == "priority" else planned
            obs, reward, terminated, truncated, info = env.step(action)
            steps.append((table, planned, action))
            infos.append(info)
            rewards.append(reward)
            if terminated or truncated:
                break

        log = env.episode_log()
        replays[env.action_mode] = {
            "scenario": reset_info,
            "steps": steps,
            "infos": infos,
            "log": log,
            "metrics": episode_metrics(log, infos, rewards, p_max_kw=cfg.p_max_kw),
        }

    gap = {
        metric: replays["priority"]["metrics"][metric] - replays["power"]["metrics"][metric]
        for metric in ("energy_kwh", "unmet_kwh", "jain", "cost_eur_day")
    }
    return {"admitted": admitted, "plan": plan, "replays": replays, "gap": gap}
