"""Rule baselines as PolicyFns (Playbook 2.5, 3.4): (obs, env) -> action.

Owner: C (task C1). Contracts: Team Playbook v2.1, Section 3.

A rule answers two questions each step: how much total power may the station use (budget) and in what order
are the cars served (priority). The rules return the 17-vector [budget fraction, priority of slot 1..16] of the
priority action mode, so they go through the same safe allocator as the learned methods.

Exception: round-robin (`rr`) cannot be written as an order plus a budget (the allocator fills cars one after
another, it cannot split power equally), so it returns the 16 slot powers of the power action mode and must be
evaluated with action_mode="power". Use `action_mode_of(policy)` to pick the mode.

Rules read the raw per-slot table env.ev_table() (columns in faircharge.env.obs) and, for the price, the
observation. Everything here is deterministic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.env import obs as O

PRICE_MEDIAN_RANK = 0.5   # obs[PRICE_RANK_IN_DAY] = share of the day's quarter-hours cheaper than now
DEFAULT_URGENT_LAXITY_H = 1.0   # price-aware LLF: "urgent" = laxity under 1 h (Playbook 2.5)


def _priority_from_key(key: np.ndarray, occupied: np.ndarray) -> np.ndarray:
    """Occupied slots ranked by `key`, smallest first: best slot gets 1.0, then 1 - 1/n, ... Empty slots get 0.

    Ties keep slot order (stable sort), so the result is deterministic.
    """
    n = key.size
    priority = np.zeros(n)
    idx = np.flatnonzero(occupied)
    order = idx[np.argsort(key[idx], kind="stable")]
    priority[order] = 1.0 - np.arange(order.size) / n
    return priority


def _action(budget_fraction: float, priority: np.ndarray) -> np.ndarray:
    return np.concatenate([[budget_fraction], priority]).astype(np.float32)


def _ranked_rule(column: int):
    def rule(obs, env) -> np.ndarray:
        table = env.ev_table()
        return _action(1.0, _priority_from_key(table[:, column], table[:, O.OCC] > 0))
    return rule


afap = _ranked_rule(O.ARR_STEP)
afap.__doc__ = "As fast as possible: full budget, cars served in arrival order (earliest arrival first)."
edf = _ranked_rule(O.EST_DEP_STEP)
edf.__doc__ = "Earliest (estimated) departure first, full budget."
llf = _ranked_rule(O.LAXITY_H)
llf.__doc__ = "Least laxity first, full budget."


def make_price_llf(laxity_limit_h: float = DEFAULT_URGENT_LAXITY_H):
    """LLF, but when the price is above the day's median only cars with laxity under `laxity_limit_h` charge.

    Priority mode cannot exclude a car, so the budget does it: above the median the budget is just what the
    urgent cars can take (urgent cars come first in the laxity order, so they get it); no urgent car, no power.
    The limit is the knob tuned on validation (Playbook 2.5, C2); the median rule stays as defined.
    """
    def price_llf(obs, env) -> np.ndarray:
        table = env.ev_table()
        occupied = table[:, O.OCC] > 0
        priority = _priority_from_key(table[:, O.LAXITY_H], occupied)
        if obs[O.PRICE_RANK_IN_DAY] <= PRICE_MEDIAN_RANK:
            return _action(1.0, priority)
        cfg = env.cfg
        urgent = occupied & (table[:, O.LAXITY_H] < laxity_limit_h)
        need_kw = np.minimum(cfg.rate_kw, table[:, O.KWH_LEFT] / cfg.dt_h)
        return _action(min(1.0, float(need_kw[urgent].sum()) / cfg.p_max_kw), priority)

    price_llf.laxity_limit_h = laxity_limit_h
    return price_llf


price_llf = make_price_llf()


def equal_share(need_kw: np.ndarray, budget_kw: float) -> np.ndarray:
    """Water-filling: split `budget_kw` equally, give a car no more than it needs, share what is left."""
    need_kw = np.asarray(need_kw, dtype=float)
    power = np.zeros_like(need_kw)
    waiting = np.flatnonzero(need_kw > 0)
    waiting = waiting[np.argsort(need_kw[waiting], kind="stable")]   # smallest need first
    left = float(budget_kw)
    for k, j in enumerate(waiting):
        share = left / (waiting.size - k)          # equal split among the cars not yet settled
        if need_kw[j] <= share:
            power[j] = need_kw[j]                  # this car is full: what it cannot use stays for the others
            left -= need_kw[j]
        else:
            power[waiting[k:]] = share             # nobody left can be filled: all get the same share
            break
    return power


def rr(obs, env) -> np.ndarray:
    """Round-robin: split the station limit equally, redistributing what full cars cannot use (power mode)."""
    table = env.ev_table()
    cfg = env.cfg
    need_kw = np.where(table[:, O.OCC] > 0, np.minimum(cfg.rate_kw, table[:, O.KWH_LEFT] / cfg.dt_h), 0.0)
    return equal_share(need_kw, cfg.p_max_kw).astype(np.float32)


RULES = {"afap": afap, "rr": rr, "edf": edf, "llf": llf, "price_llf": price_llf}
POWER_MODE_RULES = {"rr"}


def action_mode_of(rule_name: str) -> str:
    """"power" for round-robin, "priority" for every other rule."""
    if rule_name not in RULES:
        raise KeyError(f"unknown rule {rule_name!r}; known: {sorted(RULES)}")
    return "power" if rule_name in POWER_MODE_RULES else "priority"


def configured_rules(laxity_limit_h: float | None = None) -> dict:
    """RULES with price-aware LLF set to the laxity limit of configs/eval.yaml (or the one given)."""
    if laxity_limit_h is None:
        from faircharge.eval.methods import eval_config

        laxity_limit_h = float(eval_config().get("price_llf", {}).get("laxity_limit_h", DEFAULT_URGENT_LAXITY_H))
    return {**RULES, "price_llf": make_price_llf(laxity_limit_h)}


# ----------------------------------------------------------------------------- command line (C2)
def _evaluate_rule(name, policy, cfg, sessions, prices, split, scenarios):
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.evaluate import evaluate

    mode = action_mode_of(name)
    env = EVChargeEnv(cfg, sessions, prices, split, action_mode=mode, scenarios=scenarios)
    return evaluate(policy, scenarios, cfg, mode, name, env=env)


def main(argv=None) -> None:
    """Evaluate the five rules on a split and write results/{split}/{rule}.json; --tune picks price-aware LLF's limit.

        python -m faircharge.baselines.rules --split val
        python -m faircharge.baselines.rules --tune          # validation only; copy the winner into configs/eval.yaml
    """
    import argparse
    import time

    from faircharge.eval.methods import eval_config, scenarios_for, write_result
    from faircharge.utils import io
    from faircharge.utils.config import load_config

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--data", default="auto", choices=list(io.DATA_SOURCES))
    ap.add_argument("--tune", action="store_true", help="tune price-aware LLF's laxity limit on validation")
    ap.add_argument("--allow-test", action="store_true", help="C6 only: the single test run")
    ap.add_argument("--out", default=str(io.REPO_ROOT / "results"))
    args = ap.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test scenarios are used only in C6 (scripts/run_test.py)")
    if args.tune and args.split != "val":
        raise SystemExit("tuning uses validation scenarios only")

    cfg = load_config()
    sessions, prices, source = io.load_data(args.data)
    scenarios, scen_source = scenarios_for(args.split, sessions, prices, allow_test=args.allow_test)
    print(f"[rules] data: {source}; split: {args.split}; scenarios: {len(scenarios)} from {scen_source}")
    if source == "fixture":
        print("[rules] WARNING: fixture data is for smoke runs only; never report these numbers")
    out = Path(args.out)

    if args.tune:
        grid = [float(x) for x in eval_config()["price_llf"]["tune_grid_h"]]
        rows = []
        for limit in grid:
            _, s = _evaluate_rule("price_llf", make_price_llf(limit), cfg, sessions, prices, "val", scenarios)
            rows.append({"laxity_limit_h": limit, "return": s["return"], "unmet_kwh": s["unmet_kwh"],
                         "cost_eur_day": s["cost_eur_day"], "jain": s["jain"]})
        table = pd.DataFrame(rows)
        best = table.sort_values(["return", "unmet_kwh"], ascending=[False, True]).iloc[0]   # as for learned methods
        (out / "tables").mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "tables" / "price_llf_tuning.csv", index=False)
        print(table.round(3).to_string(index=False))
        print(f"[rules] best laxity_limit_h on validation: {best['laxity_limit_h']} "
              f"(by return, tie-break lower unmet). Copy it into configs/eval.yaml (price_llf.laxity_limit_h).")
        return

    for name, policy in configured_rules().items():
        start = time.time()
        table, summary = _evaluate_rule(name, policy, cfg, sessions, prices, args.split, scenarios)
        summary.update(algo=name, owner="C", tag="rules", split=args.split, env_steps=0, expert_labels=0,
                       wallclock_min=round((time.time() - start) / 60, 3), data_source=source,
                       git_hash=io.git_hash())
        write_result(out / args.split, name, table, summary)
        print(f"[rules] {name:10s} return {summary['return']:9.3f}  unmet {summary['unmet_kwh']:7.2f} kWh  "
              f"cost {summary['cost_eur_day']:6.2f} EUR  jain {summary['jain']:.3f}")


if __name__ == "__main__":
    main()
