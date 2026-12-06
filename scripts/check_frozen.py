"""Dry run of results/frozen_for_test.yaml on 2 validation scenarios: every entry and seed must load and play.

Owner: C (task C5). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/check_frozen.py                 # 2 validation scenarios per entry and seed
    python scripts/check_frozen.py --n 5

Catches, before the single test run (C6): a missing run folder or checkpoint, a loader that is not registered, an
action_mode that differs from the one the run was trained with, a policy that crashes in its environment, and any
step above the station limit. Uses validation scenarios only and writes nothing; the numbers are not results.
"""
from __future__ import annotations

import argparse
import sys
import traceback

from faircharge.eval.methods import (env_config_of_run, load_entry_policy, load_frozen, load_run_config, run_folder,
                                     run_is_usable, scenarios_for)
from faircharge.utils import io


def check_entry(entry: dict, seed: int, sessions, prices, scenarios) -> str:
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.evaluate import evaluate

    run = run_folder(entry, seed)
    if not run.exists():
        raise FileNotFoundError(f"no run folder {run}")
    trained_mode = load_run_config(run).get("action_mode")
    if trained_mode and trained_mode != entry["action_mode"]:
        raise ValueError(f"frozen action_mode {entry['action_mode']!r} but the run was trained with {trained_mode!r}")
    status = str(load_run_config(run).get("status", "missing"))
    # A run counts unless training failed: "done", or a time-guard stop with its summary written offline (the
    # pref-SAC runs, 520k of 600k; scripts/finalize_stopped_run.py). C6's run_test.py uses the same rule.
    if not run_is_usable(status):
        raise ValueError(f"config.yaml status is {status!r}")
    policy, mode = load_entry_policy(entry, seed)
    cfg = env_config_of_run(run)
    env = EVChargeEnv(cfg, sessions, prices, "val", action_mode=mode, scenarios=scenarios)
    _, s = evaluate(policy, scenarios, cfg, mode, entry["method"], env=env)
    if s["peak_kw"] > cfg.p_max_kw + 1e-6:
        raise ValueError(f"peak {s['peak_kw']:.3f} kW above the station limit {cfg.p_max_kw} kW")
    note = "done" if status == "done" else "stopped (summary finalized offline)"
    return f"return {s['return']:8.3f}  peak {s['peak_kw']:5.1f} kW  status: {note}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2, help="validation scenarios per entry and seed")
    ap.add_argument("--data", default="auto", choices=list(io.DATA_SOURCES))
    args = ap.parse_args(argv)

    entries = load_frozen()
    sessions, prices, source = io.load_data(args.data)
    scenarios = scenarios_for("val", sessions, prices)[0][: args.n]
    print(f"[check_frozen] {len(entries)} entries; data {source}; {len(scenarios)} validation scenarios each")
    failures = 0
    for entry in entries:
        for seed in entry.get("seeds", [0]):
            name = f"{entry['method']:12s} {entry['algo']}/{entry['tag']}/seed{seed}"
            try:
                print(f"  ok   {name:40s} {check_entry(entry, seed, sessions, prices, scenarios)}", flush=True)
            except Exception as exc:          # report every broken entry, not only the first
                failures += 1
                print(f"  FAIL {name:40s} {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc(limit=2, file=sys.stdout)
    print(f"[check_frozen] {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
