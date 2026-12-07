"""B6: evaluate AB3 (sort_slots_by=arrival) checkpoints on the held-out test scenarios.

Owner: B (task B6). Post-C6 owner-B evaluation of the AB3 ablation (not in the C6 freeze list).
Writes next to each run, same layout C6 uses for main:

    results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/test_summary.json
    results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/test_per_scenario.parquet

    python scripts/b6_eval_ab3_test.py
    python scripts/b6_eval_ab3_test.py --force   # overwrite existing test_* files
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from faircharge.env.ev_env import EVChargeEnv
from faircharge.eval.evaluate import evaluate
from faircharge.eval.methods import env_config_of_run, load_run_config, repo_config, scenarios_for, to_jsonable
from faircharge.rl.registry import load_policy
from faircharge.utils import io

OWN = ("ppo", "percar_ppo")
TAG = "ab3"
SEEDS = (0, 1, 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing test_summary / parquet")
    ap.add_argument("--algos", nargs="*", default=list(OWN), choices=list(OWN))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    args = ap.parse_args(argv)

    sessions, prices, source = io.load_data("real")
    scenarios, scen_source = scenarios_for("test", sessions, prices, allow_test=True)
    cfg_default = repo_config()
    print(f"[b6-ab3] data={source}; {len(scenarios)} test scenarios from {scen_source}")

    jobs = []
    for algo in args.algos:
        for seed in args.seeds:
            run = io.run_dir(algo, TAG, seed)
            summ = run / "test_summary.json"
            if summ.exists() and not args.force:
                print(f"[b6-ab3] skip {run.relative_to(io.REPO_ROOT)} (test_summary.json exists)")
                continue
            if not (run / "best_model.zip").exists():
                raise SystemExit(f"missing checkpoint: {run / 'best_model.zip'}")
            jobs.append((algo, seed, run))

    if not jobs:
        print("[b6-ab3] nothing to evaluate")
        return 0

    for algo, seed, run in jobs:
        start = time.time()
        mode = load_run_config(run).get("action_mode") or "priority"
        env_cfg = env_config_of_run(run)
        env = EVChargeEnv(env_cfg, sessions, prices, "test", action_mode=mode, scenarios=scenarios)
        table, summary = evaluate(
            load_policy(run), scenarios, env_cfg, mode, f"{algo}/{TAG}/seed{seed}", env=env,
            weights=(cfg_default.w_c, cfg_default.w_u, cfg_default.w_f),
        )
        val = run / "val_summary.json"
        trained = json.loads(val.read_text()) if val.exists() else {}
        summary.update(
            algo=algo, owner="B", tag=TAG, seed=seed, split="test", data_source=source,
            git_hash=io.git_hash(), wallclock_min=round((time.time() - start) / 60, 3),
            env_steps=trained.get("env_steps"), checkpoint=run.relative_to(io.REPO_ROOT).as_posix(),
            note="B6 post-C6 AB3 test eval (ablation; not in frozen_for_test.yaml)",
        )
        table.to_parquet(run / "test_per_scenario.parquet")
        (run / "test_summary.json").write_text(json.dumps(summary, indent=2, default=to_jsonable))
        print(
            f"[b6-ab3] {algo:12s} seed{seed}  return {summary['return']:9.3f}  "
            f"unmet {summary['unmet_kwh']:7.2f}  jain {summary['jain']:.3f}  "
            f"({summary['wallclock_min']} min)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
