"""Write val_summary.json for runs that a time guard stopped before the harness's last step (no training).

Owner: C (task C3/C5). Contracts: Team Playbook v2.1, Section 3.

Used for the pref-SAC runs (results/runs/pref_sac/pref/seed0-2) that Kaggle's 11.3 h limit stopped after the
520k-step eval of a planned 600k. A stopped run keeps best_model.zip, curves.csv and config.yaml but never reached
the harness's last step, which re-evaluates the best checkpoint and writes val_summary.json + val_per_scenario.parquet.
This script runs exactly that step with the harness's own code (EvalTracker.finish), picks the best checkpoint with
the same rule as EvalTracker.evaluate (validation return, tie-break lower unmet), and marks the run as stopped in
config.yaml and val_summary.json. The committed pref-SAC summaries were made by this logic at commit 9d6e163
(then c3_check/finalize_pref.py outside the repo), Python 3.10.11, real data. Re-running it here
(Python 3.13) reproduced seed 0 to within 1e-7 on every metric.

    python scripts/finalize_stopped_run.py                                   # pref_sac/pref seeds 0-2
    python scripts/finalize_stopped_run.py --algo pref_sac --tag pref --seeds 0 1 2 --force   # regenerate
"""
from __future__ import annotations

import argparse
import csv
import json
import platform

import yaml

from faircharge.rl.callbacks import EvalTracker, _json_default, run_meta
from faircharge.rl.common import EnvFactory
from faircharge.rl.registry import load_policy
from faircharge.rl.train import _val_scenarios
from faircharge.utils import io
from faircharge.utils.config import load_config

GUARD_MIN = 40771.3 / 60          # Kaggle log of the pref-SAC runs: "TIME GUARD: stopped" at 40771.3 s
STATUS = ("stopped by the Kaggle time guard (11.3 h) after the {last}-step eval, planned {planned}; "
          "val_summary written offline by scripts/finalize_stopped_run.py (EvalTracker.finish, no training)")


def finalize(run, sessions, prices, val_scenarios, force: bool = False, wallclock_min: float = GUARD_MIN) -> None:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if (run / "val_summary.json").exists() and not force:
        print(f"{run.name}: val_summary.json already there, skipped (--force to regenerate)")
        return
    env_cfg = load_config(io.REPO_ROOT / "configs/station.yaml", io.REPO_ROOT / "configs/env.yaml",
                          io.REPO_ROOT / "configs/data.yaml", **cfg["env_overrides"])
    env_fns = EnvFactory(env_cfg, sessions, prices, cfg["action_mode"], val_scenarios)

    curves_text = (run / "curves.csv").read_text()          # EvalTracker() rewrites curves.csv: keep the original
    tracker = EvalTracker(run, env_fns, cfg["eval_every"], run_meta(cfg))
    (run / "curves.csv").write_text(curves_text)
    rows = list(csv.DictReader(curves_text.splitlines()))
    for r in rows:                                            # same "best" rule as EvalTracker.evaluate
        key = (float(r["val_return"]), -float(r["val_unmet_kwh"]))
        if tracker.best is None or key > tracker.best[0]:
            tracker.best = (key, int(r["env_step"]), r)
    last = int(rows[-1]["env_step"])
    logged = tracker.best[0][0]

    summary = tracker.finish(load_policy(run), last)          # env_steps = the last eval actually reached
    summary.update(wallclock_min=round(wallclock_min, 2), status="stopped_by_time_guard", steps_planned=cfg["steps"],
                   finalized_offline=f"python {platform.python_version()}")
    (run / "val_summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    cfg.update(status=STATUS.format(last=f"{last // 1000}k", planned=f"{cfg['steps'] // 1000}k"),
               wallclock_min=round(wallclock_min, 2))
    io.save_yaml(cfg, run / "config.yaml")
    print(f"{run.name}: best step {tracker.best[1]:,} | logged {logged:.4f} | re-evaluated {summary['val_return']:.4f}"
          f" | diff {summary['val_return'] - logged:+.4f} | last eval {last:,}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", default="pref_sac")
    ap.add_argument("--tag", default="pref")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true", help="overwrite an existing val_summary.json")
    args = ap.parse_args(argv)

    sessions, prices, source = io.load_data("real")
    if source != "real":
        raise SystemExit(f"real data needed, got {source}")
    val_scenarios, scen_source = _val_scenarios(sessions, prices)
    print(f"python {platform.python_version()} | data={source} | {len(val_scenarios)} val scenarios ({scen_source})")
    for seed in args.seeds:
        run = io.run_dir(args.algo, args.tag, seed)
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        assert cfg["algo"] == args.algo and cfg["seed"] == seed, f"{run}: config says {cfg['algo']} seed {cfg['seed']}"
        finalize(run, sessions, prices, val_scenarios, force=args.force)


if __name__ == "__main__":
    main()
