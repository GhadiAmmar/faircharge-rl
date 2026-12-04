"""Training entry point: python -m faircharge.rl.train --algo --tag --seed --config --steps

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.

    python -m faircharge.rl.train --algo d3qn --tag main --seed 0 --config configs/algos/d3qn.yaml --steps 300000
    python -m faircharge.rl.train --algo ppo --tag smoke --seed 0 --config configs/algos/ppo.yaml --steps 20000 --data fixture

Run folder: results/runs/{algo}/{tag}/seed{s}/ with config.yaml (incl. git hash), curves.csv, best_model.(zip|pt),
vecnormalize.pkl (SB3 with VecNormalize), val_summary.json, val_per_scenario.parquet, stdout.log.

Optional:
    --data auto|real|synth|fixture   auto = real data if present, else synthetic, else the test fixture
    --eval-every N                   default: configs/eval.yaml budget.eval_every (20000)
    --set key=value                  environment overrides, repeatable, e.g. --set w_f=0.0 (AB1)
    --out DIR                        write the run somewhere else (tests use this)
    --overwrite                      replace an existing run folder
"""
from __future__ import annotations

import argparse
import platform
import shutil
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from faircharge.utils import io
from faircharge.utils.config import load_config
from faircharge.utils.seeding import seed_everything

ACTION_MODES = ("priority", "meta", "power")


class _Tee:
    """Copies everything written to stdout/stderr into stdout.log."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _repo_path(path) -> Path:
    """Paths work from the repo root or from anywhere else."""
    p = Path(path)
    return p if p.is_absolute() or p.exists() else io.REPO_ROOT / p


def _parse_sets(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "gymnasium", "torch", "stable_baselines3", "sb3_contrib"):
        try:
            out[name] = str(__import__(name).__version__)
        except ImportError:
            pass
    return out


def _val_scenarios(sessions, prices):
    """B's fixed validation scenarios if they match the loaded data, else a deterministic default list."""
    from faircharge.env.ev_env import _key
    from faircharge.rl.common import default_scenarios

    scenarios = io.load_scenarios("val")
    if scenarios:
        days = set(sessions.loc[sessions["split"] == "val", "day"].map(_key))
        pdays = set(prices.loc[prices["split"] == "val", "price_day"].map(_key))
        if all(_key(s["day"]) in days and _key(s["price_day"]) in pdays for s in scenarios):
            return scenarios, "data/scenarios_val.json"
        print("[harness] data/scenarios_val.json does not match the loaded data; using default scenarios")
    return default_scenarios(sessions, prices, "val"), "default (2 thin seeds per val day)"


def build(args) -> tuple[dict, object, Path]:
    """Everything except training: config dict, EnvFactory, run folder."""
    from faircharge.rl.common import EnvFactory

    algo_cfg = io.load_yaml(_repo_path(args.config))
    if algo_cfg.get("algo", args.algo) != args.algo:
        raise SystemExit(f"--algo {args.algo} but {args.config} says algo: {algo_cfg['algo']}")
    action_mode = algo_cfg.get("action_mode")
    if action_mode not in ACTION_MODES:
        raise SystemExit(f"{args.config}: action_mode must be one of {ACTION_MODES}, got {action_mode!r}")

    env_overrides = dict(algo_cfg.get("env") or {})
    if "pref_cond" in algo_cfg:
        env_overrides["pref_cond"] = bool(algo_cfg["pref_cond"])
    env_overrides.update(_parse_sets(args.set))
    env_cfg = load_config(io.REPO_ROOT / "configs/station.yaml", io.REPO_ROOT / "configs/env.yaml",
                          io.REPO_ROOT / "configs/data.yaml", **env_overrides)

    eval_every = args.eval_every
    if eval_every is None:
        eval_cfg = io.load_yaml(io.REPO_ROOT / "configs/eval.yaml") if (io.REPO_ROOT / "configs/eval.yaml").exists() else {}
        eval_every = int(algo_cfg.get("eval_every") or (eval_cfg.get("budget") or {}).get("eval_every", 20000))

    sessions, prices, source = io.load_data(args.data)
    val_scenarios, scen_source = _val_scenarios(sessions, prices)
    env_fns = EnvFactory(env_cfg, sessions, prices, action_mode, val_scenarios)

    out = Path(args.out) if args.out else io.run_dir(args.algo, args.tag, args.seed)
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{out} already has a run; pass --overwrite to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = {
        "algo": args.algo, "tag": args.tag, "seed": args.seed, "steps": args.steps, "eval_every": eval_every,
        "action_mode": action_mode, "config_file": str(args.config), "algo_cfg": algo_cfg,
        "env_cfg": asdict(env_cfg), "env_overrides": env_overrides, "data_source": source,
        "val_scenarios": scen_source, "n_val_scenarios": len(val_scenarios), "git_hash": io.git_hash(),
        "versions": _versions(), "command": " ".join(["python -m faircharge.rl.train", *sys.argv[1:]]),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return cfg, env_fns, out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", required=True)
    parser.add_argument("--tag", required=True)      # tune_{i} | main | ab1 | ab3 | ab4 | pref | grid_wc{..}_wf{..}
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--data", default="auto", choices=io.DATA_SOURCES)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from faircharge.rl.registry import get_trainer

    trainer = get_trainer(args.algo)                 # fail fast, before any folder is created
    cfg, env_fns, out = build(args)
    io.save_yaml(cfg, out / "config.yaml")

    log = open(out / "stdout.log", "w", encoding="utf-8")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old_out, log), _Tee(old_err, log)
    start = time.time()
    try:
        print(f"[harness] {args.algo} tag={args.tag} seed={args.seed} steps={args.steps:,} "
              f"action_mode={cfg['action_mode']} data={cfg['data_source']} val={cfg['n_val_scenarios']} scenarios "
              f"({cfg['val_scenarios']}) git={cfg['git_hash']}")
        if cfg["data_source"] == "fixture":
            print("[harness] WARNING: fixture data is for smoke runs only; never report these numbers")
        print(f"[harness] run folder: {out}")
        seed_everything(args.seed)
        trainer(cfg, env_fns, out)
        cfg["status"] = "done"
    except BaseException as exc:
        cfg["status"] = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        cfg["wallclock_min"] = round((time.time() - start) / 60, 2)
        io.save_yaml(cfg, out / "config.yaml")
        sys.stdout, sys.stderr = old_out, old_err
        log.close()
    print(f"[harness] done in {cfg['wallclock_min']} min -> {out}")
    return out


if __name__ == "__main__":
    main()
