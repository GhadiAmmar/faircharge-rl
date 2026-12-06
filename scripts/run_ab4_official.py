"""Launch AB4 or compare completed checkpoints on the pinned validation cases."""
import argparse
from dataclasses import replace
import json
import subprocess
from unittest.mock import patch

import pandas as pd
import yaml

from faircharge.env.ev_env import EVChargeEnv
from faircharge.eval.evaluate import evaluate
from faircharge.rl import train
from faircharge.rl.common import sb3_kwargs
from faircharge.rl.registry import load_policy
from faircharge.utils import io
from faircharge.utils.config import EnvConfig
from run_masked_ppo_official import B2_RELEASE, checked_data


B3_COMMIT = "aab24f19bf56d48f18be3c0e4b99486c1d9effd6"
B3_CONFIG = "configs/algos/ppo_tune/tune_3.yaml"
AB4_CONFIG = "configs/algos/ppo_ab4.yaml"
PENALTY = 1.0
REQUESTED_STEPS = 300_000
ACTUAL_STEPS = 301_056
EVAL_INTERVAL = 20_000
SCENARIO_KEYS = ["day", "price_day", "thin_seed"]


class OverloadMeter(EVChargeEnv):
    """Record overload after port/need bounds and before the 50 kW station cap."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.measurements = []

    def step(self, action):
        result = super().step(action)
        self.measurements.append(float(result[4]["overload_kw"]))
        return result


def checked_config():
    source = subprocess.check_output(
        ["git", "show", f"{B3_COMMIT}:{B3_CONFIG}"], cwd=io.REPO_ROOT
    )
    priority = yaml.safe_load(source)
    power = io.load_yaml(io.REPO_ROOT / AB4_CONFIG)
    if power != {**priority, "action_mode": "power"}:
        raise SystemExit("AB4 config does not match the pinned B3 winner")
    budget = io.load_yaml(io.REPO_ROOT / "configs/eval.yaml")["budget"]
    if (budget["main_steps"], budget["eval_every"]) != (REQUESTED_STEPS, EVAL_INTERVAL):
        raise SystemExit("Shared budget differs from the agreed AB4 protocol")
    return priority, power


def train_power(seed, sessions, prices, scenarios, q):
    def real_only(source):
        if source != "real":
            raise ValueError("AB4 requires the real fixed inputs")
        return sessions, prices, "real"

    def fixed_validation(_sessions, _prices):
        return scenarios, "data/scenarios_val.json"

    args = [
        "--algo", "ppo", "--tag", "ab4", "--seed", str(seed),
        "--config", AB4_CONFIG, "--steps", str(REQUESTED_STEPS),
        "--eval-every", str(EVAL_INTERVAL), "--data", "real",
        "--set", f"overload_penalty={PENALTY}", "--set", "urgency_shield=false",
    ]
    with patch.object(train.io, "load_data", real_only), patch.object(train, "_val_scenarios", fixed_validation):
        run = train.main(args)
    summary = json.loads((run / "val_summary.json").read_text())
    if summary["env_steps"] != ACTUAL_STEPS or summary["evaluator"] != "eval.evaluate":
        raise RuntimeError(f"AB4 budget or evaluator mismatch in {run}")
    record = {
        "requested_timesteps": REQUESTED_STEPS,
        "actual_timesteps": summary["env_steps"],
        "best_checkpoint_timestep": summary["best_env_step"],
        "data_commit": B2_RELEASE,
        "ppo_config_commit": B3_COMMIT,
        "thin_q": q,
        "overload_penalty": PENALTY,
    }
    with (run / "ab4_provenance.json").open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")


def checked_run(tag, seed, algo, expected_cases):
    folder = io.run_dir("ppo", tag, seed)
    for filename in ("best_model.zip", "vecnormalize.pkl", "config.yaml", "val_summary.json",
                     "val_per_scenario.parquet"):
        if not (folder / filename).is_file():
            raise SystemExit(f"Missing {tag} seed {seed} artifact: {filename}")
    config = io.load_yaml(folder / "config.yaml")
    summary = json.loads((folder / "val_summary.json").read_text())
    table = pd.read_parquet(folder / "val_per_scenario.parquet", columns=SCENARIO_KEYS)
    cases = set(table.astype(str).itertuples(index=False, name=None))
    penalty = PENALTY if tag == "ab4" else 0.0
    env_cfg = EnvConfig(**config["env_cfg"])
    if (config["algo_cfg"] != algo or config["seed"] != seed or config["steps"] != REQUESTED_STEPS
            or config["eval_every"] != EVAL_INTERVAL or config["action_mode"] != algo["action_mode"]
            or config.get("status") != "done" or config["data_source"] != "real"
            or summary["env_steps"] != ACTUAL_STEPS or summary["evaluator"] != "eval.evaluate"
            or env_cfg.overload_penalty != penalty or env_cfg.urgency_shield
            or len(table) != len(expected_cases) or cases != expected_cases):
        raise SystemExit(f"Protocol mismatch in {folder}")
    return folder, replace(env_cfg, overload_penalty=0.0)


def compare(seed, priority, power, sessions, prices, scenarios, q):
    cases = {tuple(str(s[k]) for k in SCENARIO_KEYS) for s in scenarios}
    baseline, base_cfg = checked_run("main", seed, priority, cases)
    raw, raw_cfg = checked_run("ab4", seed, power, cases)
    if base_cfg != raw_cfg or raw_cfg.thin_q != q:
        raise SystemExit("AB4 arms differ in the common environment configuration")
    output = raw / "ab4_common_reward.parquet"
    if output.exists():
        raise SystemExit(f"Comparison already exists: {output}")

    tables = []
    for arm, folder, mode in (("allocator", baseline, "priority"), ("raw_power", raw, "power")):
        env = OverloadMeter(raw_cfg, sessions, prices, "val", action_mode=mode)
        try:
            table, _ = evaluate(load_policy(folder), scenarios, raw_cfg, mode, arm, env=env)
        finally:
            env.close()
        days = raw_cfg.steps_per_day
        if len(env.measurements) != len(table) * days:
            raise RuntimeError("Unexpected number of AB4 telemetry steps")
        by_day = [env.measurements[i:i + days] for i in range(0, len(env.measurements), days)]
        table["arm"] = arm
        table["seed"] = seed
        table["overload_events"] = [sum(kw > 0 for kw in steps) for steps in by_day]
        table["overload_rate"] = table["overload_events"] / days
        table["overload_peak_kw"] = [max(steps) for steps in by_day]
        table["overload_excess_kwh"] = [sum(steps) * raw_cfg.dt_h for steps in by_day]
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_parquet(output, index=False)
    print(f"Wrote paired common-reward and overload results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(3))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="Read-only configuration and input checks")
    modes.add_argument("--compare", action="store_true", help="Replay completed checkpoint pairs, never train")
    args = parser.parse_args()
    priority, power = checked_config()
    sessions, prices, scenarios, q = checked_data()
    if args.compare:
        compare(args.seed, priority, power, sessions, prices, scenarios, q)
        return
    from stable_baselines3 import PPO

    kwargs, ignored = sb3_kwargs(PPO, power, EnvConfig())
    print(f"AB4 seed {args.seed}: {len(scenarios)} fixed cases, thin_q={q}, "
          f"steps {REQUESTED_STEPS:,} requested / {ACTUAL_STEPS:,} expected")
    if "log_std_init" in ignored or kwargs.get("policy_kwargs", {}).get("log_std_init") != power["log_std_init"]:
        raise SystemExit("AB4 requires the B3 shared-harness log_std_init fix before training")
    if not args.preflight:
        train_power(args.seed, sessions, prices, scenarios, q)


if __name__ == "__main__":
    main()
