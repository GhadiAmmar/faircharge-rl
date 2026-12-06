"""Launch or preflight D4 on the pinned B2 training and validation inputs."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
from unittest.mock import patch

import pandas as pd
import yaml

from faircharge.rl import train
from faircharge.utils import io

B2_RELEASE = "0a7f33c7c6dbdea7f6f91d48768eda9b4bc70cb5"
ROOT = io.REPO_ROOT
TAGS = tuple(f"tune_{i}" for i in range(8))


def checked_data():
    """Verify the release inputs and read only training and validation rows."""
    paths = ("data/sessions.parquet", "data/prices.parquet", "data/scenarios_val.json", "configs/data.yaml")
    for path in paths:
        blob = subprocess.check_output(["git", "show", f"{B2_RELEASE}:{path}"], cwd=ROOT)
        local = (ROOT / path).read_bytes()
        if not path.endswith(".parquet"):
            local = local.replace(b"\r\n", b"\n")
        if hashlib.sha256(local).digest() != hashlib.sha256(blob).digest():
            raise SystemExit(f"Official input differs from scenarios-v1: {path}")

    dataset_cfg = io.load_yaml(ROOT / "configs/data.yaml")
    manifest = json.loads((ROOT / "data/scenarios_val.json").read_text())
    scenarios, q = manifest["scenarios"], manifest["q"]
    if q != dataset_cfg["thin_q"] or not 0 < q <= 1:
        raise SystemExit("Validation manifest and calibrated thin_q disagree")

    sessions = pd.read_parquet(ROOT / paths[0], filters=[("split", "in", ["train", "val"])])
    prices = pd.read_parquet(ROOT / paths[1], filters=[("split", "in", ["train", "val"])])
    if set(sessions["split"]) != {"train", "val"} or set(prices["split"]) != {"train", "val"}:
        raise SystemExit("Official data must contain only the training and validation splits")
    val_days = set(sessions.loc[sessions["split"] == "val", "day"].astype(str))
    price_days = set(prices.loc[prices["split"] == "val", "price_day"].astype(str))
    cases_per_day = Counter(s["day"] for s in scenarios)
    unique = {(s["day"], s["thin_seed"]) for s in scenarios}
    if (len(scenarios) != 450 or len(unique) != 450 or len(val_days) != 45
            or cases_per_day != dict.fromkeys(val_days, 10)
            or any(s["price_day"] not in price_days for s in scenarios)):
        raise SystemExit("Official validation must contain the fixed 45 days × 10 cases")
    return sessions, prices, scenarios, q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", choices=(*TAGS, "main"), default="tune_0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preflight", action="store_true", help="Verify inputs and budget without training")
    args = parser.parse_args()
    budget = io.load_yaml(ROOT / "configs/eval.yaml")["budget"]
    tuning = args.tag in TAGS
    if (tuning and args.seed != 0) or (not tuning and args.seed not in range(budget["main_seeds"])):
        parser.error("Use seed 0 for tuning and seeds 0–4 for main")
    config = ROOT / ("configs/algos/tune/masked_ppo/" + args.tag + ".yaml" if tuning
                     else "configs/algos/masked_ppo_tuned.yaml")
    algo = io.load_yaml(config)
    if algo["algo"] != "masked_ppo" or algo["action_mode"] != "meta":
        parser.error("Official D4 requires Masked PPO in meta mode")
    sessions, prices, scenarios, q = checked_data()
    requested = budget["tune_steps"] if tuning else budget["main_steps"]
    rollout = int(algo["n_steps"]) * int(algo.get("n_envs", 1))
    expected_actual = math.ceil(requested / rollout) * rollout
    print(f"{args.tag} seed {args.seed}: {len(scenarios)} fixed cases, thin_q={q}, "
          f"requested={requested:,}, expected actual={expected_actual:,} steps")
    if args.preflight:
        return

    def real_only(source):
        if source != "real":
            raise ValueError("Official D4 requires real data")
        return sessions, prices, "real"

    def fixed_validation(_sessions, _prices):
        return scenarios, "data/scenarios_val.json"

    commands = ["--algo", "masked_ppo", "--tag", args.tag, "--seed", str(args.seed),
                "--config", str(config.relative_to(ROOT)), "--steps", str(requested),
                "--data", "real", "--eval-every", str(budget["eval_every"])]
    with patch.object(train.io, "load_data", real_only), patch.object(train, "_val_scenarios", fixed_validation):
        run = Path(train.main(commands))
    summary = json.loads((run / "val_summary.json").read_text())
    actual = int(summary["env_steps"])
    record = {"requested_timesteps": requested, "actual_timesteps": actual, "rollout_timesteps": rollout,
              "best_checkpoint_timestep": summary["best_env_step"], "validation_scenarios": len(scenarios),
              "data_commit": B2_RELEASE, "thin_q": q}
    with (run / "timesteps.json").open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2)
        out.write("\n")
    if actual != expected_actual:
        raise RuntimeError(f"Observed {actual:,} steps, expected {expected_actual:,}; review timesteps.json")
    print(f"Requested {requested:,}; ran {actual:,}; checkpoint at {summary['best_env_step']:,}.")


if __name__ == "__main__":
    main()
