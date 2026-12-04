"""Shared plumbing for C's scripts: frozen entries, policies, environments, result files.

Owner: C (tasks C2, C6). Contracts: Team Playbook v2.1, Section 3.

Result files (read by scripts/compare.py):
    results/{split}/{stem}.json                 one summary dict (the Playbook 3.4 summary keys) per method
    results/{split}/{stem}_per_scenario.parquet its per-scenario table
    results/{split}/stress/{stress}/{stem}.json (+ _per_scenario.parquet) the same under a stress transform
Learned methods keep their own files in the run folder (val_summary.json, val_per_scenario.parquet,
test_summary.json, test_per_scenario.parquet).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from faircharge.utils import io

EVAL_YAML = io.REPO_ROOT / "configs" / "eval.yaml"
FROZEN_YAML = io.REPO_ROOT / "results" / "frozen_for_test.yaml"
FAMILIES = {"A": ("d3qn", "qrdqn"), "B": ("ppo", "percar_ppo"), "C": ("sac", "td3"), "D": ("masked_ppo", "bc")}


def eval_config(path=None) -> dict:
    return yaml.safe_load(Path(path or EVAL_YAML).read_text()) or {}


def load_frozen(path=None) -> list[dict]:
    """Entries of results/frozen_for_test.yaml (an empty file is an empty list)."""
    return yaml.safe_load(Path(path or FROZEN_YAML).read_text()) or []


def run_folder(entry: dict, seed: int, root=None) -> Path:
    return io.run_dir(entry["algo"], entry["tag"], seed, root)


def load_entry_policy(entry: dict, seed: int, root=None):
    """(policy, action_mode) of one frozen entry and seed."""
    from faircharge.rl.registry import load_policy

    return load_policy(run_folder(entry, seed, root)), entry["action_mode"]


def to_jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def write_result(out_dir, stem: str, table: pd.DataFrame, summary: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / f"{stem}_per_scenario.parquet")
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(summary, indent=2, default=to_jsonable))
    return path


def repo_config(**overrides):
    """EnvConfig from the repo's config files, found from anywhere (not only when started in the repo folder)."""
    from faircharge.utils.config import load_config

    cfg_dir = io.REPO_ROOT / "configs"
    return load_config(cfg_dir / "station.yaml", cfg_dir / "env.yaml", cfg_dir / "data.yaml", **overrides)


def scenarios_for(split: str, sessions, prices, allow_test: bool = False) -> tuple[list[dict], str]:
    """B's fixed scenarios if the file exists and its days are in this data, else A's deterministic defaults.

    Returns (list, source). The fallback matters when the data is a test fixture or synthetic while
    data/scenarios_{split}.json belongs to the real data: those days would not exist and reset() would fail.
    """
    from faircharge.env.ev_env import _key
    from faircharge.rl.common import default_scenarios

    found = io.load_scenarios(split, allow_test=allow_test)
    if found is not None:
        days = set(sessions.loc[sessions["split"] == split, "day"].map(_key))
        price_days = set(prices.loc[prices["split"] == split, "price_day"].map(_key)) \
            if "split" in prices.columns else set(prices["price_day"].map(_key))
        if all(_key(s["day"]) in days and _key(s["price_day"]) in price_days for s in found):
            return found, f"data/scenarios_{split}.json"
        return default_scenarios(sessions, prices, split), "default scenarios (data/scenarios_*.json does not match this data)"
    return default_scenarios(sessions, prices, split), "default scenarios (B's file is not there yet)"
