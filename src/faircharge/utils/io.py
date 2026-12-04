"""Run folders, YAML, git hash, and data loading (real -> synthetic -> test fixture).

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_SOURCES = ("auto", "real", "synth", "fixture")


def git_hash() -> str:
    """Current commit, with '-dirty' if there are uncommitted changes; 'unknown' outside git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def save_yaml(obj, path) -> None:
    Path(path).write_text(yaml.safe_dump(obj, sort_keys=False))


def run_dir(algo: str, tag: str, seed: int, root=None) -> Path:
    """results/runs/{algo}/{tag}/seed{s}/ (Playbook 3.4)."""
    return Path(root or REPO_ROOT / "results" / "runs") / algo / tag / f"seed{seed}"


def load_data(source: str = "auto") -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Returns (sessions, prices, source name).

    auto: real data (data/*.parquet, B) if present, else synthetic (data/synth/, B), else the env's test fixture.
    The fixture is for smoke runs only and must never produce reported numbers.
    """
    if source not in DATA_SOURCES:
        raise ValueError(f"source must be one of {DATA_SOURCES}")
    data = REPO_ROOT / "data"
    candidates = {"real": data, "synth": data / "synth"}
    order = ["real", "synth"] if source == "auto" else [source] if source != "fixture" else []
    for name in order:
        folder = candidates[name]
        if (folder / "sessions.parquet").exists() and (folder / "prices.parquet").exists():
            return pd.read_parquet(folder / "sessions.parquet"), pd.read_parquet(folder / "prices.parquet"), name
        if source == name:
            raise FileNotFoundError(f"no {name} data in {folder}")
    from faircharge.env.fixtures import fixture_dataset
    sessions, prices = fixture_dataset()
    return sessions, prices, "fixture"


def load_scenarios(split: str, allow_test: bool = False) -> list | None:
    """Fixed evaluation scenarios from data/scenarios_{split}.json (B), or None if the file does not exist yet.

    The test set is guarded: only C's single test run (C6) passes allow_test=True.
    """
    if split == "test" and not allow_test:
        raise PermissionError("test scenarios are loaded only in C6 (scripts/run_test.py)")
    path = REPO_ROOT / "data" / f"scenarios_{split}.json"
    if not path.exists():
        return None
    obj = json.loads(path.read_text())
    return obj["scenarios"] if isinstance(obj, dict) else obj
