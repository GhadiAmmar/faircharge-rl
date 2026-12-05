"""Calibrate thinning q and write scenarios_val.json and scenarios_test.json (tag scenarios-v1).

Owner: B (task B2). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.env.ev_env import _key
from faircharge.utils import io

TARGET_PEAK = 14.0          # about 14 of 16 ports (Playbook 2.1)
CALIB_SEEDS = 8             # thinning seeds averaged when calibrating q on train


def day_intervals(sessions: pd.DataFrame, day) -> tuple[np.ndarray, np.ndarray]:
    """Arrival and departure steps for one calendar day."""
    g = sessions[sessions["day"].map(_key) == _key(day)]
    return g["arr_step"].to_numpy(np.int64), g["dep_step"].to_numpy(np.int64)


def peak_occupancy(arr: np.ndarray, dep: np.ndarray, keep: np.ndarray | None = None,
                   steps: int = 96) -> int:
    """Maximum number of cars present at any 15-minute step."""
    if keep is not None:
        arr, dep = arr[keep], dep[keep]
    if arr.size == 0:
        return 0
    occ = np.zeros(steps + 1, dtype=np.int32)
    np.add.at(occ, arr, 1)
    np.add.at(occ, np.minimum(dep, steps), -1)
    return int(occ.cumsum()[:-1].max())


def mean_peak_occupancy(day_arrays: list[tuple[np.ndarray, np.ndarray]], q: float,
                        seeds: int = CALIB_SEEDS, steps: int = 96) -> float:
    """Mean over train days of the peak occupancy under thinning probability q."""
    peaks = []
    for i, (arr, dep) in enumerate(day_arrays):
        day_peaks = []
        for s in range(seeds):
            keep = np.random.default_rng(10_000 * i + s).random(arr.size) < q
            day_peaks.append(peak_occupancy(arr, dep, keep, steps))
        peaks.append(float(np.mean(day_peaks)))
    return float(np.mean(peaks)) if peaks else 0.0


def calibrate_thin_q(sessions: pd.DataFrame, target: float = TARGET_PEAK, steps: int = 96,
                     seeds: int = CALIB_SEEDS, tol: float = 0.15) -> tuple[float, dict]:
    """Binary-search q on train days so mean peak occupancy is about `target` ports."""
    train = sessions[sessions["split"] == "train"]
    days = sorted(train["day"].map(_key).unique())
    day_arrays = [day_intervals(train, d) for d in days]
    full = mean_peak_occupancy(day_arrays, 1.0, seeds=1, steps=steps)
    if full <= target:
        return 1.0, {"q": 1.0, "mean_peak_at_q": full, "mean_peak_unthinned": full, "n_train_days": len(days)}

    lo, hi = 1e-3, 1.0
    best_q, best_peak = 1.0, full
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        peak = mean_peak_occupancy(day_arrays, mid, seeds=seeds, steps=steps)
        if abs(peak - target) < abs(best_peak - target):
            best_q, best_peak = mid, peak
        if abs(peak - target) <= tol:
            best_q, best_peak = mid, peak
            break
        if peak > target:
            hi = mid
        else:
            lo = mid
    return float(best_q), {
        "q": float(best_q),
        "mean_peak_at_q": float(best_peak),
        "mean_peak_unthinned": float(full),
        "n_train_days": len(days),
        "target": target,
    }


def build_scenarios(sessions: pd.DataFrame, prices: pd.DataFrame, split: str,
                    per_day: int = 10) -> list[dict]:
    """Each held-out day x `per_day` thinning seeds, each paired with a price day of the same split."""
    days = sorted(sessions.loc[sessions["split"] == split, "day"].map(_key).unique())
    pdays = sorted(prices.loc[prices["split"] == split, "price_day"].map(_key).unique())
    if not days or not pdays:
        raise ValueError(f"no {split} days in sessions or prices")
    pday_set = set(pdays)
    out = []
    for i, day in enumerate(days):
        # Prefer the same calendar day when that price curve exists in the split; else a stable pick.
        base = day if day in pday_set else pdays[i % len(pdays)]
        for s in range(per_day):
            price_day = base if s == 0 else pdays[(i + s) % len(pdays)]
            out.append({"day": day, "thin_seed": i * per_day + s, "price_day": price_day})
    return out


def write_scenarios(path, q: float, scenarios: list[dict]) -> None:
    path = Path(path)
    path.write_text(json.dumps({"q": q, "scenarios": scenarios}, indent=2) + "\n")


def update_data_yaml(path, q: float) -> None:
    """Rewrite thin_q in configs/data.yaml, leaving the rest of the file untouched in order."""
    path = Path(path)
    lines, out = path.read_text().splitlines(keepends=True), []
    for line in lines:
        if line.lstrip().startswith("thin_q:"):
            out.append(f"thin_q: {q!r}                # calibrated so peak occupancy is about 14 of 16 ports\n")
        else:
            out.append(line)
    path.write_text("".join(out))


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Calibrate thin_q and write scenarios_{val,test}.json")
    parser.add_argument("--target-peak", type=float, default=TARGET_PEAK)
    parser.add_argument("--per-day", type=int, default=None)
    args = parser.parse_args()

    root = io.REPO_ROOT
    cfg = io.load_yaml(root / "configs" / "data.yaml")
    station = io.load_yaml(root / "configs" / "station.yaml")
    sessions = pd.read_parquet(root / "data" / "sessions.parquet")
    prices = pd.read_parquet(root / "data" / "prices.parquet")
    per_day = args.per_day or int(cfg["scenarios_per_day"])

    q, stats = calibrate_thin_q(sessions, target=args.target_peak, steps=station["steps_per_day"])
    update_data_yaml(root / "configs" / "data.yaml", q)
    for split in ("val", "test"):
        scenarios = build_scenarios(sessions, prices, split, per_day=per_day)
        write_scenarios(root / "data" / f"scenarios_{split}.json", q, scenarios)
        stats[f"n_{split}_scenarios"] = len(scenarios)
        stats[f"n_{split}_days"] = sessions.loc[sessions["split"] == split, "day"].nunique()

    print(json.dumps(stats, indent=2))
    print(f"wrote configs/data.yaml thin_q={q!r}")
    print(f"wrote data/scenarios_val.json and data/scenarios_test.json ({per_day} seeds/day)")


if __name__ == "__main__":
    main()
