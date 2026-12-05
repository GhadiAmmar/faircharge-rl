"""Synthetic sessions and prices with the real schema, so nobody is blocked.

Owner: B (task B1, due Fri 16:00). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from faircharge.data.clean import temporal_split, to_session_schema
from faircharge.utils import io

START_DAY = "2019-01-07"


def synth_days(n_days: int = 40, start: str = START_DAY) -> list:
    """Consecutive weekdays, like the real data."""
    return list(pd.bdate_range(start, periods=n_days).date)


def synth_sessions(n_days: int = 40, cars_per_day: float = 20.0, seed: int = 0, rate_kw: float = 7.0,
                   dt_h: float = 0.25, steps_per_day: int = 96) -> pd.DataFrame:
    """Workplace days: arrivals peaking 7-10 h, stays 2-10 h, requests 5-30 kWh (Playbook B1)."""
    rng = np.random.default_rng(seed)
    days = synth_days(n_days)
    labels = temporal_split(days)
    steps_per_h = round(1 / dt_h)
    rows = []
    for day in days:
        n = max(1, rng.poisson(cars_per_day))
        morning = rng.random(n) < 0.8
        arr_h = np.where(morning, rng.normal(8.5, 1.0, n), rng.uniform(10.0, 16.0, n))
        arr = np.clip(np.round(arr_h * steps_per_h), 0, steps_per_day - 2).astype(int)
        dep = np.minimum(arr + np.round(rng.uniform(2.0, 10.0, n) * steps_per_h).astype(int), steps_per_day)
        est = np.clip(dep + rng.integers(-steps_per_h, steps_per_h + 1, n), arr + 1, steps_per_day)
        req = np.minimum(rng.uniform(5.0, 30.0, n), rate_kw * (dep - arr) * dt_h)
        user = rng.random(n) < 0.6
        delivered = np.where(user, req * rng.uniform(0.6, 1.0, n), req)
        for j in range(n):
            rows.append({"day": day, "split": labels[day], "arr_step": arr[j], "dep_step": dep[j],
                         "est_dep_step": est[j], "req_kwh": req[j], "req_source": "user" if user[j] else "delivered",
                         "kwh_delivered_real": delivered[j]})
    df = pd.DataFrame(rows)
    df = df.sort_values(["day", "arr_step"], kind="stable").reset_index(drop=True)
    df["session_id"] = [f"synth_{i:04d}" for i in range(len(df))]
    return to_session_schema(df)


def synth_prices(n_days: int = 40, seed: int = 0, steps_per_day: int = 96) -> pd.DataFrame:
    """A two-peak day-ahead curve (morning and evening) in EUR/kWh, with day-to-day level and shape noise."""
    rng = np.random.default_rng(seed + 1)
    days = synth_days(n_days)
    labels = temporal_split(days)
    hours = np.arange(steps_per_day) * 24.0 / steps_per_day
    frames = []
    for day in days:
        base, am, pm = rng.uniform(0.035, 0.055), rng.uniform(0.02, 0.05), rng.uniform(0.03, 0.08)
        curve = (base + am * np.exp(-((hours - rng.uniform(7.5, 9.0)) / 1.5) ** 2)
                 + pm * np.exp(-((hours - rng.uniform(18.0, 20.0)) / 2.0) ** 2))
        curve = np.maximum(curve * (1 + rng.normal(0, 0.03, steps_per_day)), 0.005)
        frames.append(pd.DataFrame({"price_day": day, "step": np.arange(steps_per_day, dtype=np.int16),
                                    "eur_per_kwh": curve.astype(np.float32), "split": labels[day]}))
    return pd.concat(frames, ignore_index=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Write data/synth/sessions.parquet and prices.parquet")
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    station = io.load_yaml(io.REPO_ROOT / "configs" / "station.yaml")
    out = io.REPO_ROOT / "data" / "synth"
    out.mkdir(parents=True, exist_ok=True)
    sessions = synth_sessions(args.days, seed=args.seed, rate_kw=station["rate_kw"], dt_h=station["dt_h"],
                              steps_per_day=station["steps_per_day"])
    prices = synth_prices(args.days, seed=args.seed, steps_per_day=station["steps_per_day"])
    sessions.to_parquet(out / "sessions.parquet", index=False)
    prices.to_parquet(out / "prices.parquet", index=False)
    print(f"wrote {len(sessions)} sessions over {sessions['day'].nunique()} days and "
          f"{prices['price_day'].nunique()} price days to {out}")


if __name__ == "__main__":
    main()
