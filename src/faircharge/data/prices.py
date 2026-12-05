"""ENTSO-e day-ahead prices from the ev2gym package, in EUR/kWh on the 15-minute grid.

Owner: B (task B1). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.data.clean import SPLITS, temporal_split
from faircharge.utils import io

EV2GYM_FILE = "Netherlands_day-ahead-2015-2024.csv"


def ev2gym_price_file() -> Path:
    import ev2gym

    return Path(ev2gym.__file__).resolve().parent / "data" / EV2GYM_FILE


def load_hourly(path=None) -> pd.DataFrame:
    """The ev2gym CSV as (local_time, eur_per_mwh), one row per hour in Netherlands local time.

    Rows from 2023 on use another date format; they are outside our window and parse as NaT.
    """
    raw = pd.read_csv(path or ev2gym_price_file())
    return pd.DataFrame({"local_time": pd.to_datetime(raw["Datetime (Local)"], format="%Y-%m-%d %H:%M:%S",
                                                      errors="coerce"),
                         "eur_per_mwh": pd.to_numeric(raw["Price (EUR/MWhe)"], errors="coerce")})


def to_quarter_hours(hourly: pd.DataFrame, start: str, end: str, weekdays_only: bool = True,
                     steps_per_day: int = 96) -> pd.DataFrame:
    """Hourly EUR/MWh -> (price_day, step, eur_per_kwh), linearly interpolated to 15 minutes.

    Works on local wall-clock hours, so every day has 24 hours: the doubled hour in October is averaged and
    the missing hour in March is interpolated. The last quarter hours of a day interpolate towards the next
    day's first hour.
    """
    lo, hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    h = hourly.dropna().assign(local_time=lambda d: d["local_time"].dt.floor("h"))
    h = h[(h["local_time"] >= lo - pd.Timedelta(hours=1)) & (h["local_time"] <= hi + pd.Timedelta(hours=1))]
    series = h.groupby("local_time")["eur_per_mwh"].mean()
    grid_h = pd.date_range(lo, hi, freq="h")
    missing = grid_h[:-1].difference(series.index)
    series = series.reindex(series.index.union(grid_h)).interpolate(method="time", limit_direction="both")
    step = pd.Timedelta(days=1) / steps_per_day
    grid_q = pd.date_range(lo, hi - step, freq=step)
    quarter = series.reindex(series.index.union(grid_q)).interpolate(method="time").reindex(grid_q)

    out = pd.DataFrame({"price_day": quarter.index.date,
                        "step": ((quarter.index - quarter.index.normalize()) / step).astype(int),
                        "eur_per_kwh": quarter.to_numpy() / 1000.0})
    if weekdays_only:
        out = out[pd.to_datetime(out["price_day"]).dt.day_of_week < 5]
    out = out.astype({"step": np.int16, "eur_per_kwh": np.float32}).reset_index(drop=True)
    out.attrs["filled_hours"] = int(missing.size)   # wall-clock hours absent from the file (1 per March DST day)
    return out


def assign_split(prices: pd.DataFrame, sessions: pd.DataFrame | None = None,
                 fractions=(0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Cut the price days at the same dates as the sessions: up to the last train session day is train, up to the
    last val session day is val, the rest is test.

    Without sessions, the price days themselves are split 70/15/15 in time.
    """
    out = prices.copy()
    days = pd.to_datetime(out["price_day"])
    if sessions is None or sessions.empty:
        labels = temporal_split(out["price_day"], fractions)
        out["split"] = out["price_day"].map(labels)
        return out
    sdays = pd.to_datetime(sessions["day"])
    last_train = sdays[sessions["split"] == "train"].max()
    last_val = sdays[sessions["split"] == "val"].max()
    out["split"] = np.where(days <= last_train, "train", np.where(days <= last_val, "val", "test"))
    return out


def drop_bad_days(prices: pd.DataFrame, steps_per_day: int = 96) -> tuple[pd.DataFrame, dict]:
    """Remove price days that are incomplete or whose mean is not positive (the env needs C_ref > 0)."""
    g = prices.groupby("price_day")["eur_per_kwh"]
    n, mean = g.size(), g.mean()
    bad = set(n.index[n != steps_per_day]) | set(mean.index[mean <= 0])
    out = prices[~prices["price_day"].isin(bad)].reset_index(drop=True)
    return out, {"dropped_price_days": len(bad), "negative_quarter_hours": int((out["eur_per_kwh"] < 0).sum())}


def price_ratio(prices: pd.DataFrame, split: str | None = "train") -> dict:
    """Daily max/mean price ratio (for A's check w_u > 4.8 w_c, Playbook 2.3): mean, median and max over days."""
    p = prices if split is None else prices[prices["split"] == split]
    g = p.groupby("price_day")["eur_per_kwh"]
    ratio = g.max() / g.mean()
    return {"split": split, "days": int(ratio.size), "mean": float(ratio.mean()),
            "median": float(ratio.median()), "max": float(ratio.max())}


def build_prices(start="2018-11-01", end="2019-12-31", weekdays_only=True, sessions=None,
                 fractions=(0.70, 0.15, 0.15), steps_per_day=96, path=None) -> tuple[pd.DataFrame, dict]:
    prices = to_quarter_hours(load_hourly(path), start, end, weekdays_only, steps_per_day)
    filled = prices.attrs.get("filled_hours", 0)
    prices, stats = drop_bad_days(prices, steps_per_day)
    stats["filled_hours"] = filled
    prices = assign_split(prices, sessions, fractions)
    stats["price_days_per_split"] = {s: int(prices.loc[prices["split"] == s, "price_day"].nunique()) for s in SPLITS}
    stats["price_ratio_train"] = price_ratio(prices, "train")
    return prices[["price_day", "step", "eur_per_kwh", "split"]], stats


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ev2gym ENTSO-e prices -> data/prices.parquet")
    parser.add_argument("--sessions", default=str(io.REPO_ROOT / "data" / "sessions.parquet"),
                        help="cleaned sessions, so prices are split at the same dates")
    parser.add_argument("--out", default=str(io.REPO_ROOT / "data" / "prices.parquet"))
    args = parser.parse_args()

    cfg = io.load_yaml(io.REPO_ROOT / "configs" / "data.yaml")
    station = io.load_yaml(io.REPO_ROOT / "configs" / "station.yaml")
    sessions = pd.read_parquet(args.sessions) if Path(args.sessions).exists() else None
    if sessions is None:
        print(f"{args.sessions} not found: splitting the price days on their own")
    prices, stats = build_prices(str(cfg["start"]), str(cfg["end"]), cfg["weekdays_only"], sessions,
                                 tuple(cfg["split"]), station["steps_per_day"])
    prices.to_parquet(args.out, index=False)
    print(f"wrote {args.out}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
