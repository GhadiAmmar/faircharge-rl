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
    """Hourly EUR/MWh -> (price_day, step, eur_per_kwh), interpolated to 15 minutes within each calendar day.

    Each day is interpolated on its own, so the last quarter hours of a day never use the next day's price.
    That keeps train / val / test boundaries leak-free once days are assigned to splits. Within a day, a
    missing wall-clock hour (March DST) is filled from neighbouring hours of that same day; the last hour
    of the day is held flat through midnight.
    """
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    h = hourly.dropna().assign(local_time=lambda d: d["local_time"].dt.floor("h"))
    h = h[(h["local_time"] >= lo) & (h["local_time"] < hi + pd.Timedelta(days=1))]
    series = h.groupby("local_time")["eur_per_mwh"].mean()

    step = pd.Timedelta(days=1) / steps_per_day
    frames, filled_hours = [], 0
    for day in pd.date_range(lo, hi, freq="D"):
        if weekdays_only and day.day_of_week >= 5:
            continue
        day_hours = pd.date_range(day, day + pd.Timedelta(hours=23), freq="h")
        day_series = series.reindex(day_hours)
        filled_hours += int(day_series.isna().sum())
        # Within the day only: no look-ahead to the next calendar day.
        day_series = day_series.interpolate(method="time", limit_direction="both")
        if day_series.isna().any():
            continue
        grid_q = pd.date_range(day, day + pd.Timedelta(days=1) - step, freq=step)
        # Reindex onto quarter hours, then fill only forward/back within this day (23:15..23:45 = hour 23).
        quarter = day_series.reindex(day_series.index.union(grid_q)).interpolate(method="time").reindex(grid_q)
        quarter = quarter.ffill().bfill()
        frames.append(pd.DataFrame({
            "price_day": day.date(),
            "step": np.arange(steps_per_day, dtype=np.int16),
            "eur_per_kwh": (quarter.to_numpy() / 1000.0).astype(np.float32),
        }))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["price_day", "step", "eur_per_kwh"])
    out.attrs["filled_hours"] = filled_hours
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
    """Keep only days with steps 0..T-1 exactly once, all finite prices, and a positive mean."""
    expected = set(range(steps_per_day))
    bad, reasons = set(), {"missing_or_duplicate_steps": 0, "non_finite": 0, "non_positive_mean": 0}
    for day, g in prices.groupby("price_day", sort=False):
        steps = g["step"].to_numpy()
        vals = g["eur_per_kwh"].to_numpy(dtype=np.float64)
        if set(steps.tolist()) != expected or len(steps) != steps_per_day:
            bad.add(day)
            reasons["missing_or_duplicate_steps"] += 1
            continue
        if not np.isfinite(vals).all():
            bad.add(day)
            reasons["non_finite"] += 1
            continue
        if not vals.mean() > 0:
            bad.add(day)
            reasons["non_positive_mean"] += 1
    out = prices[~prices["price_day"].isin(bad)].reset_index(drop=True)
    return out, {
        "dropped_price_days": len(bad),
        "negative_quarter_hours": int((out["eur_per_kwh"] < 0).sum()) if len(out) else 0,
        **reasons,
    }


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
