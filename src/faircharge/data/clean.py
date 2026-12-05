"""Clean sessions into sessions.parquet: local time, weekdays, step grid, req_kwh, temporal split.

Owner: B (task B1). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.utils import io

TZ = "America/Los_Angeles"
SPLITS = ("train", "val", "test")
MIN_STAY_MIN = 15
ACN_TIME_FORMAT = "%a, %d %b %Y %H:%M:%S GMT"

# Playbook 3.2: column order and dtypes of sessions.parquet (day is a date, stored as date32).
SESSION_DTYPES = {
    "session_id": str, "day": "date", "split": str,
    "arr_step": np.int16, "dep_step": np.int16, "est_dep_step": np.int16,
    "req_kwh": np.float32, "req_source": str, "kwh_delivered_real": np.float32,
}
SESSION_COLUMNS = list(SESSION_DTYPES)


def to_session_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Column order and dtypes of Playbook 3.2; rows sorted by day, arrival, id."""
    out = df[SESSION_COLUMNS].copy()
    out["day"] = pd.to_datetime(out["day"]).dt.date
    for col, dtype in SESSION_DTYPES.items():
        if dtype not in ("date", str):
            out[col] = out[col].astype(dtype)
        elif dtype is str:
            out[col] = out[col].astype(str)
    return out.sort_values(["day", "arr_step", "session_id"], kind="stable").reset_index(drop=True)


def temporal_split(days, fractions=(0.70, 0.15, 0.15)) -> dict:
    """{day: split}: first 70% of the sorted days train, next 15% val, the rest test. Days are never shuffled."""
    days = sorted(set(pd.to_datetime(pd.Series(list(days))).dt.date))
    n = len(days)
    n_train = int(np.floor(fractions[0] * n))
    n_val = int(np.floor(fractions[1] * n))
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    return dict(zip(days, labels))


def _wallclock_min(t: pd.Series, day: pd.Series) -> pd.Series:
    """Local wall-clock minutes since midnight of `day` (so 07:30 is 450 on every day, DST included)."""
    days_after = (pd.to_datetime(t.dt.date) - pd.to_datetime(day)).dt.days
    return days_after * 1440 + t.dt.hour * 60 + t.dt.minute + t.dt.second / 60


def _to_step(minutes: pd.Series, dt_min: float) -> pd.Series:
    return np.round(minutes / dt_min).astype(np.int64)


def _parse_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format=ACN_TIME_FORMAT, utc=True, errors="coerce")


def _latest_input(inputs) -> dict:
    """The user's last entry in the app (largest modifiedAt); {} if the session was never claimed."""
    if not isinstance(inputs, list) or not inputs:
        return {}
    stamped = [(pd.to_datetime(u.get("modifiedAt"), format=ACN_TIME_FORMAT, utc=True, errors="coerce"), i, u)
               for i, u in enumerate(inputs) if isinstance(u, dict)]
    if not stamped:
        return {}
    epoch = pd.Timestamp(0, tz="UTC")
    stamped.sort(key=lambda x: (epoch if pd.isna(x[0]) else x[0], x[1]))
    return stamped[-1][2]


def load_raw(raw_dir, site: str | None = None) -> list[dict]:
    """Sessions in data/raw/acn_*.json (written by acn_download.py), without duplicates.

    When `site` is set (for example "caltech"), only `acn_{site}_*.json` files are read, so a mixed cache
    with another site cannot leak into the cleaned table.
    """
    raw_dir = Path(raw_dir)
    pattern = f"acn_{site}_*.json" if site else "acn_*.json"
    records = {}
    for path in sorted(raw_dir.glob(pattern)):
        for rec in json.loads(path.read_text()):
            records[rec["sessionID"]] = rec
    return list(records.values())


def clean_sessions(records: list[dict], start="2018-11-01", end="2019-12-31", weekdays_only=True,
                   split=(0.70, 0.15, 0.15), rate_kw=7.0, dt_h=0.25, steps_per_day=96) -> tuple[pd.DataFrame, dict]:
    """Raw ACN records -> (sessions in the Playbook 3.2 schema, counts for the data notes)."""
    raw = pd.DataFrame(records)
    stats = {"raw": len(raw)}
    if raw.empty:
        raise ValueError("no raw sessions")
    dt_min = dt_h * 60

    arr = _parse_utc(raw["connectionTime"]).dt.tz_convert(TZ)
    dep = _parse_utc(raw["disconnectTime"]).dt.tz_convert(TZ)
    delivered = pd.to_numeric(raw["kWhDelivered"], errors="coerce")
    keep = arr.notna() & dep.notna() & delivered.notna()
    stats["dropped_missing_times"] = int((~keep).sum())

    short = keep & ((dep - arr) < pd.Timedelta(minutes=MIN_STAY_MIN))
    zero = keep & ~short & (delivered <= 0)
    stats["dropped_under_15min"], stats["dropped_zero_energy"] = int(short.sum()), int(zero.sum())
    keep &= ~short & ~zero

    day = arr.dt.date
    in_range = (pd.to_datetime(day) >= pd.Timestamp(start)) & (pd.to_datetime(day) <= pd.Timestamp(end))
    stats["dropped_out_of_range"] = int((keep & ~in_range).sum())
    keep &= in_range
    if weekdays_only:
        weekend = arr.dt.day_of_week >= 5
        stats["dropped_weekend"] = int((keep & weekend).sum())
        keep &= ~weekend

    raw, arr, dep, delivered, day = raw[keep], arr[keep], dep[keep], delivered[keep], day[keep]
    arr_step = _to_step(_wallclock_min(arr, day), dt_min).clip(0, steps_per_day - 1)
    dep_step = np.maximum(_to_step(_wallclock_min(dep, day), dt_min).clip(upper=steps_per_day), arr_step + 1)
    stats["dep_capped_at_midnight"] = int((_wallclock_min(dep, day) > steps_per_day * dt_min).sum())

    latest = raw["userInputs"].map(_latest_input) if "userInputs" in raw else pd.Series([{}] * len(raw), index=raw.index)
    requested = pd.to_numeric(latest.map(lambda u: u.get("kWhRequested")), errors="coerce")
    has_req = requested > 0
    req = requested.where(has_req, delivered)
    req_source = np.where(has_req, "user", "delivered")

    est_time = _parse_utc(latest.map(lambda u: u.get("requestedDeparture"))).dt.tz_convert(TZ)
    est_step = _to_step(_wallclock_min(est_time, day).fillna(0), dt_min)
    est_step = np.where(est_time.notna(), est_step, dep_step)
    est_step = np.clip(est_step, arr_step + 1, steps_per_day)

    max_kwh = rate_kw * (dep_step - arr_step) * dt_h
    stats["req_clipped"] = int((req > max_kwh + 1e-9).sum())
    req = np.minimum(req, max_kwh)

    out = pd.DataFrame({
        "session_id": raw["sessionID"].astype(str), "day": day, "arr_step": arr_step, "dep_step": dep_step,
        "est_dep_step": est_step, "req_kwh": req, "req_source": req_source, "kwh_delivered_real": delivered,
    })
    labels = temporal_split(out["day"], split)
    out["split"] = out["day"].map(labels)
    out = to_session_schema(out)

    stats["sessions"] = len(out)
    stats["days"] = int(out["day"].nunique())
    stats["days_per_split"] = {s: int(out.loc[out["split"] == s, "day"].nunique()) for s in SPLITS}
    stats["sessions_per_split"] = {s: int((out["split"] == s).sum()) for s in SPLITS}
    stats["share_user_requested"] = float((out["req_source"] == "user").mean())
    return out, stats


def main():
    import argparse

    parser = argparse.ArgumentParser(description="data/raw/acn_*.json -> data/sessions.parquet")
    parser.add_argument("--raw", default=str(io.REPO_ROOT / "data" / "raw"))
    parser.add_argument("--out", default=str(io.REPO_ROOT / "data" / "sessions.parquet"))
    args = parser.parse_args()

    cfg = io.load_yaml(io.REPO_ROOT / "configs" / "data.yaml")
    station = io.load_yaml(io.REPO_ROOT / "configs" / "station.yaml")
    sessions, stats = clean_sessions(
        load_raw(args.raw, site=cfg["site"]), start=str(cfg["start"]), end=str(cfg["end"]),
        weekdays_only=cfg["weekdays_only"], split=tuple(cfg["split"]), rate_kw=station["rate_kw"],
        dt_h=station["dt_h"], steps_per_day=station["steps_per_day"])
    sessions.to_parquet(args.out, index=False)
    print(f"wrote {args.out}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
