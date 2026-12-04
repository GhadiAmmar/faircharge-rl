"""Small hand-made sessions and prices with the real schema (Playbook 3.2), for env tests and profiling.

Owner: A (task A1). This is NOT B's synthetic data (data/synth.py); it only keeps the env testable until B's
data lands, and stays as the env's unit-test fixture afterwards.
"""
import numpy as np
import pandas as pd

DAY = "2019-01-07"


def two_peak_prices(day: str = DAY, split: str = "train", steps: int = 96) -> pd.DataFrame:
    """A day-ahead curve with a morning and an evening peak, in EUR/kWh."""
    hours = np.arange(steps) * 24.0 / steps
    curve = 0.06 + 0.05 * np.exp(-((hours - 8.5) / 1.5) ** 2) + 0.08 * np.exp(-((hours - 19.0) / 2.0) ** 2)
    return pd.DataFrame({"price_day": day, "step": np.arange(steps, dtype=np.int16),
                         "eur_per_kwh": curve.astype(np.float32), "split": split})


def three_car_day(split: str = "train") -> pd.DataFrame:
    """c1: 08:00-12:00, 10 kWh. c2: 08:30-18:00 (estimate 17:30), 20 kWh. c3: 09:00-10:00, 5 kWh (urgent)."""
    return pd.DataFrame({
        "session_id": ["c1", "c2", "c3"],
        "day": DAY,
        "split": split,
        "arr_step": np.array([32, 34, 36], dtype=np.int16),
        "dep_step": np.array([48, 72, 40], dtype=np.int16),
        "est_dep_step": np.array([48, 70, 40], dtype=np.int16),
        "req_kwh": np.array([10.0, 20.0, 5.0], dtype=np.float32),
        "req_source": "user",
        "kwh_delivered_real": np.array([10.0, 20.0, 5.0], dtype=np.float32),
    })


def busy_days(n_days: int = 3, cars_per_day: int = 30, seed: int = 0, split: str = "train",
              start_offset: int = 0) -> pd.DataFrame:
    """Random workplace days: arrivals 07-10 h, stays 2-10 h, requests 5-30 kWh clipped to what 7 kW can deliver."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(start_offset, start_offset + n_days):
        day = (pd.Timestamp(DAY) + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        arr = rng.integers(28, 41, cars_per_day)
        dep = np.minimum(arr + rng.integers(8, 41, cars_per_day), 96)
        est = np.clip(dep + rng.integers(-4, 5, cars_per_day), arr + 1, 96)
        req = np.minimum(rng.uniform(5, 30, cars_per_day), 7.0 * (dep - arr) * 0.25)
        for j in range(cars_per_day):
            rows.append((f"{day}_{j:03d}", day, split, arr[j], dep[j], est[j], req[j], "user", req[j]))
    df = pd.DataFrame(rows, columns=["session_id", "day", "split", "arr_step", "dep_step", "est_dep_step",
                                     "req_kwh", "req_source", "kwh_delivered_real"])
    return df.astype({"arr_step": np.int16, "dep_step": np.int16, "est_dep_step": np.int16,
                      "req_kwh": np.float32, "kwh_delivered_real": np.float32})


def busy_prices(n_days: int = 3, split: str = "train", start_offset: int = 0) -> pd.DataFrame:
    days = [(pd.Timestamp(DAY) + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
            for d in range(start_offset, start_offset + n_days)]
    return pd.concat([two_peak_prices(day, split) for day in days], ignore_index=True)


def fixture_dataset(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train (6 days), val (2) and test (2) splits with the real schema. For smoke runs only, never for results."""
    sessions, prices = [], []
    for split, n_days, offset in (("train", 6, 0), ("val", 2, 6), ("test", 2, 8)):
        sessions.append(busy_days(n_days=n_days, seed=seed + offset, split=split, start_offset=offset))
        prices.append(busy_prices(n_days=n_days, split=split, start_offset=offset))
    return pd.concat(sessions, ignore_index=True), pd.concat(prices, ignore_index=True)
