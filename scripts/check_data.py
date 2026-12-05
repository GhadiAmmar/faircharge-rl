"""Sanity checks on sessions, prices and scenario files.

Owner: B (task B2). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faircharge.data.clean import SESSION_COLUMNS  # noqa: E402
from faircharge.env.ev_env import _key  # noqa: E402
from faircharge.utils import io  # noqa: E402

PRICE_COLUMNS = ["price_day", "step", "eur_per_kwh", "split"]


def _fail(msg: str) -> None:
    raise SystemExit(f"check_data: {msg}")


def check_sessions(path: Path) -> pd.DataFrame:
    s = pd.read_parquet(path)
    if list(s.columns) != SESSION_COLUMNS:
        _fail(f"sessions columns {list(s.columns)} != {SESSION_COLUMNS}")
    if not s["session_id"].is_unique:
        _fail("session_id is not unique")
    if not ((s["dep_step"] > s["arr_step"]) & (s["dep_step"] <= 96) & (s["est_dep_step"] <= 96)).all():
        _fail("arrival/departure steps violate 0..96 rules")
    if not (s["req_kwh"] > 0).all():
        _fail("req_kwh must be positive")
    days = pd.to_datetime(s["day"])
    for a, b in (("train", "val"), ("val", "test")):
        if not days[s["split"] == a].max() < days[s["split"] == b].min():
            _fail(f"split order broken between {a} and {b}")
    print(f"sessions OK: {len(s)} rows, {s['day'].nunique()} days, "
          f"{s.groupby('split')['day'].nunique().to_dict()}")
    return s


def check_prices(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)
    if list(p.columns) != PRICE_COLUMNS:
        _fail(f"prices columns {list(p.columns)} != {PRICE_COLUMNS}")
    if not np.isfinite(p["eur_per_kwh"].to_numpy(dtype=np.float64)).all():
        _fail("prices contain non-finite values")
    expected = set(range(96))
    for day, g in p.groupby("price_day"):
        if set(g["step"].tolist()) != expected or len(g) != 96:
            _fail(f"price day {day} does not have steps 0..95 exactly once")
        if not g["eur_per_kwh"].mean() > 0:
            _fail(f"price day {day} has non-positive mean")
    print(f"prices OK: {p['price_day'].nunique()} days, "
          f"{p.groupby('split')['price_day'].nunique().to_dict()}")
    return p


def check_scenarios(path: Path, sessions: pd.DataFrame, prices: pd.DataFrame, split: str,
                    q: float | None) -> None:
    if not path.exists():
        _fail(f"missing {path}")
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict) or "scenarios" not in obj or "q" not in obj:
        _fail(f"{path.name} must be {{'q': ..., 'scenarios': [...]}}")
    if q is not None and abs(float(obj["q"]) - float(q)) > 1e-9:
        _fail(f"{path.name} q={obj['q']} != configs/data.yaml thin_q={q}")
    days = set(sessions.loc[sessions["split"] == split, "day"].map(_key))
    pdays = set(prices.loc[prices["split"] == split, "price_day"].map(_key))
    scenarios = obj["scenarios"]
    if not scenarios:
        _fail(f"{path.name} has no scenarios")
    for i, sc in enumerate(scenarios):
        for key in ("day", "thin_seed", "price_day"):
            if key not in sc:
                _fail(f"{path.name} scenario {i} missing {key}")
        if _key(sc["day"]) not in days:
            _fail(f"{path.name} scenario {i} day {_key(sc['day'])} not in {split} sessions")
        if _key(sc["price_day"]) not in pdays:
            _fail(f"{path.name} scenario {i} price_day {_key(sc['price_day'])} not in {split} prices")
    print(f"{path.name} OK: q={obj['q']}, {len(scenarios)} scenarios")


def main():
    data = ROOT / "data"
    cfg = io.load_yaml(ROOT / "configs" / "data.yaml")
    q = cfg.get("thin_q")
    sessions = check_sessions(data / "sessions.parquet")
    prices = check_prices(data / "prices.parquet")
    check_scenarios(data / "scenarios_val.json", sessions, prices, "val", q)
    check_scenarios(data / "scenarios_test.json", sessions, prices, "test", q)
    if q is None or not (0.0 < float(q) <= 1.0):
        _fail(f"configs/data.yaml thin_q must be in (0, 1], got {q!r}")
    print("check_data: all OK")


if __name__ == "__main__":
    main()
