"""Owner: B. Schema of sessions.parquet and prices.parquet; splits are temporal and disjoint."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from faircharge.data.clean import SESSION_COLUMNS, clean_sessions, load_raw, temporal_split
from faircharge.data.prices import assign_split, drop_bad_days, price_ratio, to_quarter_hours
from faircharge.data.scenarios import build_scenarios, calibrate_thin_q, peak_occupancy
from faircharge.data.synth import synth_prices, synth_sessions
from faircharge.env.ev_env import EVChargeEnv, _key
from faircharge.utils import io
from faircharge.utils.config import EnvConfig, load_config

DATA = Path(__file__).resolve().parents[1] / "data"
PRICE_COLUMNS = ["price_day", "step", "eur_per_kwh", "split"]


def check_sessions(s: pd.DataFrame, rate_kw=7.0, dt_h=0.25, T=96):
    assert list(s.columns) == SESSION_COLUMNS
    for col in ("arr_step", "dep_step", "est_dep_step"):
        assert s[col].dtype == np.int16, col
    assert s["req_kwh"].dtype == np.float32 and s["kwh_delivered_real"].dtype == np.float32
    assert s["session_id"].is_unique
    assert ((s["arr_step"] >= 0) & (s["dep_step"] > s["arr_step"]) & (s["dep_step"] <= T)).all()
    assert ((s["est_dep_step"] > s["arr_step"]) & (s["est_dep_step"] <= T)).all()
    assert (s["req_kwh"] > 0).all()
    assert (s["req_kwh"] <= rate_kw * (s["dep_step"] - s["arr_step"]) * dt_h + 1e-4).all()
    assert set(s["req_source"]) <= {"user", "delivered"}
    check_temporal(s, "day")


def check_prices(p: pd.DataFrame, T=96):
    assert list(p.columns) == PRICE_COLUMNS
    assert p["step"].dtype == np.int16 and p["eur_per_kwh"].dtype == np.float32
    assert np.isfinite(p["eur_per_kwh"].to_numpy(dtype=np.float64)).all()
    expected = set(range(T))
    for day, g in p.groupby("price_day"):
        assert set(g["step"].tolist()) == expected and len(g) == T, day
    assert (p.groupby("price_day")["eur_per_kwh"].mean() > 0).all()
    check_temporal(p, "price_day")


def check_temporal(df: pd.DataFrame, day_col: str):
    """Each day has one split, and every train day < every val day < every test day."""
    assert set(df["split"]) <= {"train", "val", "test"}
    assert (df.groupby(day_col)["split"].nunique() == 1).all()
    days = pd.to_datetime(df[day_col])
    bounds = {s: (days[df["split"] == s].min(), days[df["split"] == s].max()) for s in ("train", "val", "test")}
    assert bounds["train"][1] < bounds["val"][0] and bounds["val"][1] < bounds["test"][0]


# ---------------------------------------------------------------- synthetic data
def test_synth_schema_and_splits():
    s, p = synth_sessions(seed=0), synth_prices(seed=0)
    check_sessions(s)
    check_prices(p)
    assert s["day"].nunique() == 40 and p["price_day"].nunique() == 40
    assert s["session_id"].str.match(r"^synth_\d{4}$").all()
    assert s.groupby("split")["day"].nunique().to_dict() == {"train": 28, "val": 6, "test": 6}


def test_synth_is_deterministic():
    pd.testing.assert_frame_equal(synth_sessions(seed=3), synth_sessions(seed=3))
    pd.testing.assert_frame_equal(synth_prices(seed=3), synth_prices(seed=3))


def test_synth_arrivals_peak_in_the_morning():
    hours = synth_sessions(seed=0)["arr_step"] // 4
    assert 7 <= hours.value_counts().idxmax() <= 10


def test_env_runs_on_synth():
    s, p = synth_sessions(seed=0), synth_prices(seed=0)
    env = EVChargeEnv(EnvConfig(), s, p, "val", seed=0)
    env.reset()
    done, steps = False, 0
    while not done:
        _, _, done, _, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == 96


# ---------------------------------------------------------------- cleaning rules
def _rec(sid, conn, disc, kwh, inputs=None):
    return {"sessionID": sid, "connectionTime": conn, "disconnectTime": disc, "kWhDelivered": kwh,
            "userInputs": inputs}


def _raw_records():
    return [
        # Mon 7 Jan 2019, 15:30 UTC = 07:30 PST (step 30) to 01:00 UTC next day = 17:00 PST (step 68).
        _rec("a", "Mon, 07 Jan 2019 15:30:00 GMT", "Tue, 08 Jan 2019 01:00:00 GMT", 10.0, [
            {"kWhRequested": 99.0, "requestedDeparture": "Mon, 07 Jan 2019 23:00:00 GMT",
             "modifiedAt": "Mon, 07 Jan 2019 15:31:00 GMT"},
            {"kWhRequested": 20.0, "requestedDeparture": "Tue, 08 Jan 2019 00:00:00 GMT",
             "modifiedAt": "Mon, 07 Jan 2019 15:40:00 GMT"},
        ]),
        # No app entry: requested = delivered, estimate = real departure; stays past midnight -> capped at 96.
        _rec("b", "Tue, 08 Jan 2019 20:00:00 GMT", "Wed, 09 Jan 2019 10:00:00 GMT", 8.0),
        # Request far above what 7 kW can deliver in 1 h: clipped to 7 kWh.
        _rec("c", "Wed, 09 Jan 2019 17:00:00 GMT", "Wed, 09 Jan 2019 18:00:00 GMT", 5.0,
             [{"kWhRequested": 50.0, "modifiedAt": "Wed, 09 Jan 2019 17:01:00 GMT"}]),
        _rec("short", "Thu, 10 Jan 2019 17:00:00 GMT", "Thu, 10 Jan 2019 17:10:00 GMT", 1.0),
        _rec("zero", "Thu, 10 Jan 2019 17:00:00 GMT", "Thu, 10 Jan 2019 20:00:00 GMT", 0.0),
        _rec("weekend", "Sat, 12 Jan 2019 17:00:00 GMT", "Sat, 12 Jan 2019 20:00:00 GMT", 5.0),
        # Fri 11 Jan, 03:00 UTC is still Thu 10 Jan 19:00 PST: the local day decides.
        _rec("late", "Fri, 11 Jan 2019 03:00:00 GMT", "Fri, 11 Jan 2019 05:00:00 GMT", 4.0),
    ]


def test_clean_sessions_rules():
    s, stats = clean_sessions(_raw_records(), start="2019-01-01", end="2019-01-31", split=(0.5, 0.25, 0.25))
    check_sessions(s)
    rows = s.set_index("session_id")
    assert set(rows.index) == {"a", "b", "c", "late"}
    assert stats["dropped_under_15min"] == 1 and stats["dropped_zero_energy"] == 1 and stats["dropped_weekend"] == 1

    a = rows.loc["a"]
    assert (a["arr_step"], a["dep_step"], a["est_dep_step"]) == (30, 68, 64)   # latest app entry: 16:00 PST
    assert a["req_kwh"] == pytest.approx(20.0) and a["req_source"] == "user"
    assert a["kwh_delivered_real"] == pytest.approx(10.0)

    b = rows.loc["b"]
    assert (b["arr_step"], b["dep_step"], b["est_dep_step"]) == (48, 96, 96)
    assert b["req_kwh"] == pytest.approx(8.0) and b["req_source"] == "delivered"

    c = rows.loc["c"]
    assert c["req_kwh"] == pytest.approx(7.0) and stats["req_clipped"] == 1

    assert str(rows.loc["late", "day"]) == "2019-01-10" and rows.loc["late", "arr_step"] == 76


def test_temporal_split_order_and_shares():
    days = pd.bdate_range("2019-01-01", periods=100).date
    labels = temporal_split(days)
    assert [labels[d] for d in days] == ["train"] * 70 + ["val"] * 15 + ["test"] * 15


# ---------------------------------------------------------------- prices
def _hourly(start, hours, value=lambda i: 40.0 + (i % 24)):
    t = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({"local_time": t, "eur_per_mwh": [value(i) for i in range(hours)]})


def test_prices_interpolated_to_quarter_hours():
    p = to_quarter_hours(_hourly("2019-01-07", 24 * 3), "2019-01-07", "2019-01-08")
    assert p["price_day"].nunique() == 2 and len(p) == 192
    day = p[p["price_day"] == pd.Timestamp("2019-01-07").date()]["eur_per_kwh"].to_numpy()
    assert day[0] == pytest.approx(0.040) and day[4] == pytest.approx(0.041)   # EUR/MWh -> EUR/kWh
    assert day[2] == pytest.approx(0.0405)                                       # halfway between hours


def test_prices_do_not_use_next_day_across_split_boundary():
    """Evening of the last train day must not be pulled toward the next day's (val) morning price."""
    # Mon 2019-01-07 ends at 100 EUR/MWh; Tue 2019-01-08 starts at 10. Cross-day interpolation would
    # drag Mon 23:15..23:45 toward 10; within-day hold keeps them at 0.100 EUR/kWh.
    t = pd.date_range("2019-01-07", periods=48, freq="h")
    eur = np.concatenate([np.full(24, 100.0), np.full(24, 10.0)])
    hourly = pd.DataFrame({"local_time": t, "eur_per_mwh": eur})
    p = to_quarter_hours(hourly, "2019-01-07", "2019-01-08")
    sessions = pd.DataFrame({"day": [pd.Timestamp("2019-01-07").date(), pd.Timestamp("2019-01-08").date()],
                             "split": ["train", "val"]})
    p = assign_split(p, sessions)
    mon = p[p["price_day"] == pd.Timestamp("2019-01-07").date()].sort_values("step")
    assert mon["split"].iloc[0] == "train"
    assert mon.loc[mon["step"] >= 92, "eur_per_kwh"].to_numpy() == pytest.approx(0.100)


def test_prices_dst_days_have_96_steps():
    hourly = _hourly("2019-03-29", 24 * 4)
    hourly = hourly[hourly["local_time"] != pd.Timestamp("2019-03-31 02:00")]   # spring forward: no 02:00
    p = to_quarter_hours(hourly, "2019-03-29", "2019-04-01", weekdays_only=False)
    assert (p.groupby("price_day").size() == 96).all() and p["eur_per_kwh"].notna().all()


def test_prices_weekdays_only_and_split_follows_sessions():
    p = to_quarter_hours(_hourly("2019-01-07", 24 * 15), "2019-01-07", "2019-01-20")
    assert (pd.to_datetime(p["price_day"]).dt.day_of_week < 5).all()
    sessions = pd.DataFrame({"day": pd.to_datetime(["2019-01-07", "2019-01-10", "2019-01-14", "2019-01-17"]).date,
                             "split": ["train", "train", "val", "test"]})
    p = assign_split(p, sessions)
    by_day = p.groupby("price_day")["split"].first()
    assert by_day[pd.Timestamp("2019-01-10").date()] == "train"
    assert by_day[pd.Timestamp("2019-01-11").date()] == "val"     # after the last train day
    assert by_day[pd.Timestamp("2019-01-14").date()] == "val"
    assert by_day[pd.Timestamp("2019-01-15").date()] == "test"    # after the last val day


def test_drop_bad_days_rejects_non_positive_mean_and_bad_steps():
    p = to_quarter_hours(_hourly("2019-01-07", 24 * 3), "2019-01-07", "2019-01-09", weekdays_only=False)
    days = sorted(p["price_day"].unique())
    p.loc[p["price_day"] == days[0], "eur_per_kwh"] = -0.01          # non-positive mean
    p.loc[p["price_day"] == days[1], "eur_per_kwh"] = np.nan          # non-finite
    dup = p[p["price_day"] == days[2]].copy()
    dup.loc[dup["step"] == 0, "step"] = 1                             # duplicate step 1, missing 0
    p = pd.concat([p[p["price_day"] != days[2]], dup], ignore_index=True)
    kept, stats = drop_bad_days(p)
    assert kept.empty and stats["dropped_price_days"] == 3
    assert stats["non_positive_mean"] == 1 and stats["non_finite"] == 1
    assert stats["missing_or_duplicate_steps"] == 1


def test_drop_bad_days_and_price_ratio():
    p = to_quarter_hours(_hourly("2019-01-07", 24 * 3), "2019-01-07", "2019-01-08")
    p.loc[p["price_day"] == pd.Timestamp("2019-01-08").date(), "eur_per_kwh"] = -0.01
    kept, stats = drop_bad_days(p)
    assert kept["price_day"].nunique() == 1 and stats["dropped_price_days"] == 1
    kept["split"] = "train"
    r = price_ratio(kept)
    assert r["days"] == 1 and r["mean"] > 1.0


def test_load_raw_filters_by_site(tmp_path):
    (tmp_path / "acn_caltech_2019-01.json").write_text('[{"sessionID": "c1"}]')
    (tmp_path / "acn_jpl_2019-01.json").write_text('[{"sessionID": "j1"}]')
    assert {r["sessionID"] for r in load_raw(tmp_path, site="caltech")} == {"c1"}
    assert {r["sessionID"] for r in load_raw(tmp_path)} == {"c1", "j1"}


# ---------------------------------------------------------------- scenarios (B2)
def test_peak_occupancy_and_calibrate_thin_q_on_synth():
    s = synth_sessions(seed=0)
    q, stats = calibrate_thin_q(s, target=10.0, seeds=4, tol=0.5)
    assert 0.0 < q <= 1.0
    assert abs(stats["mean_peak_at_q"] - 10.0) <= 1.0
    arr = np.array([0, 0, 10], dtype=np.int64)
    dep = np.array([5, 20, 15], dtype=np.int64)
    assert peak_occupancy(arr, dep) == 2
    assert peak_occupancy(arr, dep, keep=np.array([True, False, True])) == 1


def test_build_scenarios_pair_same_split():
    s, p = synth_sessions(seed=0), synth_prices(seed=0)
    scenarios = build_scenarios(s, p, "val", per_day=3)
    days = set(s.loc[s["split"] == "val", "day"].map(_key))
    pdays = set(p.loc[p["split"] == "val", "price_day"].map(_key))
    assert len(scenarios) == 3 * len(days)
    assert all(sc["day"] in days and sc["price_day"] in pdays for sc in scenarios)
    assert len({(sc["day"], sc["thin_seed"]) for sc in scenarios}) == len(scenarios)


# ---------------------------------------------------------------- committed files
@pytest.mark.parametrize("folder", ["", "synth"])
def test_committed_files_follow_the_schema(folder):
    path = DATA / folder
    if not (path / "sessions.parquet").exists() or not (path / "prices.parquet").exists():
        pytest.skip(f"no data in data/{folder}")
    s, p = pd.read_parquet(path / "sessions.parquet"), pd.read_parquet(path / "prices.parquet")
    check_sessions(s)
    check_prices(p)
    for split in ("train", "val", "test"):
        assert (s["split"] == split).any() and (p["split"] == split).any(), split


@pytest.mark.parametrize("split", ["val", "test"])
def test_committed_scenarios_match_data_and_config(split):
    path = DATA / f"scenarios_{split}.json"
    if not path.exists() or not (DATA / "sessions.parquet").exists():
        pytest.skip("scenarios or real data not committed yet")
    import json
    obj = json.loads(path.read_text())
    cfg = load_config()
    assert abs(float(obj["q"]) - cfg.thin_q) < 1e-9
    s, p, _ = io.load_data("real")
    days = set(s.loc[s["split"] == split, "day"].map(_key))
    pdays = set(p.loc[p["split"] == split, "price_day"].map(_key))
    assert obj["scenarios"] and all(
        _key(sc["day"]) in days and _key(sc["price_day"]) in pdays for sc in obj["scenarios"])
