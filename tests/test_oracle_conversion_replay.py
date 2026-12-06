"""Synthetic D2 checks for paired oracle replay in power and priority modes."""
import numpy as np
import pandas as pd
import pytest

from faircharge.baselines.lp_oracle import _paired_oracle_replay
from faircharge.env.fixtures import DAY, two_peak_prices
from faircharge.env.obs import ARR_STEP, KWH_LEFT, OCC, PORT
from faircharge.utils.config import EnvConfig


def _run_fixture(name, rows):
    cfg = EnvConfig(w_c=1.0, w_u=6.0, w_f=0.5)
    sessions = pd.DataFrame(rows, columns=["session_id", "arr_step", "dep_step", "est_dep_step", "req_kwh"])
    sessions = sessions.assign(day=DAY, split="train", req_source="user", kwh_delivered_real=sessions["req_kwh"])
    # Include a different price day and reverse the input rows to exercise date selection and step sorting.
    selected_prices = two_peak_prices().assign(eur_per_kwh=0.20)
    selected_prices.loc[selected_prices["step"] == 2, "eur_per_kwh"] = 0.30
    prices = pd.concat([
        selected_prices,
        two_peak_prices(day="2019-01-08").assign(eur_per_kwh=0.35),
    ], ignore_index=True).iloc[::-1]
    scenario = {"day": DAY, "thin_seed": 17, "price_day": DAY}
    result = _paired_oracle_replay(cfg, sessions, prices, "train", scenario)
    _check_replays(cfg, scenario, result)

    for metric, delta in result["gap"].items():
        power = result["replays"]["power"]["metrics"][metric]
        priority = result["replays"]["priority"]["metrics"][metric]
        print(f"{name} {metric}: power={power:.9f}, priority={priority:.9f}, gap={delta:+.9f}")
    return result


def _check_replays(cfg, scenario, result):
    admitted, plan, replays = (result[key] for key in ("admitted", "plan", "replays"))
    identity_columns = ["session_id", "port", "arr_step", "dep_step", "req_kwh"]
    plan_rows = {(row.port, row.arr_step): i for i, row in enumerate(admitted.itertuples())}
    tolerance_kw = 1e-5

    for mode, replay in replays.items():
        assert replay["scenario"] == scenario
        assert len(replay["steps"]) == cfg.steps_per_day
        log = replay["log"]
        replayed = log.loc[~log["blocked"], identity_columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(replayed, admitted[identity_columns])

        for t, ((table, planned, action), info) in enumerate(zip(replay["steps"], replay["infos"], strict=True)):
            occupied = table[:, OCC] > 0
            limits = np.where(occupied, np.minimum(cfg.rate_kw, table[:, KWH_LEFT] / cfg.dt_h), 0.0)
            expected = np.zeros(cfg.n_ports)
            for slot in np.flatnonzero(occupied):
                identity = (int(table[slot, PORT]), int(table[slot, ARR_STEP]))
                expected[slot] = plan["p"][plan_rows[identity], t]
            np.testing.assert_allclose(planned, expected, atol=tolerance_kw, rtol=0)

            applied = info["power_kw"]
            np.testing.assert_array_equal(info["slot_ids"], np.where(occupied, table[:, PORT], -1))
            assert applied.shape == (cfg.n_ports,)
            assert np.isfinite(applied).all()
            assert np.all(applied >= -tolerance_kw)
            assert np.all(applied <= limits + tolerance_kw)
            assert applied.sum() <= cfg.p_max_kw + tolerance_kw
            np.testing.assert_array_equal(applied[~occupied], 0.0)
            if mode == "power":
                np.testing.assert_allclose(action, expected, atol=tolerance_kw, rtol=0)
                np.testing.assert_allclose(applied, expected, atol=tolerance_kw, rtol=0)
            else:
                assert action.shape == (17,)
                assert np.isfinite(action).all()
                assert np.all((0.0 <= action) & (action <= 1.0))
                assert action[0] == pytest.approx(min(1.0, expected.sum() / cfg.p_max_kw), abs=1e-6, rel=0)
                np.testing.assert_allclose(action[1:], expected / cfg.rate_kw, atol=1e-6, rtol=0)
                assert applied.sum() <= float(action[0]) * cfg.p_max_kw + tolerance_kw

    power = replays["power"]["metrics"]
    assert power["cost_eur_day"] == pytest.approx(plan["cost_eur"], abs=1e-6, rel=0)
    assert power["energy_kwh"] == pytest.approx(plan["p"].sum() * cfg.dt_h, abs=1e-6, rel=0)
    assert power["unmet_kwh"] == pytest.approx(plan["unmet"].sum(), abs=1e-6, rel=0)


def test_single_car_replay_has_zero_conversion_gap():
    result = _run_fixture("single-car", [("solo", 0, 1, 1, 1.25)])

    assert result["replays"]["power"]["metrics"]["energy_kwh"] == pytest.approx(1.25)
    assert result["replays"]["power"]["metrics"]["cost_eur_day"] == pytest.approx(0.25)
    assert result["gap"] == pytest.approx(dict.fromkeys(result["gap"], 0.0), abs=1e-6, rel=0)


@pytest.mark.parametrize("other_request", [1.25, 0.0], ids=["mixed-requests", "all-zero-requests"])
def test_zero_requests_stay_in_the_replay_log_without_receiving_power(other_request):
    result = _run_fixture("zero-request replay", [("a-zero", 0, 1, 1, 0.0),
                                                  ("b-other", 0, 1, 1, other_request)])

    assert result["admitted"]["session_id"].tolist() == ["a-zero", "b-other"]
    np.testing.assert_array_equal(result["plan"]["p"][0], np.zeros(96))
    np.testing.assert_array_equal(result["plan"]["unmet"], [0.0, 0.0])
    for replay in result["replays"].values():
        log = replay["log"].set_index("session_id")
        assert log.loc["a-zero", "delivered_kwh"] == 0.0
        assert log.loc["a-zero", "served_ratio"] == 1.0
        assert log.loc["b-other", "delivered_kwh"] == pytest.approx(other_request)
        assert replay["metrics"]["min_served"] == 1.0
    assert result["gap"] == pytest.approx(dict.fromkeys(result["gap"], 0.0), abs=1e-6, rel=0)


def test_equal_lp_allocation_redistributes_and_reduces_jain():
    result = _run_fixture("one-step congestion", [(f"car-{i}", 0, 1, 1, 1.75) for i in range(8)])
    # Verify the default weights actually yield the equal, station-limited LP solution before comparing scores.
    np.testing.assert_allclose(result["plan"]["p"][:, 0], np.full(8, 6.25), atol=1e-6, rtol=0)
    power = result["replays"]["power"]
    priority = result["replays"]["priority"]
    np.testing.assert_allclose(priority["infos"][0]["power_kw"][:8], [7.0] * 7 + [1.0], atol=1e-6, rtol=0)
    assert power["metrics"]["jain"] == pytest.approx(1.0)
    assert priority["metrics"]["jain"] == pytest.approx(50**2 / (8 * (7 * 7**2 + 1)))
    assert result["gap"]["jain"] < 0
    for metric in ("energy_kwh", "unmet_kwh", "cost_eur_day"):
        assert result["gap"][metric] == pytest.approx(0.0, abs=1e-6, rel=0)


def test_replay_remaps_current_slots_when_trajectories_diverge_and_a_port_is_reused():
    rows = [(f"car-{i}", 0, 2, 2, 3.5) for i in range(8)]
    rows.append(("successor", 2, 3, 3, 1.25))
    result = _run_fixture("multi-step port reuse", rows)
    power, priority = (result["replays"][mode] for mode in ("power", "priority"))

    first_power_table = power["steps"][0][0]
    first_priority_table = priority["steps"][0][0]
    np.testing.assert_array_equal(first_power_table, first_priority_table)
    power_table = power["steps"][1][0]
    priority_table = priority["steps"][1][0]
    assert not np.array_equal(power_table[:, PORT], priority_table[:, PORT])
    assert not np.allclose(np.sort(power_table[:, KWH_LEFT]), np.sort(priority_table[:, KWH_LEFT]))

    for replay in (power, priority):
        log = replay["log"].set_index("session_id")
        assert log.loc["successor", "port"] == log.loc["car-0", "port"] == 0
        assert log.loc["successor", "delivered_kwh"] == pytest.approx(1.25)
