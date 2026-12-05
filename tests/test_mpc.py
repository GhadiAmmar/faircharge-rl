"""D1 MPC checks for the online inputs, slot actions, and full-day feasibility."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from faircharge.baselines import mpc
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import DAY, busy_days, busy_prices, three_car_day, two_peak_prices
from faircharge.env.obs import EST_DEP_STEP, EV_TABLE_COLS, KWH_LEFT, OCC, PORT
from faircharge.utils.config import EnvConfig


@pytest.mark.parametrize("occupied", [False, True], ids=["empty", "fully-charged"])
def test_mpc_skips_lp_when_no_car_needs_energy(occupied, monkeypatch):
    cfg = EnvConfig()
    table = np.zeros((cfg.n_ports, EV_TABLE_COLS))
    table[0, OCC] = occupied
    env = SimpleNamespace(cfg=cfg, ev_table=lambda: table)

    def unexpected_solve(*args, **kwargs):
        pytest.fail("MPC called the solver without a car needing energy")

    monkeypatch.setattr(mpc, "solve_oracle", unexpected_solve)
    action = mpc.mpc_policy(None, env)

    assert action.dtype == np.float32
    np.testing.assert_array_equal(action, np.zeros(cfg.n_ports))


def test_mpc_uses_remaining_need_and_maps_current_step_to_sorted_slots(monkeypatch):
    cfg = EnvConfig(w_c=2.0, w_u=1.0, w_f=0.0)
    t = 20
    price = np.linspace(0.10, 0.30, cfg.steps_per_day)
    table = np.zeros((cfg.n_ports, EV_TABLE_COLS))
    table[:3, OCC] = 1
    table[:3, KWH_LEFT] = [2.0, 0.0, 5.0]
    table[:3, EST_DEP_STEP] = [17, 26, 30]
    table[:3, PORT] = [9, 12, 3]
    env = SimpleNamespace(cfg=cfg, t=t, _price=price, ev_table=lambda: table)

    def solve(cars, day_prices, config, *, w):
        assert cars == [(20, 21, 2.0), (20, 30, 5.0)]
        assert day_prices is price
        assert config is cfg
        assert w == (2.0, 1.0, 0.0)
        schedule = np.zeros((len(cars), cfg.steps_per_day))
        schedule[:, t] = [3.0, 5.0]
        return {"p": schedule}

    monkeypatch.setattr(mpc, "solve_oracle", solve)
    expected = np.zeros(cfg.n_ports)
    expected[[0, 2]] = [3.0, 5.0]
    np.testing.assert_array_equal(mpc.mpc_policy(None, env), expected)


def test_mpc_changes_applied_power_with_configured_reward_weights():
    sessions = three_car_day().iloc[:1].copy()
    sessions.loc[0, ["arr_step", "dep_step", "est_dep_step", "req_kwh"]] = [0, 1, 1, 1.0]
    prices = two_peak_prices()
    prices["eur_per_kwh"] = np.float32(0.30)

    for cfg, expected_kw in ((EnvConfig(), 4.0), (EnvConfig(w_c=2.0, w_u=1.0, w_f=0.0), 0.0)):
        env = EVChargeEnv(cfg, sessions, prices, "train", action_mode="power")
        obs, _ = env.reset(seed=0)
        expected = np.zeros(cfg.n_ports, dtype=np.float32)
        expected[0] = expected_kw

        action = mpc.mpc_policy(obs, env)
        np.testing.assert_allclose(action, expected, atol=1e-6, rtol=0)
        _, _, _, _, info = env.step(action)
        np.testing.assert_allclose(info["power_kw"], expected, atol=1e-6, rtol=0)


def test_mpc_action_ignores_hidden_future_arrivals_and_departures():
    cfg = EnvConfig()
    prices = two_peak_prices()
    prices["eur_per_kwh"] = np.full(cfg.steps_per_day, 0.30, dtype=np.float32)
    prices.loc[1, "eur_per_kwh"] = 0.05
    sessions = three_car_day()
    sessions.loc[0, ["arr_step", "dep_step", "est_dep_step", "req_kwh"]] = [0, 1, 2, 1.0]
    changed = sessions.copy()
    changed.loc[0, "dep_step"] = 3
    changed.loc[1, "arr_step"] = 1

    env = EVChargeEnv(cfg, sessions, prices, "train", action_mode="power")
    changed_env = EVChargeEnv(cfg, changed, prices, "train", action_mode="power")
    obs, _ = env.reset(seed=0)
    changed_obs, _ = changed_env.reset(seed=0)

    np.testing.assert_array_equal(obs, changed_obs)
    np.testing.assert_array_equal(env.ev_table(), changed_env.ev_table())
    action = mpc.mpc_policy(obs, env)
    np.testing.assert_array_equal(action, mpc.mpc_policy(changed_obs, changed_env))
    np.testing.assert_array_equal(action, np.zeros(cfg.n_ports))


def test_mpc_ignores_tiny_residual_from_environment_step():
    cfg = EnvConfig()
    sessions = three_car_day()
    sessions.loc[0, ["arr_step", "dep_step", "est_dep_step", "req_kwh"]] = [0, 4, 4, 1.0]
    env = EVChargeEnv(cfg, sessions, two_peak_prices(), "train", action_mode="power")
    env.reset(seed=0)

    # Charge ALMOST 1 kWh so the environment keeps a positive floating-point residual.
    action = np.zeros(cfg.n_ports)
    action[0] = np.nextafter(1.0 / cfg.dt_h, 0.0)
    obs, _, _, _, _ = env.step(action)
    table = env.ev_table()
    assert table[0, OCC] == 1
    assert 0.0 < table[0, KWH_LEFT] < 1e-15

    np.testing.assert_array_equal(mpc.mpc_policy(obs, env), np.zeros(cfg.n_ports))


def test_mpc_synthetic_day_power_limits_and_runtime():
    cfg = EnvConfig()
    env = EVChargeEnv(cfg, busy_days(n_days=1, seed=0), busy_prices(n_days=1),
                      "train", action_mode="power")
    scenario = {"day": DAY, "thin_seed": 0, "price_day": DAY}
    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    tolerance_kw = 1e-5
    peak_requested = peak_applied = seconds = 0.0

    for step in range(cfg.steps_per_day):
        table = env.ev_table()
        limit = np.where(table[:, OCC] > 0,
                         np.minimum(cfg.rate_kw, table[:, KWH_LEFT] / cfg.dt_h), 0.0)

        start = perf_counter()
        action = mpc.mpc_policy(obs, env)
        obs, _, terminated, truncated, info = env.step(action)
        seconds += perf_counter() - start

        applied = info["power_kw"]
        for powers in (action, applied):
            assert powers.shape == (cfg.n_ports,)
            assert np.isfinite(powers).all()
            assert np.all(powers >= -tolerance_kw)
            assert np.all(powers <= limit + tolerance_kw)
            assert powers.sum(dtype=np.float64) <= cfg.p_max_kw + tolerance_kw

        np.testing.assert_allclose(action, applied, atol=tolerance_kw, rtol=0)
        assert info["overload_kw"] <= tolerance_kw
        assert terminated == (step == cfg.steps_per_day - 1)
        assert not truncated
        peak_requested = max(peak_requested, float(action.sum(dtype=np.float64)))
        peak_applied = max(peak_applied, float(applied.sum(dtype=np.float64)))

    assert peak_requested > 0
    print(f"MPC synthetic day: {cfg.steps_per_day} steps, {seconds:.3f} s/day, "
          f"peak requested {peak_requested:.6f} kW, peak applied {peak_applied:.6f} kW")
