"""D1 admitted-car extraction and replay through the shared environment."""
import numpy as np
import pandas as pd
import pytest

from faircharge.baselines.lp_oracle import _collect_oracle_inputs, _oracle_replay_policy, solve_oracle
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import DAY, two_peak_prices
from faircharge.env.obs import ARR_STEP, OCC, PORT
from faircharge.utils.config import EnvConfig


@pytest.mark.parametrize("slot_order", ["arrival", "laxity"])
def test_oracle_admitted_cars_and_power_replay(slot_order):
    cfg = EnvConfig(sort_slots_by=slot_order)
    # Seventeen cars arrive together. The first car leaves at step 2, freeing port 0 for a new car.
    rows = [("start-00", 0, 2, 1, 3.5)]
    rows.extend((f"start-{i:02d}", 0, 4, 2 + i % 3, 3.0 + 0.15 * i) for i in range(1, 17))
    rows.append(("reuse", 2, 4, 4, 2.5))
    sessions = pd.DataFrame(rows, columns=["session_id", "arr_step", "dep_step", "est_dep_step", "req_kwh"])
    sessions = sessions.assign(day=DAY, split="train", req_source="user", kwh_delivered_real=sessions["req_kwh"])
    prices = two_peak_prices()
    prices.loc[prices["step"].isin([1, 3]), "eur_per_kwh"] = 0.04
    price = prices["eur_per_kwh"].to_numpy(dtype=np.float64)
    scenario = {"day": DAY, "thin_seed": 0, "price_day": DAY}

    afap_env = EVChargeEnv(cfg, sessions, prices, "train", action_mode="priority")
    admitted, cars = _collect_oracle_inputs(afap_env, scenario)
    afap_log = afap_env.episode_log()
    assert afap_env.t == cfg.steps_per_day
    assert afap_log.loc[afap_log["blocked"], "session_id"].tolist() == ["start-16"]
    assert admitted["session_id"].tolist() == [f"start-{i:02d}" for i in range(16)] + ["reuse"]
    assert admitted.loc[0, "est_dep_step"] == 1
    assert cars[0] == (0, 2, 3.5)
    assert admitted.loc[0, "port"] == admitted.loc[len(admitted) - 1, "port"] == 0

    plan = solve_oracle(cars, price, cfg)
    assert plan["p"][0, 1] > 0  # The estimate has expired, but the car is still connected.
    assert plan["p"][-1, 2:4].sum() > 0
    assert plan["unmet"].sum() > 0  # The congested day exercises nonzero unmet demand.
    policy = _oracle_replay_policy(admitted, plan["p"], cfg)
    row_for_session = {(row.port, row.arr_step): i for i, row in enumerate(admitted.itertuples())}

    env = EVChargeEnv(cfg, sessions, prices, "train", action_mode="power")
    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    cost = energy = unmet = max_power_error = 0.0
    saw_sorted_power = False
    for t in range(cfg.steps_per_day):
        table = env.ev_table()
        expected = np.zeros(cfg.n_ports)
        for slot in np.flatnonzero(table[:, OCC] > 0):
            port = int(table[slot, PORT])
            arrival = int(table[slot, ARR_STEP])
            expected[slot] = plan["p"][row_for_session[port, arrival], t]
            saw_sorted_power |= slot != port and expected[slot] > 1e-5

        action = policy(obs, env)
        obs, _, terminated, truncated, info = env.step(action)
        np.testing.assert_allclose(action, expected, atol=1e-5, rtol=0)
        np.testing.assert_allclose(info["power_kw"], expected, atol=1e-5, rtol=0)
        assert terminated == (t == cfg.steps_per_day - 1)
        assert not truncated
        max_power_error = max(max_power_error, float(np.max(np.abs(info["power_kw"] - expected))))
        cost += info["cost_eur"]
        energy += info["energy_kwh"]
        unmet += info["unmet_kwh_departed"]

    assert saw_sorted_power
    log = env.episode_log().set_index("session_id")
    assert log.loc[log["blocked"]].index.tolist() == ["start-16"]
    assert log.loc["start-16", "delivered_kwh"] == 0
    replayed = log.loc[admitted["session_id"]]
    np.testing.assert_array_equal(replayed["port"], admitted["port"])
    np.testing.assert_array_equal(replayed["dep_step"], admitted["dep_step"])
    planned_energy = plan["p"].sum(axis=1) * cfg.dt_h
    np.testing.assert_allclose(replayed["delivered_kwh"], planned_energy, atol=1e-6, rtol=0)
    np.testing.assert_allclose(replayed["req_kwh"] - replayed["delivered_kwh"], plan["unmet"], atol=1e-6, rtol=0)
    assert energy == pytest.approx(float(planned_energy.sum()), abs=1e-6, rel=0)
    assert unmet == pytest.approx(float(plan["unmet"].sum()), abs=1e-6, rel=0)
    assert cost == pytest.approx(plan["cost_eur"], abs=1e-6, rel=0)
    print(f"Oracle replay ({slot_order}): {len(admitted)} admitted, {int(log['blocked'].sum())} blocked, "
          f"energy {energy:.6f} kWh, unmet {unmet:.6f} kWh, cost EUR {cost:.6f}, "
          f"max applied power error {max_power_error:.2e} kW")
