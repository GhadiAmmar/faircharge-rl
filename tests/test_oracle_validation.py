"""Synthetic D2 grid, default baseline, and achieved-fairness checks."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from faircharge.baselines import oracle_validation
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import DAY, busy_days, busy_prices, three_car_day, two_peak_prices
from faircharge.env.obs import KWH_LEFT, OCC
from faircharge.utils.config import EnvConfig


@pytest.mark.parametrize(
    ("rows", "expected"),
    [([(False, 4, 1), (False, 8, 4), (False, 0, 0), (True, 10, 0)], 0.25),
     ([(False, 0, 0), (True, 10, 0)], 1.0),
     ([(True, 10, 0)], np.nan)],
    ids=["unequal-requests-and-blocked", "zero-request", "no-admitted-cars"],
)
def test_actual_min_served_from_admitted_delivery(rows, expected):
    log = pd.DataFrame(rows, columns=["blocked", "req_kwh", "delivered_kwh"]).assign(served_ratio=0.75)

    assert oracle_validation._actual_min_served(log) == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize("mpc_weights", [(1.0, 6.0, 0.5), (1.5, 7.0, 0.25)], ids=["default", "configured"])
def test_synthetic_oracle_grid_and_configured_mpc(monkeypatch, mpc_weights):
    cfg = EnvConfig(w_c=mpc_weights[0], w_u=mpc_weights[1], w_f=mpc_weights[2])
    next_day = "2019-01-08"
    congested_day = "2019-01-09"
    control = three_car_day(split="val").iloc[:2].copy()
    control.loc[0, ["arr_step", "dep_step", "est_dep_step", "req_kwh"]] = [0, 4, 4, 7.0]
    control.loc[1, ["arr_step", "dep_step", "est_dep_step", "req_kwh"]] = [0, 4, 4, 0.0]
    congested = pd.DataFrame({
        "session_id": [f"congested-{i}" for i in range(8)],
        "day": congested_day, "split": "val", "arr_step": 0, "dep_step": 1, "est_dep_step": 1,
        "req_kwh": 1.75, "req_source": "user", "kwh_delivered_real": 1.75,
    })
    busy = busy_days(n_days=1, seed=0, split="val", start_offset=1)
    sessions = pd.concat([control, busy, congested], ignore_index=True)
    prices = pd.concat([busy_prices(n_days=1, split="val"),
                        two_peak_prices(day=next_day, split="val").assign(eur_per_kwh=0.20)], ignore_index=True).iloc[::-1]
    scenarios = [{"day": DAY, "thin_seed": 17, "price_day": next_day},
                 {"day": next_day, "thin_seed": 23, "price_day": DAY},
                 {"day": congested_day, "thin_seed": 31, "price_day": DAY}]
    completed = []

    class AuditedEnv(EVChargeEnv):
        def reset(self, *, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            assert seed == 0
            self.scenario_used = info
            self.weights_used = options.get("weights")
            return obs, info

        def step(self, action):
            table = self.ev_table()
            result = super().step(action)
            _, _, terminated, truncated, info = result
            if self.action_mode == "power":
                occupied = table[:, OCC] > 0
                limits = np.where(occupied, np.minimum(cfg.rate_kw, table[:, KWH_LEFT] / cfg.dt_h), 0.0)
                for powers in (action, info["power_kw"]):
                    assert powers.shape == (cfg.n_ports,)
                    assert np.isfinite(powers).all()
                    assert np.all(powers >= -1e-5)
                    assert np.all(powers <= limits + 1e-5)
                    assert powers.sum(dtype=np.float64) <= cfg.p_max_kw + 1e-5
                    np.testing.assert_array_equal(powers[~occupied], 0.0)
                np.testing.assert_allclose(info["power_kw"], action, atol=1e-5, rtol=0)
                assert not truncated
            if terminated:
                assert self.t == cfg.steps_per_day
                completed.append((self.action_mode, self.scenario_used, self.weights_used, self.episode_log()))
            return result

    solve = oracle_validation.solve_oracle
    plans = []

    def checked_solve(cars, price, config, w):
        assert all(car[2] > 0 for car in cars)
        plan = solve(cars, price, config, w=w)
        plans.append((w, plan))
        if len(cars) == 1 and w[2] == 0.0:
            # A zero proxy is feasible at this weight even when the car is fully served.
            return {**plan, "z": 0.0}
        return plan

    monkeypatch.setattr(oracle_validation, "EVChargeEnv", AuditedEnv)
    monkeypatch.setattr(oracle_validation, "solve_oracle", checked_solve)
    rows, summary = oracle_validation._run_oracle_validation(cfg, sessions, prices, scenarios)

    weight_columns = ["w_c", "w_u", "w_f"]
    expected_grid = {(wc, 6.0, wf) for wc in (0.5, 1.0, 2.0) for wf in (0.0, 0.5, 2.0)}
    oracle = rows.loc[rows["method"] == "oracle"]
    mpc = rows.loc[rows["method"] == "mpc"]
    assert len(oracle) == len(plans) == 27
    assert len(mpc) == 3
    assert set(mpc[weight_columns].itertuples(index=False, name=None)) == {mpc_weights}
    assert len(summary) == 10 and (summary["n_scenarios"] == 3).all()

    for scenario in scenarios:
        day = scenario["day"]
        day_rows = rows.loc[rows["day"] == day]
        assert len(day_rows) == 10
        for key in ("thin_seed", "price_day"):
            assert day_rows[key].eq(scenario[key]).all()
        day_oracle = oracle.loc[oracle["day"] == day]
        assert set(day_oracle[weight_columns].itertuples(index=False, name=None)) == expected_grid

        runs = [(mode, weights) for mode, selected, weights, _ in completed if selected == scenario]
        assert Counter(runs) == Counter([("priority", None), ("power", mpc_weights)] +
                                       [("power", weights) for weights in expected_grid])

    power_logs = [log for mode, _, _, log in completed if mode == "power"]
    for row, log in zip(rows.itertuples(index=False), power_logs, strict=True):
        admitted = log.loc[~log["blocked"]]
        req = admitted["req_kwh"].to_numpy()
        delivered = admitted["delivered_kwh"].to_numpy()
        ratios = np.divide(delivered, req, out=np.ones_like(delivered), where=req > 0)
        assert row.jain == pytest.approx(ratios.sum()**2 / (len(ratios) * np.dot(ratios, ratios)), abs=1e-9)
        assert row.min_served == pytest.approx(ratios.min(), abs=1e-9, rel=0)

    for row, (weights, plan) in zip(oracle.itertuples(index=False), plans, strict=True):
        assert (row.w_c, row.w_u, row.w_f) == weights
        assert row.cost_eur_day == pytest.approx(plan["cost_eur"], abs=1e-5, rel=0)
        assert row.unmet_kwh == pytest.approx(plan["unmet"].sum(), abs=1e-5, rel=0)
        assert row.energy_kwh == pytest.approx(plan["p"].sum() * cfg.dt_h, abs=1e-5, rel=0)

    zero_fairness = oracle.loc[(oracle["day"] == DAY) & (oracle["w_f"] == 0.0)]
    np.testing.assert_allclose(zero_fairness["min_served"], 1.0)
    np.testing.assert_allclose(zero_fairness["cost_eur_day"], 1.40)
    congested_fair = oracle.loc[(oracle["day"] == congested_day) & (oracle["w_f"] > 0.0)]
    np.testing.assert_allclose(congested_fair["min_served"], 50 / (8 * 7))
    assert (rows["peak_kw"] <= cfg.p_max_kw + 1e-6).all()
    print("Synthetic validation smoke results (means over three scenarios, except peak kW):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("Zero-fairness control: minimum served ratio 1.000000 for all three w_f=0 settings.")
