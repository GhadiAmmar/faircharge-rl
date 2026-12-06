"""D2 expert archive and independent pre-action alignment checks."""
import numpy as np
import pandas as pd
import pytest

from faircharge.baselines import oracle_expert
from faircharge.baselines.lp_oracle import _collect_oracle_inputs, solve_oracle
from faircharge.baselines.oracle_expert import (
    _build_expert_dataset,
    _load_expert_archive,
    _save_expert_archive,
    _split_expert_days,
)
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import DAY, busy_days, busy_prices
from faircharge.env.obs import ARR_STEP, OCC, PORT
from faircharge.utils.config import EnvConfig


@pytest.fixture
def training_inputs():
    next_day = "2019-01-08"
    first = pd.DataFrame([
        ("a", 0, 3, 3, 1.25),
        ("b", 0, 1, 1, 1.5),
        ("successor", 1, 3, 3, 2.0),
    ], columns=["session_id", "arr_step", "dep_step", "est_dep_step", "req_kwh"])
    first = first.assign(day=DAY, split="train", req_source="user", kwh_delivered_real=first["req_kwh"])
    sessions = pd.concat([first, busy_days(n_days=1, seed=0, start_offset=1)], ignore_index=True)
    prices = busy_prices(n_days=2)
    prices.loc[prices["price_day"] == next_day, "eur_per_kwh"] *= 1.2
    scenarios = [{"day": next_day, "thin_seed": 23, "price_day": DAY},
                 {"day": DAY, "thin_seed": 17, "price_day": next_day}]
    return sessions, prices, scenarios


def test_two_day_synthetic_archive_and_every_pre_action_pair(training_inputs, tmp_path):
    cfg = EnvConfig()
    sessions, prices, scenarios = training_inputs
    arrays, day_scenarios = _build_expert_dataset(cfg, sessions, prices, scenarios)
    assert day_scenarios == scenarios[::-1]
    path = tmp_path / "oracle_expert_synthetic.npz"
    _save_expert_archive(path, arrays)
    loaded = _load_expert_archive(path)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"obs", "action", "day_idx", "step"}
        for key in archive.files:
            np.testing.assert_array_equal(archive[key], arrays[key])
            np.testing.assert_array_equal(archive[key], loaded[key])
    with pytest.raises(FileExistsError):
        _save_expert_archive(path, arrays)

    assert loaded["obs"].shape == (192, 121)
    assert loaded["action"].shape == (192, 17)
    assert loaded["obs"].dtype == loaded["action"].dtype == np.float32
    assert loaded["day_idx"].dtype == loaded["step"].dtype == np.int32
    assert np.isfinite(loaded["obs"]).all() and np.isfinite(loaded["action"]).all()
    assert np.all((0.0 <= loaded["action"]) & (loaded["action"] <= 1.0))
    np.testing.assert_array_equal(loaded["day_idx"], np.repeat([0, 1], 96))
    np.testing.assert_array_equal(loaded["step"], np.tile(np.arange(96), 2))

    weights = (1.0, 6.0, 0.5)
    afap = EVChargeEnv(cfg, sessions, prices, "train", action_mode="priority")
    oracle = EVChargeEnv(cfg, sessions, prices, "train", action_mode="power")
    empty_steps = 0
    saw_sorted_power = False
    for day_idx, scenario in enumerate(day_scenarios):
        admitted, cars = _collect_oracle_inputs(afap, scenario)
        if day_idx == 0:
            ports = admitted.set_index("session_id")["port"]
            assert ports["b"] == ports["successor"] == 1
        curve = prices.loc[prices["price_day"] == scenario["price_day"]].sort_values("step")["eur_per_kwh"]
        plan = solve_oracle(cars, curve.to_numpy(dtype=np.float64), cfg, w=weights)["p"]
        rows_by_car = {(row.port, row.arr_step): i for i, row in enumerate(admitted.itertuples())}
        obs, _ = oracle.reset(seed=0, options={"scenario": scenario, "weights": weights})

        for step in range(96):
            row = day_idx * 96 + step
            table = oracle.ev_table()
            powers = np.zeros(cfg.n_ports, dtype=np.float32)
            occupied_slots = np.flatnonzero(table[:, OCC] > 0)
            for slot in occupied_slots:
                car = (int(table[slot, PORT]), int(table[slot, ARR_STEP]))
                powers[slot] = plan[rows_by_car[car], step]
                saw_sorted_power |= slot != car[0] and powers[slot] > 0
            expected_action = np.r_[min(1.0, powers.sum() / cfg.p_max_kw), powers / cfg.rate_kw]
            np.testing.assert_array_equal(loaded["obs"][row], obs)
            np.testing.assert_allclose(loaded["action"][row], expected_action, atol=1e-7, rtol=0)
            if not occupied_slots.size:
                np.testing.assert_array_equal(loaded["action"][row], np.zeros(17))
                empty_steps += 1
            obs, _, terminated, truncated, info = oracle.step(powers)
            np.testing.assert_allclose(info["power_kw"], powers, atol=1e-5, rtol=0)
            assert terminated == (step == 95) and not truncated

    assert empty_steps > 0 and saw_sorted_power
    fit, validation = _split_expert_days(loaded["day_idx"])
    assert fit.sum() == validation.sum() == 96
    assert set(loaded["day_idx"][fit]) == {0}
    assert set(loaded["day_idx"][validation]) == {1}
    assert np.all(fit ^ validation)
    print(f"Synthetic expert archive: {path}")
    print(f"Verified {len(loaded['obs'])} paired rows, including {empty_steps} empty-station steps; "
          f"BC fitting and validation each contain {fit.sum()} rows from distinct days.")


def test_expert_archive_uses_configured_weights(training_inputs, tmp_path, monkeypatch):
    sessions, prices, scenarios = training_inputs
    sessions = sessions.iloc[:1].copy()
    sessions.loc[0, ["dep_step", "est_dep_step", "req_kwh"]] = [1, 1, 1.0]
    prices = prices.assign(eur_per_kwh=0.30)
    scenario = scenarios[1]
    cfg = EnvConfig(w_c=2.0, w_u=1.0, w_f=0.0)
    baseline, _ = _build_expert_dataset(EnvConfig(), sessions, prices, [scenario])
    np.testing.assert_allclose(baseline["action"][0, :2], [4.0 / cfg.p_max_kw, 4.0 / cfg.rate_kw])

    solve_weights = []
    replay_weights = []

    def checked_solve(cars, price, config, w):
        solve_weights.append(w)
        return solve_oracle(cars, price, config, w=w)

    class AuditedEnv(EVChargeEnv):
        def reset(self, *, seed=None, options=None):
            if self.action_mode == "power":
                replay_weights.append(options["weights"])
            return super().reset(seed=seed, options=options)

    monkeypatch.setattr(oracle_expert, "solve_oracle", checked_solve)
    monkeypatch.setattr(oracle_expert, "EVChargeEnv", AuditedEnv)
    arrays, _ = _build_expert_dataset(cfg, sessions, prices, [scenario])
    weights = (2.0, 1.0, 0.0)
    assert solve_weights == replay_weights == [weights]

    path = tmp_path / "oracle_expert_configured.npz"
    _save_expert_archive(path, arrays)
    loaded = _load_expert_archive(path)
    # At these weights the LP leaves demand unmet, even at the occupied first step.
    np.testing.assert_array_equal(loaded["obs"][0], baseline["obs"][0])
    np.testing.assert_array_equal(loaded["action"], np.zeros((96, 17), dtype=np.float32))


@pytest.mark.parametrize("day_kind", ["session", "price"])
@pytest.mark.parametrize("also_in_train", [False, True], ids=["validation-only", "mixed-split"])
def test_expert_days_must_belong_exclusively_to_training(training_inputs, day_kind, also_in_train):
    sessions, prices, scenarios = training_inputs
    frame, column = (sessions, "day") if day_kind == "session" else (prices, "price_day")
    same_day = frame[column] == DAY
    validation_rows = frame.loc[same_day].assign(split="val")
    train_rows = frame if also_in_train else frame.loc[~same_day]
    mixed = pd.concat([train_rows, validation_rows], ignore_index=True)
    if day_kind == "session":
        sessions = mixed
    else:
        prices = mixed

    with pytest.raises(ValueError, match=f"{day_kind} day must belong exclusively"):
        _build_expert_dataset(EnvConfig(), sessions, prices, scenarios)


@pytest.mark.parametrize(
    ("key", "change", "message"),
    [("obs", lambda values: values[:, :-1], "Expert obs"),
     ("obs", lambda values: np.full_like(values, np.nan), "Expert obs"),
     ("action", lambda values: values.astype(np.float64), "Expert action"),
     ("action", lambda values: np.full_like(values, 1.01), "within"),
     ("day_idx", lambda values: values.astype(np.float32), "integer array"),
     ("step", lambda values: values[::-1], "ordered steps")],
    ids=["shape", "finite", "action-dtype", "action-bounds", "index-dtype", "step-order"],
)
def test_expert_loader_rejects_invalid_archive(tmp_path, key, change, message):
    arrays = {"obs": np.zeros((96, 121), dtype=np.float32),
              "action": np.zeros((96, 17), dtype=np.float32),
              "day_idx": np.zeros(96, dtype=np.int32), "step": np.arange(96, dtype=np.int32)}
    arrays[key] = change(arrays[key])
    path = tmp_path / "malformed_synthetic.npz"
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match=message):
        _load_expert_archive(path)
