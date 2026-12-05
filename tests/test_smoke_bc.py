"""Owner: D. Fit BC on synthetic expert days, reload, and evaluate two scenarios."""
import json
from io import BytesIO
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import pytest

from faircharge.baselines.oracle_expert import _build_expert_dataset, _save_expert_archive
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import busy_days, busy_prices
from faircharge.env.obs import KWH_LEFT, OCC
from faircharge.rl.common import EnvFactory
from faircharge.rl.registry import get_trainer, load_policy, priorities
from faircharge.utils.config import EnvConfig
from faircharge.utils.io import REPO_ROOT, load_yaml, save_yaml

pytest.importorskip("sklearn")
from faircharge.rl import bc


@pytest.mark.parametrize(("max_iter", "expected_epochs"), [(10, 4), (3, 3)], ids=["patience", "iteration-limit"])
def test_bc_restores_best_holdback_epoch(monkeypatch, max_iter, expected_epochs):
    class ControlledMLP:
        def __init__(self, **params):
            assert params["early_stopping"] is False
            self.epoch = 0

        def partial_fit(self, observations, labels):
            assert set(observations[:, 0]) == {0, 1, 2, 3}
            self.epoch += 1

        def predict(self, observations):
            value = [0.5, 0.25, 0.75, 1.0][self.epoch - 1]
            return np.full((len(observations), 17), value, dtype=np.float32)

    days = np.repeat(np.arange(5), 96)
    obs = np.zeros((len(days), 121), dtype=np.float32)
    obs[:, 0] = days
    arrays = {"obs": obs, "action": np.zeros((len(days), 17), dtype=np.float32), "day_idx": days}
    config = load_yaml(REPO_ROOT / "configs" / "algos" / "bc.yaml")
    config.update(max_iter=max_iter, n_iter_no_change=2)

    monkeypatch.setattr(bc, "MLPRegressor", ControlledMLP)
    best, diagnostics = bc._fit_model(arrays, config, seed=0)

    assert diagnostics["epochs"] == expected_epochs
    assert diagnostics["holdback_days"] == [4]
    assert best.epoch == diagnostics["best_epoch"] == 2
    assert diagnostics["holdback"]["mse"] == pytest.approx(0.25**2)


def test_bc_synthetic_fit_reload_and_validation(tmp_path, monkeypatch):
    cfg = EnvConfig()
    training_sessions = busy_days(n_days=5, seed=0, split="train")
    training_prices = busy_prices(n_days=5, split="train")
    training_days = sorted(training_sessions["day"].unique())
    training_scenarios = [{"day": day, "thin_seed": i, "price_day": day} for i, day in enumerate(training_days)]
    arrays, _ = _build_expert_dataset(cfg, training_sessions, training_prices, training_scenarios)
    expert_path = tmp_path / "oracle_expert_synthetic.npz"
    _save_expert_archive(expert_path, arrays)
    monkeypatch.setattr(bc, "_EXPERT_ARCHIVE", expert_path)

    sessions = busy_days(n_days=2, seed=7, split="val", start_offset=5)
    prices = busy_prices(n_days=2, split="val", start_offset=5)
    validation_scenarios = [{"day": day, "thin_seed": 17 + i, "price_day": day}
                            for i, day in enumerate(sorted(sessions["day"].unique()))]
    assert set(training_days).isdisjoint(scenario["day"] for scenario in validation_scenarios)
    audited = []

    class AuditedEnv(EVChargeEnv):
        def step(self, action):
            assert action.shape == (17,) and action.dtype == np.float32
            assert np.isfinite(action).all()
            assert np.all((0.0 <= action) & (action <= 1.0))
            table = self.ev_table()
            occupied = table[:, OCC] > 0
            limit = np.where(occupied, np.minimum(cfg.rate_kw, table[:, KWH_LEFT] / cfg.dt_h), 0.0)
            result = super().step(action)
            powers = result[-1]["power_kw"]
            assert np.isfinite(powers).all()
            assert np.all((0.0 <= powers) & (powers <= limit + 1e-6))
            assert powers.sum() <= float(action[0]) * cfg.p_max_kw + 1e-6
            np.testing.assert_array_equal(powers[~occupied], 0.0)
            audited.append(powers.sum())
            return result

    env_fns = EnvFactory(cfg, sessions, prices, "priority", validation_scenarios)
    monkeypatch.setattr(env_fns, "val_env", lambda: AuditedEnv(cfg, sessions, prices, "val", action_mode="priority"))
    algo_config = load_yaml(REPO_ROOT / "configs" / "algos" / "bc.yaml")
    algo_config.update(batch_size=32, max_iter=6, data_fraction=0.5)
    run_cfg = {"algo": "bc", "tag": "synthetic-smoke", "action_mode": "priority", "seed": 3,
               "algo_cfg": algo_config, "data_source": "fixture"}
    run_dir = tmp_path / "synthetic_bc_run"
    run_dir.mkdir()
    save_yaml(run_cfg, run_dir / "config.yaml")
    summary = get_trainer("bc")(run_cfg, env_fns, run_dir)

    with ZipFile(run_dir / "best_model.zip") as archive:
        assert archive.namelist() == ["model.pkl"]
        model = joblib.load(BytesIO(archive.read("model.pkl")))
    assert model.hidden_layer_sizes == (256, 256)
    assert model.solver == "adam"
    assert model.learning_rate_init == 0.001
    assert model.alpha == 0.0001
    assert model.batch_size == 32 and model.max_iter == 6 and model.n_iter_no_change == 8

    diagnostics = json.loads((run_dir / "bc_fit.json").read_text())
    assert diagnostics["holdback_days"] == [4]
    assert len(diagnostics["fitting_days"]) == 2
    assert set(diagnostics["fitting_days"]).issubset({0, 1, 2, 3})
    assert diagnostics["best_epoch"] == int(np.argmin(diagnostics["holdback_mse_by_epoch"])) + 1
    assert model.t_ == diagnostics["best_epoch"] * 192
    for group in ("fitting", "holdback"):
        entry = diagnostics[group]
        assert entry["empty_steps"] > 0 and entry["occupied_steps"] > 0
        assert entry["empty_steps"] + entry["occupied_steps"] == entry["rows"]
        assert np.isfinite([entry["mse"], entry["empty_mse"], entry["occupied_mse"]]).all()

    probe = arrays["obs"][50]
    expected = np.clip(model.predict(probe[None])[0], 0.0, 1.0).astype(np.float32)
    np.testing.assert_array_equal(load_policy(run_dir)(probe, None), expected)
    np.testing.assert_array_equal(priorities(run_dir, probe), expected)

    table = pd.read_parquet(run_dir / "val_per_scenario.parquet")
    assert table[["day", "thin_seed", "price_day"]].to_dict("records") == validation_scenarios
    assert len(audited) == summary["validation_env_steps"] == 192
    assert max(audited) <= cfg.p_max_kw + 1e-6
    assert summary["env_steps"] == 0 and summary["expert_labels"] == 192 and summary["expert_holdback_labels"] == 96
    assert summary["fit_seconds"] > 0 and summary["decision_seconds_per_step"] > 0
    assert summary["evaluator"] == "eval.evaluate" and summary["n_scenarios"] == 2
    assert (run_dir / "curves.csv").is_file()
    print(f"Synthetic BC: {summary['expert_labels']} fit labels, {summary['expert_holdback_labels']} holdback labels, "
          f"best epoch {summary['best_epoch']}, {summary['validation_env_steps']} validation steps, "
          f"peak {max(audited):.6f} kW, fit {summary['fit_seconds']:.6f} s, "
          f"decision {summary['decision_seconds_per_step']:.9f} s/step")
    print(f"Synthetic BC validation: return {summary['return']:.9f}, unmet {summary['unmet_kwh']:.9f} kWh, "
          f"cost EUR {summary['cost_eur_day']:.9f}, Jain {summary['jain']:.9f}")
    for group in ("fitting", "holdback"):
        entry = diagnostics[group]
        print(f"{group}: {entry['empty_steps']} empty, {entry['occupied_steps']} occupied, "
              f"MSE {entry['mse']:.9f}, occupied MSE {entry['occupied_mse']:.9f}")
