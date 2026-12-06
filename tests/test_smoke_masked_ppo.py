"""D4 mask cases and a synthetic MaskablePPO train/reload smoke test."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import busy_days, busy_prices, three_car_day, two_peak_prices
from faircharge.env.obs import EV_TABLE_COLS, KWH_LEFT, LAXITY_H, OCC
from faircharge.rl.masked_ppo import mask_fn
from faircharge.utils.config import EnvConfig


@pytest.mark.parametrize(
    ("cars", "laxity_h", "allowed"),
    [
        (0, 0.0, [0]),
        (1, 0.25, list(range(17))),
        (1, 0.0, [1, 2, 3, 4]),
        (2, 0.0, [2, 3, 4]),
        (16, 0.0, [4]),
    ],
    ids=["empty", "noncritical-at-boundary", "one-critical", "minimum-budget", "over-capacity"],
)
def test_mask_allowed_actions(cars, laxity_h, allowed):
    cfg = EnvConfig()
    table = np.zeros((cfg.n_ports, EV_TABLE_COLS))
    table[:cars, OCC] = 1
    table[:cars, KWH_LEFT] = cfg.rate_kw * cfg.dt_h
    table[:cars, LAXITY_H] = laxity_h
    mask = mask_fn(SimpleNamespace(cfg=cfg, ev_table=lambda: table))

    assert mask.shape == (17,) and mask.dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(mask), allowed)


def test_mask_uses_only_present_state():
    cfg = EnvConfig()
    sessions = three_car_day()
    sessions.loc[0, ["arr_step", "dep_step", "est_dep_step", "req_kwh"]] = [0, 2, 1, 2.0]
    changed = sessions.copy()
    changed.loc[0, "dep_step"] = 8
    changed.loc[1, "arr_step"] = 1
    env = EVChargeEnv(cfg, sessions, two_peak_prices(), "train", action_mode="meta")
    changed_env = EVChargeEnv(cfg, changed, two_peak_prices(), "train", action_mode="meta")

    env.reset(seed=0)
    changed_env.reset(seed=0)
    np.testing.assert_array_equal(env.ev_table(), changed_env.ev_table())
    np.testing.assert_array_equal(np.flatnonzero(mask_fn(env)), [1, 2, 3, 4])
    np.testing.assert_array_equal(mask_fn(env), mask_fn(changed_env))


def test_masked_ppo_synthetic_train_reload_and_evaluate(tmp_path, monkeypatch):
    contrib = pytest.importorskip("sb3_contrib")

    from faircharge.rl import train
    from faircharge.rl.common import EnvFactory
    from faircharge.rl.registry import load_policy, priorities

    sessions = pd.concat([busy_days(2), busy_days(2, split="val", start_offset=2)], ignore_index=True)
    prices = pd.concat([busy_prices(2), busy_prices(2, split="val", start_offset=2)], ignore_index=True)
    val_days = sessions.loc[sessions["split"] == "val", "day"].unique()
    scenarios = [{"day": day, "price_day": day, "thin_seed": 0} for day in val_days]
    train_masks = []

    class AuditedTrainEnv(EVChargeEnv):
        def step(self, action):
            mask = mask_fn(self)
            assert mask[int(action)]
            train_masks.append(mask.sum())
            return super().step(action)

    def make_train_env(factory, split=None, seed=None):
        return AuditedTrainEnv(factory.cfg, sessions, prices, split or factory.train_split,
                               action_mode=factory.action_mode, seed=seed)

    predict = contrib.MaskablePPO.predict
    evaluated_masks = []

    def audited_predict(model, obs, *args, **kwargs):
        mask = kwargs["action_masks"]
        assert mask.shape == (17,) and mask.dtype == np.bool_
        evaluated_masks.append(int(mask.sum()))
        return predict(model, obs, *args, **kwargs)

    monkeypatch.setattr(EnvFactory, "make", make_train_env)
    monkeypatch.setattr(train.io, "load_data", lambda _source: (sessions, prices, "fixture"))
    monkeypatch.setattr(train, "_val_scenarios", lambda _sessions, _prices: (scenarios, "synthetic smoke"))
    monkeypatch.setattr(contrib.MaskablePPO, "predict", audited_predict)
    config = {"algo": "masked_ppo", "action_mode": "meta", "net_arch": [32, 32], "n_steps": 128,
              "batch_size": 32, "n_epochs": 2, "vec_normalize": {"obs": True, "reward": False}}
    config_path = tmp_path / "small.yaml"
    config_path.write_text(yaml.safe_dump(config))
    run = train.main(["--algo", "masked_ppo", "--tag", "smoke", "--seed", "0", "--config", str(config_path),
                      "--steps", "2048", "--data", "fixture", "--eval-every", "1024", "--set", "thin_q=1.0",
                      "--out", str(tmp_path / "run")])
    assert len(train_masks) == 2048 and 1 in train_masks and 17 in train_masks
    assert len(evaluated_masks) == 3 * 2 * 96 and 1 in evaluated_masks
    assert (run / "best_model.zip").is_file() and (run / "vecnormalize.pkl").is_file()
    summary = json.loads((run / "val_summary.json").read_text())
    rows = pd.read_parquet(run / "val_per_scenario.parquet")
    assert summary["env_steps"] == 2048 and summary["n_scenarios"] == 2
    assert summary["evaluator"] == "eval.evaluate" and np.isfinite(summary["val_return"])
    assert set(rows["day"]) == set(val_days) and (rows["peak_kw"] <= 50 + 1e-5).all()

    policy = load_policy(run)
    env = EVChargeEnv(EnvConfig(), sessions, prices, "val", action_mode="meta")
    peak = 0.0
    for scenario in scenarios:
        obs, _ = env.reset(seed=0, options={"scenario": scenario})
        assert policy(obs, env) == 0
        np.testing.assert_array_equal(priorities(run, obs, env), [0])
        with pytest.raises(ValueError, match="live environment"):
            policy(obs, None)
        for step in range(env.cfg.steps_per_day):
            table = env.ev_table()
            action = policy(obs, env)
            assert isinstance(action, int) and mask_fn(env)[action]
            assert action == policy(obs, env)
            obs, _, terminated, truncated, info = env.step(action)
            limit = np.where(table[:, OCC] > 0,
                             np.minimum(env.cfg.rate_kw, table[:, KWH_LEFT] / env.cfg.dt_h), 0.0)
            powers = info["power_kw"]
            assert np.all(powers >= 0) and np.all(powers <= limit + 1e-5)
            assert powers.sum() <= env.cfg.p_max_kw + 1e-5
            peak = max(peak, float(powers.sum()))
            assert not truncated and terminated == (step == env.cfg.steps_per_day - 1)
    assert peak == pytest.approx(summary["peak_kw"], abs=1e-5)
    print(f"Masked PPO synthetic smoke: 2048 training steps, {len(rows)} validation scenarios, "
          f"peak {peak:.6f} kW, val_return {summary['val_return']:.6f}, "
          f"best checkpoint at {summary['best_env_step']} steps")
