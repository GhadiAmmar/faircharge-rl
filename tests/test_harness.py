"""Owner: A. The shared harness: registry, train CLI, run folder, and the SB3 helpers B, C and D call."""
import json

import numpy as np
import pytest
import yaml

from faircharge.rl import registry, train


def test_registry_names_the_owner_of_a_missing_trainer(monkeypatch):
    monkeypatch.setitem(registry.MODULES, "_missing", ("faircharge.rl.registry", "Z"))
    with pytest.raises(NotImplementedError, match="owner Z"):
        registry.get_trainer("_missing")
    with pytest.raises(KeyError, match="unknown algo"):
        registry.get_trainer("not_an_algo")


def test_cli_rejects_a_config_for_another_algo(tmp_path):
    cfg = tmp_path / "x.yaml"
    cfg.write_text(yaml.safe_dump({"algo": "qrdqn", "action_mode": "meta"}))
    pytest.importorskip("torch")
    with pytest.raises(SystemExit, match="says algo"):
        train.main(["--algo", "d3qn", "--tag", "t", "--config", str(cfg), "--steps", "10", "--data", "fixture",
                    "--out", str(tmp_path / "run")])


def test_set_overrides_reach_the_env_config(tmp_path):
    import argparse

    cfg = tmp_path / "x.yaml"
    cfg.write_text(yaml.safe_dump({"algo": "d3qn", "action_mode": "meta"}))
    args = argparse.Namespace(algo="d3qn", tag="ab1", seed=1, config=str(cfg), steps=10, data="fixture",
                              eval_every=None, set=["w_f=0.0", "sort_slots_by=arrival"], out=str(tmp_path / "r"),
                              overwrite=False)
    run_cfg, env_fns, out = train.build(args)
    assert env_fns.cfg.w_f == 0.0 and env_fns.cfg.sort_slots_by == "arrival"
    assert run_cfg["env_cfg"]["w_f"] == 0.0 and run_cfg["eval_every"] == 20000 and out.exists()
    assert len(env_fns.val_scenarios) == run_cfg["n_val_scenarios"] > 0


@pytest.mark.parametrize("algo_name, cls_path, extra", [
    ("_test_sb3_ppo", "stable_baselines3:PPO",
     {"action_mode": "priority", "n_envs": 2, "n_steps": 128, "batch_size": 64, "n_epochs": 2,
      "net_arch": [32, 32], "vec_normalize": {"obs": True, "reward": True}, "log_std_init": -0.5}),
    ("_test_sb3_dqn", "stable_baselines3:DQN",
     {"action_mode": "meta", "net_arch": [32, 32], "buffer_size": 2000, "batch_size": 32, "learning_starts": 100,
      "exploration": {"eps_start": 1.0, "eps_end": 0.05, "fraction": 0.5}}),
])
def test_sb3_helpers_train_save_reload(tmp_path, algo_name, cls_path, extra):
    """What B, C and D do: register a trainer that calls train_sb3 and a loader that calls load_sb3."""
    pytest.importorskip("stable_baselines3")
    import importlib

    from faircharge.rl.common import load_sb3, train_sb3

    module, name = cls_path.split(":")
    model_cls = getattr(importlib.import_module(module), name)
    registry.register_trainer(algo_name)(lambda cfg, env_fns, run_dir: train_sb3(model_cls, cfg, env_fns, run_dir))
    registry.register_loader(algo_name)(lambda run_dir: load_sb3(model_cls, run_dir))

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"algo": algo_name, **extra}))
    out = train.main(["--algo", algo_name, "--tag", "smoke", "--config", str(cfg), "--steps", "512",
                      "--data", "fixture", "--eval-every", "256", "--out", str(tmp_path / "run")])
    assert (out / "best_model.zip").exists() and (out / "curves.csv").exists()
    if extra.get("vec_normalize"):
        assert (out / "vecnormalize.pkl").exists()
    summary = json.loads((out / "val_summary.json").read_text())
    assert np.isfinite(summary["val_return"]) and np.isfinite(summary["random_val_return"])
    policy = registry.load_policy(out)
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.env.fixtures import fixture_dataset
    from faircharge.utils.config import EnvConfig

    sessions, prices = fixture_dataset()
    env = EVChargeEnv(EnvConfig(), sessions, prices, "val", action_mode=extra["action_mode"])
    obs, _ = env.reset(seed=0)
    action = policy(obs, env)
    assert env.action_space.contains(np.asarray(action, dtype=env.action_space.dtype)
                                     if extra["action_mode"] == "priority" else action)
