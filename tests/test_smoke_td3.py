"""Owner: C. TD3: train 2k steps through the harness, reload, evaluate on 2 scenarios."""
import json

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3")

from faircharge.rl import train  # noqa: E402
from faircharge.rl.callbacks import rollout_metrics  # noqa: E402
from faircharge.rl.registry import load_policy, priorities  # noqa: E402

SMALL = {"algo": "td3", "action_mode": "priority", "net_arch": [32, 32], "buffer_size": 5000, "batch_size": 32,
         "learning_rate": 1.0e-3, "tau": 0.02, "learning_starts": 200, "train_freq": 1, "gradient_steps": 1,
         "action_noise_sigma": 0.1, "policy_delay": 2, "target_policy_noise": 0.2, "target_noise_clip": 0.5}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("td3")
    cfg_path = tmp / "td3_small.yaml"
    cfg_path.write_text(yaml.safe_dump(SMALL))
    return train.main(["--algo", "td3", "--tag", "smoke", "--seed", "0", "--config", str(cfg_path),
                       "--steps", "2000", "--data", "fixture", "--eval-every", "1000", "--out", str(tmp / "run")])


def test_run_folder_has_the_contract_files(run):
    for name in ("config.yaml", "curves.csv", "best_model.zip", "val_summary.json", "val_per_scenario.parquet",
                 "stdout.log"):
        assert (run / name).exists(), name
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["algo"] == "td3" and cfg["status"] == "done"
    summary = json.loads((run / "val_summary.json").read_text())
    assert np.isfinite(summary["val_return"])


def test_reload_is_deterministic_and_gives_a_valid_action(run):
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.env.fixtures import fixture_dataset
    from faircharge.rl.common import default_scenarios
    from faircharge.utils.config import EnvConfig

    sessions, prices = fixture_dataset()
    env = EVChargeEnv(EnvConfig(), sessions, prices, "val", action_mode="priority")
    scenarios = default_scenarios(sessions, prices, "val")[:2]
    policy = load_policy(run)
    a1, t1 = rollout_metrics(policy, env, scenarios)
    a2, _ = rollout_metrics(policy, env, scenarios)
    assert a1 == a2 and len(t1) == 2
    obs, _ = env.reset(options={"scenario": scenarios[0]})
    action = policy(obs, env)
    assert action.shape == (17,) and np.all((action >= 0) & (action <= 1))
    np.testing.assert_allclose(priorities(run, obs), action)


def test_every_td3_config_key_reaches_sb3():
    """The base config and every search-space key must be used by SB3 TD3 (nothing silently ignored)."""
    from stable_baselines3 import TD3

    from faircharge.rl.common import sb3_kwargs
    from faircharge.utils import io
    from faircharge.utils.config import EnvConfig

    base = io.load_yaml(io.REPO_ROOT / "configs" / "algos" / "td3.yaml")
    space = io.load_yaml(io.REPO_ROOT / "configs" / "search" / "td3.yaml")
    kwargs, ignored = sb3_kwargs(TD3, {**base, **{k: v[0] for k, v in space.items()}}, EnvConfig())
    assert ignored == []
    for key in ("learning_starts", "policy_delay", "target_policy_noise", "target_noise_clip", "batch_size"):
        assert key in kwargs, key
    assert "action_noise_sigma" in base and set(space) == {"learning_rate", "action_noise_sigma", "policy_delay",
                                                           "batch_size"}
