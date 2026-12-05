"""Owner: A. QR-DQN: train 2k steps through the harness, reload, evaluate on 2 scenarios."""
import json

import numpy as np
import pytest
import yaml

pytest.importorskip("sb3_contrib")

from faircharge.rl import train  # noqa: E402
from faircharge.rl.callbacks import rollout_metrics  # noqa: E402
from faircharge.rl.qrdqn import quantiles  # noqa: E402
from faircharge.rl.registry import load_policy, priorities  # noqa: E402

SMALL = {"algo": "qrdqn", "action_mode": "meta", "net_arch": [32, 32], "n_quantiles": 10, "buffer_size": 5000,
         "batch_size": 32, "learning_rate": 1.0e-3, "learning_starts": 200, "train_freq": 1, "gradient_steps": 1,
         "target_update_interval": 500, "max_grad_norm": 10, "vec_normalize": {"obs": True, "reward": False},
         "exploration": {"eps_start": 1.0, "eps_end": 0.05, "fraction": 0.5}}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qrdqn")
    cfg_path = tmp / "qrdqn_small.yaml"
    cfg_path.write_text(yaml.safe_dump(SMALL))
    return train.main(["--algo", "qrdqn", "--tag", "smoke", "--seed", "0", "--config", str(cfg_path),
                       "--steps", "2000", "--data", "fixture", "--eval-every", "1000", "--out", str(tmp / "run")])


def test_run_folder_has_the_contract_files(run):
    for name in ("config.yaml", "curves.csv", "best_model.zip", "vecnormalize.pkl", "val_summary.json",
                 "val_per_scenario.parquet", "stdout.log"):
        assert (run / name).exists(), name
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["algo"] == "qrdqn" and cfg["status"] == "done"
    assert np.isfinite(json.loads((run / "val_summary.json").read_text())["val_return"])


def test_reload_is_deterministic_and_quantiles_have_the_right_shape(run):
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.env.fixtures import fixture_dataset
    from faircharge.rl.common import default_scenarios
    from faircharge.utils.config import EnvConfig

    sessions, prices = fixture_dataset()
    env = EVChargeEnv(EnvConfig(), sessions, prices, "val", action_mode="meta")
    scenarios = default_scenarios(sessions, prices, "val")[:2]
    policy = load_policy(run)
    a1, t1 = rollout_metrics(policy, env, scenarios)
    a2, _ = rollout_metrics(policy, env, scenarios)
    assert a1 == a2 and len(t1) == 2
    obs, _ = env.reset(options={"scenario": scenarios[0]})
    action = policy(obs, env)
    assert isinstance(action, int) and 0 <= action < 17
    assert priorities(run, obs).tolist() == [action]
    q = quantiles(run, obs)
    assert q.shape == (17, 10)
    assert int(np.argmax(q.mean(axis=1))) == action          # greedy on the mean of the quantiles
