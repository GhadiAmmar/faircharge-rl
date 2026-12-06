"""Owner: B. percar_ppo: train 2k steps, reload, evaluate on 2 scenarios."""
import json

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3")

from faircharge.rl import train  # noqa: E402
from faircharge.rl.callbacks import rollout_metrics  # noqa: E402
from faircharge.rl.registry import load_policy, priorities  # noqa: E402

SMALL = {
    "algo": "percar_ppo",
    "action_mode": "priority",
    "encoder_hidden": 32,
    "n_envs": 1,
    "n_steps": 128,
    "batch_size": 64,
    "n_epochs": 2,
    "learning_rate": 3.0e-4,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "log_std_init": 0.0,
    "vec_normalize": {"obs": True, "reward": True},
}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("percar_ppo")
    cfg_path = tmp / "percar_small.yaml"
    cfg_path.write_text(yaml.safe_dump(SMALL))
    return train.main(
        ["--algo", "percar_ppo", "--tag", "smoke", "--seed", "0", "--config", str(cfg_path),
         "--steps", "2000", "--data", "fixture", "--eval-every", "1000", "--out", str(tmp / "run")]
    )


def test_run_folder_has_the_contract_files(run):
    for name in ("config.yaml", "curves.csv", "best_model.zip", "val_summary.json",
                 "val_per_scenario.parquet", "stdout.log"):
        assert (run / name).exists(), name
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["algo"] == "percar_ppo" and cfg["status"] == "done"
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


def test_shared_encoder_is_permutation_equivariant():
    """Swapping two occupied-style slot blocks swaps the matching priority outputs."""
    from faircharge.rl.percar_policy import PercarMlpExtractor

    torch = pytest.importorskip("torch")
    enc = PercarMlpExtractor(encoder_hidden=32)
    enc.eval()
    obs = torch.zeros(1, 121)
    # Distinct features in slots 0 and 1 (7 dims each).
    obs[0, 0:7] = torch.tensor([1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6])
    obs[0, 7:14] = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    obs[0, 112:121] = 0.5
    with torch.no_grad():
        mean = enc.forward_actor(obs)
        swapped = obs.clone()
        swapped[0, 0:7] = obs[0, 7:14]
        swapped[0, 7:14] = obs[0, 0:7]
        mean_s = enc.forward_actor(swapped)
    assert torch.allclose(mean[0, 0], mean_s[0, 0])  # budget ignores slot order
    assert torch.allclose(mean[0, 1], mean_s[0, 2])
    assert torch.allclose(mean[0, 2], mean_s[0, 1])
