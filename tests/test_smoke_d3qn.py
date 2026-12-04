"""Owner: A. D3QN: train 2k steps through the harness, reload, evaluate on 2 scenarios."""
import json

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")

from faircharge.rl import train  # noqa: E402
from faircharge.rl.callbacks import rollout_metrics  # noqa: E402
from faircharge.rl.d3qn import NStepReplay, epsilon  # noqa: E402
from faircharge.rl.registry import load_policy, priorities  # noqa: E402

SMALL = {"algo": "d3qn", "action_mode": "meta", "net_arch": [64, 64], "learning_rate": 1.0e-3,
         "buffer_size": 5000, "batch_size": 32, "learning_starts": 200, "n_step": 3,
         "target_update": {"type": "soft", "tau": 0.01}, "exploration": {"fraction": 0.5}, "log_every": 1000}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("d3qn")
    cfg_path = tmp / "d3qn_small.yaml"
    cfg_path.write_text(yaml.safe_dump(SMALL))
    return train.main(["--algo", "d3qn", "--tag", "smoke", "--seed", "0", "--config", str(cfg_path),
                       "--steps", "2000", "--data", "fixture", "--eval-every", "1000", "--out", str(tmp / "run")])


def test_run_folder_has_the_contract_files(run):
    for name in ("config.yaml", "curves.csv", "best_model.pt", "val_summary.json", "val_per_scenario.parquet",
                 "stdout.log"):
        assert (run / name).exists(), name
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["algo"] == "d3qn" and cfg["status"] == "done" and cfg["data_source"] == "fixture"
    assert "git_hash" in cfg
    curves = (run / "curves.csv").read_text().splitlines()
    assert curves[0].startswith("env_step,ep_return_mean,val_return") and len(curves) == 3   # header + 2 evals
    summary = json.loads((run / "val_summary.json").read_text())
    assert np.isfinite(summary["val_return"]) and "beats_random" in summary


def test_reload_and_evaluate_two_scenarios(run):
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
    assert a1 == a2, "evaluation must be deterministic"
    assert len(t1) == 2
    obs, _ = env.reset(options={"scenario": scenarios[0]})
    action = policy(obs, env)
    assert isinstance(action, int) and 0 <= action < 17
    assert priorities(run, obs).tolist() == [action]


def test_nstep_returns_and_terminal_flush():
    buf = NStepReplay(capacity=10, obs_dim=1, n=3, gamma=0.5)
    for t in range(4):                                    # rewards 1, 2, 3, 4; the 4th step ends the episode
        buf.add([t], 0, t + 1.0, [t + 1], terminated=(t == 3), truncated=False)
    assert buf.size == 4
    assert np.allclose(buf.ret[:4], [1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3 + 0.25 * 4, 3 + 0.5 * 4, 4])
    assert np.allclose(buf.disc[:4], [0.125, 0.0, 0.0, 0.0])
    assert np.allclose(buf.next_obs[:4, 0], [3, 4, 4, 4])


def test_epsilon_schedule():
    exp = {"eps_start": 1.0, "eps_end": 0.05, "fraction": 0.3}
    assert epsilon(0, 1000, exp) == 1.0
    assert epsilon(150, 1000, exp) == pytest.approx(0.525)
    assert epsilon(300, 1000, exp) == pytest.approx(0.05) and epsilon(999, 1000, exp) == pytest.approx(0.05)
