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
    "vec_normalize": {"obs": True, "reward": True, "slot_wise": True},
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
    """Swapping occupied slots permutes priorities; budget and critic context stay fixed."""
    from faircharge.rl.percar_policy import PercarMlpExtractor

    torch = pytest.importorskip("torch")
    enc = PercarMlpExtractor(encoder_hidden=32)
    enc.eval()
    obs = torch.zeros(1, 121)
    # Distinct occupied features in slots 0 and 1 (7 dims each).
    obs[0, 0:7] = torch.tensor([1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6])
    obs[0, 7:14] = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    obs[0, 112:121] = 0.5
    with torch.no_grad():
        mean = enc.forward_actor(obs)
        ctx = enc.forward_critic(obs)
        swapped = obs.clone()
        swapped[0, 0:7] = obs[0, 7:14]
        swapped[0, 7:14] = obs[0, 0:7]
        mean_s = enc.forward_actor(swapped)
        ctx_s = enc.forward_critic(swapped)
    assert torch.allclose(mean[0, 0], mean_s[0, 0])  # budget from c ignores slot order
    assert torch.allclose(ctx, ctx_s)  # occupied pooled context is permutation-invariant
    assert torch.allclose(mean[0, 1], mean_s[0, 2])
    assert torch.allclose(mean[0, 2], mean_s[0, 1])


def test_occupied_pooled_context_feeds_all_heads_and_excludes_empty_slots():
    """Playbook: c = masked_mean(h_j | occupied) || g; ψ([h_j,c]), β(c), V features = c."""
    from faircharge.rl.percar_policy import PercarMlpExtractor

    torch = pytest.importorskip("torch")
    enc = PercarMlpExtractor(encoder_hidden=32)
    enc.eval()
    obs = torch.zeros(1, 121)
    obs[0, 0:7] = torch.tensor([1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6])  # occupied
    obs[0, 7:14] = torch.tensor([0.0, 0.9, 0.8, 0.7, 0.1, 0.2, 0.3])  # empty
    obs[0, 112:121] = torch.linspace(0.1, 0.9, 9)
    with torch.no_grad():
        h, context, occ = enc._encode(obs)
        actor = enc.forward_actor(obs)
        critic = enc.forward_critic(obs)
    assert occ[0, 0, 0] == 1.0 and occ[0, 1, 0] == 0.0
    assert torch.allclose(context, critic)
    assert torch.allclose(context[0, -9:], obs[0, 112:121])
    # Empty slot must not contribute to the pooled half of c.
    assert torch.allclose(context[0, :32], h[0, 0])
    # β(c) and ψ([h_j, c]) both depend on occupied context (not empty-slot mean).
    c_exp = context.unsqueeze(1).expand(-1, 16, -1)
    with torch.no_grad():
        pri = enc.priority_head(torch.cat([h, c_exp], dim=-1)).squeeze(-1)
        bud = enc.budget_head(context)
    assert torch.allclose(actor[0, 0], bud[0, 0])
    assert torch.allclose(actor[0, 1:], pri[0])
    # Perturbing an empty slot leaves c (and therefore β / critic) unchanged.
    obs_empty_touch = obs.clone()
    obs_empty_touch[0, 8] = 0.42
    with torch.no_grad():
        _h2, context2, _ = enc._encode(obs_empty_touch)
        actor2 = enc.forward_actor(obs_empty_touch)
    assert torch.allclose(context, context2)
    assert torch.allclose(actor[0, 0], actor2[0, 0])


def test_slot_wise_norm_is_permutation_equivariant():
    """Flat per-index norm breaks equivariance; shared slot-feature stats preserve it."""
    from faircharge.rl.common import FrozenObsNorm, SlotSharedRunningMeanStd

    rms = SlotSharedRunningMeanStd()
    # Asymmetric raw traffic: many samples with high values only in slot 0.
    batch = np.zeros((64, 121), dtype=np.float64)
    batch[:, 0:7] = np.linspace(0.0, 2.0, 64)[:, None]
    batch[:, 7:14] = 0.1
    batch[:, 112:121] = 0.5
    rms.update(batch)
    # Shared stats => identical mean/var for feature k across every slot.
    for k in range(7):
        assert abs(rms.mean[k] - rms.mean[7 + k]) < 1e-12
        assert abs(rms.var[k] - rms.var[7 + k]) < 1e-12
    norm = FrozenObsNorm(rms.mean, rms.var)
    obs = np.zeros(121, dtype=np.float32)
    obs[0:7] = [1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6]
    obs[7:14] = [1.0, 0.9, 0.8, 0.7, 0.1, 0.2, 0.3]
    obs[112:121] = 0.5
    swapped = obs.copy()
    swapped[0:7], swapped[7:14] = obs[7:14].copy(), obs[0:7].copy()
    n, ns = norm(obs), norm(swapped)
    np.testing.assert_allclose(n[0:7], ns[7:14], atol=1e-6)
    np.testing.assert_allclose(n[7:14], ns[0:7], atol=1e-6)
    np.testing.assert_allclose(n[112:121], ns[112:121], atol=1e-6)


def test_normalized_policy_permutation_equivariant():
    """Full eval path: slot-wise FrozenObsNorm then PercarMlpExtractor stays equivariant."""
    from faircharge.rl.common import FrozenObsNorm, SlotSharedRunningMeanStd
    from faircharge.rl.percar_policy import PercarMlpExtractor

    torch = pytest.importorskip("torch")
    rms = SlotSharedRunningMeanStd()
    batch = np.random.default_rng(0).normal(size=(128, 121))
    # Mark slots 0/1 occupied often so encoder sees realistic flags.
    batch[:, 0] = 1.0
    batch[:, 7] = 1.0
    rms.update(batch)
    norm = FrozenObsNorm(rms.mean, rms.var)
    enc = PercarMlpExtractor(encoder_hidden=32)
    enc.eval()
    obs = np.zeros(121, dtype=np.float32)
    obs[0:7] = [1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6]
    obs[7:14] = [1.0, 0.9, 0.8, 0.7, 0.1, 0.2, 0.3]
    obs[112:121] = 0.5
    swapped = obs.copy()
    swapped[0:7], swapped[7:14] = obs[7:14].copy(), obs[0:7].copy()
    with torch.no_grad():
        mean = enc.forward_actor(torch.as_tensor(norm(obs)).unsqueeze(0))
        mean_s = enc.forward_actor(torch.as_tensor(norm(swapped)).unsqueeze(0))
        ctx = enc.forward_critic(torch.as_tensor(norm(obs)).unsqueeze(0))
        ctx_s = enc.forward_critic(torch.as_tensor(norm(swapped)).unsqueeze(0))
    assert torch.allclose(mean[0, 0], mean_s[0, 0], atol=1e-5)
    assert torch.allclose(ctx, ctx_s, atol=1e-5)
    assert torch.allclose(mean[0, 1], mean_s[0, 2], atol=1e-5)
    assert torch.allclose(mean[0, 2], mean_s[0, 1], atol=1e-5)


def test_log_std_is_in_optimizer_and_updates():
    """Live Gaussian log_std must be an optimizer Parameter that receives gradients."""
    torch = pytest.importorskip("torch")
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.env.fixtures import fixture_dataset
    from faircharge.rl.percar_policy import make_percar_policy
    from faircharge.utils.config import EnvConfig
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    sessions, prices = fixture_dataset()

    def _make():
        return EVChargeEnv(EnvConfig(), sessions, prices, "train", action_mode="priority")

    policy_cls = make_percar_policy(encoder_hidden=32, log_std_init=0.0)
    model = PPO(policy_cls, DummyVecEnv([_make]), n_steps=64, batch_size=32, n_epochs=1, seed=0)
    assert any(p is model.policy.log_std for g in model.policy.optimizer.param_groups for p in g["params"])
    before = model.policy.log_std.detach().clone()
    model.learn(total_timesteps=256)
    after = model.policy.log_std.detach()
    assert not torch.allclose(before, after), "log_std should move when it is in the optimizer"
