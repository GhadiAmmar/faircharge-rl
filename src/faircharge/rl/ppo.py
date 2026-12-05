"""PPO via SB3 (priority action).

Owner: B (task B2-B3). Contracts: Team Playbook v2.1, Section 3.

On-policy policy gradient with a clipped surrogate, GAE and optional entropy bonus (Playbook 2.4). The action is the
17-vector [budget, slot priorities] in [0, 1]; SB3 samples a Gaussian and clips to the bounds. Settings come from
configs/algos/ppo.yaml through A's harness helpers.
"""
from faircharge.rl.common import load_sb3, train_sb3
from faircharge.rl.registry import register_loader, register_trainer


@register_trainer("ppo")
def train(cfg, env_fns, run_dir):
    from stable_baselines3 import PPO

    train_sb3(PPO, cfg, env_fns, run_dir)


@register_loader("ppo")
def load(run_dir):
    from stable_baselines3 import PPO

    return load_sb3(PPO, run_dir)
