"""SAC via SB3 (priority action).

Owner: C (task C2-C3). Contracts: Team Playbook v2.1, Section 3.

Maximum-entropy actor-critic with twin Q-networks and automatic temperature (Playbook 2.4). The action is the
17-vector [budget, slot priorities] in [0, 1]; SB3 squashes with tanh and rescales to the bounds, and the entropy
target scales with the 17 action dimensions. Settings come from configs/algos/sac.yaml through A's harness helpers.
"""
from faircharge.rl.common import load_sb3, train_sb3
from faircharge.rl.registry import register_loader, register_trainer


@register_trainer("sac")
def train(cfg, env_fns, run_dir):
    from stable_baselines3 import SAC

    train_sb3(SAC, cfg, env_fns, run_dir)


@register_loader("sac")
def load(run_dir):
    from stable_baselines3 import SAC

    return load_sb3(SAC, run_dir)
