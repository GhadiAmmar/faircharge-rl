"""TD3 via SB3 (priority action).

Owner: C (task C4). Contracts: Team Playbook v2.1, Section 3.

Twin Delayed DDPG (Playbook 2.4): a deterministic actor with clipped double-Q (the smaller of two critics), delayed
actor updates (policy_delay) and target-policy smoothing (clipped noise on the target action). Exploration is
Gaussian noise action_noise_sigma on the 17-vector [budget, slot priorities] in [0, 1]; SB3 works in [-1, 1]
internally and rescales to the bounds. Same networks, buffer, warm-up and update schedule as SAC (configs/algos/td3.yaml),
so the two differ only in the algorithm. Settings come from configs/algos/td3.yaml through A's harness helpers.
"""
from faircharge.rl.common import load_sb3, train_sb3
from faircharge.rl.registry import register_loader, register_trainer


@register_trainer("td3")
def train(cfg, env_fns, run_dir):
    from stable_baselines3 import TD3

    train_sb3(TD3, cfg, env_fns, run_dir)


@register_loader("td3")
def load(run_dir):
    from stable_baselines3 import TD3

    return load_sb3(TD3, run_dir)
