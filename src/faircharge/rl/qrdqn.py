"""QR-DQN via sb3-contrib (meta action).

Owner: A (task A4). Contracts: Team Playbook v2.1, Section 3.

Quantile-regression DQN (Dabney et al., 2018) learns N quantiles of the return of every action instead of only its
mean; it acts greedily on the mean of the quantiles. Same meta action Discrete(17), network, buffer, batch and
epsilon schedule as D3QN (configs/algos/qrdqn.yaml), trained and evaluated through the shared harness.

quantiles(run_dir, obs) returns the predicted return quantiles of each action, for A6 (predicted spread of returns
against the returns realised on test days).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from faircharge.rl.common import load_frozen_norm, load_sb3, train_sb3
from faircharge.rl.registry import register_loader, register_trainer


@register_trainer("qrdqn")
def train(cfg, env_fns, run_dir):
    from sb3_contrib import QRDQN

    if cfg["action_mode"] != "meta":
        raise ValueError("qrdqn needs action_mode: meta (Discrete(17))")
    train_sb3(QRDQN, cfg, env_fns, run_dir)


@register_loader("qrdqn")
def load(run_dir):
    from sb3_contrib import QRDQN

    return load_sb3(QRDQN, run_dir)


def quantiles(run_dir, obs) -> np.ndarray:
    """Predicted return quantiles, shape (n_actions, n_quantiles), for one observation (frozen normalisation)."""
    import torch
    from sb3_contrib import QRDQN

    run_dir = Path(run_dir)
    model = QRDQN.load(str(run_dir / "best_model.zip"), device="cpu")
    norm = load_frozen_norm(run_dir / "vecnormalize.pkl")
    x = norm(obs) if norm else np.asarray(obs, dtype=np.float32)
    with torch.no_grad():
        q = model.policy.quantile_net(torch.as_tensor(x, dtype=torch.float32).reshape(1, -1))
    return q[0].numpy().T          # (n_quantiles, n_actions) -> (n_actions, n_quantiles)
