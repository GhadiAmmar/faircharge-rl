"""Shared per-car PPO policy: one MLP scores every slot; permutation-equivariant.

Owner: B (task B4). Contracts: Team Playbook v2.1, Section 3.

Each slot's 7 features are concatenated with the 9 global features (16 inputs), then passed through a
shared MLP ``16 -> H -> H``. Slot priorities come from a shared linear head on each embedding; the
budget comes from a head on the globals only. The critic pools slot embeddings with the globals.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from faircharge.env.obs import N_SLOTS, OBS_DIM, SLOT_DIM
from faircharge.rl.common import load_sb3, train_sb3
from faircharge.rl.registry import register_loader, register_trainer

N_GLOBAL = OBS_DIM - N_SLOTS * SLOT_DIM  # 9
PER_SLOT_IN = SLOT_DIM + N_GLOBAL       # 16 (= comment in configs/algos/percar_ppo.yaml)


class PercarMlpExtractor(nn.Module):
    """Shared per-slot encoder; latent_pi is the 17-dim Gaussian mean (budget + priorities)."""

    def __init__(self, encoder_hidden: int = 64):
        super().__init__()
        h = int(encoder_hidden)
        self.latent_dim_pi = N_SLOTS + 1
        self.latent_dim_vf = h
        self.encoder = nn.Sequential(
            nn.Linear(PER_SLOT_IN, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
        )
        self.priority_head = nn.Linear(h, 1)
        self.budget_head = nn.Sequential(nn.Linear(N_GLOBAL, h), nn.ReLU(), nn.Linear(h, 1))
        self.value_head = nn.Sequential(nn.Linear(h + N_GLOBAL, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())

    def _encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # features: (B, 121) flattened obs (SB3 FlattenExtractor)
        batch = features.shape[0]
        slots = features[:, : N_SLOTS * SLOT_DIM].view(batch, N_SLOTS, SLOT_DIM)
        glob = features[:, N_SLOTS * SLOT_DIM : OBS_DIM]
        x = torch.cat([slots, glob.unsqueeze(1).expand(-1, N_SLOTS, -1)], dim=-1)
        return self.encoder(x), glob

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        h, glob = self._encode(features)
        priorities = self.priority_head(h).squeeze(-1)
        budget = self.budget_head(glob)
        return torch.cat([budget, priorities], dim=-1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        h, glob = self._encode(features)
        return self.value_head(torch.cat([h.mean(dim=1), glob], dim=-1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)


def make_percar_policy(encoder_hidden: int = 64, log_std_init: float = 0.0):
    """Build an ActorCriticPolicy subclass closed over the encoder width."""
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.torch_layers import FlattenExtractor

    class PercarActorCriticPolicy(ActorCriticPolicy):
        def __init__(self, *args, **kwargs):
            kwargs["net_arch"] = []
            kwargs["features_extractor_class"] = FlattenExtractor
            kwargs["features_extractor_kwargs"] = {}
            self._percar_hidden = int(encoder_hidden)
            self._percar_log_std_init = float(log_std_init)
            super().__init__(*args, **kwargs)

        def _build_mlp_extractor(self) -> None:
            self.mlp_extractor = PercarMlpExtractor(self._percar_hidden)

        def _build(self, lr_schedule) -> None:
            super()._build(lr_schedule)
            # latent_pi is already the action mean; do not remix slots.
            self.action_net = nn.Identity()
            # Re-init log_std after parent build (parent used default log_std_init).
            n_actions = int(np.prod(self.action_space.shape))
            self.log_std = nn.Parameter(
                torch.ones(n_actions, device=self.device) * self._percar_log_std_init
            )

    PercarActorCriticPolicy.__name__ = "PercarActorCriticPolicy"
    return PercarActorCriticPolicy


def _policy_kwargs(algo_cfg: dict) -> dict[str, Any]:
    return {
        "encoder_hidden": int(algo_cfg.get("encoder_hidden", 64)),
        "log_std_init": float(algo_cfg.get("log_std_init", 0.0)),
    }


@register_trainer("percar_ppo")
def train(cfg, env_fns, run_dir):
    from stable_baselines3 import PPO

    algo_cfg = cfg["algo_cfg"]
    policy_cls = make_percar_policy(**_policy_kwargs(algo_cfg))
    # Drop keys that belong only to the custom policy (avoid harness "ignored" noise).
    train_sb3(PPO, cfg, env_fns, run_dir, policy=policy_cls)


@register_loader("percar_ppo")
def load(run_dir):
    from stable_baselines3 import PPO

    # Custom policy is stored in the zip; SB3 reloads the class from the cloudpickle.
    return load_sb3(PPO, run_dir)
