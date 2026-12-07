"""Shared per-car PPO policy: one MLP scores every slot; permutation-equivariant.

Owner: B (task B4). Contracts: Team Playbook v2.1, Section 3 / member brief.

Playbook wiring:
  slots X = obs[0:112].reshape(16, 7), global g = obs[112:121]
  encoder φ: MLP(16 → H → H) on each [x_j, g] → h_j (shared weights)
  context c = masked mean of h_j over occupied slots, concatenated with g
  priority ψ([h_j, c]) → μ_j; budget β(c) → μ_0; critic features = c (V via SB3 value_net)
  Diagonal Gaussian over the 17 means with a learned log_std (SB3 default).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path

import yaml

from faircharge.env.obs import N_SLOTS, OBS_DIM, SLOT_DIM
from faircharge.rl.common import load_frozen_norm, train_sb3
from faircharge.rl.registry import register_loader, register_trainer

N_GLOBAL = OBS_DIM - N_SLOTS * SLOT_DIM  # 9
PER_SLOT_IN = SLOT_DIM + N_GLOBAL       # 16
# Slot feature 0 is "occupied" (obs.SLOT_FEATURES / playbook).
OCC_FEAT = 0


class PercarMlpExtractor(nn.Module):
    """Shared per-slot encoder; latent_pi is the 17-dim Gaussian mean; latent_vf is context c."""

    def __init__(self, encoder_hidden: int = 64):
        super().__init__()
        h = int(encoder_hidden)
        self.latent_dim_pi = N_SLOTS + 1
        self.latent_dim_vf = h + N_GLOBAL  # c = [masked_mean(h_j), g]
        self.encoder = nn.Sequential(
            nn.Linear(PER_SLOT_IN, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
        )
        # ψ([h_j, c]) → priority logit for slot j
        self.priority_head = nn.Linear(h + self.latent_dim_vf, 1)
        # β(c) → budget mean
        self.budget_head = nn.Sequential(
            nn.Linear(self.latent_dim_vf, h),
            nn.ReLU(),
            nn.Linear(h, 1),
        )

    def _encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # features: (B, 121) flattened obs (SB3 FlattenExtractor)
        batch = features.shape[0]
        slots = features[:, : N_SLOTS * SLOT_DIM].view(batch, N_SLOTS, SLOT_DIM)
        glob = features[:, N_SLOTS * SLOT_DIM : OBS_DIM]
        x = torch.cat([slots, glob.unsqueeze(1).expand(-1, N_SLOTS, -1)], dim=-1)
        h = self.encoder(x)
        occ = (slots[:, :, OCC_FEAT] > 0).to(dtype=h.dtype).unsqueeze(-1)  # (B, N, 1)
        denom = occ.sum(dim=1).clamp(min=1.0)
        pooled = (h * occ).sum(dim=1) / denom
        context = torch.cat([pooled, glob], dim=-1)  # (B, H+9)
        return h, context, occ

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        h, context, _occ = self._encode(features)
        c_exp = context.unsqueeze(1).expand(-1, N_SLOTS, -1)
        priorities = self.priority_head(torch.cat([h, c_exp], dim=-1)).squeeze(-1)
        budget = self.budget_head(context)
        return torch.cat([budget, priorities], dim=-1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        _h, context, _occ = self._encode(features)
        return context

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)


def make_percar_policy(encoder_hidden: int = 64, log_std_init: float = 0.0):
    """Build an ActorCriticPolicy subclass closed over the encoder width and log_std_init."""
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.torch_layers import FlattenExtractor

    hidden = int(encoder_hidden)
    std_init = float(log_std_init)

    class PercarActorCriticPolicy(ActorCriticPolicy):
        def __init__(self, *args, **kwargs):
            kwargs["net_arch"] = []
            kwargs["features_extractor_class"] = FlattenExtractor
            kwargs["features_extractor_kwargs"] = {}
            kwargs["ortho_init"] = False
            kwargs["log_std_init"] = std_init
            self._percar_hidden = hidden
            super().__init__(*args, **kwargs)

        def _build_mlp_extractor(self) -> None:
            self.mlp_extractor = PercarMlpExtractor(self._percar_hidden)

        def _build(self, lr_schedule) -> None:
            super()._build(lr_schedule)
            # latent_pi is already the action mean; do not remix slots.
            # Keep the parent's log_std Parameter; drop the unused Linear action_net
            # from the optimizer by rebuilding over live parameters only.
            self.action_net = nn.Identity()
            self.optimizer = self.optimizer_class(
                self.parameters(),
                lr=lr_schedule(1),
                **self.optimizer_kwargs,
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
    train_sb3(PPO, cfg, env_fns, run_dir, policy=policy_cls)


@register_loader("percar_ppo")
def load(run_dir):
    """Load with a fresh policy class so 3.14 cloudpickle in the zip is not unpickled.

    C verified: custom_objects policy_class + schedule stubs load on 3.10/3.13 and
    reproduce val returns on 3.13 across all 450 scenarios (no retrain).
    """
    from stable_baselines3 import PPO

    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    algo_cfg = cfg.get("algo_cfg") or {}
    clip = float(algo_cfg.get("clip_range", 0.2))
    model = PPO.load(
        str(run_dir / "best_model.zip"),
        device="cpu",
        custom_objects={
            "policy_class": make_percar_policy(**_policy_kwargs(algo_cfg)),
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: clip,
        },
    )
    norm = load_frozen_norm(run_dir / "vecnormalize.pkl")

    def policy(obs, env=None):
        x = norm(obs) if norm else np.asarray(obs, dtype=np.float32)
        action, _ = model.predict(x, deterministic=True)
        return int(action) if np.ndim(action) == 0 else action

    return policy
