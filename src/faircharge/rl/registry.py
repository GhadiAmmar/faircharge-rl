"""Registry: every member registers a trainer and a loader for each algorithm (Playbook 3.4).

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.

How to register (in your own module, e.g. faircharge/rl/ppo.py):

    from faircharge.rl.common import load_sb3, train_sb3
    from faircharge.rl.registry import register_loader, register_trainer

    @register_trainer("ppo")
    def train(cfg, env_fns, run_dir):              # cfg: the dict saved as config.yaml
        from stable_baselines3 import PPO
        train_sb3(PPO, cfg, env_fns, run_dir)

    @register_loader("ppo")
    def load(run_dir):                             # -> PolicyFn (obs, env) -> action, deterministic
        from stable_baselines3 import PPO
        return load_sb3(PPO, run_dir)

The module is imported lazily the first time its algo name is asked for (see MODULES below).
"""
from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

# (obs, env) -> action. Rules and MPC may read env.ev_table() instead of obs.
PolicyFn = Callable[[np.ndarray, object], "np.ndarray | int"]

# Keys: "d3qn", "qrdqn", "ppo", "percar_ppo", "sac", "td3", "pref_sac", "masked_ppo", "bc"
TRAINERS: dict[str, Callable] = {}   # (cfg, env_fns, run_dir) -> None
LOADERS: dict[str, Callable] = {}    # (run_dir) -> PolicyFn

# algo -> (module that registers it, owner)
MODULES = {
    "d3qn": ("faircharge.rl.d3qn", "A"),
    "qrdqn": ("faircharge.rl.qrdqn", "A"),
    "ppo": ("faircharge.rl.ppo", "B"),
    "percar_ppo": ("faircharge.rl.percar_policy", "B"),
    "sac": ("faircharge.rl.sac", "C"),
    "td3": ("faircharge.rl.td3", "C"),
    "pref_sac": ("faircharge.rl.pref", "C"),
    "masked_ppo": ("faircharge.rl.masked_ppo", "D"),
    "bc": ("faircharge.rl.bc", "D"),
}


def register_trainer(name: str):
    def deco(fn):
        TRAINERS[name] = fn
        return fn
    return deco


def register_loader(name: str):
    def deco(fn):
        LOADERS[name] = fn
        return fn
    return deco


def _ensure(name: str, table: dict, kind: str) -> Callable:
    if name not in table and name in MODULES:
        importlib.import_module(MODULES[name][0])
    if name not in table:
        if name in MODULES:
            module, owner = MODULES[name]
            raise NotImplementedError(f"no {kind} registered for '{name}' yet: owner {owner} adds "
                                      f"@register_{kind}('{name}') in {module}")
        raise KeyError(f"unknown algo '{name}'; known: {sorted(MODULES)}")
    return table[name]


def get_trainer(name: str) -> Callable:
    return _ensure(name, TRAINERS, "trainer")


def get_loader(name: str) -> Callable:
    return _ensure(name, LOADERS, "loader")


def run_config(run_dir) -> dict:
    return yaml.safe_load((Path(run_dir) / "config.yaml").read_text())


def load_policy(run_dir) -> PolicyFn:
    """Reads config.yaml["algo"] and dispatches to LOADERS; deterministic."""
    return get_loader(run_config(run_dir)["algo"])(Path(run_dir))


def priorities(run_dir, obs, env=None) -> np.ndarray:
    """Budget + slot priorities (or the meta action), for the replay tool.

    priority mode: the 17-vector [budget, slot priorities]; meta mode: a length-1 array with the action index;
    power mode: the 16 slot powers in kW. Pass env when the policy reads env.ev_table() (rules, MPC); RL policies
    only use obs, so env may be None for them.
    """
    policy = _cached_policy(str(Path(run_dir).resolve()))
    return np.atleast_1d(np.asarray(policy(np.asarray(obs, dtype=np.float32), env)))


@lru_cache(maxsize=8)
def _cached_policy(run_dir: str) -> PolicyFn:
    return load_policy(run_dir)
