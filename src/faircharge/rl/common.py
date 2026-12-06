"""Environment factories, VecNormalize save/load, and ready-made SB3 trainer/loader helpers.

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.

Every trainer receives an EnvFactory as its env_fns argument:
    env_fns.make(split, seed)       one EVChargeEnv (random scenarios; use for training)
    env_fns.vec(n_envs, seed)       an SB3 VecEnv of n_envs training envs (SubprocVecEnv when n_envs > 1)
    env_fns.val_env()               a validation EVChargeEnv
    env_fns.val_scenarios           the fixed validation scenarios (data/scenarios_val.json, or a default list)
"""
from __future__ import annotations

import copy
import inspect
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.env.ev_env import EVChargeEnv, _key
from faircharge.utils.config import EnvConfig


def default_scenarios(sessions: pd.DataFrame, prices: pd.DataFrame, split: str, per_day: int = 2) -> list[dict]:
    """Deterministic scenarios for a split when B's scenarios file is not there yet: each day x per_day thin seeds."""
    days = sorted(sessions.loc[sessions["split"] == split, "day"].map(_key).unique())
    pdays = sorted(prices.loc[prices["split"] == split, "price_day"].map(_key).unique())
    if not days or not pdays:
        raise ValueError(f"no {split} days in the data")
    return [{"day": d, "thin_seed": s, "price_day": pdays[i % len(pdays)]}
            for i, d in enumerate(days) for s in range(per_day)]


class EnvFactory:
    def __init__(self, cfg: EnvConfig, sessions, prices, action_mode: str, val_scenarios: list,
                 train_split: str = "train", val_split: str = "val"):
        self.cfg, self.sessions, self.prices = cfg, sessions, prices
        self.action_mode, self.val_scenarios = action_mode, val_scenarios
        self.train_split, self.val_split = train_split, val_split

    def make(self, split: str | None = None, seed: int | None = None) -> EVChargeEnv:
        return EVChargeEnv(self.cfg, self.sessions, self.prices, split or self.train_split,
                           action_mode=self.action_mode, seed=seed)

    def val_env(self) -> EVChargeEnv:
        return EVChargeEnv(self.cfg, self.sessions, self.prices, self.val_split,
                           action_mode=self.action_mode, scenarios=self.val_scenarios)

    def vec(self, n_envs: int = 1, seed: int = 0, subproc: bool | None = None):
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

        fns = [_EnvThunk(self, seed + i) for i in range(n_envs)]
        use_subproc = n_envs > 1 if subproc is None else subproc
        venv = SubprocVecEnv(fns) if use_subproc else DummyVecEnv(fns)
        return VecMonitor(venv)


class _EnvThunk:
    """Picklable env constructor for SubprocVecEnv (Windows needs picklable callables)."""

    def __init__(self, factory: EnvFactory, seed: int):
        self.factory, self.seed = factory, seed

    def __call__(self):
        return self.factory.make(seed=self.seed)


# ----------------------------------------------------------------------------- observation normalisation
class FrozenObsNorm:
    """A frozen copy of running obs statistics: what evaluation and loaders apply (training=False)."""

    def __init__(self, mean, var, clip: float = 10.0, eps: float = 1e-8):
        self.mean, self.var, self.clip, self.eps = np.asarray(mean), np.asarray(var), clip, eps

    def __call__(self, obs):
        return np.clip((np.asarray(obs, dtype=np.float64) - self.mean) / np.sqrt(self.var + self.eps),
                       -self.clip, self.clip).astype(np.float32)


def frozen_norm_from_vecnormalize(venv) -> FrozenObsNorm | None:
    from stable_baselines3.common.vec_env import VecNormalize

    v = venv
    while v is not None and not isinstance(v, VecNormalize):
        v = getattr(v, "venv", None)
    if v is None or not v.norm_obs:
        return None
    rms = copy.deepcopy(v.obs_rms)
    return FrozenObsNorm(rms.mean, rms.var, clip=v.clip_obs, eps=v.epsilon)


def save_vecnormalize(venv, path) -> None:
    from stable_baselines3.common.vec_env import VecNormalize

    v = venv
    while v is not None and not isinstance(v, VecNormalize):
        v = getattr(v, "venv", None)
    if v is not None:
        v.save(str(path))


def load_frozen_norm(path) -> FrozenObsNorm | None:
    """Reads vecnormalize.pkl and returns its frozen obs normaliser (training=False, norm_reward=False)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        v = pickle.load(f)
    if not v.norm_obs:
        return None
    return FrozenObsNorm(v.obs_rms.mean, v.obs_rms.var, clip=v.clip_obs, eps=v.epsilon)


# ----------------------------------------------------------------------------- SB3 helpers for every owner
def sb3_kwargs(model_cls, algo_cfg: dict, env_cfg: EnvConfig) -> tuple[dict, list]:
    """Maps a configs/algos/*.yaml dict to SB3 constructor kwargs. Returns (kwargs, ignored keys)."""
    accepted = set(inspect.signature(model_cls.__init__).parameters)
    harness_keys = {"algo", "action_mode", "n_envs", "vec_normalize", "net_arch", "n_quantiles",
                    "log_std_init", "encoder_hidden", "action_noise_sigma", "env", "eval_every",
                    "base_config", "seeds", "steps", "weight_grid", "pref_cond"}
    kwargs, ignored = {"gamma": env_cfg.gamma}, []
    policy_kwargs = {}
    if "net_arch" in algo_cfg:
        policy_kwargs["net_arch"] = list(algo_cfg["net_arch"])
    if "n_quantiles" in algo_cfg:
        policy_kwargs["n_quantiles"] = algo_cfg["n_quantiles"]
    if "log_std_init" in algo_cfg:
        policy_kwargs["log_std_init"] = float(algo_cfg["log_std_init"])
    for key, value in algo_cfg.items():
        if key in harness_keys:
            continue
        if key == "exploration" and isinstance(value, dict):      # DQN-style schedule
            kwargs.update(exploration_initial_eps=value.get("eps_start", 1.0),
                          exploration_final_eps=value.get("eps_end", 0.05),
                          exploration_fraction=value.get("fraction", 0.1))
        elif key in accepted:
            kwargs[key] = value
        else:
            ignored.append(key)
    if policy_kwargs:
        kwargs["policy_kwargs"] = policy_kwargs
    return {k: v for k, v in kwargs.items() if k in accepted}, ignored


def train_sb3(model_cls, cfg: dict, env_fns: EnvFactory, run_dir: Path, policy="MlpPolicy", **extra):
    """Generic SB3 trainer: builds the vec env (+ VecNormalize), evaluates every eval_every steps,
    keeps best_model.zip and vecnormalize.pkl. Owners can call this from their registered trainer."""
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import VecNormalize

    from faircharge.rl.callbacks import SB3EvalCallback

    algo_cfg, env_cfg = cfg["algo_cfg"], env_fns.cfg
    venv = env_fns.vec(int(algo_cfg.get("n_envs", 1)), seed=cfg["seed"])
    vn = algo_cfg.get("vec_normalize")
    if vn:
        venv = VecNormalize(venv, norm_obs=bool(vn.get("obs", True)), norm_reward=bool(vn.get("reward", False)),
                            gamma=env_cfg.gamma)
    kwargs, ignored = sb3_kwargs(model_cls, algo_cfg, env_cfg)
    if ignored:
        print(f"[harness] config keys not used by {model_cls.__name__}: {ignored}")
    if "action_noise_sigma" in algo_cfg:
        n = venv.action_space.shape[0]
        kwargs["action_noise"] = NormalActionNoise(np.zeros(n), algo_cfg["action_noise_sigma"] * np.ones(n))
    kwargs.update(extra)
    model = model_cls(policy, venv, seed=cfg["seed"], verbose=0, **kwargs)
    from faircharge.rl.callbacks import run_meta

    callback = SB3EvalCallback(env_fns, run_dir, eval_every=cfg["eval_every"], meta=run_meta(cfg))
    model.learn(total_timesteps=cfg["steps"], callback=callback)
    callback.final_eval()
    venv.close()


def load_sb3(model_cls, run_dir: Path):
    """Generic SB3 loader -> deterministic PolicyFn (obs, env) -> action, with frozen normalisation."""
    run_dir = Path(run_dir)
    model = model_cls.load(str(run_dir / "best_model.zip"), device="cpu")
    norm = load_frozen_norm(run_dir / "vecnormalize.pkl")

    def policy(obs, env=None):
        x = norm(obs) if norm else np.asarray(obs, dtype=np.float32)
        action, _ = model.predict(x, deterministic=True)
        return int(action) if np.ndim(action) == 0 else action

    return policy
