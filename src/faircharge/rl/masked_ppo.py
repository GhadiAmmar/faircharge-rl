"""Masked PPO on the meta action space (Playbook 9.2).

Owner: D (task D4). Contracts: Team Playbook v2.1, Section 3.
"""
from pathlib import Path

import numpy as np

from faircharge.env.ev_env import META_BUDGETS, META_RULES
from faircharge.env.obs import KWH_LEFT, LAXITY_H, OCC
from faircharge.rl.common import load_frozen_norm, sb3_kwargs
from faircharge.rl.registry import register_loader, register_trainer

BUDGETS = list(META_BUDGETS)


def mask_fn(env) -> np.ndarray:
    """Return the legal meta actions using the current sorted slot table."""
    cfg, table = env.cfg, env.ev_table()
    occupied = table[:, OCC] > 0
    mask = np.ones(1 + len(META_RULES) * len(BUDGETS), dtype=bool)
    if not occupied.any():
        mask[1:] = False
        return mask

    critical = occupied & (table[:, LAXITY_H] < cfg.dt_h)
    if critical.any():
        need_kw = np.minimum(cfg.rate_kw, table[critical, KWH_LEFT] / cfg.dt_h).sum()
        mask[:] = False
        llf = META_RULES.index("llf") * len(BUDGETS) + 1
        mask[llf:llf + len(BUDGETS)] = np.asarray(BUDGETS) * cfg.p_max_kw >= min(need_kw, cfg.p_max_kw)
        if not mask.any():
            mask[llf + len(BUDGETS) - 1] = True
    return mask


def _masked_policy(model, norm):
    def policy(obs, env):
        if env is None:
            raise ValueError("Masked PPO requires the live environment to compute its action mask")
        features = norm(obs) if norm is not None else np.asarray(obs, dtype=np.float32)
        action, _ = model.predict(features, action_masks=mask_fn(env), deterministic=True)
        return int(np.asarray(action).item())

    return policy


@register_trainer("masked_ppo")
def train(cfg, env_fns, run_dir):
    """Train with ActionMasker and score every checkpoint with the same mask."""
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

    from faircharge.rl.callbacks import SB3EvalCallback, run_meta

    if env_fns.action_mode != "meta":
        raise ValueError("Masked PPO requires a meta-mode environment")

    class MaskedEvalCallback(SB3EvalCallback):
        def _policy(self, norm):
            return _masked_policy(self.model, norm)

    def make_env(seed):
        return ActionMasker(env_fns.make(seed=seed), mask_fn)

    algo_cfg = cfg["algo_cfg"]
    seed = cfg["seed"]
    # ActionMasker is used in-process. Subprocess workers need action_masks on the environment itself.
    venv = VecMonitor(DummyVecEnv([lambda i=i: make_env(seed + i) for i in range(int(algo_cfg.get("n_envs", 1)))]))
    try:
        norm_cfg = algo_cfg.get("vec_normalize")
        if norm_cfg:
            venv = VecNormalize(venv, norm_obs=bool(norm_cfg.get("obs", True)),
                                norm_reward=bool(norm_cfg.get("reward", False)), gamma=env_fns.cfg.gamma)
        kwargs, ignored = sb3_kwargs(MaskablePPO, algo_cfg, env_fns.cfg)
        if ignored:
            print(f"[harness] config keys not used by MaskablePPO: {ignored}")
        model = MaskablePPO("MlpPolicy", venv, seed=seed, verbose=0, **kwargs)
        callback = MaskedEvalCallback(env_fns, run_dir, eval_every=cfg["eval_every"], meta=run_meta(cfg))
        model.learn(total_timesteps=cfg["steps"], callback=callback)
        callback.final_eval()
    finally:
        venv.close()


@register_loader("masked_ppo")
def load(run_dir):
    """Load a deterministic meta policy. Pass the live environment on each call."""
    from sb3_contrib import MaskablePPO

    run_dir = Path(run_dir)
    model = MaskablePPO.load(str(run_dir / "best_model.zip"), device="cpu")
    return _masked_policy(model, load_frozen_norm(run_dir / "vecnormalize.pkl"))
