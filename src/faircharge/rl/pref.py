"""Preference-conditioned SAC: weights resampled each episode from the 9-point grid.

Owner: C (task C3). Contracts: Team Playbook v2.1, Sections 2.4, 2.6 and 3.

The env (pref_cond: true) appends (w_c, w_u, w_f) / PREF_SCALE at observation indices 121-123 and, at every training
reset, draws w_c from {0.5, 1, 2} and w_f from {0, 0.5, 2} with w_u = 6 (Playbook 2.6), so one network learns the
whole trade-off. At evaluation the weights are passed in reset(options={"weights": ...}).

configs/algos/pref_sac.yaml names a base config (base_config: sac_tuned -> configs/algos/sac_tuned.yaml, the SAC config
chosen by A's tuning tool, python -m faircharge.rl.tune table --algo sac);
the trainer starts from it and lets pref_sac.yaml override single keys. The merged settings are saved in the run's
config.yaml as algo_cfg_resolved. During training the harness keeps the best checkpoint by validation return at the
main weights (w_c=1, w_u=6, w_f=0.5); C5 then evaluates that checkpoint at all nine grid points.
"""
from __future__ import annotations

from pathlib import Path

from faircharge.rl.common import load_sb3, train_sb3
from faircharge.rl.registry import register_loader, register_trainer
from faircharge.utils import io

# Keys of pref_sac.yaml that describe the experiment, not SAC settings.
PREF_ONLY = ("algo", "base_config", "seeds", "steps", "weight_grid")


def resolve_config(pref_cfg: dict, algos_dir=None) -> dict:
    """Base SAC config + pref_sac.yaml overrides, with pref_cond forced on."""
    algos_dir = Path(algos_dir or io.REPO_ROOT / "configs" / "algos")
    base_name = pref_cfg.get("base_config", "sac_tuned")
    path = algos_dir / f"{base_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: tune SAC first (python -m faircharge.rl.tune table --algo sac)")
    base = io.load_yaml(path)
    if base.get("algo") not in (None, "sac"):
        raise ValueError(f"base_config {base_name} is algo {base.get('algo')}, expected sac")
    merged = {k: v for k, v in base.items() if k != "algo"}
    merged.update({k: v for k, v in pref_cfg.items() if k not in PREF_ONLY})
    merged["algo"] = "pref_sac"
    merged["pref_cond"] = True
    return merged


def check_weight_grid(pref_cfg: dict, env_cfg) -> None:
    """pref_sac.yaml's weight_grid must be the grid the env samples from (they are written in two places)."""
    from faircharge.env.ev_env import PREF_GRID_W_C, PREF_GRID_W_F

    grid = pref_cfg.get("weight_grid")
    if not grid:
        return
    same = (sorted(map(float, grid["w_c"])) == sorted(PREF_GRID_W_C)
            and sorted(map(float, grid["w_f"])) == sorted(PREF_GRID_W_F)
            and float(grid["w_u"]) == float(env_cfg.w_u))
    if not same:
        raise ValueError(f"weight_grid {grid} differs from the env's grid w_c={PREF_GRID_W_C}, w_f={PREF_GRID_W_F}, "
                         f"w_u={env_cfg.w_u}")


@register_trainer("pref_sac")
def train(cfg, env_fns, run_dir):
    from stable_baselines3 import SAC

    if not env_fns.cfg.pref_cond:
        raise ValueError("pref_sac needs pref_cond: true in its config (the env must append the weights)")
    check_weight_grid(cfg["algo_cfg"], env_fns.cfg)
    resolved = resolve_config(cfg["algo_cfg"])
    cfg["algo_cfg_resolved"] = resolved          # the harness writes cfg to config.yaml again at the end
    io.save_yaml(cfg, Path(run_dir) / "config.yaml")
    shown = {k: v for k, v in resolved.items() if k not in ("algo", "action_mode", "pref_cond")}
    print(f"[pref_sac] base {cfg['algo_cfg'].get('base_config', 'sac_tuned')}: {shown}", flush=True)
    train_sb3(SAC, {**cfg, "algo_cfg": resolved}, env_fns, run_dir)


@register_loader("pref_sac")
def load(run_dir):
    """Deterministic PolicyFn; the env it runs in must be built with pref_cond=True (eval/methods does this)."""
    from stable_baselines3 import SAC

    return load_sb3(SAC, run_dir)
