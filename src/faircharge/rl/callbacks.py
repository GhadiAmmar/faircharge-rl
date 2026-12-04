"""Periodic validation, curves.csv, best checkpoint, and the end-of-run validation summary.

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.4.

Every eval_every env steps: run the current policy deterministically, with frozen normalisation, on the fixed
validation scenarios; append a row to curves.csv; keep the best checkpoint by validation return (ties: lower
unmet kWh). At the end, re-evaluate the best checkpoint and a random policy and write val_summary.json and
val_per_scenario.parquet.

Which evaluator: C's evaluate() (faircharge.eval.evaluate) whenever it is implemented and accepts env=, so
reported validation numbers come from evaluate(). The harness passes env= so evaluate() runs on exactly the data
the scenarios belong to. Until then a quick built-in rollout is used, and val_summary.json says so in "evaluator":
those numbers are for learning curves and smoke runs only, never for the report.
"""
from __future__ import annotations

import csv
import inspect
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.env.fairness import jain

CURVE_COLUMNS = ["env_step", "ep_return_mean", "val_return", "val_unmet_kwh", "val_cost_eur", "val_jain",
                 "explore"]


def rollout_metrics(policy_fn, env, scenarios: list) -> tuple[dict, pd.DataFrame]:
    """Deterministic episodes on fixed scenarios. Returns (means, per-scenario table)."""
    rows = []
    weights = (env.cfg.w_c, env.cfg.w_u, env.cfg.w_f)     # fixed main weights, also for pref-conditioned envs
    for sc in scenarios:
        obs, info = env.reset(options={"scenario": sc, "weights": weights})
        ret = cost = unmet = 0.0
        done = False
        while not done:
            obs, r, done, _, step_info = env.step(policy_fn(obs, env))
            ret += r
            cost += step_info["cost_eur"]
            unmet += step_info["unmet_kwh_departed"]
        log = env.episode_log()
        admitted = log[~log["blocked"]]
        rows.append({"day": info["day"], "thin_seed": info["thin_seed"], "price_day": info["price_day"],
                     "return": ret, "cost_eur": cost, "unmet_kwh": unmet,
                     "jain": jain(admitted["served_ratio"].to_numpy()), "blocked": int(log["blocked"].sum())})
    table = pd.DataFrame(rows)
    means = {"val_return": float(table["return"].mean()), "val_unmet_kwh": float(table["unmet_kwh"].mean()),
             "val_cost_eur": float(table["cost_eur"].mean()), "val_jain": float(table["jain"].mean())}
    return means, table


C_EVALUATE = "eval.evaluate"
QUICK_ROLLOUT = "harness quick rollout (learning curves and smoke runs only; not for reported numbers)"


def c_evaluate():
    """C's evaluate() if it is implemented with the env= argument, else None."""
    try:
        from faircharge.eval import evaluate as module
    except ImportError:
        return None
    fn = getattr(module, "evaluate", None)
    if fn is None or "env" not in inspect.signature(fn).parameters:
        return None
    return fn


def validate(policy_fn, env, scenarios: list, name: str = "policy") -> tuple[dict, pd.DataFrame, dict | None, str]:
    """Returns (curve means, per-scenario table, evaluate() summary or None, evaluator name)."""
    fn = c_evaluate()
    if fn is not None:
        try:
            table, summary = fn(policy_fn, scenarios, env.cfg, env.action_mode, name, env=env)
        except NotImplementedError:
            pass
        else:
            means = {"val_return": float(summary["return"]), "val_unmet_kwh": float(summary["unmet_kwh"]),
                     "val_cost_eur": float(summary["cost_eur_day"]), "val_jain": float(summary["jain"])}
            return means, table, dict(summary), C_EVALUATE
    means, table = rollout_metrics(policy_fn, env, scenarios)
    return means, table, None, QUICK_ROLLOUT


def run_meta(cfg: dict) -> dict:
    """The identifying summary keys (Playbook 3.4) the harness knows and evaluate() does not."""
    from faircharge.rl.registry import MODULES

    algo = cfg["algo"]
    return {"method": cfg.get("algo_cfg", {}).get("method", algo), "algo": algo,
            "owner": MODULES.get(algo, (None, None))[1], "tag": cfg.get("tag"), "seed": cfg.get("seed")}


def random_policy(env, seed: int = 0):
    space = env.action_space
    space.seed(seed)
    return lambda obs, e: space.sample()


class EvalTracker:
    """Writes curves.csv, keeps the best checkpoint, and writes val_summary.json at the end."""

    def __init__(self, run_dir, env_fns, eval_every: int, meta: dict | None = None):
        self.run_dir, self.env_fns, self.eval_every = Path(run_dir), env_fns, int(eval_every)
        self.meta = dict(meta or {})
        self.val_env = env_fns.val_env()
        self.evaluator = None
        self.best = None
        self.last_step = None
        self.curves = self.run_dir / "curves.csv"
        self.start = time.time()
        with open(self.curves, "w", newline="") as f:
            csv.writer(f).writerow(CURVE_COLUMNS)

    def _validate(self, policy_fn, name):
        means, table, summary, evaluator = validate(policy_fn, self.val_env, self.env_fns.val_scenarios, name)
        if evaluator != self.evaluator:
            self.evaluator = evaluator
            print(f"[harness] validation evaluator: {evaluator}", flush=True)
        return means, table, summary, evaluator

    def evaluate(self, env_step: int, policy_fn, save_best, ep_return_mean=float("nan"), explore="") -> dict:
        means, _, _, _ = self._validate(policy_fn, self.meta.get("method", "policy"))
        with open(self.curves, "a", newline="") as f:
            csv.writer(f).writerow([env_step, ep_return_mean, means["val_return"], means["val_unmet_kwh"],
                                    means["val_cost_eur"], means["val_jain"], explore])
        self.last_step = env_step
        key = (means["val_return"], -means["val_unmet_kwh"])
        if self.best is None or key > self.best[0]:
            self.best = (key, env_step, means)
            save_best()
        print(f"[eval] step {env_step:>8,}  val_return {means['val_return']:9.3f}  "
              f"unmet {means['val_unmet_kwh']:7.2f} kWh  cost {means['val_cost_eur']:6.2f} EUR  "
              f"jain {means['val_jain']:.3f}  ({(time.time() - self.start) / 60:.1f} min)", flush=True)
        return means

    def finish(self, best_policy_fn, env_steps: int) -> dict:
        """Re-evaluates the best checkpoint and a random policy; writes val_summary.json and per-scenario table."""
        means, table, c_summary, evaluator = self._validate(best_policy_fn, self.meta.get("method", "policy"))
        rand, _, _, _ = self._validate(random_policy(self.val_env), "random")
        table.to_parquet(self.run_dir / "val_per_scenario.parquet")
        summary = {**(c_summary or {"split": self.env_fns.val_split}), **self.meta,
                   "n_scenarios": len(self.env_fns.val_scenarios), "env_steps": env_steps,
                   "wallclock_min": round((time.time() - self.start) / 60, 2),
                   **means, "evaluator": evaluator, "best_env_step": self.best[1] if self.best else None,
                   "random_val_return": rand["val_return"],
                   "beats_random": bool(means["val_return"] > rand["val_return"])}
        (self.run_dir / "val_summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
        print(f"[done] best val_return {means['val_return']:.3f} vs random meta/priority action "
              f"{rand['val_return']:.3f} -> {'beats random' if summary['beats_random'] else 'does NOT beat random'}",
              flush=True)
        return summary


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def make_sb3_callback():
    from stable_baselines3.common.callbacks import BaseCallback

    from faircharge.rl.common import frozen_norm_from_vecnormalize, load_frozen_norm, save_vecnormalize

    class SB3EvalCallback(BaseCallback):
        def __init__(self, env_fns, run_dir, eval_every: int, meta: dict | None = None):
            super().__init__()
            self.tracker = EvalTracker(run_dir, env_fns, eval_every, meta)
            self.run_dir = Path(run_dir)
            self.next_eval = int(eval_every)

        def _policy(self, norm):
            def policy(obs, env=None):
                x = norm(obs) if norm else np.asarray(obs, dtype=np.float32)
                action, _ = self.model.predict(x, deterministic=True)
                return int(action) if np.ndim(action) == 0 else action
            return policy

        def _save(self):
            self.model.save(str(self.run_dir / "best_model.zip"))
            save_vecnormalize(self.model.get_env(), self.run_dir / "vecnormalize.pkl")

        def _eval_now(self):
            norm = frozen_norm_from_vecnormalize(self.model.get_env())
            buf = getattr(self.model, "ep_info_buffer", None) or []
            ep_mean = float(np.mean([e["r"] for e in buf])) if len(buf) else float("nan")
            explore = getattr(self.model, "exploration_rate", "")
            self.tracker.evaluate(self.num_timesteps, self._policy(norm), self._save, ep_mean, explore)

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self._eval_now()
                self.next_eval += self.tracker.eval_every
            return True

        def final_eval(self):
            if self.tracker.last_step != self.num_timesteps:
                self._eval_now()
            from faircharge.rl.registry import load_policy
            self.tracker.finish(load_policy(self.run_dir), self.num_timesteps)

    return SB3EvalCallback


def __getattr__(name):
    if name == "SB3EvalCallback":          # lazy, so pure-PyTorch algorithms do not need SB3 imported
        return make_sb3_callback()
    raise AttributeError(name)


class EpisodeReturns:
    """Running mean of the last n training episode returns (for curves.csv ep_return_mean)."""

    def __init__(self, n: int = 20):
        self.buf, self.current = deque(maxlen=n), 0.0

    def add(self, reward: float, done: bool):
        self.current += reward
        if done:
            self.buf.append(self.current)
            self.current = 0.0

    def mean(self) -> float:
        return float(np.mean(self.buf)) if self.buf else float("nan")
