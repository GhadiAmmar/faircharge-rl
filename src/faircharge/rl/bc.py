"""Behaviour cloning from the LP oracle (scikit-learn MLP, priority action). Split by day.

Owner: D (task D3). Contracts: Team Playbook v2.1, Section 3.
"""
import csv
import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

from faircharge.baselines.oracle_expert import _load_expert_archive, _split_expert_days
from faircharge.env.obs import N_SLOTS, SLOT_DIM
from faircharge.eval.evaluate import evaluate
from faircharge.rl.callbacks import C_EVALUATE, CURVE_COLUMNS, run_meta
from faircharge.rl.registry import register_loader, register_trainer
from faircharge.utils.io import REPO_ROOT

_EXPERT_ARCHIVE = REPO_ROOT / "data" / "expert" / "oracle_train.npz"
_CHECKPOINT = "best_model.zip"
_MODEL_ENTRY = "model.pkl"


def _predict(model, observations):
    return np.clip(model.predict(observations), 0.0, 1.0).astype(np.float32, copy=False)


def _error_summary(model, observations, labels):
    errors = np.square(_predict(model, observations) - labels).mean(axis=1, dtype=np.float64)
    occupied = np.any(observations[:, :N_SLOTS * SLOT_DIM:SLOT_DIM] > 0, axis=1)
    return {
        "rows": len(errors),
        "empty_steps": int((~occupied).sum()),
        "occupied_steps": int(occupied.sum()),
        "mse": float(errors.mean()),
        "empty_mse": float(errors[~occupied].mean()) if (~occupied).any() else None,
        "occupied_mse": float(errors[occupied].mean()) if occupied.any() else None,
    }


def _fit_model(arrays, config, seed):
    obs, labels, days = (arrays[key] for key in ("obs", "action", "day_idx"))
    fit, holdback = _split_expert_days(days)
    fitting_days = np.unique(days[fit])
    fraction = float(config["data_fraction"])
    if not 0.0 < fraction <= 1.0:
        raise ValueError("BC data_fraction must be in (0, 1]")
    if fraction < 1.0:
        count = max(1, int(fitting_days.size * fraction))
        fitting_days = np.sort(np.random.default_rng(seed).choice(fitting_days, count, replace=False))
        fit = np.isin(days, fitting_days)

    max_iter = int(config["max_iter"])
    patience = int(config["n_iter_no_change"])
    if max_iter < 1 or patience < 1:
        raise ValueError("BC max_iter and n_iter_no_change must be positive")
    fitting_obs, fitting_labels = obs[fit], labels[fit]
    holdback_obs, holdback_labels = obs[holdback], labels[holdback]
    model = MLPRegressor(
        hidden_layer_sizes=tuple(config["hidden_layer_sizes"]),
        learning_rate_init=float(config["learning_rate_init"]),
        alpha=float(config.get("alpha", 1e-4)),
        batch_size=int(config["batch_size"]),
        max_iter=max_iter,
        early_stopping=False,
        n_iter_no_change=patience,
        random_state=np.random.RandomState(seed),
    )

    best_model = None
    best_epoch = 0
    best_mse = float("inf")
    holdback_curve = []
    for epoch in range(1, max_iter + 1):
        model.partial_fit(fitting_obs, fitting_labels)
        mse = float(np.square(_predict(model, holdback_obs) - holdback_labels).mean(dtype=np.float64))
        if not np.isfinite(mse):
            raise ValueError(f"BC holdback error is nonfinite at epoch {epoch}")
        holdback_curve.append(mse)
        if mse < best_mse:
            best_model = deepcopy(model)
            best_epoch, best_mse = epoch, mse
        if config["early_stopping"] and epoch - best_epoch >= patience:
            break

    diagnostics = {
        "fitting_days": fitting_days.tolist(),
        "holdback_days": np.unique(days[holdback]).tolist(),
        "epochs": len(holdback_curve),
        "best_epoch": best_epoch,
        "holdback_mse_by_epoch": holdback_curve,
        "fitting": _error_summary(best_model, fitting_obs, fitting_labels),
        "holdback": _error_summary(best_model, holdback_obs, holdback_labels),
    }
    return best_model, diagnostics


def _save_checkpoint(model, path):
    buffer = BytesIO()
    joblib.dump(model, buffer)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(_MODEL_ENTRY, buffer.getvalue())


@register_loader("bc")
def load(run_dir):
    """Load the selected BC model as a deterministic priority PolicyFn."""
    with ZipFile(Path(run_dir) / _CHECKPOINT) as archive:
        model = joblib.load(BytesIO(archive.read(_MODEL_ENTRY)))

    def policy(obs, env):
        features = np.asarray(obs, dtype=np.float32)
        return _predict(model, features[None])[0]

    return policy


@register_trainer("bc")
def train(cfg, env_fns, run_dir):
    """Fit on oracle labels and evaluate the reloaded checkpoint on shared validation days."""
    if env_fns.action_mode != "priority" or env_fns.val_split != "val":
        raise ValueError("BC requires a priority-mode factory with the validation split")
    run_dir = Path(run_dir)
    start = perf_counter()
    arrays = _load_expert_archive(_EXPERT_ARCHIVE)
    fit_start = perf_counter()
    model, diagnostics = _fit_model(arrays, cfg["algo_cfg"], cfg["seed"])
    fit_seconds = perf_counter() - fit_start
    _save_checkpoint(model, run_dir / _CHECKPOINT)
    policy = load(run_dir)

    decision_seconds = 0.0
    decisions = 0

    def timed_policy(obs, env):
        nonlocal decision_seconds, decisions
        tick = perf_counter()
        action = policy(obs, env)
        decision_seconds += perf_counter() - tick
        decisions += 1
        return action

    env = env_fns.val_env()
    meta = run_meta(cfg)
    table, summary = evaluate(timed_policy, env_fns.val_scenarios, env.cfg, "priority", meta["method"], env=env)
    summary.update(meta, split="val", evaluator=C_EVALUATE, env_steps=0,
                   expert_labels=diagnostics["fitting"]["rows"], wallclock_min=(perf_counter() - start) / 60,
                   fit_seconds=fit_seconds, decision_seconds_per_step=decision_seconds / decisions,
                   validation_env_steps=decisions, expert_holdback_labels=diagnostics["holdback"]["rows"],
                   holdback_mse=diagnostics["holdback"]["mse"], best_epoch=diagnostics["best_epoch"])
    table.to_parquet(run_dir / "val_per_scenario.parquet", index=False)
    (run_dir / "val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "bc_fit.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    with (run_dir / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerow({"env_step": 0, "val_return": summary["return"], "val_unmet_kwh": summary["unmet_kwh"],
                         "val_cost_eur": summary["cost_eur_day"], "val_jain": summary["jain"]})
    return summary
