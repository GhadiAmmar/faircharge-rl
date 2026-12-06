"""D5 analyses from the frozen validation release and saved official artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from compare import SCENARIO_KEY, collect, main_rows
from faircharge.eval import plot_style
from faircharge.rl import bc, train
from faircharge.utils import io


ROOT = io.REPO_ROOT
D3 = "a316faaf03e73d2a13a4f85d6429a11e5eedda33"
B2 = "0a7f33c7c6dbdea7f6f91d48768eda9b4bc70cb5"
A5 = "bc3f3659d0af446bd3178abb14eb52abef2b2276"
B3 = "9dca214b9ff51ba21d06abcee5a49e245bbd7cbb"
D4 = "5572b1fa8c1322cd7945fb7eb55f26acc12f8f65"
D4_RESULTS = ROOT.parent / "faircharge-d4" / "results"
C4 = "6ef09c9668a86dcd639756ca875ecde2fbf5a2fa"
C5 = "e662243895f13b2414c2c4794a84f509a730c2c9"
MAIN_RUNS = {
    "bc": D3, "masked_ppo": D4, "d3qn": A5, "qrdqn": A5, "ppo": B3,
    "sac": C5, "td3": C4,
}
C5_RULES = "32ac2af7119e2f9471dc9dd0a975f1ca45aaac98"
RULES = ("afap", "rr", "edf", "llf", "price_llf")
AB4_SUMMARY = "results/tables/ab4_matched_summary.csv"
UNAVAILABLE = {
    "percar_ppo": "B4 has no published main validation runs",
    "pref_sac": "Published 520k of 600k runs remain provisional pending C's confirmation",
}
META = ROOT / "results/val/d5"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
METRICS = ["cost_eur_day", "unmet_kwh", "jain"]


def git_blob(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(name, data):
    (META / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_plot(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=180)
    plt.close(fig)


def pinned_file(ref, name):
    data = (ROOT / name).read_bytes()
    if not name.endswith((".parquet", ".npz")):
        data = data.replace(b"\r\n", b"\n")
    if digest(data) != digest(git_blob(ref, name)):
        raise ValueError(f"Input differs from {ref}: {name}")
    return data


def manifest():
    data = pinned_file(B2, "data/scenarios_val.json")
    obj = json.loads(data)
    cases = pd.DataFrame(obj["scenarios"])[SCENARIO_KEY]
    if len(cases) != 450 or cases.duplicated().any() or obj["q"] != 0.516109375:
        raise ValueError("Expected exactly 450 fixed validation cases at calibrated thin_q")
    return obj["scenarios"], pd.MultiIndex.from_frame(cases.astype(str)), digest(data)


def align(table, expected, source):
    keys = pd.MultiIndex.from_frame(table[SCENARIO_KEY].astype(str))
    if len(keys) != len(expected) or not keys.is_unique or set(keys) != set(expected):
        raise ValueError(f"Validation cases differ from scenarios-v1: {source}")
    return table.set_axis(keys).reindex(expected)


def bc_curve(seed):
    if seed != 0:
        raise ValueError("The saved BC comparison points use seed 0")
    scenarios, cases, manifest_hash = manifest()
    runs = {
        25: ROOT / "results/runs/bc/data_size_25/seed0",
        50: ROOT / "results/runs/bc/tune_2/seed0",
        100: ROOT / "results/runs/bc/main/seed0",
    }
    full = read_json(runs[100] / "bc_fit.json")
    half = read_json(runs[50] / "bc_fit.json")
    holdback = set(full["holdback_days"])
    full_days, half_days = set(full["fitting_days"]), set(half["fitting_days"])
    if len(full_days) != 120 or len(half_days) != 60 or len(holdback) != 30:
        raise ValueError("Unexpected saved fitting or holdback size")
    if not half_days < full_days or full_days & holdback or set(half["holdback_days"]) != holdback:
        raise ValueError("Saved BC fitting and holdback days do not match the required split")
    quarter_days = set(np.random.default_rng(seed).choice(sorted(half_days), 30, replace=False).tolist())
    tuned = io.load_yaml(ROOT / "configs/algos/bc_tuned.yaml")
    for fraction in (50, 100):
        saved = io.load_yaml(runs[fraction] / "config.yaml")
        if saved["seed"] != seed or saved["algo_cfg"] != {**tuned, "data_fraction": fraction / 100}:
            raise ValueError(f"Saved BC point {fraction}% differs from the experiment protocol")
        align(pd.read_parquet(runs[fraction] / "val_per_scenario.parquet"), cases, str(runs[fraction]))

    input_hashes = {}
    for file in ("data/sessions.parquet", "data/prices.parquet", "configs/data.yaml"):
        input_hashes[file] = digest(pinned_file(B2, file))
    archive = "data/expert/oracle_train.npz"
    input_hashes[archive] = digest(pinned_file(D3, archive))
    quarter_config = {**tuned, "data_fraction": 0.25}
    quarter_path = "configs/algos/bc_data_size_25.yaml"
    path = ROOT / quarter_path
    if path.exists() and io.load_yaml(path) != quarter_config:
        raise ValueError(f"Configuration differs: {path}")
    io.save_yaml(quarter_config, path)

    if not runs[25].exists():
        filters = [("split", "in", ["train", "val"])]
        sessions = pd.read_parquet(ROOT / "data/sessions.parquet", filters=filters)
        prices = pd.read_parquet(ROOT / "data/prices.parquet", filters=filters)
        if set(sessions["split"]) != {"train", "val"} or set(prices["split"]) != {"train", "val"}:
            raise ValueError("BC requires only training and validation rows")
        original_fit = bc._fit_model
        original_split = bc._split_expert_days

        def nested_fit(arrays, config, seed):
            days = arrays["day_idx"]
            fit, hold = original_split(days)
            if set(days[fit]) != full_days or set(days[hold]) != holdback:
                raise ValueError("Expert archive split differs from the saved D3 split")
            # Supply the explicitly selected whole-day subset. All other fit settings are unchanged.
            with patch.object(bc, "_split_expert_days", return_value=(np.isin(days, list(quarter_days)), hold)):
                return original_fit(arrays, {**config, "data_fraction": 1.0}, seed)

        args = ["--algo", "bc", "--tag", "data_size_25", "--seed", str(seed),
                "--config", quarter_path, "--steps", "0", "--data", "real"]
        with (patch.object(bc, "_fit_model", nested_fit),
              patch.object(train.io, "load_data", return_value=(sessions, prices, "real")),
              patch.object(train, "_val_scenarios", return_value=(scenarios, "data/scenarios_val.json"))):
            train.main(args)
    command = f"python -B scripts/run_d5_validation.py bc-curve --seed {seed}"
    quarter_run_cfg = io.load_yaml(runs[25] / "config.yaml")
    if quarter_run_cfg["status"] != "done" or quarter_run_cfg["algo_cfg"] != quarter_config:
        raise ValueError("Existing 25% run is incomplete or differs from the required protocol")
    if quarter_run_cfg["command"] != command:
        quarter_run_cfg["command"] = command
        io.save_yaml(quarter_run_cfg, runs[25] / "config.yaml")

    rows = []
    for fraction, run in runs.items():
        fit = read_json(run / "bc_fit.json")
        summary = read_json(run / "val_summary.json")
        expected_days = {25: quarter_days, 50: half_days, 100: full_days}[fraction]
        scores = align(pd.read_parquet(run / "val_per_scenario.parquet"), cases, str(run))
        if (set(fit["fitting_days"]) != expected_days or set(fit["holdback_days"]) != holdback
                or summary["expert_labels"] != len(expected_days) * 96 or summary["env_steps"] != 0
                or not np.isclose(scores["return"].mean(), summary["return"])):
            raise ValueError(f"BC role, budget or validation result mismatch: {run}")
        rows.append({"fit_percent": fraction, "seed": seed, "fitting_days": len(expected_days),
                     "holdback_days": len(holdback), "expert_labels": summary["expert_labels"],
                     "validation_return": summary["return"], "holdback_mse": fit["holdback"]["mse"],
                     "wallclock_seconds": summary["wallclock_min"] * 60,
                     "training_env_steps": 0, "validation_env_steps": summary["validation_env_steps"],
                     "run": run.relative_to(ROOT).as_posix()})
    points = pd.DataFrame(rows)
    points.to_csv(TABLES / "d5_bc_data_size.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.3, 3.6), layout="constrained")
    ax.plot(points.fit_percent, points.validation_return, marker="o", **plot_style.style("bc"))
    ax.set(xlabel="Share of fitting days (%)", ylabel="Mean validation return",
           title="BC data-size curve, seed 0", xticks=points.fit_percent)
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, "d5_bc_data_size")
    record("bc_data_size", {"d3_commit": D3, "scenario_release": B2, "manifest_sha256": manifest_hash,
                            "input_sha256": input_hashes, "seed": seed, "nested_days": {
                                "25": sorted(quarter_days), "50": sorted(half_days), "100": sorted(full_days)},
                            "holdback_days": sorted(holdback), "command": command, "points": rows})


def mask_hourly(path):
    data = pd.read_csv(path)
    order = ("training", "selected_checkpoint_validation")
    if set(data.phase) != set(order) or data.duplicated(["phase", "hour"]).any():
        raise ValueError("Invalid Masked PPO telemetry phases or duplicate bins")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.4, 5.4), layout="constrained")
    totals = {}
    for index, (phase, ax) in enumerate(zip(order, axes)):
        daily = data[data.phase == phase].sort_values("hour")
        if daily.hour.tolist() != list(range(24)) or not (daily.decisions > 0).all():
            raise ValueError(f"Missing Masked PPO hourly bins: {phase}")
        counts = daily[["decisions", "restricted", "pause_only", "critical_llf_only"]]
        if (counts < 0).any().any() or not (daily.pause_only + daily.critical_llf_only <= daily.restricted).all():
            raise ValueError(f"Invalid Masked PPO telemetry counts: {phase}")
        restricted = 100 * daily.restricted / daily.decisions
        if not np.allclose(restricted, daily.restricted_pct) or (restricted > 100).any():
            raise ValueError(f"Invalid mask frequency: {phase}")
        ax.plot(daily.hour, restricted, **plot_style.style("masked_ppo"), label="Any restriction")
        ax.plot(daily.hour, 100 * daily.pause_only / daily.decisions, "--", color="#595959", label="Pause only")
        ax.plot(daily.hour, 100 * daily.critical_llf_only / daily.decisions, ":", color="#292929",
                label="Critical LLF only")
        ax.set(title=("Training" if index == 0 else "Selected-checkpoint validation"),
               ylabel="Decisions (%)", ylim=(0, 104))
        ax.grid(axis="y", alpha=0.25)
        totals[phase] = {k: int(v) for k, v in counts.sum().items()}
    if [totals[p]["decisions"] for p in order] != [1_500_160, 216_000]:
        raise ValueError("Telemetry does not cover exactly the five official main seeds")
    axes[0].legend(loc="lower center", ncols=3, fontsize=8)
    axes[-1].set(xlabel="Hour of day", xticks=range(0, 24, 2))
    fig.suptitle("Masked PPO action-mask frequency, main seeds 0–4")
    save_plot(fig, "d5_mask_by_hour")
    data.to_csv(TABLES / "d5_mask_by_hour.csv", index=False)
    record("mask_by_hour", {"source": str(path), "sha256": digest(path.read_bytes()),
                            "seeds": list(range(5)), "counts": totals,
                            "scope": "Main seeds only. Tuning seed tune_0 has no telemetry."})


def gap_inputs(staging):
    sources = {}

    def add(path, content, source):
        target = staging / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        sources[path] = {"source": source, "sha256": digest(content)}

    for commit, methods in ((D3, ("oracle", "mpc")), (C5_RULES, RULES)):
        for method in methods:
            for ext in (".json", "_per_scenario.parquet"):
                path = f"val/{method}{ext}"
                add(path, git_blob(commit, f"results/{path}"), f"{commit}:results/{path}")
    for method, commit in MAIN_RUNS.items():
        for seed in range(5):
            folder = f"runs/{method}/main/seed{seed}"
            for name in ("config.yaml", "val_summary.json", "val_per_scenario.parquet"):
                path = f"{folder}/{name}"
                add(path, git_blob(commit, f"results/{path}"), f"{commit}:results/{path}")
    return sources


def oracle_gap():
    _, cases, manifest_hash = manifest()
    deterministic_methods = ("oracle", "mpc", *RULES)
    with TemporaryDirectory(prefix="faircharge-d5-") as directory:
        staging = Path(directory)
        sources = gap_inputs(staging)
        collected = collect(staging, "val")
        rows = main_rows(collected)
        expected_runs = {(method, 0) for method in deterministic_methods}
        expected_runs.update((method, seed) for method in MAIN_RUNS for seed in range(5))
        run_keys = set(rows[["key", "seed"]].itertuples(index=False, name=None))
        if run_keys != expected_runs or len(rows) != len(expected_runs) or collected.attrs["skipped"]:
            raise ValueError(f"Missing, duplicated or rejected validation runs: {collected.attrs['skipped']}")
        ppo_config = yaml.safe_load(git_blob(B3, "configs/algos/ppo_tune/tune_3.yaml"))
        frames = {}
        for row in rows.to_dict("records"):
            method, seed, path = row["key"], row["seed"], Path(row["_table"])
            table = pd.read_parquet(path)
            if method in RULES and (row["data_source"], row["split"], row["tag"]) != ("real", "val", "rules"):
                raise ValueError(f"Expected official rule validation: {method}")
            if method not in deterministic_methods:
                config = io.load_yaml(path.with_name("config.yaml"))
                env = config["env_cfg"]
                if (config["data_source"] != "real" or config["status"] != "done"
                        or config["tag"] != "main" or config["seed"] != seed
                        or (env["w_c"], env["w_u"], env["w_f"], env["thin_q"])
                        != (1.0, 6.0, 0.5, 0.516109375)):
                    raise ValueError(f"Default-weight validation protocol mismatch: {method} seed {seed}")
                if method == "ppo" and (config["algo_cfg"] != ppo_config
                                        or config["steps"] != 300_000 or row["env_steps"] != 301_056):
                    raise ValueError(f"PPO configuration or step accounting differs: seed {seed}")
                if method in ("sac", "td3") and (
                    config["action_mode"], config["steps"], row["env_steps"]
                ) != ("priority", 300_000, 300_000):
                    raise ValueError(f"Expected a 300k priority-mode main run: {method} seed {seed}")
            data = align(table, cases, f"{method}/{seed}")[METRICS]
            if not np.isfinite(data.to_numpy()).all():
                raise ValueError(f"Nonfinite metric: {method}/{seed}")
            np.testing.assert_allclose(data.mean().to_numpy(), [row[name] for name in METRICS],
                                       atol=1e-9, rtol=1e-9, err_msg=f"{method}/{seed} metrics")
            frames[method, seed] = data

    ref = frames["oracle", 0]
    paired = []
    for (method, seed), data in sorted(frames.items()):
        delta = pd.DataFrame({"cost_gap_eur_day": data.cost_eur_day - ref.cost_eur_day,
                              "unmet_gap_kwh_day": data.unmet_kwh - ref.unmet_kwh,
                              "jain_shortfall": ref.jain - data.jain}, index=cases).reset_index()
        delta.insert(0, "seed", seed if method not in deterministic_methods else None)
        delta.insert(0, "method", method)
        paired.append(delta)
    paired = pd.concat(paired, ignore_index=True)
    if len(paired) != len(cases) * len(expected_runs):
        raise ValueError("Unexpected number of paired validation rows")
    gaps = ["cost_gap_eur_day", "unmet_gap_kwh_day", "jain_shortfall"]
    per_seed = paired.groupby(["method", "seed"], dropna=False)[gaps].mean().reset_index()
    summary = per_seed.groupby("method")[gaps].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_runs"] = per_seed.groupby("method").size()
    paired.to_parquet(META / "oracle_gap_per_scenario.parquet", index=False)
    per_seed.to_csv(TABLES / "d5_oracle_gap_per_seed.csv", index=False)
    summary.to_csv(TABLES / "d5_oracle_gap_summary.csv")
    unavailable = sorted(set(plot_style.LABELS) - set(paired.method))
    record("oracle_gap", {"scenario_release": B2, "manifest_sha256": manifest_hash,
                          "scenarios_per_run": len(cases), "official_rows": len(paired),
                          "official_runs": len(per_seed),
                          "main_seeds": {method: list(range(5)) for method in MAIN_RUNS},
                          "rule_methods": list(RULES),
                          "missing_methods": {m: UNAVAILABLE[m] for m in unavailable},
                          "availability_audit_refs": {
                              "main": C5_RULES,
                              "b4_percar_ppo": "b25e2018e7d910d815b688cd162a120970d5a020",
                              "c4_td3": C4, "c5_validation_pareto": C5},
                          "provisional_methods": {"pref_sac": {
                              "commit": C5_RULES, "actual_steps": 520_000, "planned_steps": 600_000,
                              "seeds": [0, 1, 2],
                              "status": "Excluded pending Member C's confirmation"}},
                          "matched_ab4_reference": {
                              "commit": D4, "path": AB4_SUMMARY,
                              "sha256": digest(git_blob(D4, AB4_SUMMARY))},
                          "oracle_return_audit": "results/val/d5/oracle_reward_decomposition.json",
                          "mpc_audit": "docs/d5-verification.md#mpc-audit",
                          "excluded": ["tuning runs", "oracle weight grid", "ablation runs"],
                          "gap_definition": {"cost": "method minus oracle", "unmet": "method minus oracle",
                                             "jain": "oracle minus method"},
                          "sources": sources})
    print(summary.round(4).to_string())
    print("Pending method artifacts:", ", ".join(unavailable))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    curve = commands.add_parser("bc-curve")
    curve.add_argument("--seed", type=int, default=0)
    mask = commands.add_parser("mask-hourly")
    mask.add_argument("--input", type=Path, default=D4_RESULTS / "tables/masked_ppo_mask_by_hour.csv")
    gap = commands.add_parser("oracle-gap")
    gap.add_argument("--split", choices=["val"], default="val")
    args = parser.parse_args()
    for folder in (META, TABLES, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    if args.command == "bc-curve":
        bc_curve(args.seed)
    elif args.command == "mask-hourly":
        mask_hourly(args.input)
    else:
        oracle_gap()


if __name__ == "__main__":
    main()
