"""Run the official D6 stress jobs through the shared runner, without fallback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

import stress_test as runner
from faircharge.env.ev_env import EVChargeEnv, _key
from faircharge.eval import methods
from faircharge.eval.stress import STRESS_NAMES, apply_stress
from faircharge.utils import io
from oracle_gap_common import scenario_key_digest, scenario_keys


ROOT = io.REPO_ROOT
RESULTS = ROOT / "results"
FREEZE = RESULTS / "frozen_for_test.yaml"
OUTPUT = RESULTS / "d6" / "stress"
RELEASE = "5e36774a8a0eb9b4b1a7de260b8c9a371f4c9786"
CODE_COMMIT = "9a828844838b6efda86a67d56dc7de6f5a63599a"
MODES = {"bc": "priority", "masked_ppo": "meta"}
SEEDS = list(range(5))
SEED = 0
TOL = 1e-6
WEIGHTS = (1.0, 6.0, 0.5)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix in {".json", ".py", ".yaml", ".csv", ".md"}:
        data = data.replace(b"\r\n", b"\n")
    return hash_bytes(data)


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def pinned(path, ref=RELEASE):
    path = Path(path)
    rel = path.relative_to(ROOT).as_posix()
    blob = subprocess.check_output(["git", "show", f"{ref}:{rel}"], cwd=ROOT)
    sha = file_hash(path)
    check(sha == hash_bytes(blob), f"Pinned file differs: {rel}")
    return sha


def fixed_scenarios(split, sessions, prices, allow_test=False, *, manifest_sha, key_sha):
    check(split == "test" and allow_test, "The approved stress protocol requires the authorized test split")
    check(file_hash(ROOT / "data/scenarios_test.json") == manifest_sha, "C6 scenario manifest changed")
    cases = io.load_scenarios("test", allow_test=True)
    check(cases is not None and len(cases) == 460, "Expected the 460 fixed C6 scenarios")
    keys = scenario_keys(pd.DataFrame(cases))
    check(keys.is_unique and scenario_key_digest(keys) == key_sha, "C6 scenario keys differ")
    for data, column, case_key in ((sessions, "day", "day"), (prices, "price_day", "price_day")):
        wanted = {_key(case[case_key]) for case in cases}
        test_days = set(data.loc[data["split"] == "test", column].map(_key))
        other_days = set(data.loc[data["split"] != "test", column].map(_key))
        check(wanted <= test_days and not wanted & other_days, f"Incorrect C6 split membership: {column}")
    return cases, "data/scenarios_test.json"


def frame_hash(frame):
    words = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="<u8")
    return hash_bytes(words.tobytes())


def verify_transforms(sessions, prices, cfg, settings):
    checks = {}
    for name in STRESS_NAMES:
        s, p, c = apply_stress(name, sessions, prices, cfg, seed=SEED, params=settings, split="test")
        s2, p2, c2 = apply_stress(name, sessions, prices, cfg, seed=SEED, params=settings, split="test")
        pd.testing.assert_frame_equal(s, s2)
        pd.testing.assert_frame_equal(p, p2)
        check(c == c2, f"Non-reproducible config for {name}")
        delta = {k: value for k, value in asdict(c).items() if asdict(cfg)[k] != value}
        check(delta == ({"p_max_kw": 35.0} if name == "limit_35kw" else {}), f"Unexpected config for {name}")
        if name == "arrivals_x1.5":
            pd.testing.assert_frame_equal(s.iloc[:len(sessions)], sessions.reset_index(drop=True), check_dtype=False)
            counts = sessions.groupby("day").size()
            expected = (counts * 0.5).round().astype(int)
            observed = s.iloc[len(sessions):].groupby("day").size().reindex(counts.index, fill_value=0)
            check(observed.equals(expected) and s["session_id"].is_unique, "Unexpected arrival duplication")
            original = sessions.assign(session_id=sessions["session_id"].astype(str) + "_x").set_index("session_id")
            extra = s.iloc[len(sessions):].set_index("session_id")
            pd.testing.assert_frame_equal(extra, original.loc[extra.index], check_dtype=False)
        elif name in {"perfect_departures", "noisy_departures"}:
            pd.testing.assert_frame_equal(s.drop(columns="est_dep_step"), sessions.drop(columns="est_dep_step"))
            estimate = s["est_dep_step"].to_numpy()
            true = s["dep_step"].to_numpy()
            if name == "perfect_departures":
                check(np.array_equal(estimate, true), "Perfect departure estimates do not equal true departures")
            else:
                check(np.all(np.abs(estimate - true) <= settings["departure_noise_steps"])
                      and np.all(estimate >= s["arr_step"].to_numpy() + 1)
                      and np.all(estimate <= cfg.steps_per_day), "Noisy departure estimates exceed their limits")
        else:
            pd.testing.assert_frame_equal(s, sessions)
        if name == "price_spikes":
            col = "eur_per_kwh"
            pd.testing.assert_frame_equal(p.drop(columns=col), prices.drop(columns=col))
            test_rows = prices["split"] == "test"
            pd.testing.assert_series_equal(p.loc[~test_rows, col], prices.loc[~test_rows, col])
            old, new = prices.loc[test_rows, col].to_numpy(), p.loc[test_rows, col].to_numpy()
            spec = settings["price_spike"]
            check((np.isclose(new, old * spec["factor"]) | (new == old)).all(), "Unexpected price multiplier")
            changed = test_rows & p[col].ne(prices[col])
            steps = p.loc[changed, "step"]
            check(len(steps) > 0 and steps.between(spec["earliest_step"], spec["latest_step"] - 1).all()
                  and p.loc[changed].groupby("price_day").size().max() <= spec["n_spikes"] * spec["width_steps"],
                  "Price changes exceed the configured windows")
        else:
            pd.testing.assert_frame_equal(p, prices)
        checks[name] = {"sessions_fingerprint": frame_hash(s), "prices_fingerprint": frame_hash(p),
                        "configuration_changes": delta, "session_count": len(s)}
    return checks


def preflight():
    check(runner.STRESS_NAMES == STRESS_NAMES, "Stress runner roster differs")
    meta = json.loads((RESULTS / "test/test_run.json").read_bytes())
    check((meta["status"], meta["code_commit"], meta["n_jobs"], meta["n_scenarios"]) ==
          ("done", CODE_COMMIT, 85, 460) and not meta["failed"] and not meta["peak_above_limit"],
          "Official C6 release is incomplete")
    stage1 = json.loads((RESULTS / "d6/d6_oracle_gap_provenance.json").read_bytes())
    check(stage1["release"] == RELEASE and stage1["code_commit"] == CODE_COMMIT
          and stage1["scenarios_sha256"] == meta["scenarios_sha256"], "Stage 1 does not match the C6 release")
    load_cases = partial(fixed_scenarios, manifest_sha=meta["scenarios_sha256"], key_sha=stage1["scenario_key_sha256"])
    freeze = methods.load_frozen(FREEZE)
    check(freeze == meta["frozen_entries"], "Freeze differs from the executed C6 freeze")
    entries = {f["algo"]: f for f in freeze if f["owner"] == "D"}
    check(len([f for f in freeze if f["owner"] == "D"]) == 2 and entries.keys() == MODES.keys(),
          "Unexpected D freeze roster")
    sess, prices, source = io.load_data("real")
    check(source == "real", "Synthetic data are forbidden")
    cases, _ = load_cases("test", sess, prices, allow_test=True)
    check(runner.scenarios_for("test", sess, prices, allow_test=True) == (cases, "data/scenarios_test.json"),
          "Shared scenario selection would fall back")
    names = ["data/scenarios_test.json", "data/sessions.parquet", "data/prices.parquet",
             "results/frozen_for_test.yaml", "configs/eval.yaml", "scripts/stress_test.py",
             "src/faircharge/eval/stress.py", "src/faircharge/eval/evaluate.py", "src/faircharge/eval/metrics.py",
             "src/faircharge/env/ev_env.py", "src/faircharge/env/allocator.py", "src/faircharge/rl/bc.py",
             "src/faircharge/rl/masked_ppo.py"]
    hashes = {name: pinned(ROOT / name, CODE_COMMIT) for name in names}
    hashes["results/test/test_run.json"] = pinned(RESULTS / "test/test_run.json")
    settings = runner.eval_config()["stress"]
    check(settings == {"arrival_factor": 1.5, "station_limit_kw": 35.0, "departure_noise_steps": 4,
                       "price_spike": {"n_spikes": 2, "width_steps": 4, "factor": 3.0,
                                       "earliest_step": 24, "latest_step": 88}}, "Official stress settings changed")
    cfgs = []
    for algo, entry in entries.items():
        check((entry["action_mode"], entry["tag"], entry["seeds"]) == (MODES[algo], "main", SEEDS),
              "Unexpected frozen action mode, tag or seed list")
        for seed in SEEDS:
            run = methods.run_folder(entry, seed)
            cfg = methods.env_config_of_run(run)
            saved = methods.load_run_config(run)
            check((saved["algo"], saved["tag"], saved["seed"], saved["action_mode"], saved["status"]) ==
                  (algo, "main", seed, MODES[algo], "done"), "Unexpected checkpoint identity")
            check((cfg.w_c, cfg.w_u, cfg.w_f) == WEIGHTS and cfg.thin_q == 0.516109375
                  and (cfg.p_max_kw, cfg.rate_kw, cfg.steps_per_day, cfg.n_ports) == (50.0, 7.0, 96, 16),
                  "Unexpected frozen environment parameters")
            check(not (run / "vecnormalize.pkl").exists(), "Unexpected extra checkpoint normalizer")
            policy, mode = methods.load_entry_policy(entry, seed)
            check(callable(policy) and mode == MODES[algo], "Checkpoint failed to load")
            cfgs.append(cfg)
            for name in ("config.yaml", "best_model.zip"):
                path = run / name
                hashes[path.relative_to(ROOT).as_posix()] = pinned(path, CODE_COMMIT)
            for name in ("test_summary.json", "test_per_scenario.parquet"):
                path = run / name
                hashes[path.relative_to(ROOT).as_posix()] = pinned(path)
    evidence = {"release_commit": RELEASE, "evaluation_code_commit": CODE_COMMIT, "scenarios": len(cases),
                "scenario_manifest_sha256": meta["scenarios_sha256"], "scenario_key_sha256": stage1["scenario_key_sha256"],
                "settings": settings, "stress_seed": SEED, "source_sha256": hashes,
                "transforms": verify_transforms(sess, prices, cfgs[0], settings), "jobs_expected": 50}
    return evidence, load_cases, (sess, prices, source)


def shared_args(stress):
    return ["--split", "test", "--allow-test", "--data", "real", "--seed", str(SEED), "--owner", "D",
            "--algos", *MODES, "--frozen", str(FREEZE), "--stress", stress]


def run_condition(stress, load_cases, data):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs, stats = [], {}
    cap = 35.0 if stress == "limit_35kw" else 50.0

    class MeteredEnv(EVChargeEnv):
        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            check(cfg.p_max_kw == cap and cfg.rate_kw == 7.0, "Unexpected live power caps")
            stats.update(steps=0, peak_station_kw=0.0, peak_port_kw=0.0, minimum_kw=0.0)

        def step(self, action):
            result = super().step(action)
            power = result[-1]["power_kw"]
            low, high, total = float(power.min()), float(power.max()), float(power.sum())
            check(power.shape == (16,) and np.isfinite(power).all() and low >= -TOL
                  and high <= 7.0 + TOL and total <= cap + TOL, "Physical limit violated")
            stats["steps"] += 1
            stats["minimum_kw"] = min(stats["minimum_kw"], low)
            stats["peak_port_kw"] = max(stats["peak_port_kw"], high)
            stats["peak_station_kw"] = max(stats["peak_station_kw"], total)
            return result

    write = runner.write_result

    def record(out_dir, stem, table, summary):
        check(len(table) == 460 and stats["steps"] == 460 * 96, "Incomplete stress job")
        check(out_dir == RESULTS / "test" / "stress" / stress, "Unexpected stress output path")
        check(not (out_dir / f"{stem}.json").exists() and not (out_dir / f"{stem}_per_scenario.parquet").exists(),
              "Refusing to overwrite a stress job")
        check(abs(summary["peak_kw"] - stats["peak_station_kw"]) <= TOL, "Peak telemetry differs from summary")
        write(out_dir, stem, table, summary)
        jobs.append({"stem": stem, **stats})

    def real_only(source):
        check(source == "real", "The shared runner requested non-real data")
        return data

    start = time.perf_counter()
    with (threadpool_limits(limits=1), patch.object(runner, "scenarios_for", load_cases),
          patch.object(runner, "EVChargeEnv", MeteredEnv), patch.object(runner, "write_result", record),
          patch.object(runner.io, "load_data", real_only)):
        runner.main(shared_args(stress))
    check({j["stem"] for j in jobs} == {f"{m}_main_seed{s}" for m in MODES for s in SEEDS}
          and len(jobs) == 10, "Stress roster did not complete")
    return {"stress": stress, "seconds": time.perf_counter() - start, "station_limit_kw": cap, "jobs": jobs,
            "arguments": shared_args(stress)}


def worker(stress):
    _, load_cases, data = preflight()
    return run_condition(stress, load_cases, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the five official conditions after preflight")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    check(not OUTPUT.exists() and not any((RESULTS / "test/stress" / s).exists() for s in STRESS_NAMES),
          "Refusing to run over existing stress output")
    start = time.perf_counter()
    evidence, _, _ = preflight()
    print(f"Preflight passed: {evidence['scenarios']} official cases × {evidence['jobs_expected']} jobs.", flush=True)
    if not args.run:
        return
    with ProcessPoolExecutor(max_workers=len(STRESS_NAMES)) as pool:
        runs = list(pool.map(worker, STRESS_NAMES))
    evidence.update({"status": "done", "jobs_completed": sum(len(r["jobs"]) for r in runs),
                     "wallclock_seconds": time.perf_counter() - start, "workers": len(STRESS_NAMES),
                     "threads_per_worker": 1, "runs": runs, "platform": platform.platform(),
                     "python": platform.python_version(), "packages": {p: version(p) for p in
                         ("numpy", "pandas", "torch", "stable-baselines3", "sb3-contrib", "scikit-learn")},
                     "launcher_sha256": file_hash(Path(__file__))})
    json_write(OUTPUT / "d6_stress_run.json", evidence)
    print(f"Completed {evidence['jobs_completed']} jobs in {evidence['wallclock_seconds']:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
