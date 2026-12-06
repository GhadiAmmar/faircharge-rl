"""Measure decision latency on the fixed B2 validation cases only."""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns


APPROVED_MAIN = "b4688bc193b59e1d0fd318b1a6b01808049ab466"
TIMING_BOUNDARIES = {
    "oracle": "One solve_oracle call per scenario, including LP construction and HiGHS solve",
    "mpc": "One mpc_policy call per step, including LP construction, solve and action mapping",
    "bc": "One registry-loaded policy call per step, including inference and action processing",
    "masked_ppo": "One registry-loaded policy call per step, including live mask and action processing",
}


def validation_inputs():
    import pandas as pd

    from run_d5_validation import manifest
    from faircharge.utils import io

    scenarios, _, manifest_sha = manifest()
    # Use split predicates for both files. No whole-file hashing or test split loader.
    sessions, prices = [
        pd.read_parquet(io.REPO_ROOT / "data" / name, filters=[("split", "in", ["train", "val"])])
        for name in ("sessions.parquet", "prices.parquet")
    ]
    if set(sessions["split"]) != {"train", "val"} or set(prices["split"]) != {"train", "val"}:
        raise ValueError("Expected train and validation rows only")
    val_days = set(sessions.loc[sessions["split"] == "val", "day"].astype(str))
    price_days = set(prices.loc[prices["split"] == "val", "price_day"].astype(str))
    train_days = set(sessions.loc[sessions["split"] == "train", "day"].astype(str))
    train_price_days = set(prices.loc[prices["split"] == "train", "price_day"].astype(str))
    if any(s["day"] not in val_days or s["price_day"] not in price_days for s in scenarios):
        raise ValueError("Fixed validation cases do not match the available session and price days")
    if any(s["day"] in train_days or s["price_day"] in train_price_days for s in scenarios):
        raise ValueError("A fixed validation session or price day also appears in training")
    return sessions, prices, scenarios, manifest_sha


def time_policy(policy, env, scenario):
    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    samples = []
    for _ in range(env.cfg.steps_per_day):
        start = perf_counter_ns()
        action = policy(obs, env)
        samples.append(perf_counter_ns() - start)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    if len(samples) != 96 or not (terminated or truncated):
        raise ValueError("Expected exactly 96 validation decisions per scenario")
    return samples


def benchmark(threads):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits

    from faircharge.baselines.lp_oracle import (
        _charging_oracle_inputs, _collect_oracle_inputs, _scenario_price_curve, solve_oracle,
    )
    from faircharge.baselines.mpc import mpc_policy
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.methods import env_config_of_run, repo_config
    from faircharge.rl.registry import load_policy, run_config
    from faircharge.utils import io
    from run_d5_validation import B2, digest, pinned_file

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    sessions, prices, scenarios, manifest_sha = validation_inputs()
    cfg = repo_config()
    if (cfg.thin_q, cfg.p_max_kw, cfg.steps_per_day) != (0.516109375, 50.0, 96):
        raise ValueError("Expected the calibrated validation environment")
    hashes = {}
    for name in ("configs/station.yaml", "configs/env.yaml", "configs/data.yaml"):
        hashes[name] = digest(pinned_file(APPROVED_MAIN, name))

    def make_env(config, mode):
        return EVChargeEnv(config, sessions, prices, "val", action_mode=mode, scenarios=scenarios)

    admission = make_env(cfg, "priority")

    def time_oracle(scenario):
        admitted, cars = _collect_oracle_inputs(admission, scenario)
        _, cars = _charging_oracle_inputs(admitted, cars)
        price = _scenario_price_curve(prices, "val", scenario)
        start = perf_counter_ns()
        solve_oracle(cars, price, cfg)
        return perf_counter_ns() - start

    def summarize(method, seed, samples):
        is_oracle = method == "oracle"
        values = np.asarray(samples) / (1e9 if is_oracle else 1e6)
        return {"method": method, "seed": seed, "scenarios": len(scenarios), "sample_count": len(samples),
                "unit": "s/day" if is_oracle else "ms/step", "mean": float(values.mean()),
                "median": float(np.median(values)), "sample_std": float(values.std(ddof=1)),
                "p95": float(np.percentile(values, 95))}

    def policy_samples(policy, env):
        time_policy(policy, env, scenarios[0])
        return [sample for scenario in scenarios for sample in time_policy(policy, env, scenario)]

    with threadpool_limits(limits=threads):
        time_oracle(scenarios[0])
        results = [summarize("oracle", None, [time_oracle(s) for s in scenarios])]
        results.append(summarize("mpc", None, policy_samples(mpc_policy, make_env(cfg, "power"))))
        pooled_results = []
        for method, mode in (("bc", "priority"), ("masked_ppo", "meta")):
            method_samples = []
            for seed in range(5):
                folder = f"results/runs/{method}/main/seed{seed}"
                path = io.REPO_ROOT / folder
                for file in ("config.yaml", "best_model.zip"):
                    name = f"{folder}/{file}"
                    hashes[name] = digest(pinned_file(APPROVED_MAIN, name))
                config = run_config(path)
                if (config["algo"], config["tag"], config["seed"], config["action_mode"],
                        config["data_source"]) != (method, "main", seed, mode, "real"):
                    raise ValueError(f"Unexpected checkpoint identity: {folder}")
                if config["algo_cfg"].get("vec_normalize") or (path / "vecnormalize.pkl").exists():
                    raise ValueError(f"Unexpected normalizer in the approved D checkpoint: {folder}")
                env_cfg = env_config_of_run(path)
                if (env_cfg.thin_q, env_cfg.steps_per_day) != (cfg.thin_q, 96):
                    raise ValueError(f"Unexpected checkpoint environment: {folder}")
                samples = policy_samples(load_policy(path), make_env(env_cfg, mode))
                results.append(summarize(method, seed, samples))
                method_samples.extend(samples)
            pooled = summarize(method, None, method_samples)
            pooled_results.append({**pooled, "training_seeds": list(range(5))})
        pools = threadpool_info()
    return {
        "split": "val", "scenario_release": B2, "validation_manifest_sha256": manifest_sha,
        "approved_checkpoint_commit": APPROVED_MAIN, "input_sha256": hashes, "thin_q": cfg.thin_q,
        "hardware": {"processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
                     "machine": platform.machine(), "logical_cpus": os.cpu_count(),
                     "platform": platform.platform(), "device": "cpu"},
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "requested_threads": threads, "torch_threads": torch.get_num_threads(),
                    "torch_interop_threads": torch.get_num_interop_threads(), "thread_pools": pools,
                    "highs_threads": "solver default"},
        "boundaries": TIMING_BOUNDARIES,
        "excluded": ["admission pass", "price lookup", "checkpoint I/O", "reset", "env.step",
                     "scoring", "one warmup validation scenario per policy or solver"],
        "measurements": results,
        "pooled_learned_measurements": pooled_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Use a positive thread count and a new output file")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    start = perf_counter_ns()
    result = benchmark(args.threads)
    result["elapsed_wall_seconds"] = (perf_counter_ns() - start) / 1e9
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
