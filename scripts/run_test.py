"""Single test run of every frozen method, rule, MPC and the oracle. Refuses a second run unless --rerun-reason is given.

Owner: C (task C6). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/run_test.py --jobs 4                              # THE test run: once, from a clean commit
    python scripts/run_test.py --val-dry-run 3 --out ../c6_dry       # rehearsal on 3 VALIDATION scenarios
    python scripts/run_test.py --rerun-reason "bug in X fixed in abc123"   # only after a documented bug fix

What it runs, all on the held-out test scenarios (data/scenarios_test.json, loaded only here):
    every entry and seed of results/frozen_for_test.yaml     -> runs/{algo}/{tag}/seed{s}/test_summary.json
                                                                 + test_per_scenario.parquet
    the five rules (price-aware LLF at configs/eval.yaml)    -> test/{rule}.json + _per_scenario.parquet
    MPC at the main weights (D)                              -> test/mpc.json
    the LP oracle at the main weights and the 9-point grid   -> test/oracle.json, test/oracle_grid_wc*_wf*.json
    preference-conditioned SAC at the 9 grid weights         -> test/pref_sac_grid_wc*_wf*_seed{s}.json
    the per-car log of every method and day                  -> test/percar/{stem}.parquet
    what was run, from which commit, and when                -> test/test_run.json (the lock), test/test_run.log

The test-once rule (Playbook 2.6): test/test_run.json is written BEFORE the first policy plays a test day, so a
crashed run still counts as a run. A second call refuses to start; with --rerun-reason it moves the old record
to test/test_run_previous_{n}.json, appends the reason to test/reruns.md (reported in the report), and runs again.
Nothing here is tuned or selected on test: the frozen list, the rules' settings and the weights are all fixed
before this script starts. Then: python scripts/compare.py --split test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from faircharge.eval.methods import (env_config_of_run, load_frozen, load_run_config, repo_config, run_folder,
                                     run_is_usable, scenarios_for, to_jsonable, write_result)
from faircharge.utils import io

W_C = (0.5, 1.0, 2.0)          # Pareto grid (Playbook 2.6), same as scripts/pareto_grid.py and configs/opt.yaml
W_F = (0.0, 0.5, 2.0)
EVALUATOR = "eval.evaluate"    # = faircharge.rl.callbacks.C_EVALUATE, which compare.py requires of learned runs


def point_name(w_c: float, w_f: float) -> str:
    return f"wc{w_c:g}_wf{w_f:g}"


# ----------------------------------------------------------------------------- the jobs
def plan_jobs(entries: list[dict], cfg) -> list[dict]:
    """Every evaluation of the test run, slowest first so the parallel workers finish together."""
    from faircharge.baselines.rules import configured_rules

    main = (float(cfg.w_c), float(cfg.w_u), float(cfg.w_f))
    jobs = [{"kind": "mpc", "stem": "mpc"}]
    for w_c in W_C:
        for w_f in W_F:
            w = (w_c, main[1], w_f)
            is_main = (w_c, w_f) == (main[0], main[2])
            jobs.append({"kind": "oracle", "weights": w,
                         "stem": "oracle" if is_main else f"oracle_grid_{point_name(w_c, w_f)}",
                         "tag": "main" if is_main else f"grid_{point_name(w_c, w_f)}"})
    for entry in entries:
        for seed in entry.get("seeds", [0]):
            jobs.append({"kind": "learned", "entry": entry, "seed": int(seed),
                         "stem": f"{entry['algo']}_{entry['tag']}_seed{seed}"})
            if entry["algo"] == "pref_sac":
                for w_c in W_C:
                    for w_f in W_F:
                        jobs.append({"kind": "pref_grid", "entry": entry, "seed": int(seed),
                                     "weights": (w_c, main[1], w_f),
                                     "stem": f"pref_sac_grid_{point_name(w_c, w_f)}_seed{seed}"})
    jobs += [{"kind": "rule", "name": name, "stem": name} for name in configured_rules()]
    return jobs


_DATA = {}


def _init_worker(ctx: dict) -> None:
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    sessions, prices, source = io.load_data(ctx["data"])
    scenarios, _ = scenarios_for(ctx["split"], sessions, prices, allow_test=ctx["split"] == "test")
    if ctx.get("n_scenarios"):
        scenarios = scenarios[: ctx["n_scenarios"]]
    _DATA.update(sessions=sessions, prices=prices, source=source, scenarios=scenarios, ctx=ctx)


def _summarise(table: pd.DataFrame, name: str) -> dict:
    """Same aggregation as eval.evaluate, for results built day by day (the oracle replays one LP plan per day)."""
    from faircharge.eval.evaluate import _MEAN_KEYS, SUMMARY_KEYS

    summary = {key: None for key in SUMMARY_KEYS}
    summary.update(method=name, n_scenarios=len(table))
    for key in _MEAN_KEYS:
        summary[key] = float(table[key].mean())
    summary["peak_kw"] = float(table["peak_kw"].max())
    return summary


def _oracle(cfg, weights, sessions, prices, split, scenarios, car_logs):
    """D's LP oracle replayed in the environment, exactly as baselines/oracle_validation.py does on validation (D2)."""
    import numpy as np

    from faircharge.baselines.lp_oracle import (_charging_oracle_inputs, _collect_oracle_inputs,
                                                _oracle_replay_policy, _scenario_price_curve, solve_oracle)
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.evaluate import evaluate

    afap_env = EVChargeEnv(cfg, sessions, prices, split, action_mode="priority")
    power_env = EVChargeEnv(cfg, sessions, prices, split, action_mode="power")
    tables, worst = [], 0.0
    for scenario in scenarios:
        admitted, cars = _collect_oracle_inputs(afap_env, scenario)
        needs_energy, charging_cars = _charging_oracle_inputs(admitted, cars)
        price = _scenario_price_curve(prices, split, scenario)
        plan = solve_oracle(charging_cars, price, cfg, w=weights)
        policy = _oracle_replay_policy(admitted.loc[needs_energy], plan["p"], cfg)
        table, _ = evaluate(policy, [scenario], cfg, "power", "Oracle", env=power_env, weights=weights,
                            car_logs=car_logs)
        row = table.iloc[0]
        actual = np.array([row["cost_eur_day"], row["unmet_kwh"], row["energy_kwh"]], dtype=float)
        expected = np.array([plan["cost_eur"], plan["unmet"].sum(), plan["p"].sum() * cfg.dt_h], dtype=float)
        worst = max(worst, float(np.abs(actual - expected).max()))
        if not np.allclose(actual, expected, atol=1e-4, rtol=0):    # D2's tolerance (float32 power actions)
            raise ValueError(f"oracle replay differs from the LP for {scenario!r} at weights {weights!r}")
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    return table, {**_summarise(table, "Oracle"), "lp_replay_max_abs_diff": worst}


def run_job(job: dict) -> dict:
    """One evaluation; writes its files and returns a short record for test_run.json."""
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.evaluate import evaluate

    ctx = _DATA["ctx"]
    sessions, prices, scenarios, split = _DATA["sessions"], _DATA["prices"], _DATA["scenarios"], ctx["split"]
    results = Path(ctx["results"])
    out_dir = results / split
    cfg = repo_config()
    main_w = (cfg.w_c, cfg.w_u, cfg.w_f)
    car_logs: list[pd.DataFrame] = []
    start = time.time()
    common = {"split": split, "data_source": _DATA["source"], "code_commit": ctx["commit"],
              "scenarios_sha256": ctx["scenarios_sha256"], "evaluator": EVALUATOR}
    try:
        kind = job["kind"]
        if kind == "rule":
            from faircharge.baselines.rules import action_mode_of, configured_rules

            mode = action_mode_of(job["name"])
            env = EVChargeEnv(cfg, sessions, prices, split, action_mode=mode, scenarios=scenarios)
            table, s = evaluate(configured_rules()[job["name"]], scenarios, cfg, mode, job["name"], env=env,
                                weights=main_w, car_logs=car_logs)
            s.update(algo=job["name"], owner="C", tag="rules", seed=None, env_steps=0, expert_labels=0,
                     w_c=cfg.w_c, w_u=cfg.w_u, w_f=cfg.w_f)
        elif kind == "mpc":
            from faircharge.baselines.mpc import mpc_policy

            env = EVChargeEnv(cfg, sessions, prices, split, action_mode="power")
            table, s = evaluate(mpc_policy, scenarios, cfg, "power", "MPC", env=env, weights=main_w,
                                car_logs=car_logs)
            s.update(algo="mpc", owner="D", tag="main", seed=0, env_steps=0, expert_labels=0,
                     w_c=cfg.w_c, w_u=cfg.w_u, w_f=cfg.w_f)
        elif kind == "oracle":
            table, s = _oracle(cfg, job["weights"], sessions, prices, split, scenarios, car_logs)
            s.update(algo="oracle", owner="D", tag=job["tag"], seed=0, env_steps=0, expert_labels=0,
                     **dict(zip(("w_c", "w_u", "w_f"), job["weights"])))
        else:                                            # learned: a frozen entry and seed
            from faircharge.rl.registry import load_policy

            entry, seed = job["entry"], job["seed"]
            run = run_folder(entry, seed)
            if not run.exists():
                raise FileNotFoundError(f"no run folder {run}")
            run_cfg = load_run_config(run)
            if not run_is_usable(run_cfg.get("status")):
                raise ValueError(f"config.yaml status is {run_cfg.get('status')!r}")
            if run_cfg.get("action_mode") and run_cfg["action_mode"] != entry["action_mode"]:
                raise ValueError(f"frozen action_mode {entry['action_mode']!r}, trained {run_cfg['action_mode']!r}")
            if run_cfg.get("data_source") == "fixture":
                raise ValueError("run was trained on the test fixture")
            mode = entry["action_mode"]
            env_cfg = env_config_of_run(run)
            weights = job["weights"] if kind == "pref_grid" else main_w
            env = EVChargeEnv(env_cfg, sessions, prices, split, action_mode=mode, scenarios=scenarios)
            table, s = evaluate(load_policy(run), scenarios, env_cfg, mode, entry["method"], env=env,
                                weights=weights, car_logs=car_logs)
            val = run / "val_summary.json"
            trained = json.loads(val.read_text()) if val.exists() else {}
            s.update(algo=entry["algo"], owner=entry["owner"], seed=seed,
                     tag=entry["tag"] if kind == "learned" else f"grid_{point_name(weights[0], weights[2])}",
                     env_steps=trained.get("env_steps", run_cfg.get("steps")), steps_planned=run_cfg.get("steps"),
                     expert_labels=trained.get("expert_labels"), run_status=run_cfg.get("status"),
                     checkpoint=run.relative_to(io.REPO_ROOT).as_posix(),
                     w_c=weights[0], w_u=weights[1], w_f=weights[2])
        s.update(common, wallclock_min=round((time.time() - start) / 60, 3))
        s["peak_ok"] = bool(s["peak_kw"] <= cfg.p_max_kw + 1e-6)
        if kind == "learned":       # next to the run, where compare.py reads learned methods
            run_out = results / "runs" / job["entry"]["algo"] / job["entry"]["tag"] / f"seed{job['seed']}"
            run_out.mkdir(parents=True, exist_ok=True)
            table.to_parquet(run_out / f"{split}_per_scenario.parquet")
            (run_out / f"{split}_summary.json").write_text(json.dumps(s, indent=2, default=to_jsonable))
        else:
            write_result(out_dir, job["stem"], table, s)
        percar = out_dir / "percar"
        percar.mkdir(parents=True, exist_ok=True)
        pd.concat(car_logs, ignore_index=True).to_parquet(percar / f"{job['stem']}.parquet")
        return {"stem": job["stem"], "ok": True, "return": s["return"], "unmet_kwh": s["unmet_kwh"],
                "cost_eur_day": s["cost_eur_day"], "jain": s["jain"], "peak_kw": s["peak_kw"],
                "peak_ok": s["peak_ok"], "minutes": s["wallclock_min"]}
    except Exception as exc:                      # report every failed job, never hide it
        return {"stem": job["stem"], "ok": False, "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=4), "minutes": round((time.time() - start) / 60, 3)}


# ----------------------------------------------------------------------------- the lock and provenance
def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "torch", "stable_baselines3", "sb3_contrib", "gymnasium", "sklearn"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def resolve_commit(given: str | None) -> tuple[str, str]:
    found = io.git_hash()
    if found != "unknown":
        if found.endswith("-dirty"):
            raise SystemExit(f"[run_test] the working tree has uncommitted changes ({found}): commit first, so the "
                             f"test numbers belong to one commit")
        if given and not found.startswith(given) and not given.startswith(found):
            raise SystemExit(f"[run_test] --commit {given} but the checkout is at {found}")
        return found, "git rev-parse HEAD"
    if not given:
        raise SystemExit("[run_test] not a git checkout: pass --commit <sha> of the exported commit")
    return given, "--commit (git archive of that commit, not a git checkout)"


def take_lock(test_dir: Path, record: dict, rerun_reason: str | None) -> None:
    lock = test_dir / "test_run.json"
    if lock.exists():
        old = json.loads(lock.read_text())
        if not rerun_reason:
            raise SystemExit(f"[run_test] REFUSED: the test set was already run (commit {old.get('code_commit')}, "
                             f"started {old.get('started_utc')}, status {old.get('status')}). The playbook allows "
                             f"one test run; a rerun needs --rerun-reason \"<the bug and its fix>\" and is reported.")
        n = len(list(test_dir.glob("test_run_previous_*.json"))) + 1
        lock.rename(test_dir / f"test_run_previous_{n}.json")
        with open(test_dir / "reruns.md", "a", encoding="utf-8") as f:
            f.write(f"- {record['started_utc']}: rerun {n} at commit {record['code_commit']} "
                    f"(previous: {old.get('code_commit')}, {old.get('started_utc')}). Reason: {rerun_reason}\n")
        record["rerun"] = {"n": n, "reason": rerun_reason, "previous_commit": old.get("code_commit")}
    test_dir.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps(record, indent=2, default=to_jsonable))


# ----------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel processes")
    ap.add_argument("--rerun-reason", help="only after a bug fix; logged in results/test/reruns.md and reported")
    ap.add_argument("--commit", help="commit of an exported (non-git) copy of the repo; checked against git if any")
    ap.add_argument("--val-dry-run", type=int, metavar="N",
                    help="rehearsal: first N VALIDATION scenarios, writes only under --out, never loads the test set")
    ap.add_argument("--out", help="results folder for --val-dry-run (required with it; never the repo's results/)")
    ap.add_argument("--only", nargs="*", help="dry run only: stems to run (e.g. mpc oracle llf sac_main_seed0)")
    args = ap.parse_args(argv)

    dry = args.val_dry_run is not None
    if dry and not args.out:
        raise SystemExit("[run_test] --val-dry-run needs --out <scratch folder>")
    if dry and Path(args.out).resolve() == (io.REPO_ROOT / "results").resolve():
        raise SystemExit("[run_test] a dry run must not write into results/")
    if (args.only or args.out) and not dry:
        raise SystemExit("[run_test] --only and --out are for dry runs: the test run runs everything, once")
    split = "val" if dry else "test"
    results = Path(args.out) if dry else io.REPO_ROOT / "results"
    commit, commit_source = (io.git_hash(), "dry run") if dry else resolve_commit(args.commit)

    sessions, prices, source = io.load_data("real")
    if source != "real":
        raise SystemExit(f"[run_test] data source is {source!r}: the test run uses the real data only")
    scen_path = io.REPO_ROOT / "data" / f"scenarios_{split}.json"
    scenarios, scen_source = scenarios_for(split, sessions, prices, allow_test=not dry)
    if scen_source != f"data/scenarios_{split}.json":
        raise SystemExit(f"[run_test] scenarios came from {scen_source!r}, not B's fixed file")
    n = args.val_dry_run if dry else None
    cfg = repo_config()
    entries = load_frozen()
    jobs = plan_jobs(entries, cfg)
    if args.only:
        jobs = [j for j in jobs if j["stem"] in args.only]
    ctx = {"data": "real", "split": split, "results": str(results), "n_scenarios": n, "commit": commit,
           "scenarios_sha256": hashlib.sha256(scen_path.read_bytes()).hexdigest()}

    record = {"what": "C6 single test run" if not dry else f"C6 dry run on {n} validation scenarios",
              "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "code_commit": commit, "commit_source": commit_source, "split": split,
              "n_scenarios": len(scenarios[:n] if n else scenarios), "scenarios_file": scen_path.name,
              "scenarios_sha256": ctx["scenarios_sha256"], "data_source": source,
              "weights_main": [cfg.w_c, cfg.w_u, cfg.w_f], "frozen_entries": entries,
              "n_jobs": len(jobs), "workers": args.jobs, "versions": versions()}
    test_dir = results / split
    if dry:
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / "test_run.json").write_text(json.dumps(record, indent=2, default=to_jsonable))
    else:
        take_lock(test_dir, record, args.rerun_reason)     # before any test day is played
    log = open(test_dir / "test_run.log", "a", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"[run_test] {record['what']}: {len(jobs)} jobs on {record['n_scenarios']} scenarios, {args.jobs} workers, "
        f"commit {commit}")
    done = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker, initargs=(ctx,)) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            done.append(r)
            if r["ok"]:
                say(f"  ok   {r['stem']:34s} return {r['return']:9.3f}  unmet {r['unmet_kwh']:7.2f}  cost "
                    f"{r['cost_eur_day']:6.2f}  jain {r['jain']:.4f}  peak {r['peak_kw']:5.1f}"
                    f"{'' if r['peak_ok'] else '  PEAK ABOVE LIMIT'}  ({r['minutes']:.1f} min) "
                    f"[{len(done)}/{len(jobs)}]")
            else:
                say(f"  FAIL {r['stem']:34s} {r['error']}\n{r['traceback']}")
    failed = [r for r in done if not r["ok"]]
    over = [r["stem"] for r in done if r["ok"] and not r["peak_ok"]]
    record.update(status="done" if not failed else "finished_with_failures",
                  finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  wallclock_min=round((time.time() - t0) / 60, 2), failed=[r["stem"] for r in failed],
                  peak_above_limit=over, results=sorted(done, key=lambda r: r["stem"]))
    (test_dir / "test_run.json").write_text(json.dumps(record, indent=2, default=to_jsonable))
    say(f"[run_test] {record['status']}: {len(done) - len(failed)}/{len(jobs)} ok, {len(failed)} failed, "
        f"{len(over)} above the station limit, {record['wallclock_min']} min")
    log.close()
    return 1 if failed or over else 0


if __name__ == "__main__":
    raise SystemExit(main())
