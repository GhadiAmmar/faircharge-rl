"""B6: evaluate AB3 (sort_slots_by=arrival) checkpoints on the held-out test scenarios.

Owner: B (task B6). Post-C6 owner-B evaluation of the AB3 ablation (not in the C6 freeze list).
Writes next to each run, same layout C6 uses for main:

    results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/test_summary.json
    results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/test_per_scenario.parquet

Test-once safeguards (both run before any held-out load):
  - Never overwrites existing test_summary.json / test_per_scenario.parquet.
  - There is no --force flag.
  - New held-out writes require Raghad's recorded confirmation in
    results/b6/ab3_held_out_authorization.json (status approved|accepted|authorized).
    Until she confirms, status stays pending and the published scores stay provisional.
  - io.load_data / scenarios_for("test") run only after those checks, and only
    when a new write is still required.

    python scripts/b6_eval_ab3_test.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from faircharge.env.ev_env import EVChargeEnv
from faircharge.eval.evaluate import evaluate
from faircharge.eval.methods import env_config_of_run, load_run_config, repo_config, scenarios_for, to_jsonable
from faircharge.rl.registry import load_policy
from faircharge.utils import io

OWN = ("ppo", "percar_ppo")
TAG = "ab3"
SEEDS = (0, 1, 2)
AUTH_PATH = io.REPO_ROOT / "results" / "b6" / "ab3_held_out_authorization.json"
APPROVED = frozenset({"approved", "accepted", "authorized"})


def _load_auth() -> dict:
    if not AUTH_PATH.exists():
        return {"status": "pending", "decision": "unconfirmed", "provisional": True}
    return json.loads(AUTH_PATH.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    try:
        return path.relative_to(io.REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _plan_jobs(algos, seeds) -> tuple[list[tuple[str, int, Path]], list[str]]:
    """Existing-output check. Does not read sessions, prices, or test scenarios."""
    jobs, skipped = [], []
    for algo in algos:
        for seed in seeds:
            run = io.run_dir(algo, TAG, seed)
            summ = run / "test_summary.json"
            tab = run / "test_per_scenario.parquet"
            if summ.exists() or tab.exists():
                skipped.append(_rel(run))
                print(f"[b6-ab3] skip {_rel(run)} (held-out scores already exist; no overwrite)")
                continue
            if not (run / "best_model.zip").exists():
                raise SystemExit(f"missing checkpoint: {run / 'best_model.zip'}")
            jobs.append((algo, seed, run))
    return jobs, skipped


def _require_authorization() -> str:
    """Raghad's recorded decision. Pending / unconfirmed refuses before any held-out load."""
    auth = _load_auth()
    status = str(auth.get("status", "pending")).lower()
    if status not in APPROVED:
        decision = auth.get("decision") or "unconfirmed"
        raise SystemExit(
            f"refusing new held-out AB3 evaluation: authorization status is {status!r} "
            f"(decision {decision!r}). Results stay provisional until Raghad confirms. "
            f"Record that confirmation in {_rel(AUTH_PATH)} "
            f"(status one of {sorted(APPROVED)}) before writing new test scores."
        )
    return status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algos", nargs="*", default=list(OWN), choices=list(OWN))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    # Deliberately no --force: held-out scores are write-once.
    args, unknown = ap.parse_known_args(argv)
    if any(a in {"--force", "-f", "--overwrite"} for a in unknown):
        raise SystemExit(
            "refusing --force/--overwrite: AB3 held-out scores are write-once under the test-once "
            "protocol. Delete outputs only with team approval, then re-run after authorization."
        )
    if unknown:
        raise SystemExit(f"unknown arguments: {unknown}")

    # Existing outputs, then authorization. Held-out inputs are loaded only after both.
    jobs, skipped = _plan_jobs(args.algos, args.seeds)
    if not jobs:
        print(f"[b6-ab3] nothing to evaluate ({len(skipped)} existing held-out score set(s) left untouched)")
        return 0
    status = _require_authorization()

    sessions, prices, source = io.load_data("real")
    scenarios, scen_source = scenarios_for("test", sessions, prices, allow_test=True)
    cfg_default = repo_config()
    print(f"[b6-ab3] data={source}; {len(scenarios)} test scenarios from {scen_source}")

    for algo, seed, run in jobs:
        start = time.time()
        mode = load_run_config(run).get("action_mode") or "priority"
        env_cfg = env_config_of_run(run)
        env = EVChargeEnv(env_cfg, sessions, prices, "test", action_mode=mode, scenarios=scenarios)
        table, summary = evaluate(
            load_policy(run), scenarios, env_cfg, mode, f"{algo}/{TAG}/seed{seed}", env=env,
            weights=(cfg_default.w_c, cfg_default.w_u, cfg_default.w_f),
        )
        val = run / "val_summary.json"
        trained = json.loads(val.read_text()) if val.exists() else {}
        summary.update(
            algo=algo, owner="B", tag=TAG, seed=seed, split="test", data_source=source,
            git_hash=io.git_hash(), wallclock_min=round((time.time() - start) / 60, 3),
            env_steps=trained.get("env_steps"), checkpoint=run.relative_to(io.REPO_ROOT).as_posix(),
            note="B6 post-C6 AB3 test eval (ablation; not in frozen_for_test.yaml)",
            authorization_status=status,
            authorization_path=AUTH_PATH.relative_to(io.REPO_ROOT).as_posix(),
        )
        # Write-once: refuse if files appeared since the skip check.
        out_parquet = run / "test_per_scenario.parquet"
        out_summary = run / "test_summary.json"
        if out_parquet.exists() or out_summary.exists():
            raise SystemExit(f"refusing overwrite of existing held-out files under {run}")
        table.to_parquet(out_parquet)
        out_summary.write_text(json.dumps(summary, indent=2, default=to_jsonable) + "\n", encoding="utf-8")
        print(
            f"[b6-ab3] {algo:12s} seed{seed}  return {summary['return']:9.3f}  "
            f"unmet {summary['unmet_kwh']:7.2f}  jain {summary['jain']:.3f}  "
            f"({summary['wallclock_min']} min)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
