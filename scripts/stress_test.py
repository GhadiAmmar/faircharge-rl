"""Run the stress transforms on frozen methods (and the rules), with the same script for every member.

Owner: C (task C2). Contracts: Team Playbook v2.1, Section 3.

    python scripts/stress_test.py --split val --rules                    # dry run on validation scenarios
    python scripts/stress_test.py --split test --allow-test --owner A    # after C6: A's frozen methods on test days
    python scripts/stress_test.py --split test --allow-test --algos sac td3

Stresses (eval/stress.py, sizes in configs/eval.yaml): arrivals_x1.5, limit_35kw, price_spikes,
perfect_departures, noisy_departures. Each result goes to
results/{split}/stress/{stress}/{stem}.json (+ _per_scenario.parquet), one file per method and seed, so members
running their own methods do not touch each other's files. Stem: {algo}_{tag}_seed{s}, or the rule's name.
The test split needs --allow-test: it is used only after C6.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from faircharge.baselines.rules import action_mode_of, configured_rules
from faircharge.env.ev_env import EVChargeEnv
from faircharge.eval.evaluate import evaluate
from faircharge.eval.methods import (env_config_of_run, eval_config, load_entry_policy, load_frozen, repo_config,
                                     run_folder, scenarios_for, write_result)
from faircharge.eval.stress import STRESS_NAMES, apply_stress
from faircharge.utils import io


def targets(args, results: Path):
    """Yield (stem, summary_meta, policy_loader, action_mode, env_cfg) for everything this call should run.

    env_cfg is the EnvConfig each method was trained with (its run's config.yaml), so that every policy sees the
    observation it was trained on; the rules use the repo's default one.
    """
    if args.rules:
        for name, policy in configured_rules().items():
            yield name, {"algo": name, "owner": "C", "tag": "rules", "seed": None}, (lambda p=policy: p), \
                action_mode_of(name), repo_config()
    frozen = args.frozen or results / "frozen_for_test.yaml"
    for entry in load_frozen(frozen) if (args.owner or args.algos) else []:
        if args.owner and entry["owner"] != args.owner:
            continue
        if args.algos and entry["algo"] not in args.algos:
            continue
        for seed in entry.get("seeds", [0]):
            stem = f"{entry['algo']}_{entry['tag']}_seed{seed}"
            meta = {"method": entry["method"], "algo": entry["algo"], "owner": entry["owner"],
                    "tag": entry["tag"], "seed": seed}
            yield stem, meta, (lambda e=entry, s=seed: load_entry_policy(e, s, results / "runs")[0]), \
                entry["action_mode"], env_config_of_run(run_folder(entry, seed, results / "runs"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true", help="the test split is used only after C6")
    ap.add_argument("--rules", action="store_true", help="include the five rules")
    ap.add_argument("--owner", help="run the frozen methods of this member (A, B, C or D)")
    ap.add_argument("--algos", nargs="*", help="run these frozen algos (registry names)")
    ap.add_argument("--stress", nargs="*", default=list(STRESS_NAMES), choices=list(STRESS_NAMES))
    ap.add_argument("--data", default="auto", choices=list(io.DATA_SOURCES))
    ap.add_argument("--seed", type=int, default=0, help="seed of the stress transforms")
    ap.add_argument("--results", default=str(io.REPO_ROOT / "results"))
    ap.add_argument("--frozen", type=Path, help="frozen_for_test.yaml (default: results/frozen_for_test.yaml)")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test scenarios are used only after C6: pass --allow-test")
    results = Path(args.results)

    sessions, prices, source = io.load_data(args.data)
    scenarios, scen_source = scenarios_for(args.split, sessions, prices, allow_test=args.allow_test)
    params = eval_config().get("stress")
    jobs = list(targets(args, results))
    if not jobs:
        raise SystemExit("nothing to run: pass --rules, --owner or --algos (and fill results/frozen_for_test.yaml)")
    print(f"[stress] data: {source}; split: {args.split}; {len(scenarios)} scenarios from {scen_source}; "
          f"{len(jobs)} method runs x {len(args.stress)} stresses")
    if source == "fixture":
        print("[stress] WARNING: fixture data is for smoke runs only; never report these numbers")

    for stress in args.stress:
        for stem, meta, load_policy, mode, run_cfg in jobs:
            start = time.time()
            s2, p2, cfg2 = apply_stress(stress, sessions, prices, run_cfg, seed=args.seed, params=params,
                                        split=args.split)
            env = EVChargeEnv(cfg2, s2, p2, args.split, action_mode=mode, scenarios=scenarios)
            table, summary = evaluate(load_policy(), scenarios, cfg2, mode, meta.get("method", stem), env=env)
            summary.update(meta, split=args.split, stress=stress, data_source=source, git_hash=io.git_hash(),
                           wallclock_min=round((time.time() - start) / 60, 3))
            write_result(results / args.split / "stress" / stress, stem, table, summary)
            print(f"[stress] {stress:19s} {stem:24s} return {summary['return']:9.3f}  "
                  f"unmet {summary['unmet_kwh']:7.2f} kWh  jain {summary['jain']:.3f}")


if __name__ == "__main__":
    main()
