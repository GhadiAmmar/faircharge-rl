"""Score preference-conditioned SAC at all nine weight settings on validation and compare with D's oracle grid.

Owner: C (task C5). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/pareto_grid.py                       # every results/runs/pref_sac/pref/seed*, validation
    python scripts/pareto_grid.py --seeds 0 1 2 --tag pref

For each seed folder and each grid point (w_c in {0.5, 1, 2}, w_f in {0, 0.5, 2}, w_u = 6) the trained network gets
those weights at every reset (they are appended to its observation, Playbook 2.4), and eval.evaluate scores it on
the validation scenarios. Writes, next to D's oracle_grid_wc*_wf*.json:
    results/val/pref_sac_grid_wc{c}_wf{f}_seed{s}.json + _per_scenario.parquet   (algo pref_sac, tag grid_wc{c}_wf{f})
and results/tables/pareto_grid_val.csv / .md: per grid point, pref-SAC (mean and 95% CI over seeds) next to the
oracle at the same weights (D's file; at the main weights w_c=1, w_f=0.5 that is results/val/oracle.json).
Re-running overwrites these files, so a new set of pref-SAC runs (e.g. the 600k GPU runs) only needs this script and
scripts/compare.py again. Validation only: the test split is C6's.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from faircharge.eval.methods import env_config_of_run, load_run_config, scenarios_for, write_result
from faircharge.eval.stats import bootstrap_ci
from faircharge.utils import io

W_C = (0.5, 1.0, 2.0)
W_F = (0.0, 0.5, 2.0)
MAIN = (1.0, 0.5)                   # (w_c, w_f) of the main reward (Playbook 2.3)
COLS = ("cost_eur_day", "unmet_kwh", "jain", "delivered_pct", "peak_kw")


def point_name(w_c: float, w_f: float) -> str:
    """Same spelling as D's files: wc0.5_wf0, wc1_wf2, ..."""
    return f"wc{w_c:g}_wf{w_f:g}"


def oracle_file(val_dir: Path, w_c: float, w_f: float) -> Path:
    path = val_dir / f"oracle_grid_{point_name(w_c, w_f)}.json"
    if not path.exists() and (w_c, w_f) == MAIN:
        path = val_dir / "oracle.json"       # D saved the main-weight oracle as oracle.json
    return path


def score_seed(run: Path, sessions, prices, scenarios, data_source: str, val_dir: Path, w_u: float) -> list[dict]:
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.evaluate import evaluate
    from faircharge.rl.registry import load_policy

    cfg = env_config_of_run(run)
    if not cfg.pref_cond:
        raise SystemExit(f"{run}: env_cfg.pref_cond is false, this is not a preference-conditioned run")
    run_cfg = load_run_config(run)
    seed = int(run.name.removeprefix("seed"))
    mode = run_cfg.get("action_mode", "priority")
    trained = json.loads((run / "val_summary.json").read_text()) if (run / "val_summary.json").exists() else {}
    # env steps actually trained: the run's own summary (a time-guard stop reached 520k of a planned 600k);
    # config.yaml "steps" is only the plan
    env_steps = trained.get("env_steps", run_cfg.get("steps"))
    policy = load_policy(run)
    env = EVChargeEnv(cfg, sessions, prices, "val", action_mode=mode, scenarios=scenarios)
    out = []
    for w_c in W_C:
        for w_f in W_F:
            start = time.time()
            table, summary = evaluate(policy, scenarios, cfg, mode, "Pref-SAC", env=env, weights=(w_c, w_u, w_f))
            tag = f"grid_{point_name(w_c, w_f)}"
            summary.update(algo="pref_sac", owner="C", tag=tag, seed=seed, split="val", evaluator="eval.evaluate",
                           w_c=w_c, w_u=w_u, w_f=w_f, checkpoint=str(run / "best_model.zip"),
                           run_status=trained.get("status", run_cfg.get("status")), env_steps=env_steps,
                           steps_planned=run_cfg.get("steps"), expert_labels=0,
                           wallclock_min=round((time.time() - start) / 60, 3), data_source=data_source,
                           git_hash=io.git_hash())
            write_result(val_dir, f"pref_sac_{tag}_seed{seed}", table, summary)
            print(f"[pareto_grid] seed{seed} {tag:14s} cost {summary['cost_eur_day']:6.2f}  "
                  f"unmet {summary['unmet_kwh']:6.2f}  jain {summary['jain']:.4f}  peak {summary['peak_kw']:.1f}",
                  flush=True)
            out.append(summary)
    return out


def grid_table(summaries: list[dict], val_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(summaries)
    rows = []
    for w_c in W_C:
        for w_f in W_F:
            g = df[(df["w_c"] == w_c) & (df["w_f"] == w_f)]
            rec = {"w_c": w_c, "w_f": w_f, "n_seeds": len(g)}
            for m in ("cost_eur_day", "unmet_kwh", "jain"):
                mean, lo, hi = bootstrap_ci(g[m].to_numpy(dtype=float))
                rec[f"pref_{m}"], rec[f"pref_{m}_lo"], rec[f"pref_{m}_hi"] = mean, lo, hi
            rec["pref_peak_kw_max"] = float(g["peak_kw"].max())
            path = oracle_file(val_dir, w_c, w_f)
            if path.exists():
                o = json.loads(path.read_text())
                for m in ("cost_eur_day", "unmet_kwh", "jain"):
                    rec[f"oracle_{m}"] = o.get(m)
                rec["gap_cost_eur_day"] = rec["pref_cost_eur_day"] - rec["oracle_cost_eur_day"]
                rec["gap_unmet_kwh"] = rec["pref_unmet_kwh"] - rec["oracle_unmet_kwh"]
                rec["oracle_file"] = path.name
            rows.append(rec)
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame) -> str:
    head = "| w_c | w_f | seeds | pref-SAC cost EUR/day | oracle cost | pref-SAC unmet kWh | oracle unmet | " \
           "pref-SAC Jain | oracle Jain |"
    lines = [head, "|" + "---|" * 9]
    for _, r in t.iterrows():
        def ci(m):
            return f"{r['pref_' + m]:.2f} [{r['pref_' + m + '_lo']:.2f}, {r['pref_' + m + '_hi']:.2f}]"
        o = {m: (f"{r['oracle_' + m]:.3f}" if pd.notna(r.get("oracle_" + m)) else "-")
             for m in ("cost_eur_day", "unmet_kwh", "jain")}
        lines.append(f"| {r['w_c']:g} | {r['w_f']:g} | {int(r['n_seeds'])} | {ci('cost_eur_day')} | {o['cost_eur_day']}"
                     f" | {ci('unmet_kwh')} | {o['unmet_kwh']} | {r['pref_jain']:.4f} | {o['jain']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="pref", help="run tag under results/runs/pref_sac/")
    ap.add_argument("--seeds", nargs="*", type=int, help="default: every seed folder found")
    ap.add_argument("--results", default=str(io.REPO_ROOT / "results"))
    ap.add_argument("--data", default="auto", choices=list(io.DATA_SOURCES))
    args = ap.parse_args(argv)

    results = Path(args.results)
    runs = sorted((results / "runs" / "pref_sac" / args.tag).glob("seed*"))
    if args.seeds is not None:
        runs = [r for r in runs if int(r.name.removeprefix("seed")) in args.seeds]
    if not runs:
        raise SystemExit(f"no pref_sac runs under {results / 'runs' / 'pref_sac' / args.tag}")
    sessions, prices, source = io.load_data(args.data)
    if source == "fixture":
        print("[pareto_grid] WARNING: fixture data is for smoke runs only; never report these numbers")
    scenarios, scen_source = scenarios_for("val", sessions, prices)
    print(f"[pareto_grid] data: {source}; {len(scenarios)} validation scenarios from {scen_source}; "
          f"runs: {[r.name for r in runs]}", flush=True)

    from faircharge.eval.methods import repo_config
    w_u = float(repo_config().w_u)
    val_dir = results / "val"
    summaries = []
    for run in runs:
        summaries += score_seed(run, sessions, prices, scenarios, source, val_dir, w_u)
    table = grid_table(summaries, val_dir)
    (results / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(results / "tables" / "pareto_grid_val.csv", index=False)
    (results / "tables" / "pareto_grid_val.md").write_text(to_markdown(table))
    print(to_markdown(table))


if __name__ == "__main__":
    main()
