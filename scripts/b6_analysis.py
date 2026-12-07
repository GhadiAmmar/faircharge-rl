"""B6: B's methods on the test set, after C's single test run (C6).

Owner: B (task B6). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/b6_analysis.py test-rows   # PPO and Per-car PPO: val vs test, rank, per-day tests vs LLF
    python scripts/b6_analysis.py stress      # B's stress rows (after scripts/stress_test.py --split test --owner B)
    python scripts/b6_analysis.py all

Reads only what C6 and the stress script wrote. Nothing here is tuned or selected on test.

Outputs: results/tables/test_B.{csv,md}, results/tables/stress_B.{csv,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.utils import io

RESULTS = io.REPO_ROOT / "results"
TABLES = RESULTS / "tables"
OWN = ("ppo", "percar_ppo")
METRICS = ("return", "unmet_kwh", "cost_eur_day", "jain", "min_served", "served95_pct")
DP = {"jain": 3, "min_served": 3}
KEY = ["day", "thin_seed", "price_day"]


def _fmt(m, v, lo=None, hi=None) -> str:
    d = DP.get(m, 2)
    return f"{v:.{d}f}" if lo is None else f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def _seed_dirs(algo: str, tag: str = "main") -> list[Path]:
    return sorted((RESULTS / "runs" / algo / tag).glob("seed*"))


def _write(df: pd.DataFrame, md: str | None, stem: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{stem}.csv", index=False)
    if md is not None:
        (TABLES / f"{stem}.md").write_text(md, encoding="utf-8")
    print(f"[b6] wrote {TABLES / stem}.csv" + (" and .md" if md is not None else ""))


def _per_day(tables: list[pd.DataFrame], cols) -> pd.DataFrame:
    """Per-scenario values averaged over seeds, then over thinning seeds of each day."""
    return pd.concat(tables).groupby(KEY)[list(cols)].mean().groupby(level="day").mean()


def test_rows(ref: str = "llf") -> None:
    main_test = pd.read_csv(TABLES / "main_test.csv")
    ranked = main_test.sort_values("return", ascending=False).reset_index(drop=True)
    ref_table = pd.read_parquet(RESULTS / "test" / f"{ref}_per_scenario.parquet")
    ref_day = _per_day([ref_table], METRICS)
    rows = []
    for algo in OWN:
        dirs = [d for d in _seed_dirs(algo) if (d / "test_summary.json").exists()]
        if not dirs:
            print(f"[b6] {algo}: no test_summary.json yet")
            continue
        val = pd.DataFrame([json.loads((d / "val_summary.json").read_text()) for d in dirs])
        tst = pd.DataFrame([json.loads((d / "test_summary.json").read_text()) for d in dirs])
        hit = ranked.index[ranked["key"] == algo]
        rec = {
            "method": plot_style.label(algo),
            "key": algo,
            "n_seeds": len(dirs),
            "test_rank": int(hit[0]) + 1 if len(hit) else -1,
            "n_methods": len(ranked),
        }
        for m in METRICS:
            for split, df in (("val", val), ("test", tst)):
                rec[f"{split}_{m}"], rec[f"{split}_{m}_lo"], rec[f"{split}_{m}_hi"] = bootstrap_ci(df[m].to_numpy())
        own_day = _per_day([pd.read_parquet(d / "test_per_scenario.parquet") for d in dirs], METRICS)
        a, b = own_day.align(ref_day, join="inner", axis=0)
        for m in ("return", "unmet_kwh", "cost_eur_day", "jain"):
            w = paired_wilcoxon(a[m].to_numpy(), b[m].to_numpy())
            rec[f"vs_{ref}_{m}_median_diff"], rec[f"vs_{ref}_{m}_p"] = w["median_diff"], w["p_value"]
            rec[f"vs_{ref}_{m}_n_days"] = w["n"]
        rec[f"days_better_than_{ref}"] = int((a["return"] > b["return"]).sum())
        rows.append(rec)

    # Paired Per-car vs flat PPO on test days (family comparison).
    ppo_dirs = [d for d in _seed_dirs("ppo") if (d / "test_per_scenario.parquet").exists()]
    pc_dirs = [d for d in _seed_dirs("percar_ppo") if (d / "test_per_scenario.parquet").exists()]
    family = {}
    if ppo_dirs and pc_dirs:
        ppo_day = _per_day([pd.read_parquet(d / "test_per_scenario.parquet") for d in ppo_dirs], METRICS)
        pc_day = _per_day([pd.read_parquet(d / "test_per_scenario.parquet") for d in pc_dirs], METRICS)
        a, b = pc_day.align(ppo_day, join="inner", axis=0)
        for m in ("return", "unmet_kwh", "cost_eur_day", "jain"):
            w = paired_wilcoxon(a[m].to_numpy(), b[m].to_numpy())
            family[m] = w

    t = pd.DataFrame(rows)
    head = ["method", "split", *METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        for split in ("val", "test"):
            cells = [r["method"], f"{split} ({int(r['n_seeds'])} seeds)"]
            cells += [_fmt(m, r[f"{split}_{m}"], r[f"{split}_{m}_lo"], r[f"{split}_{m}_hi"]) for m in METRICS]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    n_days = int(t[f"vs_{ref}_return_n_days"].iloc[0]) if len(t) else 0
    lines.append(
        f"Paired against {ref.upper()} on test, per day (Wilcoxon on the {n_days} "
        "test days; each day = mean over its 10 thinning seeds and over the method's seeds):"
    )
    lines.append("")
    lines.append(
        f"| method | test rank (of {int(t['n_methods'].iloc[0]) if len(t) else 0}) | "
        f"days better than {ref.upper()} | return: median diff (p) | unmet kWh: median diff (p) | "
        "cost €/day: median diff (p) |"
    )
    lines.append("|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        cell = lambda m, rr=r: f"{rr[f'vs_{ref}_{m}_median_diff']:+.3f} ({rr[f'vs_{ref}_{m}_p']:.1g})"  # noqa: E731
        lines.append(
            f"| {r['method']} | {int(r['test_rank'])} | {int(r[f'days_better_than_{ref}'])} | "
            f"{cell('return')} | {cell('unmet_kwh')} | {cell('cost_eur_day')} |"
        )
    if family:
        lines.append("")
        lines.append("Paired Per-car PPO minus flat PPO on the same test days:")
        lines.append("")
        lines.append("| metric | median diff (Per-car − PPO) | p |")
        lines.append("|---|---|---|")
        for m, w in family.items():
            lines.append(f"| {m} | {w['median_diff']:+.3f} | {w['p_value']:.1g} |")
            t[f"percar_minus_ppo_{m}_median_diff"] = w["median_diff"]
            t[f"percar_minus_ppo_{m}_p"] = w["p_value"]
    note = (
        "\nMean and 95% bootstrap CI over seeds; val = best checkpoint of each seed on the 450 validation "
        "scenarios (selected on validation, so optimistic), test = the same checkpoint on the 460 test "
        "scenarios (C6). Rank by mean test return in results/tables/main_test.csv.\n"
    )
    _write(t, "\n".join(lines) + "\n" + note, "test_B")


def stress() -> None:
    base_rows, rows = {}, []
    for algo in OWN:
        for d in _seed_dirs(algo):
            p = d / "test_summary.json"
            if p.exists():
                base_rows[(algo, int(d.name[4:]))] = json.loads(p.read_text())
    stress_dir = RESULTS / "test" / "stress"
    names = sorted(p.name for p in stress_dir.iterdir() if p.is_dir()) if stress_dir.exists() else []
    if not names:
        raise SystemExit(
            "no results/test/stress/*: run scripts/stress_test.py --split test --allow-test --owner B"
        )
    for st in names:
        for algo in OWN:
            files = sorted((stress_dir / st).glob(f"{algo}_main_seed*.json"))
            if not files:
                continue
            s = pd.DataFrame([json.loads(f.read_text()) for f in files])
            s["seed"] = [int(f.stem.rsplit("seed", 1)[1]) for f in files]
            rec = {"stress": st, "method": plot_style.label(algo), "key": algo, "n_seeds": len(s)}
            for m in ("return", "unmet_kwh", "cost_eur_day", "jain"):
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = bootstrap_ci(s[m].to_numpy())
                delta = [
                    r[m] - base_rows[(algo, sd)][m]
                    for sd, r in zip(s["seed"], s.to_dict("records"))
                    if (algo, sd) in base_rows
                ]
                rec[f"d_{m}"], rec[f"d_{m}_lo"], rec[f"d_{m}_hi"] = bootstrap_ci(delta)
            rows.append(rec)
        for rule in ("llf",):
            p = stress_dir / st / f"{rule}.json"
            if p.exists():
                r = json.loads(p.read_text())
                base = json.loads((RESULTS / "test" / f"{rule}.json").read_text())
                rows.append({
                    "stress": st, "method": plot_style.label(rule), "key": rule, "n_seeds": 1,
                    **{m: r[m] for m in ("return", "unmet_kwh", "cost_eur_day", "jain")},
                    **{f"d_{m}": r[m] - base[m] for m in ("return", "unmet_kwh", "cost_eur_day", "jain")},
                })
    if not rows:
        raise SystemExit("no B stress JSON under results/test/stress/*/ppo_main_seed*.json")
    t = pd.DataFrame(rows)
    lines = [
        "| stress | method | seeds | return | Δ return vs test | unmet kWh | Δ unmet | cost €/day | Jain |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        def ci(m, d=2, rr=r):
            if rr["n_seeds"] == 1 or pd.isna(rr.get(f"{m}_lo")):
                return f"{rr[m]:.{d}f}"
            return f"{rr[m]:.{d}f} [{rr[f'{m}_lo']:.{d}f}, {rr[f'{m}_hi']:.{d}f}]"

        lines.append(
            f"| {r['stress']} | {r['method']} | {int(r['n_seeds'])} | {ci('return')} | {ci('d_return')} | "
            f"{ci('unmet_kwh')} | {ci('d_unmet_kwh')} | {ci('cost_eur_day')} | {ci('jain', 3)} |"
        )
    note = (
        "\nEach stress (eval/stress.py, sizes in configs/eval.yaml) applied to the 460 test days; "
        "Δ = stressed minus unstressed test result of the same seed "
        "(results/runs/*/main/seed*/test_summary.json). Mean and 95% bootstrap CI over seeds; "
        "LLF shown when present under the same stress.\n"
    )
    _write(t, "\n".join(lines) + "\n" + note, "stress_B")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("test-rows", "stress", "all"))
    p.add_argument("--ref", default="llf")
    args = p.parse_args(argv)
    if args.cmd in ("test-rows", "all"):
        test_rows(args.ref)
    if args.cmd in ("stress", "all"):
        stress()


if __name__ == "__main__":
    main()
