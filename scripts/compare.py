"""Merge results/{val,test}/*.json (and the run folders) into the main table with CIs, Pareto plot, paired tests.

Owner: C (task C2). Contracts: Team Playbook v2.1, Section 3.

    python scripts/compare.py --split val
    python scripts/compare.py --split test            # after the single test run (C6)

Reads (see faircharge/eval/methods.py):
    results/{split}/{stem}.json + {stem}_per_scenario.parquet      rules, MPC, oracle, pref-SAC grid points
    results/runs/{algo}/{tag}/seed{s}/{split}_summary.json + {split}_per_scenario.parquet   learned methods
    results/{split}/stress/{stress}/{stem}.json                    stress rows
Runs trained on the test fixture, and learned runs not scored by eval.evaluate, are skipped (and listed) so they
cannot reach a table.
Writes results/tables/main_{split}.csv and .md, paired_{split}.csv, stress_{split}.csv and
results/figures/pareto_{split}.png. Seeds are the unit for the confidence intervals, scenarios the unit for the
paired tests.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.eval import plot_style
from faircharge.eval.methods import FAMILIES, load_run_config
from faircharge.eval.pareto import plot_pareto
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.rl.callbacks import C_EVALUATE      # the evaluator name the harness writes for eval.evaluate
from faircharge.utils import io

METRICS = ("cost_eur_day", "cost_per_kwh", "unmet_kwh", "delivered_pct", "served95_pct", "urgent_served_pct",
           "jain", "gini", "min_served", "blocked", "peak_kw", "return")
SCENARIO_KEY = ["day", "thin_seed", "price_day"]
PAIRED_METRICS = ("return", "unmet_kwh", "cost_eur_day", "jain")
MAIN_TAGS = ("main", "rules", "pref")  # pref: pref-SAC at the main weights; plus MPC and the oracle, whatever tag D gives them
REFERENCE_METHODS = ("mpc", "oracle")   # matched by algo name: D must save them as algo "mpc" and "oracle"
ZOOM_OUT = ("mpc", "bc")                # left out of the Pareto zoom panel (far from the crowded corner)


# ----------------------------------------------------------------------------- reading
def _read_summary(path: Path) -> dict | None:
    summary = json.loads(path.read_text())
    return summary if isinstance(summary, dict) else None


def collect(results: Path, split: str, allow_fixture: bool = False) -> pd.DataFrame:
    """One row per (method, tag, seed): the summary keys plus `_table` (path of its per-scenario file).

    Left out, and listed in `df.attrs["skipped"]` as (file, reason), so nothing unreportable reaches a table:
      * a run whose config.yaml says data_source: fixture (training fell back to the small test data),
        and a result file that says so (allow_fixture=True keeps them, for smoke tests only);
      * a learned run whose summary was not made by eval.evaluate (the harness quick rollout has no
        per-scenario metric columns and is for learning curves only).
    """
    rows, skipped = [], []

    def is_fixture(source) -> bool:
        return source == "fixture" and not allow_fixture

    for path in sorted((results / split).glob("*.json")):
        s = _read_summary(path)
        if not s:
            continue
        if is_fixture(s.get("data_source")):
            skipped.append((str(path), "data_source: fixture"))
            continue
        s["_table"] = str(path.with_name(path.stem + "_per_scenario.parquet"))
        rows.append(s)
    for path in sorted((results / "runs").glob(f"*/*/seed*/{split}_summary.json")):
        s = _read_summary(path)
        if not s:
            continue
        if is_fixture(load_run_config(path.parent).get("data_source")):
            skipped.append((str(path), "run trained on data_source: fixture"))
            continue
        if s.get("evaluator") != C_EVALUATE:
            skipped.append((str(path), f"evaluator is {s.get('evaluator')!r}, not {C_EVALUATE!r}"))
            continue
        algo, tag, seed = path.parents[2].name, path.parents[1].name, int(path.parent.name.removeprefix("seed"))
        s.setdefault("algo", algo)
        s["algo"] = s["algo"] or algo
        s["tag"] = s.get("tag") or tag
        s["seed"] = seed if s.get("seed") is None else s["seed"]
        s["_table"] = str(path.parent / f"{split}_per_scenario.parquet")
        rows.append(s)
    df = pd.DataFrame(rows)
    df.attrs["skipped"] = skipped
    if df.empty:
        return df
    df["key"] = df["algo"].fillna(df["method"].astype(str).str.lower()).astype(str)
    df["seed"] = df["seed"].fillna(0).astype(int)
    return df


def main_rows(df: pd.DataFrame, tags=MAIN_TAGS) -> pd.DataFrame:
    keep = df["tag"].isin(tags) | df["key"].isin(REFERENCE_METHODS)
    return df[keep & ~df["tag"].astype(str).str.startswith("grid_")]


# ----------------------------------------------------------------------------- tables
def main_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per method: mean and 95% bootstrap CI over seeds for every metric (a single seed gives a point)."""
    out = []
    for key, g in rows.groupby("key", sort=False):
        rec = {"method": plot_style.label(key) if key in plot_style.LABELS else key, "key": key, "n_seeds": len(g)}
        for m in METRICS:
            if m in g:
                mean, lo, hi = bootstrap_ci(pd.to_numeric(g[m], errors="coerce").to_numpy())
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = mean, lo, hi
        out.append(rec)
    return pd.DataFrame(out)


DECIMALS = {"cost_per_kwh": 4, "jain": 3, "gini": 3, "min_served": 3}  # the rest: 2 decimals


def to_markdown(table: pd.DataFrame, metrics=METRICS) -> str:
    """'mean [lo, hi]' cells; a method with one seed shows the mean only (a deterministic rule, or one run).

    Decimals per metric come from DECIMALS (cost per kWh 4, Jain, Gini and min served 3, others 2).
    """
    head = ["method", "seeds", *metrics]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table.iterrows():
        cells = [str(r["method"]), str(int(r["n_seeds"]))]
        for m in metrics:
            if m not in r or pd.isna(r[m]):
                cells.append("-")
            elif r["n_seeds"] > 1:
                d = DECIMALS.get(m, 2)
                cells.append(f"{r[m]:.{d}f} [{r[m + '_lo']:.{d}f}, {r[m + '_hi']:.{d}f}]")
            else:
                cells.append(f"{r[m]:.{DECIMALS.get(m, 2)}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- paired tests
def scenario_means(rows: pd.DataFrame, key: str) -> pd.DataFrame | None:
    """Per-scenario metrics of one method, averaged over its seeds (so scenarios stay the paired unit)."""
    tables = []
    for path in rows.loc[rows["key"] == key, "_table"]:
        if Path(path).exists():
            tables.append(pd.read_parquet(path))
    if not tables:
        return None
    return pd.concat(tables).groupby(SCENARIO_KEY, sort=True)[list(PAIRED_METRICS)].mean()


def family_bests(rows: pd.DataFrame) -> dict[str, str]:
    """The method of each family (A-D) with the highest mean return."""
    best = {}
    for fam, members in FAMILIES.items():
        sub = rows[rows["key"].isin(members)]
        if len(sub):
            means = sub.groupby("key")["return"].mean()
            best[fam] = means.idxmax()
    return best


def paired_table(rows: pd.DataFrame, bests: dict[str, str] | None = None) -> pd.DataFrame:
    """Paired Wilcoxon tests of each family's best method vs. LLF, MPC and each other (Playbook 2.6).

    bests: family -> method, chosen beforehand (on validation for the test split, see run()); default: from rows.
    """
    bests = family_bests(rows) if bests is None else bests
    pairs = [(m, ref) for m in bests.values() for ref in ("llf", "mpc")]
    pairs += list(combinations(bests.values(), 2))
    out = []
    for a, b in pairs:
        ta, tb = scenario_means(rows, a), scenario_means(rows, b)
        if ta is None or tb is None:
            continue
        both = ta.index.intersection(tb.index)
        for metric in PAIRED_METRICS:
            res = paired_wilcoxon(ta.loc[both, metric].to_numpy(), tb.loc[both, metric].to_numpy())
            out.append({"a": a, "b": b, "metric": metric, **res})
    return pd.DataFrame(out, columns=["a", "b", "metric", "n", "median_diff", "statistic", "p_value"])


# ----------------------------------------------------------------------------- Pareto and stress
def pareto_points(df: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """The main-weight point of every method plus the weight-grid points (tags grid_wc..._wf...)."""
    pts = rows.groupby("key")[["cost_eur_day", "unmet_kwh", "jain"]].mean().reset_index().rename(
        columns={"key": "method"})
    pts["note"] = ""
    grid = df[df["tag"].astype(str).str.startswith("grid_")]
    if len(grid):
        g = grid.groupby(["key", "tag"])[["cost_eur_day", "unmet_kwh", "jain"]].mean().reset_index()
        g = g.rename(columns={"key": "method", "tag": "note"})
        g["note"] = g["note"].str.removeprefix("grid_")
        pts = pd.concat([pts, g], ignore_index=True)
    return pts[pts["method"].isin(plot_style.LABELS)].reset_index(drop=True)


def stress_table(results: Path, split: str, allow_fixture: bool = False) -> pd.DataFrame:
    rows = []
    for path in sorted((results / split / "stress").glob("*/*.json")):
        s = _read_summary(path)
        if s and (allow_fixture or s.get("data_source") != "fixture"):
            rows.append({"stress": path.parent.name, "method": s.get("algo") or s.get("method"),
                         "tag": s.get("tag"), "seed": s.get("seed"),
                         **{m: s.get(m) for m in ("cost_eur_day", "unmet_kwh", "delivered_pct", "jain", "return")}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- command line
def run(results: Path, split: str, tags=MAIN_TAGS, allow_fixture: bool = False) -> dict:
    df = collect(results, split, allow_fixture)
    skipped = df.attrs.get("skipped", [])
    for file, reason in skipped:
        print(f"[compare] skipped {file}: {reason}")
    if df.empty:
        raise SystemExit(f"no usable summaries under {results / split} or {results / 'runs'} "
                         f"({len(skipped)} skipped, see above)")
    rows = main_rows(df, tags)
    tables, figures = results / "tables", results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    table = main_table(rows)
    table.to_csv(tables / f"main_{split}.csv", index=False)
    (tables / f"main_{split}.md").write_text(to_markdown(table))
    # Each family's representative is chosen on validation, never on test (Playbook 2.6): the val summaries
    # were committed before the single test run, so the choice cannot depend on test results.
    bests = family_bests(rows if split == "val" else main_rows(collect(results, "val", allow_fixture), tags))
    print(f"[compare] family representatives (chosen on val): {bests}")
    paired = paired_table(rows, bests)
    paired.to_csv(tables / f"paired_{split}.csv", index=False)
    points = pareto_points(df, rows)
    zoom = [m for m in points["method"].unique() if m not in ZOOM_OUT] if len(points) else None
    fig = plot_pareto(points, figures / f"pareto_{split}.png", f"Cost vs. unmet energy ({split})",
                      zoom=zoom) if len(points) else None
    stress = stress_table(results, split, allow_fixture)
    if len(stress):
        stress.to_csv(tables / f"stress_{split}.csv", index=False)
    return {"main": table, "paired": paired, "points": points, "figure": fig, "stress": stress, "skipped": skipped}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--results", default=str(io.REPO_ROOT / "results"))
    ap.add_argument("--tags", nargs="*", default=list(MAIN_TAGS), help="run tags that form the main table")
    ap.add_argument("--allow-fixture", action="store_true",
                    help="keep runs and results made on the test fixture (smoke checks only, never for reporting)")
    args = ap.parse_args(argv)
    out = run(Path(args.results), args.split, tuple(args.tags), args.allow_fixture)
    print(to_markdown(out["main"], ("cost_eur_day", "unmet_kwh", "delivered_pct", "jain", "return")))
    print(f"paired tests: {len(out['paired'])} rows; Pareto points: {len(out['points'])}; figure: {out['figure']}")


if __name__ == "__main__":
    main()
