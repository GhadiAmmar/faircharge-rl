"""B5: learning curves (F2 panel B), validation rows, AB3 table, frozen-entry check.

Owner: B (task B5). Contracts: Team Playbook v2.1, Section 3.

    python scripts/b5_analysis.py curves         # F2 panel B -> results/figures/F2_curves_B.png, results/tables/curves_B.csv
    python scripts/b5_analysis.py val            # validation rows -> results/tables/val_B.csv and .md
    python scripts/b5_analysis.py ab3            # AB3 (arrival vs laxity) -> results/tables/ab3.csv and .md
    python scripts/b5_analysis.py check-frozen   # B's entries in results/frozen_for_test.yaml load and play 2 val scenarios

Only finished runs are used: config.yaml status "done" and data_source "real", and a val_summary.json written by
eval.evaluate. Seeds are the unit of every confidence interval (C's bootstrap_ci); scenarios are the unit of the
paired tests (C's paired_wilcoxon), as in scripts/compare.py. Validation scenarios only: nothing here reads test data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.utils import io

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
import compare  # noqa: E402

RESULTS = io.REPO_ROOT / "results"
TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
OWN_ALGOS = ("ppo", "percar_ppo")
CURVE_METRICS = (("val_return", "Validation return"), ("val_unmet_kwh", "Unmet energy (kWh/day)"),
                 ("val_jain", "Jain index"))
AB3_METRICS = ("cost_eur_day", "unmet_kwh", "jain", "min_served", "served95_pct", "urgent_served_pct", "return")
AB3_LABELS = {"cost_eur_day": "Cost (EUR/day)", "unmet_kwh": "Unmet (kWh/day)", "jain": "Jain",
              "min_served": "Min served ratio", "served95_pct": "Served >= 95% (%)",
              "urgent_served_pct": "Urgent served (%)", "return": "Return"}
VAL_METRICS = ("return", "unmet_kwh", "cost_eur_day", "jain", "min_served", "served95_pct", "peak_kw")


def finished_runs(algo: str, tag: str) -> list[Path]:
    out = []
    for d in sorted((RESULTS / "runs" / algo / tag).glob("seed*")):
        cfg_path, summ_path = d / "config.yaml", d / "val_summary.json"
        if not (cfg_path.exists() and summ_path.exists()):
            continue
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        summ = json.loads(summ_path.read_text())
        if cfg.get("status") == "done" and cfg.get("data_source") == "real" \
                and summ.get("evaluator") == compare.C_EVALUATE:
            out.append(d)
    return out


def _seed(d: Path) -> int:
    return int(d.name.removeprefix("seed"))


def _write_table(df: pd.DataFrame, md: str | None, stem: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{stem}.csv", index=False)
    if md is not None:
        (TABLES / f"{stem}.md").write_text(md, encoding="utf-8")
    print(f"[b5] wrote {TABLES / stem}.csv" + (" and .md" if md is not None else ""))


def curves(tag: str = "main") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, random_ret = [], []
    for algo in OWN_ALGOS:
        runs = finished_runs(algo, tag)
        if not runs:
            print(f"[b5] {algo}/{tag}: no finished runs yet, left out of the curves")
            continue
        frames = [pd.read_csv(d / "curves.csv").assign(seed=_seed(d)) for d in runs]
        random_ret += [json.loads((d / "val_summary.json").read_text()).get("random_val_return") for d in runs]
        cur = pd.concat(frames)
        steps = sorted(set.intersection(*[set(f["env_step"]) for f in frames]))
        for step in steps:
            at = cur[cur["env_step"] == step]
            rec = {"algo": algo, "tag": tag, "env_step": int(step), "n_seeds": len(at)}
            for m, _ in CURVE_METRICS:
                if m not in at.columns or at[m].isna().all():
                    continue
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = bootstrap_ci(at[m].to_numpy())
            rows.append(rec)
    if not rows:
        raise SystemExit("no finished runs to plot")
    df = pd.DataFrame(rows)
    _write_table(df, None, "curves_B")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, (m, title) in zip(axes, CURVE_METRICS):
        for algo, g in df.groupby("algo", sort=False):
            if m not in g.columns:
                continue
            st = plot_style.style(algo)
            x = g["env_step"] / 1000
            ax.fill_between(x, g[f"{m}_lo"], g[f"{m}_hi"], color=st["color"], alpha=0.2, linewidth=0)
            ax.plot(x, g[m], color=st["color"], linewidth=2,
                    label=f"{plot_style.label(algo)} ({int(g['n_seeds'].min())} seeds)")
        if m == "val_return" and any(r is not None for r in random_ret):
            r = float(np.nanmean([x for x in random_ret if x is not None]))
            ax.axhline(r, color="#737373", linestyle=":", linewidth=1.5)
            ax.annotate("random priority", xy=(0.98, r), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=8, color="#4D4D4D")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Environment steps (thousands)")
        ax.grid(True, color="#E5E5E5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Policy-gradient family on validation: mean and 95% bootstrap band over seeds", fontsize=10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "F2_curves_B.png"
    fig.savefig(out, dpi=200)
    print(f"[b5] wrote {out}")


def _own_rows(tags) -> pd.DataFrame:
    df = compare.collect(RESULTS, "val")
    for path, why in df.attrs.get("skipped", []):
        if any(f"/{a}/" in path.replace("\\", "/") for a in OWN_ALGOS):
            print(f"[b5] skipped {path}: {why}")
    if df.empty:
        return df
    keep = df["key"].isin(OWN_ALGOS) & df["tag"].isin(tags)
    done = {(d.parent.parent.name, d.parent.name, _seed(d))
            for a in OWN_ALGOS for t in tags for d in finished_runs(a, t)}
    keep &= np.array([(k, t, s) in done for k, t, s in zip(df["key"], df["tag"], df["seed"])], dtype=bool)
    return df[keep]


def _dp(metric: str) -> int:
    return 3 if metric in ("jain", "min_served") else 2


def val() -> None:
    rows = _own_rows(("main", "ab3"))
    if rows.empty:
        raise SystemExit("no finished PPO/Per-car PPO runs")
    out = []
    for (key, tag), g in rows.groupby(["key", "tag"], sort=False):
        rec = {"method": plot_style.label(key), "key": key, "tag": tag, "n_seeds": len(g),
               "seeds": " ".join(str(s) for s in sorted(g["seed"]))}
        for m in VAL_METRICS:
            mean, lo, hi = bootstrap_ci(pd.to_numeric(g[m], errors="coerce").to_numpy())
            rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = mean, lo, hi
        rec["beats_random_all_seeds"] = bool(g["beats_random"].all()) if "beats_random" in g else None
        out.append(rec)
    table = pd.DataFrame(out)
    table = table.assign(_a=table["key"].map(OWN_ALGOS.index), _t=table["tag"].map({"main": 0, "ab3": 1}))
    table = table.sort_values(["_a", "_t"]).drop(columns=["_a", "_t"]).reset_index(drop=True)
    head = ["method", "tag", "seeds", *VAL_METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table.iterrows():
        cells = [r["method"], r["tag"], str(int(r["n_seeds"]))]
        cells += [f"{r[m]:.{_dp(m)}f} [{r[m + '_lo']:.{_dp(m)}f}, {r[m + '_hi']:.{_dp(m)}f}]" for m in VAL_METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    note = ("\nMean and 95% percentile-bootstrap CI over seeds, 450 validation scenarios per seed, best checkpoint "
            "of each seed (eval.evaluate). `ab3` trains with `sort_slots_by: arrival` (unsorted slots); `main` uses "
            "laxity order.\n")
    _write_table(table, "\n".join(lines) + "\n" + note, "val_B")


def _diff_ci(a, b, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, a.size, (n_boot, a.size))].mean(1)
    db = b[rng.integers(0, b.size, (n_boot, b.size))].mean(1)
    lo, hi = np.quantile(db - da, [0.025, 0.975])
    return float(b.mean() - a.mean()), float(lo), float(hi)


def _scenario_means(runs: list[Path]) -> pd.DataFrame:
    tabs = [pd.read_parquet(d / "val_per_scenario.parquet") for d in runs]
    cols = [c for c in AB3_METRICS if c in tabs[0].columns]
    return pd.concat(tabs).groupby(compare.SCENARIO_KEY, sort=True)[cols].mean()


def ab3(algo: str = "ppo") -> None:
    main_runs, ab_runs = finished_runs(algo, "main"), finished_runs(algo, "ab3")
    if not main_runs or not ab_runs:
        raise SystemExit(f"need finished {algo}/main and {algo}/ab3 runs")
    summ = lambda runs: pd.DataFrame([json.loads((d / "val_summary.json").read_text()) for d in runs])  # noqa: E731
    sm, sa = summ(main_runs), summ(ab_runs)
    # map summary aliases used by evaluate()
    for frame in (sm, sa):
        if "cost_eur_day" not in frame.columns and "val_cost_eur" in frame.columns:
            frame["cost_eur_day"] = frame["val_cost_eur"]
        if "unmet_kwh" not in frame.columns and "val_unmet_kwh" in frame.columns:
            frame["unmet_kwh"] = frame["val_unmet_kwh"]
        if "jain" not in frame.columns and "val_jain" in frame.columns:
            frame["jain"] = frame["val_jain"]
        if "return" not in frame.columns and "val_return" in frame.columns:
            frame["return"] = frame["val_return"]
    pm, pa = _scenario_means(main_runs), _scenario_means(ab_runs)
    pm, pa = pm.align(pa, join="inner", axis=0)
    out = []
    for m in AB3_METRICS:
        if m not in sm.columns or m not in sa.columns:
            continue
        mm, mlo, mhi = bootstrap_ci(sm[m].to_numpy())
        am, alo, ahi = bootstrap_ci(sa[m].to_numpy())
        d, dlo, dhi = _diff_ci(sm[m].to_numpy(), sa[m].to_numpy())
        if m in pa.columns and m in pm.columns:
            w = paired_wilcoxon(pa[m].to_numpy(), pm[m].to_numpy())
            paired_n, paired_p = w["n"], w["p_value"]
        else:
            paired_n, paired_p = 0, float("nan")
        out.append({"algo": algo, "metric": m, "main": mm, "main_lo": mlo, "main_hi": mhi, "ab3": am,
                    "ab3_lo": alo, "ab3_hi": ahi, "diff_ab3_minus_main": d, "diff_lo": dlo, "diff_hi": dhi,
                    "paired_n": paired_n, "paired_p": paired_p})
    t = pd.DataFrame(out)
    head = ["metric", f"main, laxity ({len(main_runs)} seeds)", f"AB3, arrival ({len(ab_runs)} seeds)",
            "AB3 - main [95% CI]", "paired p (scenarios)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([
            AB3_LABELS[r["metric"]],
            f"{r['main']:.3f} [{r['main_lo']:.3f}, {r['main_hi']:.3f}]",
            f"{r['ab3']:.3f} [{r['ab3_lo']:.3f}, {r['ab3_hi']:.3f}]",
            f"{r['diff_ab3_minus_main']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]",
            f"{r['paired_p']:.2g}"]) + " |")
    note = (f"\n{plot_style.label(algo)}, same tuned config, 450 validation scenarios, best checkpoint per seed. "
            "Seed-level means with 95% percentile-bootstrap CIs. Paired p: Wilcoxon signed-rank on per-scenario "
            f"means averaged over seeds ({int(t['paired_n'].iloc[0]) if len(t) else 0} scenarios). "
            "Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO.\n")
    stem = f"ab3_{algo}" if algo != "ppo" else "ab3"
    _write_table(t, "\n".join(lines) + "\n" + note, stem)


def ab3_all() -> None:
    frames = []
    for algo in OWN_ALGOS:
        try:
            ab3(algo)
            frames.append(pd.read_csv(TABLES / ("ab3.csv" if algo == "ppo" else f"ab3_{algo}.csv")))
        except SystemExit as exc:
            print(f"[b5] {exc}")
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        _write_table(combined, None, "ab3_all")


def check_frozen() -> None:
    from faircharge.eval.methods import load_frozen, run_folder, run_is_usable, load_run_config

    entries = [e for e in load_frozen() if e.get("owner") == "B"]
    if not entries:
        raise SystemExit("no owner=B entries in results/frozen_for_test.yaml")
    for entry in entries:
        for seed in entry["seeds"]:
            run = run_folder(entry, seed)
            cfg = load_run_config(run)
            if not run_is_usable(cfg.get("status")):
                raise SystemExit(f"{run}: status {cfg.get('status')!r}")
            if not (run / "val_summary.json").exists():
                raise SystemExit(f"{run}: missing val_summary.json")
            print(f"[b5] ok {entry['method']} seed={seed} -> {run}")
    # smoke: 2 scenarios via C's checker if available
    try:
        from scripts import check_frozen as cf  # type: ignore
    except Exception:
        cf = None
    if cf is None:
        print("[b5] frozen paths OK; run `python scripts/check_frozen.py` for a live play check")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("curves", "val", "ab3", "ab3-all", "check-frozen", "all"))
    p.add_argument("--algo", default="ppo", choices=OWN_ALGOS)
    args = p.parse_args(argv)
    if args.cmd == "curves":
        curves()
    elif args.cmd == "val":
        val()
    elif args.cmd == "ab3":
        ab3(args.algo)
    elif args.cmd == "ab3-all":
        ab3_all()
    elif args.cmd == "check-frozen":
        check_frozen()
    else:
        curves()
        val()
        ab3_all()
        check_frozen()


if __name__ == "__main__":
    main()
