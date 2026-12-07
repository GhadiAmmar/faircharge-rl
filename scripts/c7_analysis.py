"""C7: report material for the off-policy actor-critic family (SAC, TD3, Pref-SAC).

Owner: C (task C7). Contracts: Team Playbook v2.1, Sections 2.6, 3 and 10.2.

    python scripts/c7_analysis.py curves      # F2 panel C -> results/figures/F2_curves_C.png, results/tables/curves_C.csv
    python scripts/c7_analysis.py pareto      # Pref-SAC front vs LP oracle on test
                                              #   -> results/figures/pref_front_vs_oracle_test.png,
                                              #      results/tables/pareto_grid_test.csv and .md
    python scripts/c7_analysis.py behaviour   # SAC / TD3 / Pref-SAC vs LLF on test, per scenario, per day and per car
                                              #   -> results/tables/behaviour_C.csv and .md
    python scripts/c7_analysis.py stress      # stress tests on test days (scripts/stress_test.py output) for SAC, TD3,
                                              #   Pref-SAC and LLF -> results/tables/stress_C.csv and .md
    python scripts/c7_analysis.py f2          # F2 assembled: every curves_{A,B,C,D}.csv, same axes -> results/figures/F2_curves.png
    python scripts/c7_analysis.py all

Reads committed files only (curves.csv, val/test summaries, per-scenario and per-car parquet files written by
the single test run C6). It never runs a policy, so it does not touch the test scenarios again.
Seeds are the unit of every confidence interval (C's bootstrap_ci); scenarios (n = 460) or days (n = 46) are the
unit of the paired tests (C's paired_wilcoxon).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.utils import io

RESULTS = io.REPO_ROOT / "results"
TABLES, FIGURES, TEST = RESULTS / "tables", RESULTS / "figures", RESULTS / "test"
OWN = (("sac", "main"), ("td3", "main"), ("pref_sac", "pref"))
CURVE_METRICS = (("val_return", "Validation return"), ("val_unmet_kwh", "Unmet energy (kWh/day)"),
                 ("val_jain", "Jain index"))
W_C, W_F = (0.5, 1.0, 2.0), (0.0, 0.5, 2.0)
SCEN = ["day", "thin_seed", "price_day"]


def _seed(d: Path) -> int:
    return int(d.name.removeprefix("seed"))


def finished_runs(algo: str, tag: str) -> list[Path]:
    out = []
    for d in sorted((RESULTS / "runs" / algo / tag).glob("seed*")):
        if not ((d / "config.yaml").exists() and (d / "val_summary.json").exists()):
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text()) or {}
        if cfg.get("status") == "done" and cfg.get("data_source") == "real":
            out.append(d)
    return out


def _write(df: pd.DataFrame, md: str | None, stem: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{stem}.csv", index=False)
    if md is not None:
        (TABLES / f"{stem}.md").write_text(md, encoding="utf-8")
    print(f"[c7] wrote {TABLES / stem}.csv" + (" and .md" if md is not None else ""))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ----------------------------------------------------------------------------- F2 panel C
def _f2_ylim() -> dict:
    """Same y-axes on every F2 panel (Playbook 10.2): the range of all curves_*.csv bands, with a 5% margin."""
    tabs = [pd.read_csv(f) for f in sorted(TABLES.glob("curves_*.csv"))]
    out = {}
    for m, _ in CURVE_METRICS:
        lo = min(float(t[f"{m}_lo"].min()) for t in tabs if f"{m}_lo" in t)
        hi = max(float(t[f"{m}_hi"].max()) for t in tabs if f"{m}_hi" in t)
        pad = 0.05 * (hi - lo)
        out[m] = (lo - pad, min(hi + pad, 1.0 + pad / 2) if m == "val_jain" else hi + pad)
    return out


F2_YLIM: dict = {}


def curves() -> None:
    plt = _plt()
    rows, random_ret = [], []
    for algo, tag in OWN:
        runs = finished_runs(algo, tag)
        frames = [pd.read_csv(d / "curves.csv").assign(seed=_seed(d)) for d in runs]
        random_ret += [json.loads((d / "val_summary.json").read_text()).get("random_val_return") for d in runs]
        cur = pd.concat(frames)
        steps = sorted(set.intersection(*[set(f["env_step"]) for f in frames]))
        for step in steps:
            at = cur[cur["env_step"] == step]
            rec = {"algo": algo, "tag": tag, "env_step": int(step), "n_seeds": len(at)}
            for m, _ in CURVE_METRICS:
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = bootstrap_ci(at[m].to_numpy())
            rows.append(rec)
    df = pd.DataFrame(rows)
    _write(df, None, "curves_C")
    F2_YLIM.update(_f2_ylim())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, (m, title) in zip(axes, CURVE_METRICS):
        for algo, g in df.groupby("algo", sort=False):
            st = plot_style.style(algo)
            x = g["env_step"] / 1000
            ax.fill_between(x, g[f"{m}_lo"], g[f"{m}_hi"], color=st["color"], alpha=0.2, linewidth=0)
            extra = " (main weights)" if algo == "pref_sac" else ""
            ax.plot(x, g[m], color=st["color"], linewidth=2,
                    label=f"{plot_style.label(algo)}{extra} ({int(g['n_seeds'].min())} seeds)")
        if m == "val_return":
            r = float(np.nanmean([v for v in random_ret if v is not None]))
            ax.axhline(r, color="#737373", linestyle=":", linewidth=1.5)
            ax.annotate("random action", xy=(0.98, r), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=8, color="#4D4D4D")
        ax.axvline(300, color="#BDBDBD", linestyle="--", linewidth=1)
        ax.set_ylim(*F2_YLIM[m])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Environment steps (thousands)")
        ax.grid(True, color="#E5E5E5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Off-policy actor-critic family on validation: mean and 95% bootstrap band over seeds "
                 "(dashed line: 300k main budget)", fontsize=10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "F2_curves_C.png"
    fig.savefig(out, dpi=200)
    print(f"[c7] wrote {out}")


# ----------------------------------------------------------------------------- F2 assembled
def f2() -> None:
    """F2: one row per family from results/tables/curves_{A,B,C,D}.csv, same axes in every panel."""
    plt = _plt()
    fams = {"A": "Value-based", "B": "Policy gradient", "C": "Off-policy actor-critic", "D": "Safe RL and imitation"}
    present = [k for k in fams if (TABLES / f"curves_{k}.csv").exists()]
    ylim = _f2_ylim()
    xmax = max(pd.read_csv(TABLES / f"curves_{k}.csv")["env_step"].max() for k in present) / 1000
    fig, axes = plt.subplots(len(present), 3, figsize=(12, 2.9 * len(present)), sharex=True,
                             constrained_layout=True, squeeze=False)
    for row, k in zip(axes, present):
        df = pd.read_csv(TABLES / f"curves_{k}.csv")
        for ax, (m, title) in zip(row, CURVE_METRICS):
            for algo, g in df.groupby("algo", sort=False):
                st = plot_style.style(algo)
                x = g["env_step"] / 1000
                ax.fill_between(x, g[f"{m}_lo"], g[f"{m}_hi"], color=st["color"], alpha=0.2, linewidth=0)
                extra = " (main weights)" if algo == "pref_sac" else ""
                ax.plot(x, g[m], color=st["color"], linewidth=2,
                        label=f"{plot_style.label(algo)}{extra} ({int(g['n_seeds'].min())} seeds)")
            ax.set_ylim(*ylim[m])
            ax.set_xlim(0, xmax)
            ax.axvline(300, color="#BDBDBD", linestyle="--", linewidth=1)
            ax.grid(True, color="#E5E5E5", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if k == present[0]:
                ax.set_title(title, fontsize=10)
        row[0].set_ylabel(fams[k], fontsize=9)
        row[0].legend(frameon=False, fontsize=7, loc="lower right")
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps (thousands)")
    fig.suptitle("F2: validation learning curves per family, mean and 95% bootstrap band over seeds "
                 "(same axes in every panel; dashed line: 300k main budget)", fontsize=10)
    out = FIGURES / "F2_curves.png"
    fig.savefig(out, dpi=200)
    print(f"[c7] wrote {out} (families: {', '.join(present)})")


# ----------------------------------------------------------------------------- Pref-SAC front vs oracle, test
def _name(wc: float, wf: float) -> str:
    return f"wc{wc:g}_wf{wf:g}"


def _oracle_file(wc: float, wf: float) -> Path:
    if (wc, wf) == (1.0, 0.5):
        return TEST / "oracle.json"
    return TEST / f"oracle_grid_{_name(wc, wf)}.json"


# label positions (cost, unmet) in the zoom panel, one free spot per point so no two labels overlap
ZOOM_LABEL = {(1.0, 0.0): (9.86, 2.05), (1.0, 0.5): (9.95, 2.30), (0.5, 0.0): (9.955, 2.00),
              (0.5, 0.5): (9.96, 1.70), (1.0, 2.0): (9.885, 1.05), (0.5, 2.0): (9.955, 1.10)}


def pareto() -> None:
    plt = _plt()
    rows = []
    for wc in W_C:
        for wf in W_F:
            files = sorted(TEST.glob(f"pref_sac_grid_{_name(wc, wf)}_seed*.json"))
            pref = pd.DataFrame([json.loads(f.read_text()) for f in files])
            ora = json.loads(_oracle_file(wc, wf).read_text())
            rec = {"w_c": wc, "w_f": wf, "n_seeds": len(pref)}
            for m in ("cost_eur_day", "unmet_kwh", "jain", "min_served", "delivered_pct"):
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = bootstrap_ci(pref[m].to_numpy())
                rec[f"oracle_{m}"] = float(ora[m])
            rows.append(rec)
    df = pd.DataFrame(rows)
    head = ["w_c", "w_f", "seeds", "Pref-SAC cost (EUR/day)", "oracle cost", "Pref-SAC unmet (kWh/day)",
            "oracle unmet", "Pref-SAC Jain", "oracle Jain", "Pref-SAC min served", "oracle min served"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        ci = lambda m, d: f"{r[m]:.{d}f} [{r[m + '_lo']:.{d}f}, {r[m + '_hi']:.{d}f}]"  # noqa: E731
        lines.append("| " + " | ".join([f"{r['w_c']:g}", f"{r['w_f']:g}", str(int(r["n_seeds"])),
                                        ci("cost_eur_day", 2), f"{r['oracle_cost_eur_day']:.2f}",
                                        ci("unmet_kwh", 2), f"{r['oracle_unmet_kwh']:.2f}",
                                        ci("jain", 3), f"{r['oracle_jain']:.3f}",
                                        ci("min_served", 3), f"{r['oracle_min_served']:.3f}"]) + " |")
    note = ("\nTest split (460 scenarios), single run C6. Pref-SAC: one network per seed (3 seeds, 600k steps), the "
            "weights (w_c, w_f) given as input; mean and 95% bootstrap CI over seeds. Oracle: D's LP with perfect "
            "foresight at the same weights (oracle.json at the main weights w_c = 1, w_f = 0.5). w_u = 6 throughout.\n")
    _write(df, "\n".join(lines) + "\n" + note, "pareto_grid_test")

    fig, (ax, inset) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    shades = {0.0: "#F0A06A", 0.5: "#D55E00", 2.0: "#8F3E00"}       # SAC family colours, light -> dark w_f
    for a in (ax, inset):
        for wf, marker in zip(W_F, ("o", "s", "^")):
            g = df[df["w_f"] == wf].sort_values("w_c")
            a.errorbar(g["cost_eur_day"], g["unmet_kwh"],
                       xerr=[g["cost_eur_day"] - g["cost_eur_day_lo"], g["cost_eur_day_hi"] - g["cost_eur_day"]],
                       yerr=[g["unmet_kwh"] - g["unmet_kwh_lo"], g["unmet_kwh_hi"] - g["unmet_kwh"]],
                       color=shades[wf], marker=marker, linestyle="-", linewidth=1.2, markersize=6, capsize=2,
                       label=f"Pref-SAC, w_f = {wf:g} (w_c = 2, 1, 0.5 left to right)")
            for _, r in g.iterrows():
                if a is ax and r["w_c"] == 2.0:
                    a.annotate(f"w_c={r['w_c']:g}", (r["cost_eur_day"], r["unmet_kwh"]), textcoords="offset points",
                               xytext=(4, 4), fontsize=6.5, color="#4D4D4D")
                elif a is inset and r["w_c"] < 2.0:
                    a.annotate(f"w_c={r['w_c']:g}, w_f={wf:g}", (r["cost_eur_day"], r["unmet_kwh"]),
                               xytext=ZOOM_LABEL[(r["w_c"], wf)], textcoords="data", fontsize=7, color="#4D4D4D",
                               arrowprops={"arrowstyle": "-", "color": "#9E9E9E", "linewidth": 0.6})
        a.scatter(df["oracle_cost_eur_day"].iloc[:1], df["oracle_unmet_kwh"].iloc[:1], marker="*", s=180,
                  color="black", zorder=5, label="LP oracle, all 9 weights (same point)")
        for key in ("llf", "sac", "td3"):
            if key == "llf":
                j = json.loads((TEST / "llf.json").read_text())
                x, y = j["cost_eur_day"], j["unmet_kwh"]
            else:
                s = pd.DataFrame([json.loads((d / "test_summary.json").read_text())
                                  for d in finished_runs(key, "main")])
                x, y = s["cost_eur_day"].mean(), s["unmet_kwh"].mean()
            a.scatter([x], [y], marker="D", s=40, color=plot_style.style(key)["color"], edgecolor="black",
                      linewidth=0.6, zorder=4, label=f"{plot_style.label(key)} (main weights)")
        a.grid(True, color="#E5E5E5", linewidth=0.8)
    inset.set_xlim(9.84, 10.0)
    inset.set_ylim(0.2, 3.5)
    inset.set_title("Zoom on the grey box (w_c = 0.5 and 1)", fontsize=10)
    inset.set_xlabel("Energy cost (EUR/day)")
    inset.spines[["top", "right"]].set_visible(False)
    ax.indicate_inset_zoom(inset, edgecolor="#737373")
    ax.set_xlabel("Energy cost (EUR/day)")
    ax.set_ylabel("Unmet energy (kWh/day)")
    ax.set_title("Pref-SAC front vs. LP oracle on test (mean, 95% CI over 3 seeds)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.42))
    out = FIGURES / "pref_front_vs_oracle_test.png"
    fig.savefig(out, dpi=200)
    print(f"[c7] wrote {out}")


# ----------------------------------------------------------------------------- behaviour vs LLF
def _scen_mean(files: list[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in files]).groupby(SCEN, sort=True).mean(numeric_only=True)


def behaviour() -> None:
    llf = pd.read_parquet(TEST / "llf_per_scenario.parquet").set_index(SCEN).sort_index()
    llf_car = pd.read_parquet(TEST / "percar" / "llf.parquet")
    out = []
    for algo, tag, src in (("sac", "main", "runs"), ("td3", "main", "runs"), ("pref_sac", "pref", "runs")):
        runs = finished_runs(algo, tag)
        per_seed = {_seed(d): pd.read_parquet(d / "test_per_scenario.parquet").set_index(SCEN).sort_index()
                    for d in runs}
        m = pd.concat(per_seed.values()).groupby(level=SCEN).mean().sort_index()
        m, l2 = m.align(llf, join="inner", axis=0)
        rec = {"method": plot_style.label(algo), "n_seeds": len(runs), "n_scenarios": len(m)}
        # how often a seed plays a scenario exactly like LLF (same return to 1e-6)
        same = [float((np.abs(s.loc[l2.index, "return"] - l2["return"]) < 1e-6).mean() * 100)
                for s in per_seed.values()]
        rec["pct_scen_same_return_as_llf"], rec["pct_same_lo"], rec["pct_same_hi"] = bootstrap_ci(same)
        better = [float((s.loc[l2.index, "return"] > l2["return"] + 1e-6).mean() * 100) for s in per_seed.values()]
        rec["pct_scen_better_than_llf"], rec["pct_better_lo"], rec["pct_better_hi"] = bootstrap_ci(better)
        # paired tests, scenarios and days
        for metric in ("return", "unmet_kwh"):
            t = paired_wilcoxon(m[metric].to_numpy(), l2[metric].to_numpy())
            rec[f"{metric}_scen_median_diff"], rec[f"{metric}_scen_p"] = t["median_diff"], t["p_value"]
            md, ld = m.groupby(level="day")[metric].mean(), l2.groupby(level="day")[metric].mean()
            td = paired_wilcoxon(md.to_numpy(), ld.to_numpy())
            rec[f"{metric}_day_n"], rec[f"{metric}_day_median_diff"], rec[f"{metric}_day_p"] = \
                td["n"], td["median_diff"], td["p_value"]
        rec["days_worse_return_than_llf"] = int((m.groupby(level="day")["return"].mean()
                                                 < l2.groupby(level="day")["return"].mean() - 1e-6).sum())
        # per car: where the unmet energy goes (urgent = laxity on arrival under 2 h)
        cars = pd.concat([pd.read_parquet(TEST / "percar" / f"{algo}_{tag}_seed{_seed(d)}.parquet").assign(seed=_seed(d))
                          for d in runs])
        cars["unmet"] = (cars["req_kwh"] - cars["delivered_kwh"]).clip(lower=0)
        ok = cars[~cars["blocked"].astype(bool)]
        tot = ok.groupby("seed")["unmet"].sum()
        urg = ok[ok["urgent"].astype(bool)].groupby("seed")["unmet"].sum().reindex(tot.index, fill_value=0)
        rec["urgent_share_of_unmet_pct"], rec["urg_lo"], rec["urg_hi"] = bootstrap_ci((urg / tot * 100).to_numpy())
        rec["cars_below_95pct_per_seed"], _, _ = bootstrap_ci(
            ok.groupby("seed")["served_ratio"].apply(lambda s: float((s < 0.95).sum())).to_numpy())
        out.append(rec)
    lc = llf_car[~llf_car["blocked"].astype(bool)].copy()
    lc["unmet"] = (lc["req_kwh"] - lc["delivered_kwh"]).clip(lower=0)
    out.append({"method": "LLF", "n_seeds": 1, "n_scenarios": len(llf),
                "urgent_share_of_unmet_pct": float(lc.loc[lc["urgent"].astype(bool), "unmet"].sum()
                                                   / lc["unmet"].sum() * 100),
                "cars_below_95pct_per_seed": float((lc["served_ratio"] < 0.95).sum())})
    df = pd.DataFrame(out)
    head = ["method", "scenarios equal to LLF (%)", "scenarios better than LLF (%)",
            "return diff vs LLF, median (scen p / day p)", "days worse than LLF (of 46)",
            "urgent cars' share of unmet energy (%)", "cars served < 95% (of all test cars)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        if r["method"] == "LLF":
            lines.append(f"| LLF | - | - | - | - | {r['urgent_share_of_unmet_pct']:.1f} | "
                         f"{r['cars_below_95pct_per_seed']:.0f} |")
            continue
        lines.append(
            f"| {r['method']} | {r['pct_scen_same_return_as_llf']:.1f} [{r['pct_same_lo']:.1f}, {r['pct_same_hi']:.1f}] | "
            f"{r['pct_scen_better_than_llf']:.1f} [{r['pct_better_lo']:.1f}, {r['pct_better_hi']:.1f}] | "
            f"{r['return_scen_median_diff']:.3f} ({r['return_scen_p']:.1e} / {r['return_day_p']:.1e}) | "
            f"{int(r['days_worse_return_than_llf'])} | "
            f"{r['urgent_share_of_unmet_pct']:.1f} [{r['urg_lo']:.1f}, {r['urg_hi']:.1f}] | "
            f"{r['cars_below_95pct_per_seed']:.0f} |")
    note = ("\nTest split, single run C6, main weights (Pref-SAC at w_c = 1, w_f = 0.5). Percentages per seed, then "
            "mean and 95% bootstrap CI over seeds. Paired Wilcoxon tests on the seed-mean of each scenario (n = 460) "
            "and of each day (n = 46, the 10 thinning seeds of a day averaged). Per-car columns use "
            "results/test/percar/ (blocked arrivals excluded); urgent = laxity on arrival under 2 h; the last column "
            "is a mean over seeds.\n")
    _write(df, "\n".join(lines) + "\n" + note, "behaviour_C")


# ----------------------------------------------------------------------------- stress tests
STRESSES = ("arrivals_x1.5", "limit_35kw", "price_spikes", "perfect_departures", "noisy_departures")


def stress() -> None:
    base = {"SAC": ("sac", "main"), "TD3": ("td3", "main"), "Pref-SAC": ("pref_sac", "pref")}
    rows = []
    for st in ("none", *STRESSES):
        for method, (algo, tag) in base.items():
            if st == "none":
                files = [d / "test_summary.json" for d in finished_runs(algo, tag)]
            else:
                files = sorted((TEST / "stress" / st).glob(f"{algo}_{tag}_seed*.json"))
            if not files:
                continue
            df = pd.DataFrame([json.loads(f.read_text()) for f in files])
            rec = {"stress": st, "method": method, "n_seeds": len(df)}
            for m in ("return", "unmet_kwh", "cost_eur_day", "jain", "urgent_served_pct", "peak_kw"):
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = bootstrap_ci(df[m].to_numpy())
            rows.append(rec)
        f = TEST / "llf.json" if st == "none" else TEST / "stress" / st / "llf.json"
        if f.exists():
            j = json.loads(f.read_text())
            rows.append({"stress": st, "method": "LLF", "n_seeds": 1,
                         **{m: float(j[m]) for m in ("return", "unmet_kwh", "cost_eur_day", "jain",
                                                     "urgent_served_pct", "peak_kw")}})
    df = pd.DataFrame(rows)
    head = ["stress", "method", "seeds", "return", "unmet (kWh/day)", "cost (EUR/day)", "Jain", "urgent served (%)",
            "peak (kW)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        def c(m, d):
            if r["n_seeds"] == 1 or pd.isna(r.get(f"{m}_lo")):
                return f"{r[m]:.{d}f}"
            return f"{r[m]:.{d}f} [{r[m + '_lo']:.{d}f}, {r[m + '_hi']:.{d}f}]"
        lines.append("| " + " | ".join([r["stress"], r["method"], str(int(r["n_seeds"])), c("return", 2),
                                        c("unmet_kwh", 2), c("cost_eur_day", 2), c("jain", 3),
                                        c("urgent_served_pct", 2), c("peak_kw", 2)]) + " |")
    note = ("\nTest days (460 scenarios), after the single test run C6; stress = none is the C6 result. Each method "
            "uses the env settings it was trained with; Pref-SAC at the main weights. Mean and 95% bootstrap CI "
            "over seeds. Files: results/test/stress/{stress}/{algo}_{tag}_seed{s}.json and llf.json "
            "(scripts/stress_test.py, sizes in configs/eval.yaml).\n")
    _write(df, "\n".join(lines) + "\n" + note, "stress_C")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["curves", "pareto", "behaviour", "stress", "f2", "all"])
    a = p.parse_args(argv)
    for name, fn in (("curves", curves), ("pareto", pareto), ("behaviour", behaviour), ("stress", stress), ("f2", f2)):
        if a.what in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
