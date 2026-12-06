"""A5: learning curves (F2 panel A), validation rows, AB1 table, D3QN rule-choice map (F4), frozen-entry check.

Owner: A (task A5). Contracts: Team Playbook v2.1, Section 3.

    python scripts/a5_analysis.py curves         # F2 panel A  -> results/figures/F2_curves_A.png, results/tables/curves_A.csv
    python scripts/a5_analysis.py val            # validation rows -> results/tables/val_A.csv and .md
    python scripts/a5_analysis.py ab1            # AB1 (w_f = 0 vs main) -> results/tables/ab1.csv and .md
    python scripts/a5_analysis.py rulemap        # F4 -> results/figures/F4_rule_choice_d3qn.png, results/tables/rule_choice_d3qn_*.csv
    python scripts/a5_analysis.py check-frozen   # A's entries in results/frozen_for_test.yaml load and play 2 validation scenarios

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
import compare  # noqa: E402  (C's script: reuse its reading rules and table format)

RESULTS = io.REPO_ROOT / "results"
TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
OWN_ALGOS = ("d3qn", "qrdqn")
CURVE_METRICS = (("val_return", "Validation return"), ("val_unmet_kwh", "Unmet energy (kWh/day)"),
                 ("val_jain", "Jain index"))
AB1_METRICS = ("cost_eur_day", "unmet_kwh", "jain", "min_served", "served95_pct", "urgent_served_pct")
AB1_LABELS = {"cost_eur_day": "Cost (EUR/day)", "unmet_kwh": "Unmet (kWh/day)", "jain": "Jain",
              "min_served": "Min served ratio", "served95_pct": "Served >= 95% (%)",
              "urgent_served_pct": "Urgent served (%)"}
VAL_METRICS = ("return", "unmet_kwh", "cost_eur_day", "jain", "min_served", "served95_pct", "peak_kw")


# ----------------------------------------------------------------------------- finished runs
def finished_runs(algo: str, tag: str) -> list[Path]:
    """Seed folders of algo/tag whose training finished on real data and was scored by eval.evaluate."""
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
    print(f"[a5] wrote {TABLES / stem}.csv" + (" and .md" if md is not None else ""))


# ----------------------------------------------------------------------------- F2 panel A
def curves(tag: str = "main") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, random_ret = [], []
    for algo in OWN_ALGOS:
        runs = finished_runs(algo, tag)
        if not runs:
            print(f"[a5] {algo}/{tag}: no finished runs yet, left out of the curves")
            continue
        frames = [pd.read_csv(d / "curves.csv").assign(seed=_seed(d)) for d in runs]
        random_ret += [json.loads((d / "val_summary.json").read_text()).get("random_val_return") for d in runs]
        cur = pd.concat(frames)
        steps = sorted(set.intersection(*[set(f["env_step"]) for f in frames]))   # steps every seed has
        for step in steps:
            at = cur[cur["env_step"] == step]
            rec = {"algo": algo, "tag": tag, "env_step": int(step), "n_seeds": len(at)}
            for m, _ in CURVE_METRICS:
                rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = bootstrap_ci(at[m].to_numpy())
            rows.append(rec)
    if not rows:
        raise SystemExit("no finished runs to plot")
    df = pd.DataFrame(rows)
    _write_table(df, None, "curves_A")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, (m, title) in zip(axes, CURVE_METRICS):
        for algo, g in df.groupby("algo", sort=False):
            st = plot_style.style(algo)
            x = g["env_step"] / 1000
            ax.fill_between(x, g[f"{m}_lo"], g[f"{m}_hi"], color=st["color"], alpha=0.2, linewidth=0)
            ax.plot(x, g[m], color=st["color"], linewidth=2,
                    label=f"{plot_style.label(algo)} ({int(g['n_seeds'].min())} seeds)")
        if m == "val_return" and any(r is not None for r in random_ret):
            r = float(np.nanmean([x for x in random_ret if x is not None]))
            ax.axhline(r, color="#737373", linestyle=":", linewidth=1.5)
            ax.annotate("random meta action", xy=(0.98, r), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=8, color="#4D4D4D")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Environment steps (thousands)")
        ax.grid(True, color="#E5E5E5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Value-based family on validation: mean and 95% bootstrap band over seeds", fontsize=10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "F2_curves_A.png"
    fig.savefig(out, dpi=200)
    print(f"[a5] wrote {out}")


# ----------------------------------------------------------------------------- validation rows
def _own_rows(tags) -> pd.DataFrame:
    df = compare.collect(RESULTS, "val")
    for path, why in df.attrs.get("skipped", []):
        if any(f"{a}" in path for a in OWN_ALGOS):
            print(f"[a5] skipped {path}: {why}")
    if df.empty:
        return df
    keep = df["key"].isin(OWN_ALGOS) & df["tag"].isin(tags)
    # only runs that finished (a run still training has no val_summary.json yet, but be explicit)
    done = {(d.parent.parent.name, d.parent.name, _seed(d)) for a in OWN_ALGOS for t in tags for d in finished_runs(a, t)}
    keep &= np.array([(k, t, s) in done for k, t, s in zip(df["key"], df["tag"], df["seed"])], dtype=bool)
    return df[keep]


def val() -> None:
    rows = _own_rows(("main", "ab1"))
    if rows.empty:
        raise SystemExit("no finished D3QN/QR-DQN runs")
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
    table = table.assign(_a=table["key"].map(OWN_ALGOS.index), _t=table["tag"].map({"main": 0, "ab1": 1}))
    table = table.sort_values(["_a", "_t"]).drop(columns=["_a", "_t"]).reset_index(drop=True)
    head = ["method", "tag", "seeds", *VAL_METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table.iterrows():
        cells = [r["method"], r["tag"], str(int(r["n_seeds"]))]
        cells += [f"{r[m]:.{_dp(m)}f} [{r[m + '_lo']:.{_dp(m)}f}, {r[m + '_hi']:.{_dp(m)}f}]" for m in VAL_METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    note = ("\nMean and 95% percentile-bootstrap CI over seeds, 450 validation scenarios per seed, best checkpoint "
            "of each seed (eval.evaluate). `return` of the ab1 rows uses w_f = 0, so compare ab1 on cost, unmet "
            "and Jain, not on return.\n")
    _write_table(table, "\n".join(lines) + "\n" + note, "val_A")


def _dp(metric: str) -> int:
    return 3 if metric in ("jain", "min_served") else 2


# ----------------------------------------------------------------------------- AB1
def _diff_ci(a, b, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """mean(b) - mean(a) with a 95% bootstrap CI, resampling the seeds of each group independently."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, a.size, (n_boot, a.size))].mean(1)
    db = b[rng.integers(0, b.size, (n_boot, b.size))].mean(1)
    lo, hi = np.quantile(db - da, [0.025, 0.975])
    return float(b.mean() - a.mean()), float(lo), float(hi)


def _scenario_means(runs: list[Path]) -> pd.DataFrame:
    tabs = [pd.read_parquet(d / "val_per_scenario.parquet") for d in runs]
    return pd.concat(tabs).groupby(compare.SCENARIO_KEY, sort=True)[list(AB1_METRICS)].mean()


def ab1(algo: str = "d3qn") -> None:
    main_runs, ab_runs = finished_runs(algo, "main"), finished_runs(algo, "ab1")
    if not main_runs or not ab_runs:
        raise SystemExit(f"need finished {algo}/main and {algo}/ab1 runs")
    summ = lambda runs: pd.DataFrame([json.loads((d / "val_summary.json").read_text()) for d in runs])  # noqa: E731
    sm, sa = summ(main_runs), summ(ab_runs)
    pm, pa = _scenario_means(main_runs), _scenario_means(ab_runs)
    pm, pa = pm.align(pa, join="inner", axis=0)
    out = []
    for m in AB1_METRICS:
        mm, mlo, mhi = bootstrap_ci(sm[m].to_numpy())
        am, alo, ahi = bootstrap_ci(sa[m].to_numpy())
        d, dlo, dhi = _diff_ci(sm[m].to_numpy(), sa[m].to_numpy())
        w = paired_wilcoxon(pa[m].to_numpy(), pm[m].to_numpy())
        out.append({"metric": m, "main": mm, "main_lo": mlo, "main_hi": mhi, "ab1": am, "ab1_lo": alo,
                    "ab1_hi": ahi, "diff_ab1_minus_main": d, "diff_lo": dlo, "diff_hi": dhi,
                    "paired_n": w["n"], "paired_median_diff": w["median_diff"], "paired_p": w["p_value"]})
    t = pd.DataFrame(out)
    head = ["metric", f"main, w_f = 0.5 ({len(main_runs)} seeds)", f"AB1, w_f = 0 ({len(ab_runs)} seeds)",
            "AB1 - main [95% CI]", "paired p (scenarios)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([
            AB1_LABELS[r["metric"]],
            f"{r['main']:.3f} [{r['main_lo']:.3f}, {r['main_hi']:.3f}]",
            f"{r['ab1']:.3f} [{r['ab1_lo']:.3f}, {r['ab1_hi']:.3f}]",
            f"{r['diff_ab1_minus_main']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]",
            f"{r['paired_p']:.2g}"]) + " |")
    note = (f"\n{plot_style.label(algo)}, same tuned config, 450 validation scenarios, best checkpoint per seed. "
            "Seed-level means with 95% percentile-bootstrap CIs (the difference resamples the seeds of each group "
            "independently). Paired p: Wilcoxon signed-rank test on the per-scenario values averaged over seeds "
            f"({int(t['paired_n'].iloc[0])} scenarios). Return is not compared because the two rewards differ.\n")
    _write_table(t, "\n".join(lines) + "\n" + note, "ab1")


# ----------------------------------------------------------------------------- F4 rule-choice map
def _meta_labels() -> list[str]:
    from faircharge.env.ev_env import META_BUDGETS, META_RULES
    names = {"llf": "LLF", "edf": "EDF", "least_served": "least served", "largest_need": "largest need"}
    return ["pause"] + [f"{names.get(r, r)} {int(b * 100)}%" for r in META_RULES for b in META_BUDGETS]


def _env_for(run_dir: Path, sessions, prices):
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.methods import env_config_of_run
    cfg = env_config_of_run(run_dir)
    return cfg, EVChargeEnv(cfg, sessions, prices, "val", action_mode="meta")


def rulemap(algo: str = "d3qn", tag: str = "main", seeds=None, max_scenarios: int | None = None) -> None:
    import torch
    from faircharge.env import obs as O
    from faircharge.eval.methods import scenarios_for
    from faircharge.rl.registry import load_policy

    torch.set_num_threads(1)
    runs = [d for d in finished_runs(algo, tag) if seeds is None or _seed(d) in seeds]
    if not runs:
        raise SystemExit(f"no finished {algo}/{tag} runs")
    sessions, prices, source = io.load_data("real")
    scenarios, scen_source = scenarios_for("val", sessions, prices)
    scenarios = scenarios[:max_scenarios] if max_scenarios else scenarios
    print(f"[a5] rule-choice map: {algo}/{tag} seeds {[_seed(d) for d in runs]}, {len(scenarios)} scenarios ({scen_source})")
    recs = []
    for d in runs:
        policy = load_policy(d)
        cfg, env = _env_for(d, sessions, prices)
        w = (cfg.w_c, cfg.w_u, cfg.w_f)
        for i, sc in enumerate(scenarios):
            obs, _ = env.reset(seed=0, options={"scenario": sc, "weights": w})
            done = False
            while not done:
                t = env.t
                a = int(np.asarray(policy(obs, env)).reshape(-1)[0])
                recs.append((_seed(d), i, t, int(t * cfg.dt_h), float(obs[O.PRICE_RANK_IN_DAY]),
                             int(round(float(obs[O.OCCUPANCY]) * O.N_SLOTS)), a))
                obs, _, terminated, truncated, _ = env.step(a)
                done = bool(terminated or truncated)
        print(f"[a5]   seed {_seed(d)} done")
    log = pd.DataFrame(recs, columns=["seed", "scenario", "t", "hour", "price_rank_in_day", "n_cars", "action"])
    labels = _meta_labels()
    active = log[log["n_cars"] > 0].copy()            # with no car present every action does the same: nothing
    active["price_quartile"] = np.minimum((active["price_rank_in_day"] * 4).astype(int), 3) + 1

    def shares(by: str) -> pd.DataFrame:
        c = active.groupby([by, "action"]).size().unstack(fill_value=0).reindex(columns=range(len(labels)), fill_value=0)
        s = c.div(c.sum(axis=1), axis=0)
        s.columns = labels
        s.insert(0, "n_steps", c.sum(axis=1))
        return s

    by_hour, by_q = shares("hour"), shares("price_quartile")
    TABLES.mkdir(parents=True, exist_ok=True)
    log.to_parquet(TABLES / f"rule_choice_{algo}_log.parquet", index=False)
    by_hour.to_csv(TABLES / f"rule_choice_{algo}_by_hour.csv")
    by_q.to_csv(TABLES / f"rule_choice_{algo}_by_price_quartile.csv")
    print(f"[a5] wrote {TABLES}/rule_choice_{algo}_log.parquet, _by_hour.csv, _by_price_quartile.csv")
    _plot_rulemap(algo, by_hour, by_q, labels, len(runs), len(scenarios))
    _describe(active, labels)


def _plot_rulemap(algo, by_hour, by_q, labels, n_seeds, n_scen) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    min_steps = 0.005 * by_hour["n_steps"].sum()      # hours with under 0.5% of the active steps are greyed out
    hours = pd.DataFrame(index=range(24)).join(by_hour)
    H = np.array(hours[labels].to_numpy(dtype=float).T, copy=True)
    H[:, (hours["n_steps"].fillna(0) < min_steps).to_numpy()] = np.nan
    Q = np.array(by_q[labels].to_numpy(dtype=float).T, copy=True)
    vmax = float(np.nanmax([np.nanmax(H), np.nanmax(Q)]))
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad("#F2F2F2")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6), width_ratios=[24, 6], constrained_layout=True)
    im = a1.imshow(H, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    a1.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    a1.set_xlabel("Hour of day (start of the 15-min step)")
    a1.set_title("(a) By hour of day", fontsize=10, loc="left")
    a2.imshow(Q, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    a2.set_xticks(range(4), ["Q1\ncheapest", "Q2", "Q3", "Q4\npriciest"])
    a2.set_xlabel("Price quartile within the day")
    a2.set_title("(b) By price", fontsize=10, loc="left")
    for ax in (a1, a2):
        ax.set_yticks(range(len(labels)), labels if ax is a1 else [])
        for y in (0.5, 4.5, 8.5, 12.5):                 # separate pause and the four rules
            ax.axhline(y, color="white", linewidth=2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=[a1, a2], shrink=0.8, pad=0.01)
    cb.set_label("Share of steps in the column")
    cb.outline.set_visible(False)
    fig.suptitle(f"{plot_style.label(algo)} rule-choice map on validation ({n_seeds} seeds x {n_scen} scenarios, "
                 "steps with at least one car present; grey: under 0.5% of steps)", fontsize=10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"F4_rule_choice_{algo}.png"
    fig.savefig(out, dpi=200)
    print(f"[a5] wrote {out}")


def _describe(active: pd.DataFrame, labels: list[str]) -> None:
    """Numbers to write the two sentences per pattern from."""
    from faircharge.env.ev_env import META_BUDGETS, META_RULES
    a = active["action"].to_numpy()
    rule = np.where(a == 0, "pause", np.array(["pause", *[r for r in META_RULES for _ in META_BUDGETS]])[a])
    budget = np.where(a == 0, 0.0, np.array([0.0, *[b for _ in META_RULES for b in META_BUDGETS]])[a])
    df = active.assign(rule=rule, budget=budget)
    print("\n[a5] overall action shares (active steps):")
    print(df["action"].map(dict(enumerate(labels))).value_counts(normalize=True).head(8).round(3).to_string())
    for by in ("hour", "price_quartile"):
        g = df.groupby(by)
        rules = df.groupby([by, "rule"]).size().unstack(fill_value=0)
        summ = pd.concat([g.size().rename("n_steps"), g["budget"].mean().rename("mean_budget"),
                          rules.div(rules.sum(axis=1), axis=0)], axis=1)
        print(f"\n[a5] by {by}: rule shares and mean budget (fraction of 50 kW)")
        print(summ.round(3).to_string())


# ----------------------------------------------------------------------------- frozen entries
def check_frozen(n_scenarios: int = 2) -> None:
    import torch
    from faircharge.eval.evaluate import evaluate
    from faircharge.eval.methods import env_config_of_run, load_entry_policy, load_frozen, run_folder, scenarios_for
    from faircharge.env.ev_env import EVChargeEnv

    torch.set_num_threads(1)
    entries = [e for e in load_frozen() if e.get("owner") == "A"]
    if not entries:
        raise SystemExit("no owner-A entries in results/frozen_for_test.yaml")
    sessions, prices, _ = io.load_data("real")
    scenarios, _ = scenarios_for("val", sessions, prices)
    ok = True
    for e in entries:
        for s in e["seeds"]:
            d = run_folder(e, s)
            cfg_path = d / "config.yaml"
            status = (yaml.safe_load(cfg_path.read_text()) or {}).get("status") if cfg_path.exists() else "missing"
            if status != "done":
                print(f"[a5] {e['method']} seed {s}: run status {status!r} -> not loadable yet")
                ok = False
                continue
            policy, mode = load_entry_policy(e, s)
            cfg = env_config_of_run(d)
            env = EVChargeEnv(cfg, sessions, prices, "val", action_mode=mode)
            _, summ = evaluate(lambda o, en: policy(o, en), scenarios[:n_scenarios], cfg, mode, e["method"], env=env)
            print(f"[a5] {e['method']} seed {s}: loads, {n_scenarios} validation scenarios, return {summ['return']:.3f}, "
                  f"peak {summ.get('peak_kw', float('nan')):.1f} kW")
    print("[a5] all A entries load" if ok else "[a5] some A entries are not ready")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("curves")
    sub.add_parser("val")
    sub.add_parser("ab1")
    r = sub.add_parser("rulemap")
    r.add_argument("--seeds", type=int, nargs="*", default=None)
    r.add_argument("--max-scenarios", type=int, default=None, help="smoke checks only")
    sub.add_parser("check-frozen")
    args = p.parse_args(argv)
    if args.cmd == "curves":
        curves()
    elif args.cmd == "val":
        val()
    elif args.cmd == "ab1":
        ab1()
    elif args.cmd == "rulemap":
        rulemap(seeds=args.seeds, max_scenarios=args.max_scenarios)
    else:
        check_frozen()


if __name__ == "__main__":
    main()
