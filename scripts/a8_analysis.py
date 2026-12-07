"""A8: shared results that Member A compiles for the report.

Owner: A (task A8). Contracts: Team Playbook v2.1, Sections 2.3, 2.6 and 3.

    python scripts/a8_analysis.py price-ratio   # IV-B weight rule: daily maximum-to-mean price ratio per split
    python scripts/a8_analysis.py stress        # VI-C: stress tests of every method that has results (table T5)
    python scripts/a8_analysis.py reward-terms  # VI-C: which reward term a stress changes (cost, unmet, fairness)

Reads only committed files: data/prices.parquet, results/frozen_for_test.yaml, the unstressed test summaries
written by C6 (results/test/{rule}.json, results/runs/{algo}/{tag}/seed{s}/test_summary.json and the matching
*_per_scenario.parquet) and the stress results written by scripts/stress_test.py
(results/test/stress/{stress}/{stem}.json and {stem}_per_scenario.parquet). Nothing is run, re-scored, tuned or
selected here.

Outputs: results/tables/price_ratio.{csv,md}; results/tables/stress_all.{csv,md} and stress_all.tex (T5);
results/tables/stress_reward_terms.{csv,md}.
Rerun `stress` whenever another member commits stress results: methods without results show as "--".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.eval import plot_style
from faircharge.eval.methods import load_frozen, repo_config, run_folder
from faircharge.eval.stats import bootstrap_ci
from faircharge.eval.stress import STRESS_DEFAULTS, STRESS_NAMES
from faircharge.utils import io

RESULTS = io.REPO_ROOT / "results"
TABLES = RESULTS / "tables"
STRESS_DIR = RESULTS / "test" / "stress"
RULES = ("afap", "edf", "llf", "price_llf", "rr")          # scripts/stress_test.py --rules writes {rule}.json
METRICS = ("return", "unmet_kwh", "cost_eur_day", "jain")
STRESS_LABELS = {"arrivals_x1.5": "1.5$\\times$ arrivals", "limit_35kw": "35\\,kW limit",
                 "price_spikes": "Price spikes", "perfect_departures": "Perfect departures",
                 "noisy_departures": "Noisy departures ($\\pm$1\\,h)"}
E_NORM_KWH, P_BAR_KW, DT_H = 20.0, 50.0, 0.25               # configs/station.yaml (contracts-v2)


# ----------------------------------------------------------------------------- IV-B: weight rule
def price_ratio() -> pd.DataFrame:
    """Per split: the daily maximum-to-mean price ratio, and the w_u it requires (w_c = 1).

    Charging one more kWh must pay more than leaving it unmet at the day's highest price:
    w_u / E_norm > w_c * rho_max / (rho_mean_day * P_bar * dt), i.e. w_u > 1.6 * w_c * rho_max / rho_mean_day.
    """
    p = pd.read_parquet(io.REPO_ROOT / "data" / "prices.parquet")
    g = p.groupby(["split", "price_day"])["eur_per_kwh"]
    daily = (g.max() / g.mean()).rename("ratio").reset_index()
    factor = E_NORM_KWH / (P_BAR_KW * DT_H)
    rows = []
    for split in ("train", "val", "test"):
        r = daily.loc[daily["split"] == split, "ratio"]
        rows.append({"split": split, "days": int(r.size), "ratio_median": r.median(), "ratio_p95": r.quantile(0.95),
                     "ratio_max": r.max(), "w_u_needed_at_max": factor * r.max(), "w_u_used": 6.0})
    t = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / "price_ratio.csv", index=False)
    lines = ["| split | days | median max/mean | 95th pct | max | w_u needed at max (w_c = 1) | w_u used |",
             "|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r['split']} | {r['days']} | {r['ratio_median']:.2f} | {r['ratio_p95']:.2f} | "
                     f"{r['ratio_max']:.2f} | {r['w_u_needed_at_max']:.2f} | {r['w_u_used']:.0f} |")
    lines += ["", f"Daily price ratio = max / mean of that day's 96 prices (data/prices.parquet). Rule (Playbook 2.3): "
              f"w_u > (E_norm / (P_bar dt)) * ratio * w_c = {factor:.1f} * ratio * w_c."]
    (TABLES / "price_ratio.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[a8] wrote {TABLES / 'price_ratio.csv'} and .md")
    return t


# ----------------------------------------------------------------------------- VI-C: stress tests
def _methods() -> list[dict]:
    """Rules first, then the frozen learned methods grouped by owner (A, B, C, D), in frozen_for_test.yaml order."""
    out = [{"key": r, "method": plot_style.label(r), "owner": "C", "kind": "rule"} for r in RULES
           if (RESULTS / "test" / f"{r}.json").exists()]
    frozen = load_frozen()
    for owner in ("A", "B", "C", "D"):
        for e in frozen:
            if e["owner"] == owner:
                out.append({"key": e["algo"], "method": plot_style.label(e["algo"]), "owner": owner,
                            "kind": "learned", "entry": e})
    return out


def _pairs(m: dict, stress: str) -> list[tuple[dict, dict]]:
    """(stressed summary, unstressed test summary) per seed of one method, for the files that exist."""
    if m["kind"] == "rule":
        f = STRESS_DIR / stress / f"{m['key']}.json"
        base = RESULTS / "test" / f"{m['key']}.json"
        return [(json.loads(f.read_text()), json.loads(base.read_text()))] if f.exists() else []
    e, pairs = m["entry"], []
    for seed in e.get("seeds", [0]):
        f = STRESS_DIR / stress / f"{e['algo']}_{e['tag']}_seed{seed}.json"
        base = run_folder(e, seed, RESULTS / "runs") / "test_summary.json"
        if f.exists() and base.exists():
            pairs.append((json.loads(f.read_text()), json.loads(base.read_text())))
    return pairs


def stress() -> pd.DataFrame:
    rows, missing = [], []
    methods = _methods()
    for m in methods:
        found = False
        for st in STRESS_NAMES:
            pairs = _pairs(m, st)
            if not pairs:
                continue
            found = True
            rec = {"stress": st, "key": m["key"], "method": m["method"], "owner": m["owner"], "n_seeds": len(pairs)}
            for k in METRICS:
                rec[k], rec[f"{k}_lo"], rec[f"{k}_hi"] = bootstrap_ci([s[k] for s, _ in pairs])
                rec[f"d_{k}"], rec[f"d_{k}_lo"], rec[f"d_{k}_hi"] = bootstrap_ci([s[k] - b[k] for s, b in pairs])
            rows.append(rec)
        if not found:
            missing.append(m["method"])
    t = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / "stress_all.csv", index=False)
    _write_md(t, missing)
    _write_tex(t, methods)
    print(f"[a8] stress results for {t['key'].nunique() if len(t) else 0} of {len(methods)} methods; "
          f"none yet for: {', '.join(missing) if missing else '-'}")
    print(f"[a8] wrote {TABLES / 'stress_all.csv'}, .md and .tex")
    return t


def _ci(r, k: str, d: int = 2, sign: bool = False) -> str:
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    if r["n_seeds"] == 1 or pd.isna(r.get(f"{k}_lo")):
        return f.format(r[k])
    return f"{f.format(r[k])} [{f.format(r[f'{k}_lo'])}, {f.format(r[f'{k}_hi'])}]"


def _write_md(t: pd.DataFrame, missing: list[str]) -> None:
    lines = ["| stress | method | seeds | Δ return | Δ unmet kWh | Δ cost €/day | Δ Jain | return |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r['stress']} | {r['method']} | {int(r['n_seeds'])} | {_ci(r, 'd_return', 2, True)} | "
                     f"{_ci(r, 'd_unmet_kwh', 1, True)} | {_ci(r, 'd_cost_eur_day', 2, True)} | "
                     f"{_ci(r, 'd_jain', 3, True)} | {_ci(r, 'return')} |")
    lines += ["", "Δ = stressed minus unstressed test run of the same checkpoint on the same 460 test scenarios; "
              "mean [95% bootstrap CI] over seeds (rules: one deterministic run).",
              f"No stress results yet for: {', '.join(missing) if missing else '-'}."]
    (TABLES / "stress_all.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tex(t: pd.DataFrame, methods: list[dict]) -> None:
    """Table T5 for VI-C: one row per method, one column per stress, cells = Δ return / Δ unmet kWh."""
    cols = list(STRESS_NAMES)
    head = " & ".join(STRESS_LABELS[c] for c in cols)
    lines = ["% Generated by scripts/a8_analysis.py stress from results/test/stress (do not edit by hand).",
             "\\begin{table*}[t]", "\\centering",
             "\\caption{Stress tests on the test days: change in return and in unmet energy (kWh) relative to the "
             "unstressed test run of the same checkpoint (mean over seeds; rules are deterministic). "
             "Cells: $\\Delta$return\\,/\\,$\\Delta$unmet; -- = not run.}",
             "\\label{tab:a-stress}", "\\footnotesize",
             "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", "\\toprule",
             f"Method & {head}\\\\", "\\midrule"]
    prev_kind = None
    for m in methods:
        if prev_kind == "rule" and m["kind"] == "learned":
            lines.append("\\midrule")
        prev_kind = m["kind"]
        cells = []
        for st in cols:
            sel = t[(t["key"] == m["key"]) & (t["stress"] == st)] if len(t) else t
            if len(sel):
                r = sel.iloc[0]
                cells.append(f"${r['d_return']:+.2f}$\\,/\\,${r['d_unmet_kwh']:+.1f}$")
            else:
                cells.append("--")
        lines.append(f"{m['method']} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TABLES / "stress_all.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- VI-C: reward terms of a stress
# Stresses that keep the prices, so each day's C_ref is known from data/prices.parquet (price_spikes changes them).
TERM_STRESSES = ("arrivals_x1.5", "limit_35kw", "perfect_departures", "noisy_departures")
SCENARIO_KEY = ["day", "thin_seed", "price_day"]
ROUNDING = 1e-4      # the saved per-scenario metrics are rounded: the remainder is +-3e-6 when J_t = 1 all day


def _scenario_pairs(m: dict, stress: str) -> list[tuple[Path, Path]]:
    """(stressed, unstressed) per-scenario test files per seed of one method, for the files that exist."""
    if m["kind"] == "rule":
        f = STRESS_DIR / stress / f"{m['key']}_per_scenario.parquet"
        base = RESULTS / "test" / f"{m['key']}_per_scenario.parquet"
        return [(f, base)] if f.exists() and base.exists() else []
    e, pairs = m["entry"], []
    for seed in e.get("seeds", [0]):
        f = STRESS_DIR / stress / f"{e['algo']}_{e['tag']}_seed{seed}_per_scenario.parquet"
        base = run_folder(e, seed, RESULTS / "runs") / "test_per_scenario.parquet"
        if f.exists() and base.exists():
            pairs.append((f, base))
    return pairs


def reward_terms() -> pd.DataFrame:
    """Splits each stress's change in return into the cost, unmet-energy and fairness terms of the reward.

    Per scenario, return = cost term + unmet term + fairness term + overload term. The overload term is 0: it exists
    only in the power action mode, which no frozen method uses, and round-robin (the one rule in power mode) never
    asks for more than the station limit (baselines/rules.py, equal_share). The cost term is -w_c * cost / C_ref
    with C_ref = day mean price * P_bar * dt (P_bar = 35 kW under limit_35kw), the unmet term is
    -w_u * unmet / E_norm, and the fairness term -w_f * sum_t (1 - J_t) is what remains. Check: the remainder must
    lie in [-w_f * T, 0] in every scenario.
    """
    cfg = repo_config()
    p = pd.read_parquet(io.REPO_ROOT / "data" / "prices.parquet")
    mean_price = p.groupby(p["price_day"].astype(str))["eur_per_kwh"].mean()
    fair_floor = -cfg.w_f * cfg.steps_per_day
    rows, worst = [], -np.inf
    for m in _methods():
        if m["kind"] == "learned" and m["entry"].get("action_mode") == "power":
            continue                                  # would need the overload term, which is not saved
        for st in TERM_STRESSES:
            pairs = _scenario_pairs(m, st)
            if not pairs:
                continue
            p_bar = {"base": cfg.p_max_kw,
                     "stress": float(STRESS_DEFAULTS["station_limit_kw"]) if st == "limit_35kw" else cfg.p_max_kw}
            per_seed = []
            for f, base in pairs:
                terms = {}
                for which, path in (("stress", f), ("base", base)):
                    d = pd.read_parquet(path).astype({k: str for k in SCENARIO_KEY}).set_index(SCENARIO_KEY)
                    day_mean = d.index.get_level_values("price_day").map(mean_price).to_numpy(float)
                    c_ref = day_mean * p_bar[which] * cfg.dt_h
                    if np.isnan(c_ref).any():
                        raise ValueError(f"{path}: price day missing from data/prices.parquet")
                    cost = -cfg.w_c * d["cost_eur_day"].to_numpy(float) / c_ref
                    unmet = -cfg.w_u * d["unmet_kwh"].to_numpy(float) / cfg.e_norm_kwh
                    fair = d["return"].to_numpy(float) - cost - unmet
                    if fair.max() > ROUNDING or fair.min() < fair_floor - ROUNDING:
                        raise ValueError(f"{path}: fairness remainder outside [{fair_floor:g}, 0]; the split is wrong")
                    worst = max(worst, float(fair.max()))
                    terms[which] = pd.DataFrame({"return": d["return"].to_numpy(float), "cost": cost,
                                                 "unmet": unmet, "fair": fair}, index=d.index)
                s, b = terms["stress"].align(terms["base"], join="inner", axis=0)
                if len(s) != len(terms["stress"]):
                    raise ValueError(f"{f}: scenarios differ from the unstressed test run")
                per_seed.append((s - b).mean())
            dm = pd.DataFrame(per_seed).mean()
            rows.append({"stress": st, "key": m["key"], "method": m["method"], "owner": m["owner"],
                         "n_seeds": len(pairs), "d_return": dm["return"], "d_cost_term": dm["cost"],
                         "d_unmet_term": dm["unmet"], "d_fair_term": dm["fair"]})
    t = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / "stress_reward_terms.csv", index=False)
    lines = ["| stress | method | seeds | Δ return | Δ cost term | Δ unmet term | Δ fairness term |",
             "|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r['stress']} | {r['method']} | {int(r['n_seeds'])} | {r['d_return']:+.2f} | "
                     f"{r['d_cost_term']:+.2f} | {r['d_unmet_term']:+.2f} | {r['d_fair_term']:+.2f} |")
    lines += ["", "Change in the day's return (stressed minus unstressed test run of the same checkpoint on the same "
              "460 test scenarios; mean over seeds), split into the reward terms: cost -w_c c/C_ref, unmet energy "
              "-w_u u/E_norm, and fairness -w_f sum_t (1 - J_t) as the remainder (the overload term is 0: only "
              "round-robin uses the power mode, and it never asks for more than the limit). Price spikes are left "
              "out because they change C_ref. Check: the fairness "
              f"remainder lies in [{fair_floor:g}, 0] in every scenario of every file, up to rounding "
              f"(largest {worst:.1e})."]
    (TABLES / "stress_reward_terms.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[a8] reward terms for {t['key'].nunique() if len(t) else 0} methods; largest fairness remainder "
          f"{worst:.1e} (0 up to rounding)")
    print(f"[a8] wrote {TABLES / 'stress_reward_terms.csv'} and .md")
    return t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["price-ratio", "stress", "reward-terms"])
    args = ap.parse_args(argv)
    {"price-ratio": price_ratio, "stress": stress, "reward-terms": reward_terms}[args.what]()


if __name__ == "__main__":
    main()
