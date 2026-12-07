"""B6: B's methods on the test set, after C's single test run (C6).

Owner: B (task B6). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/b6_analysis.py test-rows   # PPO and Per-car PPO: val vs test, rank, per-day tests vs LLF
    python scripts/b6_analysis.py stress      # B's stress rows (after scripts/stress_test.py --split test --owner B)
    python scripts/b6_analysis.py ab3         # AB3 (arrival) vs main (laxity) on the official test scenarios
    python scripts/b6_analysis.py figures     # B6_stress_deltas.png and B6_val_vs_test.png
    python scripts/b6_analysis.py all

Reads C6 main scores, owner-B stress outputs, and B6 AB3 test evaluations. Nothing here is tuned on test.

Outputs: results/tables/test_B.*, stress_B.*, ab3_test*.*, results/figures/B6_*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.utils import io

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
import compare  # noqa: E402

RESULTS = io.REPO_ROOT / "results"
TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
OWN = ("ppo", "percar_ppo")
METRICS = ("return", "unmet_kwh", "cost_eur_day", "jain", "min_served", "served95_pct")
AB3_METRICS = ("cost_eur_day", "unmet_kwh", "jain", "min_served", "served95_pct", "urgent_served_pct", "return")
AB3_LABELS = {
    "cost_eur_day": "Cost (EUR/day)", "unmet_kwh": "Unmet (kWh/day)", "jain": "Jain",
    "min_served": "Min served ratio", "served95_pct": "Served >= 95% (%)",
    "urgent_served_pct": "Urgent served (%)", "return": "Return",
}
STRESS_ORDER = ("arrivals_x1.5", "limit_35kw", "price_spikes", "perfect_departures", "noisy_departures")
STRESS_LABELS = {
    "arrivals_x1.5": "1.5× arrivals", "limit_35kw": "35 kW cap", "price_spikes": "Price spikes",
    "perfect_departures": "Perfect departures", "noisy_departures": "Noisy departures",
}
PLOT_METRICS = {
    "return": "Episode return", "cost_eur_day": "Cost (EUR/day)",
    "unmet_kwh": "Unmet energy (kWh/day)", "jain": "Jain index",
}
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


def _diff_ci(a, b, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap CI of mean(a − b) for equal-length, already seed-aligned arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(d[rng.integers(0, n, n)])) for _ in range(n_boot)]
    return float(np.mean(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _file_sha256(path: Path) -> str:
    """SHA-256 of file bytes. Text-like suffixes use LF-normalized bytes (CRLF→LF), matching D6."""
    import hashlib

    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() in {".json", ".py", ".yaml", ".yml", ".csv", ".md", ".txt", ".log"}:
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def _ab3_auth() -> dict:
    path = RESULTS / "b6" / "ab3_held_out_authorization.json"
    if not path.exists():
        return {"status": "pending", "path": path.relative_to(io.REPO_ROOT).as_posix()}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["path"] = path.relative_to(io.REPO_ROOT).as_posix()
    return data


def _ab3_official(auth: dict | None = None) -> bool:
    auth = auth or _ab3_auth()
    return str(auth.get("status", "pending")).lower() in {"approved", "accepted", "authorized"}


def _ab3_status_line(auth: dict) -> str:
    path = auth.get("path", "results/b6/ab3_held_out_authorization.json")
    if _ab3_official(auth):
        return f"OFFICIAL (Raghad confirmed; status {auth.get('status')} recorded in {path})."
    decision = auth.get("decision") or "unconfirmed"
    return (
        f"PROVISIONAL — Raghad's decision is recorded as {decision} in {path}. "
        "Held-out AB3 numbers stay unofficial until she confirms "
        "(status approved, accepted, or authorized)."
    )


def _c6_scenario_manifest(c6: dict) -> dict:
    """Copy the manifest digest C6 already recorded. Does not open raw test inputs."""
    name = str(c6.get("scenarios_file") or "scenarios_test.json")
    rel = name if "/" in name else f"data/{name}"
    return {
        "path": rel,
        "sha256_lf": c6.get("scenarios_sha256"),
        "digest_source": "results/test/test_run.json scenarios_sha256",
    }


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
        f"| method | test rank by mean point estimate (of {int(t['n_methods'].iloc[0]) if len(t) else 0}) | "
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
        "scenarios (selected on validation, so optimistic), test = the same checkpoint on the "
        "460 test scenarios across 46 days (C6). Rank is by **mean point estimate** of test return in "
        "results/tables/main_test.csv (not by CI overlap). "
        "Per-car PPO main seed3: Raghad's validation-only dispatch check found raw actions differed from "
        "LLF while applied charging powers matched on validation steps; the published C6 test parquet "
        "is byte-identical to LLF. Outcomes are genuine; all five seeds are retained "
        "(see docs/b6-verification.md).\n"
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
        "\nEach stress (eval/stress.py, sizes in configs/eval.yaml) applied to the "
        "460 test scenarios across 46 days; "
        "Δ = stressed minus unstressed test result of the same seed "
        "(results/runs/*/main/seed*/test_summary.json). Mean and 95% bootstrap CI over seeds; "
        "LLF shown when present under the same stress.\n"
    )
    _write(t, "\n".join(lines) + "\n" + note, "stress_B")


def _scenario_means(runs: list[Path], split: str = "test") -> pd.DataFrame:
    tabs = [pd.read_parquet(d / f"{split}_per_scenario.parquet") for d in runs]
    cols = [c for c in AB3_METRICS if c in tabs[0].columns]
    return pd.concat(tabs).groupby(compare.SCENARIO_KEY, sort=True)[cols].mean()


def ab3(algo: str = "ppo") -> None:
    main_runs = [d for d in _seed_dirs(algo, "main") if (d / "test_summary.json").exists()]
    ab_runs = [d for d in _seed_dirs(algo, "ab3") if (d / "test_summary.json").exists()]
    if not main_runs or not ab_runs:
        raise SystemExit(
            f"need {algo}/main and {algo}/ab3 test_summary.json "
            "(run scripts/b6_eval_ab3_test.py after C6)"
        )
    main_by_seed = {int(d.name[4:]): d for d in main_runs}
    ab_by_seed = {int(d.name[4:]): d for d in ab_runs}
    matched_seeds = sorted(set(main_by_seed) & set(ab_by_seed))
    if not matched_seeds:
        raise SystemExit(f"{algo}: no overlapping main/ab3 seeds with test_summary.json")
    matched_main = [main_by_seed[s] for s in matched_seeds]
    matched_ab = [ab_by_seed[s] for s in matched_seeds]

    sm = pd.DataFrame([
        {**json.loads((d / "test_summary.json").read_text()), "seed": int(d.name[4:])} for d in main_runs
    ]).sort_values("seed")
    sa = pd.DataFrame([
        {**json.loads((d / "test_summary.json").read_text()), "seed": int(d.name[4:])} for d in ab_runs
    ]).sort_values("seed")
    sm_m = sm.set_index("seed").loc[matched_seeds]
    sa_m = sa.set_index("seed").loc[matched_seeds]

    # Scenario paired test uses only matched seeds so both sides average the same seed IDs.
    pm, pa = _scenario_means(matched_main), _scenario_means(matched_ab)
    pm, pa = pm.align(pa, join="inner", axis=0)
    aligned_scenarios = int(len(pm))
    auth = _ab3_auth()
    official = _ab3_official(auth)

    out = []
    for m in AB3_METRICS:
        if m not in sm.columns or m not in sa.columns:
            continue
        mm, mlo, mhi = bootstrap_ci(sm[m].to_numpy())
        am, alo, ahi = bootstrap_ci(sa[m].to_numpy())
        d, dlo, dhi = _diff_ci(sa_m[m].to_numpy(), sm_m[m].to_numpy())
        if m in pa.columns and m in pm.columns:
            w = paired_wilcoxon(pa[m].to_numpy(), pm[m].to_numpy())
            paired_n, paired_p = w["n"], w["p_value"]
        else:
            paired_n, paired_p = 0, float("nan")
        out.append({
            "algo": algo, "metric": m,
            "main": mm, "main_lo": mlo, "main_hi": mhi, "n_main_seeds": len(main_runs),
            "ab3": am, "ab3_lo": alo, "ab3_hi": ahi, "n_ab3_seeds": len(ab_runs),
            "matched_seeds": ",".join(map(str, matched_seeds)),
            "n_matched_seeds": len(matched_seeds),
            "main_matched": float(sm_m[m].mean()),
            "ab3_matched": float(sa_m[m].mean()),
            "diff_ab3_minus_main": d, "diff_lo": dlo, "diff_hi": dhi,
            "aligned_scenarios": aligned_scenarios,
            "paired_n": paired_n, "paired_p": paired_p,
            "authorization_status": auth.get("status", "pending"),
            "official": official,
        })
    t = pd.DataFrame(out)
    head = [
        "metric",
        f"main, laxity ({len(main_runs)} seeds)",
        f"AB3, arrival ({len(ab_runs)} seeds)",
        f"AB3 − main matched seeds {matched_seeds[0]}–{matched_seeds[-1]} [95% CI]",
        "paired p (usable pairs)",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([
            AB3_LABELS[r["metric"]],
            f"{r['main']:.3f} [{r['main_lo']:.3f}, {r['main_hi']:.3f}]",
            f"{r['ab3']:.3f} [{r['ab3_lo']:.3f}, {r['ab3_hi']:.3f}]",
            f"{r['diff_ab3_minus_main']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]",
            f"{r['paired_p']:.2g} (n={int(r['paired_n'])})",
        ]) + " |")
    status_line = _ab3_status_line(auth)
    note = (
        f"\n{status_line} {plot_style.label(algo)}, same tuned config, "
        f"{aligned_scenarios} aligned test scenarios across 46 days "
        f"(C6 main; B6 post-C6 AB3 eval). Absolute columns are seed-level means with 95% bootstrap CIs "
        f"over all available seeds (main={len(main_runs)}, AB3={len(ab_runs)}). The delta column is a "
        f"**matched-seed** comparison on seeds {{{', '.join(map(str, matched_seeds))}}} only "
        f"(n={len(matched_seeds)}); it is mean(AB3_s − main_s) over those seeds, so it need not equal "
        f"the difference of the two absolute columns. Paired p: Wilcoxon on per-scenario means averaged "
        f"over the same matched seeds. Usable pairs can be below {aligned_scenarios} when a metric is "
        "NaN on either side (e.g. min_served / served95 often 446; urgent_served often 439). "
        "Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO. "
        "AB3 was not in the C6 freeze list; test scores come from scripts/b6_eval_ab3_test.py "
        "(write-once; no --force). Provenance: results/b6/ab3_test_provenance.json.\n"
    )
    stem = f"ab3_test_{algo}" if algo != "ppo" else "ab3_test"
    _write(t, "\n".join(lines) + "\n" + note, stem)


def write_ab3_provenance() -> None:
    """Record AB3 test-eval sources, matched seeds, usable pairs, and recoverable hashes."""
    out_dir = RESULTS / "b6"
    out_dir.mkdir(parents=True, exist_ok=True)
    auth = _ab3_auth()
    c6 = {}
    test_run = RESULTS / "test" / "test_run.json"
    if test_run.exists():
        tr = json.loads(test_run.read_text(encoding="utf-8"))
        c6 = {
            "test_run": test_run.relative_to(io.REPO_ROOT).as_posix(),
            "test_run_sha256_lf": _file_sha256(test_run),
            "evaluation_code_commit": tr.get("code_commit"),
            "commit_source": tr.get("commit_source"),
            "scenarios_file": tr.get("scenarios_file"),
            "scenarios_sha256": tr.get("scenarios_sha256"),
            "n_scenarios": tr.get("n_scenarios"),
            "data_source": tr.get("data_source"),
            "release_status": tr.get("status"),
        }
    freeze_path = RESULTS / "frozen_for_test.yaml"
    sources = []
    usable = {}
    for algo in OWN:
        main_runs = [d for d in _seed_dirs(algo, "main") if (d / "test_summary.json").exists()]
        ab_runs = [d for d in _seed_dirs(algo, "ab3") if (d / "test_summary.json").exists()]
        main_by = {int(d.name[4:]): d for d in main_runs}
        ab_by = {int(d.name[4:]): d for d in ab_runs}
        matched = sorted(set(main_by) & set(ab_by))
        if matched:
            pm, pa = _scenario_means([main_by[s] for s in matched]), _scenario_means([ab_by[s] for s in matched])
            pm, pa = pm.align(pa, join="inner", axis=0)
            per_metric = {}
            for m in AB3_METRICS:
                if m in pm.columns and m in pa.columns:
                    w = paired_wilcoxon(pa[m].to_numpy(), pm[m].to_numpy())
                    per_metric[m] = {"aligned_scenarios": int(len(pm)), "usable_pairs": int(w["n"])}
            usable[algo] = {
                "matched_seeds": matched,
                "n_matched_seeds": len(matched),
                "aligned_scenarios": int(len(pm)),
                "usable_pairs_by_metric": per_metric,
                "n_main_seeds_displayed": len(main_runs),
                "n_ab3_seeds_displayed": len(ab_runs),
            }
        for tag, runs in (("main", main_runs), ("ab3", ab_runs)):
            for d in runs:
                seed = int(d.name[4:])
                summ, tab = d / "test_summary.json", d / "test_per_scenario.parquet"
                ckpt = d / "best_model.zip"
                sources.append({
                    "algo": algo, "tag": tag, "seed": seed,
                    "checkpoint": ckpt.relative_to(io.REPO_ROOT).as_posix() if ckpt.exists() else None,
                    "checkpoint_sha256": _file_sha256(ckpt) if ckpt.exists() else None,
                    "summary": summ.relative_to(io.REPO_ROOT).as_posix(),
                    "summary_sha256_lf": _file_sha256(summ),
                    "table": tab.relative_to(io.REPO_ROOT).as_posix() if tab.exists() else None,
                    "table_sha256": _file_sha256(tab) if tab.exists() else None,
                    "origin": "C6" if tag == "main" else "B6 post-C6 AB3 eval (not in frozen_for_test.yaml)",
                })
    payload = {
        "task": "B6",
        "split": "test",
        "scenario_count": 460,
        "days": 46,
        "hash_convention": (
            "Text-like files (.json/.py/.yaml/.yml/.csv/.md/.txt/.log): SHA-256 over bytes with "
            "CRLF and lone CR normalized to LF before hashing. Binary files (e.g. .parquet, .zip): "
            "SHA-256 over raw bytes with no newline rewrite."
        ),
        "authorization": {
            "status": auth.get("status", "pending"),
            "path": auth.get("path"),
            "official": _ab3_official(auth),
            "decider": auth.get("decider"),
            "decision": auth.get("decision") or "unconfirmed",
            "disposition": auth.get("disposition"),
            "provisional": not _ab3_official(auth),
            "recorded_by": auth.get("recorded_by"),
            "recorded_utc": auth.get("recorded_utc"),
        },
        "c6_recovery": c6,
        "scenario_manifest": _c6_scenario_manifest(c6),
        "freeze_list": {
            "path": freeze_path.relative_to(io.REPO_ROOT).as_posix() if freeze_path.exists() else None,
            "sha256_lf": _file_sha256(freeze_path) if freeze_path.exists() else None,
        },
        "protocol_note": (
            "AB3 ablation checkpoints were trained in B5 and were not listed in "
            "results/frozen_for_test.yaml, so C6's single official test run did not score them. "
            "scripts/b6_eval_ab3_test.py scores those existing checkpoints on the same held-out "
            "scenarios after C6. It does not retrain, retune, or rewrite any C6 main/freeze artifact. "
            "The runner checks existing outputs and Raghad's authorization before loading any "
            "held-out data, never overwrites existing held-out scores, and has no --force flag. "
            "New writes require her confirmation; until then AB3 tables are provisional. "
            "scenario_manifest.sha256_lf is the C6-recorded digest from results/test/test_run.json, "
            "not a re-hash of data/scenarios_test.json."
        ),
        "delta_definition": "matched-seed mean(AB3_s - main_s) for overlapping seeds only",
        "usable_pairs": usable,
        "sources": sources,
        "analysis_script": "scripts/b6_analysis.py",
        "analysis_script_sha256_lf": _file_sha256(Path(__file__)),
        "eval_script": "scripts/b6_eval_ab3_test.py",
        "eval_script_sha256_lf": _file_sha256(io.REPO_ROOT / "scripts" / "b6_eval_ab3_test.py"),
        "git_hash": io.git_hash(),
    }
    path = out_dir / "ab3_test_provenance.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[b6] wrote {path}")


def ab3_all() -> None:
    frames = []
    for algo in OWN:
        try:
            ab3(algo)
            frames.append(pd.read_csv(TABLES / ("ab3_test.csv" if algo == "ppo" else f"ab3_test_{algo}.csv")))
        except SystemExit as exc:
            print(f"[b6] {exc}")
    if frames:
        _write(pd.concat(frames, ignore_index=True), None, "ab3_test_all")
    write_ab3_provenance()


def figures() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    stress_path = TABLES / "stress_B.csv"
    if not stress_path.exists():
        raise SystemExit("missing results/tables/stress_B.csv; run: python scripts/b6_analysis.py stress")
    t = pd.read_csv(stress_path)
    t = t[t["key"].isin(OWN)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    ys = np.arange(len(STRESS_ORDER))
    for ax, (metric, title) in zip(axes.ravel(), PLOT_METRICS.items()):
        ax.axvline(0, color="0.7", linewidth=1)
        for algo, offset in zip(OWN, (-0.12, 0.12)):
            sub = t[t["key"] == algo].set_index("stress")
            means, los, his = [], [], []
            for st in STRESS_ORDER:
                if st not in sub.index:
                    means.append(np.nan)
                    los.append(np.nan)
                    his.append(np.nan)
                    continue
                row = sub.loc[st]
                means.append(row[f"d_{metric}"])
                los.append(row.get(f"d_{metric}_lo", row[f"d_{metric}"]))
                his.append(row.get(f"d_{metric}_hi", row[f"d_{metric}"]))
            means, los, his = np.asarray(means), np.asarray(los), np.asarray(his)
            xerr = np.vstack([means - los, his - means])
            ax.errorbar(
                means, ys + offset, xerr=xerr, fmt="o", ms=4, capsize=3,
                color=plot_style.style(algo)["color"], label=plot_style.label(algo),
            )
        ax.set_yticks(ys, [STRESS_LABELS[s] for s in STRESS_ORDER])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Stress minus C6 test baseline")
    fig.suptitle("B6 stress effects · PPO / Per-car PPO · mean ± 95% bootstrap CI")
    axes[0, 0].legend(loc="best", frameon=False)
    out = FIGURES / "B6_stress_deltas.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[b6] wrote {out}")

    test_path = TABLES / "test_B.csv"
    if not test_path.exists():
        raise SystemExit("missing results/tables/test_B.csv; run: python scripts/b6_analysis.py test-rows")
    tb = pd.read_csv(test_path)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ("return", "unmet_kwh"),
        ("Episode return", "Unmet energy (kWh/day)"),
    ):
        x = np.arange(len(OWN))
        width = 0.35
        for i, split in enumerate(("val", "test")):
            means = [float(tb.loc[tb["key"] == a, f"{split}_{metric}"].iloc[0]) for a in OWN]
            los = [float(tb.loc[tb["key"] == a, f"{split}_{metric}_lo"].iloc[0]) for a in OWN]
            his = [float(tb.loc[tb["key"] == a, f"{split}_{metric}_hi"].iloc[0]) for a in OWN]
            yerr = np.vstack([np.asarray(means) - np.asarray(los), np.asarray(his) - np.asarray(means)])
            ax.bar(
                x + (i - 0.5) * width, means, width=width, yerr=yerr, capsize=3,
                label=split, color=("#4C78A8" if split == "val" else "#F58518"), alpha=0.9,
            )
        ax.set_xticks(x, [plot_style.label(a) for a in OWN])
        ax.set_title(title)
        ax.axhline(0, color="0.7", linewidth=1) if metric == "return" else None
    axes[0].legend(frameon=False)
    fig.suptitle("B6 validation vs held-out test · mean ± 95% bootstrap CI over seeds")
    out2 = FIGURES / "B6_val_vs_test.png"
    fig.savefig(out2, dpi=180)
    plt.close(fig)
    print(f"[b6] wrote {out2}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("test-rows", "stress", "ab3", "figures", "all"))
    p.add_argument("--ref", default="llf")
    p.add_argument("--algo", default="ppo", choices=list(OWN), help="for cmd=ab3 only; use `all` for both")
    args = p.parse_args(argv)
    if args.cmd in ("test-rows", "all"):
        test_rows(args.ref)
    if args.cmd in ("stress", "all"):
        stress()
    if args.cmd == "ab3":
        ab3(args.algo)
        write_ab3_provenance()
    elif args.cmd == "all":
        ab3_all()
    if args.cmd in ("figures", "all"):
        figures()


if __name__ == "__main__":
    main()
