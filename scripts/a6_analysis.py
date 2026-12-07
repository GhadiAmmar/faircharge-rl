"""A6: A's methods on the test set, after C's single test run (C6).

Owner: A (task A6). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/a6_analysis.py test-rows     # D3QN and QR-DQN: validation vs test, rank, per-day tests vs LLF
    python scripts/a6_analysis.py quantiles     # QR-DQN: predicted return quantiles vs realised returns on test days
    python scripts/a6_analysis.py stress        # A's stress rows (after scripts/stress_test.py --split test --owner A)

Reads only what C6 and the stress script wrote, except `quantiles`, which replays the frozen QR-DQN checkpoints on the
test days to record what C6 does not store: the network's predicted quantiles and the reward of every step. The
policy is deterministic and the replay uses the same environment, scenarios and weights as C6; the script checks
that every replayed day reproduces C6's per-scenario return, so it is a re-reading of the single test run, not a
second one. Nothing here is tuned or selected on test.

Outputs: results/tables/test_A.{csv,md}, results/tables/qrdqn_quantiles_test.{csv,md} (+ _days.parquet),
results/figures/A6_qrdqn_quantiles_test.png, results/tables/stress_A.{csv,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.utils import io

RESULTS = io.REPO_ROOT / "results"
TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
OWN = ("d3qn", "qrdqn")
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
    print(f"[a6] wrote {TABLES / stem}.csv" + (" and .md" if md is not None else ""))


# ----------------------------------------------------------------------------- test rows
def _per_day(tables: list[pd.DataFrame], cols) -> pd.DataFrame:
    """Per-scenario values averaged over seeds, then over the 10 thinning seeds of each day (days are independent)."""
    return pd.concat(tables).groupby(KEY)[list(cols)].mean().groupby(level="day").mean()


def test_rows(ref: str = "llf") -> None:
    main_test = pd.read_csv(TABLES / "main_test.csv")
    ranked = main_test.sort_values("return", ascending=False).reset_index(drop=True)
    ref_table = pd.read_parquet(RESULTS / "test" / f"{ref}_per_scenario.parquet")
    ref_day = _per_day([ref_table], METRICS)
    rows, lines = [], []
    for algo in OWN:
        dirs = [d for d in _seed_dirs(algo) if (d / "test_summary.json").exists()]
        if not dirs:
            print(f"[a6] {algo}: no test_summary.json yet")
            continue
        val = pd.DataFrame([json.loads((d / "val_summary.json").read_text()) for d in dirs])
        tst = pd.DataFrame([json.loads((d / "test_summary.json").read_text()) for d in dirs])
        rec = {"method": plot_style.label(algo), "key": algo, "n_seeds": len(dirs),
               "test_rank": int(ranked.index[ranked["key"] == algo][0]) + 1, "n_methods": len(ranked)}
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
    t = pd.DataFrame(rows)
    head = ["method", "split", *METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        for split in ("val", "test"):
            cells = [r["method"], f"{split} ({int(r['n_seeds'])} seeds)"]
            cells += [_fmt(m, r[f"{split}_{m}"], r[f"{split}_{m}_lo"], r[f"{split}_{m}_hi"]) for m in METRICS]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Paired against {ref.upper()} on test, per day (Wilcoxon on the {int(t[f'vs_{ref}_return_n_days'].iloc[0])} "
                 "test days; each day = mean over its 10 thinning seeds and over the method's seeds):")
    lines.append("")
    lines.append(f"| method | test rank (of {int(t['n_methods'].iloc[0])}) | days better than {ref.upper()} | "
                 "return: median diff (p) | unmet kWh: median diff (p) | cost €/day: median diff (p) |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        cell = lambda m: f"{r[f'vs_{ref}_{m}_median_diff']:+.3f} ({r[f'vs_{ref}_{m}_p']:.1g})"  # noqa: E731
        lines.append(f"| {r['method']} | {int(r['test_rank'])} | {int(r[f'days_better_than_{ref}'])} | "
                     f"{cell('return')} | {cell('unmet_kwh')} | {cell('cost_eur_day')} |")
    note = ("\nMean and 95% bootstrap CI over seeds; val = best checkpoint of each seed on the 450 validation scenarios "
            "(selected on validation, so optimistic), test = the same checkpoint on the 460 test scenarios (C6). "
            "Rank by mean test return in results/tables/main_test.csv.\n")
    _write(t, "\n".join(lines) + "\n" + note, "test_A")


# ----------------------------------------------------------------------------- QR-DQN quantiles
class QuantileModel:
    """Loads a QR-DQN checkpoint once; returns the quantiles of every action for a batch of observations."""

    def __init__(self, run_dir: Path):
        from sb3_contrib import QRDQN

        from faircharge.rl.common import load_frozen_norm

        self.model = QRDQN.load(str(run_dir / "best_model.zip"), device="cpu")
        self.norm = load_frozen_norm(run_dir / "vecnormalize.pkl")
        n = self.model.policy.quantile_net.n_quantiles
        self.taus = (2 * np.arange(n) + 1) / (2.0 * n)        # QR-DQN quantile midpoints

    def __call__(self, obs_batch: np.ndarray) -> np.ndarray:
        import torch

        x = np.stack([self.norm(o) if self.norm else np.asarray(o, np.float32) for o in obs_batch]).astype(np.float32)
        with torch.no_grad():
            q = self.model.policy.quantile_net(torch.as_tensor(x))
        return q.numpy()                                        # (batch, n_quantiles, n_actions)


def _replay(run_dir: Path, sessions, prices, scenarios, split: str):
    """Plays the frozen policy on every scenario exactly as eval.evaluate does; returns per-step records."""
    from faircharge.env import obs as O
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.methods import env_config_of_run
    from faircharge.rl.registry import load_policy

    cfg = env_config_of_run(run_dir)
    policy, qm = load_policy(run_dir), QuantileModel(run_dir)
    env = EVChargeEnv(cfg, sessions, prices, split, action_mode="meta", scenarios=scenarios)
    w, gamma = (cfg.w_c, cfg.w_u, cfg.w_f), float(cfg.gamma)
    steps, days = [], []
    for i, sc in enumerate(scenarios):
        obs, _ = env.reset(seed=0, options={"scenario": sc, "weights": w})
        obs_list, acts, rews, occ, done = [], [], [], [], False
        while not done:
            a = int(np.asarray(policy(obs, env)).reshape(-1)[0])
            obs_list.append(obs)
            occ.append(float(obs[O.OCCUPANCY]))
            obs, r, terminated, truncated, _ = env.step(a)
            acts.append(a)
            rews.append(float(r))
            done = bool(terminated or truncated)
        q = qm(np.asarray(obs_list))                            # (T, n_q, n_a)
        a_idx = np.asarray(acts)
        q_a = np.sort(q[np.arange(len(acts)), :, a_idx], axis=1)  # quantiles of the action taken, sorted (they can cross)
        greedy = q.mean(axis=1).argmax(axis=1)
        G = np.zeros(len(rews))                                 # discounted return-to-go (episode ends at midnight)
        acc = 0.0
        for t in range(len(rews) - 1, -1, -1):
            acc = rews[t] + gamma * acc
            G[t] = acc
        steps.append(pd.DataFrame({"scenario": i, "t": np.arange(len(rews)), "action": a_idx,
                                   "greedy_matches": greedy == a_idx, "occupancy": occ, "G": G,
                                   **{f"q{k}": q_a[:, k] for k in range(q_a.shape[1])}}))
        days.append({"scenario": i, **{k: sc[k] for k in KEY}, "return": float(np.sum(rews)),
                     "mean_occupancy": float(np.mean(occ))})
    return pd.concat(steps, ignore_index=True), pd.DataFrame(days), qm.taus


def quantiles(split: str = "test", tag: str = "main", seeds=None, max_scenarios=None, t0_hour: float = 12.0) -> None:
    import torch

    from faircharge.eval.methods import scenarios_for

    torch.set_num_threads(1)
    sessions, prices, source = io.load_data("real")
    scenarios, scen_source = scenarios_for(split, sessions, prices, allow_test=split == "test")
    scenarios = scenarios[:max_scenarios] if max_scenarios else scenarios
    dirs = [d for d in _seed_dirs("qrdqn", tag) if seeds is None or int(d.name[4:]) in seeds]
    print(f"[a6] QR-DQN quantiles on {split}: {len(scenarios)} scenarios ({scen_source}), seeds {[d.name for d in dirs]}")
    all_steps, all_days, rows = [], [], []
    for d in dirs:
        seed = int(d.name[4:])
        steps, days, taus = _replay(d, sessions, prices, scenarios, split)
        # the replay must reproduce C6 (or the validation evaluation) day by day
        ref_path = d / f"{split}_per_scenario.parquet"
        check = np.nan
        if ref_path.exists() and not max_scenarios:
            ref = pd.read_parquet(ref_path)
            merged = days.merge(ref[KEY + ["return"]], on=KEY, suffixes=("", "_c6"))
            check = float((merged["return"] - merged["return_c6"]).abs().max())
            if len(merged) != len(days) or check > 1e-6:
                raise SystemExit(f"[a6] seed {seed}: replay differs from {ref_path.name} (max |diff| {check:.2e})")
        qcols = [f"q{k}" for k in range(len(taus))]
        Q, G = steps[qcols].to_numpy(), steps["G"].to_numpy()
        coverage = (G[:, None] <= Q).mean(axis=0)               # share of realised returns below each quantile
        k10, k90 = int(np.argmin(np.abs(taus - 0.1))), int(np.argmin(np.abs(taus - 0.9)))
        inside = ((G >= Q[:, k10]) & (G <= Q[:, k90])).mean()
        hour = steps["t"].to_numpy() // 4
        periods = {"00-06": (0, 6), "06-12": (6, 12), "12-18": (12, 18), "18-24": (18, 24)}
        by_period = {}
        for name, (h0, h1) in periods.items():
            m = (hour >= h0) & (hour < h1)
            by_period[f"inside_10_90_{name}"] = float(((G[m] >= Q[m, k10]) & (G[m] <= Q[m, k90])).mean())
            by_period[f"bias_{name}"] = float((Q[m].mean(axis=1) - G[m]).mean())
        at0 = steps[steps["t"] == int(t0_hour * 4)].merge(days[["scenario", "mean_occupancy"]], on="scenario")
        width = at0[f"q{k90}"] - at0[f"q{k10}"]
        med = at0[qcols].median(axis=1)
        rows.append({"seed": seed, "n_steps": len(steps), "n_days": len(days), "replay_max_abs_diff": check,
                     "greedy_matches_policy": float(steps["greedy_matches"].mean()),
                     "calibration_mae": float(np.mean(np.abs(coverage - taus))),
                     "tau_10": float(taus[k10]), "tau_90": float(taus[k90]),
                     "coverage_10": float(coverage[k10]), "coverage_50": float(np.interp(0.5, taus, coverage)),
                     "coverage_90": float(coverage[k90]), "inside_10_90": float(inside),
                     "corr_width_vs_abs_error_t0": float(np.corrcoef(width, (at0["G"] - med).abs())[0, 1]),
                     "corr_width_vs_occupancy_t0": float(np.corrcoef(width, at0["mean_occupancy"])[0, 1]),
                     "corr_median_vs_realised_t0": float(np.corrcoef(med, at0["G"])[0, 1]),
                     "bias_all": float((Q.mean(axis=1) - G).mean()), **by_period})
        print(f"[a6]   seed {seed}: replay max |diff| vs the committed {split} results {check:.1e}; 10-90% interval holds "
              f"{inside:.1%} of realised returns (nominal {taus[k90] - taus[k10]:.0%})")
        all_steps.append(steps.assign(seed=seed))
        all_days.append(days.assign(seed=seed))
        rows[-1]["coverage_curve"] = json.dumps([round(float(c), 4) for c in coverage])
    t = pd.DataFrame(rows)
    steps, days = pd.concat(all_steps), pd.concat(all_days)
    if not max_scenarios:
        TABLES.mkdir(parents=True, exist_ok=True)
        steps[steps["t"] == int(t0_hour * 4)].to_parquet(TABLES / f"qrdqn_quantiles_{split}_days.parquet", index=False)
    h = f"{int(t0_hour):02d}:00"
    md = ["| seed | 10-90% interval holds | below q10 | below median | below q90 | calibration MAE | mean bias "
          f"(predicted - realised) | corr(median, realised) at {h} | corr(width, abs error) at {h} |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        md.append(f"| {int(r['seed'])} | {r['inside_10_90']:.1%} | {r['coverage_10']:.1%} | {r['coverage_50']:.1%} | "
                  f"{r['coverage_90']:.1%} | {r['calibration_mae']:.3f} | {r['bias_all']:+.2f} | "
                  f"{r['corr_median_vs_realised_t0']:.2f} | {r['corr_width_vs_abs_error_t0']:.2f} |")
    md += ["", "By time of day (mean over seeds): share of realised returns inside the predicted 10-90% interval, "
           "and mean bias (predicted mean - realised).", "",
           "| period | inside 10-90% | bias |", "|---|---|---|"]
    for name in ("00-06", "06-12", "12-18", "18-24"):
        md.append(f"| {name} h | {t[f'inside_10_90_{name}'].mean():.1%} | {t[f'bias_{name}'].mean():+.2f} |")
    note = (f"\nAll {int(t['n_steps'].iloc[0])} steps per seed ({int(t['n_days'].iloc[0])} {split} days x 96). "
            "Realised return = discounted reward-to-go from that step to midnight (gamma 0.99), the quantity QR-DQN "
            "predicts; quantiles are those of the action taken. A calibrated model puts 10% of realised returns "
            "below q10, 50% below the median, 90% below q90. The replay reproduces the committed per-day returns "
            f"(max |diff| {t['replay_max_abs_diff'].max():.1e}).\n")
    _write(t.drop(columns=["coverage_curve"]), "\n".join(md) + "\n" + note, f"qrdqn_quantiles_{split}")
    _plot_quantiles(steps, taus, t0_hour, split, t)


def _plot_quantiles(steps: pd.DataFrame, taus: np.ndarray, t0_hour: float, split: str, t: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = plot_style.style("qrdqn")["color"]
    qcols = [f"q{k}" for k in range(len(taus))]
    k10, k90 = int(np.argmin(np.abs(taus - 0.1))), int(np.argmin(np.abs(taus - 0.9)))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

    # (a) calibration: one line per seed
    for _, r in t.iterrows():
        a1.plot(taus, json.loads(r["coverage_curve"]), color=colour, alpha=0.7, linewidth=1.5)
    a1.plot([0, 1], [0, 1], color="#737373", linestyle=":", linewidth=1.2)
    a1.annotate("calibrated", xy=(0.62, 0.58), rotation=40, fontsize=8, color="#4D4D4D")
    a1.set(xlim=(0, 1), ylim=(0, 1), xlabel="Quantile level τ",
           ylabel="Share of realised returns below the τ-quantile")
    a1.set_title("(a) Calibration, all steps (one line per seed)", fontsize=10, loc="left")

    # (b) one seed, each test day at t0: predicted median and 10-90% interval vs realised return
    s0 = steps[(steps["seed"] == steps["seed"].min()) & (steps["t"] == int(t0_hour * 4))]
    med = s0[qcols].median(axis=1)
    order = np.argsort(s0["G"].to_numpy())
    x = np.arange(len(s0))
    a2.vlines(x, s0[f"q{k10}"].to_numpy()[order], s0[f"q{k90}"].to_numpy()[order], color=colour, alpha=0.35,
              linewidth=0.8, label="predicted 10–90%")
    a2.scatter(x, med.to_numpy()[order], s=5, color=colour, label="predicted median", zorder=2)
    a2.scatter(x, s0["G"].to_numpy()[order], s=6, color="#1A1A1A", label="realised", zorder=3)
    a2.set(xlabel=f"{split.capitalize()} days, sorted by realised return",
           ylabel=f"Return from {int(t0_hour):02d}:00 to midnight")
    a2.set_title(f"(b) Seed {int(s0['seed'].iloc[0])} at {int(t0_hour):02d}:00, one point per day", fontsize=10,
                 loc="left")
    a2.legend(frameon=False, fontsize=8, loc="upper left")

    # (c) by hour of day: predicted quantiles (mean over days and seeds) vs the realised distribution across days
    st = steps.assign(hour=steps["t"] // 4)
    g = st.groupby("hour")
    pred_med = g[[f"q{len(taus) // 2}"]].mean().iloc[:, 0]
    pred_lo, pred_hi = g[f"q{k10}"].mean(), g[f"q{k90}"].mean()
    real_med, real_lo, real_hi = g["G"].median(), g["G"].quantile(0.1), g["G"].quantile(0.9)
    hrs = pred_med.index.to_numpy()
    a3.fill_between(hrs, pred_lo, pred_hi, color=colour, alpha=0.25, linewidth=0, label="predicted 10–90%")
    a3.plot(hrs, pred_med, color=colour, linewidth=1.8, label="predicted median")
    a3.fill_between(hrs, real_lo, real_hi, color="#737373", alpha=0.18, linewidth=0, label="realised 10–90%")
    a3.plot(hrs, real_med, color="#1A1A1A", linewidth=1.5, linestyle="--", label="realised median")
    a3.set(xlabel="Hour of day", ylabel="Return to midnight (discounted)")
    a3.set_title("(c) By hour of day (all days and seeds)", fontsize=10, loc="left")
    a3.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (a1, a2, a3):
        ax.grid(True, color="#E5E5E5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"QR-DQN predicted return quantiles vs realised returns on {split} days", fontsize=10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"A6_qrdqn_quantiles_{split}.png"
    fig.savefig(out, dpi=200)
    print(f"[a6] wrote {out}")


# ----------------------------------------------------------------------------- stress rows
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
        raise SystemExit("no results/test/stress/*: run scripts/stress_test.py --split test --allow-test --owner A")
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
                delta = [r[m] - base_rows[(algo, sd)][m] for sd, r in zip(s["seed"], s.to_dict("records"))
                         if (algo, sd) in base_rows]
                rec[f"d_{m}"], rec[f"d_{m}_lo"], rec[f"d_{m}_hi"] = bootstrap_ci(delta)
            rows.append(rec)
        for rule in ("llf",):                                     # C's rule rows, if C ran them, as a reference
            p = stress_dir / st / f"{rule}.json"
            if p.exists():
                r = json.loads(p.read_text())
                base = json.loads((RESULTS / "test" / f"{rule}.json").read_text())
                rows.append({"stress": st, "method": plot_style.label(rule), "key": rule, "n_seeds": 1,
                             **{m: r[m] for m in ("return", "unmet_kwh", "cost_eur_day", "jain")},
                             **{f"d_{m}": r[m] - base[m] for m in ("return", "unmet_kwh", "cost_eur_day", "jain")}})
    t = pd.DataFrame(rows)
    lines = ["| stress | method | seeds | return | Δ return vs test | unmet kWh | Δ unmet | cost €/day | Jain |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        ci = lambda m, d=2: (f"{r[m]:.{d}f}" if r["n_seeds"] == 1 or pd.isna(r.get(f"{m}_lo"))  # noqa: E731
                             else f"{r[m]:.{d}f} [{r[f'{m}_lo']:.{d}f}, {r[f'{m}_hi']:.{d}f}]")
        lines.append(f"| {r['stress']} | {r['method']} | {int(r['n_seeds'])} | {ci('return')} | {ci('d_return')} | "
                     f"{ci('unmet_kwh')} | {ci('d_unmet_kwh')} | {ci('cost_eur_day')} | {ci('jain', 3)} |")
    note = ("\nEach stress (eval/stress.py, sizes in configs/eval.yaml) applied to the 460 test days; Δ = stressed minus "
            "unstressed test result of the same seed (results/runs/*/main/seed*/test_summary.json). Mean and 95% "
            "bootstrap CI over seeds; LLF (one deterministic run) shown when C ran the rules under the same stress.\n")
    _write(t, "\n".join(lines) + "\n" + note, "stress_A")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("test-rows")
    r.add_argument("--ref", default="llf")
    q = sub.add_parser("quantiles")
    q.add_argument("--split", default="test", choices=["val", "test"])
    q.add_argument("--tag", default="main")
    q.add_argument("--seeds", type=int, nargs="*")
    q.add_argument("--max-scenarios", type=int, help="smoke checks only")
    sub.add_parser("stress")
    args = p.parse_args(argv)
    if args.cmd == "test-rows":
        test_rows(args.ref)
    elif args.cmd == "quantiles":
        quantiles(args.split, args.tag, args.seeds, args.max_scenarios)
    else:
        stress()


if __name__ == "__main__":
    main()
