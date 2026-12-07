"""Verify the D6 stress exports and compare them with matched C6 scores."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from faircharge.eval.plot_style import label, style
from faircharge.eval.stress import STRESS_NAMES
from oracle_gap_common import align, scenario_key_digest, scenario_keys
from run_d6_stress import (
    CODE_COMMIT, MODES, OUTPUT, RELEASE, RESULTS, ROOT, SEEDS, TOL, check, file_hash, json_write,
)


METRICS = {"return": "Episode return", "cost_eur_day": "Cost (EUR/day)",
           "unmet_kwh": "Unmet energy (kWh/day)", "jain": "Jain index"}
CONDITIONS = ("1.5× arrivals", "35 kW cap", "Price spikes", "Perfect departures", "Noisy departures")
REQUIRED = (*METRICS, "energy_kwh", "gini", "blocked", "peak_kw")
NULLABLE = ("cost_per_kwh", "delivered_pct", "served95_pct", "urgent_served_pct", "min_served")


def export(summary_path, table_path, keys, cap):
    summary = json.loads(summary_path.read_bytes())
    rows = align(pd.read_parquet(table_path), keys, str(table_path))
    check(summary["n_scenarios"] == len(keys), "Incorrect summary scenario count")
    check(np.isfinite(rows[list(REQUIRED)].to_numpy()).all(), "Nonfinite required metrics")
    check(not np.isinf(rows[list(NULLABLE)].to_numpy()).any(), "Infinite optional metrics")
    check(rows.peak_kw.between(0, cap + TOL).all(), "Station cap exceeded")
    check(rows.unmet_kwh.ge(-TOL).all() and rows.jain.between(-TOL, 1 + TOL).all(), "Invalid service metrics")
    for metric in (*REQUIRED, *NULLABLE):
        actual = rows[metric].max() if metric == "peak_kw" else rows[metric].mean()
        check(np.isclose(actual, summary[metric], atol=1e-9, rtol=1e-9), f"Summary mismatch: {metric}")
    return summary, rows


def collect(run):
    check((run["release_commit"], run["evaluation_code_commit"], run["status"], run["jobs_completed"]) ==
          (RELEASE, CODE_COMMIT, "done", 50), "Incomplete or different stress release")
    check(run["launcher_sha256"] == file_hash(ROOT / "scripts/run_d6_stress.py"), "Launcher changed since execution")
    for path, sha in run["source_sha256"].items():
        check(file_hash(ROOT / path) == sha, f"Input changed after stress run: {path}")
    keys = scenario_keys(pd.read_parquet(RESULTS / "test/oracle_per_scenario.parquet")).sort_values()
    check(keys.is_unique and len(keys) == 460 and scenario_key_digest(keys) == run["scenario_key_sha256"],
          "Scored exports differ from the C6 scenario keys")
    condition_data = {r["stress"]: r for r in run["runs"]}
    check(set(condition_data) == set(STRESS_NAMES) and len(run["runs"]) == 5, "Incorrect conditions")
    files, result_rows, expected = {}, [], set()

    def track(path):
        files[path.relative_to(ROOT).as_posix()] = file_hash(path)

    for stress in STRESS_NAMES:
        cap = 35.0 if stress == "limit_35kw" else 50.0
        r = condition_data[stress]
        telemetry = {job["stem"]: job for job in r["jobs"]}
        check(len(telemetry) == len(r["jobs"]) == 10 and r["station_limit_kw"] == cap, "Incorrect live roster or cap")
        for algo in MODES:
            for seed in SEEDS:
                stem = f"{algo}_main_seed{seed}"
                folder = RESULTS / "test" / "stress" / stress
                sp, tp = folder / f"{stem}.json", folder / f"{stem}_per_scenario.parquet"
                expected.update((sp, tp))
                s, stressed = export(sp, tp, keys, cap)
                j = telemetry[stem]
                check((s["algo"], s["tag"], s["seed"], s["owner"], s["stress"], s["split"], s["data_source"])
                      == (algo, "main", seed, "D", stress, "test", "real"), "Incorrect stressed method identity")
                check(j["steps"] == 460 * 96 and -TOL <= j["minimum_kw"] <= j["peak_port_kw"] <= 7 + TOL
                      and 0 <= j["peak_station_kw"] <= cap + TOL
                      and abs(j["peak_station_kw"] - s["peak_kw"]) <= TOL, "Physical telemetry mismatch")
                baseline = RESULTS / "runs" / algo / "main" / f"seed{seed}"
                bp, btp = baseline / "test_summary.json", baseline / "test_per_scenario.parquet"
                b, original = export(bp, btp, keys, 50.0)
                check((b["algo"], b["tag"], b["seed"], b["owner"], b["split"], b["data_source"],
                       b["code_commit"], b["scenarios_sha256"]) ==
                      (algo, "main", seed, "D", "test", "real", CODE_COMMIT, run["scenario_manifest_sha256"]),
                      "Incorrect C6 baseline identity")
                item = {"stress": stress, "method": algo, "seed": seed, "scenarios": len(keys),
                        "peak_station_kw": j["peak_station_kw"], "peak_port_kw": j["peak_port_kw"],
                        "steps_checked": j["steps"], "wallclock_min": s["wallclock_min"]}
                for metric in METRICS:
                    item[metric] = s[metric]
                    item[f"baseline_{metric}"] = b[metric]
                    gap = float((stressed[metric] - original[metric]).mean())
                    check(np.isclose(gap, s[metric] - b[metric], atol=1e-9, rtol=1e-9), "Paired delta differs from summaries")
                    item[f"delta_{metric}"] = gap
                result_rows.append(item)
                for p in sp, tp, bp, btp:
                    track(p)
    actual = {p for stress in STRESS_NAMES for p in (RESULTS / "test" / "stress" / stress).iterdir()
              if p.name.startswith(tuple(f"{m}_main_seed" for m in MODES))}
    check(actual == expected, "Unexpected or missing Member D stress artifacts")
    return pd.DataFrame(result_rows), files


def summarize(seeds):
    records = []
    for (stress, method), group in seeds.groupby(["stress", "method"], sort=False):
        check(group.seed.tolist() == SEEDS, f"Incomplete seeds: {stress}/{method}")
        rec = {"stress": stress, "method": method, "n_seeds": len(group),
               "peak_station_kw": group.peak_station_kw.max(), "peak_port_kw": group.peak_port_kw.max()}
        for metric in METRICS:
            for col in (metric, f"baseline_{metric}", f"delta_{metric}"):
                rec[f"{col}_mean"] = group[col].mean()
                rec[f"{col}_sd"] = group[col].std(ddof=1)
        records.append(rec)
    return pd.DataFrame(records)


def save_table(table, path):
    rows = ["# D6 held-out stress comparison", "",
            "Five seeds per method. Each cell shows the stressed mean ± sample SD, followed by the paired mean change from C6 in parentheses.", "",
            "| Condition | Method | Return | Cost (EUR/day) | Unmet (kWh/day) | Jain |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in table.to_dict("records"):
        cells = [r["stress"], label(r["method"])]
        for metric in METRICS:
            digits = 4 if metric == "jain" else 2
            cells.append(f"{r[metric+'_mean']:.{digits}f} ± {r[metric+'_sd']:.{digits}f} "
                         f"({r['delta_'+metric+'_mean']:+.{digits}f})")
        rows.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def save_figure(table, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    ys = np.arange(len(STRESS_NAMES))
    for ax, (metric, title) in zip(axes.ravel(), METRICS.items()):
        ax.axvline(0, color="0.7", linewidth=1)
        for method, offset in zip(MODES, (-0.12, 0.12)):
            sub = table[table.method == method].set_index("stress").loc[list(STRESS_NAMES)]
            col = f"delta_{metric}"
            ax.errorbar(sub[col + "_mean"], ys + offset, xerr=sub[col + "_sd"], fmt="o", ms=4,
                        capsize=3, color=style(method)["color"], label=label(method))
        ax.set_yticks(ys, CONDITIONS)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Stress minus C6 baseline")
    fig.suptitle("D6 stress effects · matched seeds · mean ± sample SD")
    axes[0, 0].legend(loc="best", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    run_path = OUTPUT / "d6_stress_run.json"
    run = json.loads(run_path.read_bytes())
    seeds, inputs = collect(run)
    table = summarize(seeds)
    paths = [OUTPUT / f"d6_stress_{stem}" for stem in ("per_seed.csv", "summary.csv", "summary.md", "deltas.png")]
    seeds.to_csv(paths[0], index=False, lineterminator="\n")
    table.to_csv(paths[1], index=False, lineterminator="\n")
    save_table(table, paths[2])
    save_figure(table, paths[3])
    json_write(OUTPUT / "d6_stress_analysis.json", {
        "release_commit": RELEASE, "stress_run_sha256": file_hash(run_path),
        "analysis_sha256": file_hash(__file__), "jobs": len(seeds), "scenario_pairs": int(seeds.scenarios.sum()),
        "physical_steps_checked": int(seeds.steps_checked.sum()), "unit": "five training seeds",
        "difference": "stressed minus original C6 on matching method, training seed and scenario key",
        "input_sha256": inputs, "output_sha256": {p.name: file_hash(p) for p in paths},
    })
    print(paths[2].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
