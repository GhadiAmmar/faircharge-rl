"""Build Table T6 from C's scored exports, with no environment or policy calls."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import yaml

from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci
from oracle_gap_common import (
    GAP_COLUMNS, GAP_DEFINITION, METRICS, SCENARIO_KEY, align, digest, paired_gaps, scenario_key_digest,
    scenario_keys, seed_mean_gaps,
)


BOOTSTRAP = {"n_boot": 10_000, "alpha": 0.05, "seed": 0}
DETERMINISTIC = {"oracle", "mpc", *plot_style.GREY_RULES}
OFFICIAL_SCENARIOS = 460
UNITS = ("Cost gap (EUR/day)", "Unmet energy gap (kWh/day)", "Jain shortfall")
STATION_CAP_KW = 50.0
POWER_TOLERANCE_KW = 1e-6  # Match the shared episode-metrics cap check.
METRIC_TOLERANCE = 1e-9


def read_export(root, relative_path, suffix):
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or not path.name.endswith(suffix):
        raise ValueError(f"Expected an export path under the export root ending in {suffix}: {relative_path}")
    return path.read_bytes()


def run_roster(methods):
    if "oracle" not in methods:
        raise ValueError("The expected roster must include the Oracle")
    roster = set()
    for method, spec in methods.items():
        seeds = spec["seeds"]
        if method in DETERMINISTIC:
            if seeds != [None]:
                raise ValueError(f"Expected one unseeded run for {method}")
        elif (not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
              or len(seeds) != len(set(seeds))):
            raise ValueError(f"Invalid frozen seeds for {method}")
        roster.update((method, spec["tag"], seed) for seed in seeds)
    return roster


def is_hash(value, length):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def official_handoff(root, frozen_path, release_commit):
    """Read C6 release metadata and derive export identities from the approved freeze."""
    if not is_hash(release_commit, 40):
        raise ValueError("Supply the full published C6 release commit SHA")
    metadata_path = "results/test/test_run.json"
    metadata_bytes = read_export(root, metadata_path, ".json")
    metadata = json.loads(metadata_bytes)
    code_commit = metadata.get("code_commit")
    if (not is_hash(code_commit, 40) or metadata.get("n_scenarios", OFFICIAL_SCENARIOS) != OFFICIAL_SCENARIOS
            or metadata.get("split", "test") != "test" or metadata.get("data_source", "real") != "real"):
        raise ValueError("Invalid C6 release metadata")
    scenarios_hash = metadata.get("scenarios_sha256")
    if scenarios_hash is None:
        oracle = json.loads(read_export(root, "results/test/oracle.json", ".json"))
        scenarios_hash = oracle.get("scenarios_sha256")
    if not is_hash(scenarios_hash, 64):
        raise ValueError("Missing or invalid C6 scenarios_sha256")

    frozen_bytes = frozen_path.read_bytes()
    frozen = yaml.safe_load(frozen_bytes)
    if not isinstance(frozen, list) or not frozen:
        raise ValueError("Expected a nonempty approved C6 freeze list")
    methods, runs = {}, []
    for method in sorted(DETERMINISTIC):
        tag = "main" if method in {"oracle", "mpc"} else "rules"
        methods[method] = {"tag": tag, "seeds": [None]}
        stem = f"results/test/{method}"
        runs.append({"summary": f"{stem}.json", "table": f"{stem}_per_scenario.parquet",
                     "identity": (method, tag, None)})
    for entry in frozen:
        method, tag, mode, seeds = (entry[k] for k in ("algo", "tag", "action_mode", "seeds"))
        if (method in methods or method not in plot_style.LABELS
                or tag not in {"main", "pref"} or mode not in {"meta", "priority", "power"}):
            raise ValueError(f"Invalid or duplicate frozen T6 identity: {method}/{tag}/{mode}")
        methods[method] = {"tag": tag, "seeds": seeds, "action_mode": mode}
    run_roster(methods)
    for method, spec in methods.items():
        if method in DETERMINISTIC:
            continue
        tag = spec["tag"]
        for seed in spec["seeds"]:
            folder = f"results/runs/{method}/{tag}/seed{seed}"
            runs.append({"summary": f"{folder}/test_summary.json", "table": f"{folder}/test_per_scenario.parquet",
                         "identity": (method, tag, seed)})
    return {
        "release": release_commit, "split": "test", "scenario_count": OFFICIAL_SCENARIOS,
        "scenario_key_sha256": metadata.get("scenario_key_sha256"),
        "scenarios_sha256": scenarios_hash, "code_commit": code_commit,
        "release_metadata_sha256": digest(metadata_bytes), "freeze_sha256": digest(frozen_bytes),
        "methods": methods, "runs": runs,
        "unavailable": {key: "Absent from the approved C6 freeze" for key in plot_style.LABELS.keys() - methods.keys()},
    }


def checked_metrics(table, summary, source):
    scores = table[METRICS].apply(pd.to_numeric, errors="raise")
    values = scores.to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (scores.unmet_kwh < -METRIC_TOLERANCE).any()
            or not scores.jain.between(-METRIC_TOLERANCE, 1 + METRIC_TOLERANCE).all()):
        raise ValueError(f"Invalid cost, unmet energy, or Jain metric in {source}")
    peak = pd.to_numeric(table["peak_kw"], errors="raise")
    if peak.isna().any() or not peak.between(0, STATION_CAP_KW + POWER_TOLERANCE_KW).all():
        raise ValueError(f"Invalid peak power in {source}")
    reported = np.asarray([summary[metric] for metric in METRICS + ["peak_kw"]], dtype=float)
    observed = [*scores.mean(), peak.max()]
    if (summary.get("n_scenarios") != len(table) or not np.isfinite(reported).all()
            or not np.allclose(observed, reported, atol=METRIC_TOLERANCE, rtol=METRIC_TOLERANCE)):
        raise ValueError(f"Summary does not match scored rows: {source}")
    return scores


def load_scored_exports(handoff, root):
    expected_runs = run_roster(handoff["methods"])
    split = handoff["split"]
    if split not in {"test", "synthetic"}:
        raise ValueError("Expected official C6 scored exports or a synthetic handoff")
    expected_source = "real" if split == "test" else "fixture"
    frames, sources = {}, []
    for run in handoff["runs"]:
        summary_path, table_path = run["summary"], run["table"]
        summary_data = read_export(root, summary_path, ".json")
        table_data = read_export(root, table_path, "_per_scenario.parquet")
        summary = json.loads(summary_data)
        method = summary.get("algo") or summary.get("method")
        seed = summary.get("seed")
        if method in DETERMINISTIC and (seed is None or type(seed) is int and seed == 0):
            seed = None
        elif type(seed) is not int or method in DETERMINISTIC:
            raise ValueError(f"Invalid run seed: {summary_path}")
        key = (method, summary.get("tag"), seed)
        if key in frames or key not in expected_runs or ("identity" in run and key != run["identity"]):
            raise ValueError(f"Unexpected or duplicate run: {key}")
        if (summary.get("split"), summary.get("data_source")) != (split, expected_source):
            raise ValueError(f"Incorrect split or data source: {summary_path}")
        if split == "test" and any(summary.get(k) != handoff[k] for k in ("code_commit", "scenarios_sha256")):
            raise ValueError(f"Summary release metadata differs from C6: {summary_path}")
        mode = handoff["methods"][method].get("action_mode")
        if mode is not None and summary.get("action_mode", mode) != mode:
            raise ValueError(f"Summary action mode differs from the freeze: {summary_path}")
        table = pd.read_parquet(BytesIO(table_data), columns=SCENARIO_KEY + METRICS + ["peak_kw"])
        scores = checked_metrics(table, summary, table_path)
        frames[key] = pd.concat([table[SCENARIO_KEY], scores], axis=1)
        sources.append({
            "method": method, "tag": key[1], "seed": seed,
            "summary": summary_path, "summary_sha256": digest(summary_data),
            "table": table_path, "table_sha256": digest(table_data),
        })
    if frames.keys() != expected_runs:
        raise ValueError(f"Missing expected runs: {sorted(expected_runs - frames.keys())}")
    return frames, sources


def method_summary(per_seed):
    rows = []
    for method, runs in per_seed.groupby("method", sort=False):
        learned = method not in DETERMINISTIC
        has_ci = learned and len(runs) > 1
        row = {"method": method, "n_runs": len(runs), "n_training_seeds": len(runs) if learned else 0,
               "seed_ci": "95% bootstrap" if has_ci else
               ("unavailable (one training seed)" if learned else "unavailable (deterministic)")}
        for metric in GAP_COLUMNS:
            mean, lo, hi = bootstrap_ci(runs[metric], **BOOTSTRAP) if has_ci else (runs[metric].iloc[0], None, None)
            row.update({metric: mean, f"{metric}_lo": lo, f"{metric}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(handoff, root):
    if not handoff.get("release"):
        raise ValueError("A scored-export release identifier is required")
    overlap = handoff["methods"].keys() & handoff.get("unavailable", {}).keys()
    if overlap:
        raise ValueError(f"Methods also marked unavailable: {sorted(overlap)}")
    frames, sources = load_scored_exports(handoff, root.resolve())
    oracle_key = next(key for key in frames if key[0] == "oracle")
    oracle = frames[oracle_key]
    keys = scenario_keys(oracle).sort_values()
    expected_digest = handoff.get("scenario_key_sha256")
    if (not len(keys) or not keys.is_unique or handoff["scenario_count"] != len(keys)
            or (expected_digest is not None and expected_digest != scenario_key_digest(keys))):
        raise ValueError("Oracle coverage does not match the released scenario count and key digest")
    reference = align(oracle, keys, oracle_key)[METRICS]
    paired = pd.concat([
        paired_gaps(align(table, keys, key)[METRICS], reference, key[0], key[2])
        for key, table in sorted(frames.items())
    ], ignore_index=True)
    if not np.isfinite(paired[GAP_COLUMNS].to_numpy()).all():
        raise ValueError("Nonfinite paired gap")
    if not paired.loc[paired.method == "oracle", GAP_COLUMNS].eq(0).all().all():
        raise ValueError("Nonzero Oracle self-gap")
    per_seed = seed_mean_gaps(paired)
    return paired, per_seed, method_summary(per_seed), sources


def render_markdown(summary, handoff):
    lines = [
        f"# T6 Oracle gaps ({handoff['split']})", "",
        "| Method | Training seeds | " + " | ".join(UNITS) + " |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.to_dict("records"):
        cells = [plot_style.label(row["method"]), str(row["n_training_seeds"])]
        for metric in GAP_COLUMNS:
            cell = f"{row[metric]:.6g}"
            if row["n_training_seeds"] > 1:
                cell += f" [{row[f'{metric}_lo']:.6g}, {row[f'{metric}_hi']:.6g}]"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Positive values mean higher cost, greater unmet energy, or lower Jain than the Oracle.",
              "Brackets show the 95% bootstrap interval across training seeds. "
              "Seed-based intervals are unavailable for deterministic methods and single-seed runs."]
    if handoff.get("unavailable"):
        lines.extend(["", "Unavailable methods", "",
                      *(f"- {plot_style.label(method)} — {reason}"
                        for method, reason in sorted(handoff["unavailable"].items()))])
    return "\n".join(lines) + "\n"


def save_figure(summary, split, path):
    deterministic = summary[summary.method.isin(DETERMINISTIC)]
    learned = summary[~summary.method.isin(DETERMINISTIC)]
    limit = plot_style.MAX_COLOURED_SERIES
    panels = [summary] if len(learned) <= limit else [
        learned.iloc[:limit], pd.concat([learned.iloc[limit:], deterministic]),
    ]
    fig = Figure(figsize=(11, 2 + 0.37 * sum(map(len, panels))), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(panels), 3, squeeze=False)
    for channels, panel in zip(axes, panels):
        plot_style.check_panel(panel.method)
        for ax, metric, unit in zip(channels, GAP_COLUMNS, UNITS):
            ax.axvline(0, color="0.75", linewidth=1)
            for pos, row in enumerate(panel.to_dict("records")):
                method = row["method"]
                color = plot_style.style(method)["color"] if method in plot_style.LABELS else "0.35"
                ax.plot(row[metric], pos, "o", color=color, markersize=4)
                if row["n_training_seeds"] > 1:
                    ax.hlines(pos, row[f"{metric}_lo"], row[f"{metric}_hi"], color=color)
            ax.set_yticks(range(len(panel)), [plot_style.label(m) for m in panel.method])
            ax.invert_yaxis()
            ax.set_xlabel(unit)
    fig.suptitle(f"T6 Oracle gaps ({split})")
    fig.savefig(path, dpi=180)


def run(handoff_path, exports_root, output):
    data = handoff_path.read_bytes()
    handoff = json.loads(data)
    if handoff.get("split") != "synthetic":
        raise ValueError("Use the C6 release entry point for official exports")
    return write_outputs(handoff, exports_root, output, {"handoff_sha256": digest(data)})


def write_outputs(handoff, exports_root, output, provenance_extra):
    paired, per_seed, summary, sources = analyze(handoff, exports_root)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "pairs": output / "d6_oracle_gap_per_scenario.parquet",
        "seeds": output / "d6_oracle_gap_per_seed.csv",
        "summary": output / "d6_oracle_gap.csv",
        "table": output / "d6_oracle_gap.md",
        "figure": output / "d6_oracle_gap.png",
    }
    paired.to_parquet(paths["pairs"], index=False)
    per_seed.to_csv(paths["seeds"], index=False)
    summary.to_csv(paths["summary"], index=False)
    paths["table"].write_text(render_markdown(summary, handoff), encoding="utf-8")
    save_figure(summary, handoff["split"], paths["figure"])
    provenance = {
        "release": handoff["release"], "split": handoff["split"], **provenance_extra,
        "scenario_count": handoff["scenario_count"], "scenario_key_sha256": scenario_key_digest(
            scenario_keys(paired.loc[paired.method == "oracle"])),
        "runs": len(sources), "paired_rows": len(paired), "gap_definition": GAP_DEFINITION,
        "bootstrap": {**BOOTSTRAP, "unit": "training seed mean"},
        "unavailable": handoff.get("unavailable", {}), "sources": sources,
        "output_sha256": {path.name: digest(path.read_bytes()) for path in paths.values()},
    }
    (output / "d6_oracle_gap_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c6-root", required=True, type=Path, help="Root of the published scored export tree")
    parser.add_argument("--release-commit", required=True, help="Raghad's published C6 artifact commit SHA")
    parser.add_argument("--frozen", required=True, type=Path, help="Approved C6 freeze list")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.c6_root.resolve()
    handoff = official_handoff(root, args.frozen, args.release_commit)
    fields = ("code_commit", "scenarios_sha256", "release_metadata_sha256", "freeze_sha256")
    provenance = write_outputs(handoff, root, args.output_dir, {key: handoff[key] for key in fields})
    print(f"T6 {provenance['split']}: {provenance['runs']} runs, {provenance['paired_rows']} paired rows")


if __name__ == "__main__":
    main()
