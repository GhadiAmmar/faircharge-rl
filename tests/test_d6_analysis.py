"""Exercise the T6 driver with scored synthetic exports only."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from faircharge.eval.stats import bootstrap_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from oracle_gap_common import GAP_COLUMNS, METRICS, digest, scenario_key_digest, scenario_keys
from run_d6_analysis import DETERMINISTIC, analyze, official_handoff, run


@pytest.fixture
def scored(tmp_path):
    oracle = pd.DataFrame({
        "day": ["2030-01-01", "2030-01-01", "2030-01-02"],
        "thin_seed": [0, 1, 0],
        "price_day": ["2030-02-01", "2030-02-02", "2030-02-01"],
        "cost_eur_day": [2., 5., 7.],
        "unmet_kwh": [0., 1., 2.],
        "jain": [1., 0.95, 0.9],
        "peak_kw": [50., 40., 45.],
    })
    handoff = {
        "release": "synthetic-t6", "split": "synthetic", "scenario_count": len(oracle),
        "scenario_key_sha256": scenario_key_digest(scenario_keys(oracle)),
        "methods": {"oracle": {"tag": "main", "seeds": [None]},
                    "mpc": {"tag": "main", "seeds": [None]},
                    "bc": {"tag": "main", "seeds": list(range(5))}},
        "unavailable": {"pref_sac": "Synthetic roster"},
        "runs": [],
    }
    for method, spec in handoff["methods"].items():
        for seed in spec["seeds"]:
            k = (seed + 1) if seed is not None else int(method == "mpc")
            frame = oracle.copy()
            frame["cost_eur_day"] += k * np.array([1, -3, 8])
            frame["unmet_kwh"] += k * 0.25
            frame["jain"] -= k * 0.02
            stem = f"{method}_{seed}"
            table_path = f"{stem}_per_scenario.parquet"
            summary_path = f"{stem}.json"
            order = [1, 2, 0] if method == "bc" else [2, 1, 0]
            frame.iloc[order].to_parquet(tmp_path / table_path, index=False)
            summary = {"algo": method, "tag": spec["tag"], "seed": seed, "split": "synthetic",
                       "data_source": "fixture", "n_scenarios": len(frame), "peak_kw": frame.peak_kw.max(),
                       **frame[METRICS].mean().to_dict()}
            (tmp_path / summary_path).write_text(json.dumps(summary), encoding="utf-8")
            handoff["runs"].append({"table": table_path, "summary": summary_path})
    return handoff, tmp_path


def test_t6_outputs_and_signed_paired_cis(scored):
    handoff, root = scored
    path = root / "handoff.json"
    path.write_text(json.dumps(handoff), encoding="utf-8")
    output = root / "out"
    provenance = run(path, root, output)
    assert provenance["paired_rows"] == 21 and provenance["runs"] == 7
    assert provenance["handoff_sha256"] == digest(path.read_bytes())
    for source in provenance["sources"]:
        for kind in ("summary", "table"):
            assert source[f"{kind}_sha256"] == digest((root / source[kind]).read_bytes())
    for name, sha in provenance["output_sha256"].items():
        assert sha == digest((output / name).read_bytes())
    pairs = pd.read_parquet(output / "d6_oracle_gap_per_scenario.parquet")
    assert pairs.loc[pairs.method == "oracle", GAP_COLUMNS].eq(0).all().all()
    assert pairs.loc[(pairs.method == "bc") & (pairs.seed == 0), GAP_COLUMNS[0]].tolist() == [1, -3, 8]
    seeds = pd.read_csv(output / "d6_oracle_gap_per_seed.csv")
    np.testing.assert_allclose(seeds.loc[seeds.method == "bc", GAP_COLUMNS],
                               np.arange(1, 6)[:, None] * np.array([2, 0.25, 0.02]))
    summary = pd.read_csv(output / "d6_oracle_gap.csv").set_index("method")
    for metric, step in zip(GAP_COLUMNS, [2, 0.25, 0.02]):
        columns = [metric, f"{metric}_lo", f"{metric}_hi"]
        np.testing.assert_allclose(summary.loc["bc", columns].astype(float),
                                   bootstrap_ci(np.arange(1, 6) * step, n_boot=10_000, alpha=0.05, seed=0))
        assert summary.loc[["oracle", "mpc"], columns[1:]].isna().all().all()
    assert summary.loc["mpc", "seed_ci"] == "unavailable (deterministic)"
    assert "Synthetic roster" in (output / "d6_oracle_gap.md").read_text(encoding="utf-8")
    assert (output / "d6_oracle_gap.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("defect, match", [
    ("duplicate", "Scenario keys differ"),
    ("missing", "Scenario keys differ"),
    ("null_key", "Null scenario pairing key"),
    ("summary", "Summary does not match"),
    ("nonfinite", "Invalid cost, unmet energy, or Jain"),
    ("jain_range", "Invalid cost, unmet energy, or Jain"),
    ("unmet_range", "Invalid cost, unmet energy, or Jain"),
    ("peak_range", "Invalid peak power"),
    ("incomplete_seeds", "Missing expected runs"),
    ("duplicate_frozen_seed", "Invalid frozen seeds"),
    ("duplicate_run", "Unexpected or duplicate run"),
    ("reference_digest", "Oracle coverage"),
])
def test_t6_rejects_invalid_exports(scored, defect, match):
    handoff, root = scored
    last = handoff["runs"][-1]
    summary_path, table_path = root / last["summary"], root / last["table"]
    table = pd.read_parquet(table_path)
    summary = json.loads(summary_path.read_bytes())
    if defect == "incomplete_seeds":
        handoff["runs"].pop()
    elif defect == "duplicate_frozen_seed":
        handoff["methods"]["bc"]["seeds"].append(4)
    elif defect == "duplicate_run":
        handoff["runs"].append(last)
    elif defect == "reference_digest":
        handoff["scenario_key_sha256"] = "0" * 64
    elif defect == "summary":
        summary["jain"] = 0.1
    else:
        if defect == "duplicate":
            table = pd.concat([table.iloc[:2], table.iloc[:1]], ignore_index=True)
        elif defect == "missing":
            table = table.iloc[:-1]
        elif defect == "null_key":
            table.loc[0, "price_day"] = None
        elif defect == "nonfinite":
            table.loc[0, "cost_eur_day"] = np.inf
        elif defect == "jain_range":
            table.loc[0, "jain"] = 1.01
        elif defect == "unmet_range":
            table.loc[0, "unmet_kwh"] = -0.1
        elif defect == "peak_range":
            table.loc[0, "peak_kw"] = 50.1
        summary.update({"n_scenarios": len(table), "peak_kw": table.peak_kw.max(), **table[METRICS].mean().to_dict()})
        table.to_parquet(table_path, index=False)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        analyze(handoff, root)


@pytest.fixture
def c6_layout(tmp_path):
    """Create a fictional C6-shaped tree, separate from all project exports."""
    code, scenarios_hash, release = "1" * 40, "2" * 64, "3" * 40
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text(yaml.safe_dump([
        {"algo": "pref_sac", "tag": "pref", "seeds": [0, 1, 2], "action_mode": "priority"},
    ]), encoding="utf-8")
    release_file = tmp_path / "results/test/test_run.json"
    release_file.parent.mkdir(parents=True)
    release_file.write_text(json.dumps({"code_commit": code}), encoding="utf-8")
    frame = pd.DataFrame({
        "day": np.repeat(pd.date_range("2040-01-01", periods=46).strftime("%Y-%m-%d"), 10),
        "thin_seed": np.tile(np.arange(10), 46), "price_day": "2040-02-01",
        "cost_eur_day": 2., "unmet_kwh": 1., "jain": 0.95, "peak_kw": 50.,
    })
    runs = [
        (method, "main" if method in {"oracle", "mpc"} else "rules", None,
         f"results/test/{method}.json", f"results/test/{method}_per_scenario.parquet")
        for method in DETERMINISTIC
    ]
    for seed in range(3):
        folder = f"results/runs/pref_sac/pref/seed{seed}"
        runs.append(("pref_sac", "pref", seed, f"{folder}/test_summary.json", f"{folder}/test_per_scenario.parquet"))
    for method, tag, seed, summary_path, table_path in runs:
        full_path = tmp_path / summary_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        scores = frame.assign(cost_eur_day=2. + (seed or 0))
        scores.to_parquet(tmp_path / table_path, index=False)
        full_path.write_text(json.dumps({
            "algo": method, "tag": tag, "seed": seed, "split": "test", "data_source": "real",
            "n_scenarios": len(scores), "peak_kw": 50., "action_mode": "priority",
            "code_commit": code, "scenarios_sha256": scenarios_hash, **scores[METRICS].mean().to_dict(),
        }), encoding="utf-8")
    return tmp_path, frozen, release, release_file


def test_confirmed_c6_layout_and_three_approved_seeds(c6_layout):
    root, frozen, release, _ = c6_layout
    handoff = official_handoff(root, frozen, release)
    paired, _, report, _ = analyze(handoff, root)
    assert len(paired) == 460 * (len(DETERMINISTIC) + 3)
    pref = report.set_index("method").loc["pref_sac"]
    assert pref.n_training_seeds == 3
    metric = GAP_COLUMNS[0]
    np.testing.assert_allclose(pref[[metric, f"{metric}_lo", f"{metric}_hi"]].astype(float),
                               bootstrap_ci([0, 1, 2], n_boot=10_000, alpha=0.05, seed=0))


@pytest.mark.parametrize("defect, match", [
    ("code_commit", "Summary release metadata"),
    ("scenarios_sha256", "Summary release metadata"),
    ("release_count", "Invalid C6 release metadata"),
    ("seed", "Unexpected or duplicate run"),
    ("tag", "Unexpected or duplicate run"),
    ("action_mode", "Summary action mode"),
])
def test_confirmed_c6_rejects_inconsistent_metadata_or_identity(c6_layout, defect, match):
    root, frozen, release, release_file = c6_layout
    if defect == "release_count":
        path, key, value = release_file, "n_scenarios", 459
    else:
        path = root / "results/runs/pref_sac/pref/seed2/test_summary.json"
        key, value = defect, {"code_commit": "4" * 40, "scenarios_sha256": "4" * 64,
                              "seed": 1, "tag": "main", "action_mode": "meta"}[defect]
    summary = json.loads(path.read_bytes())
    summary[key] = value
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        analyze(official_handoff(root, frozen, release), root)
