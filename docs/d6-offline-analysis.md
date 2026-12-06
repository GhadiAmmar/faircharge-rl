# D6 offline Oracle-gap analysis

Run from the repository root after Raghad publishes the C6 commit and confirms
completion. Point to the published scored exports and the approved freeze file.

```powershell
.\.venv\Scripts\python.exe -B scripts/run_d6_analysis.py --c6-root C6_EXPORT_ROOT --release-commit C6_ARTIFACT_SHA --frozen APPROVED_FREEZE_YAML --output-dir results/d6
```

The driver checks `results/test/test_run.json` and verifies each summary's
`code_commit` and `scenarios_sha256`. When the release omits the scenario hash,
the default Oracle summary supplies it and every other summary must agree.
The published artifact commit is recorded separately from the code commit.
Every run must have exactly 460 unique, identical `(day, thin_seed, price_day)`
keys. An optional release key digest is checked if supplied. The output records
the independently calculated key digest from the scored exports.

Default Oracle, MPC and the five rules use `results/test/{stem}.json` and
`{stem}_per_scenario.parquet`. Learned methods use
`results/runs/{algo}/{tag}/seed{s}/test_summary.json` and
`test_per_scenario.parquet`. The approved freeze supplies expected algorithms,
tags and seed IDs. The file path and summary must identify the same run, and
reported action modes must match the freeze when supplied. A method absent
from the freeze is listed as unavailable. T6 uses the default-weight Oracle.
C6's Oracle grid and per-car exports are outside this comparison.

Outputs are a paired Parquet, per-seed CSV, method-level CSV and Markdown table,
PNG, and JSON provenance with SHA-256 hashes of the release metadata, freeze,
scores and outputs. Positive gaps indicate higher cost, more unmet energy or
lower Jain than the Oracle. Intervals use C's 95% percentile bootstrap with
10,000 draws and RNG seed 0 over the approved training-seed means. The seed
count appears in the table. Deterministic baselines and any learned method
with a single approved seed have point estimates and no seed-based interval.

## Validation benchmark

The approved benchmark used this PowerShell command from the repository root:

```powershell
.\.venv\Scripts\python.exe -B scripts/benchmark_d6_validation.py --threads 1 --output results/val/d6/decision_timing.json
```

The script checks the pinned 450-case validation manifest and calibrated
`thin_q`. It loads only train and validation rows from the real data files.
It checks the ten BC and Masked PPO main checkpoints and their configs against
the approved merged Git snapshot, and loads them through the shared registry.

Oracle measures LP construction and solve in seconds per day, excluding AFAP
admission and price extraction. MPC measures the full policy call in
milliseconds per step. BC and Masked PPO measure inference and action
processing in milliseconds per step, including live masking for Masked PPO.
The timer excludes checkpoint load, reset, environment stepping and scoring.
One validation case warms each solver or policy before the measured cases.
Expected counts are 450 Oracle solves and 43,200 decisions for MPC and for
each learned seed. The JSON records mean, median, sample SD, p95, counts, timing
boundaries, CPU and library thread settings. HiGHS retains its solver default.
Actual wall time was 668.850 seconds. See the
[validation timing summary](../results/val/d6/decision_timing_summary.md) for
results, speedups, timing limitations and provenance.

## Verification and remaining D6 work

The focused synthetic suite checks that the offline driver rejects duplicate
or missing pairing keys, inconsistent summaries and release metadata, invalid
metrics, and incorrect frozen identities or seed counts. It verifies zero
Oracle self-gaps, signed gaps, five- and three-seed bootstrap intervals, and
scored-input and artifact hashes.

The timing run used only the pinned validation cases and approved checkpoints.
The saved JSON verifies expected sample counts and finite, nonnegative
timing statistics. The 23 config and checkpoint hashes were checked again
after execution.

The official T6 analysis is pending Raghad's release and completion
confirmation. The BC and Masked PPO post-C6 stress runs remain pending too.
