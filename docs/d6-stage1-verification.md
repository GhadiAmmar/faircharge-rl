# D6 Stage 1 — official test Oracle gaps

C6 ran once from code commit `9a828844838b6efda86a67d56dc7de6f5a63599a`.
The results landed in `96ffa3fa20d63be59e8251a7e6e5e35d2df2ffe8`
(PR #24). This analysis pins `5e36774a8a0eb9b4b1a7de260b8c9a371f4c9786`
(PR #25), which contains the final comparison tables and the same C6 exports.
The release reports 85 successful jobs, 460 real scenarios per job,
zero failed jobs, and zero station-cap violations.

## Verification and provenance

- Verified all 85 summary/Parquet pairs against C6's job metadata. Every
  export had the same 460 unique `(day, thin_seed, price_day)` keys.
  Recomputed summary metrics matched exactly across 39,100 scored rows.
  The T6 metrics and peak power were finite in every row. Only the shared
  evaluator's denominator-dependent metrics contained undefined values.
- The executed freeze matches the published freeze. BC is in priority
  mode and Masked PPO is in meta mode, both with seeds 0–4. The audit
  matched the saved run identities and the 16 published method aggregates.
  Maximum recorded station power across the 85 jobs was
  50.000000000000014 kW, within the evaluator's 1e-6 kW tolerance.
- T6 uses 50 default-weight runs, including 43 learned runs and seven
  deterministic jobs. The joined output has 23,000 rows, with no missing
  or duplicate pairs. All 460 Oracle self-pairs are exactly zero. Eight
  nondefault Oracle points and 27 Pref-SAC grid runs passed the input audit
  and are outside T6. The default Oracle represents the ninth Oracle
  point at weights (1, 6, 0.5).
- The audited paths match 216 Git blobs at the pinned release, including
  release metadata, freeze, scored pairs, learned run configs, and the
  published main comparison CSV. The T6 provenance records SHA-256 hashes
  for the source and generated files. Text hashes use LF, and binary hashes
  use the original bytes. The paired-key digest is
  `4df4d101d569e7ecb7680eb6ba348ddd19ff6de5117d76d448a65e0613aef47e`.
  The scenario-manifest SHA-256 came from C6 metadata.
- Focused synthetic analysis tests completed with **20 passing**. The
  analysis read only scored exports and metadata, with no scenario-manifest
  reads or policy execution.

Reproduce the table from the pinned scored exports in PowerShell:

```powershell
.\.venv\Scripts\python.exe -B scripts/run_d6_analysis.py --c6-root . --release-commit 5e36774a8a0eb9b4b1a7de260b8c9a371f4c9786 --frozen results/frozen_for_test.yaml --output-dir results/d6
```

The [T6 table](../results/d6/d6_oracle_gap.md) reports signed gaps. Cost and
unmet energy are method minus Oracle, and Jain shortfall is Oracle minus
method. Learned intervals use a 95% percentile bootstrap over the approved
seed means, with 10,000 draws and RNG seed 0. Pref-SAC uses three seeds.
Deterministic rows show point estimates. Figure panels have separate
horizontal scales.

## Per-car PPO seed 3 review resolution

Member C confirmed that C6 loaded the correct frozen seed 3 checkpoint and
that the evaluation and export were valid. The checkpoint was selected at
280,000 steps. See the [run folder](../results/runs/percar_ppo/main/seed3),
its [validation curve](../results/runs/percar_ppo/main/seed3/curves.csv),
the [LLF validation summary](../results/val/llf.json) and the
[C6 run ledger](../results/test/test_run.json).

In Member C's validation-only replay, seed 3's raw actions differed from LLF's
but their applied charging powers matched at all 43,200 steps across the
450 validation scenarios. Seed 2's applied powers differed at 134 validation
steps. On test, the published seed 3 and LLF per-scenario Parquets are
byte-identical, as are their scored per-car logs. These test exports establish
identical published outcomes. They do not record stepwise dispatch.

All five seeds remain in C6 and T6. No test rerun or change to results was
needed. The [T6 provenance](../results/d6/d6_oracle_gap_provenance.json)
records this review resolution.

## Interpretation

- Masked PPO is close to the reference at **+€0.275628/day**, **+0.656150
  kWh/day** unmet, and **0.00140530** Jain shortfall. Its unmet-gap 95% CI
  is **[0.497641, 0.857144] kWh/day**. Per-car PPO's unmet gap is
  **+0.567750 kWh/day** and LLF's is **+0.453270 kWh/day**.
- BC shows the largest unmet gap at **+40.1466 kWh/day** (95% CI
  **[30.4544, 49.6975]**) and the largest Jain shortfall at **0.215218**.
  BC costs **€1.62993/day less** than the Oracle, alongside substantially
  lower service. MPC likewise costs **€0.783598/day less**, with **+19.0579
  kWh/day** unmet and **0.0696765** Jain shortfall. These cost gaps should
  be interpreted alongside the service gaps.
- The perfect-foresight Oracle is the reference for the LP objective,
  which uses a terminal minimum served-ratio fairness proxy. The shared
  evaluation reward includes per-step fairness. The Oracle's held-out
  return was **−23.521949**, below Masked PPO's **−19.461573**, so the LP
  objective does not support an upper-bound claim about shared return.

The prior validation-only timing benchmark is unchanged. Post-C6 stress
tests for BC and Masked PPO remain separate.
