# B6 verification

B's test-set analysis after C6's single held-out run. No tuning or selection on test.

## Test rows

```bash
python scripts/b6_analysis.py test-rows
```

- Table: `results/tables/test_B.md` / `.csv`
- Methods: PPO and Per-car PPO (5 seeds each), validation vs test, rank in `main_test.csv`, paired Wilcoxon vs LLF per test day
- Also: paired Per-car − PPO on the same test days

## Stress

```bash
python scripts/stress_test.py --split test --allow-test --owner B
python scripts/b6_analysis.py stress
```

- Inputs: `results/test/stress/{stress}/{ppo,percar_ppo}_main_seed{0..4}.json`
- Table: `results/tables/stress_B.md` / `.csv`
- Stresses from `eval/stress.py` / `configs/eval.yaml`: arrivals_x1.5, limit_35kw, price_spikes, perfect_departures, noisy_departures

## Provenance

- Test summaries and per-scenario parquet: written by C6 into each `results/runs/{ppo,percar_ppo}/main/seed*/`
- Frozen list: B entries in `results/frozen_for_test.yaml` (main, seeds 0–4)
- Stress: 5 stresses × 10 method runs (PPO + Per-car PPO, seeds 0–4) on the 460 test scenarios; outputs under `results/test/stress/`

## Spot checks (post-C6)

- `test_B`: PPO test return −20.48 (rank 11/16); Per-car PPO −19.40 (rank 1/16). Per-car − PPO median return +1.09 (p≈6e-14) on paired test days.
- `stress_B` limit_35kw Δ unmet ≈ +9.25 kWh/day (PPO), +5.45 (Per-car) vs each seed’s C6 test baseline.
- Note for reviewers: C6 `percar_ppo` main seed3 test parquet matches LLF byte-for-byte; T6/Per-car aggregates that include seed3 inherit that C6 artifact.
