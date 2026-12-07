# Stress tests on the test days (C, after C6)

Run once on 7 Dec 2026, after the single test run C6 (Playbook 2.6 allows the test days for stress tests after C6), with

```bash
PYTHONPATH=src python scripts/stress_test.py --split test --allow-test --rules --data real --stress <stress>
PYTHONPATH=src python scripts/stress_test.py --split test --allow-test --algos sac td3 pref_sac --data real --stress <stress>
```

one process per stress (arrivals_x1.5, limit_35kw, price_spikes, perfect_departures, noisy_departures), sizes from
`configs/eval.yaml` (`stress:`), transform seed 0. Code: an exported copy (`git archive`) of main at 5e36774, so the
`git_hash` field in the JSON files reads `unknown`. Checkpoints: the frozen entries of `results/frozen_for_test.yaml`.
Environment: Linux, Python 3.13, torch 2.15.0 (CPU), stable-baselines3 2.9.2, scikit-learn 1.9.1.

Contents: per stress folder, the five rules (`afap`, `rr`, `edf`, `llf`, `price_llf`) and C's frozen methods
(`sac_main_seed0-4`, `td3_main_seed0-4`, `pref_sac_pref_seed0-2`, Pref-SAC at the main weights), each a summary
`.json` and a `_per_scenario.parquet` (460 test scenarios). No run went above the station limit (50 kW, or 35 kW
under limit_35kw). Other members add their own methods with `--owner A|B|D` into the same folders.
