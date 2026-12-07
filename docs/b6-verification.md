# B6 verification

B's test-set analysis after C6's single held-out run. No tuning or selection on test.

## Test rows

```bash
python scripts/b6_analysis.py test-rows
```

- Table: `results/tables/test_B.md` / `.csv`
- Methods: PPO and Per-car PPO (5 seeds each), validation vs test, rank in `main_test.csv`, paired Wilcoxon vs LLF per test day
- Also: paired Per-car − PPO on the same test days
- Figure: `results/figures/B6_val_vs_test.png` (`python scripts/b6_analysis.py figures`)

## AB3 on the official test set

AB3 trains with `sort_slots_by=arrival` (main uses laxity). Checkpoints were trained in B5; they were **not** in `results/frozen_for_test.yaml`, so C6 did not score them. B6 evaluates them on the same 460 test scenarios after C6:

```bash
python scripts/b6_eval_ab3_test.py
python scripts/b6_analysis.py ab3 --algo ppo
python scripts/b6_analysis.py ab3 --algo percar_ppo
```

- Inputs / outputs next to each run: `results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/test_summary.json` (+ parquet)
- Tables: `results/tables/ab3_test.md`, `ab3_test_percar_ppo.md`, `ab3_test_all.csv`
- Log: `results/b6_ab3_eval.log`

## Stress

```bash
python scripts/stress_test.py --split test --allow-test --owner B
python scripts/b6_analysis.py stress
python scripts/b6_analysis.py figures
```

- Inputs: `results/test/stress/{stress}/{ppo,percar_ppo}_main_seed{0..4}.json`
- Table: `results/tables/stress_B.md` / `.csv`
- Figure: `results/figures/B6_stress_deltas.png`
- Stresses: arrivals_x1.5, limit_35kw, price_spikes, perfect_departures, noisy_departures

## Replay clips (20 s)

Two successful export-clip runs (ffmpeg unavailable → Pillow GIF fallback; duration still targets 20 s):

```bash
python -m faircharge.demo.export_clip --source results/runs/ppo/main/seed3 --scenario 0 --out results/figures/replay_demo_ppo.mp4
python -m faircharge.demo.export_clip --source results/runs/percar_ppo/main/seed0 --scenario 0 --out results/figures/replay_demo_percar.mp4
```

Evidence (`results/b6_clip_evidence.log`):

```
[replay] wrote results\figures\replay_demo_ppo.gif  frames=96 fps=4.80 duration≈20.0s  return=-19.598 unmet=18.798 jain=0.993
[replay] wrote results\figures\replay_demo_percar.gif  frames=96 fps=4.80 duration≈20.0s  return=-14.131 unmet=0.000 jain=1.000
```

Committed media: `results/figures/replay_demo_ppo.gif`, `results/figures/replay_demo_percar.gif`.

## T1 briefing

Three-minute speaking script: `docs/b6-t1-briefing.md`.

## Provenance

- Test summaries and per-scenario parquet for **main**: written by C6 into each `results/runs/{ppo,percar_ppo}/main/seed*/`
- Frozen list: B entries in `results/frozen_for_test.yaml` (main, seeds 0–4 only)
- Stress: 5 stresses × 10 method runs (PPO + Per-car PPO, seeds 0–4) on the 460 test scenarios across 46 days
- AB3 test scores: B6 post-C6 evaluation via `scripts/b6_eval_ab3_test.py` (ablation; not a second C6 run)

## Spot checks

- `test_B`: PPO test return −20.48 (rank 11/16); Per-car PPO −19.40 (rank 1/16). Per-car − PPO median return +1.09 (p≈6e-14) on paired test days.
- Raghad confirmed that Per-car PPO main seed3’s LLF-equivalent test outcomes are genuine. All five seeds are retained in `test_B` / `stress_B`.
- `stress_B` limit_35kw Δ unmet ≈ +9.25 kWh/day (PPO), +5.45 (Per-car) vs each seed’s C6 test baseline.
- Wording: stress and docs say **460 test scenarios across 46 days** (not “460 test days”).
