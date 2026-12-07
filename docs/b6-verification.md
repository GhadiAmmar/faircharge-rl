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

## Per-car PPO seed 3 (Raghad / Member C)

Raghad confirmed the C6 export for `percar_ppo/main/seed3` is valid. In the **validation-only** dispatch check, seed 3’s raw actions differed from LLF, but **applied charging powers matched** across the validation steps; seed 2 differed at a small number of steps. On the published **test** split, seed 3’s per-scenario parquet is byte-identical to LLF (identical scored outcomes). All five seeds remain in `test_B` / `stress_B` / T6 aggregates. No C6 rerun.

## AB3 on the official test set

AB3 trains with `sort_slots_by=arrival` (main uses laxity). Checkpoints were trained in B5 and were **not** in `results/frozen_for_test.yaml`, so C6’s single official test run did not score them. B6 scores those existing checkpoints on the same 460 held-out scenarios after C6. This does **not** retrain, retune, or rewrite any C6 main/freeze artifact.

**Test-once protocol:** Clara is confirming with Raghad (Member C) that this post-C6 AB3 ablation eval is accepted under the test-once protocol. Until that OK is recorded, treat AB3 test numbers as B6 ablation evidence pending C sign-off. Provenance JSON states the same.

```bash
python scripts/b6_eval_ab3_test.py
python scripts/b6_analysis.py ab3 --algo ppo
python scripts/b6_analysis.py ab3 --algo percar_ppo
# or: python scripts/b6_analysis.py all   # includes ab3_all + provenance
```

- Inputs / outputs next to each run: `results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/test_{summary.json,per_scenario.parquet}`
- Tables: `results/tables/ab3_test.md`, `ab3_test_percar_ppo.md`, `ab3_test_all.csv`
- Provenance: `results/b6/ab3_test_provenance.json` (source hashes, matched seeds, usable scenario-pair counts)
- Log: `results/b6_ab3_eval.log`

**Matched-seed deltas:** Absolute columns use all available seeds (main 0–4, AB3 0–2). The **AB3 − main** column is a matched-seed comparison on seeds **{0, 1, 2} only** (`mean(AB3_s − main_s)`). It is not the difference of the two absolute columns. Scenario Wilcoxon uses the same matched seeds; usable pair counts are in the table note and provenance JSON.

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

## Replay clips (20 s target)

Two export-clip runs. Local machine had no ffmpeg, so `export_mp4` used the documented **Pillow GIF fallback** in `replay_core.py` (acceptable for demo evidence when ffmpeg is unavailable; MP4 is preferred when ffmpeg is present).

```bash
python -m faircharge.demo.export_clip --source results/runs/ppo/main/seed3 --scenario 0 --out results/figures/replay_demo_ppo.mp4
python -m faircharge.demo.export_clip --source results/runs/percar_ppo/main/seed0 --scenario 0 --out results/figures/replay_demo_percar.mp4
```

Command log (`results/b6_clip_evidence.log`) reports the nominal target `duration≈20.0s` from `n_frames / fps` with `fps = 96 / 20`. **Measured GIF playback duration** (sum of Pillow frame delays) is **19.20 s** for each file (96 × 200 ms), because the GIF writer quantizes the 4.8 fps interval.

| file | frames | target | measured GIF duration | writer |
|---|---:|---:|---:|---|
| `results/figures/replay_demo_ppo.gif` | 96 | 20.0 s | **19.20 s** | Pillow fallback |
| `results/figures/replay_demo_percar.gif` | 96 | 20.0 s | **19.20 s** | Pillow fallback |

## T1 briefing

Three-minute speaking script: `docs/b6-t1-briefing.md`.

## Provenance

- Test summaries and per-scenario parquet for **main**: written by C6 into each `results/runs/{ppo,percar_ppo}/main/seed*/`
- Frozen list: B entries in `results/frozen_for_test.yaml` (main, seeds 0–4 only)
- Stress: 5 stresses × 10 method runs (PPO + Per-car PPO, seeds 0–4) on the 460 test scenarios across 46 days
- AB3 test scores: B6 post-C6 evaluation via `scripts/b6_eval_ab3_test.py` + `results/b6/ab3_test_provenance.json`

## Spot checks

- `test_B`: PPO test return −20.48 (rank 11/16); Per-car PPO −19.40 (rank 1/16). Per-car − PPO median return +1.09 (p≈6e-14) on paired test days.
- `stress_B` limit_35kw Δ unmet ≈ +9.25 kWh/day (PPO), +5.45 (Per-car) vs each seed’s C6 test baseline.
- Wording: **460 test scenarios across 46 days**.
