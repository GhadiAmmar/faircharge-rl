# B6 verification

B's test-set analysis after C6's single held-out run. No tuning or selection on test.

## Test rows

```bash
python scripts/b6_analysis.py test-rows
```

- Table: `results/tables/test_B.md` / `.csv`
- Methods: PPO and Per-car PPO (5 seeds each), validation vs test, rank in `main_test.csv` **by mean point estimate**, paired Wilcoxon vs LLF per test day
- Also: paired Per-car − PPO on the same test days
- Figure: `results/figures/B6_val_vs_test.png` (`python scripts/b6_analysis.py figures`)

## Per-car PPO seed 3 (Raghad / Member C)

Raghad confirmed the C6 export for `percar_ppo/main/seed3` is valid. In the **validation-only** dispatch check, seed 3’s raw actions differed from LLF, but **applied charging powers matched** across the validation steps; seed 2 differed at a small number of steps. On the published **test** split, seed 3’s per-scenario parquet is byte-identical to LLF (identical scored outcomes). All five seeds remain in `test_B` / `stress_B` aggregates. No C6 rerun.

## AB3 on the official test set (provisional until Raghad authorizes)

AB3 trains with `sort_slots_by=arrival` (main uses laxity). Checkpoints were trained in B5 and were **not** in `results/frozen_for_test.yaml`, so C6’s single official test run did not score them. B6 scored those existing checkpoints on the same 460 held-out scenarios after C6. This does **not** retrain, retune, or rewrite any C6 main/freeze artifact.

**Authorization (blocker for “official”):** record Raghad’s disposition in
[`results/b6/ab3_held_out_authorization.json`](../results/b6/ab3_held_out_authorization.json)
(`status`: `approved` | `accepted` | `authorized`). Until then AB3 tables are marked **PROVISIONAL**.

**Test-once safeguard:** `scripts/b6_eval_ab3_test.py` never overwrites existing
`test_summary.json` / `test_per_scenario.parquet`, has **no `--force`**, and refuses
`--force` / `--overwrite` if passed. New held-out writes additionally require the
authorization file above.

```bash
python scripts/b6_eval_ab3_test.py          # skips existing scores; refuses --force
python scripts/b6_analysis.py ab3 --algo ppo
python scripts/b6_analysis.py ab3 --algo percar_ppo
```

- Tables: `results/tables/ab3_test.md`, `ab3_test_percar_ppo.md`, `ab3_test_all.csv`
- Provenance: `results/b6/ab3_test_provenance.json`
- Authorization template: `results/b6/ab3_held_out_authorization.json`
- Log: `results/b6_ab3_eval.log`

**Matched-seed deltas:** Absolute columns use all available seeds (main 0–4, AB3 0–2). The **AB3 − main** column is matched seeds **{0, 1, 2}** only.

**Aligned vs usable pairs:** Scenario keys align on **460** test scenarios. Wilcoxon **usable pairs** drop NaNs and can be lower for some metrics (commonly **446** for `min_served` / `served95_pct`, **439** for `urgent_served_pct`). Each table row reports `n=` usable pairs; provenance lists `usable_pairs_by_metric`.

**Hash convention (provenance):** text-like files use SHA-256 after normalizing CRLF/CR → LF; binaries (`.parquet`, `.zip`) use raw bytes. Provenance also records C6 `evaluation_code_commit`, scenario manifest hash, freeze-list hash, and per-checkpoint SHA-256.

## Stress

```bash
python scripts/stress_test.py --split test --allow-test --owner B
python scripts/b6_analysis.py stress
python scripts/b6_analysis.py figures
```

- Inputs: `results/test/stress/{stress}/{ppo,percar_ppo}_main_seed{0..4}.json`
- Table: `results/tables/stress_B.md` / `.csv`
- Figure: `results/figures/B6_stress_deltas.png`

## Replay clips (20 s target)

ffmpeg unavailable → documented Pillow GIF fallback. Measured GIF duration **19.20 s** each (96 × 200 ms); nominal target 20.0 s. See `results/b6_clip_evidence.log`.

## T1 briefing

`docs/b6-t1-briefing.md` — AB3 minute kept **provisional** until Raghad confirms.
