# B7 verification

Member B report sections and slide scripts. No new training or test evaluation.

## Files

- `report/B7_Clara.md` — II-C, III-B, IV-D2, VI-B2, plus VII-A (4 sentences), T1 rows, T2 rows, contribution line, BibTeX keys
- `slides/B7_speaker_notes.md` — slides 2, 3, 9 and 10 with animation order and word-for-word notes; demo hook and PPO-clip narration

## Number sources

| Claim | File |
|---|---|
| PPO tune_3 −23.73 | `results/tables/ppo_tune.md` |
| Per-car tune_5 −22.17 | `results/tables/percar_ppo_tune.md` |
| Val / test means and ranks | `results/tables/val_B.md`, `results/tables/test_B.md` |
| AB3 validation | `results/tables/ab3.md`, `ab3_percar_ppo.md` |
| AB3 test (provisional) | `results/tables/ab3_test.md`, `ab3_test_percar_ppo.md` |
| Stress 35 kW | `results/tables/stress_B.md` |
| Curves | `results/figures/F2_curves_B.png` (five-seed mean, pointwise 95% bootstrap CI) |

Held-out AB3 stays marked provisional, matching `results/b6/ab3_held_out_authorization.json`.

## Not in this commit

Shared sections (Abstract, I, IV-A, VII-B) are B8. The merged PPTX is the shared deck; these notes are the B slides to paste in.
