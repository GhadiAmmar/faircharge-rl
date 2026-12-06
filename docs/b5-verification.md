# B5 verification

## Validation (main)

PPO and Per-car PPO main seeds (5 each) on the fixed 450 scenarios-v1 cases:

- Table: `results/tables/val_B.md` / `.csv`
- Curves: `results/figures/F2_curves_B.png`, `results/tables/curves_B.csv`

Mean return (bootstrap over seeds): PPO **−23.52**, Per-car PPO **−22.31**. Mean unmet: PPO **6.27** kWh/day, Per-car **1.25** kWh/day.

**Retrain note (B4 review):** after PR #22 fixes (occupied pooled context for all heads + trainable `log_std`), Per-car PPO checkpoints are architecture-incompatible with the corrected policy. PPO main stands. Per-car tune → main → AB3 must be regenerated under the fixed code before C6; freeze-list percar entry stays provisional until those runs finish.

## AB3 (unsorted slots)

Retrain both methods with `--set sort_slots_by=arrival` under tag `ab3`, seeds 0–2, 300k steps, same tuned configs as main. Hypothesis from the playbook: laxity sorting should help flat PPO more than the per-car encoder.

- Runs: `results/runs/{ppo,percar_ppo}/ab3/seed{0,1,2}/`
- Tables: `results/tables/ab3.md` (PPO) and `results/tables/ab3_percar_ppo.md`
- PPO AB3: seeds 0–1 done; seed 2 in progress at verification time.
- Per-car AB3: provisional under the pre-fix policy; will be redone after the corrected main seeds.

## Replay tool

```bash
streamlit run app/replay.py
python -m faircharge.demo.export_clip --source results/runs/ppo/main/seed3 --scenario 0 --out results/figures/replay_demo.mp4
```

Core recording helpers live in `src/faircharge/demo/replay_core.py`. Smoke: `tests/test_replay_tool.py`.

## Freeze list

Appended B's entries only:

```yaml
- {method: PPO, algo: ppo, owner: B, tag: main, action_mode: priority, seeds: [0, 1, 2, 3, 4]}
- {method: Per-car PPO, algo: percar_ppo, owner: B, tag: main, action_mode: priority, seeds: [0, 1, 2, 3, 4]}
```

Checked with `python scripts/b5_analysis.py check-frozen` (paths + status). Live reload: all five PPO main checkpoints load and act; Per-car main zips need the post-fix retrain before they load under the corrected `PercarActorCriticPolicy`.
