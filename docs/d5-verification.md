# D5 validation and freeze handoff

The [paired Oracle-gap table](../results/tables/d5_oracle_gap_summary.csv)
covers 37 runs and 16,650 scenario pairs on the 450 cases in scenarios-v1.
The [per-seed table](../results/tables/d5_oracle_gap_per_seed.csv) includes
PPO main seeds 0 through 4 from B3 commit `9dca214b9ff51ba21d06abcee5a49e245bbd7cbb`.
It also includes five SAC runs from `e662243` and five TD3 runs from
`6ef09c9`. Pref-SAC remains provisional pending Member C's 19:00 Beirut
confirmation and is excluded from the official table.
Cost and unmet gaps are method minus Oracle. Jain shortfall is Oracle minus
method. Input hashes and unavailable methods are listed in the
[gap provenance](../results/val/d5/oracle_gap.json).

The matched allocator-versus-penalties comparison is published with D4
at `5572b1fa8c1322cd7945fb7eb55f26acc12f8f65` in
[`results/tables/ab4_matched_summary.csv`](https://github.com/GhadiAmmar/faircharge-rl/blob/5572b1fa8c1322cd7945fb7eb55f26acc12f8f65/results/tables/ab4_matched_summary.csv).
That table records cost, unmet energy, Jain, and pre-clipping overload events.

## LP objective and evaluation return

The Oracle is a perfect-foresight reference for the LP objective. It minimizes
normalized electricity cost and unmet demand, with the fairness term
`-w_f * T * z`. Here `z` is bounded by each admitted car's final
delivered-to-requested ratio. At the default weights the coefficient on `z`
is -48. When final service is nearly complete, schedules with the same final
ratios can have different charging trajectories.

Oracle and SAC are scored with the shared, undiscounted environment reward.
Both use weights (1, 6, 0.5) and an unmet-energy scale of 20 kWh. Cost is
divided by the scenario price day's mean price times 50 kW times 0.25 h.
The evaluation fairness term sums `-w_f * (1 - J_t)` over the day, using
the on-track ratios of cars present at each step. The table's terminal Jain
metric instead uses final served ratios. AFAP supplies the Oracle admission
list, and the official Oracle replay applies the LP powers in power mode.
Its replay score serves as a shared-reward baseline. An upper bound on that
reward would need a separate argument for the shared objective.

The signed contributions below come from the 450 saved validation cases,
with SAC averaged across its five official seeds. Intermediate fairness was
recovered by subtracting the normalized cost and unmet contributions from
each saved return. The saved Oracle run at `w_f=0` had a maximum absolute
residual below `8e-15`.

| Mean reward contribution per day | Oracle | SAC | SAC minus Oracle |
| --- | ---: | ---: | ---: |
| Normalized cost | -19.944 | -21.281 | -1.337 |
| Unmet demand | 0.000 | -0.992 | -0.992 |
| Intermediate fairness | -6.634 | -0.453 | +6.181 |
| Total return | -26.578 | -22.726 | +3.852 |

SAC's smaller intermediate fairness penalty explains its higher return.
The Oracle had lower cost, virtually zero unmet demand, and terminal Jain 1.0.
The D5 cost, unmet, and terminal Jain gaps retain their existing meanings.
The [reward decomposition provenance](../results/val/d5/oracle_reward_decomposition.json)
records the source artifacts and equations.

## Proposed entries for Member C

Both checkpoint sets are available on `main` at `0483083`. Coordinate
these entries and the final freeze base with Member C.

```yaml
- {method: BC, algo: bc, owner: D, tag: main, action_mode: priority, seeds: [0, 1, 2, 3, 4]}
- {method: Masked PPO, algo: masked_ppo, owner: D, tag: main, action_mode: meta, seeds: [0, 1, 2, 3, 4]}
```

The BC checkpoints are under `results/runs/bc/main/seed{0..4}/best_model.zip`
and the Masked PPO checkpoints are under
`results/runs/masked_ppo/main/seed{0..4}/best_model.zip`. The shared freeze list
and the `freeze-val` tag await team coordination.
