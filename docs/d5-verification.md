# D5 validation and freeze handoff

The [paired Oracle-gap table](../results/tables/d5_oracle_gap_summary.csv)
covers 27 runs and 12,150 scenario pairs on the 450 cases in scenarios-v1.
The [per-seed table](../results/tables/d5_oracle_gap_per_seed.csv) includes
PPO main seeds 0 through 4 from B3 commit `9dca214b9ff51ba21d06abcee5a49e245bbd7cbb`.
Cost and unmet gaps are method minus Oracle. Jain shortfall is Oracle minus
method. Input hashes and unavailable methods are listed in the
[gap provenance](../results/val/d5/oracle_gap.json).

The matched allocator-versus-penalties comparison is published with D4
at `5572b1fa8c1322cd7945fb7eb55f26acc12f8f65` in
[`results/tables/ab4_matched_summary.csv`](https://github.com/GhadiAmmar/faircharge-rl/blob/5572b1fa8c1322cd7945fb7eb55f26acc12f8f65/results/tables/ab4_matched_summary.csv).
That table records cost, unmet energy, Jain, and pre-clipping overload events.

## Proposed entries for Member C

Add these entries to the shared freeze list after confirming that both
checkpoint sets are available on the agreed freeze base.

```yaml
- {method: BC, algo: bc, owner: D, tag: main, action_mode: priority, seeds: [0, 1, 2, 3, 4]}
- {method: Masked PPO, algo: masked_ppo, owner: D, tag: main, action_mode: meta, seeds: [0, 1, 2, 3, 4]}
```

The BC checkpoints are under `results/runs/bc/main/seed{0..4}/best_model.zip`
and the Masked PPO checkpoints are under
`results/runs/masked_ppo/main/seed{0..4}/best_model.zip`. The shared freeze list
and the `freeze-val` tag await team coordination.
