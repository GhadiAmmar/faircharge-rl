# D4 validation evidence

All reported runs used the fixed scenarios-v1 validation release at B2 commit
`0a7f33c7c6dbdea7f6f91d48768eda9b4bc70cb5`. Each run used all 450 validation cases
with `thin_q=0.516109375`. The experiments used training and validation only.

## Masked PPO

The eight tuning runs and five main seeds are in
[`results/runs/masked_ppo/`](../results/runs/masked_ppo/).
[`tune_2`](../configs/algos/tune/masked_ppo/tune_2.yaml) won by validation return
and its settings are preserved in [`masked_ppo_tuned.yaml`](../configs/algos/masked_ppo_tuned.yaml).
Tuning runs requested 100,000 steps and completed 100,096 or 100,352. Main seeds
requested 300,000 steps and all completed 300,032. The runs scored the final
post-rollout model and selected the best checkpoint by validation return.
Selected steps for main seeds 0 through 4 were 20,000, 20,000, 120,000, 80,000,
and 300,032.

Run configs record `374964a099bec546acb3907624a0d778aaef3e39-dirty` because the
reviewed D4 source had yet to be committed at execution time. The working-tree
SHA-256 of `src/faircharge/rl/masked_ppo.py` was
`5ca18f578dddda543d775ce34dd7ae5083ba4b2310f889a9cc1c51cea6d09c46`, measured
before staging. Run configs record CPU Torch 2.15.0, Stable-Baselines3 2.9.2,
and sb3-contrib 2.9.2. Timing and timestep accounting are included per run.
`tune_0` predates the mask telemetry. Its other artifacts are complete, and
it was retained without a rerun. All five main seeds contribute to the
[hourly mask statistics](../results/tables/masked_ppo_mask_by_hour.csv).
The [tuning table](../results/tables/tune_masked_ppo.csv) and [main summary](../results/tables/masked_ppo_main_summary.csv)
retain the full-precision results.

## AB4 raw-power PPO

The three raw-power runs are in [`results/runs/ppo/ab4/`](../results/runs/ppo/ab4/).
The config preserves B3 `tune_3` from `aab24f19bf56d48f18be3c0e4b99486c1d9effd6`,
with power mode, urgency shield disabled, and an untuned penalty coefficient of 1.0.
The penalty is minus excess kW divided by 50, after port and remaining-energy bounds
and before station scaling. The runs used the reviewed harness fix from B3,
cherry-picked locally as `ebd0e6439261d895f3b92908c6eec0b89c6f4a5d`.

Each seed completed 301,056 of 300,000 requested steps. The selected checkpoints
were at 301,056, 280,000, and 301,056 steps. The per-seed summaries, plots,
diagnostics, and [verification metadata](../results/val/ab4/ab4_raw_power_verification.json)
are raw-arm evidence. No overloads occurred in the 129,600 selected-checkpoint
validation decisions, so shaped and original-objective returns coincide for
these checkpoints. Training-time overload telemetry is unavailable.

## Matched AB4 comparison

The allocator checkpoint and normalizer pairs came from B3 follow-up PR #16
at `9dca214b9ff51ba21d06abcee5a49e245bbd7cbb`. Both arms were reloaded and
evaluated with the original objective and fixed validation cases for seeds 0
through 2. The replay reproduced each arm's saved validation metrics. The
[paired table](../results/tables/ab4_matched_summary.csv) reports means and
sample standard deviations, with raw-minus-allocator differences.
[Per-seed scores](../results/tables/ab4_matched_per_seed.csv),
[curves](../results/figures/ab4_matched_curves.png), and
[provenance](../results/val/ab4/ab4_matched_provenance.json) are included.
The selected checkpoints from both arms had zero validation overloads.
The raw-power policies delivered much less energy and had more unmet demand.
Training-time overload counts are unavailable. The uniform power comparator
remains a sanity check.
