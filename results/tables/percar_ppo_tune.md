# percar_ppo validation tune (B4)

Drawn **before** any tune run. Seed `20261206` over the search space in `configs/algos/percar_ppo.yaml`.

| id | tag | learning_rate | encoder_hidden | n_steps | ent_coef | path |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `tune_0` | 1.0e-4 | 32 | 512 | 0.0 | `configs/algos/percar_ppo_tune/tune_0.yaml` |
| 1 | `tune_1` | 3.0e-4 | 64 | 256 | 0.0 | `configs/algos/percar_ppo_tune/tune_1.yaml` |
| 2 | `tune_2` | 1.0e-4 | 64 | 256 | 0.0 | `configs/algos/percar_ppo_tune/tune_2.yaml` |
| 3 | `tune_3` | 3.0e-4 | 32 | 512 | 0.0 | `configs/algos/percar_ppo_tune/tune_3.yaml` |
| 4 | `tune_4` | 1.0e-4 | 64 | 256 | 0.005 | `configs/algos/percar_ppo_tune/tune_4.yaml` |
| 5 | `tune_5` | 3.0e-4 | 32 | 256 | 0.0 | `configs/algos/percar_ppo_tune/tune_5.yaml` |
| 6 | `tune_6` | 3.0e-4 | 32 | 512 | 0.005 | `configs/algos/percar_ppo_tune/tune_6.yaml` |
| 7 | `tune_7` | 1.0e-4 | 64 | 512 | 0.0 | `configs/algos/percar_ppo_tune/tune_7.yaml` |

## Selection

**Winner: `tune_2`** (best validation return; copied into `configs/algos/percar_ppo.yaml`).

Selection rule: highest `val_return` on 450 val scenarios; tie-break lower `unmet_kwh`.

## Results (8 x 100k, seed 0, eval_every 20k)

| tag | best_val_return | unmet_kwh | cost_eur | jain | beats_random | notes |
|---|---:|---:|---:|---:|---|---|
| tune_0 | -26.972 | 18.04 | 9.44 | 0.937 | yes | |
| tune_1 | -22.302 | 1.22 | 10.67 | 0.998 | yes | |
| **tune_2** | **-22.231** | **0.94** | **10.69** | **0.998** | **yes** | **chosen** |
| tune_3 | -24.263 | 7.48 | 10.11 | 0.979 | yes | |
| tune_4 | -22.232 | 0.94 | 10.69 | 0.998 | yes | |
| tune_5 | -23.804 | 6.25 | 10.18 | 0.982 | yes | |
| tune_6 | -24.560 | 8.61 | 10.02 | 0.975 | yes | |
| tune_7 | -22.324 | 1.25 | 10.67 | 0.997 | yes | |

Random priority baseline: val_return = -31.125.

## Main runs (5 x 300k, eval_every 20k)

Config: `configs/algos/percar_ppo.yaml` (from `tune_2`). Requested 300000 steps; actual 301056 (`n_envs=8` x `n_steps=256` rollouts).

| seed | best_val_return | unmet_kwh | best_env_step | beats_random | path |
|---:|---:|---:|---:|---|---|
| 0 | -22.228 | 0.94 | 301056 | yes | `results/runs/percar_ppo/main/seed0/` |
| 1 | -22.234 | 0.95 | 200000 | yes | `results/runs/percar_ppo/main/seed1/` |
| 2 | -22.315 | 1.32 | 260000 | yes | `results/runs/percar_ppo/main/seed2/` |
| 3 | **-22.200** | **1.01** | 220000 | yes | `results/runs/percar_ppo/main/seed3/` |
| 4 | -22.581 | 2.01 | 120000 | yes | `results/runs/percar_ppo/main/seed4/` |

Mean val_return **-22.312**, mean unmet **1.25 kWh**. Best seed: **3**.
Random priority baseline: val_return = -31.125.
