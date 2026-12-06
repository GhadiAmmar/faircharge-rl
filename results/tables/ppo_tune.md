# PPO hyperparameter draw (B3)

Drawn **before** any tune run. Seed `20261205` over the search space in `configs/algos/ppo.yaml`.

| id | tag | lr | n_steps | batch | ent_coef | net_arch | log_std_init | config |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 0 | `tune_0` | 1.0e-04 | 256 | 128 | 0.0 | [128x128] | 0.0 | `configs/algos/ppo_tune/tune_0.yaml` |
| 1 | `tune_1` | 3.0e-04 | 256 | 256 | 0.005 | [256x256] | -0.5 | `configs/algos/ppo_tune/tune_1.yaml` |
| 2 | `tune_2` | 1.0e-04 | 512 | 256 | 0.0 | [256x256] | -0.5 | `configs/algos/ppo_tune/tune_2.yaml` |
| 3 | `tune_3` | 3.0e-04 | 256 | 128 | 0.005 | [256x256] | 0.0 | `configs/algos/ppo_tune/tune_3.yaml` |
| 4 | `tune_4` | 3.0e-04 | 512 | 256 | 0.005 | [256x256] | 0.0 | `configs/algos/ppo_tune/tune_4.yaml` |
| 5 | `tune_5` | 3.0e-04 | 512 | 256 | 0.0 | [256x256] | 0.0 | `configs/algos/ppo_tune/tune_5.yaml` |
| 6 | `tune_6` | 3.0e-04 | 256 | 256 | 0.0 | [128x128] | -0.5 | `configs/algos/ppo_tune/tune_6.yaml` |
| 7 | `tune_7` | 3.0e-04 | 512 | 128 | 0.005 | [128x128] | -0.5 | `configs/algos/ppo_tune/tune_7.yaml` |

## Selection

**Winner: `tune_3`** (best validation return; copied into `configs/algos/ppo.yaml`).

Selection rule: highest `val_return` on 450 val scenarios; tie-break lower `unmet_kwh`.

## Results (8 x 100k, seed 0, eval_every 20k)

| tag | best_val_return | unmet_kwh | cost_eur | jain | beats_random | notes |
|---|---:|---:|---:|---:|---|---|
| tune_0 | -25.195 | 11.88 | 10.05 | 0.975 | yes | |
| tune_1 | -26.208 | 16.67 | 10.01 | 0.976 | yes | |
| tune_2 | -31.422 | 35.23 | 9.25 | 0.940 | no | |
| **tune_3** | **-23.728** | **7.12** | **10.39** | **0.990** | **yes** | **chosen** |
| tune_4 | -25.988 | 15.79 | 9.97 | 0.976 | yes | |
| tune_5 | -24.940 | 11.93 | 10.08 | 0.981 | yes | |
| tune_6 | -28.180 | 23.82 | 9.62 | 0.962 | yes | |
| tune_7 | -32.286 | 39.00 | 8.97 | 0.938 | no | |

Random priority baseline: val_return = -31.125.

## Main runs (5 x 300k, eval_every 20k)

Config: `configs/algos/ppo.yaml` (from `tune_3`). Requested 300000 steps; actual 301056 (`n_envs=8` x `n_steps=256` rollouts).

| seed | best_val_return | unmet_kwh | best_env_step | beats_random | path |
|---:|---:|---:|---:|---|---|
| 0 | -22.910 | 4.04 | 140000 | yes | `results/runs/ppo/main/seed0/` |
| 1 | **-22.492** | **2.36** | 200000 | yes | `results/runs/ppo/main/seed1/` |
| 2 | -24.887 | 12.29 | 301056 | yes | `results/runs/ppo/main/seed2/` |
| 3 | -22.964 | 3.44 | 260000 | yes | `results/runs/ppo/main/seed3/` |
| 4 | -24.325 | 9.24 | 301056 | yes | `results/runs/ppo/main/seed4/` |

Mean val_return **-23.516**, mean unmet **6.27 kWh**. Best seed: **1**.
Random priority baseline: val_return = -31.125.
