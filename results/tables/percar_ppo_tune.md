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

## Results (8 x 100k, seed 0, eval_every 20k)

(pending)
