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

## Run plan (after B2 is good)

Budget from `configs/eval.yaml`: 8 x 100k (seed 0), then best config x 5 seeds x 300k.

```bash
python -m faircharge.rl.train --algo ppo --tag tune_0 --seed 0 --config configs/algos/ppo_tune/tune_0.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_1 --seed 0 --config configs/algos/ppo_tune/tune_1.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_2 --seed 0 --config configs/algos/ppo_tune/tune_2.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_3 --seed 0 --config configs/algos/ppo_tune/tune_3.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_4 --seed 0 --config configs/algos/ppo_tune/tune_4.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_5 --seed 0 --config configs/algos/ppo_tune/tune_5.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_6 --seed 0 --config configs/algos/ppo_tune/tune_6.yaml --steps 100000
python -m faircharge.rl.train --algo ppo --tag tune_7 --seed 0 --config configs/algos/ppo_tune/tune_7.yaml --steps 100000
```

## Results (fill after runs)

| tag | best_val_return | unmet_kwh | notes |
|---|---:|---:|---|
| tune_0 |  |  |  |
| tune_1 |  |  |  |
| tune_2 |  |  |  |
| tune_3 |  |  |  |
| tune_4 |  |  |  |
| tune_5 |  |  |  |
| tune_6 |  |  |  |
| tune_7 |  |  |  |
