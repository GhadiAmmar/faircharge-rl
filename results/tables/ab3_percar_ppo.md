| metric | main, laxity (5 seeds) | AB3, arrival (2 seeds) | AB3 - main [95% CI] | paired p (scenarios) |
|---|---|---|---|---|
| Cost (EUR/day) | 10.676 [10.660, 10.687] | 10.658 [10.658, 10.659] | -0.018 [-0.029, -0.002] | 0.0002 |
| Unmet (kWh/day) | 1.246 [0.957, 1.660] | 1.752 [1.747, 1.756] | +0.506 [+0.094, +0.794] | 2.5e-06 |
| Jain | 0.997 [0.995, 0.999] | 0.995 [0.994, 0.996] | -0.002 [-0.005, +0.000] | 0.00019 |
| Min served ratio | 0.922 [0.880, 0.947] | 0.877 [0.859, 0.895] | -0.045 [-0.085, -0.003] | 4.2e-07 |
| Served >= 95% (%) | 98.863 [98.379, 99.167] | 98.128 [97.913, 98.343] | -0.735 [-1.209, -0.220] | 1.1e-12 |
| Urgent served (%) | 99.268 [98.140, 99.988] | 97.933 [97.657, 98.208] | -1.335 [-2.192, -0.208] | 6.4e-15 |
| Return | -22.312 [-22.451, -22.219] | -22.508 [-22.516, -22.501] | -0.197 [-0.290, -0.058] | 8.4e-17 |

Per-car PPO, same tuned config, 450 validation scenarios, best checkpoint per seed. Seed-level means with 95% percentile-bootstrap CIs. Paired p: Wilcoxon signed-rank on per-scenario means averaged over seeds (450 scenarios). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO.
