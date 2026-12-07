| metric | main, laxity (5 seeds) | AB3, arrival (3 seeds) | AB3 - main [95% CI] | paired p (scenarios) |
|---|---|---|---|---|
| Cost (EUR/day) | 10.686 [10.685, 10.687] | 10.668 [10.655, 10.679] | -0.018 [-0.031, -0.007] | 2.1e-06 |
| Unmet (kWh/day) | 0.964 [0.930, 0.996] | 1.461 [1.185, 1.793] | +0.497 [+0.230, +0.822] | 1.3e-10 |
| Jain | 0.999 [0.998, 0.999] | 0.997 [0.996, 0.998] | -0.002 [-0.003, -0.001] | 1.7e-15 |
| Min served ratio | 0.946 [0.940, 0.951] | 0.899 [0.884, 0.925] | -0.046 [-0.063, -0.022] | 4.1e-15 |
| Served >= 95% (%) | 99.034 [98.938, 99.135] | 98.135 [97.567, 98.495] | -0.899 [-1.427, -0.534] | 5.1e-18 |
| Urgent served (%) | 99.881 [99.796, 99.967] | 98.865 [97.897, 99.638] | -1.016 [-1.965, -0.265] | 3.5e-17 |
| Return | -22.201 [-22.227, -22.175] | -22.326 [-22.392, -22.243] | -0.125 [-0.193, -0.049] | 3.1e-14 |

Per-car PPO, same tuned config, 450 validation scenarios, best checkpoint per seed. Seed-level means with 95% percentile-bootstrap CIs. Paired p: Wilcoxon signed-rank on per-scenario means averaged over seeds (450 scenarios). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO.
