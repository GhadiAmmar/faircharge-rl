| metric | main, laxity (5 seeds) | AB3, arrival (3 seeds) | AB3 - main [95% CI] | paired p (scenarios) |
|---|---|---|---|---|
| Cost (EUR/day) | 10.389 [10.207, 10.561] | 10.265 [10.024, 10.416] | -0.124 [-0.400, +0.132] | 2.1e-14 |
| Unmet (kWh/day) | 6.271 [3.124, 9.910] | 8.583 [6.007, 11.524] | +2.312 [-2.006, +6.441] | 3.6e-09 |
| Jain | 0.991 [0.986, 0.996] | 0.980 [0.969, 0.986] | -0.011 [-0.022, -0.002] | 2.6e-28 |
| Min served ratio | 0.772 [0.684, 0.860] | 0.651 [0.500, 0.731] | -0.122 [-0.279, +0.025] | 6.4e-28 |
| Served >= 95% (%) | 93.404 [89.864, 96.486] | 91.681 [88.889, 93.384] | -1.723 [-5.750, +2.310] | 5.1e-11 |
| Urgent served (%) | 93.311 [88.647, 97.181] | 90.208 [85.824, 92.541] | -3.103 [-8.911, +2.439] | 8.5e-18 |
| Return | -23.516 [-24.379, -22.754] | -24.235 [-25.081, -23.594] | -0.719 [-1.820, +0.368] | 9.7e-14 |

PPO, same tuned config, 450 validation scenarios, best checkpoint per seed. Seed-level means with 95% percentile-bootstrap CIs. Paired p: Wilcoxon signed-rank on per-scenario means averaged over seeds (450 scenarios). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO.
