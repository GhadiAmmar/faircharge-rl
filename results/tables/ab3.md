| metric | main, laxity (5 seeds) | AB3, arrival (2 seeds) | AB3 - main [95% CI] | paired p (scenarios) |
|---|---|---|---|---|
| Cost (EUR/day) | 10.389 [10.207, 10.561] | 10.386 [10.356, 10.416] | -0.003 [-0.176, +0.184] | 0.022 |
| Unmet (kWh/day) | 6.271 [3.124, 9.910] | 7.112 [6.007, 8.218] | +0.841 [-2.917, +4.204] | 0.7 |
| Jain | 0.991 [0.986, 0.996] | 0.985 [0.985, 0.986] | -0.006 [-0.010, -0.001] | 0.011 |
| Min served ratio | 0.772 [0.684, 0.860] | 0.726 [0.721, 0.731] | -0.047 [-0.134, +0.042] | 0.0054 |
| Served >= 95% (%) | 93.404 [89.864, 96.486] | 93.077 [92.771, 93.384] | -0.327 [-3.409, +3.213] | 0.47 |
| Urgent served (%) | 93.311 [88.647, 97.181] | 92.401 [92.260, 92.541] | -0.911 [-4.780, +3.675] | 0.1 |
| Return | -23.516 [-24.379, -22.754] | -23.812 [-24.030, -23.594] | -0.296 [-1.098, +0.578] | 0.78 |

PPO, same tuned config, 450 validation scenarios, best checkpoint per seed. Seed-level means with 95% percentile-bootstrap CIs. Paired p: Wilcoxon signed-rank on per-scenario means averaged over seeds (450 scenarios). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO.
