| metric | main, laxity (5 seeds) | AB3, arrival (3 seeds) | AB3 - main [95% CI] | paired p (scenarios) |
|---|---|---|---|---|
| Cost (EUR/day) | 9.794 [9.678, 9.897] | 9.653 [9.594, 9.738] | -0.150 [-0.286, -0.015] | 2.2e-14 |
| Unmet (kWh/day) | 4.512 [2.239, 6.994] | 7.564 [5.896, 8.453] | +3.187 [-0.060, +6.392] | 1.3e-13 |
| Jain | 0.993 [0.989, 0.996] | 0.978 [0.969, 0.983] | -0.015 [-0.017, -0.014] | 9.5e-28 |
| Min served ratio | 0.824 [0.757, 0.889] | 0.683 [0.591, 0.744] | -0.152 [-0.183, -0.132] | 5.8e-30 |
| Served >= 95% (%) | 93.959 [90.637, 96.690] | 90.067 [87.926, 91.175] | -3.951 [-6.198, -0.556] | 5.1e-15 |
| Urgent served (%) | 92.906 [89.038, 96.333] | 88.807 [85.173, 91.632] | -4.172 [-7.366, -1.359] | 2.1e-17 |
| Return | -20.478 [-21.070, -19.887] | -21.365 [-21.704, -20.943] | -1.014 [-1.717, -0.335] | 1.2e-18 |

PPO, same tuned config, 460 test scenarios across 46 days (C6 main; B6 post-C6 AB3 eval). Seed-level means with 95% percentile-bootstrap CIs. Paired p: Wilcoxon signed-rank on per-scenario means averaged over seeds (460 scenarios). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO. AB3 was not in the C6 freeze list; test scores come from scripts/b6_eval_ab3_test.py.
