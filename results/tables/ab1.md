| metric | main, w_f = 0.5 (5 seeds) | AB1, w_f = 0 (3 seeds) | AB1 - main [95% CI] | paired p (scenarios) |
|---|---|---|---|---|
| Cost (EUR/day) | 10.194 [10.158, 10.231] | 10.002 [9.947, 10.037] | -0.192 [-0.248, -0.137] | 2.8e-54 |
| Unmet (kWh/day) | 9.618 [8.984, 10.301] | 13.103 [12.577, 13.963] | +3.485 [+2.524, +4.458] | 1.2e-44 |
| Jain | 0.987 [0.986, 0.988] | 0.980 [0.979, 0.981] | -0.007 [-0.008, -0.006] | 1.6e-31 |
| Min served ratio | 0.683 [0.669, 0.699] | 0.601 [0.588, 0.607] | -0.083 [-0.101, -0.065] | 2.1e-31 |
| Served >= 95% (%) | 89.522 [88.909, 90.136] | 86.942 [86.629, 87.227] | -2.580 [-3.247, -1.892] | 3.6e-29 |
| Urgent served (%) | 90.448 [89.715, 91.180] | 87.030 [86.035, 87.621] | -3.417 [-4.523, -2.386] | 1e-20 |

D3QN, same tuned config, 450 validation scenarios, best checkpoint per seed. Seed-level means with 95% percentile-bootstrap CIs (the difference resamples the seeds of each group independently). Paired p: Wilcoxon signed-rank test on the per-scenario values averaged over seeds (450 scenarios). Return is not compared because the two rewards differ.
