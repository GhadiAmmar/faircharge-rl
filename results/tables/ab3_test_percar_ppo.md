| metric | main, laxity (5 seeds) | AB3, arrival (3 seeds) | AB3 − main matched seeds 0–2 [95% CI] | paired p (usable pairs) |
|---|---|---|---|---|
| Cost (EUR/day) | 9.974 [9.971, 9.977] | 9.952 [9.927, 9.965] | -0.022 [-0.044, -0.011] | 4.8e-10 (n=460) |
| Unmet (kWh/day) | 0.568 [0.483, 0.652] | 0.975 [0.700, 1.485] | +0.401 [+0.082, +0.869] | 1.3e-08 (n=460) |
| Jain | 0.999 [0.999, 0.999] | 0.997 [0.997, 0.998] | -0.002 [-0.003, -0.002] | 5.2e-20 (n=460) |
| Min served ratio | 0.968 [0.965, 0.971] | 0.914 [0.894, 0.937] | -0.052 [-0.069, -0.033] | 3.1e-19 (n=446) |
| Served >= 95% (%) | 99.353 [99.227, 99.465] | 98.427 [97.809, 98.784] | -0.873 [-1.307, -0.550] | 4.1e-15 (n=446) |
| Urgent served (%) | 99.679 [99.467, 99.873] | 98.468 [97.187, 99.275] | -1.116 [-2.150, -0.277] | 7.3e-14 (n=439) |
| Return | -19.397 [-19.414, -19.377] | -19.491 [-19.543, -19.434] | -0.099 [-0.182, -0.009] | 1.2e-10 (n=460) |

PROVISIONAL — Raghad's decision is recorded as unconfirmed in results/b6/ab3_held_out_authorization.json. Held-out AB3 numbers stay unofficial until she confirms (status approved, accepted, or authorized). Per-car PPO, same tuned config, 460 aligned test scenarios across 46 days (C6 main; B6 post-C6 AB3 eval). Absolute columns are seed-level means with 95% bootstrap CIs over all available seeds (main=5, AB3=3). The delta column is a **matched-seed** comparison on seeds {0, 1, 2} only (n=3); it is mean(AB3_s − main_s) over those seeds, so it need not equal the difference of the two absolute columns. Paired p: Wilcoxon on per-scenario means averaged over the same matched seeds. Usable pairs can be below 460 when a metric is NaN on either side (e.g. min_served / served95 often 446; urgent_served often 439). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO. AB3 was not in the C6 freeze list; test scores come from scripts/b6_eval_ab3_test.py (write-once; no --force). Provenance: results/b6/ab3_test_provenance.json.
