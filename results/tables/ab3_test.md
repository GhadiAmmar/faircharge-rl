| metric | main, laxity (5 seeds) | AB3, arrival (3 seeds) | AB3 − main matched seeds 0–2 [95% CI] | paired p (usable pairs) |
|---|---|---|---|---|
| Cost (EUR/day) | 9.794 [9.678, 9.897] | 9.653 [9.594, 9.738] | -0.150 [-0.286, -0.015] | 4.9e-19 (n=460) |
| Unmet (kWh/day) | 4.512 [2.239, 6.994] | 7.564 [5.896, 8.453] | +3.187 [-0.060, +6.392] | 4e-18 (n=460) |
| Jain | 0.993 [0.989, 0.996] | 0.978 [0.969, 0.983] | -0.015 [-0.017, -0.014] | 4.6e-33 (n=460) |
| Min served ratio | 0.824 [0.757, 0.889] | 0.683 [0.591, 0.744] | -0.152 [-0.183, -0.132] | 4.2e-34 (n=446) |
| Served >= 95% (%) | 93.959 [90.637, 96.690] | 90.067 [87.926, 91.175] | -3.951 [-6.198, -0.556] | 7.3e-18 (n=446) |
| Urgent served (%) | 92.906 [89.038, 96.333] | 88.807 [85.173, 91.632] | -4.172 [-7.366, -1.359] | 3.6e-19 (n=439) |
| Return | -20.478 [-21.070, -19.887] | -21.365 [-21.704, -20.943] | -1.014 [-1.717, -0.335] | 1.9e-29 (n=460) |

PROVISIONAL — Raghad's decision is recorded as unconfirmed in results/b6/ab3_held_out_authorization.json. Held-out AB3 numbers stay unofficial until she confirms (status approved, accepted, or authorized). PPO, same tuned config, 460 aligned test scenarios across 46 days (C6 main; B6 post-C6 AB3 eval). Absolute columns are seed-level means with 95% bootstrap CIs over all available seeds (main=5, AB3=3). The delta column is a **matched-seed** comparison on seeds {0, 1, 2} only (n=3); it is mean(AB3_s − main_s) over those seeds, so it need not equal the difference of the two absolute columns. Paired p: Wilcoxon on per-scenario means averaged over the same matched seeds. Usable pairs can be below 460 when a metric is NaN on either side (e.g. min_served / served95 often 446; urgent_served often 439). Hypothesis: sorting by laxity should help flat PPO more than Per-car PPO. AB3 was not in the C6 freeze list; test scores come from scripts/b6_eval_ab3_test.py (write-once; no --force). Provenance: results/b6/ab3_test_provenance.json.
