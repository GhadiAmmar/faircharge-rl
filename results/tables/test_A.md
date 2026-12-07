| method | split | return | unmet_kwh | cost_eur_day | jain | min_served | served95_pct |
|---|---|---|---|---|---|---|---|
| D3QN | val (5 seeds) | -24.11 [-24.26, -23.96] | 9.62 [8.98, 10.30] | 10.19 [10.16, 10.23] | 0.987 [0.986, 0.988] | 0.683 [0.669, 0.699] | 89.52 [88.91, 90.14] |
| D3QN | test (5 seeds) | -21.23 [-21.35, -21.10] | 7.91 [7.37, 8.44] | 9.65 [9.63, 9.67] | 0.990 [0.989, 0.990] | 0.740 [0.732, 0.746] | 90.58 [90.09, 91.08] |
| QR-DQN | val (5 seeds) | -25.18 [-25.51, -24.84] | 14.09 [12.83, 15.35] | 9.96 [9.89, 10.03] | 0.981 [0.979, 0.983] | 0.608 [0.588, 0.628] | 86.27 [85.36, 87.04] |
| QR-DQN | test (5 seeds) | -22.45 [-22.89, -22.08] | 12.57 [11.39, 14.10] | 9.45 [9.39, 9.50] | 0.982 [0.980, 0.984] | 0.650 [0.625, 0.675] | 86.41 [84.80, 87.42] |

Paired against LLF on test, per day (Wilcoxon on the 46 test days; each day = mean over its 10 thinning seeds and over the method's seeds):

| method | test rank (of 16) | days better than LLF | return: median diff (p) | unmet kWh: median diff (p) | cost €/day: median diff (p) |
|---|---|---|---|---|---|
| D3QN | 12 | 1 | -1.781 (6e-09) | +7.239 (8e-09) | -0.306 (5e-09) |
| QR-DQN | 13 | 1 | -3.186 (6e-09) | +12.010 (8e-09) | -0.494 (5e-09) |

Mean and 95% bootstrap CI over seeds; val = best checkpoint of each seed on the 450 validation scenarios (selected on validation, so optimistic), test = the same checkpoint on the 460 test scenarios (C6). Rank by mean test return in results/tables/main_test.csv.
