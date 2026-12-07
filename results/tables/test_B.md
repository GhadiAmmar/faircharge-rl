| method | split | return | unmet_kwh | cost_eur_day | jain | min_served | served95_pct |
|---|---|---|---|---|---|---|---|
| PPO | val (5 seeds) | -23.52 [-24.38, -22.75] | 6.27 [3.12, 9.91] | 10.39 [10.21, 10.56] | 0.991 [0.986, 0.996] | 0.772 [0.684, 0.860] | 93.40 [89.86, 96.49] |
| PPO | test (5 seeds) | -20.48 [-21.07, -19.89] | 4.51 [2.24, 6.99] | 9.79 [9.68, 9.90] | 0.993 [0.989, 0.996] | 0.824 [0.757, 0.889] | 93.96 [90.64, 96.69] |
| Per-car PPO | val (5 seeds) | -22.20 [-22.23, -22.17] | 0.96 [0.93, 1.00] | 10.69 [10.68, 10.69] | 0.999 [0.998, 0.999] | 0.946 [0.940, 0.951] | 99.03 [98.94, 99.13] |
| Per-car PPO | test (5 seeds) | -19.40 [-19.41, -19.38] | 0.57 [0.48, 0.65] | 9.97 [9.97, 9.98] | 0.999 [0.999, 0.999] | 0.968 [0.965, 0.971] | 99.35 [99.23, 99.47] |

Paired against LLF on test, per day (Wilcoxon on the 46 test days; each day = mean over its 10 thinning seeds and over the method's seeds):

| method | test rank by mean point estimate (of 16) | days better than LLF | return: median diff (p) | unmet kWh: median diff (p) | cost €/day: median diff (p) |
|---|---|---|---|---|---|
| PPO | 11 | 1 | -1.072 (6e-14) | +4.203 (5e-09) | -0.193 (3e-14) |
| Per-car PPO | 1 | 19 | +0.000 (0.6) | +0.000 (0.02) | +0.000 (0.1) |

Paired Per-car PPO minus flat PPO on the same test days:

| metric | median diff (Per-car − PPO) | p |
|---|---|---|
| return | +1.088 | 6e-14 |
| unmet_kwh | -4.153 | 5e-09 |
| cost_eur_day | +0.186 | 3e-14 |
| jain | +0.005 | 8e-09 |

Mean and 95% bootstrap CI over seeds; val = best checkpoint of each seed on the 450 validation scenarios (selected on validation, so optimistic), test = the same checkpoint on the 460 test scenarios across 46 days (C6). Rank is by **mean point estimate** of test return in results/tables/main_test.csv (not by CI overlap). Per-car PPO main seed3: Raghad's validation-only dispatch check found raw actions differed from LLF while applied charging powers matched on validation steps; the published C6 test parquet is byte-identical to LLF. Outcomes are genuine; all five seeds are retained (see docs/b6-verification.md).
