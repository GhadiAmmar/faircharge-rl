| method | scenarios equal to LLF (%) | scenarios better than LLF (%) | return diff vs LLF, median (scen p / day p) | days worse than LLF (of 46) | urgent cars' share of unmet energy (%) | cars served < 95% (of all test cars) |
|---|---|---|---|---|---|---|
| SAC | 16.6 [7.9, 27.3] | 14.5 [12.1, 18.3] | -0.298 (2.1e-68 / 2.8e-13) | 44 | 72.3 [70.6, 74.2] | 300 |
| TD3 | 17.1 [10.9, 24.7] | 11.0 [7.7, 14.7] | -0.503 (3.5e-70 / 5.2e-09) | 45 | 65.3 [60.0, 69.7] | 355 |
| Pref-SAC | 26.0 [21.3, 30.9] | 16.4 [14.3, 18.7] | -0.094 (3.0e-51 / 2.7e-08) | 41 | 72.0 [67.3, 76.1] | 224 |
| LLF | - | - | - | - | 1.6 | 44 |

Test split, single run C6, main weights (Pref-SAC at w_c = 1, w_f = 0.5). Percentages per seed, then mean and 95% bootstrap CI over seeds. Paired Wilcoxon tests on the seed-mean of each scenario (n = 460) and of each day (n = 46, the 10 thinning seeds of a day averaged). Per-car columns use results/test/percar/ (blocked arrivals excluded); urgent = laxity on arrival under 2 h; the last column is a mean over seeds.
