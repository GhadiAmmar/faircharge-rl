| method | tag | seeds | return | unmet_kwh | cost_eur_day | jain | min_served | served95_pct | peak_kw |
|---|---|---|---|---|---|---|---|---|---|
| D3QN | main | 5 | -24.11 [-24.26, -23.96] | 9.62 [8.98, 10.30] | 10.19 [10.16, 10.23] | 0.987 [0.986, 0.988] | 0.683 [0.669, 0.699] | 89.52 [88.91, 90.14] | 50.00 [50.00, 50.00] |
| D3QN | ab1 | 3 | -24.12 [-24.26, -24.03] | 13.10 [12.58, 13.96] | 10.00 [9.95, 10.04] | 0.980 [0.979, 0.981] | 0.601 [0.588, 0.607] | 86.94 [86.63, 87.23] | 50.00 [50.00, 50.00] |
| QR-DQN | main | 5 | -25.18 [-25.51, -24.84] | 14.09 [12.83, 15.35] | 9.96 [9.89, 10.03] | 0.981 [0.979, 0.983] | 0.608 [0.588, 0.628] | 86.27 [85.36, 87.04] | 50.00 [50.00, 50.00] |

Mean and 95% percentile-bootstrap CI over seeds, 450 validation scenarios per seed, best checkpoint of each seed (eval.evaluate). `return` of the ab1 rows uses w_f = 0, so compare ab1 on cost, unmet and Jain, not on return.
