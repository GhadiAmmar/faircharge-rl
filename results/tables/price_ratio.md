| split | days | median max/mean | 95th pct | max | w_u needed at max (w_c = 1) | w_u used |
|---|---|---|---|---|---|---|
| train | 212 | 1.34 | 1.64 | 2.22 | 3.56 | 6 |
| val | 45 | 1.43 | 1.56 | 1.74 | 2.79 | 6 |
| test | 47 | 1.37 | 1.66 | 1.70 | 2.72 | 6 |

Daily price ratio = max / mean of that day's 96 prices (data/prices.parquet). Rule (Playbook 2.3): w_u > (E_norm / (P_bar dt)) * ratio * w_c = 1.6 * ratio * w_c.
