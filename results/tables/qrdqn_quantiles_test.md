| seed | 10-90% interval holds | below q10 | below median | below q90 | calibration MAE | mean bias (predicted - realised) | corr(median, realised) at 12:00 | corr(width, abs error) at 12:00 |
|---|---|---|---|---|---|---|---|---|
| 0 | 15.0% | 44.0% | 52.1% | 59.0% | 0.201 | +2.20 | 0.90 | 0.35 |
| 1 | 14.4% | 42.0% | 50.3% | 56.4% | 0.202 | +1.75 | 0.91 | 0.39 |
| 2 | 12.9% | 39.2% | 46.4% | 52.1% | 0.209 | +1.29 | 0.89 | 0.28 |
| 3 | 13.6% | 42.3% | 49.4% | 55.9% | 0.206 | +1.99 | 0.91 | 0.41 |
| 4 | 15.1% | 43.2% | 51.4% | 58.4% | 0.201 | +2.20 | 0.91 | 0.30 |

By time of day (mean over seeds): share of realised returns inside the predicted 10-90% interval, and mean bias (predicted mean - realised).

| period | inside 10-90% | bias |
|---|---|---|
| 00-06 h | 3.5% | +3.84 |
| 06-12 h | 20.4% | +4.35 |
| 12-18 h | 18.9% | +0.28 |
| 18-24 h | 14.0% | -0.93 |

All 44160 steps per seed (460 test days x 96). Realised return = discounted reward-to-go from that step to midnight (gamma 0.99), the quantity QR-DQN predicts; quantiles are those of the action taken. A calibrated model puts 10% of realised returns below q10, 50% below the median, 90% below q90. The replay reproduces the committed per-day returns (max |diff| 1.4e-14).
