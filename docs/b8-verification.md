# B8 verification

Shared report sections and the README data card. No training, no test evaluation, and no rewrite of `scenarios_*.json`.

## Files

- `report/B8_Clara.md` — Abstract (150–200 words), I, IV-A with Figure F7, VII-B
- `README.md` — Data section: source, rebuild commands, frozen-scenario warning, data card
- `scripts/b8_data_figure.py` — reads `data/sessions.parquet` and `data/prices.parquet` only
- `results/figures/F7_data.png`, `results/figures/F7_data.pdf`
- `results/tables/f7_data_summary.csv`, `results/tables/f7_price_ratio.csv`

## Number sources

| Claim | File |
|---|---|
| Test means in the abstract | `results/tables/main_test.md` |
| Split counts, cleaning, thinning, 84.8% user requests | `DATASET_NOTES.md` |
| Arrival, stay and request means | `results/tables/f7_data_summary.csv` |
| Daily max/mean price ratio | `results/tables/f7_price_ratio.csv` |
| Station limits and reward weights | `configs/station.yaml`, `configs/env.yaml` |
| Pref-SAC 600k steps, 3 seeds | `configs/algos/pref_sac.yaml`, `results/tables/main_test.md` |
| AB3 test still provisional | `results/b6/ab3_held_out_authorization.json` (`status: pending`) |

`scripts/b8_data_figure.py` does not open `data/scenarios_test.json` and does not step the environment. The test panel of F7 is the session rows already labelled `test` in `sessions.parquet`. Stay and requested-energy bins extend past the observed maxima (22.5 h and 120 kWh), so no sessions are truncated.

The Abstract, Introduction and VII-B state that the common environment-step budget applies to the standard online RL runs; BC uses zero training environment steps and Pref-SAC follows a separate protocol. Peak power is described as at or below 50 kW.
