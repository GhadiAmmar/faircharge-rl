# Dataset notes (Member B)

Counts from the committed cleaned files and the B1 cleaning run. Rebuild with
`python -m faircharge.data.clean`, `python -m faircharge.data.prices`, then
`python -m faircharge.data.scenarios`. Sanity-check with `python scripts/check_data.py`.

## Sources

- **Sessions:** ACN-Data, Caltech site, weekdays, 1 Nov 2018 – 31 Dec 2019 (America/Los_Angeles).
- **Prices:** ENTSO-e Netherlands day-ahead curve shipped with `ev2gym`, converted to €/kWh and
  interpolated to 15 minutes **within each calendar day** (no next-day look-ahead across splits).

## Days and sessions per split

| Split | Session days | Sessions | Price days |
|---|---:|---:|---:|
| train | 212 | 8,218 | 212 |
| val | 45 | 1,640 | 45 |
| test | 46 | 1,420 | 47 |
| **total** | **303** | **11,278** | **304** |

Sessions per day: mean 37.2 (min 1, max 70). Temporal cut: train ends 2019-08-23, val
2019-08-26–2019-10-25, test 2019-10-28–2019-12-31. Price days share the same cut dates.

## Cleaning (B1)

| Filter / transform | Count |
|---|---:|
| Raw Caltech downloads (all months) | 12,802 |
| Dropped under 15 min | 49 |
| Dropped zero energy | 0 |
| Dropped weekends | 1,475 |
| Departures capped at midnight (step 96) | 513 |
| Requests clipped to 7 kW × stay | 1,759 |
| Kept sessions | 11,278 |

- Share of sessions with a user-entered request (`req_source = user`): **84.8%**.
- Share where estimated departure ≠ real departure: **76.6%**.
- Arrival peak (local hour): **09:00** (workplace morning).

## Thinning and scenarios (B2)

- `thin_q = 0.516109` calibrated on train so mean peak occupancy ≈ **14.02** of 16 ports
  (unthinned mean peak ≈ 26.3).
- `data/scenarios_val.json`: 45 days × 10 seeds = **450** scenarios.
- `data/scenarios_test.json`: 46 days × 10 seeds = **460** scenarios.
- Each scenario is `{"day", "thin_seed", "price_day"}` plus the global `q`. After `scenarios-v1`,
  do not regenerate these files.

## Online-policy caveat

`dep_step` is the real disconnect time (transitions only). `est_dep_step` / `req_kwh` use the
latest app entry when present, else the real departure / delivered energy. See `data/README.md`.
