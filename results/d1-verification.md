# D1 verification

## Revision and scope

- Branch `d/d1-oracle-mpc`, tested from the D1 working tree at `2fd59bd3ae091556d38766bcae31856e37d30cf8` plus the uncommitted oracle replay changes. This base includes D1 commit `6b00218645e9fe716fb0ec8ab7d2c56fa3ece19e` and C1 via `main` at `e58e273213bff6014c01298739502ebf8c5df8d8`.
- Windows PowerShell and the repository's Python 3.11.9 `.venv` with the declared base and `dev` dependencies.
- The timed day used Member A's synthetic fixtures, fixture seed `0`, reset seed `0`, thinning seed `0`, and session and price date `2019-01-07`. `EVChargeEnv` ran in power mode using the default weights `(1.0, 6.0, 0.5)`. No held-out scenarios were used.

## Results

```powershell
& .\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider tests/test_lp.py tests/test_mpc.py tests/test_oracle_replay.py
& .\.venv\Scripts\python.exe -B -m pytest -q -rs -p no:cacheprovider
```

| Check | Observed result |
| --- | --- |
| Targeted LP, MPC, and oracle replay tests | `11 passed in 1.04s` |
| Synthetic MPC day | All 96 steps completed in power mode |
| Peak requested station power | `50.000000 kW` |
| Peak applied station power | `50.000000 kW` |
| MPC runtime | `0.100 s/day`, summing policy calls and environment steps and excluding setup and test assertions |
| Full repository suite | `83 passed, 13 skipped, 1 warning in 8.78s` |

The targeted run covers the three LP checks, empty and completed slots, expired estimated departures, sorted-slot mapping, independence from hidden future arrivals and actual departures, the numerical-residue regression, and the timed synthetic day. Requested and applied powers met the 50 kW station cap, the 7 kW port cap, and the remaining-energy limit within `1e-5 kW`. Requested and applied actions agreed within the same tolerance.

The residue regression uses `EVChargeEnv.step()` to leave `1.1102230246251565e-16 kWh` in a connected car. Setting the MPC threshold to zero in memory reproduced `AssertionError: (HiGHS Status 2: Model error)`. With the `1e-9 kWh` threshold enabled, the test passed. This threshold is equivalent to `4e-9 kW` over a 15-minute step, well below the power tolerance used in the verification.

The full suite skipped nine existing placeholder tests and four RL checks that require Torch or Stable-Baselines3. The CI workflow installs the RL extra. The warning is Gymnasium's recommendation to normalize Box actions, emitted by the power-mode environment check.

## AFAP admission and oracle replay

The regression uses a synthetic train day on `2019-01-07` with one blocked arrival, a car that stays beyond its estimated departure, and two consecutive sessions on port 0. The admission run uses Member C's AFAP in priority mode. The LP uses admitted rows from `episode_log()`, their true arrivals and departures, their requests, and the explicitly supplied fixture price curve. Power-mode replay resets to the same scenario and thinning seed, then maps each port's planned power into the current sorted slot. The test independently looks up the LP row using the slot's port and arrival step.

| Replay slot order | Admitted | Blocked | Delivered kWh | Unmet kWh | Cost EUR | Largest applied-power error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arrival | 17 | 1 | 50.000000 | 19.000000 | 2.500000 | `2.07e-7 kW` |
| Laxity | 17 | 1 | 50.000000 | 19.000000 | 2.500000 | `2.07e-7 kW` |

Both replays completed all 96 steps. The blocked session received zero energy. The LP assigned power after the first car's estimated departure and assigned power to its successor on port 0. Every requested and applied slot power matched the corresponding LP power within `1e-5 kW`. Per-car delivery and unmet energy matched within `1e-6 kWh`, and total cost matched within `1e-6 EUR`.

## Open integration items

- The D1/M1 acceptance checks and the D1 admission and replay checks pass on synthetic fixtures. Replay requires the same sessions, scenario, price day, and thinning seed as admission. Real-data validation and the priority-action conversion comparison are D2 work.
- The team still needs to confirm the proposed §3.4 public `solve_oracle(scenario, cfg)` adapter. This branch keeps the existing tuple-based solver signature. Member A's confirmation of the read-only `env._price` access is pending. The `power_to_priority` signature and conversion remain open for D2.
- D2 must verify the minimum served ratio from delivered/requested energy at all grid points, including `w_f=0`. When the fairness weight is zero, the solver's `z` can be zero even with full service because the objective does not maximize it. Add a case that verifies the reported minimum served ratio for that setting.
