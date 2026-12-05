# D2 synthetic verification

## Setup

- Branch `d/d2-oracle-val-bc-data`, tested with the uncommitted D2 converter and paired replay changes on D1 commit `f1dc3caf9f1e3d5060d86e2663607a0bbbc20a2f`.
- Repository Python 3.11.9 `.venv`, synthetic training fixtures on `2019-01-07`, reset seed `0`, thinning seed `17`, and LP and reward weights `(1.0, 6.0, 0.5)`. The two modes used the same inputs and the same LP plan. The selected price curve was EUR 0.20/kWh except step 2 at EUR 0.30/kWh. A second fixture price day and reversed input row order exercised price selection and step ordering.
- Each pair ran the complete 96-step day in both modes. The runner reused Member C's `episode_metrics()` for delivered kWh, unmet kWh, Jain's index, and electricity cost. All gaps are priority mode minus power mode.

## Measured conversion gap

| Synthetic fixture | Mode | Delivered kWh | Unmet kWh | Jain's index | Electricity cost (EUR) |
| --- | --- | ---: | ---: | ---: | ---: |
| Single car | Power | 1.250000000 | 0.000000000 | 1.000000000 | 0.250000000 |
| Single car | Priority | 1.250000000 | 0.000000000 | 1.000000000 | 0.250000000 |
| Single car | Gap | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 |
| One-step congestion | Power | 12.500000000 | 1.500000000 | 1.000000000 | 2.500000000 |
| One-step congestion | Priority | 12.500000000 | 1.500000000 | 0.908430233 | 2.500000000 |
| One-step congestion | Gap | +0.000000000 | +0.000000000 | -0.091569767 | +0.000000000 |
| Multi-step port reuse | Power | 26.250000000 | 3.000000000 | 0.998616874 | 5.375000000 |
| Multi-step port reuse | Priority | 26.250000000 | 3.000000000 | 0.962666667 | 5.375000000 |
| Multi-step port reuse | Gap | +0.000000000 | +0.000000000 | -0.035950207 | +0.000000000 |

The congestion test verified that the LP actually scheduled 6.25 kW for each of the eight cars before comparing Jain scores. Priority replay applied 7 kW to each of seven cars and 1 kW to the eighth. In the multi-step fixture, charging caused the two trajectories' remaining needs and sorted slot order to diverge. The test independently matched planned powers by physical port and arrival step, including the successor on the reused port.

All applied actions met the station, port, remaining-need, and empty-slot constraints within `1e-5 kW`. The tests also checked normalized priority bounds and budget, the correspondence between the LP plan and power-mode actions, and the correspondence between remapped LP powers and the priority encoding. Power-mode delivered energy, unmet energy, and cost matched the LP within `1e-6` in their respective units.

## Test commands and results

```powershell
& .\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider tests/test_oracle_conversion_replay.py
& .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_power_to_priority.py tests/test_lp.py tests/test_oracle_replay.py tests/test_mpc.py
```

- Paired replay: `3 passed in 0.99s`.
- Existing converter, LP, oracle replay, and MPC regressions: `16 passed in 1.04s`.

These are synthetic verification results. Official validation and expert dataset generation remain pending. No held-out scenarios were accessed. Both public signature confirmations and Member A's provisional MPC price access remain open.

## Synthetic validation and weight-grid smoke test

The private validation runner accepts explicit validation sessions, prices, and fixed scenarios. This run used three synthetic validation scenarios with reset seed `0` and the following keys. No project held-out scenarios were loaded.

| Session day | Thinning seed | Price day | Fixture |
| --- | ---: | --- | --- |
| `2019-01-07` | 17 | `2019-01-08` | Fully served 7 kWh car and a zero-request car |
| `2019-01-08` | 23 | `2019-01-07` | Seeded busy day from Member A's fixtures |
| `2019-01-09` | 31 | `2019-01-07` | Eight cars sharing the station during one quarter-hour |

The oracle ran all nine tuples in `configs/opt.yaml` on each scenario. MPC ran once per scenario at `(w_c, w_u, w_f) = (1.0, 6.0, 0.5)`, following Playbook §2.6 and Member D's §9 implementation notes. The §2.8 summary table describes MPC and the oracle at the same settings. The explicit default-only MPC guidance governs this D2 run.

| Method | `w_c` | `w_u` | `w_f` | Mean cost (EUR/day) | Mean unmet (kWh/day) | Mean Jain | Mean daily min. served | Peak kW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MPC | 1.0 | 6.0 | 0.5 | 6.480194 | 7.500000 | 0.986334 | 0.779116 | 50.000000 |
| Oracle | 0.5 | 6.0 | 0.0 | 7.079670 | 0.500000 | 0.969477 | 0.714286 | 50.000000 |
| Oracle | 0.5 | 6.0 | 0.5 | 7.079670 | 0.500000 | 1.000000 | 0.964286 | 50.000000 |
| Oracle | 0.5 | 6.0 | 2.0 | 7.079670 | 0.500000 | 1.000000 | 0.964286 | 50.000000 |
| Oracle | 1.0 | 6.0 | 0.0 | 7.079670 | 0.500000 | 0.969477 | 0.714286 | 50.000000 |
| Oracle | 1.0 | 6.0 | 0.5 | 7.079670 | 0.500000 | 1.000000 | 0.964286 | 50.000000 |
| Oracle | 1.0 | 6.0 | 2.0 | 7.079670 | 0.500000 | 1.000000 | 0.964286 | 50.000000 |
| Oracle | 2.0 | 6.0 | 0.0 | 7.079670 | 0.500000 | 0.969477 | 0.714286 | 50.000000 |
| Oracle | 2.0 | 6.0 | 0.5 | 7.079670 | 0.500000 | 1.000000 | 0.964286 | 50.000000 |
| Oracle | 2.0 | 6.0 | 2.0 | 7.079670 | 0.500000 | 1.000000 | 0.964286 | 50.000000 |

All 27 oracle and three MPC replays used Member C's evaluator and completed 96 steps. The tests checked that the scenario inputs and applied weights matched the requested values, that requested and applied power met the station, port, remaining-need, and empty-slot limits, and that oracle replay cost, unmet energy, and delivered energy matched the LP within `1e-5` in their respective units.

The minimum served ratio was recomputed from delivered/requested kWh and checked against the shared evaluator for each replay. Blocked rows were excluded. An admitted zero-request car contributes a served ratio of `1.0` under the shared convention and contributes no LP variables. An empty admitted set yields `NaN`. The zero-fairness control reported a minimum of `1.0` at all three `w_f=0` settings when given solver proxy `z=0`. The congested fixture reached `50 / (8 × 7)` at all positive fairness weights. The tests also checked Jain's index independently from per-car ratios.

```powershell
& .\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider tests/test_oracle_validation.py
& .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_lp.py tests/test_mpc.py tests/test_oracle_replay.py tests/test_power_to_priority.py tests/test_oracle_conversion_replay.py tests/test_eval.py
```

- Grid and minimum-service checks: `4 passed in 1.62s`.
- Existing LP, MPC, replay, converter, and shared evaluator regressions: `52 passed in 4.38s`.

The same runner can accept Member B's official validation inputs when available. The table is verification evidence for the synthetic fixtures, with official validation and expert dataset generation still pending.

## Synthetic expert archive smoke test

The generator ran AFAP for admissions and replayed the resulting default-weight LP schedule in power mode for each training day. For every timestep, it stored the current observation before applying the planned LP powers and recorded the Section 9.3 priority action for the same sorted slots. The run reused D1's port and active-interval mapping. The independent test replay mapped by current physical port and arrival step and matched every archived observation and priority action, including a slot/port order difference and a reused port.

| `day_idx` | Synthetic training day | Price day | Thinning seed | Rows |
| ---: | --- | --- | ---: | ---: |
| 0 | `2019-01-07` | `2019-01-08` | 17 | 96 |
| 1 | `2019-01-08` | `2019-01-07` | 23 | 96 |

Both days used reset seed `0`. The archive was saved as `oracle_expert_synthetic.npz` in a pytest temporary directory and independently reloaded with `allow_pickle=False`.

| Array | Verified shape | Verified dtype |
| --- | --- | --- |
| `obs` | `(192, 121)` | `float32` |
| `action` | `(192, 17)` | `float32` |
| `day_idx` | `(192,)` | `int32` |
| `step` | `(192,)` | `int32` |

All 192 pairs matched the independent replay, including 149 empty-station steps with zero labels. Both days had ordered steps `0` through `95`. Observations and actions were finite, and actions stayed in `[0, 1]`. The synthetic split gave 96 rows from day 0 to BC fitting and 96 rows from day 1 to internal validation, with disjoint source-day groups. Tests rejected validation-only and mixed-split session and price days, and malformed shapes, dtypes, nonfinite values, out-of-bounds actions, and disordered timesteps on reload. The writer refused to overwrite the smoke archive.

```powershell
& .\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider tests/test_oracle_expert.py
& .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_lp.py tests/test_mpc.py tests/test_oracle_replay.py tests/test_power_to_priority.py tests/test_oracle_conversion_replay.py tests/test_oracle_validation.py
```

- Expert generator and archive checks: `11 passed in 1.02s`.
- Existing D1 and D2 regressions: `23 passed in 2.15s`.

D3 can load the four arrays and reuse the validated loader and whole-day split on synthetic data. The official archive `data/expert/oracle_train.npz` was not created. It requires 150 eligible training days from Member B's official inputs, for 14,400 labels. D3's internal split uses the expert training archive, with Member B's official validation scenarios reserved for downstream policy evaluation. No held-out scenarios were accessed.

## D2 submission review

- D2-only changes were reviewed against verified D1 commit `f1dc3caf9f1e3d5060d86e2663607a0bbbc20a2f`. The eight candidate files contain Member D's baseline code, regression tests, and this evidence. No synthetic archives, held-out data, credentials, local settings, or teammate implementation changes are included.
- Post-fix full repository suite using the local `.venv` and `python -B -m pytest -q -rs -p no:cacheprovider`: `108 passed, 13 skipped, 1 warning in 7.30s`. Nine skips were existing placeholders and four were gated on optional Torch or Stable-Baselines3 dependencies. The warning was Gymnasium's Box-action recommendation. The tracked diff passed `git diff --check`, and the new files had no trailing whitespace.
- The validation runner can consume explicit inputs from Member B and can reuse the fixed scenario list for the default oracle/MPC comparison and all nine oracle points. The expert generator can consume explicit training scenarios and validates the archive on reload. Still pending are default-weight official validation, the official nine-point grid and handoff to C, the 150-training-day archive, and the official paired conversion comparison for unmet kWh and Jain. None can be reported as an official result from the fixture data.
- The previously reproduced `ZeroDivisionError` in paired conversion is fixed. Paired conversion, validation, and expert collection share the positive-request filter for the LP. The paired replay maps zero power and unmet demand back to zero-request rows and retains those cars in the episode metrics with served ratio `1.0`. Regressions for mixed and all-zero requests each completed both 96-step replays and had zero conversion gaps. The prior synthetic conversion and validation results were reproduced. The focused paired replay, validation, expert archive, and converter suite returned `25 passed in 2.24s`.
- D3 diagnostic: 149 of 192 synthetic expert observations, or 77.6%, had an empty station. This is a property of the smoke fixtures. During D3, record the empty/occupied distribution by day group and compare overall label error with occupied-step label error as diagnostics. Retain all rows and the agreed whole-day split and validation protocol.
- Submission plan: commit and push the verified synthetic D2 checkpoint after approval. Open the D2 PR after the official D2 experiments are complete. The D3 synthetic development and branch plan can proceed once the checkpoint is secured.
