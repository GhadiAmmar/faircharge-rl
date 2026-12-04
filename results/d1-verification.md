# D1 verification

## Revision and scope

- Branch `d/d1-oracle-mpc`, based on `95547ada8bcdb80583d816b86dfc20172291995a`. These results were produced from the D1 working tree before its first commit.
- Windows PowerShell and the repository's Python 3.11.9 `.venv` with the declared base and `dev` dependencies.
- The timed day used Member A's synthetic fixtures, fixture seed `0`, reset seed `0`, thinning seed `0`, and session and price date `2019-01-07`. `EVChargeEnv` ran in power mode using the default weights `(1.0, 6.0, 0.5)`. No held-out scenarios were used.

## Results

```powershell
& .\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider tests/test_lp.py tests/test_mpc.py
& .\.venv\Scripts\python.exe -B -m pytest -q -rs -p no:cacheprovider
```

| Check | Observed result |
| --- | --- |
| Targeted LP and MPC tests | `9 passed in 0.92s` |
| Synthetic day | All 96 steps completed in power mode |
| Peak requested station power | `50.000000 kW` |
| Peak applied station power | `50.000000 kW` |
| MPC runtime | `0.098 s/day`, summing policy calls and environment steps and excluding setup and test assertions |
| Full repository suite | `48 passed, 14 skipped, 1 warning in 2.55s` |

The targeted run covers the three LP checks, empty and completed slots, expired estimated departures, sorted-slot mapping, independence from hidden future arrivals and actual departures, the numerical-residue regression, and the timed synthetic day. Requested and applied powers met the 50 kW station cap, the 7 kW port cap, and the remaining-energy limit within `1e-5 kW`. Requested and applied actions agreed within the same tolerance.

The residue regression uses `EVChargeEnv.step()` to leave `1.1102230246251565e-16 kWh` in a connected car. Setting the MPC threshold to zero in memory reproduced `AssertionError: (HiGHS Status 2: Model error)`. With the `1e-9 kWh` threshold enabled, the test passed. This threshold is equivalent to `4e-9 kW` over a 15-minute step, well below the power tolerance used in the verification.

The full suite skipped ten existing placeholder tests and four RL checks that require Torch or Stable-Baselines3. The CI workflow installs the RL extra. The warning is Gymnasium's recommendation to normalize Box actions, emitted by the power-mode environment check.

## Open integration items

- The D1/M1 acceptance box covers the three LP tests and a timed synthetic MPC day. The D1 task row separately specifies obtaining the admitted-car set after an AFAP run via `episode_log()`. That path and oracle replay remain unverified. The current C1 AFAP stub blocks the prescribed rollout. The evaluator stub is independent of extracting the admitted rows. Any alternate rollout needs team agreement.
- The team still needs to confirm the proposed §3.4 public `solve_oracle(scenario, cfg)` adapter. This branch keeps the existing tuple-based solver signature. Member A's confirmation of the read-only `env._price` access is pending. The `power_to_priority` signature and conversion remain open for D2.
- D2 must verify the minimum served ratio from delivered/requested energy at all grid points, including `w_f=0`. When the fairness weight is zero, the solver's `z` can be zero even with full service because the objective does not maximize it. Add a case that verifies the reported minimum served ratio for that setting.
