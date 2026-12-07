# D6 three-minute T1 briefing

Use [Table T6](../results/d6/d6_oracle_gap.md) for the main comparison,
the [decision-time table](../results/val/d6/decision_timing_summary.md)
for timing and the [stress figure](../results/d6/stress/d6_stress_deltas.png)
for the final minute.

### 0:00–1:00 · Official test results

“We compared all methods on the same 460 held-out scenarios. The LP Oracle
has perfect information about admitted cars and minimizes a combination of
electricity cost, unmet demand and a terminal fairness proxy based on the
minimum served ratio. It met virtually all demand at €9.69 per day. The shared
RL reward also scores fairness during the day. That distinction matters:
Masked PPO scored −19.46 on the shared reward, compared with −23.52 for the
Oracle. The LP objective gives us a reference for charging outcomes, and the
shared reward can rank policies differently.

“MPC and behaviour cloning spent less than the Oracle, but left 19.06 and
40.15 kilowatt-hours per day unmet, respectively.”

### 1:00–2:00 · Oracle gaps and decision time

“Masked PPO was much closer to the Oracle on service. It spent €0.28 more
per day and left 0.66 kilowatt-hours per day more unmet. The 95% bootstrap
interval for that unmet gap was 0.50 to 0.86 across training seeds. Its Jain
index was 0.9986, compared with 0.9303 for MPC and 0.7848 for cloning.

“On 450 validation scenarios, MPC took 2.73 milliseconds per decision on
average. Cloning took 0.40 and Masked PPO took 0.94, including the live mask.
That’s about 6.9 and 2.9 times faster than MPC. The Oracle took 14.1
milliseconds to build and solve one day’s plan, which is a different timing
unit.”

### 2:00–3:00 · Robustness and conclusion

“Across five stress conditions, the 35-kilowatt cap produced the largest
drop in return and service for both learned policies. Relative to their
matched test baselines, unmet energy increased by 32.84 kilowatt-hours per
day for cloning and 5.47 for Masked PPO. Extra arrivals produced the
second-largest rise in unmet energy for both. All stress runs respected the
applicable station and port limits.

“Masked PPO combined fast decisions with near-Oracle service on these cases.
The comparison evaluates the complete policies. It cannot establish how
much of the difference came from action masking alone. The stress results
also reflect one set of perturbations on a fixed test suite.”
