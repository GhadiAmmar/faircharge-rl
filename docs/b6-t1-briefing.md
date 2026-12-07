# B6 three-minute T1 briefing

Use [Table test_B](../results/tables/test_B.md) for the main comparison,
[AB3 on test](../results/tables/ab3_test.md) for the slot-sort ablation
(**provisional; Raghad’s decision is recorded as unconfirmed** — see
[authorization](../results/b6/ab3_held_out_authorization.json)), and the
[stress figure](../results/figures/B6_stress_deltas.png) for the final minute.

### 0:00–1:00 · Official test results

“We scored PPO and Per-car PPO on the same 460 held-out test scenarios across
46 days that C published in the single C6 run. Flat PPO returned −20.48 on
average across five seeds and ranked eleventh of sixteen methods by mean
point estimate. Per-car PPO returned −19.40 and ranked first by mean point
estimate. Unmet energy was 4.51 kilowatt-hours per day for PPO and 0.57 for
Per-car. On paired test days, Per-car beat flat PPO by a median return of
about +1.09. Raghad’s validation-only check found seed 3’s raw actions
differed from LLF while applied powers matched; the published test file
matches LLF exactly. Outcomes are genuine, so all five seeds stay in the
aggregates.”

### 1:00–2:00 · Architecture and AB3 (provisional)

“The family difference is the encoder: Per-car shares weights across cars and
normalizes each slot, while flat PPO sees a concatenated observation. AB3
retrains with arrival sorting instead of laxity. Subject to Raghad’s OK that
scoring those ablation checkpoints after C6 fits the test-once protocol, on
the held-out scenarios arrival sorting hurt flat PPO more: return fell by
about 1.01 versus main on matched seeds 0–2, and unmet rose by about 3.19
kilowatt-hours per day. Per-car’s return fell only about 0.10, with unmet up
about 0.40. Until that confirmation is recorded, treat the AB3 held-out
numbers as provisional, not official.”

### 2:00–3:00 · Robustness and conclusion

“Across five stress conditions on those 460 scenarios, the 35-kilowatt station
cap produced the largest service loss. Relative to each seed’s C6 baseline,
unmet energy rose by about 9.25 kilowatt-hours per day for PPO and 5.45 for
Per-car. Extra arrivals were next. Perfect and noisy departures barely moved
Per-car and left PPO more variable across seeds.

“Per-car PPO combined the best official test return in our family by mean
point estimate with smaller stress unmet under the tight cap. The comparison
describes these fixed cases; it does not isolate masking or prove a causal
mechanism for the encoder.”
