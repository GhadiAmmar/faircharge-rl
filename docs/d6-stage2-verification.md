# D6 Stage 2 — Member D stress tests

Ran BC and Masked PPO seeds 0–4 through all five Playbook §2.6 conditions.
The launcher invokes C's shared stress runner with `--split test --allow-test
--data real --seed 0 --owner D --algos bc masked_ppo` and the release freeze.
Each of the five CPU workers runs one condition with one thread. The launch
and evaluation took **185.34 seconds** on Windows with Python 3.11.9,
including strict preflight. Individual condition times were 163.15–167.61
seconds and overlapped. Versions and source hashes are in the
[run record](../results/d6/stress/d6_stress_run.json).

## Verification

- Pinned C6 publication `5e36774a8a0eb9b4b1a7de260b8c9a371f4c9786`
  and evaluation code `9a828844838b6efda86a67d56dc7de6f5a63599a`.
  The wrapper compared the official manifest's byte hash and key set with
  C6 evidence, checked session and price split membership, loaded all ten
  pinned checkpoints through the registry, and rejected scenario fallback.
- The transformations reproduced exactly with seed 0. The arrival condition
  duplicates half the source sessions per day rounded to whole sessions,
  before thinning. The cap condition changes the station cap to 35 kW.
  The price condition applies two seeded four-step 3× windows per test
  price day, with overlapping windows allowed. Other price splits are
  unchanged. The two departure conditions replace only estimated
  departure, using true departure or true departure plus noise bounded
  by four 15-minute steps, clipped to feasible estimates.
- All **50 jobs** completed. The analysis verified **23,000 exact scenario
  pairs**, required metric finiteness, summary reproduction, and matched
  method, seed and scenario identity against C6. All **2,208,000 steps**
  passed the live power checks. Maximum port power was **7 kW** and
  maximum station power was **35 kW** under the reduced cap and **50 kW**
  under the other conditions, within numerical tolerance.
- Two focused synthetic checks passed for missing-manifest rejection
  and paired mean/sample-SD calculations. Original C6 results were used
  as the baseline. No original C6 run, training, or tuning was repeated.

## Results and interpretation

The [comparison table](../results/d6/stress/d6_stress_summary.md) reports
stressed means, sample SDs across five seeds and paired changes from C6.
The [delta figure](../results/d6/stress/d6_stress_deltas.png) shows means
and sample SDs of the paired seed differences. These are descriptive
comparisons for the fixed C6 cases and the selected stress seed.

- **The 35 kW cap was the largest deterioration in return, unmet demand
  and Jain for both policies.** BC's mean return fell by **15.330**,
  unmet energy rose **32.841 kWh/day**, and Jain fell **0.15239**.
  Masked PPO fell **9.889** in return, rose **5.470 kWh/day** in unmet
  energy, and fell **0.01408** in Jain.
- **Extra arrivals** produced the next-largest return and unmet-energy
  deteriorations for each method. Unmet energy rose **13.825 kWh/day**
  for BC and **2.264 kWh/day** for Masked PPO. Masked PPO's cost rose
  **€2.606/day** with extra arrivals and **€2.507/day** with price spikes.
- **Departure estimates and prices** did not uniformly worsen results.
  Both departure replacements reduced mean unmet energy for both
  policies relative to original C6 estimates. Exact departures gave
  the larger reduction. The noisy condition is centered on actual
  departure and is separate from the original estimated departures.
  BC also showed lower unmet energy with higher cost under price
  spikes. These observations do not identify a policy mechanism.
- The environment recomputes its cost normalizer from scenario prices
  and the station cap. Return therefore reflects the shared reward under
  the stressed environment. The physical cost, unmet-energy and Jain
  columns show the corresponding outcomes in their original units.

## Commands and outputs

```powershell
.\.venv\Scripts\python.exe -B scripts/run_d6_stress.py
.\.venv\Scripts\python.exe -u -B scripts/run_d6_stress.py --run
.\.venv\Scripts\python.exe -B scripts/analyze_d6_stress.py
```

The shared runner writes each summary and scenario table under
`results/test/stress/{condition}/`. The summary CSV, per-seed CSV,
figure and hash records are under `results/d6/stress/`.
Hashes use LF-normalized text and original binary bytes. The analysis
hash record covers 100 stressed exports and 20 original C6 exports.
The launcher refuses to overwrite an existing output set.
