# A8 – Member A (Ghadi): shared report sections

Plain-text sections for the merged report: IV-B (environment, MDP, safe allocator, reward and weight rule) and VI-C (stress tests, Table T5). II-A (notation, Table I) is in `report/A7_Ghadi.md`. Every number comes from a committed file, named in brackets. Symbols follow Table I.

---

## IV-B. Environment, MDP and Safe Allocator

[configs/station.yaml, configs/env.yaml; src/faircharge/env/{ev_env,obs,allocator,reward,fairness}.py; results/tables/price_ratio.md]

The environment, `EVChargeEnv`, follows the Gymnasium API [28] and models one workplace station with N = 16 ports of r̄ = 7 kW behind a station limit of P̄ = 50 kW, about 45% of the 112 kW the ports could draw together, so power is genuinely scarce. An episode is one weekday from 00:00 to 24:00 in T = 96 steps of Δt = 15 min. It ends at midnight, when any car still present is scored as leaving. Fig. F1 shows one control step. The environment passes Gymnasium's environment checker and unit tests of the allocator guarantees below.

**Figure F1** (full width; drawn in LaTeX in the merged report, no image file).
Boxes, left to right: *Observation o_t* (16 slots sorted by laxity, 7 features each, plus 9 price and time features) → *Policy π_θ* (meta action a_t ∈ {0,…,16}, rule × budget, or budget b_t + 16 priorities) → *Safe allocator g* (serve cars by priority, p_j = min(need_j, power left); Σ_j p_j ≤ b_t P̄ ≤ P̄) → *Station* (cars gain p_j,t Δt; cars leave at their real departure, unmet u_t; arrivals take free ports or are blocked) → *Reward r_t* (−w_c c_t/C_ref − w_u u_t/E_norm − w_f (1 − J_t), w = (1, 6, 0.5)), with an arrow back to the observation for the next step.
Caption: One 15-minute control step of the MDP. The agent ranks the cars and sets a power budget; the safe allocator turns that into powers that never exceed the station limit, a port's rate or a car's need.

**Observation.** The observation o_t has 121 entries. The 16 slots are sorted by laxity,

    ℓ_j,t = (t̂_j^d − t)⁺ Δt − (E_j − e_j) / r̄                                (4)

the hours car j could still wait and be fully charged at full rate; ℓ_j,t ≤ 0 means it can no longer finish. The most urgent car is therefore always in slot 1. Each slot has seven features: occupied, energy left/E_norm, hours left/T_norm, laxity/T_norm (clipped to [−1, 1]), served ratio σ_j, on-track ratio x_j,t, and the rate needed to finish/r̄. Nine global features describe price and time: the current price, the mean price over the next 1 h and 4 h and the minimum over the next 4 h (all relative to the mean training price), the rank of the current price within the day, the sine and cosine of the time of day, the occupancy, and the last step's power/P̄. Day-ahead prices are published the day before, so showing the next four hours is legitimate. Pref-SAC appends the three reward weights (Section IV-D3). The observation holds only present-time information: estimated departures, never real ones.

**Actions.** Three action modes share one allocator. The value-based methods (Section IV-D1) and Masked PPO (Section IV-D4) use a meta action a_t ∈ {0,…,16}: a_t = 0 pauses charging, and a_t = 1,…,16 combine one of four ranking rules (least laxity, LLF; earliest estimated departure, EDF; least served first; largest remaining need first) with a budget share b_t ∈ {0.25, 0.5, 0.75, 1}. PPO, Per-car PPO, SAC, TD3, Pref-SAC and BC output a priority action (b_t, φ_1,t, …, φ_N,t) ∈ [0,1]^17, a budget share and one priority per slot; empty slots are ignored. MPC, the LP oracle and the AB4 ablation set the powers (p_1,t, …, p_N,t) directly. In that power mode the station clips each car to its rate and need and, if the total exceeds P̄, scales all powers down to P̄ and records the excess v_t.

**Safe allocator.** Algorithm 1 turns a ranking and a budget into powers. It serves cars in priority order and gives each the smaller of its need and the power that is left, so for every action Σ_j p_j,t ≤ b_t P̄ ≤ P̄, p_j,t ≤ r̄, and no car receives more energy than it still needs. Safety is guaranteed by construction rather than learned from penalties; AB4 (Section VI-B4) measures what happens when it must be learned.

**Algorithm 1. Safe allocator g (one step)**

```
Require: cars present in the slots and their energy left E_j − e_j; priorities φ_j; budget share b_t
1: n_j ← min(r̄, (E_j − e_j)/Δt) for occupied slots;  n_j ← 0 for empty ones
2: B ← b_t · P̄;  p ← 0
3: for each slot j in decreasing order of φ_j (ties: slot order, i.e. laxity) do
4:     p_j ← min(n_j, B);  B ← B − p_j
5: end for
6: return p            ▷ Σ_j p_j ≤ b_t P̄ ≤ P̄,  0 ≤ p_j ≤ n_j ≤ r̄
Meta action: a_t = 0 sets B = 0; otherwise φ_j is −ℓ_j,t (LLF), −t̂_j^d (EDF), −σ_j (least served)
or E_j − e_j (largest need), and b_t ∈ {0.25, 0.5, 0.75, 1}.
```

**Transition.** Each car gains p_j,t Δt kWh; charging is linear with efficiency 1, and the tapering of real batteries near full charge is a limitation. Cars whose real departure time has come leave and their unmet energy is recorded; new arrivals take a free port or are counted as blocked; the price moves to the next step.

**Reward.** The reward of step t is

    r_t = −w_c c_t/C_ref − w_u u_t/E_norm − w_f (1 − J_t) − κ v_t/P̄            (5)

where c_t = ρ_t Δt Σ_j p_j,t is the energy cost, C_ref = ρ̄_d P̄ Δt with ρ̄_d the day's mean price, and u_t = Σ_{j ∈ D_t} (E_j − e_j) is the unmet energy of the set D_t of cars that leave after step t. Fairness uses Jain's index [40] of the on-track ratios of the set P_t of cars present,

    J_t = (Σ_{j∈P_t} x_j,t)² / ( |P_t| · Σ_{j∈P_t} x_j,t² ),    x_j,t = min(1, e_j / (E_j η_j,t))      (6)

with J_t = 1 when fewer than two cars are present. Here η_j,t is the elapsed share of car j's estimated stay, so x_j,t compares each car with where it should be by now, and a car that has just arrived is not counted as starved. Each term encodes one goal: the unmet term serves urgent cars first, the cost term moves charging to cheap hours, and the fairness term gives every car a fair share. The last term is used only in AB4 (κ = 1); everywhere else κ = 0.

**Weight rule.** The weights follow one rule: charging one more kilowatt-hour must always pay more than leaving it unmet, even at the day's most expensive price, or the agent learns to under-serve cars to save money. One kilowatt-hour bought at price ρ costs w_c ρ / (ρ̄_d P̄ Δt) in reward and one unmet kilowatt-hour costs w_u / E_norm, so we need

    w_u > w_c · (E_norm / (P̄ Δt)) · (ρ_max / ρ̄_d) = 1.6 · w_c · ρ_max / ρ̄_d     (7)

Planning with a maximum-to-mean price ratio of 3 gave w_u > 4.8 w_c and the defaults (w_c, w_u, w_f) = (1, 6, 0.5). On the 212 training price days the ratio is at most 2.22 (median 1.34), which needs only w_u > 3.56 (price_ratio.md), so the rule holds with margin: cost can shift charging in time but never trades away demand unless power is truly short. AB1 (Section VI-B1) measures what the fairness term costs, and Pref-SAC learns one policy for a grid of weights (Section IV-D3).

---

## VI-C. Stress Tests

[results/tables/stress_all.csv, .md, .tex (scripts/a8_analysis.py stress); results/tables/stress_reward_terms.csv, .md (scripts/a8_analysis.py reward-terms); runs from results/test/stress/{stress}/; stress sizes in configs/eval.yaml and src/faircharge/eval/stress.py]

To see how each policy copes with conditions it never met in training, every frozen checkpoint and the five rules were re-run on the 460 test scenarios under five stresses: 50% more arrivals (a seeded random half of each day's sessions duplicated), a station limit of 35 kW instead of 50 kW, price days with two one-hour spikes at three times the price, each placed at random between 06:00 and 22:00 (the two can overlap into one longer spike), perfect departure information (the real departure replaces the driver's estimate) and noisy information (the real departure plus up to ±1 h). Nothing was retrained or re-selected. Table T5 reports the change in return and in unmet energy relative to the unstressed test run of the same checkpoint on the same days.

**Table T5. Stress tests on the test days: change in return / change in unmet energy (kWh/day) relative to the unstressed test run of the same checkpoint (mean over seeds; rules are deterministic).** (Full width; the LaTeX version is generated as results/tables/stress_all.tex.)

| Method | 1.5× arrivals | 35 kW limit | Price spikes | Perfect departures | Noisy departures (±1 h) |
|---|---|---|---|---|---|
| AFAP | −6.54 / +3.9 | −10.48 / +7.3 | −1.11 / +0.0 | +0.23 / −0.1 | +0.19 / −0.1 |
| EDF | −5.96 / +2.2 | −9.95 / +6.6 | −1.11 / +0.0 | +0.41 / −0.9 | +0.37 / −1.0 |
| LLF | −5.95 / +2.1 | −9.84 / +5.2 | −1.13 / +0.0 | +0.30 / −0.5 | +0.25 / −0.5 |
| Price-aware LLF | −6.00 / +2.1 | −9.89 / +5.2 | −1.13 / −0.0 | −0.38 / −1.0 | −0.46 / −1.0 |
| Round-robin | −5.97 / +3.4 | −9.44 / +6.5 | −1.12 / +0.0 | +0.21 / +0.0 | +0.17 / +0.0 |
| D3QN | −7.36 / +8.6 | −10.93 / +13.9 | −0.72 / +1.2 | +0.65 / −2.2 | +0.57 / −2.1 |
| QR-DQN | −7.90 / +10.8 | −11.35 / +16.8 | −0.46 / +0.6 | +0.82 / −3.0 | +0.62 / −2.3 |
| PPO | −6.69 / +5.8 | −10.17 / +9.2 | −0.91 / +0.1 | −0.66 / +2.5 | −0.71 / +2.6 |
| Per-car PPO | −5.90 / +2.4 | −9.65 / +5.4 | −1.01 / +0.6 | +0.31 / −0.5 | +0.26 / −0.5 |
| SAC | −6.53 / +5.1 | −10.07 / +8.8 | −1.08 / +0.1 | +0.28 / −0.2 | +0.25 / −0.3 |
| TD3 | −6.48 / +5.0 | −10.25 / +9.4 | −1.15 / −0.1 | +0.37 / −0.8 | +0.30 / −0.6 |
| Pref-SAC | −6.21 / +3.9 | −9.83 / +7.6 | −1.11 / +0.0 | +0.29 / −0.4 | +0.23 / −0.3 |
| Masked PPO | −5.98 / +2.3 | −9.89 / +5.5 | −1.12 / +0.1 | +0.32 / −0.6 | +0.27 / −0.6 |
| BC (oracle) | −9.26 / +13.8 | −15.33 / +32.8 | +1.98 / −2.7 | +2.99 / −12.3 | +2.20 / −9.0 |

Capacity is what hurts, and it separates the methods more than the unstressed test does. With the station limit cut to 35 kW, the methods that rank cars by urgency lose least: unmet energy rises by 5.2 kWh/day for LLF and price-aware LLF, 5.4 for Per-car PPO and 5.5 for Masked PPO, against 8.8–9.4 for SAC, PPO and TD3, 13.9 and 16.8 for D3QN and QR-DQN, and 32.8 for BC. Fifty percent more arrivals give the same order (+2.1 kWh for LLF, +2.3 for Masked PPO and +2.4 for Per-car PPO; +5.0 to +5.8 for TD3, SAC and PPO; +8.6 and +10.8 for D3QN and QR-DQN; +13.8 for BC). The two learned policies closest to LLF on the unstressed test are therefore also the most robust, while the value-based agents and BC degrade fastest when power is short.

Price spikes raise the energy cost by 1.9 to 2.6 €/day for every method except BC (+1.2) but leave unmet energy almost unchanged (stress_all.csv). Because the reward divides the cost by C_ref, which grows with the day's mean price, the return falls by only 0.46 to 1.15. BC is the exception: its return rises by 1.98 and its unmet energy falls by 2.7 kWh.

Better departure information raises the return of most methods a little (+0.2 to +0.8). Part of that is a change in the yardstick, not in the charging: the fairness term compares each car with where it should be by now, using the departure the policy is given, so a car that stays past its estimated departure without being full counts as behind schedule until it leaves. The drivers' estimates differ from the real departure for 76.6% of the sessions (DATASET_NOTES.md; Section IV-A), and with the real departures the fairness term rises by +0.16 to +0.23 for 11 of the 14 methods (stress_reward_terms.md); round-robin, which never looks at departure times, gains +0.21 and +0.17 in return with unchanged cost and unmet energy. The rest of the gain is better charging: with the real departure times LLF serves every car (unmet 0.45 → 0.00 kWh/day), and the unmet-energy term gains +0.67 for D3QN and +0.90 for QR-DQN. Three methods react differently. Price-aware LLF loses return (−0.38 and −0.46) although its unmet energy falls by 1.0 kWh: its fairness term falls by 0.61 and 0.69 instead of rising, so its cars are less evenly on track during the day, possibly because with exact departures it holds cars back longer for the cheap hours; we did not test this further. PPO loses return (−0.66 with perfect, −0.71 with noisy departures) because it leaves 2.5 to 2.6 kWh more unmet, possibly because its policy relies on how the estimates are distributed rather than on urgency itself. BC gains the most (+2.99, with 12.3 kWh less unmet), which fits a policy imitating an oracle that knew the real departures.

---

## References used (Playbook Section 11 numbers)

[28] Gymnasium, [40] Jain's index. Section links: IV-A (data, B), IV-D1 (A), IV-D3 (C), IV-D4 and VI-B4 (D), VI-B1 (A).
