# A7 – Member A (Ghadi): report sections

Plain-text submission for the merged report, written the same way as everyone's #7 part. Citations use the Playbook Section 11 numbers. Every number comes from a committed file under `results/`, named in brackets. IV-B (environment) and VI-C (stress tests) belong to A8 and are submitted there.

---

## II-A. Markov Decision Process and Notation

We model the station operator as an agent in a finite-horizon Markov decision process (MDP) (S, A, P, r, γ). At each step t the agent receives an observation o_t of the state s_t, chooses an action a_t ~ π_θ(· | o_t) and receives a reward r_t, and the station moves to s_{t+1} ~ P(· | s_t, a_t). The agent seeks a policy that maximises the expected discounted return

    G_t = Σ_{k=0}^{T−1−t} γ^k r_{t+k}                                    (1)

The action value Q^π(s,a) = E_π[G_t | s_t = s, a_t = a] and the state value V^π(s) = E_{a~π}[Q^π(s,a)] are the quantities that the value-based and actor-critic methods learn (Sections II-B and II-D). Strictly, the problem is partially observable: the agent sees each driver's *estimated* departure t̂_j^d, while the car leaves at its *real* departure t_j^d (Section IV-B). We treat o_t as the agent's state and keep the real departures inside the transition. Table I lists the symbols used throughout the paper.

**Table I. Notation**

| Symbol | Meaning | Value / unit |
|---|---|---|
| t, T, Δt | step index, steps per day, step length | T = 96, 15 min |
| i, N | port (slot) index, number of ports | N = 16 |
| j | car (one charging session) | – |
| t_j^a, t_j^d, t̂_j^d | arrival, real and estimated departure | step |
| E_j, e_j | requested and delivered energy | kWh |
| σ_j = e_j / E_j | served ratio | [0, 1] |
| ℓ_j,t | laxity: hours car j can still wait and finish at r̄ | h |
| x_j,t | on-track ratio | [0, 1] |
| J_t | Jain's index of the present cars' x_j,t | [1/n, 1] |
| P̄, r̄ | station and port power limits | 50 kW, 7 kW |
| p_j,t | charging power of car j | kW |
| b_t, φ_i,t | budget share, priority of slot i | [0, 1] |
| g(·) | safe allocator, p_t = g(s_t, a_t) | Algorithm 1 |
| ρ_t, ρ̄_d | electricity price, mean price of day d | €/kWh |
| c_t | energy cost of step t | € |
| u_t | unmet energy of the cars leaving at t | kWh |
| v_t | requested power above P̄ (power mode) | kW |
| w_c, w_u, w_f | weights of cost, unmet energy, fairness | 1, 6, 0.5 |
| C_ref | cost normaliser ρ̄_d · P̄ · Δt | € |
| E_norm, T_norm | energy and time normalisers | 20 kWh, 12 h |
| κ | overload penalty (AB4 only) | 0 or 1 |
| s_t, o_t, a_t, r_t | state, observation, action, reward | – |
| π_θ, Q, V, G_t | policy, action value, state value, return | – |
| γ | discount factor | 0.99 |

---

## II-B. Value-Based Deep Reinforcement Learning

Value-based methods learn the optimal action value Q*(s,a), which satisfies the Bellman equation Q*(s,a) = E[r_t + γ max_a' Q*(s_{t+1}, a') | s_t = s, a_t = a], and act greedily with respect to it. A deep Q-network (DQN) [30] approximates Q* with a network Q_θ trained on minibatches drawn from a replay buffer of past transitions, using the Huber loss against a target computed by a slowly updated copy Q_θ⁻; exploration is ε-greedy. Taking the maximum over the same noisy estimates that select the action overestimates values, so Double DQN [31] lets the online network choose the next action and the target network evaluate it. With n-step returns the target becomes

    y_t = Σ_{k=0}^{n−1} γ^k r_{t+k} + γ^n Q_θ⁻( s_{t+n}, argmax_a' Q_θ(s_{t+n}, a') )      (2)

which carries a delayed penalty, such as the unmet energy of a car that leaves hours later, back to the decisions that caused it in fewer updates. The dueling architecture [32] splits the network into a state value and action advantages,

    Q_θ(s,a) = V_θ(s) + A_θ(s,a) − (1/|A|) Σ_a' A_θ(s,a')                 (3)

so the value of a state is learned from every action taken in it. This suits our station: whenever the budget covers every car's need, all ranking rules give the same powers and only V matters.

Distributional RL learns the whole distribution of the return instead of its mean. QR-DQN [33] represents it by K quantiles q_k(s,a) at the fractions τ̂_k = (2k − 1)/(2K), trains them with the quantile Huber loss, and acts greedily on their mean (1/K) Σ_k q_k(s,a). The spread of the quantiles then says how uncertain a day's outcome is, not only how good it is on average.

---

## III-A. Related Work: Value-Based Methods

(Years: [4] 2023, [5] 2024, [6] 2024, [7] 2023, [8] 2025, [9] 2026.)

Value-based deep RL has been applied to charging at very different scales. Zhang et al. [4] coordinate EV charging with photovoltaic generation using a double deep Q-network with prioritized experience replay. Han et al. [5] schedule large numbers of EVs across many charging devices with a DQN that combines a dueling architecture with noisy-network exploration, minimising queueing and idle times. The setting closest to ours is CASA [6], a DQN that schedules a single public station with limited infrastructure and trades operating cost against response time and service success, but without measuring fairness between users. Azzouz and Fekih Hassen [7] use a DQN on real data to plan charging time slots a day ahead, whereas we control the station every 15 minutes during the day. Kamrani et al. [8] let each aggregator learn how much energy to buy with a double DQN, after which a real-time dispatcher prioritises the EVs, and they measure fairness with Jain's index between aggregators; this learned budget followed by rule-based prioritisation is the closest analogue to our meta action. Jiang et al. [9] scale value-based learning to several cooperating stations with QMIX value factorisation. Our value-based agents differ in three ways: they rank individual cars within the day, they are judged on fairness between cars with Jain's index, and they are compared with policy-gradient, actor-critic and safe or imitation methods on the same scenarios and budget, with a distributional variant that exposes the risk of each day.

---

## IV-D1. Value-Based Agents: D3QN and QR-DQN

[configs/algos/d3qn_tuned.yaml, qrdqn_tuned.yaml; configs/search/d3qn.yaml, qrdqn.yaml; results/tables/tune_d3qn.md, tune_qrdqn.md]

Both value-based agents act on the meta action of Section IV-B: every 15 minutes they pick one of 16 rule–budget pairs or a pause. Seventeen discrete actions keep the maximisation over actions exact, and the policy stays readable, for example "LLF at 50% in the evening price peak". A pure rule is one of the choices: playing LLF at full budget at every step reproduces the LLF baseline exactly: in a manual check on one training day, both gave identical powers at every step and the same return.

**D3QN.** We implemented D3QN in PyTorch: a shared MLP trunk with the dueling head of (3), the Double DQN target of (2) with n = 3, the Huber loss, Adam, and gradient-norm clipping at 10. Transitions go to a replay buffer of 200,000; learning starts after 5,000 steps with one gradient step of 256 samples per environment step. Exploration is ε-greedy, with ε decayed linearly from 1.0 to 0.05 over the first 40% of training. Observations are normalised with a running mean and variance that is frozen for evaluation and saved with the checkpoint.

**QR-DQN.** We use the sb3-contrib implementation [29] with K = 50 quantiles, the same buffer, batch size and exploration schedule, and observation normalisation without reward normalisation, so the quantiles stay in reward units and can be compared with realised returns (Section VI-B1). Unlike our D3QN, this implementation uses one-step targets.

**Tuning and training.** Following the equal-budget rule (Section V), we drew eight configurations from a search space declared before tuning and trained each for 100,000 steps with seed 0, choosing by validation return.
- D3QN search space: learning rate {5×10⁻⁵, 10⁻⁴, 3×10⁻⁴}; n ∈ {1, 3}; soft (τ = 0.005) or hard (every 2,000 steps) target update; trunk 128-128 or 256-256; exploration fraction 0.2 or 0.4. The three best configurations all used three-step targets. The chosen one has a 128-128 trunk, a learning rate of 5×10⁻⁵ and a hard target update (validation return −23.75).
- QR-DQN search space: the same learning rates; K ∈ {25, 50}; target update every 1,000 or 5,000 steps; the same exploration fractions. The choice was a 256-256 trunk, K = 50, a learning rate of 5×10⁻⁵ and updates every 1,000 steps (−26.78).

Each method was then trained with five seeds for 300,000 steps (about 3,100 simulated days), evaluated every 20,000 steps on the 450 validation scenarios, and the best checkpoint of each seed was frozen for the single test run. For the ablation AB1 we retrained D3QN with the same configuration and w_f = 0 (three seeds).

---

## VI-B1. Results: Value-Based Methods

[results/tables/curves_A.csv, val_A.md, ab1.md, test_A.md, main_val.csv, main_test.csv, rule_choice_d3qn_by_hour.csv, rule_choice_d3qn_by_price_quartile.csv, qrdqn_quantiles_test.md; results/runs/{d3qn,qrdqn}/main/seed*/val_summary.json]

**Figure (F2, panel A): `results/figures/F2_curves_A.png`** (full width).
Caption: Validation learning curves of D3QN and QR-DQN (mean and 95% bootstrap band over five seeds, 450 validation scenarios every 20,000 steps). D3QN starts near a random meta action and improves steadily; QR-DQN starts far below it and needs about 120,000 steps to pass it.

**Learning.** D3QN learns quickly and steadily: its validation return rises from −26.64 after 20,000 steps, just above a random meta action (−27.05), to −24.36 at 300,000 steps, while its unmet energy falls from 18.6 to 10.7 kWh per day. QR-DQN begins far worse (−38.79, 60.7 kWh unmet), passes the random policy after about 120,000 steps and ends at −25.68. D3QN's seed band narrows after 80,000 steps, and every seed's best checkpoint of either method came between 220,000 and 300,000 steps, so neither method had clearly converged.

**Validation and test.** With the best checkpoint of each seed, D3QN reaches a validation return of −24.11 [−24.26, −23.96] with 9.62 kWh unmet and a Jain index of 0.987, and QR-DQN −25.18 [−25.51, −24.84] with 14.09 kWh unmet. Both stay below LLF (−22.23, 0.95 kWh unmet), although LLF at full budget is one of their 17 actions. On the test days the order is unchanged: D3QN scores −21.23 [−21.35, −21.10] and QR-DQN −22.45 [−22.89, −22.08], 12th and 13th of the 16 methods in Table T3, against −19.40 for LLF. Compared day by day, both have a lower return than LLF on 45 of the 46 test days: they save 0.31 and 0.49 €/day (median) but leave 7.2 and 12.0 kWh more unmet.

**Table (AB1): D3QN with (w_f = 0.5, five seeds) and without (w_f = 0, three seeds) the fairness term, on validation; change = AB1 − main**

| Metric | Main | AB1 | Change [95% CI] |
|---|---|---|---|
| Cost (€/day) | 10.19 | 10.00 | −0.19 [−0.25, −0.14] |
| Unmet (kWh/day) | 9.62 | 13.10 | +3.49 [+2.52, +4.46] |
| Jain index | 0.987 | 0.980 | −0.007 [−0.008, −0.006] |
| Min. served | 0.683 | 0.601 | −0.083 [−0.101, −0.065] |
| Urgent served (%) | 90.4 | 87.0 | −3.4 [−4.5, −2.4] |

**AB1: what the fairness term costs.** Removing the fairness term saves 0.19 €/day but leaves 3.49 kWh more unmet energy, lowers Jain's index and the minimum served ratio, and serves 3.4 points fewer urgent cars; every difference is significant in a paired Wilcoxon test over the 450 validation scenarios (p ≤ 10⁻²⁰). The fairness term therefore does not trade demand for equality: by rewarding cars that are on track at every step, it gives the agent an early signal that the unmet-energy penalty, which arrives only when a car leaves, does not.

**Figure (F4): `results/figures/F4_rule_choice_d3qn.png`** (full width).
Caption: Rule-choice map of D3QN on validation: share of steps (with at least one car present) on which each rule–budget pair is chosen, (a) by hour of day and (b) by price quartile within the day (5 seeds × 450 scenarios).

**What D3QN learned.** The rule-choice map shows a mixed policy rather than one rule: LLF is chosen on 28.5% of the steps with cars present, EDF on 25.7%, largest need first on 23.0% and least served first on 21.4%. Two patterns are clear. The budget follows the price: the full budget is chosen on 35.5% of the steps in the cheapest price quartile and on 26.6% in the most expensive, where the 50% budget rises from 16.0% to 28.7%. And urgency rules take over late in the day: LLF at 50% budget covers up to 23% of the steps around 20:00, as the evening price peak ends, and in the last hour LLF at 75–100% budget and least served first (mostly at 25% and 75% budget) dominate as every remaining car must leave at midnight. Mixing rules where LLF alone would do better suggests that the learned action values of the rules are too close to separate within 300,000 steps.

**QR-DQN's quantiles.** On the test days the predicted median ranks the days well: at 12:00 it correlates with the realised return to midnight at 0.89–0.91. The predicted spread, however, is far too narrow: the 10–90% band contains only 13–15% of the realised returns instead of the nominal 78%, and the predictions are optimistic overnight and in the morning (mean bias +3.84 between 00:00 and 06:00 and +4.35 between 06:00 and 12:00). The quantiles carry information about the mean outcome of a day, but they are not a calibrated risk measure; a possible cause, which we did not test, is the one-step targets combined with the training budget. (Optional figure: `results/figures/A6_qrdqn_quantiles_test.png`.)

---

## Hand-off items

### VII-A lesson (4 sentences)

Value-based RL on a discrete meta action was easy to train and easy to read: D3QN learned within 300,000 steps with narrow seed bands, and its policy can be described as a rule and a budget by hour and price. It never matched the best rule it could choose, LLF at full budget, and left 7.2 kWh more unmet energy than LLF on a median test day for a 0.31 €/day saving, which suggests that the 17 action values were too close to separate with a delayed unmet-energy penalty. The fairness term helped rather than cost: without it D3QN left 3.49 kWh more unmet per day for a 0.19 €/day saving. QR-DQN's return distribution ranked days well (correlation 0.89–0.91 at noon) but its spread was far too narrow to serve as a risk measure, and both methods were hurt most by capacity stresses.

### VII-B limitations

- The meta action offers only 4 rules × 4 budgets: it cannot express per-car decisions such as holding back one car while charging another, which the priority action can.
- QR-DQN (sb3-contrib) uses one-step targets while our D3QN uses three-step targets, so the two differ in more than the distributional head.
- Every seed's best checkpoint came between 220,000 and 300,000 steps, so neither method had clearly converged within the equal step budget.
- The chosen D3QN configuration (tune_4) reached its best validation score at its first evaluation, after 20,000 of its 100,000 tuning steps (tune_d3qn.md). With one seed per configuration, the pick may partly reflect noise in the validation scores; its five main runs still improved until 240,000–300,000 steps.
- Validation numbers use the best checkpoint of each seed, selected on the same validation scenarios, so they are optimistic; the test numbers are not.
- No unsafe behaviour is possible: the allocator kept the peak at or below 50 kW in every evaluation (peak_kw in main_test). The weakness is under-serving rather than exploitation: D3QN trades unmet energy for small cost savings although the reward penalises that trade, which points to a learning shortfall, not a reward loophole.

### T2 rows (Section V)

| Method | Key hyperparameters (chosen on validation) | Env steps | Wall-clock | Hardware |
|---|---|---|---|---|
| D3QN | own PyTorch, Double DQN + dueling head, 3-step targets; MLP 128-128; Adam lr 5e-5; Huber loss; grad clip 10; buffer 200k; batch 256; learning starts 5k; hard target update every 2k steps; ε 1.0→0.05 over 40% of steps; γ 0.99; running observation normalisation | tuning 8 × 100k; main 5 × 300k; AB1 3 × 300k | tuning 13.5–18.6 min per config; main ≈ 41.7 min per seed (5 seeds in parallel) | Windows laptop, Intel Core i7-13650HX (20 threads), CPU only |
| QR-DQN | sb3-contrib QRDQN, 50 quantiles, 1-step targets; MLP 256-256; lr 5e-5; target update every 1k steps; buffer 200k; batch 256; learning starts 5k; ε 1.0→0.05 over 40%; γ 0.99; VecNormalize on observations only | tuning 8 × 100k; main 5 × 300k | tuning 28.5–40.8 min per config; main ≈ 153 min per seed (5 seeds in parallel, 4 threads each, partly on battery) | same laptop |

Tuning tables: results/tables/tune_d3qn.md, tune_qrdqn.md.

### Stress tests (VI-C)

Files: results/test/stress/{arrivals_x1.5, limit_35kw, price_spikes, perfect_departures, noisy_departures}/{d3qn,qrdqn}_main_seed{0..4}.json (+ _per_scenario.parquet); compiled in results/tables/stress_A.md. What hurts most: capacity. The 35 kW limit costs D3QN 10.93 in return and 13.9 kWh unmet per day.

### Table T1 rows (for Lara)

"check" = not stated in the summaries we verified; please confirm in the paper.

| Ref | Family | Objectives | Fairness metric | Urgency handling | Constraint handling | Data |
|---|---|---|---|---|---|---|
| [4] Zhang et al. 2023 | value-based (Double DQN + prioritized replay, LSTM) | cooperative charging with PV; cost (check) | none (check) | check | check | check |
| [5] Han et al. 2024 | value-based (DQN, dueling, noisy nets) | EV queueing time, charger idle time | none (check) | queue (check) | check | large-scale case studies (check) |
| [6] Zhang et al. 2024 (CASA) | value-based (DQN) | operating cost, response time, service success | none | per-user quality-of-service requirements | limited station infrastructure | simulation (check) |
| [7] Azzouz & Fekih Hassen 2023 | value-based (DQN, decentralized) | waiting time, cost; day-ahead slot planning | none (check) | check | check | real dataset |
| [8] Kamrani et al. 2025 | value-based, multi-agent (Double DQN + prioritized replay) | energy purchase of aggregators; fair dispatch | Jain's index (between aggregators) | EVs prioritised by a real-time dispatch controller | operator sets each aggregator's maximum power from power-flow constraints | check |
| [9] Jiang et al. 2026 | value-based, multi-agent (QMIX, double hypernetwork) | profit of several stations with storage and renewables, energy trading | none (check) | check | check | real-world data (two regions) |

### Contribution line (Playbook 10.5)

Ghadi Ammar (Member A): built the environment, safe allocator, reward and training harness; implemented and evaluated D3QN and QR-DQN; ran AB1, the rule-choice analysis and the QR-DQN quantile calibration; compiled the stress tests; wrote II-A, II-B, III-A, IV-B, IV-D1, VI-B1 and VI-C.

### AI tools

An AI assistant (Claude, Anthropic) was used to review code, write analysis scripts, draft text and check reported numbers against the committed result files; all code was run and all text and numbers were checked by the author.

### References used (Playbook Section 11 numbers)

Literature: [4], [5], [6], [7], [8], [9]. Credits: [29] Stable-Baselines3 (sb3-contrib), [30] DQN, [31] Double DQN, [32] Dueling DQN, [33] QR-DQN, [40] Jain's index.
Notes for Lara: DOIs found on 7 Dec – [4] 10.1016/j.engappai.2022.105642, [5] 10.1007/s40747-024-01587-w, [6] 10.1007/s00521-024-09530-3, [7] 10.3390/en16248102. [8]: the publisher lists the first author as "Arian Shah Kamrani" (the Playbook writes "A. S. Kamrani"). [9]: the arXiv page says it is now published in *Sustainable Energy, Grids and Networks*.
