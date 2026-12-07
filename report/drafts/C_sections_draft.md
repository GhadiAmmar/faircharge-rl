---
title: "FairCharge-RL report, Member C (Raghad): off-policy actor-critic and multi-objective RL"
subtitle: "Draft for Ghadi to merge. Sections II-D, III-C, IV-D3, VI-B3, plus the end items. Numbers from committed files on main (file name in brackets); [TODO] marks what is still open."
---

# II-D. Off-policy actor-critic and multi-objective RL

This part covers SAC, TD3 and preference-conditioned SAC, which output the continuous priority action of IV-B. An actor (μ_θ or π_θ) chooses the action and a critic Q_ψ(o_t, a_t) estimates its return. Both are off-policy: transitions are stored in a replay memory M and reused many times, which saves samples compared with PPO.

TD3 [37] learns a deterministic actor. It keeps two critics Q_ψ1, Q_ψ2 and uses the smaller one in the target, y_t = r_t + γ min_k Q_ψk'(o_t+1, μ_θ'(o_t+1) + ε̃), with clipped target noise ε̃ ~ clip(N(0, ν̃²), −δ, δ). This limits over-estimation of Q. The actor is updated every d critic updates, and exploration adds noise N(0, ν²) to the action.

SAC [36] learns a stochastic actor and maximises return plus entropy: J(π) = E[Σ_t γ^t (r_t + α H(π(· | o_t)))]. The temperature α is tuned automatically to keep the entropy near a target H̄, which sets how much the agent explores.

Multi-objective RL treats the reward as a vector (cost, unmet energy, unfairness) and seeks the Pareto front, where no objective can improve without another getting worse. Each weight w = (w_c, w_u, w_f) of the reward gives one point; a preference-conditioned policy π_θ(a_t | o_t, w) takes w as input, so one network serves every weight [N3]. For our station, one agent can then move between cheap and fair without retraining.

*(Symbols used only in this part: μ_θ actor, Q_ψ critic, M replay memory, ε̃ target noise with standard deviation ν̃ and clip δ, d policy delay, ν exploration noise, α entropy temperature, H entropy, H̄ target entropy, w weight vector. They avoid σ_j, c_t and the other II-A symbols.)*

# III-C. Off-policy actor-critic and multi-objective EV charging

This paragraph reviews off-policy actor-critic and multi-objective work on EV charging. Zhao et al. [17] schedule an EV cluster with TD3 and a GRU forecaster, trading cost against load variability, but do not measure fairness between cars. Ou et al. [16] train SAC on emissions, curtailment and unmet demand and compare nine strategies, including MPC, over ten runs; we follow this evaluation design and add a fairness index. Chen et al. [N1] model charger operation with demand-response services as a constrained MDP and solve it with SAC plus an augmented Lagrangian; constraints are handled by learned penalties, whereas our allocator makes every action feasible by construction. Haghighi et al. [N2] use SAC, with TD3 as a comparison, to run second-life battery storage at a charging station under uncertain arrivals and prices; they control the battery, not which car charges first, which is our decision. Kemper et al. [18] find multi-objective neuroevolution competitive with a preference-conditioned DDPG on scenarios fitted to ACN-Data, but control PV self-use and SoC targets, not urgency, and measure no fairness index; Wang and Lin [19] train one fixed weighted sum with an LP safety layer. Ambadkar et al. [N3] show that one preference-conditioned policy can cover a Pareto front. We bring this to EV charging: SAC conditioned on the three reward weights, compared with a perfect-foresight LP oracle at the same nine weights.

*New references (not in Playbook Section 11; please add to the list and renumber):*

- [N1] G. Chen, L. Yang, and X. Cao, "A deep reinforcement learning-based charging scheduling approach with augmented Lagrangian for electric vehicles," *Appl. Energy*, vol. 378, Art. no. 124706, 2025, doi: 10.1016/j.apenergy.2024.124706. https://doi.org/10.1016/j.apenergy.2024.124706
- [N2] R. Haghighi, A. Hassan, V.-H. Bui, A. Hussain, and W. Su, "Deep reinforcement learning-based optimization of second-life battery utilization in electric vehicles charging stations," arXiv:2502.03412, 2025, doi: 10.48550/arXiv.2502.03412. https://arxiv.org/abs/2502.03412
- [N3] T. Ambadkar, S. Panda, S. Kale, J. Dodge, and A. Verma, "Preference conditioned multi-objective reinforcement learning: Decomposed, diversity-driven policy optimization," arXiv:2602.07764, Feb. 2026, doi: 10.48550/arXiv.2602.07764. https://arxiv.org/abs/2602.07764 (listed as a NeurIPS 2026 poster at https://neurips.cc/virtual/2026/poster/149722; proceedings not yet published, so cited as a preprint)

# IV-D3. SAC, TD3 and preference-conditioned SAC

This part describes how we trained the three off-policy actor-critic agents. All three use Stable-Baselines3 [29] on the shared environment, with the priority action and the safe allocator g of IV-B, so we changed nothing in the environment except, for Pref-SAC, three extra observation entries.

**Networks.** Actor and critics are MLPs with two hidden layers of 256 units (ReLU). The actor ends in a squashing function (tanh for SAC, then rescaled to [0,1]) so that every output is a valid budget share or priority. Both methods use a 300k-transition replay buffer, soft target updates with τ = 0.005, one gradient step per environment step, and 5k random warm-up steps before learning. We gave TD3 the same warm-up, buffer and update rate as SAC so that only the algorithm differs.

**Exploration.** SAC explores through its entropy term with automatic α; tuning chose a target entropy H̄ = −8.5, half of SB3's default −17 (= −dim a). A lower target lets the policy become more decisive. TD3 adds Gaussian noise with ν = 0.1 to the action, clipped to [0,1].

**Tuning and training loop.** We followed the equal-budget rule (V): 8 configurations drawn from a declared search space, 100k steps and one seed each on validation, then 5 seeds × 300k steps with the chosen configuration (tune_sac.csv, tune_td3.csv). Every 20k steps the agent was scored on the 450 validation scenarios by the shared evaluator, and the checkpoint with the best validation return was kept.

**Preference-conditioned SAC (Pref-SAC).** The environment appends the scaled weights (w_c, w_u, w_f) to the observation (indices 121–123). At every training episode it draws w_c ∈ {0.5, 1, 2} and w_f ∈ {0, 0.5, 2} with w_u = 6, and the reward uses those weights. The network is the tuned SAC configuration. The best checkpoint was chosen at the main weights (1, 6, 0.5). After training we evaluated the same network at all nine weights, which gives a whole Pareto front from one model instead of nine separate runs. Pref-SAC learns nine tasks at once, so we planned 600k steps and 3 seeds for it in configs/algos/pref_sac.yaml (see VII-B).

*(Figure F1 needs no change for my part.)*

# VI-B3. Off-policy actor-critic results

This part covers learning, the Pref-SAC front, test results against LLF and SAC's behaviour.

**Learning curves (Fig. F2 panel C).** All three methods beat the random policy (validation return −31.12, val_summary.json) within 40k steps (curves_C.csv). SAC learned faster than TD3: at 100k steps SAC's unmet energy was 5.36 [4.12, 6.78] kWh/day, close to its 300k value of 4.72, while TD3 was still at 12.34 [9.49, 15.68] and only reached 5.19 at 300k. Pref-SAC, scored at the main weights, learned as fast as SAC although it trains on nine weight settings, and changed little after 300k (−22.81 at 300k, −22.74 at 600k). The best validation checkpoints give SAC −22.73 [−22.85, −22.60], TD3 −22.89 [−23.06, −22.71] and Pref-SAC −22.49 [−22.54, −22.44] (main_val.csv), all below LLF (−22.23).

**Pref-SAC front vs. the oracle (extra experiment).** One Pref-SAC network moves along the cost–unmet trade-off as the weights change (pareto_grid_test.csv): raising the cost weight from w_c = 0.5 to 2 (w_f = 0) cuts cost from 9.92 [9.92, 9.93] to 9.52 [9.44, 9.66] €/day but raises unmet energy from 1.72 [1.54, 1.87] to 10.29 [7.34, 12.28] kWh/day. Raising the fairness weight helps the worst-served car: at w_c = 2, w_f = 0 → 2 lifts the minimum served ratio from 0.643 to 0.806 and cuts unmet energy to 4.63 [2.44, 6.72] kWh/day. The LP oracle sits at the same point for all nine weights (9.69 €/day, 0.00 kWh, Jain 1.000; oracle_grid_*.json): with full knowledge of the day it can serve every car and still pay less than any Pref-SAC point that serves well. The front is real but lies inside the oracle's reach; the gap is foresight, not weights.

**Test results vs. LLF (Table T3).** On test, Pref-SAC is the best of our family, −19.70 [−19.73, −19.64], then SAC −19.97 [−20.09, −19.82] and TD3 −20.11 [−20.34, −19.86], all below LLF −19.40 (main_test.csv). They pay slightly less than LLF (SAC 9.88 [9.86, 9.90] vs 9.98 €/day) but leave more energy unmet (2.71 [2.20, 3.09] vs 0.45 kWh/day). The gap is small but consistent: SAC trails LLF by a median −0.30 in return (Wilcoxon, scenarios n = 460, p = 2e−68; paired_test.csv) and on 44 of 46 test days (days n = 46, p = 3e−13; behaviour_C.csv). Peak power never exceeded 50 kW.

**Behaviour.** SAC learned an LLF-like policy: it plays 16.6% of test scenarios exactly as LLF and beats LLF in 14.5% (behaviour_C.csv). Where it loses, it is on urgent cars: urgent cars carry 72.3% [70.6, 74.2] of SAC's unmet energy, against 1.6% for LLF, and SAC serves 94.53% of urgent cars against 99.98% for LLF (main_test.csv). SAC saves a little money by delaying charging, and sometimes delays a car with no slack left.

**Figures.**

- results/figures/F2_curves.png is the assembled F2 (panels A, B, C, one row per family, same axes in every panel; panel D is added when its curves table exists). My panel alone: results/figures/F2_curves_C.png. *Caption of panel C:* Validation learning curves of SAC (5 seeds), TD3 (5 seeds) and Pref-SAC at the main weights (3 seeds): return, unmet energy and Jain index vs. environment steps, mean and 95% bootstrap band over seeds. Notice that SAC settles by about 100k steps while TD3 needs the full 300k, and that Pref-SAC keeps pace with SAC although it learns nine weight settings; its extra 300k steps (right of the dashed line) add little.

![F2 panel C](../../results/figures/F2_curves_C.png)

- results/figures/pref_front_vs_oracle_test.png. *Caption:* Pref-SAC front on test at the nine weight settings (one network; mean and 95% CI over 3 seeds) against the LP oracle at the same weights, with LLF, SAC and TD3 at the main weights. Notice that the weights move Pref-SAC along a clear cost–unmet line, while the oracle reaches zero unmet energy at a lower cost than every well-serving Pref-SAC point.

![Pref-SAC front vs oracle](../../results/figures/pref_front_vs_oracle_test.png)

# End items

## Lesson for VII-A (off-policy actor-critic)

Off-policy actor-critics handle the continuous priority action directly and reuse every transition, so SAC reached a good policy within about 100k steps. SAC was also less sensitive to its settings than TD3: across the 8 tuning configurations validation return ranged from −22.66 to −24.07 for SAC but from −22.55 to −25.49 for TD3 (tune_sac.csv, tune_td3.csv), and TD3 learned more slowly. Their weakness here is urgency: with a reward that sums cost and unmet energy over the day, they learned to save a little money by delaying cars and paid for it on urgent cars, so on average they ended close to LLF but never above it (SAC beats LLF on 14.5% of test scenarios and on 2 of the 46 days, behaviour_C.csv). Preference conditioning was the most useful addition: one network gave a whole trade-off curve and even the best test return of the family.

## Limitations for VII-B

- Pref-SAC used 600k steps and 3 seeds, against 300k steps and 5 seeds for every other method: it learns nine weight settings at once, but this breaks the equal-budget rule, so part of its test edge over SAC (−19.70 vs −19.97) may come from extra training, although its validation curve changed little after 300k steps (curves_C.csv).
- Unsafe behaviour: no method ever exceeded the station or port limit (the allocator makes this impossible), but SAC and TD3 sometimes left urgent cars short (urgent served 94.53% and 94.37% vs 99.98% for LLF, main_test.csv). We saw no reward exploitation beyond this cost-saving delay.
- Wall-clock: SAC took about 7 h per seed on a Kaggle CPU, about 4× TD3 (T2).

## T2 rows (Section V)

| Method | Key hyperparameters (tuned) | Env steps | Wall-clock | Hardware | Tuning table |
|---|---|---|---|---|---|
| SAC | MLP 256-256; lr 1e-4; batch 512; τ 0.005; buffer 300k; auto α, target entropy −8.5; warm-up 5k; 1 gradient step per env step | tuning 8 × 100k; main 5 × 300k | 408–431 min per seed (config.yaml) | Kaggle CPU, no GPU (torch 2.11 cpu, Python 3.13) | results/tables/tune_sac.csv |
| TD3 | MLP 256-256; lr 1e-4; batch 256; action noise ν 0.1; policy delay 3; target noise ν̃ 0.2 (clip δ 0.5); τ 0.005; buffer 300k; warm-up 5k | tuning 8 × 100k; main 5 × 300k | 102–114 min per seed | Kaggle CPU, no GPU | results/tables/tune_td3.csv |
| Pref-SAC | tuned SAC settings; weights as input; w_c ∈ {0.5, 1, 2}, w_f ∈ {0, 0.5, 2} drawn each episode | no own tuning; main 3 × 600k | 249–250 min per seed | Kaggle GPU (Tesla T4; torch 2.11 cu130) | uses tune_sac.csv |

## Stress tests for VI-C

Files (run with scripts/stress_test.py on test days after C6; summary in results/tables/stress_C.csv):
- results/test/stress/{arrivals_x1.5, limit_35kw, price_spikes, perfect_departures, noisy_departures}/sac_main_seed0–4.json, td3_main_seed0–4.json and pref_sac_pref_seed0–2.json (each with a _per_scenario.parquet; Pref-SAC at the main weights)
- the five rules in the same folders: afap.json, rr.json, edf.json, llf.json, price_llf.json
- summary of our methods next to LLF: results/tables/stress_C.csv (and .md)

**What hurts our methods most:** a lower station limit. At 35 kW, SAC's unmet energy rises from 2.71 [2.20, 3.09] to 11.46 [10.42, 12.39] kWh/day and its share of urgent cars served falls from 94.53% to 85.48%, while LLF rises only to 5.63 kWh/day (stress_C.csv); 50% more arrivals is the second hardest (SAC 7.77 [6.57, 9.15] kWh/day). Price spikes raise every method's cost by about 2.5 €/day but leave unmet energy almost unchanged. Pref-SAC has the lowest unmet energy of the three under every stress and loses the least return under the two capacity stresses; under price spikes SAC loses slightly less (−1.08 vs −1.11).

## Table T1 rows

| Ref. | Family | Objectives | Fairness metric | Urgency handling | Constraint handling | Data |
|---|---|---|---|---|---|---|
| [16] Ou et al., 2026 | Off-policy AC (SAC) | Emissions, curtailed renewables, unmet demand | None | Unmet-demand penalty only | Reward penalties | Simulated (EV2Gym, 25 chargers, workplace EV behaviour, EirGrid carbon intensity) |
| [17] Zhao et al., 2026 | Off-policy AC (TD3) + GRU forecast | User cost, load fluctuation, peak growth | None | Required-energy reward term; arrival-to-departure window | Sigmoid output, window masking, clipping | Real community load and time-of-use prices; simulated EV sessions |
| [18] Kemper et al., 2025 | Multi-objective neuroevolution vs. MODDPG (preference-conditioned) and DDPG | SoC at departure, PV self-consumption, power smoothing | None (SoC reward averaged over departed EVs) | Remaining time in the state; no explicit mechanism | Episode ends with a negative reward on violation (phase current, 40 kW grid limit) | Sessions from a model fitted to ACN-Data; real PV data (Germany) |
| [19] Wang and Lin, 2024 | Multi-objective DRL | Profit and reputation (weighted sum; pricing + scheduling) | None | Hard demand-before-deadline constraint; three EV types | LP safety layer | Real prices (Shenzhen) and arrival counts (a Davis station) |
| [N1] Chen et al., 2025 | Off-policy AC (SAC + augmented Lagrangian) | Charging operation with demand-response services [TODO: exact objective] | None | [TODO: check paper] | Constrained MDP, augmented Lagrangian | Real electricity prices |
| [N2] Haghighi et al., 2025 | Off-policy AC (SAC; TD3 compared) | Cost (incl. capital and degradation), peak grid load | None | Not addressed (battery control) | [TODO: check paper] | One year of data [TODO: source] |
| [N3] Ambadkar et al., 2026 | Preference-conditioned MORL (PPO-based) | General multi-objective benchmarks | Not applicable | Not applicable | Not applicable | MO-Gymnasium-style benchmarks [TODO: check] |
| Ours (C) | Off-policy AC: SAC, TD3, Pref-SAC | Cost, unmet energy, fairness (weights as input for Pref-SAC) | Jain index of on-track ratios | Laxity-sorted slots; unmet penalty | Safe allocator (feasible by construction) | ACN-Data sessions, day-ahead prices |

## Contribution line (Playbook 10.5)

Member C (Raghad): built the rule baselines, the evaluation, statistics and test pipeline; implemented and evaluated SAC, TD3 and preference-conditioned SAC; ran the single test run and the stress evaluations; wrote II-D, III-C, IV-C1, IV-D3, V, VI-A, VI-B3 and VII-A. [Edit if the section list changed: this draft covers II-D, III-C, IV-D3, VI-B3; IV-C1, V and VI-A are separate.]

## AI tools

We used Claude (Anthropic, model Claude Opus) as a coding and writing assistant: to draft and review code for the evaluation pipeline, the SAC/TD3/Pref-SAC trainers and the analysis scripts, to plan the Kaggle runs, and to draft the text of these sections. Every number was taken from committed result files and checked by us; every reference was checked on its publisher or arXiv page. We remain responsible for all code and text.
