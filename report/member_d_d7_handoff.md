# FAIRCHARGE-RL — MEMBER D (LARA)

**D7 report handoff for Ghadi**

7 December 2026

The four sections below are intended for the IEEE report. Parenthetical repository filenames are verification pointers for the editor; retain the corresponding figure/table references in the final manuscript. Literature numbers are the Playbook §11 numbers and should be remapped consistently when merging the bibliography.

## II-E. Action masking and behaviour cloning

Action masking and behaviour cloning offer two ways to introduce domain knowledge into a charging policy. Proximal policy optimization (PPO) updates a policy using a clipped probability-ratio objective to limit large changes between successive policies [34]. For a discrete action space, a binary mask m_t(a) indicates whether action a is admissible at state s_t. The masked policy is `πθ^m(a|o_t) = m_t(a)πθ(a|o_t) / Σ_b m_t(b)πθ(b|o_t)`, where the sum runs over the action space. At least one admissible action must exist. Invalid actions thus receive zero probability during sampling and evaluation [38]. Unlike reward penalties, masking prevents the selection of excluded actions rather than merely discouraging them after execution. In our setting, masking limits choices when charging deadlines become critical; the allocator independently enforces physical power limits.

Behaviour cloning (BC) learns a policy from expert observation–action pairs without interacting with the environment during training. Given M labelled pairs (o_k, a_k*), a deterministic policy fθ minimizes the mean squared error `L(θ) = M⁻¹Σ_k ||fθ(o_k) − a_k*||²`, with regularization where appropriate. Expert demonstrations can transfer optimization knowledge into a fast online controller. However, prediction errors may lead to observations absent from the expert dataset, a distribution-shift problem addressed by approaches such as DAgger [39]. These methods let us compare explicit urgency knowledge against imitation of an offline charging optimizer.

## III-D. Safety-aware and imitation-based charging

Safety-aware charging research incorporates operational knowledge through constraints, action correction or expert demonstrations. Fan et al. [20] developed constrained off-policy RL for distribution-grid operation, avoiding manual violation-penalty tuning; their network constraints differ from our station-level allocation problem. Qi et al. [21] used hierarchical constrained DRL for electric buses, whose scheduled trips differ from uncertain passenger-car deadlines. DuMES [23] corrects unsafe charging actions through two safety modules, whereas our shared allocator directly enforces port and station limits. Li et al. [24] incorporated optimization-derived expert experience into interpretable DRL for smart charging; our BC deliberately uses fixed supervised demonstrations rather than subsequent RL optimization. Ghahtarani et al. [25] combined imitation and DAgger for online centralized scheduling, offering a way to address learner-induced distribution shift that our fixed dataset does not address. Orfanoudakis et al. [26] used graph representations and offline decision transformers for changing charging-network topologies, rather than pointwise regression over fixed slots. These works motivate a controlled comparison of masking and imitation under common scenarios, physical limits and explicit per-car service and fairness metrics.

## IV-D4. Masked PPO and behaviour cloning

We implemented both policies using the shared 121-feature observation and safe allocator without the optional urgency shield. Masked PPO chooses among 17 discrete meta-actions: pause or one of four scheduling rules (LLF, EDF, least served and largest need) combined with four budgets (25%, 50%, 75% and 100% of P̄). Its actor and critic each have two 128-unit tanh layers, with categorical action logits and a scalar value estimate, respectively.

The mask uses current occupancy and estimated laxity `ℓ_j,t = (t̂_j^d − t)Δt − (E_j − e_j,t)/r̄`. Empty stations permit only pause; if no car is critical (ℓ_j,t < Δt), all actions are legal. Otherwise, only LLF actions with a budget covering `min(P̄, Σ_critical min(r̄,(E_j − e_j,t)/Δt))` are allowed, with full-budget LLF as fallback. The mask is applied during stochastic training and deterministic evaluation. The allocator still enforces physical limits and cannot guarantee complete service under infeasible requests or inaccurate departures. We used clipped PPO with Adam, generalized advantage estimation, γ = 0.99 and zero entropy bonus in the winning configuration. Eight configurations were tuned with 100,000 requested steps; five final seeds requested 300,000 steps each. The best checkpoint was chosen by validation return, breaking ties by lower unmet energy (`tune_masked_ppo.csv`; `masked_ppo_main_seeds.csv`).

BC used an offline LP schedule for admitted training cars, replayed in power mode to generate observations and expert labels. Each label contains a budget share `min(1,Σ_j p_j,t/P̄)` and priorities `φ_i,t = p_i,t/r̄` in the observation's current slot order. The archive contains 14,400 observation–action pairs from 150 training days. We used 120 whole days (11,520 labels) for fitting and 30 disjoint days (2,880 labels) for holdback. The two-layer, 128-unit ReLU regression network predicts 17 continuous components clipped to [0,1]. Adam minimizes squared error with L2 regularization; the checkpoint minimizes clipped holdback MSE, with eight-epoch patience. Eight configurations were tuned and five final seeds were fitted without RL environment steps (`tune_bc.csv`; `bc_main_seeds.csv`). The learned priorities are passed through the allocator, so imitation need not reproduce the original LP dispatch exactly.

## VI-B4. Safety and imitation results

Masked PPO approached the strongest rule baseline, whereas BC (oracle) had considerably worse service despite lower electricity expenditure. Figure F2(D) shows that Masked PPO validation return improved from −23.54 at 20,000 steps to −22.37 at 100,000 steps, then declined to −22.86 at 300,032 steps (five-seed means, main `curves.csv`). BC required no training environment steps; its internal holdback error fell from approximately 0.043 to 0.022 (`bc_fit.json`). The separate epoch plot avoids implying repeated environment validation during supervised fitting.

On 460 held-out scenarios, Masked PPO achieved return −19.462 [−19.539, −19.407], cost €9.969/day [9.959, 9.977], unmet energy 0.656 kWh/day [0.498, 0.857] and terminal Jain 0.9986 [0.9981, 0.9989]. BC (oracle) achieved −33.224 [−36.228, −30.220], €8.064/day [7.627, 8.508], 40.147 kWh/day [30.454, 49.698] and 0.7848 [0.7374, 0.8325], respectively (`main_test.csv`; five-seed means and 95% seed-bootstrap intervals). Deterministic LLF attained −19.398, €9.978/day, 0.453 kWh/day and 0.9989 (`main_test.csv`). Thus Masked PPO did not improve LLF's mean return or service; BC's lower expenditure accompanied substantially larger shortfalls.

Figure F6 shows that 89.54% of selected-checkpoint validation decisions were restricted, including 39.09% pause-only and 50.46% urgency-driven LLF-only decisions (`d5_mask_by_hour.csv`; `mask_by_hour.json`). At 17:00, 99.22% were restricted. For example, two critical cars with 1.75 kWh remaining each require 14 kW over one interval; the mask excludes the 12.5 kW budget and leaves 25, 37.5 and 50 kW LLF choices (`test_smoke_masked_ppo.py`; illustrative synthetic fixture). BC validation return improved from −39.539 to −32.975 when fitting labels increased from 2,880 to 11,520, in a single-seed study (`d5_bc_data_size.csv`).

AB4 compared allocator-based PPO with direct-power PPO trained with an overload penalty κ = 1. On validation, the three matched seeds averaged unmet energy 6.23 versus 201.68 kWh/day and common-reward return −23.43 versus −74.37 (`ab4_matched_summary.csv`). Both arms had zero overload events at selected validation checkpoints; direct-power PPO undercharged rather than overloading. These results support the importance of action representation in this experiment, not a causal claim that masking alone improves performance or that penalties necessarily fail.

## SUPPLEMENTARY HANDOFF ITEMS

### VII-A. Lesson (four sentences, for Raghad)

Hard physical limits and satisfactory service are separate requirements. Masked PPO approached LLF on the held-out cases, while BC's fast inference did not prevent substantial unmet demand (`main_test.csv`; `decision_timing_summary.md`). More expert fitting data improved BC validation return in one seed, but this does not establish generalization across seeds (`d5_bc_data_size.csv`). The LP oracle's virtually complete service despite lower shared return than Masked PPO also demonstrates why cost, service and fairness must be reported alongside reward (`main_test.csv`).

### VII-B. Limitations (for Clara)

BC may encounter states absent from its fixed expert archive, and converting LP dispatch to continuous priorities can lose information; neither mechanism was causally isolated. AB4 exhibited undercharging in the raw-power arm but no pre-station-cap overload at the selected validation checkpoints; training-time overload counts are unavailable, so reward exploitation and overload-penalty causation are not established (`ab4_matched_summary.csv`; `ab4_raw_power_diagnostics.csv`). Masked PPO and BC differ in training objective and action representation, preventing attribution of their performance gap to masking alone.

### T2. Training and computational details (for Section V)

- **Masked PPO** | tune_2 | 128×128 tanh; Adam LR 0.0003; rollout 512; batch 256; 10 epochs; γ 0.99; GAE λ 0.95; clip 0.2; entropy 0; one environment | 8 tuning configs × 100k requested; 5 main seeds × 300k requested / 300,032 actual | mean total main wall time 565.93 s/seed, including 221.13 s training and 342.99 s validation | local Windows CPU; no GPU; precise training CPU model unrecorded | `results/tables/tune_masked_ppo.csv`; `masked_ppo_main_seeds.csv`.
- **BC (oracle)** | tune_6 | 128×128 ReLU; Adam initial LR 0.001; L2 0.001; batch 256; max 100 epochs; patience 8 | 8 tuning configs; 5 main seeds, 0 RL training steps; 11,520 fit + 2,880 holdback labels per main seed | mean total main wall time 12.27 s/seed, fitting 2.62 s; rest includes setup, I/O and evaluation | local Windows CPU; no GPU | `results/tables/tune_bc.csv`; `bc_main_seeds.csv`.

The recorded wall times are means, not inference latency. Timing components are separately instrumented and need not sum exactly.

### T4. AB4 row (validation only; matched seeds 0–2; mean ± sample SD, not CI)

| Metric | Allocator PPO | Raw-power PPO |
| --- | ---: | ---: |
| Common return/day | −23.43 ± 1.28 | −74.37 ± 5.35 |
| Cost (€/day) | 10.42 ± 0.29 | 2.16 ± 0.61 |
| Unmet (kWh/day) | 6.23 ± 5.32 | 201.68 ± 15.33 |
| Terminal Jain | 0.99159 ± 0.00727 | 0.56451 ± 0.07158 |
| Peak (kW) | 50.00 ± 0 | 12.98 ± 1.92 |
| Pre-cap overload events | 0 | 0 |

Source: `results/tables/ab4_matched_summary.csv`. Each arm used identical tuned PPO settings and 301,056 actual steps per seed; raw-power training added `−v_t/50` to reward, both selected policies were scored under the original reward. The environment enforced physical limits in both arms. No held-out AB4 result is claimed.

### VI-C. Stress handoff

The 35 kW station cap caused the largest service and return deterioration for both D methods: unmet energy increased by 32.84 kWh/day for BC and 5.47 kWh/day for Masked PPO relative to the same seeds' C6 baselines (`results/d6/stress/d6_stress_summary.csv`). All 50 jobs respected applicable limits; results reflect 460 fixed test scenarios and one perturbation seed.

Raw exports: results/test/stress/{arrivals_x1.5,limit_35kw,price_spikes,perfect_departures,noisy_departures}/{bc,masked_ppo}_main_seed{0..4}.json and matching per-scenario Parquets.

Derived table: `results/d6/stress/d6_stress_summary.md`. Figure: `results/d6/stress/d6_stress_deltas.png`. Verification: `docs/d6-stage2-verification.md`.

### Figure files and proposed captions

- **F2(D):** `results/figures/F2_curves_D.pdf` (PNG also available). Five-seed Masked PPO validation return, unmet energy and Jain index by training environment steps, with pointwise 95% seed-bootstrap intervals on 450 fixed cases. BC is shown at zero training environment steps after supervised fitting.
- **Supplement:** `results/figures/bc_holdback_mse.pdf` (PNG also available). Holdback mean squared action error by fitting epoch; circles identify each seed's selected checkpoint.
- **F6(a):** `results/figures/d5_mask_by_hour.png`. Hourly fraction of restricted Masked PPO decisions, separated by training and validation phases; nighttime restriction is predominantly pause-only and afternoon restriction predominantly urgency-driven LLF.
- **F6(b):** `results/figures/d5_bc_data_size.png`. Validation return versus expert fitting labels for nested 25%, 50% and 100% subsets, with a fixed holdback and seed 0.
- **AB4 supplementary:** `results/figures/ab4_matched_curves.png`. Matched PPO arms' validation learning curves under their native objectives; use T4's common-reward scores for numerical comparisons.

### T1 literature positioning rows


Columns: Reference / family / objectives / fairness / urgency / constraints / data.

- [20] Fan et al. (2024) / constrained off-policy RL / cost and charging completion under grid uncertainty / not established / not established / learned constraint multipliers and network voltage constraints / simulated IEEE 33-bus system with charging, price and PV inputs.
- [21] Qi et al. (2025) / hierarchical constrained DRL / operational cost and trip energy / not established / scheduled bus trips / PPO-Lagrangian and battery/charger constraints / real-world inputs; dataset identity not established.
- [23] Zhang et al. (2025) / DRL with safety correction / safe EV charging / not established / not established / dual-layer corrective mapping for SoC and station power / exact input dataset not established.
- [24] Li et al. (2025 issue; online 2024) / DRL with expert imitation / V2G benefit and battery aging / not established / not established / optimization-derived expert; detailed enforcement not established / UK demonstration microgrid.
- [25] Ghahtarani et al. (2026) / imitation and DAgger / centralized charging/load scheduling / not established / departure deadlines / capacity and energy feasibility constraints / varied arrivals and Greater Montréal utility-cost case.
- [26] Orfanoudakis et al. (2026) / offline GNN decision transformer / efficient dynamic charging / not established / not established / task-specific enforcement not established / EV2Gym-generated trajectories informed by real-world distributions.

“Not established” means not confirmed in the evidence reviewed, not that the paper necessarily omits the feature.

### Reference map for merging (six recent papers; foundational credits separate)

- [20] Fan, Liebman, Wang. Safety-Aware Reinforcement Learning for Electric Vehicle Charging Station Management in Distribution Network (2024). <https://arxiv.org/abs/2403.13236>
- [21] Qi, Lei, Jonsson, Niyato. Safe and Sustainable Electric Bus Charging Scheduling with Constrained Hierarchical DRL (2025). <https://arxiv.org/abs/2512.03059>
- [23] Zhang et al. DuMES: Deep Reinforcement Learning-Based EV Charging Scheduling With Dual-Layer Safety Modules (2025). <https://doi.org/10.1049/ses2.70017>
- [24] Li et al. Interpretable Deep Reinforcement Learning With Imitative Expert Experience for Smart Charging of Electric Vehicles (2025). <https://doi.org/10.1109/TPWRS.2024.3425843>
- [25] Ghahtarani et al. Press Start to Charge: Videogaming the Online Centralized Charging Scheduling Problem (2026). <https://arxiv.org/abs/2601.12543>
- [26] Orfanoudakis et al. A Graph Neural Network Enhanced Decision Transformer for Efficient Optimization in Dynamic Smart Charging Environments (2026). <https://doi.org/10.1016/j.egyai.2026.100679>
- [34] Schulman et al. Proximal Policy Optimization Algorithms (2017). <https://arxiv.org/abs/1707.06347>
- [38] Huang and Ontañón. A Closer Look at Invalid Action Masking in Policy Gradient Algorithms (2022). <https://arxiv.org/abs/2006.14171>
- [39] Ross, Gordon, Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (2011). <https://proceedings.mlr.press/v15/ross11a.html>

### Contribution line

Member D (Lara) developed the LP oracle and MPC controller, generated expert demonstrations, implemented and evaluated Masked PPO and BC (oracle), conducted AB4 and oracle-gap analyses, and ran post-C6 stress evaluations for her assigned methods. She contributed II-E, III-D, IV-D4 and VI-B4, and supplied the corresponding figures, tables and evidence for VI-C and VII. Extend the writing contribution after D8 is integrated.

### AI tools acknowledgement

ChatGPT assisted with conceptual guidance, technical review, literature organization and report drafting; Codex assisted with repository implementation, debugging, testing and evidence extraction. The team reviewed the implementation and checked experimental claims against the reported artifacts.

## EDITOR CHECKS BEFORE SUBMISSION

- Use ρ_t only for electricity price; priorities are φ_i,t. Masked PPO uses discrete meta-actions despite belonging to Member D.
- F2(D) and supplementary figure files merged in PR #33. F6 files are previously committed. Use vector PDFs when possible.
- AB4 and BC size/mask telemetry are validation only; no unapproved held-out AB3 results used in this handoff.
- C6 seed-bootstrap intervals quantify variation across training-seed means, not independent daily observations. Deterministic baselines are point estimates. Validation diagnostics and AB4 use descriptive means / SD where bootstrap bounds were not supplied.
- D7 writing handoff does not complete slides, narration, demo or D8. The teaching example is a synthetic test fixture, not a recorded learned-policy trajectory.
