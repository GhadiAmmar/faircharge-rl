# B7 – Member B (Clara): report sections

Plain-text submission for the merged report. Citations use Playbook Section 11 numbers. Every number comes from a committed file under `results/`, named in brackets. Abstract, I, IV-A and VII-B are the B8 shared sections and are not written here. Held-out AB3 scores are **provisional** until Raghad records an accepted status in `results/b6/ab3_held_out_authorization.json`; validation AB3 is the official ablation.

---

## II-C. Policy Gradient and Permutation Equivariance

On-policy policy-gradient methods optimise a parameterised policy π_θ directly. With the finite-horizon return G_t of (1), the gradient of the expected return can be estimated from trajectories sampled from the current policy. Proximal policy optimisation (PPO) [34] keeps each update close to the policy that collected the data. For a probability ratio r_t(θ) = π_θ(a_t|o_t) / π_{θ_old}(a_t|o_t) and an advantage estimate Â_t, the clipped surrogate is

    L^CLIP(θ) = E[ min( r_t(θ) Â_t, clip(r_t(θ), 1−ε, 1+ε) Â_t ) ]     (4)

with ε = 0.2 in our runs. Advantages use generalised advantage estimation with λ = 0.95. A small entropy bonus keeps the Gaussian policy from collapsing. Because the data are discarded after a few epochs, PPO does not need a replay buffer, but it needs many environment steps per update.

A flat network on the concatenated observation treats slot 1 and slot 16 as different inputs, so the same cars in a different order are a different state. A permutation-equivariant policy avoids that. As in Deep Sets [35], one shared network is applied to every car and the station-level outputs are symmetric functions of those embeddings. Reordering the slots then reorders the priorities and leaves the budget unchanged. Section IV-D2 writes this down for our 17-dimensional priority action, and AB3 tests it by training the same methods with arrival order instead of laxity order.

---

## III-B. Related Work: Policy Gradient and Per-Charger Agents

(Years: [10] 2026, [11] 2025, [12] 2024, [13] 2024, [14] 2024, [15] 2024.)

On-policy PPO has already been used for stations with a hard power limit. Bayram [10] allocates shared DC power modules with PPO and action masking, so infeasible allocations are never sampled; the learned policy resembles water-filling. Lin et al. [11] schedule charging under a station cap with an improved PPO, the same limited-capacity setting as ours. Li et al. [12] train PPO for fleet charging on scenarios drawn from real fleet and weather data, which is the precedent for scoring policies on fixed scenarios built from real sessions.

A second line gives each charger its own agent. Korkas et al. [13] distribute a multi-objective station controller across agents. Fan et al. [14] use one LSTM-MADDPG agent per charger with centralised training and decentralised execution. Shojaeighadikolaei et al. [15] compare centralised and decentralised training when chargers share a transformer. Those papers motivate a per-car score, but they train several policies. We keep one PPO update on the whole station and share one small network across cars [35], so the policy is equivariant to slot order without multi-agent training. We also report Jain’s index [40] between cars, which these PPO and per-charger papers do not use as the fairness metric.

---

## IV-D2. Policy-Gradient Agents: PPO and Per-car PPO

[configs/algos/ppo.yaml, percar_ppo.yaml; results/tables/ppo_tune.md, percar_ppo_tune.md]

Both agents use the priority action of Section IV-B: 16 slot priorities and one budget share in [0, 1], mapped to powers by the safe allocator. The policy is a diagonal Gaussian on that box. During training, actions are samples from the Gaussian and are clipped to the action bounds. At evaluation the policy is deterministic: the Gaussian mean is clipped to the same bounds. There is no sigmoid (or tanh) squashing of the action.

**PPO.** We use Stable-Baselines3 PPO [34] with an MLP of width 256-256. The chosen configuration, `tune_3`, uses 8 parallel environments, 256 steps each, minibatches of 128, 10 epochs, learning rate 3×10⁻⁴, clip 0.2, GAE λ = 0.95, entropy coefficient 0.005 and initial log-standard-deviation 0. Observations and rewards are normalised with VecNormalize, frozen at evaluation. [configs/algos/ppo.yaml]

**Per-car PPO.** The actor is a custom SB3 policy (`src/faircharge/rl/percar_policy.py`). A shared MLP of width H encodes each slot together with the global features into a local embedding h_j. Occupied embeddings are mean-pooled and concatenated with the global features to form a context vector c. Each priority head reads that car’s local embedding together with c. The budget head and the value head read only c. The same encoder and priority weights are used for every car, as in Deep Sets [35]. The chosen run uses H = 32, slot-wise observation normalisation, batch size 256 and entropy coefficient 0 (`tune_5`). [configs/algos/percar_ppo.yaml]

**Tuning and training.** Following the equal-budget rule (Section V), eight configurations were drawn before any tune run and each was trained for 100,000 steps with seed 0. PPO’s search covered learning rate {10⁻⁴, 3×10⁻⁴}, rollout length {256, 512}, batch {128, 256}, entropy {0, 0.005}, trunk 128-128 or 256-256, and log-std init {−0.5, 0} (draw seed 20261205). The winner was `tune_3`, validation return −23.73. [results/tables/ppo_tune.md] Per-car PPO was retuned under the shared encoder; `tune_5` won with validation return −22.17. [results/tables/percar_ppo_tune.md] Each method was then trained for 300,000 steps with five seeds, evaluated every 20,000 steps on the 450 validation scenarios, and the best checkpoint of each seed was frozen. AB3 retrains both methods with `sort_slots_by = arrival` (three seeds, 300,000 steps) instead of laxity order.

---

## VI-B2. Results: Policy-Gradient Methods

[results/tables/curves_B.csv, val_B.md, ab3.md, ab3_percar_ppo.md, test_B.md, main_test.csv, stress_B.md, ab3_test.md, ab3_test_percar_ppo.md; results/figures/F2_curves_B.png, B6_val_vs_test.png, B6_stress_deltas.png]

**Figure (F2, panel B): `results/figures/F2_curves_B.png`.**
Caption: Validation learning curves of PPO and Per-car PPO. Each point is the mean over five seeds, with a pointwise 95% bootstrap confidence interval (450 validation scenarios). The two tuned configurations also differ, so the gap is not evidence for weight sharing alone. Per-car PPO stays above flat PPO on return and far below it on unmet energy.

**Validation.** With the best checkpoint of each seed, PPO reaches −23.52 [−24.38, −22.75] with 6.27 kWh/day unmet and Jain 0.991. Per-car PPO reaches −22.20 [−22.23, −22.17] with 0.96 kWh/day unmet and Jain 0.999. The per-car interval over five seeds is much tighter than PPO’s. [results/tables/val_B.md]

**Test.** On the 460 C6 test scenarios across 46 days the order is the same. PPO scores −20.48 [−21.07, −19.89], unmet 4.51 kWh/day, rank 11 of 16 by mean point estimate of test return. Per-car PPO scores −19.40 [−19.41, −19.38], unmet 0.57 kWh/day, rank 1 of 16 by the same point estimate. Paired by test day, Per-car minus PPO has median return +1.09 (p ≈ 6×10⁻¹⁴) and median unmet −4.15 kWh/day. Against LLF, PPO is worse on return on 45 of 46 days (median return −1.07). Per-car’s median return gap versus LLF is about 0 (p ≈ 0.6). Raghad confirmed that Per-car seed 3’s published test file matches LLF while a validation-only dispatch check still showed different raw actions with matching applied powers; all five seeds stay in the mean. [results/tables/test_B.md]

**AB3 on validation (official).** Arrival order instead of laxity order hurts flat PPO more than Per-car PPO, which is the playbook hypothesis, but it is not free for the per-car policy either. For PPO, unmet energy changes by +2.31 kWh/day (AB3 − main; the seed-level CI includes 0) while the paired test over 450 scenarios is significant (p ≈ 4×10⁻⁹). Return changes by −0.72. For Per-car PPO the return change is −0.13 [−0.19, −0.05] and unmet +0.50 [+0.23, +0.82] (p ≈ 10⁻¹⁰). Sorting still helps both; the flat policy moves more. [results/tables/ab3.md, ab3_percar_ppo.md]

**AB3 on test (provisional).** The same checkpoints were scored after C6 because they were not in the freeze list. Until Raghad’s authorisation status is `approved`, `accepted` or `authorized`, these numbers are not official. On matched seeds {0, 1, 2} only, PPO’s return falls by 1.01 and unmet rises by 3.19 kWh/day; Per-car’s return falls by 0.10 and unmet rises by 0.40 kWh/day. Absolute columns use five main seeds and three AB3 seeds, so they need not subtract to the matched-seed delta. Usable Wilcoxon pairs are 460 for return, cost, unmet and Jain, 446 for minimum served and served-95%, and 439 for urgent served. [results/tables/ab3_test.md, ab3_test_percar_ppo.md]

**Stress.** On the same 460 scenarios, the 35 kW cap is the largest service loss: unmet rises by about 9.25 kWh/day for PPO and 5.45 for Per-car relative to each seed’s C6 baseline. Extra arrivals are next (+5.77 and +2.37 kWh/day). [results/tables/stress_B.md; results/figures/B6_stress_deltas.png]

---

## Hand-off items

### VII-A lesson (4 sentences)

On-policy PPO with a flat observation learns a usable priority policy, but it remains well behind LLF on unmet energy and its seeds disagree. Per-car PPO, which uses a shared per-car encoder and a different tuned configuration (batch size, entropy and normalisation), is first on the official test set by mean return and leaves about 0.6 kWh/day unmet. That comparison does not isolate weight sharing. Laxity sorting still helps, and it helps the flat policy more, which is what AB3 was meant to show. The per-car result is descriptive of this station and this reward; one seed’s published test outcomes match LLF even though the validation dispatch check did not show identical raw actions.

### T2 rows (Section V)

| Method | Action | Network | Steps | Seeds | Notes |
|---|---|---|---|---|---|
| PPO | priority Box[0,1]^17 | MLP 256-256 | 300,000 (tune 100,000) | 5 main; 8×100k tune; 3 AB3 | SB3 PPO [34]; tune_3; 8 envs × 256 steps; batch 128; 10 epochs; lr 3e-4; clip 0.2; GAE 0.95; ent 0.005; VecNormalize obs+reward |
| Per-car PPO | priority Box[0,1]^17 | shared encoder H=32 | 300,000 (tune 100,000) | 5 main; 8×100k tune; 3 AB3 | Custom SB3 policy [35]; tune_5; batch 256; ent 0; slot-wise VecNormalize |

### Table T1 rows (for Lara)

| Ref | Family | Objectives | Fairness metric | Urgency handling | Constraint handling | Data |
|---|---|---|---|---|---|---|
| [10] Bayram 2026 | PPO + action masking | DC module allocation; water-filling style | none stated | not the focus | mask forbids infeasible module use | DC charging station case |
| [11] Lin et al. 2025 | improved PPO | schedule under a station power limit | none stated | peak overload vs off-peak idle | capacity limit in the MDP | charging-station scheduling |
| [12] Li et al. 2024 | PPO | fleet charging with on-site renewables | none stated | operational constraints | constraints in the MDP | scenarios from real fleet and weather |
| [13] Korkas et al. 2024 | distributed multi-agent RL | profit, user preferences, grid needs | none stated (multi-objective) | user preferences | distributed agents | EV charging scheduling |
| [14] Fan et al. 2024 | LSTM-MADDPG, one agent per charger | charging satisfaction | none stated | per-charger dense reward | shared station, CTDE | station with PV |
| [15] Shojaeighadikolaei et al. 2024 | CTDE-DDPG vs decentralised | control of chargers on one transformer | none stated | not the focus | shared transformer capacity | EV charging network |

### Contribution line (Playbook 10.5)

Clara Attieh (Member B): built the data pipeline (ACN-Data sessions, prices, scenarios) and the replay tool; implemented and evaluated PPO and the shared per-car PPO; ran AB3; wrote the Abstract, I, II-C, III-B, IV-A, IV-D2, VI-B2 and VII-B.

### BibTeX keys for D (Section 11, family B)

`bayram2026ppo`, `lin2025ippo`, `li2024fleetppo`, `korkas2024distributed`, `fan2024maddpg`, `shojaei2024ctde`, `schulman2017ppo`, `zaheer2017deepsets`, `jain1984fairness`.

### AI tools

An AI assistant (Cursor / Grok) was used to draft text and check numbers against committed result files. The author checked the text and the numbers.

### References used (Playbook Section 11 numbers)

Literature: [10], [11], [12], [13], [14], [15]. Credits: [34] PPO, [35] Deep Sets, [40] Jain’s index.
