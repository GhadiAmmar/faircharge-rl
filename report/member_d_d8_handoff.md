# FairCharge-RL — D8 report handoff (Member D)

Draft for IEEE integration. Evidence snapshot: `3a119d441534634709b38e8767ca4552b80a4a20`. Playbook reference IDs below are temporary, not final IEEE numbering. No new experiments.

## III. Related Work — introduction and positioning

We organize related work into value-based reinforcement learning, on-policy policy-gradient methods, off-policy continuous control, and constrained or imitation-based approaches. Recent studies address charging cost, service quality, grid constraints and uncertainty using different station models and evaluation protocols [1–26]. Table T1 positions these approaches by objective, fairness, urgency, feasibility and data. These distinctions matter because an improvement in electricity cost need not imply better individual service.

### Research gap

FairCharge-RL addresses the need for controlled comparisons across algorithm families using a common charging station, fixed real-data-derived scenarios, shared physical limits and comparable evaluation. The benchmark includes eight primary learned methods, rule-based scheduling, online MPC and a perfect-foresight LP reference, with explicit cost, unmet demand and individual service fairness metrics. The standard RL training budget is distinguished from BC's zero-environment-step supervised fitting and the additional three-seed Pref-SAC preference study. Action interfaces also differ across families. Prior studies already investigate fairness and comparative control; we therefore claim this specific combination of benchmark features, not universal priority or the absence of fairness in earlier work.

### T1 — literature positioning and reference merge map

The following working matrix is compiled from the four committed handoffs. Unverified cells must not be interpreted as evidence of absence. Keys marked † were supplied by Clara; other keys are proposed. The three additional C7 citations require final inclusion and numbering decisions.

| Ref. / BibTeX key | Family | Objectives | Fairness metric | Urgency handling | Constraint handling | Data |
|---|---|---|---|---|---|---|
| [1] Michailidis et al. (2025), `michailidis2025evrl` | Review | EV-charging RL methods, objectives and metrics | No systematic formal user-equity index in its surveyed set | Surveys service proxies | Surveys approaches | Published studies |
| [2] Zhao et al. (2024), `zhao2024systematic` | Systematic review | Scheduling, stakeholders and methods | No single metric | Varies by study | Varies by study | Published studies |
| [3] Orfanoudakis et al., EV2Gym (2025), `orfanoudakis2025ev2gym` | Simulator and benchmark | EV smart charging and V2G benchmarking | Scenario/objective dependent | Session models | Simulator device and network models | Configurable simulated scenarios |
| [4] Zhang et al. (2023), `zhang2023cooperative` | Double DQN, prioritized replay | Cooperative charging with PV. Exact cost term unverified | Unverified | Unverified | Unverified | Unverified |
| [5] Han et al. (2024), `han2024dqn` | DQN variants | Queue time and charger idle time | None stated | Queueing. Exact rule unverified | Unverified | Large-scale cases. Source unverified |
| [6] Zhang et al., CASA (2024), `zhang2024casa` | DQN | Operating cost, response time, service success | None stated | User service requirements | Limited station infrastructure | Simulation details unverified |
| [7] Azzouz and Fekih Hassen (2023), `azzouz2023decentralized` | Decentralized DQN | Waiting, cost and day-ahead slots | None stated | Unverified | Unverified | Real data per A7. Dataset identity unverified |
| [8] Kamrani et al. (2025), `kamrani2025fairdispatch` | Multi-agent Double DQN and dispatch optimization | Aggregator energy purchase and equitable dispatch | Jain in aggregator allocation. Verify scope of EV-level use | Real-time EV dispatch controller | DSO power-flow-based aggregator caps | Network and charging case studies. Verify dataset provenance |
| [9] Jiang et al. (2025 journal), `jiang2025profit` | Multi-agent Double Hypernetwork QMIX | Multi-station profit with storage, renewables and trading | None stated | Demand uncertainty. Deadline rule unverified | Exact enforcement unverified | Real-world data from two regions |
| [10] Bayram (2026), `bayram2026ppo` † | PPO with masking | Shared DC module allocation | None stated | Outside stated focus | Masks infeasible module uses | DC charging-station case |
| [11] Lin et al. (2025), `lin2025ippo` † | Improved PPO | Cost, load balance and charging demand | None stated | Stochastic charging behavior. Exact deadline rule unverified | Station operational limits in scheduling | Monte Carlo charging/user behavior |
| [12] Li et al. (2024), `li2024fleetppo` † | PPO | Fleet charging with on-site renewables | None stated | Fleet operational constraints | Constraints modeled in MDP | Real fleet and weather inputs per B7 |
| [13] Korkas et al. (2024), `korkas2024distributed` † | Distributed multi-agent RL | Profit, preferences and grid needs | None stated | User preferences | Distributed control. Feasibility mechanism unverified | EV scheduling case. Source unverified |
| [14] Fan et al. (2024 conference), `fan2024maddpg` † | LSTM-MADDPG, per-charger agents | Charging satisfaction and PV coordination | None stated | Per-charger dense reward | Shared station and centralized training. Hard enforcement unverified | Station with PV |
| [15] Shojaeighadikolaei et al. (2024), `shojaei2024ctde` † | CTDE-DDPG vs decentralized control | Coordinate chargers on a transformer | None stated | Outside stated focus | Shared transformer capacity. Enforcement details unverified | EV network case |
| [16] Ou et al. (2026), `ou2026emission` | SAC | Emissions, renewable curtailment and unmet energy | None stated | Unmet penalty | Reward penalties | EV2Gym workplace cases, EirGrid carbon intensity |
| [17] Zhao et al. (2026), `zhao2026forecast` | TD3 with GRU forecast | User cost, load fluctuation and peak growth | None stated | Required-energy term and connection window | Sigmoid, window mask and clipping | Community load and tariffs, simulated EV sessions |
| [18] Kemper et al. (2025), `kemper2025multiobjective` | Multi-objective neuroevolution, MODDPG and DDPG | Departure SoC, PV self-consumption and smoothing | Mean departure SoC. No formal equity index cited | Remaining time in state | Negative reward and termination on limit violation | ACN-fitted session model and German PV data |
| [19] Wang and Lin (2024), `wang2024beyondprofit` | Multi-objective DRL with LP safety layer | Profit and reputation through pricing and scheduling | None stated | Demand-before-deadline constraint | LP safety layer | Shenzhen prices and Davis arrival counts per C7 |
| [20] Fan et al. (2024), `fan2024safetyaware` | Constrained SAC | Charging operation under grid uncertainty | Unverified | Unverified | Learned Lagrange multipliers and voltage constraints | Simulated IEEE 33-bus system |
| [21] Qi et al. (2025), `qi2025buscharging` | Hierarchical PPO/MAPPO-Lagrangian | Bus operational cost and trip energy | Unverified | Scheduled bus trips | Battery and charger constraints with Lagrangian control | Real-world inputs. Dataset identity unverified |
| [22] Wu et al. (2023), `wu2023network` | Network-constrained RL | Predictive optimal power flow and aggregate EV control | Unverified | Uncertain future arrivals. Individual urgency unverified | Grid feasibility through constrained RL | IEEE standard test systems |
| [23] Zhang et al., DuMES (2025), `zhang2025dumes` | DRL with action correction | Safe EV charging | Unverified | Unverified | Dual safety modules for SoC and station power | Dataset identity unverified |
| [24] Li et al. (2025 issue), `li2025imitative` | DRL with optimizer-derived expert | V2G benefits and battery aging | Unverified | Unverified | Optimization-derived expert. Hard enforcement unverified | UK demonstration microgrid per D7 |
| [25] Ghahtarani et al. (2026), `ghahtarani2026pressstart` | Imitation and DAgger | Online centralized charge scheduling | Unverified | Departure deadlines | Capacity and energy feasibility | Varied arrivals and Greater Montréal cost case |
| [26] Orfanoudakis et al. (2026), `orfanoudakis2026decisiontransformer` | Offline GNN decision transformer | Efficient charging with changing network topology | Unverified | Unverified | Task-specific enforcement unverified | EV2Gym trajectories informed by real-world distributions |

For the merge, prefer the journal year **2025** for [9] and the **2024 conference** or **2025 preprint** for [14], with a single entry for each work. Useful identifiers verified here include [2] `10.1016/j.tre.2024.103698`, [3] `10.1109/TITS.2024.3510945`, [8] `10.1016/j.mlwa.2025.100620`, [9] `10.1016/j.segan.2025.102009`, [11] `10.1016/j.energy.2025.137422` and [22] `10.1109/SmartGridComm57358.2023.10333926`. The remaining IEEE records are listed in Playbook §11.4, with additional DOI and arXiv identifiers in A7 and D7. [Zhao review](https://www.sciencedirect.com/science/article/pii/S1366554524002898) · [EV2Gym record](https://repository.tudelft.nl/record/uuid:0019ee92-e131-45a9-99f6-a06fb604045a) · [Jiang journal metadata](https://arxiv.org/abs/2601.12028) · [Lin publisher record](https://www.sciencedirect.com/science/article/pii/S0360544225030646) · [Fan preprint](https://arxiv.org/abs/2505.18750) · [Wu institutional record](https://escholarship.org/uc/item/0ns573r0)

**C7 additions pending inclusion and final numbering.** These are committed draft citations outside the Playbook’s 26. [C7 draft, lines 24–26 and 101–103](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/report/drafts/C_sections_draft.md#L18-L26)

| Draft ref. / proposed key | Family and objectives | Fairness / urgency | Constraints and data |
|---|---|---|---|
| [N1] Chen et al. (2025), `chen2025auglagrangian` | Augmented-Lagrangian SAC for charging costs, demand response and SoC | No formal index stated. Exact deadline handling unverified | Constrained MDP. Real electricity prices reported. Verify exact objective and inputs. [DOI](https://doi.org/10.1016/j.apenergy.2024.124706) |
| [N2] Haghighi et al. (2025), `haghighi2025secondlife` | DRL for second-life storage, costs and peak grid load | No formal index stated. Vehicle arrivals/departures are uncertain inputs. Explicit urgency policy unverified | Storage planning and operation. Verify hard constraints and the one-year dataset source. [Preprint](https://arxiv.org/abs/2502.03412) |
| [N3] Ambadkar et al. (2026), `ambadkar2026d3po` | Preference-conditioned PPO-based MORL for Pareto-front coverage | EV fairness and urgency inapplicable to the described general benchmarks | Standard multi-objective benchmarks. Verify exact suite and final publication status. [Preprint](https://arxiv.org/abs/2602.07764) |

**Separate method, data and software credits.** The Playbook map is [27] ACN-Data, `lee2019acndata`; [28] Gymnasium, `towers2024gymnasium`; [29] Stable-Baselines3, `raffin2021sb3`; [30] DQN, `mnih2015dqn`; [31] Double DQN, `vanhasselt2016double`; [32] Dueling DQN, `wang2016dueling`; [33] QR-DQN, `dabney2018qrdqn`; [34] PPO, `schulman2017ppo` †; [35] Deep Sets, `zaheer2017deepsets` †; [36] SAC, `haarnoja2018sac`; [37] TD3, `fujimoto2018td3`; [38] invalid-action masking, `huang2022masking`; [39] DAgger, `ross2011dagger`; [40] Jain’s index, `jain1984fairness` †. Also credit the used EV2Gym-derived price source, SB3-Contrib, SciPy/HiGHS, scikit-learn, PyTorch and each member’s declared AI assistance. Credit usage according to the actual work. (Team Playbook v2.1)

## IV-C2. Optimization-based baselines

The LP Oracle and MPC provide optimization-based references with different information availability. Let $T=96$, $\Delta t=0.25$ h, $\bar P=50$ kW and $\bar r=7$ kW. For each admitted vehicle with positive demand $E_j$, define $W_j=\{t_j^a,\ldots,\min(t_j^d,T)-1\}$ and delivered energy $e_j=\Delta t\sum_{t\in W_j}p_{jt}$. The slack $u_j$ represents unmet demand, and $z$ bounds the minimum served fraction. The LP minimizes

$$
\frac{w_c}{C_{\rm ref}}\sum_t\rho_t\Delta t\sum_jp_{jt}+\frac{w_u}{E_{\rm norm}}\sum_j u_j-w_fTz
$$

subject to

$$
\begin{aligned}
0\le p_{jt}\le\bar r &\quad(t\in W_j),\\
p_{jt}=0 &\quad(t\notin W_j),\\
\sum_jp_{jt}\le\bar P &\quad\forall t,\\
e_j\le E_j,\quad e_j+u_j\ge E_j,\quad u_j\ge0,\\
0\le z\le1,\quad z\le e_j/E_j &\quad\forall j.
\end{aligned}
$$

Here $C_{\rm ref}=\bar\rho\bar P\Delta t$ uses the full-day mean price, $E_{\rm norm}=20$ kWh, and the default weights are $(1,6,0.5)$. The Oracle uses true arrivals and departures, known prices and the admitted set identified by AFAP; it does not optimize admission. SciPy linprog with HiGHS solves the sparse LP. Zero-demand vehicles are excluded from inverse-demand constraints and receive zero power. The resulting schedule is replayed directly in power mode using the current sorted slots. When $w_f=0$, the raw optimization variable $z$ is not identified by the objective; measured minimum served fraction is reported instead.

MPC solves the same formulation at each step for currently connected vehicles with remaining demand above $10^{-9}$ kWh. It substitutes remaining demand for $E_j$ and uses the window $W_j=\{t,\ldots,\min(T,\max(t+1,\hat t_j^d))-1\}$. It retains the original fairness multiplier $T=96$, uses known daily prices and applies only the first power column before replanning. It neither anticipates future arrivals nor uses true future departures. The horizon extends through the remaining day, not four hours. Official evaluation uses direct power mode without an urgency shield; an unsuccessful solve raises an error.

The LP fairness proxy concerns terminal minimum service, whereas the shared reward penalizes per-step Jain inequality of on-track ratios. Consequently, the Oracle is a perfect-foresight reference for its LP objective, not an upper bound on shared return.

Sources: `src/faircharge/baselines/lp_oracle.py`, `src/faircharge/baselines/mpc.py`, `src/faircharge/env/reward.py`, `scripts/run_test.py`, `docs/d5-verification.md`.

## VI-D. Oracle gaps and computational cost

The held-out comparison pairs each method with the LP Oracle on the same 460 scenarios. Across 50 default-weight runs, this yields 23,000 pairs. Cost and unmet gaps are method minus Oracle; Jain shortfall is Oracle minus method. Learned intervals are 95% percentile bootstrap intervals over seed means (10,000 draws, RNG seed 0); Pref-SAC uses three seeds and other learned methods five. Deterministic rows are point estimates without seed-based intervals.

Masked PPO and Per-car PPO approach the Oracle's service quality, with unmet gaps of 0.6562 [0.4976, 0.8571] and 0.5678 [0.4831, 0.6524] kWh/day, respectively. LLF leaves only 0.4533 kWh/day unmet relative to the Oracle. MPC and BC reduce cost by €0.7836 and €1.6299/day, respectively, but leave 19.0579 and 40.1466 kWh/day additional unmet demand. These savings therefore do not establish superior service. MPC can defer charging before estimated departures; the available evidence does not isolate the effects of deadline error, unexpected arrivals and postponement.

The Oracle's lower shared return is consistent with its different fairness objective. In the validation reward decomposition, the Oracle's intermediate fairness contribution was −6.634 versus SAC's −0.453, despite nearly complete Oracle service. Terminal Jain and shared return must therefore be interpreted separately.

### T6 — paired held-out gaps

| Method | Cost gap, €/day | Unmet gap, kWh/day | Jain shortfall |
|---|---:|---:|---:|
| AFAP | +0.2448 | +1.3332 | 0.004349 |
| BC (oracle) | −1.6299 [−2.0667, −1.1855] | +40.1466 [30.4544, 49.6975] | 0.215218 [0.167548, 0.262591] |
| D3QN | −0.0469 [−0.0668, −0.0251] | +7.9129 [7.3741, 8.4379] | 0.010379 [0.010131, 0.010694] |
| EDF | +0.2567 | +1.1959 | 0.000674 |
| LLF | +0.2850 | +0.4533 | 0.001054 |
| Masked PPO | +0.2756 [0.2659, 0.2832] | +0.6562 [0.4976, 0.8571] | 0.001405 [0.001100, 0.001855] |
| MPC | −0.7836 | +19.0579 | 0.069677 |
| LP Oracle | 0 | 0 | 0 |
| Per-car PPO | +0.2808 [0.2779, 0.2837] | +0.5678 [0.4831, 0.6524] | 0.000850 [0.000631, 0.001074] |
| PPO | +0.1009 [−0.0150, 0.2037] | +4.5123 [2.2386, 6.9940] | 0.007112 [0.003513, 0.011007] |
| Pref-SAC | +0.2264 [0.2213, 0.2334] | +1.8089 [1.6489, 1.9057] | 0.002383 [0.002089, 0.002571] |
| Price-aware LLF | +0.2522 | +0.9667 | 0.004844 |
| QR-DQN | −0.2428 [−0.3075, −0.1918] | +12.5683 [11.3916, 14.1031] | 0.018106 [0.015951, 0.020321] |
| Round-robin | +0.2556 | +1.1967 | 0.000642 |
| SAC | +0.1825 [0.1632, 0.2062] | +2.7054 [2.1977, 3.0925] | 0.003586 [0.002433, 0.004639] |
| TD3 | +0.1629 [0.1247, 0.1992] | +3.1992 [2.4569, 4.0332] | 0.004552 [0.002911, 0.006977] |

**T6 source files:** `results/d6/d6_oracle_gap.{md,csv,png}`, `d6_oracle_gap_per_seed.csv`, `d6_oracle_gap_per_scenario.parquet`, and `d6_oracle_gap_provenance.json`. [Merged D6 artifact directory](https://github.com/GhadiAmmar/faircharge-rl/tree/3a119d4/results/d6)

**Validation-only CPU timing**, on the fixed 450 `scenarios-v1` cases. BC and Masked PPO pool five seeds with 43,200 calls each.

| Method | Calls | Unit | Mean | Median | Sample SD | p95 |
|---|---:|---|---:|---:|---:|---:|
| LP Oracle | 450 | s/day | 0.014084 | 0.013606 | 0.004137 | 0.021067 |
| MPC | 43,200 | ms/step | 2.731408 | 2.474350 | 3.095208 | 8.490600 |
| BC | 216,000 | ms/step | 0.398219 | 0.206100 | 0.790249 | 1.129800 |
| Masked PPO | 216,000 | ms/step | 0.943249 | 0.607600 | 1.267838 | 3.423215 |

BC was **6.86×** faster than MPC by mean step latency and Masked PPO **2.90×**. Oracle timing is daily LP construction and solve, excluding admission and price lookup. MPC includes the LP and action mapping, BC includes inference and action processing, and Masked PPO includes live masking. Checkpoint load, warm-up, environment steps and scoring were excluded from decision timers. Total wall-clock was **668.850 s** on Windows with 24 logical CPUs. Reported PyTorch/OpenBLAS/OpenMP pools were limited to one thread. HiGHS retained its default setting, and its effective thread count was not established. [Timing summary](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/results/val/d6/decision_timing_summary.md) · [Timing JSON](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/results/val/d6/decision_timing.json)

Timing is validation-only, not held-out performance. BC and Masked PPO achieved mean decision latencies of 0.398 and 0.943 ms/step versus MPC's 2.731 ms/step, corresponding to 6.86× and 2.90× speedups on the measured machine. The Oracle's 0.014084 s/day solve is a different unit and workload. Faster decisions do not imply better service, as BC demonstrates. Figure: `results/d6/d6_oracle_gap.png`. Caption: Signed paired cost and unmet-energy gaps and terminal Jain shortfalls relative to the perfect-foresight LP reference on the fixed held-out scenarios; negative cost gaps may accompany undercharging.

## VIII. Conclusion

We compared four families of learned EV charging controllers with rule-based and optimization references under a common station model. On 460 held-out scenarios across 46 days, Per-car PPO achieved the highest mean shared return (−19.40, rounded), but its paired daily difference from LLF was not statistically significant (p approximately 0.6). LLF left less unmet energy than every learned method (0.45 kWh/day), while Masked PPO approached its service and return. The LP Oracle served essentially all admitted demand at €9.69/day with terminal Jain 1.000, illustrating why return alone cannot determine service quality. MPC and BC spent less but left 19.06 and 40.15 kWh/day unmet, respectively. The separate three-seed Pref-SAC preference study showed that increasing fairness weight from 0 to 2 at cost weight 2 improved minimum served fraction from 0.643 to 0.806 and reduced unmet demand from 10.29 to 4.63 kWh/day. All 85 C6 jobs completed without station-cap violations. Post-C6 capacity stress was particularly challenging for BC and Masked PPO. Future work should investigate robust departure prediction, improved imitation under distribution shift, and evaluation across additional stations and perturbations. The findings support LLF as a strong practical reference and structured learning as a promising alternative, rather than a universal replacement for scheduling rules.

Sources: `results/tables/main_test.md`, `results/tables/test_B.md`, `results/tables/pareto_grid_test.md`, `results/test/test_run.json`, `docs/d6-stage2-verification.md`. Pref-SAC preference protocol: three seeds, 600k steps. Provisional held-out AB3 excluded; AB4 and timing are validation-only.

## VII-A lessons and individual contributions — assembly drafts

**A · Ghadi.** D3QN learned within the step budget and its rule-and-budget choices were interpretable. It still left 7.2 kWh more unmet than LLF on the median test day while saving €0.31/day. In AB1, removing the fairness term increased unmet demand by 3.49 kWh/day for €0.19/day in savings. QR-DQN’s quantiles ranked days well but were too narrow for a reliable risk measure, and capacity stresses were hardest for both methods.  
**Contribution:** Built the environment, allocator, reward and training harness, implemented and evaluated D3QN and QR-DQN, ran AB1, rule-choice and quantile analyses, compiled stress results and supplied the corresponding methods and report sections. [A7 lesson and contribution](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/report/A7_Ghadi.md#L120-L163)

**B · Clara.** Flat PPO learned a usable priority policy, with substantial seed variation and more unmet demand than LLF. Per-car PPO ranked first by test mean return and left about 0.6 kWh/day unmet, with separately tuned settings as well as a shared encoder. The validation AB3 point estimates showed a larger degradation for flat PPO under arrival order. The result is specific to this station and reward, and one Per-car seed’s published test outcomes match LLF despite different raw actions on validation.  
**Contribution:** Prepared the cleaned sessions, prices and fixed scenarios, implemented PPO and Per-car PPO, ran AB3, built the replay tool and wrote II-C, III-B, IV-D2 and VI-B2. The merged B7 lesson currently has five sentences, so the paraphrase above folds the weight-sharing caveat into sentence two. [B7 lesson and contribution](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/report/B7_Clara.md#L62-L92)

**C · Raghad.** SAC reused experience through the continuous priority interface and reached a good policy within about 100k steps. In the tuning runs, SAC’s observed validation range was narrower than TD3’s. Both methods saved some electricity cost while serving fewer urgent cars than LLF, which is consistent with the delay seen in the analysis. Pref-SAC provided one policy across preferences and had the best test return in the off-policy family under its separate budget.  
**Contribution:** Built the rule baselines, evaluator, statistics and test pipeline, implemented and evaluated SAC, TD3 and Pref-SAC, ran C6 and stress work, and supplied II-D, III-C, IV-D3 and VI-B3 in the committed draft. Confirm the separately listed IV-C1, V and VI-A before using C’s full contribution line. [C7 lesson and contribution](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/report/drafts/C_sections_draft.md#L64-L108)

**D · Lara.** Physical feasibility and satisfactory service are separate requirements. Masked PPO approached LLF on held-out cases, while fast BC inference still accompanied substantial unmet demand. More expert fitting data improved validation return in the one-seed BC study. The Oracle’s almost complete service despite lower shared return than Masked PPO shows why cost, unmet energy and fairness belong alongside return.  
**Contribution:** Developed LP Oracle and MPC, generated expert demonstrations, implemented and evaluated Masked PPO and BC, ran AB4, Oracle-gap and assigned post-C6 stress analyses, and supplied II-E, III-D, IV-D4, VI-B4 and evidence for VI-C and VII. Add D8 writing credit when the shared sections are integrated. [D7 lesson](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/report/member_d_d7_handoff.md#L37-L41) · [D7 contribution and AI acknowledgement](https://github.com/GhadiAmmar/faircharge-rl/blob/3a119d4/report/member_d_d7_handoff.md#L109-L115)

## Reference audit and remaining integration checks

- Merge the actual bibliography from all four handoffs and Playbook §11.4; the key map above is not a complete BibTeX database.
- Verify both directions of citation coverage against the assembled IEEE manuscript, deduplicate publication versions, and reconcile final numbering. Keep 2023–2026 research separate from foundational, data and software credits; confirm at least ten 2024–2026 papers.
- Verify uncertain T1 cells, especially [8]'s fairness population, and decide inclusion of N1–N3. No universal novelty claim.
- Confirm teammate contribution wording and final B8/C section ownership. D8 writing credit is conditional on integration.
- Preserve validation/held-out/stress distinctions and pending AB3 authorization.

**Status:** D8 text and table handoff prepared. Final bibliography and bidirectional citation audit remain pending because the assembled manuscript and shared bibliography were unavailable in the evidence snapshot. Literature fields marked unverified remain unresolved. No independent external literature verification or new experiment was performed for this handoff.
