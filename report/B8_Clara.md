# B8 – Member B (Clara): shared sections

Plain-text submission for the merged report. Citations use Playbook Section 11 numbers. Every number comes from a committed file, named in brackets. These are the shared sections: Abstract, I, IV-A and VII-B. Own-method sections stay in `report/B7_Clara.md`. Slides, narration and the demo video are separate.

---

## Abstract

A workplace charger has more cars than power. We control a 16-port station with a 50 kW limit every 15 minutes, using real Caltech charging sessions and day-ahead electricity prices. The goals are to serve urgent cars, keep the energy bill down, and share service fairly, measured with Jain’s index. Eight deep RL methods from four families share one environment and the same scenarios. The common environment-step budget applies to the standard online RL runs; behaviour cloning fits on oracle labels with no training environment steps, and preference-conditioned SAC follows a separate protocol. They are compared with urgency rules, model-predictive control and a perfect-foresight linear program. On 460 held-out test scenarios, per-car PPO has the best mean return among the sixteen methods (−19.40), the same rounded value as least-laxity-first, and leaves 0.57 kWh unmet per day against 0.45 for that rule. D3QN and QR-DQN leave 7.91 and 12.57 kWh unmet per day. Behaviour cloning from the oracle leaves 40.15 kWh unmet per day, while the linear program itself leaves none. Learning comes closest to the best urgency rule when the policy scores each car, and it does not beat that rule on unmet energy. [results/tables/main_test.md]

---

## I. Introduction

A workplace charging station has more cars than the feeder can supply. If every car draws its full rate, the station limit is exceeded, so the operator must decide, every few minutes, who charges and how fast. Cars differ in how much energy they still need and how long they will stay, so some are urgent and some can wait. Prices change through the day, so waiting can save money. A scheduler that always favours the same kind of car is unfair to the others. Charging one car now uses power another car cannot have, and shifting a flexible car into a cheap hour works only if capacity is still free then. Arrivals and prices are uncertain. That sequential, coupled decision is the setting reinforcement learning is built for, and EV charging is one of the most studied RL applications in energy [1], [2]. The 2025 review [1] names two gaps this project fills: no reviewed study measures fairness with a formal index, and almost none uses a genuine multi-objective method rather than one weighted sum reported at a single point.

We encode three goals in one environment. Urgency is in the state, through each car’s laxity, and in the reward, through the unmet energy of cars that leave. Cost is in the state, through the current price and the day-ahead prices for the next four hours, and in the reward, through the energy cost of the step. Fairness is in the state, through each car’s served ratio and on-track ratio, and in the reward, through one minus Jain’s index of the on-track ratios of the cars present [40]. The default weights are w_c = 1, w_u = 6 and w_f = 0.5. [configs/env.yaml]

The research question is: which family of deep RL methods — value-based, on-policy policy gradient, off-policy actor-critic, or safe RL and learning from an optimum — best balances energy cost, unmet energy and fairness when scheduling a capacity-limited station, and how close does each come to model-predictive control and to a perfect-foresight optimum?

The contributions are:

1. A Gymnasium environment [28] for a capacity-limited station driven by real ACN-Data sessions [27] and day-ahead prices, with a rank-and-budget action and a safe allocator that makes every action feasible.
2. A controlled comparison of eight deep RL methods from the four families used in 2023–2026 work, on the same scenarios and metrics, against five rules, MPC and a perfect-foresight LP oracle, with seeds and confidence intervals. The common environment-step budget applies to the standard online RL runs; behaviour cloning uses no training environment steps, and preference-conditioned SAC follows a separate protocol.
3. Three designs that the reviewed EV-charging papers do not combine in this way: a value-based meta-scheduler over classic urgency rules, a permutation-equivariant per-car scoring policy, and an urgency action mask; plus a network cloned from the perfect-foresight optimum and a preference-conditioned policy that traces the cost–service–fairness front with one network.
4. Fairness measured with a formal index for every method, together with stress tests and ablations of the fairness term, the slot order and the safe allocator.

Section II gives the background for each family. Section III reviews the 2023–2026 literature. Section IV describes the data, the station, the decision process and the methods. Section V states the experimental protocol. Section VI reports the test comparison, the family results, the stress tests and the gap to the oracle. Section VII discusses what each family does well, then the limitations and the fairness ethics. Section VIII concludes.

---

## IV-A. Data and Station Model

[DATASET_NOTES.md; data/README.md; configs/data.yaml; configs/station.yaml; configs/env.yaml; results/tables/f7_data_summary.csv; results/tables/f7_price_ratio.csv; results/figures/F7_data.png]

**Sessions.** The sessions are ACN-Data [27], Caltech site, weekdays, 1 November 2018 to 31 December 2019, in America/Los_Angeles. Cleaning keeps 11,278 sessions on 303 days: 212 train days (8,218 sessions), 45 validation days (1,640) and 46 test days (1,420). The raw download had 12,802 Caltech sessions; 49 were shorter than 15 minutes, 1,475 fell on weekends, 513 departures were capped at midnight, and 1,759 requests were clipped to what 7 kW can deliver during the stay. Zero-energy sessions were none. The temporal cut does not shuffle days: train ends on 2019-08-23, validation is 2019-08-26 to 2019-10-25, and test is 2019-10-28 to 2019-12-31. [DATASET_NOTES.md]

The agent sees the user’s estimated departure and requested energy when the app recorded them, and the real disconnect time otherwise. The environment uses the real disconnect time only for the transition. Across all kept sessions, 84.8% have a user-entered request and 76.6% have an estimated departure that differs from the real one. [DATASET_NOTES.md]

**Figure F7: `results/figures/F7_data.png`.**
Caption: Arrival hour, stay length and requested energy for the train split (8,218 sessions) and the test split (1,420 sessions). Densities, so the different sample sizes can be compared. Bin edges cover every session: stay up to 22.5 h and requested energy up to 120 kWh. Both splits peak at 09:00. Mean arrival is 11.44 h on train and 11.41 h on test. Mean stay is 5.90 h (median 6.25 h) on train and 5.53 h (median 5.75 h) on test. Mean requested energy is 13.73 kWh on train and 13.72 kWh on test; the medians are 12.00 kWh and 9.00 kWh. [results/tables/f7_data_summary.csv]

**Prices.** Electricity prices are the ENTSO-e Netherlands day-ahead curve shipped with EV2Gym [3], converted to €/kWh and interpolated to 15 minutes inside each calendar day, with no look-ahead into the next day’s price across the split. Each episode pairs a session day with a price day from the same split. The price file has 212 train days, 45 validation days and 47 test days. On train, the mean over days of (that day’s maximum price / that day’s mean price) is 1.37, the median of those daily ratios is 1.34, and the largest daily ratio is 2.22. [results/tables/f7_price_ratio.csv; DATASET_NOTES.md]

**Scenarios.** A real Caltech day does not fit in 16 ports. Each episode keeps every session of one day with probability q = 0.516109, chosen on train so that the mean peak occupancy is about 14.02 of 16 ports (about 26.3 before thinning). Ten thinning seeds per held-out day give 450 validation scenarios and 460 test scenarios. The lists are frozen at `scenarios-v1`. [DATASET_NOTES.md; configs/data.yaml]

**Station.** The station has 16 ports at 7 kW each and a 50 kW feeder limit, so all ports drawing together would be 112 kW. A step is 15 minutes, and an episode is one day (96 steps). Delivered energy is power times the step length, capped at the car’s remaining request. Charging is linear, with efficiency 1. Observations use 20 kWh and 12 h as normalisers. The reward is r = −w_c·cost − w_u·unmet − w_f·(1 − Jain), with the weights above. Arrivals that find every port busy are counted as blocked and are not charged. [configs/station.yaml; configs/env.yaml]

---

## VII-B. Limitations and Ethics

**What the comparison does not support.** Validation scores use the best checkpoint of each seed, chosen on the same validation scenarios, so those scores are optimistic. The test numbers come from one run of the frozen checkpoints. [results/tables/test_B.md] The common 300,000-step, five-seed budget applies to the standard online RL experiments. Behaviour cloning fits on oracle labels and uses zero training environment steps. Preference-conditioned SAC was trained for 600,000 steps with three seeds, so it does not sit inside that equal-budget rule. [configs/algos/pref_sac.yaml; results/tables/main_test.md] The post-C6 AB3 scores on the test set stay provisional while `results/b6/ab3_held_out_authorization.json` has status `pending`. The published per-car PPO seed-3 test file matches LLF byte for byte; a validation-only dispatch check found different raw actions and matching applied powers, and all five seeds stay in the mean. [docs/b6-verification.md]

**Reward and physics.** The reported return is the summed environment reward. The LP oracle leaves 0 kWh unmet and scores Jain 1.000, and its return (−23.52) is still worse than LLF (−19.40) and per-car PPO (−19.40). A higher return is therefore not the same statement as “more energy served.” [results/tables/main_test.md] The oracle’s own objective uses the minimum served ratio because Jain’s index is not linear; every method is still scored with Jain’s index. Charging has no taper and efficiency 1, so delivered energy is power times Δt until the request is met. The allocator keeps the realised peak at or below 50 kW for every method in the test table; the failure mode in this study is under-serving, not an overload. [results/tables/main_test.md]

**Data.** The sessions are one workplace site over 14 months. Netherlands day-ahead prices are paired with California sessions, so the price path is not that site’s tariff. Thinning builds a 16-port station out of a busier garage. Estimated departures and requests can be edited after the car connects, and when the app has no estimate the real departure is used. Results describe this schema. They do not describe a policy that sees only what is known at the instant of arrival. [data/README.md; DATASET_NOTES.md]

**Fairness ethics.** Jain’s index here is a balance of on-track ratios among the cars present. It is not a measure of demographic parity, and the dataset has no protected-attribute labels to support that kind of audit. A cost-minimising policy can still delay urgent cars: on the test set, D3QN leaves 7.91 kWh/day unmet and serves 89.79% of urgent cars, against 0.45 kWh/day and 99.98% for LLF. [results/tables/main_test.md] The fairness term is one weight in a scalar reward, not a constraint. Cleaned tables are committed; raw ACN downloads and the API token are not. This comparison is a course benchmark on a thinned historical trace. It is not a deployment recommendation for the Caltech garage.

---

## Hand-off items

### Contribution line (Playbook 10.5)

Clara Attieh (Member B): built the data pipeline (ACN-Data sessions, prices, scenarios) and the replay tool; implemented and evaluated PPO and the shared per-car PPO; ran AB3; wrote the Abstract, I, II-C, III-B, IV-A, IV-D2, VI-B2 and VII-B.

### AI tools

An AI assistant (Cursor / Grok) was used to draft text and check numbers against committed files. The author checked the text and the numbers.

### References used (Playbook Section 11 numbers)

Literature: [1], [2], [3]. Credits: [27] ACN-Data, [28] Gymnasium, [40] Jain’s index.
