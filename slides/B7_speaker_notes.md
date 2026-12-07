# B7 slides — speaker notes (Member B)

Playbook 10.3. Slides 2, 3, 9 and 10. About 110 spoken words per minute. Green series: PPO `#007A5A`, Per-car PPO `#5FCFA6` (`faircharge.eval.plot_style`). Animations reveal one idea at a time. Paste into the shared deck; do not renumber.

Word counts below are the spoken script only.

---

## Slide 2 — The problem (0:45, ~80 words)

**On slide**

1. Title: More cars than 50 kW
2. Three goals, revealed in order: finish before departure (urgency); keep the electricity bill down (cost); do not abandon one car (fairness, Jain [40])
3. One line: 16 ports, 7 kW each, 50 kW station, 15-minute steps

**Animation:** title → urgency → cost → fairness → station limits.

**Notes (say this)**

A public charger rarely has enough power for every car that is plugged in. Each driver wants to leave with the energy they asked for. The station wants a small electricity bill. And we do not want one car to leave almost empty while others are full. That is urgency, cost and fairness. The station we study has sixteen ports at seven kilowatts, but only fifty kilowatts in total, and the agent acts every fifteen minutes.

---

## Slide 3 — Real data and scenarios (0:45, ~90 words)

**On slide**

1. ACN Caltech sessions, weekdays, cleaned (UTC to America/Los_Angeles)
2. Prices: ENTSO-E day-ahead, euros per kilowatt-hour, 15-minute grid
3. Fixed scenarios: each held-out day × 10 thinning seeds, paired with a price day from the same split
4. Score set: 450 validation scenarios; 460 test scenarios across 46 days (one official test run)

**Animation:** sessions → prices → thinning picture → “450 / 460” counts.

**Notes (say this)**

The sessions are real Caltech charging visits, weekdays only, with short and empty sessions removed. Prices are European day-ahead prices on the same fifteen-minute grid. We do not score methods on a fresh random day. Every method sees the same fixed list: each held-out day is thinned ten times and paired with a price day from that split. That is four hundred and fifty validation scenarios, and four hundred and sixty test scenarios across forty-six days, opened once.

---

## Slide 9 — Policy-gradient methods (1:00 of the 2:00 block)

**On slide**

1. Both methods output 16 priorities plus one budget; the allocator turns that into safe powers
2. PPO [34]: one MLP on the whole observation (256-256). Order of slots is part of the input
3. Per-car PPO [35]: shared encoder (width 32). Each priority head sees that car’s embedding and the pooled context; the budget and value heads see only the pooled context. Same weights, so swapping two cars swaps their priorities and the budget stays put.
4. Same budget: 8 tune runs × 100k, then 5 seeds × 300k. Winners: PPO `tune_3` (validation return −23.73); Per-car `tune_5` (−22.17)

**Animation:** action box → flat PPO diagram → shared encoder diagram → budget line.

**Notes (say this)**

Both policies speak the same action: a priority for each port and one budget share. Training draws a Gaussian action and clips it to those bounds. Evaluation clips the mean. There is no sigmoid. A safe allocator turns that into powers that respect seven and fifty kilowatts. Flat PPO reads the whole observation with one network, so the order of the slots matters. Per-car PPO shares one encoder. Each priority uses that car’s embedding plus the pooled context, and the budget and the value use only the pooled context. Swap two cars and the priorities swap. The budget does not. We gave each method its own eight short tune runs and then five seeds of three hundred thousand steps. The chosen settings are not the same.

---

## Slide 10 — Results and AB3 (1:00)

**On slide**

1. Test, five seeds, mean point estimate [results/tables/test_B.md]
   - PPO: return −20.48, unmet 4.51 kWh/day, rank 11/16
   - Per-car PPO: return −19.40, unmet 0.57 kWh/day, rank 1/16
2. Paired test days: Per-car minus PPO, median return +1.09
3. AB3 (validation, official): arrival order instead of laxity hurts PPO more (unmet +2.31 kWh/day) than Per-car (unmet +0.50) [results/tables/ab3.md, ab3_percar_ppo.md]
4. Footnote, not spoken as a headline: held-out AB3 is provisional pending Raghad; 35 kW stress adds about 9.3 kWh/day unmet for PPO and 5.5 for Per-car

**Animation:** two result cards → paired arrow → AB3 bars (PPO drop larger) → footnote last.

**Figure to drop in:** `results/figures/F2_curves_B.png` — five-seed means with pointwise 95% bootstrap confidence intervals — and, if the slide is crowded, `results/figures/B6_val_vs_test.png`.

**On slide, under the curve:** “F2 panel B: mean over five seeds, pointwise 95% bootstrap CI.”

**Notes (say this)**

On the official test set, flat PPO ranks eleventh, with about four and a half kilowatt-hours a day left unmet. Per-car PPO ranks first by the mean return, at about minus nineteen point four, and leaves about six tenths of a kilowatt-hour unmet. Day by day it beats flat PPO by about one point of return. The learning curves are five-seed means with a pointwise ninety-five percent bootstrap interval. The two methods were also tuned separately, so this gap is not weight sharing by itself. The ablation asks whether slot order still matters. Training both methods with arrival order hurts flat PPO more: unmet energy rises by about two point three kilowatt-hours a day on validation, against about half a kilowatt-hour for the per-car policy. Sorting still matters for both.

---

## Demo narration (hook + PPO clip, for T2)

**Hook, 0:00–0:20 (~45 words).** It is eight in the morning. Fourteen cars are plugged in and the station has fifty kilowatts. If we simply charge whoever arrived first, someone who must leave soon waits. The rest of this clip shows who actually receives power.

**PPO clip, ~40 words.** This is Per-car PPO on the same day, against least-laxity-first. The bars are energy delivered versus requested. The shared per-car policy keeps almost every car on track. Flat PPO still leaves a few cars short when the station is full.
