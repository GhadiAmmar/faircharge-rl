# FairCharge-RL

Urgency-, cost- and fairness-aware scheduling of a capacity-limited EV charging station with deep reinforcement learning.
COE550 Reinforcement Learning course project, LAU, Fall 2026.

Every 15 minutes an agent decides which cars charge first and how much power the station buys. The goals are to serve
urgent cars first, shift charging to cheap hours, and keep service fair, measured with Jain's index. Eight deep RL
methods from four families are compared on one environment, the same real-data scenarios and the same step budget,
against urgency rules, MPC and a perfect-foresight LP oracle.

The team plan lives in the **Team Playbook v2.1**. Its Section 3 is the team API: file names, columns, function
signatures, observation indices and config keys are fixed. Propose changes in the team chat before making them.

## Team and ownership

| Member | Shared piece | Methods (family) | Branches | Reviews |
|---|---|---|---|---|
| A | Environment, safe allocator, reward, training harness | D3QN, QR-DQN (value-based) | `a/<task>` | C |
| B | Data pipeline (ACN-Data, prices, scenarios), replay tool | PPO, shared per-car PPO (policy gradient) | `b/<task>` | D |
| C | Rule baselines, evaluation, statistics, single test run | SAC, TD3, preference-conditioned SAC (actor-critic) | `c/<task>` | A |
| D | Perfect-foresight LP oracle and MPC | Masked PPO, behaviour cloning (safe and imitation) | `d/<task>` | B |

One branch per task, for example `a/a3-d3qn-tuning`: see the branch plan in [CONTRIBUTING.md](CONTRIBUTING.md).

## Station at a glance

16 ports x 7 kW, station limit 50 kW, 15-minute steps (96 per day), one day per episode.
Reward `r = -w_c*cost - w_u*unmet - w_f*(1 - Jain)` with defaults `w_c=1, w_u=6, w_f=0.5`.
Actions: priority mode `Box[0,1]^17` (budget + 16 slot priorities) or meta mode `Discrete(17)` (pause, or 4 rules x 4 budgets).
A safe allocator turns every action into powers that never exceed 50 kW, 7 kW per port, or a car's remaining need.

## Repository layout

```
faircharge-rl/
├─ README.md  CONTRIBUTING.md  pyproject.toml  requirements.lock  .env.example  .gitignore
├─ .github/                 PR template, CI (pytest on every pull request)
├─ configs/                 station.yaml env.yaml (A) data.yaml (B) eval.yaml (C) opt.yaml (D)
│  └─ algos/                d3qn qrdqn (A) | ppo percar_ppo (B) | sac td3 pref_sac (C) | masked_ppo bc (D)
├─ data/
│  ├─ raw/                  ACN-Data downloads (B; gitignored)
│  ├─ sessions.parquet prices.parquet     cleaned data, schema in data/README.md (B; committed)
│  ├─ scenarios_{val,test}.json           fixed evaluation scenarios (B; tag scenarios-v1)
│  ├─ synth/                synthetic sessions and prices, same schema (B; Fri 16:00)
│  └─ expert/               oracle_train.npz for behaviour cloning (D)
├─ src/faircharge/
│  ├─ env/                  ev_env allocator obs reward fairness (A)
│  ├─ data/                 acn_download clean prices scenarios synth (B)
│  ├─ baselines/            rules (C) | lp_oracle mpc (D)
│  ├─ eval/                 evaluate metrics stats pareto stress plot_style (C)
│  ├─ rl/                   train callbacks registry common (A, shared harness)
│  │                        d3qn qrdqn (A) | ppo percar_policy (B) | sac td3 pref (C) | masked_ppo bc (D)
│  └─ utils/                seeding config io (A)
├─ app/replay.py            day-replay animation and Streamlit demo (B)
├─ scripts/                 run_test stress_test compare make_figures reproduce.sh (C) | check_data (B)
├─ tests/                   contracts allocator env fairness (A) | data (B) | eval (C) | lp (D) | one smoke test per algorithm
├─ results/                 runs/{algo}/{tag}/seed{s}/  val/  test/  tables/  figures/  frozen_for_test.yaml
├─ report/                  Overleaf mirror (all)
└─ slides/                  merged deck and demo video (all)
```

## Setup (Python 3.11)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, much smaller
pip install -e ".[rl,data,demo,dev]"
pip freeze > requirements.lock       # A, once at T0, then commit
cp .env.example .env                 # B only: ACN_API_TOKEN=...  Never commit .env
pytest -q
```

## Data (B)

Sessions are ACN-Data, Caltech site, weekdays, 1 Nov 2018–31 Dec 2019 (America/Los_Angeles): 11,278 cleaned sessions on 303 days (212 train, 45 validation, 46 test). Prices are the ENTSO-e Netherlands day-ahead curve shipped with EV2Gym, in €/kWh on the 15-minute grid, split on the same dates (47 test price days). Each held-out day is thinned ten times (`thin_q = 0.516109`) into the frozen lists `data/scenarios_val.json` (450) and `data/scenarios_test.json` (460), tag `scenarios-v1`. Counts, filters and the online-policy caveat are in [DATASET_NOTES.md](DATASET_NOTES.md). Columns are in [data/README.md](data/README.md). Arrival, stay and request distributions are in `results/figures/F7_data.png`.

Cleaned tables are already committed. Raw downloads stay in `data/raw/` (gitignored) and need `ACN_API_TOKEN` in `.env`, which is never committed. To rebuild the cleaned tables from a local cache:

```bash
python -m faircharge.data.acn_download   # cached months are skipped
python -m faircharge.data.clean
python -m faircharge.data.prices
python scripts/check_data.py
```

Do not run `python -m faircharge.data.scenarios` after `scenarios-v1`. That command rewrites the frozen scenario lists.

## Environment (A)

`EVChargeEnv` ([src/faircharge/env/ev_env.py](src/faircharge/env/ev_env.py)) is a Gymnasium environment for one
workplace station: 16 ports of 7 kW behind a 50 kW station limit, 96 steps of 15 minutes, one weekday per episode
(00:00–24:00). Constants are in `configs/station.yaml`; reward weights and switches in `configs/env.yaml`. The report's
Section IV-B gives the equations.

**Observation** (121 floats, [obs.py](src/faircharge/env/obs.py)). 16 slots sorted by laxity, most urgent first, with
7 features each: occupied, kWh left / 20, hours left / 12, laxity / 12 (clipped to [-1, 1]), served ratio, on-track
ratio, rate needed to finish / 7 kW. Then 9 global features: price now, mean price over the next 1 h and 4 h and the
minimum over the next 4 h (all divided by the mean training price), the rank of the current price in the day, sin and
cos of the time of day, occupancy, and last step's power / 50 kW. Pref-SAC appends the three reward weights
(`pref_cond: true`). Only the drivers' estimated departures are shown, never the real ones.

**Actions** (`action_mode`):

| Mode | Space | Used by |
|---|---|---|
| `meta` | `Discrete(17)`: 0 = pause; k = 1..16 = rule `(k-1)//4` in {LLF, EDF, least served, largest need} × budget `(k-1)%4` in {25, 50, 75, 100}% of 50 kW | D3QN, QR-DQN, Masked PPO |
| `priority` | `Box[0,1]^17`: budget share u (the station may draw u × 50 kW), then one priority per sorted slot | PPO, Per-car PPO, SAC, TD3, Pref-SAC, BC |
| `power` | `Box(16)`: kW per sorted slot, clipped to the port rate and the car's need, scaled down to 50 kW if the total is higher | MPC, LP oracle, AB4 |

**Safe allocator** ([allocator.py](src/faircharge/env/allocator.py)). Serves cars in priority order and gives each the
smaller of its need and the power that is left, so for every action the station draws at most the budget (≤ 50 kW),
no port gives more than 7 kW, and no car gets more than it still needs (`tests/test_allocator.py`).

**Transition.** Cars gain power × 0.25 h. Cars leave at their real departure and their unmet kWh is recorded; new
arrivals take a free port or are counted as blocked; the episode ends at midnight, when every car still present leaves.

**Reward** ([reward.py](src/faircharge/env/reward.py)):
`r = -w_c*cost/C_ref - w_u*unmet/20 - w_f*(1 - Jain) - overload_penalty*overload_kw/50`, where `C_ref` = the day's
mean price × 50 kW × 0.25 h, `unmet` = kWh missing for the cars leaving now, and `Jain` = Jain's index of the present
cars' on-track ratios. Defaults `w_c=1, w_u=6, w_f=0.5`; `overload_penalty` is 0 except in power mode for AB4. The
weight rule (charging a kWh must always beat leaving it unmet, even at the day's highest price) is checked against the
real prices with `python scripts/a8_analysis.py price-ratio`.

**Minimal use:**

```python
from faircharge.env.ev_env import EVChargeEnv
from faircharge.eval.methods import repo_config
from faircharge.utils import io

cfg = repo_config()                                    # configs/station.yaml + env.yaml + data.yaml
sessions, prices, source = io.load_data("auto")        # real data if present, else synthetic, else the fixture
env = EVChargeEnv(cfg, sessions, prices, split="train", action_mode="meta", seed=0)

obs, info = env.reset(seed=0)                          # one random training day
episode_return, terminated = 0.0, False
while not terminated:                                  # 96 steps of 15 min
    obs, reward, terminated, truncated, info = env.step(4)   # meta action 4 = LLF ranking, 100% budget
    episode_return += reward
print(obs.shape, round(episode_return, 2))
```

Checks: `pytest -q tests/test_env.py tests/test_allocator.py tests/test_fairness.py`; speed: `python -m faircharge.env.ev_env`.

## Train (A)

One harness trains every learning method:

```bash
python -m faircharge.rl.train --algo ALGO --tag TAG --seed S --config CONFIG --steps N \
    [--data auto|real|synth|fixture] [--eval-every 20000] [--set KEY=VALUE]
```

Every 20,000 steps it evaluates the policy deterministically on the 450 validation scenarios (with frozen observation
normalisation), appends `curves.csv` and keeps the best checkpoint. Everything goes to
`results/runs/{algo}/{tag}/seed{s}/`, including `config.yaml` with the exact command and `val_summary.json`.

**Quick check on a fresh clone** (20k-step D3QN; `smoke` runs are git-ignored):

```bash
python -m faircharge.rl.train --algo d3qn --tag smoke --seed 0 --config configs/algos/d3qn_tuned.yaml --steps 20000
```

**Main runs** (the commands recorded in each run's `config.yaml`; seeds 0–4 unless noted):

| Method | Arguments after `python -m faircharge.rl.train` |
|---|---|
| D3QN | `--algo d3qn --tag main --seed S --config configs/algos/d3qn_tuned.yaml --steps 300000` |
| QR-DQN | `--algo qrdqn --tag main --seed S --config configs/algos/qrdqn_tuned.yaml --steps 300000` |
| PPO | `--algo ppo --tag main --seed S --config configs/algos/ppo.yaml --steps 300000` |
| Per-car PPO | `--algo percar_ppo --tag main --seed S --config configs/algos/percar_ppo.yaml --steps 300000` |
| SAC | `--algo sac --tag main --seed S --config configs/algos/sac_tuned.yaml --steps 300000` |
| TD3 | `--algo td3 --tag main --seed S --config configs/algos/td3_tuned.yaml --steps 300000` |
| Pref-SAC (seeds 0–2) | `--algo pref_sac --tag pref --seed S --config configs/algos/pref_sac.yaml --steps 600000` |
| Masked PPO | `--algo masked_ppo --tag main --seed S --config configs/algos/masked_ppo_tuned.yaml --steps 300000` |
| BC (oracle) | `--algo bc --tag main --seed S --config configs/algos/tune/bc/tune_6.yaml --steps 0` (learns from `data/expert/oracle_train.npz`, no environment steps) |
| AB1, D3QN without fairness (seeds 0–2) | `--algo d3qn --tag ab1 --seed S --config configs/algos/d3qn_tuned.yaml --steps 300000 --set w_f=0.0` |

**Tuning** (8 configurations × 100,000 steps, seed 0, picked on validation return): `--tag tune_I --config
configs/algos/tune/ALGO/tune_I.yaml --steps 100000` for I = 0..7 and ALGO in d3qn, qrdqn, sac, td3, masked_ppo, bc;
PPO and Per-car PPO use `configs/algos/ppo_tune/` and `configs/algos/percar_ppo_tune/`.

Five seeds in a row:

```bash
for s in 0 1 2 3 4; do python -m faircharge.rl.train --algo d3qn --tag main --seed $s --config configs/algos/d3qn_tuned.yaml --steps 300000; done
```

```powershell
foreach ($s in 0..4) { python -m faircharge.rl.train --algo d3qn --tag main --seed $s --config configs/algos/d3qn_tuned.yaml --steps 300000 }
```

## Evaluate, test and reproduce (C)

**Reproduce (no training, no ACN token, never plays a test day).** From a fresh clone with the packages installed:

```bash
bash scripts/reproduce.sh --quick        # or, on Windows without bash:  python scripts\reproduce.py --quick
```

`--quick` runs in a few minutes (under 15 on a laptop) and checks four things, each PASS or FAIL:

1. **setup**: package versions; the committed data in `data/` loads as the real data.
2. **tests**: `pytest -q` (skip with `--skip-tests`).
3. **replay**: every frozen checkpoint in `results/frozen_for_test.yaml`, the five rules, MPC, the LP oracle and the
   pref-SAC weight grid play the first 30 validation scenarios (`scripts/run_test.py --val-dry-run 30`); every
   per-scenario number must equal the committed validation result (relative tolerance 1e-4). MPC and the oracle
   solve linear programs: with a SciPy older than 1.18 (for example 1.15.3) HiGHS may return another of
   several equally good solutions, so these pass if their scenario means are within 1% (shown as "near" in the
   report); with SciPy 1.18.1 they match exactly.
4. **tables**: `scripts/compare.py --split val` and `--split test` rebuild the main tables, paired tests and Pareto
   figures from a copy of the committed result files; `main_{val,test}.csv` and `paired_{val,test}.csv` must equal
   the committed ones.

Output goes to `reproduce_out/` (git-ignored; `results/` is never changed), with a summary in
`reproduce_out/reproduce_report.md`. `--out` must be a new or empty folder (or an earlier reproduce output). Without `--quick` the replay uses all 450 validation scenarios. Options:
`--n N`, `--jobs J`, `--out DIR`, `--tol T`.

**Evaluate.**

```bash
python scripts/compare.py --split val                     # main table, paired tests, Pareto figure from results/
python scripts/stress_test.py --split val --rules         # stress tests (add --owner A|B|C|D for frozen methods)
python scripts/pareto_grid.py                             # pref-SAC at the nine weights vs the oracle (validation)
python scripts/check_frozen.py                            # every frozen checkpoint loads and plays 2 val scenarios
```

The test scenarios were run exactly once, by C, with `scripts/run_test.py` (task C6, from commit 9a82884); see
`results/test/README.md` and `results/test/test_run.json`. `run_test.py` refuses a second test run.

## Demo (B)

```bash
streamlit run app/replay.py
python -m faircharge.demo.export_clip --source results/runs/ppo/main/seed3 --scenario 0 --out results/figures/replay_demo.mp4
```

## Credits

ACN-Data (Caltech) charging sessions; ENTSO-e day-ahead prices shipped with EV2Gym; Gymnasium; Stable-Baselines3 and
sb3-contrib; SciPy (HiGHS); scikit-learn. Full references are in the report.
