# Team workflow

## Branches and pull requests

- **One branch per chunk of work (one task code = one branch = one pull request).** Never start a new task on a
  branch whose pull request is open or merged. The full list is under "Branch plan" below.
- Name: `<member>/<task-code>-<short-name>`, lower case, created from `main` (for example `a/a3-d3qn-tuning`).
  Work that is not in the plan (a bug fix, an optional ablation) gets its own branch the same way:
  `c/fix-evaluate-seed`, `a/ab2-no-lookahead`.
- `main` is protected for everyone, the repository owner included:
  - every change reaches `main` through a pull request;
  - a pull request needs at least one approving review from a teammate (GitHub never counts the author's own review);
  - the approval must come after the latest push, so pushing new commits asks for a fresh review;
  - no direct pushes, force pushes or branch deletion on `main`.
- Review pairs (Playbook 5.4): A reviews C and C reviews A; B reviews D and D reviews B. Reviewing teaches you the
  other member's code for Q&A.
- Merge at the syncs: 13:00 integration, 18:30/19:00 results, 23:15 merge and log.
- `main` must pass `pytest -q`. CI runs it on every pull request.

## Branch plan

Every task has its own branch. Cells with a pull request number are done or under review. What each task code
contains is in the playbook brief of its member (Sections 6-9).

| Member | Repo setup | Fri 15:00-19:00 | Fri 19:45-23:30 | Sat 09:15-13:00 | Sat 14:00-18:30 | Sat 19:30-23:30 | Sun 09:15-12:00 | Sun 13:30-17:30 | Sun 17:30-19:30 | Sun 19:30-21:30 | Sun 21:30-23:00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A (reviewer C) | M0 `a/no-ai-authors` #2 merged<br>M0 `a/branch-plan` | A1 `a/env-value` #1 merged | A2 `a/env-value` #3 merged | A3 `a/a3-d3qn-tuning` | A4 `a/a4-qrdqn` | A5 `a/a5-validation-ab1` | A6 `a/a6-test-analysis` | A7 `a/a7-report-slides` |  | A8 `a/a8-shared-readme` |  |
| B (reviewer D) |  | B1 `b/b1-data-pipeline` | B2 `b/b2-scenarios-ppo` | B3 `b/b3-ppo-tuning` | B4 `b/b4-percar-ppo` | B5 `b/b5-validation-ab3-replay` | B6 `b/b6-test-analysis` | B7 `b/b7-report-slides` |  | B8 `b/b8-shared-readme` |  |
| C (reviewer A) |  | C1 `c/c1-rules-evaluate` | C2 `c/c2-compare-stress-sac` | C3 `c/c3-sac-tuning` | C4 `c/c4-td3` | C5 `c/c5-validation-pareto` | C6 `c/c6-test-run` | C7 `c/c7-report-slides` |  | C8 `c/c8-shared-reproduce` |  |
| D (reviewer B) |  | D1 `d/d1-oracle-mpc` | D2 `d/d2-oracle-val-bc-data` | D3 `d/d3-bc` | D4 `d/d4-masked-ppo-ab4` | D5 `d/d5-validation-gap` | D6 `d/d6-test-gap` | D7 `d/d7-report-slides` |  | D8 `d/d8-shared-references` |  |
| Team (any reviewer) |  |  |  |  |  |  |  |  | T2 `team/t2-demo-video` |  | T3 `team/t3-submission` |

A1 and A2 share `a/env-value` because they were done before this rule. The old member branches `b/data-pg`,
`c/eval-ac` and `d/opt-safe` have no commits and are no longer used. If a task builds on one that is not merged yet
(B2 needs B1's cleaned data), run `git merge origin/b/b1-data-pipeline` on the new branch; its pull request then shows
both until the first one is merged.

### Working on a chunk

```bash
git fetch origin
git switch a/a3-d3qn-tuning          # your branch for this task
git merge --ff-only origin/main      # bring it up to date (the branch starts empty, so this is a fast-forward)
# ... work, commit with the task code: "A3: tuning table" ...
git push
```

Then open one pull request from that branch into `main`, ask your reviewer, and merge at the next sync. The next task
starts on its own branch, again from the latest `main`. Long runs launched in one task (for example A3's main seeds)
are committed in the task that evaluates them (A5).

`results/frozen_for_test.yaml` is edited by all four members in their x5 branches: only append your own lines, and run
`git merge origin/main` before opening the pull request.

## Commit messages

Start with the task code: `A1: allocator property test`, `B2: scenarios-v1`, `C6: test run`.

## Contracts

Section 3 of the playbook is fixed. Do not rename files, columns, functions, actions, observation indices or config
keys. If a change is truly needed, post it in the team chat first and change it in one pull request that everyone
reviews.

## Data and results

- Commit: cleaned sessions and prices, scenario files, configs, metrics, figures and best checkpoints
  (with their VecNormalize statistics).
- Never commit: `data/raw/`, API tokens, `.env`.
- Every run folder records the git commit hash in its `config.yaml`.
- Tune and select models on validation scenarios only. Only C loads `scenarios_test.json`, once, in task C6.
- All figures use `src/faircharge/eval/plot_style.py`.

## Tags (milestones)

`contracts-v2` (M0), `infra-v1` (M1), `scenarios-v1` and `env-real` (M2), `freeze-val` (M5), `test-run` (M6),
`submission` (M8).
