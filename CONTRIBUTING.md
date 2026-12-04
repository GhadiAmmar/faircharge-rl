# Team workflow

## Branches and pull requests

- One branch per member: `a/env-value`, `b/data-pg`, `c/eval-ac`, `d/opt-safe`. Short-lived branches off your own
  branch are fine (for example `a/allocator`).
- `main` is protected for everyone, the repository owner included:
  - every change reaches `main` through a pull request;
  - a pull request needs at least one approving review from a teammate (GitHub never counts the author's own review);
  - the approval must come after the latest push, so pushing new commits asks for a fresh review;
  - no direct pushes, force pushes or branch deletion on `main`.
- Review pairs (Playbook 5.4): A reviews C and C reviews A; B reviews D and D reviews B. Reviewing teaches you the
  other member's code for Q&A.
- Merge at the syncs: 13:00 integration, 18:30/19:00 results, 23:15 merge and log.
- `main` must pass `pytest -q`. CI runs it on every pull request.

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
