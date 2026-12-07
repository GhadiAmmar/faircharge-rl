# C6 test run: how the code copy was made

The single test run (`test_run.json`, 7 Dec 2026) ran from an exported copy of commit 9a828844838b6efda86a67d56dc7de6f5a63599a, made with `git archive --format=tar 9a82884 <every tracked file except results/runs/*/tune*>` and unpacked into an empty folder, then `python scripts/run_test.py --jobs 4 --commit 9a828844838b6efda86a67d56dc7de6f5a63599a` (Python 3.13.18, torch 2.15.0 CPU, stable-baselines3 2.9.2, scikit-learn 1.9.1).
