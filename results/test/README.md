# C6 test run: how the code copy was made

The single test run (`test_run.json`, 7 Dec 2026) ran from an exported copy of commit 9a828844838b6efda86a67d56dc7de6f5a63599a. The copy was made in the repo with that commit checked out (HEAD = 9a82884), leaving out the tuning runs:

```bash
git ls-tree -r --name-only 9a82884 | grep -vE '^results/runs/[^/]+/tune' > files.txt
git archive --format=tar -o head.tar 9a82884 $(cat files.txt)
mkdir repo && tar -xf head.tar -C repo && cd repo
PYTHONPATH=src python scripts/run_test.py --jobs 4 --commit 9a828844838b6efda86a67d56dc7de6f5a63599a
```

Environment (as recorded in `test_run.json`): Linux, Python 3.13.18, torch 2.15.0+cu132 (a CUDA build, run on CPU: no GPU was available), stable-baselines3 2.9.2, scikit-learn 1.9.1.
