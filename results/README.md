# Results

```
results/
├─ runs/{algo}/{tag}/seed{s}/   config.yaml (with git hash), curves.csv, best_model.(zip|pt), vecnormalize.pkl,
│                               val_summary.json, val_per_scenario.parquet, stdout.log
├─ val/                         validation summaries (*.json) per method
├─ test/                        test summaries and per-car logs from the single test run (C6, tag test-run)
├─ tables/                      T1-T6
├─ figures/                     F1-F8 (all drawn with eval/plot_style.py)
└─ frozen_for_test.yaml         every owner appends their frozen checkpoints by Sat 23:30
```

Tags: `tune_{i}` | `main` (w_c=1, w_u=6, w_f=0.5) | `ab1` | `ab3` | `ab4` | `pref` | `grid_wc{..}_wf{..}`.
Numbers in the report and slides come only from files committed here.
