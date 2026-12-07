# D6 validation-only decision timing

The single serial benchmark took **668.850 s (11 min 8.85 s)**. It used the
450 fixed `scenarios-v1` validation cases with calibrated `thin_q=0.516109375`.

| Method | Measured calls | Unit | Mean | Median | Sample SD | p95 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| LP Oracle | 450 | s/day | 0.014084 | 0.013606 | 0.004137 | 0.021067 |
| MPC | 43,200 | ms/step | 2.731408 | 2.474350 | 3.095208 | 8.490600 |
| BC, seeds 0–4 pooled | 216,000 | ms/step | 0.398219 | 0.206100 | 0.790249 | 1.129800 |
| Masked PPO, seeds 0–4 pooled | 216,000 | ms/step | 0.943249 | 0.607600 | 1.267838 | 3.423215 |

Each learned seed contributed 43,200 calls. The pooled SD is the sample SD
of decision times across the pooled calls. Per-seed statistics are in the
[full timing JSON](decision_timing.json).

| Method | Mean speedup over MPC | Median speedup | p95 speedup |
| --- | ---: | ---: | ---: |
| BC | 6.86× | 12.01× | 7.52× |
| Masked PPO | 2.90× | 4.07× | 2.48× |

Each speedup divides MPC's statistic by the corresponding pooled policy
statistic in ms/step. Oracle's timing unit is one daily LP solve.

## Hardware and timing boundaries

Windows build `26300`, x86-64 Intel Family 6 Model 183 Stepping 1, 24 logical
CPUs, CPU-only Python `3.11.9` and PyTorch `2.15.0+cpu`. PyTorch, its interop
pool and each reported OpenBLAS and OpenMP pool were capped at one thread.
HiGHS retained its solver-default setting. The benchmark did not establish
HiGHS's effective thread count.

Oracle timing covers LP construction and solve, with AFAP admission and price
lookup excluded. MPC timing includes the online LP and action mapping. BC
timing includes inference and action processing. Masked PPO timing also
includes live mask computation. Each timer excludes checkpoint loading,
environment resets, environment steps, scoring, and one warm-up case per
solver or policy. The wall time includes work outside the decision timers.
These latencies describe one CPU run on validation.

## Provenance

- `scenarios-v1` resolves to `0a7f33c7c6dbdea7f6f91d48768eda9b4bc70cb5`.
  Validation manifest SHA-256 is
  `7d074fa5668b3d9d23705ea52496077e920f2df3147d851d390692e6a32ee935`.
- The preflight verified 450 unique cases over 45 validation session days
  and 45 validation price days with no overlap with training. The loader
  used only training and validation row filters.
- The BC seeds matched D3 `a316faa`. The Masked PPO seeds matched D4
  `5572b1f`. Their model and config blobs matched approved main `b4688bc`.
  Checkpoint and config hashes were rechecked after the run.
- Timing JSON SHA-256 is
  `059d0ed4f70a1dfe6a03532ccdd662da202faa5747dbdded0ea10894adb7006a`
  for the original Windows file (CRLF) and
  `c39d2ef5b5d065d65377f1031af2330460a917b5229e6d8e9c739ef3cd97e73e`
  for the Git-stored file (LF).
