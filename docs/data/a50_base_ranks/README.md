# Transfer of BASE trajectory ranks to the A50 marginal

This is a post-hoc analysis proposed after inspecting three cells on the 2022 Berry Burn validation panel. Each day and hour, assign the sorted A50 + HIST MW values to the existing 50 BASE scenario rows in ascending native MW order. Exact native ties use independent random priorities per scenario and hour from PCG64 seeded with [20261203, date ordinal]. Three of 8,736 hours had a native tie. All native panels reconstructed exactly from their own order statistics. All A50 hourly order statistics, CRPS values, interval coverages and widths matched exactly after transfer.

| Hourly marginal | HIST ranks, 3h increment CRPS (MW) | BASE ranks, 3h increment CRPS (MW) |
|---|---:|---:|
| A50 | 5.92401 | 5.89344 |
| BASE | 6.02418 | 5.94207 |

The primary paired difference on A50 was −0.03057 MW (95% interval −0.05489 to −0.00669; lower on 192/364 days). On BASE it was −0.08210 MW. The difference of these effects was +0.05153 MW (0.03622 to 0.06773), indicating a smaller improvement on A50. Intervals resample 52 chronological seven-day blocks with replacement 10,000 times, seed 702, using shared draws for all daily contrasts. They describe this validation panel and fixed BASE run.

Relative to A50 + HIST, the new combination lowered mean ES, VS and daily energy CRPS but increased 1h increment CRPS. Its hourly CRPS was 6.21020 MW, with 83.60% pointwise coverage and 30.04353 MW mean width. Retain A50 + BASE ranks as a candidate for independent confirmation. The original BASE screen remains archived with advance=false.

## Replay

Run from the repository root using the original Berry artifacts and a fresh output directory:

```bash
OPENBLAS_NUM_THREADS=1 python -m diagnostics.a50_base_ranks outputs outputs/a50_base_ranks_replay
```

summary.json records the source and output fingerprints, four sets of metrics and paired intervals. daily.json retains all dates, scores and contrasts. The local scenarios.npz contains the resulting signed-MW paths in day, scenario and hour order. Only saved validation paths and validation targets enter the new comparison. The 2023 test panel stays sealed.
