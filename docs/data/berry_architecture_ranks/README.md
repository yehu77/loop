# Berry Burn architecture rank comparison

The protocol was committed at 1f42fd1, before training. BASE-42 reuses the checkpoint and native scenario hashes in d46b3f1. The remaining eight runs use the Berry trainer and the original v2 initialization, optimizer and delayed EMA. Within each seed the evaluation checks final training-noise RNG, sampler permutation, cursor and batch RNG across architectures. The CUDA sampling generator is initialized independently with seed 2026 for each full ordered panel. Timing covers the native diffusion pipeline on RTX 2060; the common A50 lookup and rank rearrangement are separate.

## Reproduction

Use the repository root, the frozen local output tree and an unused destination. Reproduce an individual new run, for example:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m diagnostics.berry_base outputs/dynamical_ens_multiyear outputs/berry_architecture_ranks/loop_43 --variant loop --seed 43
```

The full queue follows the order in protocol.md. For an interrupted run use the same command and append `--resume`. From the nine saved panels (including the original BASE-42 folder), the following commands reproduce both reports without training or sampling.

```bash
python -m diagnostics.berry_rank_screen outputs outputs/rank_screen_replay
python -m diagnostics.berry_rank_screen outputs outputs/rank_mismatch_replay --auxiliary
```

The daily ledger records scores and paired contrasts per seed and issue date. The summary records checkpoint and scenario hashes, parameter counts, runtime, peak allocated CUDA bytes, seed-specific means, date-block intervals, marginal checks and the promotion decision. The auxiliary date-mismatch ledger is archived separately.

## Validation outcome

| A50 rank source | 3h CRPS, seed 42 | Seed 43 | Seed 44 | Mean 3h | Mean 1h | Parameters | Mean training / sampling seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| HIST | 5.92401 | 5.92401 | 5.92401 | 5.92401 | 3.50602 | — | — |
| BASE | 5.89344 | 5.89133 | 5.89647 | 5.89375 | 3.52336 | 209409 | 289.87 / 42.36 |
| LOOP | 5.89690 | 5.88839 | 5.89176 | 5.89235 | 3.51583 | 209409 | 428.65 / 67.29 |
| UNTIED | 5.89252 | 5.90114 | 5.88785 | 5.89384 | 3.51522 | 367041 | 442.47 / 67.63 |

Increment CRPS is in MW. HIST is the same deterministic reference for every training seed. Timings include generation for the entire validation panel.

The primary LOOP minus BASE 3h difference is −0.00140 MW (−0.0237%; paired date-block 95% interval −0.00630 to +0.00330). Seed-specific differences are +0.00346, −0.00294 and −0.00471 MW. Two seeds favor LOOP, but the upper endpoint exceeds zero. The prespecified decision is advance=false. Relative to HIST the difference is −0.03167 MW (−0.05681 to −0.00655); ordinary BASE also has lower mean 3h scores than HIST in every seed. Against UNTIED the LOOP difference is −0.00149 MW (−0.00786 to +0.00476). LOOP uses fewer parameters than UNTIED and their measured sampling times are close. The evidence leaves their quality difference uncertain.

At 1h LOOP minus BASE is −0.00752 MW (−0.01151 to −0.00360); LOOP minus HIST is +0.00981 MW (−0.01038 to +0.03091). The shorter lead difference versus HIST remains uncertain. Each of the nine panels exactly preserved all 8,736 hourly marginal samples and their point scores. Hourly CRPS is 6.21020 MW, 90% coverage 83.60% and mean width 30.04353 MW in every group. All nine endpoints completed 3,000 updates without a skip. Stop expansion of the fixed two-round architecture under this recipe. The 2023 holdout remains sealed.
