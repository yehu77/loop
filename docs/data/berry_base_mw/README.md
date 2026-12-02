# Berry Burn conditional diffusion baseline

The 2022 validation panel has 364 days and 8,736 signed hourly MW targets. BASE used the 29 central-condition features, seed 42, FP32 and a single 3,000-update run (zero skips). The frozen 2021 training mean and population SD were 14.778200 MW and 16.874417 MW. The endpoint checkpoint binds these to the training split. Sampling used its delayed EMA, with 2,000 averages after the initial copy. The new target mode denoises without clipping and inverts the training standardization. Historical capacity-mode checkpoints retain their original scaling and clipping.

| Group | 3h increment CRPS | Hourly CRPS | 90% coverage | 90% width | 1h increment CRPS | ES | VS | Daily energy CRPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A50 + HIST | 5.92401 | 6.21020 | 83.60% | 30.0435 | 3.50602 | 37.8766 | 1214.36 | 95.9274 |
| BASE native | 5.94207 | 6.31526 | 81.63% | 28.9142 | 3.52538 | 38.4814 | 1217.67 | 97.7882 |
| BASE + HIST | 6.02418 | 6.31526 | 81.63% | 28.9142 | 3.57016 | 38.4781 | 1241.95 | 96.9678 |

Power and increment CRPS and interval widths are in MW; daily energy CRPS is in MWh. Native minus A50 + HIST was +0.01806 MW on the primary endpoint (paired seven-day bootstrap 95% interval −0.05626 to +0.09221). Native minus BASE + HIST was −0.08210 MW (−0.10770 to −0.05758). BASE + HIST minus A50 + HIST was +0.10016 MW (+0.02426 to +0.17586). The sum of the latter two contrasts recovers the overall contrast. The native pairing improved three-hour increments given the learned marginals. Those marginals produced narrower intervals, lower coverage, and higher hourly CRPS. Neither advancement criterion passed. Archive this single-seed recipe and retain A50 + HIST. The 2023 holdout remains sealed.

The RTX 2060 training loop, including periodic checkpoint saves, took 288.11 seconds; DDIM generation of 18,200 trajectories took 42.55 seconds. Peak PyTorch CUDA allocations were 22.59 MiB and 32.71 MiB respectively. These allocator readings exclude driver memory. The historical pairing was applied to the saved native scenarios. All 8,736 sorted hourly samples matched exactly between the two BASE panels. The evaluation checked ordered daily identifiers, farm, UTC interval bounds, input fingerprints and the archived A50 + HIST scores.

## Replay

From the repository root, the training command requires CUDA and a fresh output directory. For scoring alone use the existing saved native panel. The local run directory contains endpoint.pt, updates.jsonl, native.npz, base_hist.npz and identities.json. The archived run.json records scale, split and artifact identities; daily.json and summary.json contain the paired results and uncertainty intervals.

```bash
python -m diagnostics.berry_base outputs/dynamical_ens_multiyear outputs/berry_base_mw_s42
python -m diagnostics.berry_base_compare outputs/dynamical_ens_multiyear outputs/berry_base_mw_s42 outputs/ens_pairing_v1
python -m unittest discover -s tests -p test_berry_base_mw.py
```
