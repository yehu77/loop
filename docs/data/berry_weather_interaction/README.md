# Three-hour weather disagreement and recurrent denoising

The protocol was frozen at 9fbd6cc; the feature implementation, signed-MW trainer and native scoring were committed before the formal fits at af9e557. B and L denote BASE and LOOP; 0 and 1 switch the four E columns off and on after training-only standardization. The four interfaces have 210,753 parameters each. All scores use the models' own 50 signed-MW trajectories per condition.

**Decision.** Close this fixed two-round weather-disagreement experiment. All three interaction estimates point toward a smaller benefit for LOOP, and the paired interval spans zero. Neither architecture has a clear 3h improvement from adding the four daily excess-disagreement columns. With the enhanced inputs, LOOP has higher 3h and 1h increment CRPS than BASE and takes 1.56 times as long to sample. The hourly CRPS difference remains uncertain. These estimates concern Berry Burn in the repeatedly used 2022 development year. The 2023 targets remain sealed.

## Native trajectories on the 2022 development year

| Metric | B0 | B1 | L0 | L1 |
|---|---|---|---|---|
| 3h increment CRPS (MW) | 5.94216 | 5.94089 | 5.96314 | 5.96538 |
| 1h increment CRPS (MW) | 3.51343 | 3.51953 | 3.52960 | 3.53140 |
| Hourly CRPS (MW) | 6.32372 | 6.32121 | 6.32449 | 6.32426 |
| Energy score | 38.46139 | 38.45723 | 38.61873 | 38.60210 |
| Variogram score | 1209.79599 | 1208.94886 | 1228.03536 | 1227.40635 |
| Daily energy CRPS (MWh) | 97.56919 | 97.51749 | 97.11266 | 97.11703 |
| 90% point coverage (%) | 80.98672 | 80.98672 | 81.28053 | 80.86844 |
| 90% width (MW) | 28.26882 | 28.21399 | 28.66884 | 28.43439 |

Each value averages the 364 validation days and three separate training seeds. The paired intervals below use the same 52 seven-day blocks across contrasts.

| 3h contrast (MW) | 42 | 43 | 44 | Mean | 95% paired interval | Relative |
|---|---|---|---|---|---|---|
| Interaction J | +0.00655 | +0.00288 | +0.00109 | +0.00351 | [-0.00304, +0.01030] | +0.059% |
| L1 − B1 | +0.01980 | +0.04031 | +0.01338 | +0.02449 | [+0.00697, +0.04428] | +0.412% |
| L1 − L0 | -0.00282 | +0.00311 | +0.00642 | +0.00224 | [-0.00449, +0.00920] | +0.038% |
| B1 − B0 | -0.00936 | +0.00023 | +0.00533 | -0.00127 | [-0.01156, +0.00873] | -0.021% |

| Contrast | Secondary CRPS (MW) | Mean | 95% paired interval |
|---|---|---|---|
| L1 − B1 | 1h increment | +0.01187 | [+0.00511, +0.01935] |
| L1 − B1 | Hourly | +0.00305 | [-0.05607, +0.06968] |
| L1 − L0 | 1h increment | +0.00180 | [-0.00064, +0.00437] |
| L1 − L0 | Hourly | -0.00023 | [-0.02903, +0.02448] |

## Measured cost

| Cell | Parameters | Mean training (s) | Mean sampling, 364 days (s) | Training peak (MiB) | Sampling peak (MiB) |
|---|---|---|---|---|---|
| B0 | 210753 | 306.98 | 41.50 | 22.63 | 34.58 |
| B1 | 210753 | 299.01 | 41.28 | 22.63 | 34.45 |
| L0 | 210753 | 430.01 | 65.67 | 23.67 | 34.58 |
| L1 | 210753 | 420.98 | 64.43 | 23.67 | 34.45 |

Times are per fit on the RTX 2060, FP32, PyTorch 2.10.0+cu128. Peaks are measured PyTorch allocations. Each model generated 50 native trajectories per day using DDIM50. The per-run hashes, costs and full paired statistics are in [summary.json](summary.json), and [daily.json](daily.json) contains each seed’s daily scores and paired contrasts.

## Weather and engineering acceptance

Across four grid points, training-year E SD ranged from 0.1691 to 0.1916 m/s. Median E ranged from −0.0362 to −0.0318 m/s. All four columns varied, with no missing values. Inter-grid correlations were 0.742–0.941; correlations of E with its grid's reference SD were −0.288 to −0.224. Splitting the member IDs into two fixed balanced halves gave RMS differences of 0.164–0.179 m/s. These describe sampling sensitivity in this finite panel. The RMS residual from projecting each standardized E onto all common linear inputs was 0.888–0.907. The feature cache and annual rank matrices reproduced byte for byte.

The 2021-01-01 source trace reconstructed all 21 first-grid window SDs directly from member-indexed raw winds and explicit reference paths, including uniform fractional ranks for ties. The maximum error in the inversely scaled FP32 E cache was 2.57e-9 m/s. The raw and joint hashes, split, coordinates, scales, per-grid diagnostics and template/cache hashes are in audit.json. Tests cover a 6h reversal invisible to adjacent native increments, endpoint inclusion, rank invariance, ties, constant series, leave-one-out donors, unchanged weather with altered validation targets, zero-init identity, open/closed gradients and matched short resume across four cells. Replaying all 364 archived BASE-42 native days reproduced the 3h increment CRPS of 5.9420744075 MW.

All twelve fits reached 3,000 successful updates with zero skips. Weather precomputation took 8.57 CPU seconds and 8.58 seconds wall time. The serial queue from 14:50:10 to 16:17:43 UTC on 2026-12-08 took 87 min 33 s including final scoring. The interval from protocol commit to scored archive was about 91 min. A separate scoring process read the saved scenarios and endpoints again in 14.27 seconds wall time and reproduced both JSON result files byte for byte. The five new tests passed with CUDA available. The related regression suites reported 15 passes and one CUDA skip in their separate environment.

## Replay

Use the existing frozen weather archive. The first command builds a new cache, and the formal run command below illustrates B1-42. Keep seed, variant, input switch and cache fixed when resuming with `--resume`. All stochastic training streams are matched within each seed and the sampling noise generator always uses 2026. Each checkpoint binds the switch, feature/annual-template hashes, feature order and scaler, architecture, seed, split fingerprints and signed-MW scale.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m data_audit.dynamical.disagreement outputs/dynamical_ens_multiyear outputs/berry_weather_features
python -m diagnostics.berry_weather_scores outputs outputs/unused --anchor
python -m unittest discover -s tests -p test_weather_interaction.py
python -m diagnostics.berry_base outputs/dynamical_ens_multiyear outputs/berry_weather_interaction/B1_42 --variant base --seed 42 --feature-dir outputs/berry_weather_features --enhanced 1
python -m diagnostics.berry_weather_scores outputs outputs/berry_weather_results
```
