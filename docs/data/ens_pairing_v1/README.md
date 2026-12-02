# Berry Burn validation trajectory pairing

Protocol commit 2489b56 fixed the primary endpoint, templates, tie rules and uncertainty analysis before scoring. The 364 validation dates in 2022 contributed equally. The 2023 test panel remains sealed.

| Template | 3h increment CRPS (MW) | 1h increment CRPS (MW) | ES | VS | Daily energy CRPS (MWh) |
|---|---:|---:|---:|---:|---:|
| IND | 6.17295 | 4.42386 | 38.51937 | 1374.49 | 109.44302 |
| HIST | 5.92401 | 3.50602 | 37.87661 | 1214.36 | 95.92742 |
| ENS | 5.98719 | 3.59151 | 38.05421 | 1261.93 | 98.57652 |

ENS minus HIST on 3h increment CRPS averaged +0.06318 MW (paired 7-day block bootstrap 95% interval +0.01989 to +0.10938). ENS scored lower on 163 of 364 days. Against IND, ENS averaged −0.18576 MW (−0.23802 to −0.13391) and scored lower on 254 days. All four auxiliary means rank HIST first, then ENS and IND. The empirical member proxy transfers a regression fitted to central weather onto individual member weather. These results support retaining the historical analogue comparator and closing this prototype. They do not identify the value of other member-to-power mappings.

The original A daily scores reproduced to absolute tolerance 1e-10. Moving from the original 64 values to the common 50 changed hourly CRPS from 6.198885 to 6.210204 MW, coverage from 85.22% to 83.60%, and width from 31.4452 to 30.0435 MW. Across the three templates the sorted marginal values, hourly CRPS, interval coverage and width agreed exactly at every one of the 8,736 validation hours.

## Replay and artifacts

Run from the repository root with the frozen local data and an unused output directory.

```bash
OPENBLAS_NUM_THREADS=1 python -m diagnostics.ens_pairing outputs/dynamical_ens_multiyear outputs/ens_pairing_replay
python -m unittest discover -s tests -p test_ens_pairing.py -v
```

The archived daily.json contains all group scores, marginal checks and paired differences. The summary.json gives split and output hashes, group means, bootstrap intervals and counts. The local neighbors.npz contains original A training-hour indices, their power values and the ordered dates used to resolve indices. The local templates.npz contains the member proxies, selected historical day indices and all three scenario panels in day, group, scenario, hour order.
