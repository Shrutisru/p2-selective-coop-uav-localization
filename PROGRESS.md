# Project Progress Log — Safe & Calibrated Selective Cooperative Multi-UAV Localization

Dataset: MILUV (`default_3_random_0`, holdout `[21.294, 81.593] s`, calibration `[1.194, 21.294] s`)

## Serial Steps

| Step | Commit | What was done | Key verified results | Status |
|---|---|---|---|---|
| 1 | `76fe94f` | Repo structure, MILUV audit, initial VO/fusion pipeline, Colab notebook | Baseline repo & Drive workflow established | Done |
| 2a | `fcc9f74` | Switched to StereoVO (`stereo_klt_pnp`, 5 cm baseline, 10 Hz keyframes) & initial fusion update | Clean holdout RMSE: `0.439 / 0.466 / 0.406 m` (inliers `236–251`); degraded `ifo003`: `2.180 m` (inliers `11.1`) | Done |
| 2b | pending push | Fixed `load_uwb_ranges` multi-robot merge (`1,983` inter-UAV msgs vs `1,317`), leak-free calibration (`uwb_sigma=0.3469 m`, `base_vo_sigma=0.0080 m`), PSD-safe congruence capping, Huber/NIS gating & decoupled directional updates | **All Clean:** Equal-Weight `0.319 m` vs Indep `0.438 m` (PR `0.97–1.11`). **Asymmetric:** Equal-Weight `1.512 m` (Neg. Transfer `+0.332/+0.575 m`) vs Exact Oracle-Sel `0.606 m` (`ifo003`: `2.180 -> 0.918 m`, `|delta_clean|=0.000000 m`) | Done |
| 2c | next | Smooth degraded `ifo003` trajectory (reduce `PathRatio` from `3.95`) + re-check invariance | TBD | Next |
| 3 | planned | Calibrated Reliability Model using instantaneous visual + UWB (`fpp`, `skew`, `std`) features with smooth gating | TBD | Planned |
| 4 | planned | Multi-sequence & multi-degradation MILUV benchmark + ablations | TBD | Planned |
| 5 | planned | Statistical tests, publication figures, manuscript drafting from logged metrics | TBD | Planned |

## Open Notes After Step 2b
- Cumulative-error gating (`4a: e > 0.5 m`) triggers false positives on clean agents (Scenario a Agg `0.608 m`, Neg. Transfer `YES`); Step 3 must use instantaneous health cues and smooth uncertainty weighting.
- Exact directional gating (`4b`) reduces `ifo003` RMSE to `0.918 m` with machine-precision isolation, but `ifo003 PathRatio = 3.95` needs damping/smoothing.
- `minEig >= 1.4e-03` across all runs (PSD maintained).
