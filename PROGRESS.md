# Project Progress Log — Safe & Calibrated Selective Cooperative Multi-UAV Localization

Dataset: MILUV 3-UAV sequences (default_3_random_0, default_3_random_0b, cirObstacles_3_random_0)

## Serial Steps

| Step | Commit | What was done | Key verified results | Status |
|---|---|---|---|---|
| 1 | `76fe94f` | Repo structure, MILUV audit, initial VO/fusion pipeline, Colab notebook | Baseline repo & Drive workflow established | Done |
| 2a | `fcc9f74` | Switched to StereoVO (`stereo_klt_pnp`, 5 cm baseline, 10 Hz keyframes) & initial fusion update | Clean holdout RMSE: `0.439 / 0.466 / 0.406 m` (inliers `236–251`); degraded `ifo003`: `2.180 m` | Done |
| 2b | prior | Fixed `load_uwb_ranges` multi-robot merge (`1,983` msgs), leak-free calibration (`uwb_sigma=0.3469 m`), PSD-safe Huber/NIS EKF | Exact Oracle-Sel RW: `0.606 m` vs Equal `1.512 m` (`|delta|=0.000000 m`) | Done |
| 3 | `8e978c6` | Leak-free `VisualReliabilityModel`, additive `UWBHeteroscedasticModel`, 6D Damped CV `selective_fusion.py` | Boundary-safe linear `inlier_ratio` dropped Brier `0.541 -> 0.00564`, FPR `86.2% -> 1.49%` | Done |
| 3b | pending push | Froze debounced reliability parameters (`z_crit=-4.5, tau_off=0.35, tau_on=0.70, confirm_k=2`) | `default_3_random_0`: Clean Agg `0.320 m`, Asym Agg `0.561 m`, FPR `0.00%`, TPR `99.50%`, ECE `0.00519` | Done |
| 4 | pending push | Multi-sequence (`3` seqs) & multi-degradation benchmark (`severe_fog`, `mild_fog_lowlight`, `motion_blur`, `intermittent_fog`, `uwb_nlos10`) + zero-shot transfer + figures | Mean Asym Agg RMSE: Indep `1.320`, Equal `1.348`, Soft `0.997`, Cal-Sel(CV+het) `1.058` (PR3 `2.00`), Oracle `1.124` | Done |
| 5 | next | Statistical significance tests (Wilcoxon / paired bootstrap), remaining ablations (`noAprilTags` if needed), LaTeX tables & manuscript draft | TBD | Next |
