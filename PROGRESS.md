# Project Progress Log — Safe & Calibrated Selective Cooperative Multi-UAV Localization

Dataset: MILUV 3-UAV sequences (default_3_random_0, default_3_random_0b, cirObstacles_3_random_0, noAprilTags_3_random3_2b)

## Serial Steps

| Step | Commit | What was done | Key verified results | Status |
|---|---|---|---|---|
| 1 | `76fe94f` | Repo structure, MILUV audit, initial VO/fusion pipeline | Baseline established | Done |
| 2a | `fcc9f74` | StereoVO (`stereo_klt_pnp`, 5 cm baseline, 10 Hz keyframes) | Clean `0.439/0.466/0.406 m`; degraded `ifo003`: `2.180 m` | Done |
| 2b | prior | Fixed multi-robot UWB merge, leak-free calibration, PSD-safe Huber/NIS EKF | Exact Oracle RW `0.606 m` vs Equal `1.512 m` (`|delta|=0.000000 m`) | Done |
| 3–3b | prior | Leak-free `VisualReliabilityModel` (frozen `z=-4.5, tau_off=0.35, k=2`), additive `UWBHeteroscedasticModel`, 6D Damped CV | `default_3_random_0`: FPR `0.00%`, TPR `99.50%`, ECE `0.00519`, Asym `0.561 m` | Done |
| 4 (initial) | `f58eae3` | 3-seq multi-deg benchmark discovered mild-fog over-isolation & `cirObstacles` sparse UWB (`92` msgs) | Zero-shot `default0 -> 0b` `severe_fog`: `0.650 m` (FPR `0.36%`) | Done |
| 4b (Q1 Suite) | pending push | `4`-seq Q1 suite + `Equal+Chi2-NIS (NoVis)` + `Safe-Sel v2 (BinCV+NLOS)` + **`Safe-Sel v3 (Sev+Obs+NLOS)`** + `camera_blackout` + `two_agent_fog` + `uwb_nlos_burst` + UWB audit + VO-kinematics ablation + Wilcoxon/block-bootstrap + LaTeX table + 4 figures | Agg RMSE: Equal `1.617`, Chi2 `1.600`, v2 `1.426`, **v3 `1.371`**, Oracle `1.533`. Pooled AUROC `0.9855`, AUPRC `0.9745`, ECE `0.06517`. Wilcoxon Equal vs v3: `p=4.977e-02` | Done |
| 4c (Integrity Fix) | pending push | Fixed real `ifo002` `severe_fog` (`seed=456`, GT-asserted), removed `clean` from `IsoLeak`, added per-condition TeX & subset Wilcoxon | Agg: Equal `1.572`, Chi2 `1.591`, v2 `1.337`, **v3 `1.314`**, Orac `1.502`; Wilcoxon Equal vs v3 `p=3.759e-02` | Done |
| 5 | next | Full IEEE/Q1 manuscript draft strictly from logged CSV/JSON/TeX + final checks | TBD | Next |
