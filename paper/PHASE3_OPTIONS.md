# Phase 3: Options & Costs for Stronger Q1 Evidence

Because all 16 three-UAV sequences in MILUV are already spent (8 development + 8 unseen confirmatory), **no new confirmatory test can be run on MILUV**. Below are the verified options for Sumya Akter Srutty and her supervisor (Torun Debnath) to choose before Phase 4/5.

---

## Option 1 — Second Public Multi-Robot Vision + UWB Dataset (`Omni-swarm`) + Preregistered `v5`
- **Dataset:** `HKUST-Aerial-Robotics/Omni-swarm` (IEEE T-RO 2022, Xu et al.)
  - **Sensors:** Multi-UAV stereo/fisheye & pinhole cameras, IMU, inter-UAV UWB ranging, and Vicon/MoCap ground truth.
  - **License:** Code under GPLv3; dataset bags released for academic research via the official GitHub repo.
  - **Alternative:** `TIERS/uwb-cooperative-mrs-localization` (Turku Lab; multi-robot UWB + RealSense/odometry + MoCap; open academic / MIT-style code).
- **Method (`v5`, developed on MILUV dev only, then preregistered BEFORE downloading `Omni-swarm`):**
  1. Strictly causal ZOH VO resampling.
  2. Covariance-consistent `vo_sigma` (remove `0.0080 m` floor / apply Phase 2 calibrated inflation so 95% coverage approaches ~90–95%).
  3. Soft/hard hybrid or recovery-gated update.
- **Estimated Effort / Cost:** High (~2–3 weeks: ROS bag parsing in Colab/Linux, VO adaptation, preregistration, single-shot confirmatory run).
- **Target Venue:** Top Q1 (*IEEE RA-L*, *IEEE T-RO*, *Autonomous Robots*).

## Option 2 — Own Hardware Recordings (PUST Lab / Real Visual Degradation)
- **Setup:** 2–3 UAVs or ground robots with onboard cameras + UWB modules under real fog/smoke/dimmed lighting and external tracking (or AprilTag/total-station reference).
- **Estimated Effort / Cost:** Very High (hardware availability, UWB/camera sync, ground-truth setup, 4–8+ weeks + hardware cost).
- **Target Venue:** Top Q1 (*IEEE RA-L*, *IEEE T-RO*, *Sensors* / *Field Robotics*).

## Option 3 — No New Data: Honest Reframing + Literature Baselines on Existing Evidence
- **What stays valid without new data:**
  - Strict separation of `dev (n=8)` vs. `unseen (n=8, prereg-task5-v1)` with 0 cherry-picking.
  - Confirmed gain over `Independent VO` (`p_holm = 0.031`) and `|PR3-1|` reduction over `Soft-Weighted+AsymGate+Het` (`p_holm = 0.016`), alongside transparent reporting of the **null RMSE** (`p_holm = 0.742`), **reversed leakage** (`p_holm = 0.023`), **dev-selection reversal** (`p_holm = 0.078`), and **Phase 2 post-hoc diagnoses** (covariance overconfidence, `0.0080 m` floor, ZOH vs. interp, GT-free calibration, 5 NLOS seeds, runtime `0.269 ms/step`).
  - Note: Any newly implemented published baselines (e.g., Luft et al. 2018 IJRR) run on MILUV would be **descriptive/post-hoc** unless a new dataset is used.
- **Estimated Effort / Cost:** Low–Medium (~3–5 days in Phase 4 & 5: tighten narrative, fix abstract/citations/figures, submit).
- **Realistic Claims & Journal Tier:**
  - **Claims:** Cannot claim "best accuracy", "zero peer leakage", or "well-calibrated covariance". Must frame as a **preregistered empirical boundary & failure-mode study** showing where hard visual partitioning helps vs. where soft weighting is preferable.
  - **Realistic Tier:** **Q2 / specialized Q1 robotics & sensor-fusion journals** (e.g., *Journal of Intelligent & Robotic Systems*, *Robotics and Autonomous Systems*, *IEEE Sensors Journal*, *Autonomous Robots* — borderline due to single-dataset/synthetic faults).
