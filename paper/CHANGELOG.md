# Changelog (`paper-v1`)

## Phase 0 — Setup and Audit
- Created branch `paper-v1` from `q1-v2-audit` (`381d45a`).
- Extracted `OASA_EKF_fixed_source.zip` into `paper/` (keeping `results/v2/` and frozen code untouched).
- Added `paper/scripts/check_numbers.py` to verify `results/v2/PREREGISTRATION.md` SHA-256 hashes (8/8 matched after Windows CRLF->LF normalization) and cross-check `table1.tex`, `table3.tex`–`table10.tex` against `results/v2/` CSVs (0 mismatches).
- Added `paper/Q1_GAP_REPORT.md` documenting ranked Q1 rejection risks and structural issues (including commented-out `\abstract` in `paper/sn-article.tex`, missing local `pdflatex`, `22` vs `21` Table 5 caption mismatch, and internal `Task` identifiers in prose).

## Phase 1 — Reproducibility
- Added MIT `LICENSE`, updated `README.md` with exact pinned setup, verification, and reproduction commands.
- Added `scripts/repro_v2_to_v3.py` and `notebooks/repro_v2_colab.ipynb` to rebuild results into `results/v3/repro/` without modifying `results/v2/`.
- Locally reproduced `default_3_random_0` (55 runs: 11 conditions x 5 methods) into `results/v3/repro/`; matched frozen `results/v2/` to machine precision (`max_abs_diff = 5.78e-14 m` on `agg_rmse`, `2.89e-15 m` on `cf_iso_leak_rmse`).

## Phase 2 — Post-Hoc Analyses (Descriptive Only)
- Added `scripts/08_phase2_posthoc.py` writing all outputs to `results/v3/posthoc/` (no changes to `results/v2/` or frozen files).
- Diagnosed unseen `n=8` `task5_runs.csv`: `zigzag_1/2` clean-peer VO failure (`2.276 m` vs `0.637 m`), dense vs sparse UWB (`anees_peer = 129.3` vs `13.7`, `|PR3-1| = 1.346` vs `0.173`), and `vo_sigma = 0.0080` floor on 8/8 sequences.
- Ran pilot post-hoc experiments on `default_3_random_0`: detector TPR/FPR/lag (explaining `mild_fog_lowlight` `TPR=57.5%` & `motion_blur` `TPR=19.1%`), causal ZOH vs `np.interp`, GT-free calibration (`0.884` vs `0.860 m`), 5 NLOS seeds (`42..46`), covariance inflation (`3x vo_sigma` lifts `cov95_peer` `63.3% -> 100.0%` and lowers `agg_rmse` `0.598 -> 0.534 m`), and CPU runtime (`0.269 ms/step`, `3,717 Hz`).

## Phase 3 — Stronger Evidence Options
- Added `paper/PHASE3_OPTIONS.md` comparing second public datasets (`HKUST-Aerial-Robotics/Omni-swarm`, `TIERS/uwb-cooperative-mrs-localization`), own hardware recordings, and no-new-data reframing with realistic journal tiers.

## W2, W6, W7, W8, W9 — Master Execution
- **W2:** Added `paper/DATASET_FEASIBILITY.md` (NO-GO across S3E, Omni-swarm, D2SLAM, TIERS, STAR-loc, MURP).
- **W6:** Added `scripts/09_w6_baselines_and_sim.py` (published baselines on `default_3_random_0` + $N=3,6,10,15$ UAV simulation scalability).
- **W7:** Updated `paper/sn-article.tex` (uncommented `\abstract{}`, unified `OASA-EKF` naming, added 2022–2026 Related Work + Table `tab:related_work`, fixed Table 5 caption `21`, added Section 6.7 with `tab:posthoc_pilot` & `tab:sim_scale`).
- **W8:** Added `paper/JOURNAL_COMPARISON.md` (recommending JINT, Q1, $0 hybrid subscription), `paper/COVER_LETTER.md`, and `paper/SUPPLEMENT.md`.
- **W9:** Added `paper/HOSTILE_REVIEWS.md` and re-verified `paper/scripts/check_numbers.py` (8/8 SHA-256 hashes, 0 table mismatches, 0 unresolved `\ref`/`\cite`).

## Fix Round 1 & Add-On (`prereg-v4`)
- Force-added `results/v3/` CSVs/JSONs/MD into git and extended `paper/scripts/check_numbers.py` to cover `v4` hashes, Section 6.7, Tables 12–13, Abstract, and `HOSTILE_REVIEWS.md`.
- Fixed `scripts/09_w6_baselines_and_sim.py`: fair shared `sig_het_cur` + with/without `AsymGate` baselines, fixed Cauchy citation, 5-seed `mean +/- SD` simulation with real `VisualReliabilityModel` detector.
- Updated `paper/JOURNAL_COMPARISON.md` & `COVER_LETTER.md` (JINT full-OA since Sep 2024; recommended `Autonomous Robots` Hybrid $0 subscription) and `paper/DATASET_FEASIBILITY.md` (recorded opened links & `unverified` cells).
- Added `src/fusion/anchor_aided.py`, `scripts/10_dev_anchor_aided.py`, `scripts/11_v4_single_uav_eval.py`, `results/v4/PREREGISTRATION.md` (tagged `prereg-v4`), `notebooks/v4_single_uav_colab.ipynb`, and Section 6.8 in `paper/sn-article.tex`.

