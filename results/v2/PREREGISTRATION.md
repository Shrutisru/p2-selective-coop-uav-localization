# Task 5 Preregistration: Confirmatory Holdout Evaluation on Unseen MILUV Sequences

**Status:** Frozen, committed, and tagged (`prereg-task5-v1`) on branch `q1-v2-audit` **before downloading or inspecting any unseen sequence**.
**Preregistration timestamp (UTC):** `2026-12-31T06:55:30Z`
**Code/data baseline commit:** `a594c87` (`a594c876f5d5d5f27c082d6f5afd1a577ffb4875`)
**Development dataset note:** All results from Tasks 1–3 (`results/v2/task1/`, `task2/`, `task3/`) used the 8 development sequences listed below and are **not** confirmatory.

---

## 1. Cohort Separation (Development vs Unseen Confirmatory)

Source catalog: `audit/miluv_catalog.json` — **MILUV: A Multi-UAV Indoor Localization dataset with UWB and Vision** (Figshare+ article ID `28386041`, DOI `10.25452/figshare.plus.28386041.v1`, `39` files total: 3 calibration archives, 20 one-UAV archives, 16 three-UAV archives).

### 1.1 Already-Used Development Sequences (`n = 8`, excluded from confirmatory tests)
- `cirObstacles_3_random_0`
- `cir_3_random3_0`
- `default_3_movingTriangle_0b`
- `default_3_random_0`
- `default_3_random_0b`
- `default_3_zigzag_0`
- `noAprilTags_3_random3_2b`
- `oneTagPerRobot_3_random_0`

### 1.2 Preregistered Unseen Confirmatory Sequences (`n = 8`, NOT downloaded yet)
Every remaining 3-UAV sequence in MILUV is included (zero cherry-picking). Combined archive size: **67012.80 MB** (`65.44 GiB`). Sequences will be downloaded and extracted sequentially with `--prune-raw` (retaining `mocap.csv`, `uwb_range.csv`, `imu.csv`, and extracted `.npz` outputs).

| Sequence | Figshare File ID | Size (MB) | Supplied MD5 | Download URL |
|---|---|---:|---|---|
| `cir_3_random3_1` | `52290074` | 7474.71 | `919d900f6921c0277e4c41297d60658c` | `https://ndownloader.figshare.com/files/52290074` |
| `cir_3_random3_2` | `52290086` | 7671.25 | `f746680b17019e2d7a8e572d4e6cc0fb` | `https://ndownloader.figshare.com/files/52290086` |
| `default_3_random2_0` | `52290083` | 7666.96 | `dffa58060cfb1c1b5d9786dd2257a506` | `https://ndownloader.figshare.com/files/52290083` |
| `default_3_random3_0b` | `52290095` | 8387.96 | `8f7049dce67a63f9ff9fe2a90a294d0d` | `https://ndownloader.figshare.com/files/52290095` |
| `default_3_random3_1` | `52290077` | 7615.38 | `28eebede24763e5e53d155b2be0e6b65` | `https://ndownloader.figshare.com/files/52290077` |
| `default_3_random3_2` | `52290080` | 7614.55 | `d57f07adccb7b8c4a4c829f64bf9f8db` | `https://ndownloader.figshare.com/files/52290080` |
| `default_3_zigzag_1` | `52317932` | 10414.96 | `92883842b9ea207e4fd3e9655fdf9d0d` | `https://ndownloader.figshare.com/files/52317932` |
| `default_3_zigzag_2` | `52317929` | 10167.03 | `fc6469ac8448ceca3115336fa1cabdaf` | `https://ndownloader.figshare.com/files/52317929` |

*Note on cohort scope:* Confirmatory hypothesis tests run **strictly on the unseen cohort** (`N_eval <= 8`, target `N_eval = 8`). Do **not** pool unseen and development sequences in confirmatory tests. A combined 16-sequence table may be reported separately as descriptive/supplementary only.

*Technical-failure exclusion rule (only permitted exclusions):* A sequence may be excluded **only** for objective pre-fusion integrity failures — (i) archive download fails `supplied_md5`, (ii) missing `ifo001`/`ifo002`/`ifo003` stereo, `mocap.csv`, or `uwb_range.csv` streams, or (iii) empty common mocap overlap / empty calibration split. Exclusions based on VO error, fusion RMSE, or method ranking are strictly prohibited.

---

## 2. Methods Under Evaluation (No Modifications After Tagging)

All five methods execute through `scripts/06_q1_fusion_ablation.py` (whose defaults match `src/fusion/q1_fusion.py` verbatim; parity verified at `max |agg_rmse diff| = 4.441e-16` for `v4-NoRec` and `2.354e-14` for `Safe-Sel v4 (Full)`).

- **Primary method:** **`v4-NoRec`** (`mode="safe_sel_v4_oasa"`, `uwb_edge_sigmas=sig_het_cur`, `use_recovery_window=False`, all other switches `True`, `asym_gate_mode="asym"`).
  *Rationale note:* `v4-NoRec` was chosen after inspecting development-data ablation results (Task 2/3) and is therefore tested here as a prospectively preregistered candidate on unseen data.
- **Comparators (4):**
  1. **`Safe-Sel v4 (Full)`** (`mode="safe_sel_v4_oasa"`, `uwb_edge_sigmas=sig_het_cur`, `use_recovery_window=True`, all other switches `True`, `asym_gate_mode="asym"`).
  2. **`Soft-Weighted +AsymGate +Het`** (`mode="soft_weighted"`, `uwb_edge_sigmas=sig_het_cur`, `force_baseline_asym_gate=True`).
  3. **`Equal+AsymGate (NoVis)` (`Chi2+Gate`)** (`mode="equal_nis_only"`, `uwb_edge_sigmas=sig_het_cur`, `force_baseline_asym_gate=True`, no visual reliability input).
  4. **`Independent VO`** (`mode="independent"`, ignores all UWB edges and visual reliability flags).

---

## 3. Conditions Evaluated

All 11 conditions matching Tasks 1–3 are generated per sequence (no changes):

- **9 asymmetric fault conditions (averaged per sequence for confirmatory tests):**
  `severe_fog`, `depth_fog`, `mild_fog_lowlight`, `motion_blur`, `intermittent_fog`, `camera_blackout`, `two_agent_fog`, `severe_fog+uwb_nlos10`, `severe_fog+uwb_nlos_burst`.
- **2 clean sanity conditions (descriptive only, excluded from confirmatory tests):**
  `clean`, `clean+uwb_nlos10`.

---

## 4. Frozen Parameters

All parameters below are frozen verbatim from commit `a594c87`. Any bug fix discovered later requires a documented post-preregistration amendment and must report both the unamended preregistered run and the amended run.

### 4.1 VO Extraction & Stereo Triangulation (`scripts/02c_extract_multi_seq.py`)
- `ROBOTS = ["ifo001", "ifo002", "ifo003"]`
- `cal_frac = 0.25` (`t_split = t_start + 0.25 * (t_end - t_start)`)
- `stride = 3`
- `vo_mode = "stereo_klt_pnp"`
- `cv2.goodFeaturesToTrack`: `maxCorners=600`, `qualityLevel=0.01`, `minDistance=12`, `blockSize=7`
- `cv2.calcOpticalFlowPyrLK`: `winSize=(21, 21)`, `maxLevel=3`, `criteria=(EPS|COUNT, 30, 0.01)`
- Stereo triangulation filters: `fb_err < 1.5`, `epi <= 2.5`, `0.6 < disp < 140.0`, `0.25 <= z_m <= 12.0`, min feature/point counts `15` / `12`
- *(PnP/RANSAC and alignment lines 160–284 are frozen verbatim via the SHA-256 hash in Section 7.)*

### 4.2 Visual & UWB Degradation Generators (`scripts/02c_extract_multi_seq.py`, `src/degradation/transforms.py`)
- `severe_fog` (`ifo003` seed `123`, `ifo002` seed `456`): `fog_severity=0.84`, `low_light_gain=0.22`, `gamma=2.8`, `noise_std=14.0`
- `mild_fog_lowlight` (`ifo003` seed `124`): `fog_severity=0.55`, `low_light_gain=0.45`, `gamma=1.8`, `noise_std=8.0`
- `motion_blur` (`ifo003` seed `125`): `kernel_size=19`, `angle_deg=15.0`, `intensity_scale=0.80`, `noise_std=6.0`
- `intermittent_fog` (`ifo003` seed `126`): active on `50 <= (hold_k % 200) < 150`, `fog_severity=0.84`, `low_light_gain=0.22`, `gamma=2.8`, `noise_std=14.0`
- `camera_blackout` (`ifo003` seed `127`): active on `50 <= (hold_k % 200) < 130`, `intensity_scale=0.03`, `noise_std=2.0`
- `depth_fog` (`ifo003` seed `128`): `beta=0.50`, `low_light_gain=0.35`, `gamma=2.2`, `noise_std=10.0`
- `two_agent_fog`: `ifo002` (`severe_fog`, seed `456`) + `ifo003` (`severe_fog`, seed `123`)
- `uwb_nlos10` (`seed=42`): `frac=0.10` random edges in `uwb_hold`, additive range bias `Uniform(1.5, 4.0)` m
- `uwb_nlos_burst` (`seed=99`): `target_robot="ifo003"`, two `burst_s=5.0` s bursts starting at `t_split + 0.35 * dur` and `t_split + 0.72 * dur`, additive range bias `Uniform(2.0, 4.0)` m

### 4.3 Per-Sequence Calibration (Strictly Clean Split `[t_start, t_split]`)
- **Visual reliability model (`calibrate_visual_model`, `src/reliability/model.py`):**
  - Fit on clean frames with `valid_transition > 0` (`mask[0] = False`)
  - `z_crit = -4.5`, `temp_z = 0.5`, `lambda_down = 0.60`, `lambda_up = 0.25`, `tau_off = 0.35`, `tau_on = 0.70`, `confirm_k = 2`
  - `_lower_mad_std` floors: `0.15` (`log1p(inlier_count)`), `0.05` (`inlier_ratio`)
  - Combined score: `z_comb = 0.5 * (min(z1, 0.0) + min(z2, 0.0))`
- **UWB heteroscedastic noise model (`calibrate_uwb_het_model`, `src/reliability/model.py`):**
  - Fit on `uwb_cal` (`timestamp <= t_split`) with `ridge_alpha = 10.0`
  - Features: `[std, -min(fpp1, fpp2)]`, standardized, nonnegative coefficients `coef = max(coef, 0.0)`
  - Target: `log(tag_err^2 + 1e-4)`, `log_var` clipped to `[-12.0, 4.0]`, `var_rf` clipped to `[0.25 * var_rf_mean, 4.0 * var_rf_mean]`
  - Variance floor `1e-4` (fallback `var_body = 0.12` if empty; constant `var_tag` model if `< 10` finite rows)
- **Homogeneous `uwb_sigma` fallback** (used for range calibration baseline reference; `0.35` if empty): `sqrt(mean((range - ||p1 - p2||)^2))` on `uwb_cal`
- **`base_vo_sigma`** (`10.0` Hz clean calibration grid): `max(median(step_stds), median(drift_sigmas), 0.0080)`
- **Kinematics (`compute_calibration_kinematics`, `source_key="pos_gt"`, `grid_hz=10.0`):**
  - `cv_alpha = clip(corr_lag1, 0.85, 0.98)`, `cv_sigma_a = accel_axis_std`, `cv_init_vel_std = max(speed_axis_rms, 0.25)`

### 4.4 EKF Fusion & Asymmetric Gate (`scripts/06_q1_fusion_ablation.py`)
- `grid_hz = 10.0` (`dt = 0.1` s), `init_from_est = True`, initial position std `0.05` m, initial velocity std `cv_init_vel_std`
- Validity checks: `0.05 < z < 50.0` m, `d_hat >= 0.05` m, `sig_r >= 0.05` m
- Shared asymmetric gate (`v4-NoRec`, `Safe-Sel v4 (Full)`, `Soft-Weighted +AsymGate +Het`, `Equal+AsymGate (NoVis)`):
  `pos_gate = 2.6`, `neg_gate = -4.0`, Huber weight inflation `max(1.0, abs(nis_signed) / 1.345)`
- `Safe-Sel v4` shared parameters (`v4-NoRec` and `Safe-Sel v4 (Full)`):
  - `guard_raw_thresh = 0.15`, `min_track_inliers = 35.0`
  - `alpha_obs = 0.40`, `q_obs_pos = 0.12`, `q_unobs_pos = 0.030`, `mild_cap = 0.030`
  - Observability switch: `(n_anchors >= 2) and (uwb_age <= 1.5)`; unobserved velocity decay `0.65`, accel std `0.20`, mild-jump VO fallback when `valid_transition > 0` and `||dvo|| < 0.18`
  - Mild-degradation regime: `p_eff = clip(p_ema, 0.10, 1.0)`, `sig_vo = min(base_vo_sigma / sqrt(p_eff), 0.030)`, `||dvo||` cap `0.25`, `vel_ema = 0.85 * vel_ema + 0.15 * clip(v_meas, -2.0, 2.0)`, `Q_vel = 0.05^2 * I_3`
  - Reliable-regime velocity EMA update: when `p_raw >= 0.70`, `vel_ema = 0.65 * vel_ema + 0.35 * clip(v_meas, -2.5, 2.5)`; `P[sv, sv] = 0.20^2 * I_3`, `Q[sv, sv] = 0.05^2 * I_3`
  - Cross-covariance severing: `use_sever_cross_cov = True`, `sever_uu = False`, `block_uu = False`, `use_directional_update = True`
- Recovery window:
  - **`v4-NoRec`:** `use_recovery_window = False` (disabled)
  - **`Safe-Sel v4 (Full)`:** `use_recovery_window = True`, `rec_min_outage_s = 0.5`, `rec_relax_s = 2.0`, `sig_vo = 0.06` during recovery
- `Soft-Weighted +AsymGate +Het`: `p_eff = clip(p_ema, 0.05, 1.0)`, `sig_vo = min(base_vo_sigma / p_eff, 0.15)`, `vel_ema = 0.65 * vel_ema + 0.35 * clip(v_meas, -2.5, 2.5)`, `P[sv, sv] = 0.20^2 * I_3`, `Q[sv, sv] = 0.05^2 * I_3`
- `Equal+AsymGate (NoVis)` (`Chi2+Gate`): `uwb_edge_sigmas=sig_het_cur`, `force_baseline_asym_gate=True`, no visual reliability input, `sig_vo = base_vo_sigma`
- `Independent VO`: `mode="independent"`, ignores UWB and visual reliability

---

## 5. Confirmatory Statistical Analysis Plan

- **Unit of analysis:** sequence (`N_eval`, target `n = 8` unseen sequences). For each `(method, seq)`, average each metric over the 9 asymmetric conditions.
- **Sign convention:** `d_s = metric(A)_s - metric(B)_s`, with `A = v4-NoRec`. Lower is better on all tested metrics, so `d_s < 0` favors `v4-NoRec` (`wins = #(d_s < 0)`).
- **Test:** exact two-sided paired Wilcoxon signed-rank test (`zero_method="wilcox"`, average mid-ranks for ties, full `2^m` integer enumeration, cross-checked vs SciPy exact when tie-free).
- **Effect sizes & CIs:** mean difference, median difference, `wins / N_eval` (plus losses and ties), raw exact `p`, Holm-adjusted `p` within family, and 95% percentile bootstrap CI for the mean difference resampling whole sequences (`B = 10000`, fresh `np.random.default_rng(7)` per test).
- **Significance threshold:** two-sided `alpha = 0.05` on Holm-adjusted `p`.

### 5.1 Primary Family (`AggRMSE`, Holm step-down `k = 4`)
1. `v4-NoRec` vs `Safe-Sel v4 (Full)`
2. `v4-NoRec` vs `Soft-Weighted +AsymGate +Het`
3. `v4-NoRec` vs `Equal+AsymGate (NoVis)` (`Chi2+Gate`)
4. `v4-NoRec` vs `Independent VO`

*Exact power bounds (`k = 4`):*
- `N_eval = 8`: min raw exact `p = 2/256 = 0.0078125`, min Holm `p = 0.03125` (`< 0.05` achievable only with unanimous `8/8` sign).
- `N_eval = 7`: min raw exact `p = 2/128 = 0.015625`, min Holm `p = 0.06250` (cannot reach `alpha = 0.05` after Holm).

### 5.2 Secondary Family (Holm step-down `k = 2`)
1. `v4-NoRec` vs `Soft-Weighted +AsymGate +Het` on `|PR3 - 1|` (`abs(path_length_ratio_ifo003 - 1.0)` averaged over the 9 asymmetric conditions per sequence)
2. `v4-NoRec` vs `Soft-Weighted +AsymGate +Het` on **counterfactual isolation leakage (`cf_iso_leak_rmse`)** (Task 1 definition: healthy-peer position RMSE vs same method on `clean_vo` with identical UWB data and calibration)

*Exact power bound (`k = 2`, `N_eval = 8`):* min raw exact `p = 0.0078125`, min Holm `p = 0.015625`.

### 5.3 Descriptive / Non-Confirmatory Outputs (No Confirmatory p-Values)
- Run-level (`N_eval x 9`) mean, std, median, IQR, min, max (no p-values).
- Condition-wise mean tables including `clean`, `clean+uwb_nlos10`, and `two_agent_fog`.
- Per-sequence raw and paired-difference tables for all 5 methods (to expose any single-sequence driver).
- `drop_deg_leak_rmse`, `drop_deg_leak_max` (persistent faults), `cf_peer_rmse_delta`, `anees_peer`, `cov95_peer`, `n_psd_clips`, `min_eig_raw`, `uwb_rej`.

---

## 6. Reporting & Non-Selectivity Commitment

- All outcomes will be reported verbatim regardless of sign or statistical significance, including if `v4-NoRec` fails to outperform `Safe-Sel v4 (Full)`, `Soft-Weighted +AsymGate +Het`, or `Equal+AsymGate (NoVis)` on `AggRMSE`, `|PR3 - 1|`, or `cf_iso_leak_rmse`.
- Any ablation or exploratory result from Tasks 1–3 remains descriptive/exploratory and will not be described as a confirmed win unless supported by sequence-level statistics on unseen data.
- No parameters, thresholds, seeds, conditions, or test families may be modified after tag `prereg-task5-v1` without creating a separate dated amendment file and retaining the unmodified preregistered results table.

---

## 7. Cryptographic Hashes of Frozen Files (at commit `a594c87`)

| File | SHA-256 |
|---|---|
| `audit/miluv_catalog.json` | `916d044fe65b436f458d1f537a2096920b015a96a3a1c12fe075f0dd51f971d3` |
| `scripts/02c_extract_multi_seq.py` | `a8c948a1f8e0931b88074f7757d230941a4946c1ba503dd941ef52bb0c844dc2` |
| `scripts/06_q1_fusion_ablation.py` | `1871111a781bd9e86196b70b8b0c6541faaf3a5c1a09d245a3153b0c337271ff` |
| `src/degradation/transforms.py` | `1447c6b6e5cc973e399cbed8c4472f58a70ed2be6df72656676cf1ef67c5585a` |
| `src/fusion/advanced_selective.py` | `edbaf70290682fa33df8c76304b969a16424d77a69214aef8db84cca04f5d5e1` |
| `src/fusion/q1_fusion.py` | `38eb83b547634133dec228735ad493eaea4c67ad8857f60dd93c60f7c7fad2fc` |
| `src/reliability/model.py` | `dc784ada2cca254d221b0382818a4a96bbfa0fbd8b70527337523b65b67e4184` |
| `src/vo/miluv_loader.py` | `a6a4d6771fccd326c76e88f7b108542c44bfdd9fb6016deb62ce329d51f166ae` |
