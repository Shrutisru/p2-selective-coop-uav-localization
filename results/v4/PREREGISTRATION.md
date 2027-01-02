# v4 Preregistration: Component Validation on Unused Single-UAV MILUV Flights

**Status:** Frozen, committed, and tagged (`prereg-v4`, pre-execution kwarg fix `prereg-v4-r1`) on branch `paper-v1` **before any single-UAV evaluation completed**.
**Pre-execution amendment (`prereg-v4-r1`):** On first Colab run, `scripts/11_v4_single_uav_eval.py` failed during VO extraction of flight 1 (`default_1_random3_0`) with `TypeError: align_and_save() got an unexpected keyword argument 'gt_clean_hold'` (zero fusion runs executed). Fixed keyword argument to `sidecar=gt_clean_hold` without altering any method, parameter, or test.
**Scope note:** This is a **component validation** (visual reliability partitioning, three-regime prediction, heteroscedastic UWB noise, and asymmetric gating) using 6 static UWB anchors as always-reliable reference points. It is **not** a cooperative multi-robot localization test and says nothing about peer-isolation leakage.

---

## 1. Eligibility Rule & Prior-Use Audit (`configs/miluv_experiments.csv`)
- **Prior-use check:** Verified across `data/`, `results/`, `notebooks/`, and `git` history that **zero** single-UAV MILUV sequences were previously downloaded, processed, or viewed.
- **Eligibility rule:** `num_robots == 1`, `num_anchors == 6`, and `trajectory` not in `{"Static", "Linear", "Angular"}` (excludes `cirOneTagOneAnchor_1_linear_0`, `cirOneTagOneAnchor_1_angular_0`, `cirOneTag_1_static_0`, `cirObstaclesOneTag_1_static_0`).
- **Confirmatory Non-Obstacle Flights ($N = 14$):**
  `default_1_random3_0`, `default_1_random3_1`, `default_1_random3_2`, `default_1_remoteControlLowPace_0`, `default_1_remoteControlLowPace_0_v2`, `default_1_circular2D_0`, `default_1_circular3D_0`, `default_1_remoteControlHighPace_0`, `default_1_remoteControlHighPace_1`, `default_1_remoteControlHighPace_2`, `oneTagPerRobot_1_random3_0`, `cir_1_circular2D_0`, `noAprilTags_1_remoteControlHighPace_2b`, `noAprilTags_1_random3_2b`.
- **Real-Obstacle NLOS Flights ($N = 2$, analyzed separately & descriptively only):**
  `cirObstacles_1_random3_0`, `obstacles_1_random3_0b`.

---

## 2. Methods & Parameters (Developed Only on Spent `default_3_random_0` Anchor Ranges)
All 5 methods run via `scripts/11_v4_single_uav_eval.py` and `src/fusion/anchor_aided.py` with identical visual reliability (`calibrate_visual_model`), heteroscedastic UWB noise (`calibrate_anchor_uwb_het_model`), and asymmetric gate (`[-4.0, 2.6]\sigma`, Huber 1.345):
1. **Primary:** `OASA-EKF (Anchor)` (`oasa_anchor`)
2. **Comparator (a):** `VO Only` (`vo_only`)
3. **Comparator (b):** `Sym Chi2 (NoVis)` (`sym_chi2_novis`, symmetric $\chi^2_{1,0.99}$ gate, no visual reliability)
4. **Comparator (c):** `Soft-Weighted` (`soft_weighted`, continuous VO down-weighting, same asymmetric gate & heteroscedastic noise)
5. **Comparator (d):** `OASA-EKF (Homog)` (`oasa_homog`, homogeneous `uwb_sigma` instead of heteroscedastic `sig_het_cur`)

---

## 3. Conditions, Metrics, and Statistical Plan
- **Fault conditions (8 per flight, averaged per flight):** `severe_fog`, `depth_fog`, `mild_fog_lowlight`, `motion_blur`, `intermittent_fog`, `camera_blackout`, `severe_fog+uwb_nlos10`, `severe_fog+uwb_nlos_burst`. (`clean` and `clean+uwb_nlos10` are descriptive sanity checks excluded from testing.)
- **Confirmatory families ($N = 14$ non-obstacle flights, exact two-sided paired Wilcoxon + Holm-Bonferroni, $\alpha = 0.05$):**
  - **Primary family (`rmse_k4`, $k = 4$):** `OASA-EKF (Anchor)` vs. (a), (b), (c), (d) (min achievable $p_{\mathrm{holm}} = 4 \times 2^{-13} = 0.000488$).
  - **Secondary family (`cov95_k4`, $k = 4$):** `OASA-EKF (Anchor)` vs. (a), (b), (c), (d) on 95% coverage.
- **Technical-failure exclusion rule:** Exclude a flight only for MD5 mismatch, missing `ifo001` stereo/`mocap.csv`/`uwb_range.csv`, or empty calibration/holdout split.

---

## 4. Cryptographic Hashes of Frozen Files (LF-normalized SHA-256)

| File | SHA-256 |
|---|---|
| `configs/miluv_experiments.csv` | `8b66ed2185c7b68dc67ce285a1f481175b21cec7613bff8b732f841d2b79dc3c` |
| `configs/uwb_anchors.yaml` | `4e38cef90d8db1cc0fed2a51aa2b67fee3a637140d4bdb685c1608472b5bb4f3` |
| `audit/miluv_catalog.json` | `916d044fe65b436f458d1f537a2096920b015a96a3a1c12fe075f0dd51f971d3` |
| `src/fusion/anchor_aided.py` | `002c74b82e85cc45447745a8efb9d9fdb598c124cfc95c47487a1caf3832915f` |
| `src/reliability/model.py` | `dc784ada2cca254d221b0382818a4a96bbfa0fbd8b70527337523b65b67e4184` |
| `src/degradation/transforms.py` | `1447c6b6e5cc973e399cbed8c4472f58a70ed2be6df72656676cf1ef67c5585a` |
| `scripts/11_v4_single_uav_eval.py` | `da166a69e24a5a2cef19605df423be5f6948a97572362bc3174543dd14032f64` |

*(Pre-unblinding amendment `prereg-v4-r2`: Flight 1 crashed at `inject_uwb_nlos_burst` with `KeyError: 'from_robot'` before any flight completed (`0/16` checkpoints, `0` unblinded results). Fixed `from_robot`/`to_robot` adapter columns on `uwb_hold` and fixed `comp_name` tuple unpacking in `main()`, without changing any method, threshold, or statistical test.)*
