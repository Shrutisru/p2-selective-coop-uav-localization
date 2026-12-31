# Task 3 Statistical Analysis Plan (Development Data)

**Status:** Committed on branch `q1-v2-audit` **before** running Task 3A (`Soft-Weighted +AsymGate +Het` / `v4-NoRec`) and Task 3B (sequence-level hypothesis tests).

## 1. Dataset Status
- **All 8 MILUV sequences analyzed here are development data:**
  `default_3_random_0`, `default_3_random_0b`, `cirObstacles_3_random_0`, `noAprilTags_3_random3_2b`, `oneTagPerRobot_3_random_0`, `cir_3_random3_0`, `default_3_movingTriangle_0b`, `default_3_zigzag_0`.
- These sequences were previously used during method development and ablation review. No confirmatory generalization claim will be made from these 8 sequences; confirmatory evaluation is deferred to Task 5 (`results/v2/PREREGISTRATION.md`) on unseen sequences.

## 2. Unit of Analysis and Aggregation
- **Unit of analysis:** sequence (`n = 8`).
- **Per-sequence aggregation:** for each `(method, seq)`, average each metric across the 9 asymmetric fault conditions:
  `severe_fog`, `depth_fog`, `mild_fog_lowlight`, `motion_blur`, `intermittent_fog`, `camera_blackout`, `two_agent_fog`, `severe_fog+uwb_nlos10`, `severe_fog+uwb_nlos_burst`.
- **Condition-level / run-level (`8 x 9 = 72` runs):** reported as **descriptive statistics only** (mean, std, median, IQR, min, max) with **no p-values**.

## 3. Metrics
- **AggRMSE (m):** aggregate 3D trajectory RMSE over all 3 UAVs (`__aggregate__["rmse"]`). Lower is better.
- **|PR3 - 1| (unitless):** `abs(path_length_ratio_ifo003 - 1.0)` computed at each `(seq, cond)` run, then averaged over the 9 asymmetric conditions per sequence (avoids cancellation between under-tracking `< 1` and jitter `> 1`). Lower is better.
- **Counterfactual isolation leakage (`cf_iso_leak_rmse`, m):** Task 1 definition — healthy-peer (`["ifo001", "ifo002"]`, or `["ifo001"]` for `two_agent_fog`) position RMSE between method `X` on the degraded run and the same method `X` on `clean_vo` with identical UWB data and calibration. Lower is better.
- **Drop-degraded diagnostic (`drop_deg_leak_rmse`, m):** descriptive companion metric only (no hypothesis test).

## 4. Test Procedure, Effect Sizes, and Confidence Intervals
- **Sign convention:** for every comparison `(Method A vs Method B)`, paired sequence difference is `d_s = metric(A)_s - metric(B)_s` for `s = 1..8`. Because lower is better on all three metrics, `d_s < 0` favors `Method A` (`wins_A_lt_B`).
- **Hypothesis test:** exact two-sided paired Wilcoxon signed-rank test on the `n = 8` sequence differences `d_s`.
  - Exact zeros are dropped (`zero_method="wilcox"`).
  - Remaining `|d_s|` are ranked with average mid-ranks for ties.
  - Exact two-sided p-value is computed by complete integer enumeration of all `2^m` sign assignments (for `m <= 8`, at most 256 states) as `Pr(|2*W+ - sum_r| >= |2*W+_obs - sum_r|)`, and cross-checked against `scipy.stats.wilcoxon(..., alternative="two-sided", method="exact")` when no ties are present.
- **Reported summaries per pair:** mean difference, median difference, `wins_A_lt_B / 8` (plus losses and ties), raw exact p-value, Holm-adjusted p-value (within family), and **95% percentile bootstrap CI** for the mean difference resampling whole sequences with replacement (`B = 10000`, fresh `np.random.default_rng(7)` per test). Bootstrap median 95% CI is also saved as supplementary metadata.

## 5. Multiplicity Control (Holm Step-Down Within Each Family)
For a family of `k` tests with sorted raw p-values `p_(1) <= ... <= p_(k)`:
`p_adj_(i) = min(1.0, max_{j<=i} (k - j + 1) * p_(j))`.

1. **Primary family (`AggRMSE`, `k = 3` tests):**
   - `Safe-Sel v4 (Full)` vs `Soft-Weighted +AsymGate +Het` (matched `sig_het_cur` and `[-4.0, 2.6]` gate)
   - `Safe-Sel v4 (Full)` vs `Equal+AsymGate (NoVis)` (`Chi2+Gate`, matched `sig_het_cur` and `[-4.0, 2.6]` gate)
   - `Safe-Sel v4 (Full)` vs `Independent VO`
2. **Secondary family (`k = 2` tests):**
   - `Safe-Sel v4 (Full)` vs `Soft-Weighted +AsymGate +Het` on `|PR3 - 1|`
   - `Safe-Sel v4 (Full)` vs `Soft-Weighted +AsymGate +Het` on `cf_iso_leak_rmse`
3. **Ablations family (`AggRMSE`, `k = 7` tests — EXPLORATORY):**
   - `Safe-Sel v4 (Full)` vs `v4 - Cross-Cov Sever`
   - `Safe-Sel v4 (Full)` vs `v4 - Directional Update`
   - `Safe-Sel v4 (Full)` vs `v4 - Asym Gate (sym Chi2)`
   - `Safe-Sel v4 (Full)` vs `v4 - Recovery Window`
   - `Safe-Sel v4 (Full)` vs `v4 - Mild-Deg Regime`
   - `Safe-Sel v4 (Full)` vs `v4 - Observability Switch`
   - `Safe-Sel v4 (Full)` vs `v4 - Het UWB Noise`
   - **Power note:** with `n = 8`, the smallest achievable two-sided exact Wilcoxon p-value is `2/256 = 0.0078125`, so the smallest achievable Holm-adjusted p-value across 7 tests is `7 * 2/256 = 0.0546875` (`~0.055`). Accordingly, ablation results are strictly exploratory: effect sizes and CIs are reported and **no significance claims are made**.
   - `v4 - Asym Gate (sym 4sig)` is logged separately outside the 7-test family as an uncounted threshold-width diagnostic (no Holm correction, no significance claim).
4. **Post-hoc exploratory (`v4-NoRec` — labeled "post-hoc, chosen on development data"):**
   - Because `v4-NoRec` (`v4` without the recovery window) was selected after inspecting Task 2 results on these same 8 development sequences, all comparisons involving `v4-NoRec` are strictly **exploratory, post-hoc, chosen on development data** (effect sizes, bootstrap CIs, raw exact p-values; excluded from confirmatory Holm families).
   - Pairs reported: `v4-NoRec` vs `Safe-Sel v4 (Full)`, `Soft-Weighted +AsymGate +Het`, `Equal+AsymGate (NoVis)`, and `Independent VO` on `AggRMSE`; plus `v4-NoRec` vs `Soft-Weighted +AsymGate +Het` on `|PR3 - 1|` and `cf_iso_leak_rmse`.

## 6. Per-Sequence Transparency and Parity Checks
- Full per-sequence tables (raw metrics and paired differences for every sequence `s = 1..8`) will be saved and printed so single-sequence drivers are immediately visible.
- Parity checks will verify:
  - `v4-NoRec` matches Task 2's `v4 - Recovery Window` across all 88 `(seq, cond)` rows.
  - Task 2's `agg_rmse` and `cf_iso_leak_rmse` match Task 1's saved CSV on overlapping methods.
- UWB noise model (`uwb_sigma` homogeneous vs `sig_het_cur` heteroscedastic) will be explicitly audited and tabulated for every baseline and gated baseline.
