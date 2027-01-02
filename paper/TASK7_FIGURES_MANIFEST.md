# Task 7 Figures Manifest (Read-Only from Saved CSVs)
**Repo HEAD:** `da72526` (`8/8` frozen SHA-256 hashes verified) | **Zero reruns, zero tuning, zero new p-values or bootstrap CIs.**

| Figure | Cohorts | PNG (KB) | PDF (KB) | PNG SHA-256 (16) | Source CSVs |
| --- | --- | ---: | ---: | --- | --- |
| `fig1_forest_confirmatory_vs_dev` | Dev n=8 (NOT confirmatory, v4-NoRec post-hoc) + Unseen n=8 (confirmatory, prereg-task5-v1) | 711.4 | 63.2 | `b94e95468662f36b` | `task3/task3_seq_stats.csv; task5/task5_confirmatory_stats.csv; task6_dev_vs_unseen/per_sequence_all16_descriptive.csv` |
| `fig2_forest_task3_dev_ablations` | Development cohort ONLY (n=8, NOT confirmatory) | 593.8 | 49.5 | `6ad03f156d341afb` | `task3/task3_seq_stats.csv` |
| `fig3_slope_dev_vs_unseen_key_pairs` | Top: Dev n=8 (NOT confirmatory, v4-NoRec post-hoc) | Bottom: Unseen n=8 (prereg-task5-v1) | 914.0 | 58.0 | `eafd30b56a390d32` | `task6_dev_vs_unseen/per_sequence_all16_descriptive.csv` |
| `fig4_slope_all5_methods_profiles` | Top: Dev n=8 (NOT confirmatory) | Bottom: Unseen n=8 (prereg-task5-v1) | 984.9 | 56.6 | `74f081c4a87e1dc2` | `task6_dev_vs_unseen/per_sequence_all16_descriptive.csv` |
| `fig5_heatmap_unseen_conditions` | Unseen confirmatory cohort ONLY (n=8, prereg-task5-v1; condition breakdown descriptive) | 667.2 | 45.3 | `2117eaed52a225da` | `task5/task5_condition_means.csv` |
| `fig6_heatmap_dev_vs_unseen_and_gaps` | A: Dev n=8 (NOT confirmatory) | B & C: Unseen n=8 (prereg-task5-v1; descriptive breakdowns) | 790.9 | 47.2 | `a416fbf745935214` | `task3/task3_key_methods_by_cond.csv; task5/task5_condition_means.csv; task6_dev_vs_unseen/task5_cond_gap_diag.csv` |

## Captions (Cohort Labels Embedded Verbatim in Every Figure)

### `fig1_forest_confirmatory_vs_dev` — Paired-Difference Forest Plot: v4-NoRec vs. Comparators (Dev n=8 vs. Unseen n=8)
> Cohort note: Unseen cohort (n = 8, tag prereg-task5-v1) shows confirmatory exact two-sided Wilcoxon tests with Holm correction (* denotes p_holm < 0.05; min achievable p_holm at n=8 is 0.03125 for k=4, 0.015625 for k=2). Development cohort (n = 8, NOT confirmatory) is shown strictly as exploratory reference; v4-NoRec was post-hoc, chosen on development data (no Holm adjustment). Error bars are saved 95% percentile bootstrap CIs for the mean (B = 10,000, seed = 7, resampling whole sequences). Sources: task3/task3_seq_stats.csv, task5/task5_confirmatory_stats.csv, task6_dev_vs_unseen/per_sequence_all16_descriptive.csv.

### `fig2_forest_task3_dev_ablations` — Task 3 Development-Cohort (n=8) Safe-Sel v4 (Full) Baselines & Exploratory Ablations
> Cohort note: ALL 8 sequences shown here are DEVELOPMENT DATA (NOT confirmatory). Exploratory ablations (A1–A7, Holm k = 7) cannot achieve p_holm < 0.05 at n = 8 (minimum possible p_holm = 0.0547); effect sizes and 95% bootstrap CIs (B = 10,000, seed = 7) are descriptive only, with no ablation claimed as a win or strong evidence. *A4 marks the recovery-window ablation that motivated post-hoc v4-NoRec before Task 5 preregistration (which reversed sign on unseen data). Source: results/v2/task3/task3_seq_stats.csv.

### `fig3_slope_dev_vs_unseen_key_pairs` — Per-Sequence Paired Slope Charts: Dev (n=8) vs. Unseen (n=8) on Key Reversals & Drivers
> Cohort note: Top row = development cohort (n = 8, NOT confirmatory; v4-NoRec post-hoc, chosen on dev data). Bottom row = unseen confirmatory holdout (n = 8, tag prereg-task5-v1). Each line is one sequence's 9-asymmetric-condition mean. Y-axes are shared vertically per column to expose cohort-level shifts. No p-values are computed here; shows single-sequence drivers (e.g., dev def_rand_0b & oneTag_r0 for recovery window; dev cirObs_r0 vs. unseen def_zig_1 for Soft+Gate+Het; unseen def_zig_1 & def_zig_2 for cf_iso_leak_rmse). Source: results/v2/task6_dev_vs_unseen/per_sequence_all16_descriptive.csv.

### `fig4_slope_all5_methods_profiles` — All-5-Method Per-Sequence Profile Slope Charts (Dev n=8 vs. Unseen n=8)
> Cohort note: Top row = development cohort (n = 8, NOT confirmatory; *v4-NoRec post-hoc, chosen on dev data). Bottom row = unseen confirmatory holdout (n = 8, tag prereg-task5-v1). Each colored curve shows one sequence's 9-asymmetric-condition mean; shared y-axes per column allow direct visual comparison across cohorts. Combined n = 16 descriptive pooling is not tested statistically. Independent VO has cf_iso_leak_rmse = 0 identically by construction. Source: results/v2/task6_dev_vs_unseen/per_sequence_all16_descriptive.csv.

### `fig5_heatmap_unseen_conditions` — Unseen Cohort (n=8, prereg-task5-v1) Condition-Wise Heatmaps (11 Conditions x 5 Methods)
> Cohort note: UNSEEN COHORT ONLY (n = 8 sequences, tag prereg-task5-v1). Condition-wise rows are descriptive breakdowns (no per-condition p-values; confirmatory inference ran solely on sequence-level 9-fault means). Top two rows above the thick line are clean sanity conditions excluded from confirmatory tests. Boxed bold numbers mark the lowest value among fused methods per row (Panel C excludes Independent VO, which is 0.000 by construction; clean rows are 0.000 by definition). Source: results/v2/task5/task5_condition_means.csv.

### `fig6_heatmap_dev_vs_unseen_and_gaps` — Condition-Wise Dev vs. Unseen AggRMSE & Unseen Recovery/Leakage Gap Heatmaps
> Cohort note: Panel A (if shown) = development cohort (n = 8, NOT confirmatory; parsed via direct-wide task3_key_methods_by_cond.csv (55/55 cells populated)). Unseen panels = prereg-task5-v1 holdout (n = 8); condition-wise values and pairwise gaps are strictly descriptive (no per-condition p-values). Note 'rec=' gives mean Safe-Sel v4 (Full) recovery-window steps per run; mild_fog_lowlight triggers the most recovery steps (271) yet favors v4-NoRec on AggRMSE (−0.080 m), whereas camera_blackout, depth_fog, motion_blur, and intermittent_fog favor Full. Sources: task3/task3_key_methods_by_cond.csv; task5/task5_condition_means.csv; task6_dev_vs_unseen/task5_cond_gap_diag.csv.

