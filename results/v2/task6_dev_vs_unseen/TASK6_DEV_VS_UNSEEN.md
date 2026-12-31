# Task 6 (Post-Hoc, Read-Only): Dev vs. Unseen Cohort Comparison & Saved-CSV Diagnostics
**Repo HEAD:** `79efc5d` (`8/8` frozen SHA-256 hashes verified) | **Zero reruns, zero tuning, zero new p-values.**

## 1. Cohort Comparison: Dev (`n = 8`) vs. Unseen (`n = 8`) vs. Combined (`n = 16`, Descriptive Only)
*Table 1 caption:* Sequence means over the 9 asymmetric fault conditions. Development cohort (`n = 8` development sequences) is NOT confirmatory; unseen cohort (`n = 8`) is the preregistered `prereg-task5-v1` holdout; combined (`n = 16`) is strictly descriptive/supplementary with NO confirmatory p-values. `v4-NoRec` is post-hoc, chosen on development data. (`SoftG_*` in `task3_per_sequence.csv` omits `+Het` and is excluded from this 5-method comparison.)
| method | dev_agg | unseen_agg | all16_agg | dev_abs_pr3 | unseen_abs_pr3 | all16_abs_pr3 | dev_cf_leak | unseen_cf_leak | all16_cf_leak | unseen_anees | unseen_cov95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4-NoRec (post-hoc, dev-chosen) | 1.4039 | 1.7348 | 1.5693 | 1.2335 | 1.0526 | 1.1430 | 0.4349 | 0.5333 | 0.4841 | 100.4041 | 0.2691 |
| Safe-Sel v4 (Full) | 1.4310 | 1.7117 | 1.5714 | 1.2771 | 1.1077 | 1.1924 | 0.4888 | 0.5326 | 0.5107 | 83.6156 | 0.2917 |
| Soft-Weighted +AsymGate +Het | 1.4107 | 1.7147 | 1.5627 | 2.2734 | 1.8660 | 2.0697 | 0.4271 | 0.4280 | 0.4276 | 55.4891 | 0.3787 |
| Equal+AsymGate (NoVis) | 1.5715 | 1.8761 | 1.7238 | 0.2753 | 0.2923 | 0.2838 | 0.5609 | 0.7345 | 0.6477 | 100.7508 | 0.1541 |
| Independent VO | 1.6366 | 1.9959 | 1.8162 | 0.3377 | 0.3597 | 0.3487 | 0.0000 | 0.0000 | 0.0000 | 33.2625 | 0.4575 |

*Dev column sources:* `{'agg_rmse': 'task3_per_sequence.csv:*_Agg', 'abs_pr3_err': 'task3_per_sequence.csv:*_PR3m1', 'cf_iso_leak_rmse': 'task3_per_sequence.csv:*_cfIso', 'drop_deg_leak_rmse': 'task3_seq_means_all22.csv:drop_deg_leak_rmse', 'cf_peer_rmse_delta': 'task3_seq_means_all22.csv:cf_peer_rmse_delta', 'anees_peer': 'N/A (not present for all 5x8 in all22)', 'cov95_peer': 'N/A (not present for all 5x8 in all22)', 'uwb_rej': 'N/A (not present for all 5x8 in all22)', 'n_psd_clips': 'N/A (not present for all 5x8 in all22)'}`

## 2. Paired Differences Across Cohorts (A minus B; Descriptive, NO New p-Values)
*Table 2 caption:* Negative differences favor `method_a` (lower is better on all metrics). Development cohort (`n = 8` development sequences) is NOT confirmatory; combined (`n = 16`) is descriptive/supplementary ONLY (no p-values).
| cohort | metric | method_a | method_b | n | mean_diff | median_diff | n_lt0_favor_a | n_gt0_favor_b | n_eq0 | min_diff | max_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_n8 | agg_rmse | v4-NoRec | Safe-Sel v4 (Full) | 8 | -0.0272 | -0.0038 | 5 | 3 | 0 | -0.1211 | +0.0487 |
| dev_n8 | agg_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | -0.0068 | +0.0211 | 2 | 6 | 0 | -0.1950 | +0.0722 |
| dev_n8 | agg_rmse | v4-NoRec | Equal+AsymGate (NoVis) | 8 | -0.1677 | -0.1962 | 7 | 1 | 0 | -0.4261 | +0.1455 |
| dev_n8 | agg_rmse | v4-NoRec | Independent VO | 8 | -0.2327 | -0.2742 | 8 | 0 | 0 | -0.4222 | -0.0088 |
| dev_n8 | agg_rmse | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 8 | +0.0203 | +0.0212 | 1 | 7 | 0 | -0.1358 | +0.1403 |
| dev_n8 | agg_rmse | Safe-Sel v4 (Full) | Equal+AsymGate (NoVis) | 8 | -0.1405 | -0.1773 | 6 | 2 | 0 | -0.4327 | +0.1319 |
| dev_n8 | agg_rmse | Safe-Sel v4 (Full) | Independent VO | 8 | -0.2056 | -0.1998 | 8 | 0 | 0 | -0.4169 | -0.0224 |
| dev_n8 | abs_pr3_err | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | -1.0399 | -0.9115 | 8 | 0 | 0 | -2.3507 | -0.3640 |
| dev_n8 | cf_iso_leak_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | +0.0078 | +0.0071 | 4 | 4 | 0 | -0.1108 | +0.1250 |
| dev_n8 | abs_pr3_err | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 8 | -0.9963 | -0.8946 | 8 | 0 | 0 | -2.2693 | -0.3278 |
| dev_n8 | cf_iso_leak_rmse | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 8 | +0.0617 | +0.0561 | 1 | 7 | 0 | -0.0026 | +0.1221 |
| unseen_n8 | agg_rmse | v4-NoRec | Safe-Sel v4 (Full) | 8 | +0.0231 | +0.0189 | 1 | 7 | 0 | -0.0145 | +0.0766 |
| unseen_n8 | agg_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | +0.0201 | -0.0147 | 5 | 3 | 0 | -0.0310 | +0.1287 |
| unseen_n8 | agg_rmse | v4-NoRec | Equal+AsymGate (NoVis) | 8 | -0.1413 | -0.1401 | 7 | 1 | 0 | -0.2768 | +0.0267 |
| unseen_n8 | agg_rmse | v4-NoRec | Independent VO | 8 | -0.2610 | -0.2381 | 8 | 0 | 0 | -0.4805 | -0.0222 |
| unseen_n8 | agg_rmse | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 8 | -0.0030 | -0.0283 | 6 | 2 | 0 | -0.0537 | +0.1196 |
| unseen_n8 | agg_rmse | Safe-Sel v4 (Full) | Equal+AsymGate (NoVis) | 8 | -0.1644 | -0.1965 | 7 | 1 | 0 | -0.3016 | +0.0170 |
| unseen_n8 | agg_rmse | Safe-Sel v4 (Full) | Independent VO | 8 | -0.2842 | -0.2877 | 8 | 0 | 0 | -0.5166 | -0.0319 |
| unseen_n8 | abs_pr3_err | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | -0.8134 | -0.8201 | 8 | 0 | 0 | -1.3257 | -0.3587 |
| unseen_n8 | cf_iso_leak_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | +0.1053 | +0.0954 | 1 | 7 | 0 | -0.0389 | +0.2483 |
| unseen_n8 | abs_pr3_err | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 8 | -0.7584 | -0.7573 | 8 | 0 | 0 | -1.1996 | -0.3273 |
| unseen_n8 | cf_iso_leak_rmse | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 8 | +0.1046 | +0.0817 | 2 | 6 | 0 | -0.0181 | +0.4086 |
| combined_n16_desc | agg_rmse | v4-NoRec | Safe-Sel v4 (Full) | 16 | -0.0020 | +0.0093 | 6 | 10 | 0 | -0.1211 | +0.0766 |
| combined_n16_desc | agg_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 16 | +0.0066 | +0.0176 | 7 | 9 | 0 | -0.1950 | +0.1287 |
| combined_n16_desc | agg_rmse | v4-NoRec | Equal+AsymGate (NoVis) | 16 | -0.1545 | -0.1614 | 14 | 2 | 0 | -0.4261 | +0.1455 |
| combined_n16_desc | agg_rmse | v4-NoRec | Independent VO | 16 | -0.2469 | -0.2496 | 16 | 0 | 0 | -0.4805 | -0.0088 |
| combined_n16_desc | agg_rmse | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 16 | +0.0087 | +0.0167 | 7 | 9 | 0 | -0.1358 | +0.1403 |
| combined_n16_desc | agg_rmse | Safe-Sel v4 (Full) | Equal+AsymGate (NoVis) | 16 | -0.1524 | -0.1787 | 13 | 3 | 0 | -0.4327 | +0.1319 |
| combined_n16_desc | agg_rmse | Safe-Sel v4 (Full) | Independent VO | 16 | -0.2449 | -0.2367 | 16 | 0 | 0 | -0.5166 | -0.0224 |
| combined_n16_desc | abs_pr3_err | v4-NoRec | Soft-Weighted +AsymGate +Het | 16 | -0.9267 | -0.8410 | 16 | 0 | 0 | -2.3507 | -0.3587 |
| combined_n16_desc | cf_iso_leak_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 16 | +0.0566 | +0.0502 | 5 | 11 | 0 | -0.1108 | +0.2483 |
| combined_n16_desc | abs_pr3_err | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 16 | -0.8773 | -0.7924 | 16 | 0 | 0 | -2.2693 | -0.3273 |
| combined_n16_desc | cf_iso_leak_rmse | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | 16 | +0.0831 | +0.0731 | 3 | 13 | 0 | -0.0181 | +0.4086 |

## 3. Per-Sequence Mean AggRMSE — All 16 Sequences (9 Asymmetric Faults)
*Table 3a caption:* Rows with `cohort=dev` are development data (`n = 8`, NOT confirmatory); rows with `cohort=unseen` are unseen holdout data (`n = 8`, `prereg-task5-v1`). Combined listing is descriptive only to expose single-sequence drivers.
| cohort | seq | v4-NoRec | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | Equal+AsymGate (NoVis) | Independent VO |
| --- | --- | --- | --- | --- | --- | --- |
| dev | cirObstacles_3_random_0 | 1.6145 | 1.6737 | 1.8095 | 1.6579 | 1.7084 |
| dev | cir_3_random3_0 | 1.6295 | 1.6318 | 1.6130 | 1.6690 | 1.6956 |
| dev | default_3_movingTriangle_0b | 1.0632 | 1.0145 | 0.9910 | 1.2005 | 1.3125 |
| dev | default_3_random_0 | 0.8603 | 0.8537 | 0.8369 | 1.2864 | 1.2628 |
| dev | default_3_random_0b | 1.0964 | 1.2175 | 1.2010 | 1.4147 | 1.4165 |
| dev | default_3_zigzag_0 | 2.3784 | 2.3648 | 2.3063 | 2.2329 | 2.3872 |
| dev | noAprilTags_3_random3_2b | 1.5032 | 1.5085 | 1.4845 | 1.7584 | 1.9254 |
| dev | oneTagPerRobot_3_random_0 | 1.0853 | 1.1837 | 1.0434 | 1.3524 | 1.3844 |
| unseen | cir_3_random3_1 | 1.5740 | 1.5590 | 1.5881 | 1.5887 | 1.6521 |
| unseen | cir_3_random3_2 | 1.5548 | 1.5692 | 1.5700 | 1.6369 | 1.7675 |
| unseen | default_3_random2_0 | 1.6242 | 1.5940 | 1.6467 | 1.8956 | 2.0018 |
| unseen | default_3_random3_0b | 1.3660 | 1.3299 | 1.2752 | 1.5514 | 1.8465 |
| unseen | default_3_random3_1 | 1.3412 | 1.3185 | 1.3722 | 1.5728 | 1.5911 |
| unseen | default_3_random3_2 | 1.4639 | 1.3873 | 1.4148 | 1.5586 | 1.6901 |
| unseen | default_3_zigzag_1 | 2.1446 | 2.1356 | 2.0159 | 2.4214 | 2.5856 |
| unseen | default_3_zigzag_2 | 2.8099 | 2.8002 | 2.8349 | 2.7832 | 2.8321 |

*Table 3b caption:* Per-sequence `cf_iso_leak_rmse` across all 16 sequences (`cohort=dev`: development data, NOT confirmatory; `cohort=unseen`: `prereg-task5-v1` holdout). Descriptive only.
| cohort | seq | v4-NoRec | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | Equal+AsymGate (NoVis) | Independent VO |
| --- | --- | --- | --- | --- | --- | --- |
| dev | cirObstacles_3_random_0 | 0.1410 | 0.1487 | 0.1513 | 0.1512 | 0.0000 |
| dev | cir_3_random3_0 | 0.2259 | 0.2470 | 0.2015 | 0.3257 | 0.0000 |
| dev | default_3_movingTriangle_0b | 0.6597 | 0.6210 | 0.5347 | 0.9116 | 0.0000 |
| dev | default_3_random_0 | 0.2688 | 0.2637 | 0.2311 | 0.5226 | 0.0000 |
| dev | default_3_random_0b | 0.2381 | 0.3469 | 0.3151 | 0.4651 | 0.0000 |
| dev | default_3_zigzag_0 | 0.9639 | 1.0967 | 0.9857 | 1.0304 | 0.0000 |
| dev | noAprilTags_3_random3_2b | 0.5365 | 0.5079 | 0.4412 | 0.6874 | 0.0000 |
| dev | oneTagPerRobot_3_random_0 | 0.4456 | 0.6785 | 0.5564 | 0.3933 | 0.0000 |
| unseen | cir_3_random3_1 | 0.2138 | 0.2032 | 0.1948 | 0.2981 | 0.0000 |
| unseen | cir_3_random3_2 | 0.2575 | 0.2782 | 0.2964 | 0.2932 | 0.0000 |
| unseen | default_3_random2_0 | 0.4726 | 0.3692 | 0.3802 | 0.8977 | 0.0000 |
| unseen | default_3_random3_0b | 0.4148 | 0.4003 | 0.3164 | 0.8241 | 0.0000 |
| unseen | default_3_random3_1 | 0.3927 | 0.4139 | 0.3299 | 0.5467 | 0.0000 |
| unseen | default_3_random3_2 | 0.4200 | 0.3769 | 0.2973 | 0.5681 | 0.0000 |
| unseen | default_3_zigzag_1 | 1.2034 | 1.3637 | 0.9551 | 1.5010 | 0.0000 |
| unseen | default_3_zigzag_2 | 0.8919 | 0.8552 | 0.6539 | 0.9471 | 0.0000 |

## 4. Saved Pre-Existing Test Records (Copied Verbatim, No Recomputation)

*Table 4a caption:* Development cohort (`n = 8` development sequences; NOT confirmatory; `v4-NoRec` post-hoc, chosen on development data) — copied verbatim from `results/v2/task3/task3_seq_stats.csv`.
| family | family_label | test_id | method_a | method_b | metric | n_seqs | mean_a | mean_b | mean_diff_a_minus_b | median_diff_a_minus_b | std_diff | boot_mean_ci_lo | boot_mean_ci_hi | boot_med_ci_lo | boot_med_ci_hi | wins_a_lt_b | losses_a_gt_b | ties_a_eq_b | w_plus | w_minus | w_stat | n_nonzero | has_ties | p_raw_exact | scipy_p_diff | n_holm_tests | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | Primary (Holm k=3, dev data n=8) | P1_v4_vs_SoftGateHet_AggRMSE | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | agg_rmse | 8 | 1.4310 | 1.4107 | 0.0203 | 0.0212 | 0.0759 | -0.0338 | 0.0657 | 0.0165 | 0.0585 | 1 | 7 | 0 | 29.0000 | 7.0000 | 7.0000 | 8 | False | 0.1484 | 0.0000 | 3 | 0.1484 |
| primary | Primary (Holm k=3, dev data n=8) | P2_v4_vs_Chi2Gate_AggRMSE | Safe-Sel v4 (Full) | Equal+AsymGate (NoVis) | agg_rmse | 8 | 1.4310 | 1.5715 | -0.1405 | -0.1773 | 0.1743 | -0.2538 | -0.0274 | -0.2499 | 0.0158 | 6 | 2 | 0 | 4.0000 | 32.0000 | 4.0000 | 8 | False | 0.0547 | 0.0000 | 3 | 0.1094 |
| primary | Primary (Holm k=3, dev data n=8) | P3_v4_vs_IndepVO_AggRMSE | Safe-Sel v4 (Full) | Independent VO | agg_rmse | 8 | 1.4310 | 1.6366 | -0.2056 | -0.1998 | 0.1593 | -0.3097 | -0.1043 | -0.4091 | -0.0347 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | 8 | False | 0.0078 | 0.0000 | 3 | 0.0234 |
| secondary | Secondary (Holm k=2, dev data n=8) | S1_v4_vs_SoftGateHet_absPR3m1 | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | abs_pr3_m1 | 8 | 1.2771 | 2.2734 | -0.9963 | -0.8946 | 0.6010 | -1.4275 | -0.6484 | -1.3566 | -0.5827 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | 8 | False | 0.0078 | 0.0000 | 2 | 0.0156 |
| secondary | Secondary (Holm k=2, dev data n=8) | S2_v4_vs_SoftGateHet_cfIso | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | cf_iso_leak_rmse | 8 | 0.4888 | 0.4271 | 0.0617 | 0.0561 | 0.0428 | 0.0338 | 0.0896 | 0.0319 | 0.1044 | 1 | 7 | 0 | 35.0000 | 1.0000 | 1.0000 | 8 | False | 0.0156 | 0.0000 | 2 | 0.0156 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A1_v4_vs_noCrossCovSever | Safe-Sel v4 (Full) | v4 - Cross-Cov Sever | agg_rmse | 8 | 1.4310 | 1.4364 | -0.0054 | -0.0006 | 0.0229 | -0.0218 | 0.0073 | -0.0140 | 0.0069 | 5 | 3 | 0 | 14.0000 | 22.0000 | 14.0000 | 8 | False | 0.6406 | 0.0000 | 7 | 1.0000 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A2_v4_vs_noDirectional | Safe-Sel v4 (Full) | v4 - Directional Update | agg_rmse | 8 | 1.4310 | 1.4348 | -0.0038 | 0.0055 | 0.0760 | -0.0585 | 0.0372 | -0.0281 | 0.0463 | 2 | 6 | 0 | 24.0000 | 12.0000 | 12.0000 | 8 | False | 0.4609 | 0.0000 | 7 | 1.0000 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A3_v4_vs_symChi2Gate | Safe-Sel v4 (Full) | v4 - Asym Gate (sym Chi2) | agg_rmse | 8 | 1.4310 | 1.4491 | -0.0181 | -0.0289 | 0.0807 | -0.0634 | 0.0412 | -0.0821 | 0.0164 | 6 | 2 | 0 | 11.0000 | 25.0000 | 11.0000 | 8 | False | 0.3828 | 0.0000 | 7 | 1.0000 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A4_v4_vs_noRecovery | Safe-Sel v4 (Full) | v4 - Recovery Window | agg_rmse | 8 | 1.4310 | 1.4039 | 0.0272 | 0.0038 | 0.0593 | -0.0094 | 0.0667 | -0.0136 | 0.0984 | 3 | 5 | 0 | 24.0000 | 12.0000 | 12.0000 | 8 | False | 0.4609 | 0.0000 | 7 | 1.0000 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A5_v4_vs_noMildDeg | Safe-Sel v4 (Full) | v4 - Mild-Deg Regime | agg_rmse | 8 | 1.4310 | 1.4948 | -0.0638 | -0.0546 | 0.0460 | -0.0963 | -0.0381 | -0.0792 | -0.0233 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | 8 | False | 0.0078 | 0.0000 | 7 | 0.0547 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A6_v4_vs_noObsSwitch | Safe-Sel v4 (Full) | v4 - Observability Switch | agg_rmse | 8 | 1.4310 | 1.4290 | 0.0020 | 0.0188 | 0.0704 | -0.0479 | 0.0427 | -0.0395 | 0.0548 | 3 | 5 | 0 | 22.0000 | 14.0000 | 14.0000 | 8 | False | 0.6406 | 0.0000 | 7 | 1.0000 |
| ablation_exploratory | Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed) | A7_v4_vs_noHetUWB | Safe-Sel v4 (Full) | v4 - Het UWB Noise | agg_rmse | 8 | 1.4310 | 1.4384 | -0.0073 | -0.0056 | 0.0109 | -0.0146 | -0.0006 | -0.0178 | -0.0014 | 7 | 1 | 0 | 6.0000 | 30.0000 | 6.0000 | 8 | False | 0.1094 | 0.0000 | 7 | 0.6562 |
| ablation_diag_uncounted | Uncounted threshold-width diagnostic (outside k=7 family) | AD1_v4_vs_sym4sigGate_uncounted | Safe-Sel v4 (Full) | v4 - Asym Gate (sym 4sig) | agg_rmse | 8 | 1.4310 | 1.5159 | -0.0848 | -0.0615 | 0.0757 | -0.1361 | -0.0396 | -0.1489 | -0.0211 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | 8 | False | 0.0078 | 0.0000 | 0 | N/A |
| posthoc_v4_norec | post-hoc, chosen on development data (exploratory, no Holm) | PH1_v4NoRec_vs_v4Full_AggRMSE | v4-NoRec | Safe-Sel v4 (Full) | agg_rmse | 8 | 1.4039 | 1.4310 | -0.0272 | -0.0038 | 0.0593 | -0.0667 | 0.0094 | -0.0984 | 0.0136 | 5 | 3 | 0 | 12.0000 | 24.0000 | 12.0000 | 8 | False | 0.4609 | 0.0000 | 0 | N/A |
| posthoc_v4_norec | post-hoc, chosen on development data (exploratory, no Holm) | PH2_v4NoRec_vs_SoftGateHet_AggRMSE | v4-NoRec | Soft-Weighted +AsymGate +Het | agg_rmse | 8 | 1.4039 | 1.4107 | -0.0068 | 0.0211 | 0.0941 | -0.0736 | 0.0464 | -0.1046 | 0.0721 | 2 | 6 | 0 | 21.0000 | 15.0000 | 15.0000 | 8 | False | 0.7422 | 0.0000 | 0 | N/A |
| posthoc_v4_norec | post-hoc, chosen on development data (exploratory, no Holm) | PH3_v4NoRec_vs_Chi2Gate_AggRMSE | v4-NoRec | Equal+AsymGate (NoVis) | agg_rmse | 8 | 1.4039 | 1.5715 | -0.1677 | -0.1962 | 0.1843 | -0.2826 | -0.0456 | -0.3183 | -0.0395 | 7 | 1 | 0 | 4.0000 | 32.0000 | 4.0000 | 8 | False | 0.0547 | 0.0000 | 0 | N/A |
| posthoc_v4_norec | post-hoc, chosen on development data (exploratory, no Holm) | PH4_v4NoRec_vs_IndepVO_AggRMSE | v4-NoRec | Independent VO | agg_rmse | 8 | 1.4039 | 1.6366 | -0.2327 | -0.2742 | 0.1578 | -0.3302 | -0.1290 | -0.4025 | -0.0661 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | 8 | False | 0.0078 | 0.0000 | 0 | N/A |
| posthoc_v4_norec | post-hoc, chosen on development data (exploratory, no Holm) | PH5_v4NoRec_vs_SoftGateHet_absPR3m1 | v4-NoRec | Soft-Weighted +AsymGate +Het | abs_pr3_m1 | 8 | 1.2335 | 2.2734 | -1.0399 | -0.9115 | 0.6196 | -1.4838 | -0.6840 | -1.4440 | -0.6126 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | 8 | False | 0.0078 | 0.0000 | 0 | N/A |
| posthoc_v4_norec | post-hoc, chosen on development data (exploratory, no Holm) | PH6_v4NoRec_vs_SoftGateHet_cfIso | v4-NoRec | Soft-Weighted +AsymGate +Het | cf_iso_leak_rmse | 8 | 0.4349 | 0.4271 | 0.0078 | 0.0071 | 0.0802 | -0.0446 | 0.0593 | -0.0770 | 0.0953 | 4 | 4 | 0 | 21.0000 | 15.0000 | 15.0000 | 8 | False | 0.7422 | 0.0000 | 0 | N/A |

*Table 4b caption:* Unseen confirmatory cohort (`n = 8` unseen sequences; `prereg-task5-v1`) — copied verbatim from `results/v2/task5/task5_confirmatory_stats.csv`.
| family | metric | method_a | method_b | n_eval | n_nonzero | mean_a | mean_b | mean_diff | median_diff | ci95_lo | ci95_hi | wins | losses | ties | w_plus | w_minus | w_stat | has_ties | scipy_p_diff | p_exact | p_holm | sig_005 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary_agg_rmse_k4 | agg_rmse | v4-NoRec | Safe-Sel v4 (Full) | 8 | 8 | 1.7348 | 1.7117 | +0.0231 | +0.0189 | +0.0071 | +0.0420 | 1 | 7 | 0 | 33.0000 | 3.0000 | 3.0000 | False | 0.0000 | 0.039062 | 0.078125 | False |
| primary_agg_rmse_k4 | agg_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | 8 | 1.7348 | 1.7147 | +0.0201 | -0.0147 | -0.0172 | +0.0623 | 5 | 3 | 0 | 21.0000 | 15.0000 | 15.0000 | False | 0.0000 | 0.742188 | 0.742188 | False |
| primary_agg_rmse_k4 | agg_rmse | v4-NoRec | Equal+AsymGate (NoVis) | 8 | 8 | 1.7348 | 1.8761 | -0.1413 | -0.1401 | -0.2156 | -0.0659 | 7 | 1 | 0 | 2.0000 | 34.0000 | 2.0000 | False | 0.0000 | 0.023438 | 0.070312 | False |
| primary_agg_rmse_k4 | agg_rmse | v4-NoRec | Independent VO | 8 | 8 | 1.7348 | 1.9959 | -0.2610 | -0.2381 | -0.3661 | -0.1570 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | False | 0.0000 | 0.007812 | 0.031250 | True |
| secondary_k2 | abs_pr3_err | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | 8 | 1.0526 | 1.8660 | -0.8134 | -0.8201 | -1.0393 | -0.5875 | 8 | 0 | 0 | 0.0000 | 36.0000 | 0.0000 | False | 0.0000 | 0.007812 | 0.015625 | True |
| secondary_k2 | cf_iso_leak_rmse | v4-NoRec | Soft-Weighted +AsymGate +Het | 8 | 8 | 0.5333 | 0.4280 | +0.1053 | +0.0954 | +0.0437 | +0.1718 | 1 | 7 | 0 | 34.0000 | 2.0000 | 2.0000 | False | 0.0000 | 0.023438 | 0.023438 | True |

*Table 4c caption:* UWB sigma audit for gated baselines on development cohort (`n = 8` development sequences; NOT confirmatory) — copied verbatim from `results/v2/task3/task3_uwb_sigma_audit.csv`.
| method | mode | uwb_sigma_used | gate_used |
| --- | --- | --- | --- |
| Equal-Weight UWB | equal_no_gate | uwb_sigma (homogeneous) | No (sym 4sig, div=2.0) |
| Equal-Weight +AsymGate | equal_no_gate | uwb_sigma (homogeneous) | Yes ([-4.0, 2.6], div=1.345) |
| Equal+Chi2-NIS (NoVis) | equal_nis_only | sig_het_cur (heteroscedastic) | No (sym Chi2 6.635, div=1.345) |
| Equal+AsymGate (NoVis) [Chi2+Gate] | equal_nis_only | sig_het_cur (heteroscedastic) | Yes ([-4.0, 2.6], div=1.345) |
| Cauchy M-Est (NoVis) | robust_cauchy_novis | sig_het_cur (heteroscedastic) | No (sym 10sig, Cauchy IRLS) |
| Cauchy M-Est +AsymGate | robust_cauchy_novis | sig_het_cur (heteroscedastic) | Yes ([-4.0, 2.6], Cauchy IRLS) |
| Split-CI (NoVis) | split_ci_novis | sig_het_cur (heteroscedastic) | No (sym 4sig, div=2.0) |
| Split-CI +AsymGate | split_ci_novis | sig_het_cur (heteroscedastic) | Yes ([-4.0, 2.6], div=1.345) |
| Soft-Weighted (Vis) | soft_weighted | uwb_sigma (homogeneous) | No (sym 4sig, div=2.0) |
| Soft-Weighted +AsymGate | soft_weighted | uwb_sigma (homogeneous) | Yes ([-4.0, 2.6], div=1.345) |
| Soft-Weighted +AsymGate +Het | soft_weighted | sig_het_cur (heteroscedastic) | Yes ([-4.0, 2.6], div=1.345) |
| Safe-Sel v4 (Full) | safe_sel_v4_oasa | sig_het_cur (heteroscedastic) | Yes ([-4.0, 2.6], div=1.345) |
| v4-NoRec | safe_sel_v4_oasa | sig_het_cur (heteroscedastic) | Yes ([-4.0, 2.6], div=1.345) |
| v4 - Het UWB Noise | safe_sel_v4_oasa | uwb_sigma (homogeneous) | Yes ([-4.0, 2.6], div=1.345) |

*Table 4d caption:* Development cohort run-level descriptive table (`72` runs/method = `8` dev sequences x `9` asymmetric faults; descriptive ONLY, NO p-values) — copied verbatim from `results/v2/task3/task3_descriptive_72runs.csv`.
| method | n_runs | agg_rmse_mean72 | agg_rmse_std72 | agg_rmse_med72 | agg_rmse_iqr72 | agg_rmse_min72 | agg_rmse_max72 | pr3_mean72 | abs_pr3_m1_mean72 | abs_pr3_m1_std72 | cf_iso_mean72 | cf_iso_std72 | cf_iso_med72 | drop_iso_mean72 | dpeer_cf_mean72 | clean_agg_rmse_mean8 | clean_nlos10_agg_rmse_mean8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Independent VO | 72 | 1.6366 | 0.6377 | 1.6818 | 0.7590 | 0.3648 | 3.0160 | 0.7156 | 0.3377 | 0.2924 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8611 | 0.8611 |
| Safe-Sel v4 (Full) | 72 | 1.4310 | 0.6740 | 1.4325 | 1.0405 | 0.3532 | 3.0498 | 2.2526 | 1.2771 | 1.1695 | 0.4888 | 0.3256 | 0.4077 | 0.2645 | 0.0321 | 0.7894 | 0.8137 |
| v4 - Cross-Cov Sever | 72 | 1.4364 | 0.6759 | 1.4479 | 1.0314 | 0.3727 | 3.0923 | 2.2464 | 1.2710 | 1.1617 | 0.5059 | 0.3403 | 0.4421 | 0.2727 | 0.0350 | 0.7928 | 0.8162 |
| v4 - Directional Update | 72 | 1.4348 | 0.6273 | 1.4094 | 0.9936 | 0.3902 | 2.9081 | 2.2817 | 1.3061 | 1.2070 | 0.5467 | 0.3321 | 0.4629 | 0.4640 | 0.0483 | 0.7889 | 0.8075 |
| v4 - Asym Gate (sym Chi2) | 72 | 1.4491 | 0.6635 | 1.4724 | 0.9807 | 0.3522 | 2.7282 | 2.2121 | 1.2421 | 1.1788 | 0.5569 | 0.4424 | 0.3875 | 0.2642 | -0.0366 | 0.8461 | 0.8713 |
| v4 - Asym Gate (sym 4sig) | 72 | 1.5159 | 0.6989 | 1.4593 | 1.1071 | 0.4052 | 3.0379 | 2.4689 | 1.4895 | 1.3315 | 0.5713 | 0.4239 | 0.4234 | 0.3419 | 0.0416 | 0.8170 | 0.8239 |
| v4 - Recovery Window | 72 | 1.4039 | 0.6749 | 1.3896 | 1.0837 | 0.3357 | 2.9246 | 2.2087 | 1.2335 | 1.2183 | 0.4349 | 0.3062 | 0.3702 | 0.2283 | 0.0543 | 0.7781 | 0.7871 |
| v4 - Mild-Deg Regime | 72 | 1.4948 | 0.6690 | 1.4697 | 1.0120 | 0.5800 | 3.1474 | 2.4732 | 1.4977 | 1.2466 | 0.5424 | 0.3851 | 0.3984 | 0.3015 | 0.0329 | 0.8022 | 0.8274 |
| v4 - Observability Switch | 72 | 1.4290 | 0.6714 | 1.4395 | 1.0263 | 0.3597 | 3.0523 | 2.5230 | 1.5230 | 1.2837 | 0.4741 | 0.3142 | 0.4118 | 0.2349 | 0.0316 | 0.7899 | 0.8144 |
| v4 - Het UWB Noise | 72 | 1.4384 | 0.6801 | 1.4444 | 1.0904 | 0.3534 | 3.0620 | 2.2521 | 1.2767 | 1.1698 | 0.4883 | 0.3213 | 0.4031 | 0.2794 | 0.0265 | 0.7945 | 0.7976 |
| Equal-Weight UWB | 72 | 1.6189 | 0.6168 | 1.5853 | 0.8577 | 0.3279 | 3.0904 | 0.8886 | 0.2406 | 0.1965 | 0.6888 | 0.4286 | 0.6920 | 0.7278 | 0.2700 | 0.7952 | 0.8045 |
| Equal-Weight +AsymGate | 72 | 1.5716 | 0.5999 | 1.5226 | 0.7858 | 0.3237 | 2.7253 | 0.8299 | 0.2761 | 0.2189 | 0.5547 | 0.3538 | 0.4941 | 0.5284 | 0.1939 | 0.7727 | 0.7772 |
| Equal+Chi2-NIS (NoVis) | 72 | 1.6251 | 0.6440 | 1.6158 | 0.8247 | 0.3238 | 3.0948 | 0.8181 | 0.2828 | 0.2227 | 0.5368 | 0.3447 | 0.4672 | 0.4870 | 0.1655 | 0.7869 | 0.8018 |
| Equal+AsymGate (NoVis) | 72 | 1.5715 | 0.5987 | 1.5257 | 0.7936 | 0.3236 | 2.7125 | 0.8307 | 0.2753 | 0.2189 | 0.5609 | 0.3565 | 0.5090 | 0.5327 | 0.1998 | 0.7694 | 0.7847 |
| Cauchy M-Est (NoVis) | 72 | 1.6215 | 0.5949 | 1.6422 | 0.8889 | 0.3265 | 2.6969 | 0.8800 | 0.2345 | 0.2034 | 0.7763 | 0.5158 | 0.7837 | 0.7913 | 0.3082 | 0.8017 | 0.7990 |
| Cauchy M-Est +AsymGate | 72 | 1.5717 | 0.6008 | 1.5197 | 0.7955 | 0.3235 | 2.7360 | 0.8175 | 0.2798 | 0.2249 | 0.5323 | 0.3491 | 0.4929 | 0.5064 | 0.1857 | 0.7696 | 0.7803 |
| Split-CI (NoVis) | 72 | 1.7571 | 0.6780 | 1.7796 | 1.1055 | 0.5091 | 3.2083 | 1.0465 | 0.2803 | 0.2415 | 1.0466 | 0.8188 | 1.0485 | 0.9850 | 0.3218 | 0.9362 | 1.0393 |
| Split-CI +AsymGate | 72 | 1.7536 | 0.6622 | 1.7750 | 1.0351 | 0.5144 | 2.9255 | 1.0354 | 0.2763 | 0.2439 | 1.0398 | 0.8233 | 1.0400 | 0.9871 | 0.3066 | 0.9457 | 1.0424 |
| Soft-Weighted (Vis) | 72 | 1.4470 | 0.6717 | 1.4201 | 0.9862 | 0.4363 | 3.1143 | 3.5298 | 2.5298 | 2.0360 | 0.5333 | 0.4646 | 0.3553 | 0.3120 | 0.0111 | 0.8186 | 0.8196 |
| Soft-Weighted +AsymGate | 72 | 1.4182 | 0.6559 | 1.3771 | 0.9765 | 0.4672 | 2.9927 | 3.2782 | 2.2782 | 1.8137 | 0.4215 | 0.2796 | 0.3181 | 0.2230 | 0.0174 | 0.7829 | 0.7950 |
| v4-NoRec | 72 | 1.4039 | 0.6749 | 1.3896 | 1.0837 | 0.3357 | 2.9246 | 2.2087 | 1.2335 | 1.2183 | 0.4349 | 0.3062 | 0.3702 | 0.2283 | 0.0543 | 0.7781 | 0.7871 |
| Soft-Weighted +AsymGate +Het | 72 | 1.4107 | 0.6574 | 1.3721 | 0.9442 | 0.4406 | 2.9899 | 3.2734 | 2.2734 | 1.8098 | 0.4271 | 0.2838 | 0.3686 | 0.2068 | 0.0183 | 0.7811 | 0.7959 |

## 5. Post-Hoc Diagnostic Slice from `task5_runs.csv` (Unseen Cohort, `n = 8`, Descriptive Only)
*Table 5a caption:* Recovery-window reversal (`v4-NoRec` minus `Safe-Sel v4 (Full)`), unseen cohort (`n = 8`, averaged over 9 asymmetric faults per sequence; descriptive only, no p-values).
| seq | d_agg_norec_minus_full | d_ifo003_norec_minus_full | d_peer_norec_minus_full | d_cfleak_norec_minus_full | full_n_rec_steps_mean | norec_uwb_rej_mean | full_uwb_rej_mean | d_uwb_rej |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cir_3_random3_1 | +0.0150 | +0.0208 | +0.0143 | +0.0106 | 92.8889 | 22.4444 | 20.2222 | +2.2 |
| cir_3_random3_2 | -0.0145 | -0.0277 | -0.0037 | -0.0208 | 103.8889 | 20.0000 | 18.3333 | +1.7 |
| default_3_random2_0 | +0.0302 | +0.0264 | +0.0441 | +0.1034 | 107.2222 | 355.3333 | 288.7778 | +66.6 |
| default_3_random3_0b | +0.0361 | +0.0473 | -0.0111 | +0.0145 | 125.7778 | 429.2222 | 345.8889 | +83.3 |
| default_3_random3_1 | +0.0227 | +0.0268 | +0.0157 | -0.0212 | 94.3333 | 279.3333 | 240.4444 | +38.9 |
| default_3_random3_2 | +0.0766 | +0.1190 | +0.0458 | +0.0430 | 104.2222 | 339.0000 | 292.7778 | +46.2 |
| default_3_zigzag_1 | +0.0090 | -0.0378 | +0.0191 | -0.1603 | 151.2222 | 552.3333 | 462.7778 | +89.6 |
| default_3_zigzag_2 | +0.0097 | -0.0034 | +0.0187 | +0.0367 | 139.3333 | 889.5556 | 860.7778 | +28.8 |

*Table 5b caption:* Peer-leakage decomposition (`v4-NoRec` minus `Soft-Weighted +AsymGate +Het`), unseen cohort (`n = 8`, averaged over 9 asymmetric faults per sequence; descriptive only, no p-values).
| seq | n_uwb_hold | d_cfleak_norec_minus_soft | norec_cfleak | soft_cfleak | d_cf_peer_rmse_delta | d_dropleak | d_ifo001 | d_ifo002 | norec_reg_cv | norec_reg_starved | norec_n_unobs | norec_uwb_rej | soft_uwb_rej |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cir_3_random3_1 | 219 | +0.0191 | 0.2138 | 0.1948 | +0.0290 | +0.0063 | +0.0296 | -0.0051 | 535.6667 | 493.6667 | 493.6667 | 22.4444 | 13.4444 |
| cir_3_random3_2 | 230 | -0.0389 | 0.2575 | 0.2964 | +0.0124 | +0.0039 | +0.0269 | +0.0329 | 572.0000 | 494.0000 | 494.0000 | 20.0000 | 13.0000 |
| default_3_random2_0 | 5065 | +0.0924 | 0.4726 | 0.3802 | +0.0220 | +0.0649 | +0.0328 | -0.0125 | 716.3333 | 352.4444 | 352.4444 | 355.3333 | 281.0000 |
| default_3_random3_0b | 5377 | +0.0984 | 0.4148 | 0.3164 | +0.1127 | +0.1190 | +0.0885 | +0.1394 | 777.8889 | 372.6667 | 372.6667 | 429.2222 | 346.0000 |
| default_3_random3_1 | 5054 | +0.0628 | 0.3927 | 0.3299 | +0.0556 | +0.0636 | +0.0434 | +0.0401 | 715.8889 | 353.1111 | 353.1111 | 279.3333 | 248.0000 |
| default_3_random3_2 | 4563 | +0.1226 | 0.4200 | 0.2973 | +0.0856 | +0.1220 | +0.1001 | -0.0090 | 699.3333 | 345.0000 | 345.0000 | 339.0000 | 271.2222 |
| default_3_zigzag_1 | 6895 | +0.2483 | 1.2034 | 0.9551 | +0.1405 | +0.0252 | +0.2936 | +0.1189 | 939.2222 | 503.4444 | 503.4444 | 552.3333 | 508.5556 |
| default_3_zigzag_2 | 5975 | +0.2380 | 0.8919 | 0.6539 | -0.0158 | +0.0834 | -0.0179 | -0.0341 | 924.4444 | 472.3333 | 472.3333 | 889.5556 | 879.7778 |

*Table 5c caption:* Condition-wise gaps across the 9 asymmetric faults, unseen cohort (`n = 8`; descriptive only, no p-values).
| cond | d_agg_norec_vs_full | d_ifo003_norec_vs_full | full_n_rec_steps | d_agg_norec_vs_soft | d_cfleak_norec_vs_soft | d_abspr3_norec_vs_soft | d_uwb_rej_norec_vs_full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| camera_blackout | +0.0937 | +0.1473 | 225.2500 | +0.0970 | +0.1644 | -0.2828 | +129.5 |
| depth_fog | +0.0793 | +0.0745 | 84.0000 | +0.1087 | +0.1106 | -1.0310 | +49.6 |
| intermittent_fog | +0.0462 | +0.1049 | 178.3750 | +0.0801 | +0.2134 | -0.4768 | +38.4 |
| mild_fog_lowlight | -0.0803 | -0.1688 | 271.3750 | -0.0214 | +0.1279 | -0.4168 | +74.8 |
| motion_blur | +0.0780 | +0.0792 | 218.0000 | +0.0482 | +0.0939 | -0.1084 | +63.8 |
| severe_fog | -0.0030 | -0.0161 | 15.5000 | +0.0019 | +0.0616 | -0.9034 | +3.0 |
| severe_fog+uwb_nlos10 | -0.0114 | -0.0246 | 15.5000 | +0.0037 | +0.1147 | -0.8551 | +7.4 |
| severe_fog+uwb_nlos_burst | -0.0074 | -0.0237 | 15.5000 | -0.0047 | +0.0433 | -0.9739 | +4.9 |
| two_agent_fog | +0.0129 | +0.0201 | 10.2500 | -0.1326 | +0.0181 | -2.2727 | +30.6 |
