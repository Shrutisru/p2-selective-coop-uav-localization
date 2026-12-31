# Task 5 Confirmatory Evaluation Summary (Unseen MILUV Cohort, N = 8)
**HEAD:** `88b835a` (`prereg-task5-v1`) | **Runs:** `440` (`8 seqs x 11 conds x 5 methods`) | **Elapsed:** `690.9s`
Sign convention: `d_s = metric(v4-NoRec)_s - metric(B)_s`; `d_s < 0` favors `v4-NoRec`.

## 1. Confirmatory Tests (Holm-Adjusted Exact Two-Sided Wilcoxon)
| family | metric | method_b | mean_a | mean_b | mean_diff | median_diff | ci95_lo | ci95_hi | wins | losses | ties | w_stat | p_exact | p_holm | sig_005 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary_agg_rmse_k4 | agg_rmse | Safe-Sel v4 (Full) | 1.7348 | 1.7117 | +0.0231 | +0.0189 | +0.0071 | +0.0420 | 1 | 7 | 0 | 3.0000 | 0.039062 | 0.078125 | False |
| primary_agg_rmse_k4 | agg_rmse | Soft-Weighted +AsymGate +Het | 1.7348 | 1.7147 | +0.0201 | -0.0147 | -0.0172 | +0.0623 | 5 | 3 | 0 | 15.0000 | 0.742188 | 0.742188 | False |
| primary_agg_rmse_k4 | agg_rmse | Equal+AsymGate (NoVis) | 1.7348 | 1.8761 | -0.1413 | -0.1401 | -0.2156 | -0.0659 | 7 | 1 | 0 | 2.0000 | 0.023438 | 0.070312 | False |
| primary_agg_rmse_k4 | agg_rmse | Independent VO | 1.7348 | 1.9959 | -0.2610 | -0.2381 | -0.3661 | -0.1570 | 8 | 0 | 0 | 0.0000 | 0.007812 | 0.031250 | True |
| secondary_k2 | abs_pr3_err | Soft-Weighted +AsymGate +Het | 1.0526 | 1.8660 | -0.8134 | -0.8201 | -1.0393 | -0.5875 | 8 | 0 | 0 | 0.0000 | 0.007812 | 0.015625 | True |
| secondary_k2 | cf_iso_leak_rmse | Soft-Weighted +AsymGate +Het | 0.5333 | 0.4280 | +0.1053 | +0.0954 | +0.0437 | +0.1718 | 1 | 7 | 0 | 2.0000 | 0.023438 | 0.023438 | True |

## 2. Method Means Over 8 Unseen Sequences (9 Asymmetric Faults)
| method | agg_rmse | abs_pr3_err | cf_iso_leak_rmse | drop_deg_leak_rmse_pers7 | drop_deg_leak_max_pers7 | cf_peer_rmse_delta | anees_peer | cov95_peer | n_psd_clips | min_eig_raw | uwb_rej |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4-NoRec | 1.7348 | 1.0526 | 0.5333 | 0.2235 | 0.4860 | 0.1220 | 100.4041 | 0.2691 | 0.0000 | 0.0010 | 360.9028 |
| Safe-Sel v4 (Full) | 1.7117 | 1.1077 | 0.5326 | 0.2221 | 0.6059 | 0.1067 | 83.6156 | 0.2917 | 0.0000 | 0.0010 | 316.2500 |
| Soft-Weighted +AsymGate +Het | 1.7147 | 1.8660 | 0.4280 | 0.2177 | 0.5318 | 0.0668 | 55.4891 | 0.3787 | 0.0000 | 0.0017 | 320.1250 |
| Equal+AsymGate (NoVis) | 1.8761 | 0.2923 | 0.7345 | 0.6618 | 1.2330 | 0.3259 | 100.7508 | 0.1541 | 0.0000 | 0.0015 | 888.7639 |
| Independent VO | 1.9959 | 0.3597 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 33.2625 | 0.4575 | 0.0000 | 0.0025 | 0.0000 |

## 3. Per-Sequence Mean AggRMSE (9 Asymmetric Faults)
| seq | v4-NoRec | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | Equal+AsymGate (NoVis) | Independent VO |
| --- | --- | --- | --- | --- | --- |
| cir_3_random3_1 | 1.5740 | 1.5590 | 1.5881 | 1.5887 | 1.6521 |
| cir_3_random3_2 | 1.5548 | 1.5692 | 1.5700 | 1.6369 | 1.7675 |
| default_3_random2_0 | 1.6242 | 1.5940 | 1.6467 | 1.8956 | 2.0018 |
| default_3_random3_0b | 1.3660 | 1.3299 | 1.2752 | 1.5514 | 1.8465 |
| default_3_random3_1 | 1.3412 | 1.3185 | 1.3722 | 1.5728 | 1.5911 |
| default_3_random3_2 | 1.4639 | 1.3873 | 1.4148 | 1.5586 | 1.6901 |
| default_3_zigzag_1 | 2.1446 | 2.1356 | 2.0159 | 2.4214 | 2.5856 |
| default_3_zigzag_2 | 2.8099 | 2.8002 | 2.8349 | 2.7832 | 2.8321 |

## 4. Per-Sequence Paired Differences (v4-NoRec minus Comparator)
| seq | d_agg_vs_full | d_agg_vs_soft | d_agg_vs_chi2 | d_agg_vs_ind | d_abspr3_vs_soft | d_cfleak_vs_soft |
| --- | --- | --- | --- | --- | --- | --- |
| cir_3_random3_1 | +0.0150 | -0.0141 | -0.0147 | -0.0782 | -0.3640 | +0.0191 |
| cir_3_random3_2 | -0.0145 | -0.0153 | -0.0821 | -0.2127 | -0.3587 | -0.0389 |
| default_3_random2_0 | +0.0302 | -0.0225 | -0.2714 | -0.3777 | -1.3257 | +0.0924 |
| default_3_random3_0b | +0.0361 | +0.0908 | -0.1855 | -0.4805 | -0.8294 | +0.0984 |
| default_3_random3_1 | +0.0227 | -0.0310 | -0.2316 | -0.2500 | -0.8108 | +0.0628 |
| default_3_random3_2 | +0.0766 | +0.0491 | -0.0947 | -0.2262 | -0.7618 | +0.1226 |
| default_3_zigzag_1 | +0.0090 | +0.1287 | -0.2768 | -0.4411 | -1.2044 | +0.2483 |
| default_3_zigzag_2 | +0.0097 | -0.0250 | +0.0267 | -0.0222 | -0.8525 | +0.2380 |

## 5. Condition-Wise Mean AggRMSE (All 11 Conditions)
| cond | v4-NoRec | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | Equal+AsymGate (NoVis) | Independent VO |
| --- | --- | --- | --- | --- | --- |
| clean | 0.8706 | 0.8645 | 0.8547 | 0.8849 | 1.0134 |
| clean+uwb_nlos10 | 0.8733 | 0.8586 | 0.8521 | 0.8836 | 1.0134 |
| severe_fog | 1.6426 | 1.6456 | 1.6407 | 1.8529 | 1.8670 |
| depth_fog | 1.7625 | 1.6832 | 1.6538 | 2.0381 | 2.1858 |
| mild_fog_lowlight | 1.1798 | 1.2601 | 1.2012 | 1.2475 | 1.3580 |
| motion_blur | 1.4223 | 1.3443 | 1.3741 | 1.3964 | 1.4636 |
| intermittent_fog | 1.9359 | 1.8898 | 1.8559 | 2.2823 | 2.4781 |
| camera_blackout | 1.9492 | 1.8555 | 1.8523 | 2.1915 | 2.4547 |
| two_agent_fog | 2.3130 | 2.3001 | 2.4456 | 2.1737 | 2.4218 |
| severe_fog+uwb_nlos10 | 1.6803 | 1.6918 | 1.6766 | 1.8506 | 1.8670 |
| severe_fog+uwb_nlos_burst | 1.7276 | 1.7350 | 1.7323 | 1.8516 | 1.8670 |

## 6. Condition-Wise Mean cf_iso_leak_rmse (All 11 Conditions)
| cond | v4-NoRec | Safe-Sel v4 (Full) | Soft-Weighted +AsymGate +Het | Equal+AsymGate (NoVis) | Independent VO |
| --- | --- | --- | --- | --- | --- |
| clean | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| clean+uwb_nlos10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| severe_fog | 0.4687 | 0.4961 | 0.4071 | 0.7947 | 0.0000 |
| depth_fog | 0.5386 | 0.4818 | 0.4280 | 0.7945 | 0.0000 |
| mild_fog_lowlight | 0.4460 | 0.4382 | 0.3181 | 0.4559 | 0.0000 |
| motion_blur | 0.5831 | 0.5647 | 0.4892 | 0.5466 | 0.0000 |
| intermittent_fog | 0.6446 | 0.5949 | 0.4312 | 0.9134 | 0.0000 |
| camera_blackout | 0.6670 | 0.7030 | 0.5026 | 0.7559 | 0.0000 |
| two_agent_fog | 0.5614 | 0.5957 | 0.5433 | 0.8555 | 0.0000 |
| severe_fog+uwb_nlos10 | 0.4731 | 0.4903 | 0.3584 | 0.7830 | 0.0000 |
| severe_fog+uwb_nlos_burst | 0.4174 | 0.4284 | 0.3740 | 0.7109 | 0.0000 |

## 7. Run-Level Descriptive Distribution (72 runs/method, NO p-values)
| method | metric | n_runs | mean | std | median | iqr | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4-NoRec | agg_rmse | 72 | 1.7348 | 0.5935 | 1.6416 | 0.8591 | 0.7322 | 3.2740 |
| v4-NoRec | abs_pr3_err | 72 | 1.0526 | 1.0674 | 0.6230 | 1.6231 | 0.0078 | 3.6049 |
| v4-NoRec | cf_iso_leak_rmse | 72 | 0.5333 | 0.3765 | 0.3937 | 0.4898 | 0.1208 | 1.7066 |
| Safe-Sel v4 (Full) | agg_rmse | 72 | 1.7117 | 0.5910 | 1.6118 | 0.8412 | 0.8446 | 3.2918 |
| Safe-Sel v4 (Full) | abs_pr3_err | 72 | 1.1077 | 1.0250 | 0.7238 | 1.4861 | 0.0122 | 3.3810 |
| Safe-Sel v4 (Full) | cf_iso_leak_rmse | 72 | 0.5326 | 0.4009 | 0.3775 | 0.5073 | 0.1706 | 1.7655 |
| Soft-Weighted +AsymGate +Het | agg_rmse | 72 | 1.7147 | 0.6034 | 1.6265 | 0.7632 | 0.8020 | 3.5803 |
| Soft-Weighted +AsymGate +Het | abs_pr3_err | 72 | 1.8660 | 1.5154 | 1.4693 | 2.0023 | 0.1178 | 4.8842 |
| Soft-Weighted +AsymGate +Het | cf_iso_leak_rmse | 72 | 0.4280 | 0.2816 | 0.3135 | 0.3386 | 0.1651 | 1.6481 |
| Equal+AsymGate (NoVis) | agg_rmse | 72 | 1.8761 | 0.6411 | 1.7762 | 0.9454 | 0.8556 | 3.5569 |
| Equal+AsymGate (NoVis) | abs_pr3_err | 72 | 0.2923 | 0.2482 | 0.2372 | 0.5269 | 0.0009 | 0.7373 |
| Equal+AsymGate (NoVis) | cf_iso_leak_rmse | 72 | 0.7345 | 0.4502 | 0.6221 | 0.5866 | 0.1304 | 1.8687 |
| Independent VO | agg_rmse | 72 | 1.9959 | 0.6980 | 1.8976 | 1.1766 | 0.9158 | 4.3049 |
| Independent VO | abs_pr3_err | 72 | 0.3597 | 0.3185 | 0.3244 | 0.7016 | 0.0003 | 0.7724 |
| Independent VO | cf_iso_leak_rmse | 72 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 8. Per-Sequence Frozen Calibration Diagnostics
| seq | dur_s | n_uwb_cal | n_uwb_hold | uwb_sigma | vo_sigma | uwb_var_geom | uwb_var_rf_mean | uwb_het_coef_std | uwb_het_coef_negfpp | cv_alpha | cv_sig_a | cv_v0 | clean_vo_hold_rmse_ifo001 | clean_vo_hold_rmse_ifo002 | clean_vo_hold_rmse_ifo003 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cir_3_random3_1 | 197.0900 | 74 | 219 | 0.3295 | 0.0080 | 0.0742 | 0.0343 | 0.0719 | 0.3061 | 0.9800 | 0.4788 | 0.3153 | 0.5240 | 0.5375 | 0.6716 |
| cir_3_random3_2 | 204.0200 | 81 | 230 | 0.3044 | 0.0080 | 0.0687 | 0.0239 | 0.0161 | 0.4301 | 0.9800 | 0.5170 | 0.2991 | 0.5473 | 0.7339 | 1.0399 |
| default_3_random2_0 | 205.7200 | 1770 | 5065 | 0.2975 | 0.0080 | 0.0607 | 0.0278 | 0.1185 | 0.3874 | 0.9730 | 0.4524 | 0.2500 | 0.4904 | 0.7121 | 0.7572 |
| default_3_random3_0b | 219.7200 | 1842 | 5377 | 0.2949 | 0.0080 | 0.0607 | 0.0262 | 0.0000 | 0.1793 | 0.9800 | 0.2684 | 0.2500 | 0.4874 | 0.7508 | 0.6062 |
| default_3_random3_1 | 206.0700 | 1776 | 5054 | 0.3092 | 0.0080 | 0.0642 | 0.0314 | 0.2736 | 0.0789 | 0.9800 | 0.3873 | 0.2890 | 0.9914 | 0.6535 | 0.7528 |
| default_3_random3_2 | 203.4800 | 1561 | 4563 | 0.3179 | 0.0080 | 0.0661 | 0.0350 | 0.2086 | 0.1434 | 0.9800 | 0.5119 | 0.3001 | 0.7972 | 0.4126 | 0.7213 |
| default_3_zigzag_1 | 279.4900 | 2260 | 6895 | 0.2990 | 0.0080 | 0.0594 | 0.0300 | 0.1706 | 0.3427 | 0.9800 | 0.3027 | 0.2500 | 1.9501 | 2.1055 | 0.7117 |
| default_3_zigzag_2 | 274.5900 | 2158 | 5975 | 0.3058 | 0.0080 | 0.0625 | 0.0310 | 0.2022 | 0.3471 | 0.9800 | 0.4050 | 0.2500 | 3.6840 | 1.0915 | 0.6803 |
