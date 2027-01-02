# Q1 Reviewer Gap Report (`paper-v1` Phase 0 Audit)

**Manuscript:** *Selective Asymmetric Cooperative Localization for Multi-UAV Teams under Visual Degradation: A Preregistered Evaluation* (`paper/sn-article.tex`, `sn-jnl` class)
**Evidence baseline:** Branch `q1-v2-audit` (`381d45a`), tags `prereg-task5-v1` (`88b835a`) and `results-task5-v1` (`79efc5d`).
**Audit script:** `paper/scripts/check_numbers.py` (8/8 LF-normalized `PREREGISTRATION.md` SHA-256 hashes verified; 0 numeric mismatches across `table1.tex`, `table3.tex`, `table4.tex`, `table5.tex`, `table6.tex`, `table7.tex`, `table8.tex`–`table10.tex`).

---

## Ranked Rejection Risks (Hostile Q1 Reviewer Perspective)

### Rank 1 — CRITICAL (Desk-Reject / Immediate Technical Reject)
1. **Missing Abstract in Compiled PDF**
   - *Evidence:* `paper/sn-article.tex` line 87 comments out `\abstract{...}` inside `%% Abstract (sn-jnl uses \abstract{...}`. The compiled `paper/sn-article.pdf` has no abstract on Page 1.
   - *Effort:* Trivial (Phase 4).
2. **Severe Covariance Overconfidence (95% Coverage 15.4%–45.8%)**
   - *Evidence:* On unseen `n = 8`, clean-peer 95% $\chi^2$ coverage is `26.9%` (`v4-NoRec`, ANEES `100.40`), `29.2%` (`Safe-Sel v4 (Full)`, ANEES `83.62`), `37.9%` (`Soft-Weighted +AsymGate +Het`, ANEES `55.49`), `15.4%` (`Equal+AsymGate`, ANEES `100.75`), and `45.8%` (`Independent VO`, ANEES `33.26`) vs. ideal `95%` / ANEES `3.0`. Additionally, `vo_sigma` sits at its `0.0080 m` floor on all sequences.
   - *Reviewer objection:* A Kalman filter claiming safety and calibration cannot be 10–30x overconfident without a rigorous NEES/NIS diagnosis and a principled fix (or explicit reframing).
   - *Effort:* Medium–High (Phase 2 diagnosis + Phase 3 covariance-consistent redesign on new data).

### Rank 2 — MAJOR (Core Scientific Claims & Empirical Trade-offs)
3. **Null Primary Accuracy Gain & Reversed Peer-Isolation Leakage**
   - *Evidence (`results/v2/task5/task5_confirmatory_stats.csv`):* On unseen `n = 8`, `v4-NoRec` does **not** beat `Soft-Weighted +AsymGate +Het` on aggregate RMSE (`1.7348` vs `1.7147 m`, `p_holm = 0.7422`) and is **significantly worse** on counterfactual peer isolation leakage (`0.5333` vs `0.4280 m`, `p_holm = 0.0234`). Meanwhile, `Equal+AsymGate (NoVis)` (`0.2923`) and `Independent VO` (`0.3597`) achieve much lower `|PR3 - 1|` than `v4-NoRec` (`1.0526`). Moreover, `v4-NoRec` was selected post-hoc on dev data and reversed sign against `Safe-Sel v4 (Full)` on unseen data (`+0.0231 m`, `p_holm = 0.0781`).
   - *Reviewer objection:* Why adopt hard partitioning (`v4-NoRec`) if soft weighting matches its RMSE and leaks less, while range-only gating has lower `|PR3 - 1|`?
   - *Effort:* High (either reframe strictly as a negative/boundary empirical study in Phase 4, or develop & preregister a hybrid method on a new dataset in Phase 3).
4. **Single Dataset, Synthetic Corruptions, and Exhausted Unseen Pool**
   - *Evidence:* All 16 sequences come from one indoor Vicon arena (`MILUV`, `N = 3` UAVs, no IMU preintegration), visual corruptions and NLOS biases (single random seed) are synthetic, and all 16 three-UAV MILUV sequences are already used.
   - *Reviewer objection:* External validity to real fog/low-light, larger teams (`N > 3`), and different sensors/arenas is unproven.
   - *Effort:* High (Phase 3: second public multi-robot vision+UWB dataset or new recordings).
5. **Non-Causal VO Resampling & Ground-Truth-Dependent Calibration**
   - *Evidence:* VO positions are `np.interp`-ed onto the 10 Hz grid (uses future VO sample, not strictly causal), and `uwb_sigma` / `vo_sigma` / `CV` kinematics use MoCap ground truth during `[t_start, t_split]`.
   - *Reviewer objection:* Real-time causal deployment cannot peek at the next VO frame or rely on MoCap in the field.
   - *Effort:* Medium (Phase 2 post-hoc ablations: ZOH causal resampling + GT-free calibration).

### Rank 3 — MODERATE (Missing Diagnostics & Reproducibility Gaps)
6. **Missing Detector Metrics (TPR/FPR/Lag) & Unexplained Sequence/Condition Anomalies**
   - *Evidence:* Unseen per-fault TPR, FPR, and detection lag are not reported; poor healthy-peer VO on `default_3_zigzag_1/2` (`2.586–2.832 m` Indep. VO) and the `mild_fog_lowlight` recovery-window anomaly are not diagnosed at timestep level.
   - *Effort:* Medium (Phase 2).
7. **Thin Related Work & Missing Literature Comparison Table**
   - *Evidence:* Section 2 is two short paragraphs (~230 words) and lacks a structured comparison table of 2021–2026 cooperative UWB-VIO / fault-tolerant localization works.
   - *Effort:* Medium (Phase 4).
8. **Internal Artifact Jargon, Naming Inconsistency, and Template/File Hygiene**
   - *Evidence:* Main text uses internal labels (`Task~3`, `Task~5`, `Task~6`, `Task~7`, `results/v2/`, `task3_`), alternates among `OASA-EKF`, `v4-NoRec`, and `Safe-Sel v4 (Full)`, has a caption mismatch (`sn-article.tex` line 405 says `22 baselines`, `table5.tex` has `21` rows), leaves co-author emails blank, and has unused/duplicate files in `paper/`. Local `pdflatex` is also absent on this machine (must compile in Colab/Overleaf).
   - *Effort:* Low (Phase 1 & Phase 4).
