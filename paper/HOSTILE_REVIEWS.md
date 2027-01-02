# W9: Three Independent Hostile Q1 Reviews & Resolution Log

## Reviewer 1 — State Estimation & Covariance Consistency
- **Critique 1.1:** *95% coverage is only 15.4%–45.8% (ANEES 33–101), which is severely overconfident for an EKF paper.*
  - **Fixed in paper:** Added explicit diagnosis in Section 6.7 & Table 12 showing `vo_sigma = 0.0080 m` floor across 8/8 sequences, dense vs. sparse UWB ANEES (`129.29` vs. `13.75`), and post-hoc `3x` inflation sweep (`Cov95` `63.3% -> 100.0%`, `ANEES` `9.42 -> 1.25`).
  - **Cannot be fixed without new data:** Unseen confirmatory runs (`results/v2/task5/`) cannot be re-run with inflated `vo_sigma` without breaking preregistration.
- **Critique 1.2:** *`np.interp` onto the 10 Hz grid uses the next VO sample (non-causal).*
  - **Fixed in paper:** Stated explicitly in Section 3.2 and quantified in Section 6.7 / Table 12 via strictly causal ZOH resampling (`0.829` vs. `0.762 m`, `|PR3-1|` `0.936` vs. `1.346`).
- **Critique 1.3:** *Theorem 1 assumes a static partition, which does not hold under learned dynamic switching.*
  - **Fixed in paper:** Remark 2 and Section 7 explicitly state this scope boundary and explain why dynamic switching yields non-zero counterfactual leakage.

## Reviewer 2 — Experimental & Statistical Rigor
- **Critique 2.1:** *Primary candidate does not beat `Soft-Weighted+AsymGate+Het` on RMSE (`p_holm=0.742`) and is worse on counterfactual peer leakage (`p_holm=0.023`).*
  - **Fixed in paper:** Reframed Abstract, Contributions, and Conclusion honestly as a preregistered boundary study showing the exact trade-off (`|PR3-1|` `-43.6%`, `p_holm=0.016` vs. leakage reversal `p_holm=0.023`).
- **Critique 2.2:** *Single indoor dataset (`MILUV`), synthetic visual/NLOS faults, single NLOS seed, `n=8` power ceiling.*
  - **Fixed in paper:** Documented W2 Dataset Feasibility Gate (`paper/DATASET_FEASIBILITY.md`, NO-GO across 8 public datasets), added 5-seed NLOS sensitivity (`seeds 42..46`), verified image-level fault injection prior to feature extraction, and explicitly listed single-dataset/synthetic validity in Section 7.
  - **Cannot be fixed without new data:** Real-world fog/low-light multi-UAV flights remain future work.

## Reviewer 3 — Multi-Robot Systems & Editorial Quality
- **Critique 3.1:** *Only $N=3$ UAVs tested on MILUV; single-anchor observability fails under 2-agent fog.*
  - **Fixed in paper:** Added W6 $N \in \{3, 6, 10, 15\}$ simulation scalability study (Table 13, clearly labelled simulation) showing OASA-EKF improves from `2.848 m` ($N=3$) to `0.444 m` ($N=15$) at `< 5 ms/step`, plus published baselines (`Luft et al. 2018`, `Roumeliotis & Bekey 2002`, `Split-CI`, `Cauchy M-Est`).
- **Critique 3.2:** *Missing abstract in PDF, inconsistent method names, internal `Task` labels, missing 2023–2026 related work.*
  - **Fixed in paper:** Uncommented `\abstract{...}`, unified naming (`OASA-EKF` / `OASA-EKF+Rec`), fixed Table 5 caption (`21` variants), added verified 2022–2026 DOIs (`D2SLAM`, `MURP`, `Omni-swarm`, `MILUV`, `Shalaby et al.`) and Table 1 (`tab:related_work`), and moved audit trail to `paper/SUPPLEMENT.md`.
- **Remaining non-blocking compilation note:** Local `pdflatex` is not installed on this Windows workstation; final PDF compilation must be run in Overleaf or Google Colab (`notebooks/repro_v2_colab.ipynb`).
