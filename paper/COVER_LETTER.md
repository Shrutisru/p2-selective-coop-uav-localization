# Cover Letter (Target: Journal of Intelligent & Robotic Systems, Springer Nature)

**Date:** 2027-01-02  
**To:** Editor-in-Chief, *Journal of Intelligent & Robotic Systems* (Springer Nature)

Dear Editor-in-Chief,

Please find enclosed our manuscript, **"Selective Asymmetric Cooperative Localization for Multi-UAV Teams under Visual Degradation: A Preregistered Evaluation,"** by Sumya Akter Srutty, Abul Barakat Md Yahiya Abid, and Torun Debnath, for consideration as an original research article in the *Journal of Intelligent & Robotic Systems*.

Multi-UAV teams operating in GPS-denied environments rely on visual odometry (VO) fused with peer-to-peer ultra-wideband (UWB) ranging, yet asymmetric visual faults (localized fog, low-light, motion blur, or camera blackout) can propagate error to healthy teammates through shared range updates and cross-covariances. We present **OASA-EKF** (Observability-Aware Selective Asymmetric EKF), which combines per-sequence calibrated visual reliability partitioning, explicit cross-covariance severing, observability-aware three-regime prediction, heteroscedastic RF-aware UWB noise calibration, and asymmetric positive-bias NLOS gating.

To avoid post-hoc overfitting, we strictly separated an 8-sequence MILUV development cohort from an 8-sequence **preregistered confirmatory holdout cohort** (frozen code hashes, hyperparameters, and Holm–Bonferroni tests committed prior to downloading any unseen sequence). Our results establish both where hard selective partitioning helps (reducing aggregate RMSE vs. independent VO, $p_{\mathrm{Holm}} = 0.031$, and cutting degraded-agent path-length error by $43.6\%$ vs. matched soft weighting, $p_{\mathrm{Holm}} = 0.016$) and where it fails or reverses (null aggregate RMSE difference vs. soft weighting, $p_{\mathrm{Holm}} = 0.742$; higher counterfactual peer leakage under dynamic partition switching, $p_{\mathrm{Holm}} = 0.023$; and severe constant-velocity covariance overconfidence). We further provide post-hoc diagnostics covering causal zero-order-hold resampling, ground-truth-free calibration, multi-seed NLOS sensitivity, published cooperative localization baselines, and a $3$–$15$ UAV simulation scalability study.

This manuscript is original, has not been published elsewhere, and is not under consideration by another journal. All authors have approved the manuscript (TODO: final author sign-off prior to submission) and declare no competing interests. We intend to publish via the standard subscription route.

Sincerely,  
**Sumya Akter Srutty** (Corresponding Author, `srutty.230615@s.pust.ac.bd`)  
Department of Information and Communication Engineering  
Pabna University of Science and Technology, Pabna, Bangladesh
