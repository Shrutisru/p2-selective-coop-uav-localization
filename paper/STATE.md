# Paper-v1 State Tracker

## Done
- **Fix Round 1 (`52d3081` + current commit):**
  - Force-added `results/v3/` (`posthoc/`, `w6/`, `repro/`) CSVs, JSONs, and reports into git (`git add -f`) so every reported number is backed by committed files.
  - Extended `paper/scripts/check_numbers.py` to verify both `results/v2/PREREGISTRATION.md` (8/8) and `results/v4/PREREGISTRATION.md` (7/7), `table1.tex`–`table10.tex`, Section 6.7 (`tab:posthoc_pilot`, `tab:sim_scale`), Abstract, and `HOSTILE_REVIEWS.md`.
  - Fixed `scripts/09_w6_baselines_and_sim.py`: all published baselines now use shared heteroscedastic UWB noise (`sig_het_cur`), evaluated both without and with `AsymGate`, with `Agamennoni (2012) / Welsch` Cauchy citation fixed and `Luft et al. (2018)` simplifications documented; simulation now uses 5 seeds (`mean ± SD`) and the real `VisualReliabilityModel` detector (no oracle).
  - Updated `paper/sn-article.tex`: removed single-sequence generalizations, fixed overclaims (`3x` inflation labelled over-conservative; sparse-vs-dense ANEES labelled correlation), updated Tables 12–13, and added Section 6.8 (`sec:single_uav_v4`).
  - Updated `paper/JOURNAL_COMPARISON.md` and `paper/COVER_LETTER.md`: corrected JINT's post-Sep 2024 full-OA APC status and recommended **Autonomous Robots** (Springer, Q1, Hybrid $0 subscription).
  - Updated `paper/DATASET_FEASIBILITY.md`: recorded exact opened URLs/endpoints and marked unverified cells as `unverified`.
- **Add-On Steps 1–4 (`prereg-v4`, `52d3081`):**
  - Confirmed 0 single-UAV sequences ever downloaded/processed.
  - Documented 16 eligible moving single-UAV flights with 6 static anchors (14 non-obstacle + 2 real-obstacle NLOS) from `configs/miluv_experiments.csv`.
  - Developed & verified `src/fusion/anchor_aided.py` on spent `default_3_random_0/ifo003` (`OASA-EKF (Anchor)` `0.443 m` vs `VO Only` `1.914 m`).
  - Preregistered `results/v4/PREREGISTRATION.md`, tagged `prereg-v4`, and pushed before downloading any single-UAV flight.

## In Progress / Exact Next Command (Run in Google Colab)
- Local Figshare download (~35 GB across 16 single-UAV flights at ~300 KB/s) and local `pdflatex` (not installed on Windows) are impractical/unavailable locally.
- **Exact next step:** Open `notebooks/v4_single_uav_colab.ipynb` in Google Colab to execute:
  ```bash
  python scripts/11_v4_single_uav_eval.py --download-missing --prune-raw
  ```
  then commit `results/v4/*.csv`, tag `results-v4`, compile `paper/sn-article.tex` with `pdflatex`, inspect every page, and populate Section 6.8.
