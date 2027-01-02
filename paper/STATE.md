# Paper-v1 State Tracker

## Done
- **Phase 0 (`606edc3`):** Branch `paper-v1` created from `q1-v2-audit` (`381d45a`); LaTeX extracted to `paper/`; `check_numbers.py` verified 8/8 SHA-256 hashes & 0 table mismatches; `Q1_GAP_REPORT.md` written.
- **Phase 1 (`acb59b1`):** Added MIT `LICENSE`, updated `README.md`, `repro_v2_to_v3.py`, `repro_v2_colab.ipynb`; local pilot reproduction on `default_3_random_0` (55 runs) matched `results/v2/` to `< 6e-14`.
- **W1 (`386ba77` + `e7ef414`):** `08_phase2_posthoc.py` completed unseen CSV diagnostics and pilot post-hoc analyses; verified raw image-level fault injection in `02c_extract_multi_seq.py`.
- **W2 (`5694c1a`):** `DATASET_FEASIBILITY.md` -> **NO-GO** (S3E disjoint Cam/UWB, Omni-swarm 5 exp, D2SLAM Baidu/access, TIERS <8 flights, STAR-loc/MURP fail modality/multi-robot checks). Fell back to Option 3 + W6.
- **W6 (`a61599f`):** `09_w6_baselines_and_sim.py` completed published baselines (`Luft et al. 2018`, `Roumeliotis & Bekey 2002`, `Split-CI`, `Cauchy M-Est`) on `default_3_random_0` and $N \in \{3, 6, 10, 15\}$ UAV simulation scalability.
- **W7–W9 (final commit on `paper-v1`):**
  - Updated `paper/sn-article.tex`: fixed commented-out `\abstract{...}`, unified `OASA-EKF` / `OASA-EKF+Rec` naming, expanded Related Work (2022–2026 DOIs + Table `tab:related_work`), fixed Table 5 caption (`21` variants), added Section 6.7 (`tab:posthoc_pilot`, `tab:sim_scale`).
  - Added `paper/JOURNAL_COMPARISON.md` (recommending Springer *Journal of Intelligent & Robotic Systems*, Q1, $0 hybrid subscription), `paper/COVER_LETTER.md`, `paper/SUPPLEMENT.md`, and `paper/HOSTILE_REVIEWS.md`.
  - Re-ran `paper/scripts/check_numbers.py`: 8/8 SHA-256 hashes matched, 0 table mismatches, 0 unresolved `\ref`/`\cite`.

## Blocked / Remaining for User
- Local `pdflatex` is not installed on this Windows machine; compile `paper/sn-article.tex` in Overleaf or Google Colab (`notebooks/repro_v2_colab.ipynb`) and visually inspect the final PDF.
- Complete human-only items in `paper/TODO_HUMAN.md` before journal submission.
