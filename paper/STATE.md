# Paper-v1 State Tracker

## Done
- Phase 0 (`606edc3`): Branch `paper-v1` created from `q1-v2-audit` (`381d45a`); LaTeX extracted to `paper/`; `paper/scripts/check_numbers.py` verified 8/8 LF-normalized `PREREGISTRATION.md` SHA-256 hashes and 0 mismatches across tables 1, 3–10; `paper/Q1_GAP_REPORT.md` written.
- Phase 1 (`acb59b1`): Added MIT `LICENSE`, updated `README.md`, `scripts/repro_v2_to_v3.py`, `notebooks/repro_v2_colab.ipynb`; local pilot reproduction on `default_3_random_0` (55 runs) matched `results/v2/` to `< 6e-14`.
- Phase 2 / W1 complete (`386ba77` + `e7ef414`): `scripts/08_phase2_posthoc.py` ran unseen CSV diagnostics (`zigzag_1/2`, sparse vs dense UWB, `vo_sigma=0.0080` floor) and pilot post-hoc experiments; verified `scripts/02c_extract_multi_seq.py` injects all 6 visual faults directly on raw stereo images prior to feature/KLT tracking.
- W2 (`DATASET_FEASIBILITY.md`): **NO-GO** — verified `S3E` (`S3Ev1` has cam, no UWB; `S3Ev2` has UWB, no cam), `Omni-swarm` (2 UAVs, 5 exp), `D2SLAM`, `TIERS`, `STAR-loc`, `MURP`. Falling back to Option 3 + W6.

## In Progress
- **W6 (Extras):**
  1. Published cooperative-localization baselines on MILUV (`default_3_random_0` pilot, descriptive only: Luft et al. 2018 IJRR decentralized EKF + Roumeliotis & Bekey 2002 joint EKF + Split-CI, vs `v4-NoRec` and `Soft+Gate+Het`).
  2. Scalability simulation with $N > 3$ UAVs (e.g., $N \in \{3, 6, 10, 15\}$ UAVs, clearly labelled simulation, measuring runtime scaling, clean-peer RMSE, and negative transfer).

## Blocked
- None. (Local `pdflatex` is absent on Windows; will use Colab or MiKTeX check in W9.)

## Decisions & Reasons
- License: MIT (confirmed by user).
- Strategy: Master instructions (`paper/MASTER.md`) — execute W1 -> W2 -> (W3-W5 if GO, else W6) -> W7 -> W8 -> W9 autonomously.
