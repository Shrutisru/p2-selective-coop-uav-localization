# Paper-v1 State Tracker

## Done
- Phase 0 (`606edc3`): Branch `paper-v1` created from `q1-v2-audit` (`381d45a`); LaTeX extracted to `paper/`; `paper/scripts/check_numbers.py` verified 8/8 LF-normalized `PREREGISTRATION.md` SHA-256 hashes and 0 mismatches across tables 1, 3–10; `paper/Q1_GAP_REPORT.md` written.
- Phase 1 (`acb59b1`): Added MIT `LICENSE`, updated `README.md`, `scripts/repro_v2_to_v3.py`, `notebooks/repro_v2_colab.ipynb`; local pilot reproduction on `default_3_random_0` (55 runs) matched `results/v2/` to `< 6e-14`.
- Phase 2 / W1 partial (`386ba77`): `scripts/08_phase2_posthoc.py` ran unseen CSV diagnostics (`zigzag_1/2`, sparse vs dense UWB, `vo_sigma=0.0080` floor) and pilot post-hoc experiments (detector TPR/FPR/lag, causal ZOH vs interp, GT-free calib, 5 NLOS seeds, covariance inflation sweep, CPU runtime `0.269 ms/step`).

## In Progress
- **W1 (final check):** Verify how visual faults are injected in `scripts/02c_extract_multi_seq.py` and `src/degradation/transforms.py` (image-level vs feature-level).
- **W2 (next):** Dataset gate (`paper/DATASET_FEASIBILITY.md`) — verify public multi-robot vision+UWB datasets (`>=2` moving robots with inter-robot UWB, raw images, GT, research license, `>=8` independent flights).

## Blocked
- None. (Local `pdflatex` is absent on Windows; will use Colab or MiKTeX check in W9.)

## Decisions & Reasons
- License: MIT (confirmed by user).
- Strategy: Master instructions (`paper/MASTER.md`) — execute W1 -> W2 -> (W3-W5 if GO, else W6) -> W7 -> W8 -> W9 autonomously.
