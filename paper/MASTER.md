# MASTER INSTRUCTIONS (replaces earlier stop-and-wait rules and Phase 3 options)

## Goal
Make the paper as strong as honestly possible for a Q1 robotics journal. Acceptance is never guaranteed. Time is not a constraint; correctness is.

## Decision (already made, do not ask again)
Option 1: a new method version (v5), preregistered, tested once on new public data.
If the dataset gate fails, fall back automatically to Option 3 plus the extras in W6.

## How to work
- Run all work packages in order without stopping for approval. Use Colab for heavy runs.
- Your tokens may run out. Keep paper/STATE.md always current: done, in progress (exact next command), blocked, decisions and reasons. Commit and push to paper-v1 after every meaningful step. Any new session must read STATE.md first and continue from it.
- Save long runs' outputs incrementally (per sequence) so they can resume.
- Be economical: put logs in files, do not print large outputs.
- STOP only if: (a) you need my password, token or a purchase; (b) a dataset licence forbids research use; (c) continuing would require breaking a rule below; (d) a frozen hash or reported number does not reproduce.
- Human-only facts (funding, e-mails, name spelling, licence, AI tools used, final journal): leave TODO in paper/TODO_HUMAN.md and continue.

## Rules that never change
1. No invented or estimated numbers, citations or DOIs. Every paper number comes from a saved script output.
2. Never modify frozen code, results/v2, preregistration or tags. New work goes in results/v3, v4, v5.
3. Old v2 unseen results stay exactly as reported, including the negative ones.
4. Never tune on new test data. Never rerun the confirmatory test to get a better result. If it fails, report it. A bug fix after unblinding must be documented and both results shown.
5. No data, tokens or keys in git. No force-push. Do not submit to any journal.

## W1 - Finish post-hoc analysis (skip parts already done and verified)
Causal VO resampling, calibration without ground truth, 5 or more NLOS seeds, detector TPR/FPR/lag, covariance consistency, runtime with hardware.
Also check how visual faults are injected. If they alter VO outputs or features and not images, build image-level fog, blur, low light and blackout on raw frames, rerun VO, and report how results change.

## W2 - Dataset gate (metadata, papers, file lists only)
Search widely. Required: at least 2 moving robots with inter-robot UWB, raw images our VO can use, ground truth, research licence, and at least 8 independent sequences (count flights, not splits of one flight). Prefer 3+ robots and another environment. Your earlier Omni-swarm claim must be re-checked: the MILUV paper lists it as 2 quadcopters, 5 experiments. Write paper/DATASET_FEASIBILITY.md with links and GO/NO-GO. If NO-GO, go to W6.

## W3 - Develop v5 (old MILUV data only; all 16 sequences are development now)
Candidates: strictly causal VO, calibration without ground truth, covariance inflation or adaptive noise to fix overconfidence and the sigma floor, soft/hard hybrid weighting to reduce peer leakage. Do an ablation for each. Keep only what is justified on development data. Implement strong published baselines faithfully and tune them with the same effort as ours.

## W4 - Preregister (before downloading or viewing any new sequence data beyond metadata)
Write results/v5/PREREGISTRATION.md: one candidate, baselines, metrics (RMSE, peer leakage, PR3 error, ANEES/coverage), primary hypotheses, exact tests with Holm correction, sequence list, exclusion rules, how the data adapter will be validated, file hashes. Commit, tag prereg-v5, push. Check the sample size can reach p<0.05 after correction.

## W5 - One confirmatory run on the new data
Download, adapt the loaders without changing method or parameters, run once, commit raw outputs, tag results-v5, then analyse.

## W6 - Extras (always do)
- Published cooperative-localization baselines on MILUV (descriptive, no new p-values).
- Scalability study in simulation with more than 3 UAVs, clearly labelled simulation.
- If W2 was NO-GO: frame the paper as a preregistered evaluation of when selective fusion helps and fails.

## W7 - Rewrite the paper
One clear research question and one method name. Contributions that match the evidence. Recent related work with every DOI opened and confirmed, plus a comparison table. Audit trail, internal task names and file names go to the supplement. Readable, colour-blind-safe figures. Limitations stated plainly. Keep within the target journal's length.

## W8 - Journal and package
Compare 4 journals using official pages (scope, quartile with source and year, limits, fees, Bangladesh waivers). Recommend one based on what the evidence supports. Format to its template; write cover letter, supplement, data/code statement.

## W9 - Hostile review
Three independent critical reviews, fix what can be fixed, list the rest. Rerun check_numbers.py, verify frozen hashes, compile with zero errors and no "??", inspect every page visually.
