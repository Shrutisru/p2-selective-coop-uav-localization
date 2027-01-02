# Supplementary Material: Audit Trail, Reproducibility, and Artifact Mapping

## 1. Frozen Preregistration & Artifact Integrity
All confirmatory evaluations on the 8 unseen MILUV sequences were executed under a frozen preregistration committed and tagged **prior to downloading any unseen sequence**:
- Repository: `https://github.com/Shrutisru/p2-selective-coop-uav-localization`
- Frozen evidence branch: `q1-v2-audit` (`381d45a`)
- Preregistration tag: `prereg-task5-v1` (`88b835a`, file `results/v2/PREREGISTRATION.md`)
- Confirmatory results tag: `results-task5-v1` (`79efc5d`, directory `results/v2/task5/`)
- Active manuscript & post-hoc branch: `paper-v1`

Eight core source files were SHA-256 hashed in `results/v2/PREREGISTRATION.md` (`8/8` verified via `paper/scripts/check_numbers.py` with LF line-ending normalization):
`audit/miluv_catalog.json`, `scripts/02c_extract_multi_seq.py`, `scripts/06_q1_fusion_ablation.py`, `src/degradation/transforms.py`, `src/fusion/advanced_selective.py`, `src/fusion/q1_fusion.py`, `src/reliability/model.py`, `src/vo/miluv_loader.py`.

## 2. Reproducibility & Verification Commands
- **Verify hashes and all manuscript table numbers:** `python paper/scripts/check_numbers.py` (`0` mismatches across `table1.tex`, `table3.tex`–`table10.tex`).
- **Reproduce benchmark into `results/v3/repro/`:** `python scripts/repro_v2_to_v3.py` (or `notebooks/repro_v2_colab.ipynb` in Google Colab). Pilot verification on `default_3_random_0` (55 runs) matched frozen `results/v2/` to `< 6e-14 m`.
- **Post-hoc diagnostics:** `python scripts/08_phase2_posthoc.py` -> `results/v3/posthoc/`.
- **Published baselines & simulation scalability:** `python scripts/09_w6_baselines_and_sim.py` -> `results/v3/w6/`.
- **Dataset feasibility gate:** `paper/DATASET_FEASIBILITY.md` (explaining why MILUV remains the sole public multi-UAV dataset meeting $\ge 2$ moving robots, inter-robot UWB, raw stereo images, MoCap GT, and $\ge 8$ independent flights).

## 3. Data & Code Availability Statement
All code, configuration files, preregistration documents, and saved result CSVs are publicly available under the MIT License at `https://github.com/Shrutisru/p2-selective-coop-uav-localization` (Zenodo archival DOI to be minted upon acceptance). The MILUV dataset is publicly available under CC BY 4.0 at `https://doi.org/10.25452/figshare.plus.28386041.v1`.
