# Selective Asymmetric Cooperative Localization for Multi-UAV Teams under Visual Degradation

Code, preregistered evaluation artifacts, and LaTeX manuscript for **OASA-EKF** on the **MILUV** multi-UAV dataset (`doi:10.25452/figshare.plus.28386041.v1`).

## Repository Branches & Frozen Evidence
- `paper-v1`: Active manuscript, verification scripts, reproducibility notebooks, and post-hoc (`results/v3/`) analyses.
- `q1-v2-audit`: Immutable frozen benchmark evidence (`381d45a`), including:
  - `prereg-task5-v1` (`88b835a`): Frozen preregistration (`results/v2/PREREGISTRATION.md`) with SHA-256 hashes of all 8 core source files before downloading any unseen sequence.
  - `results-task5-v1` (`79efc5d`): Frozen confirmatory unseen-cohort (`n = 8`) evaluation outputs (`results/v2/task5/`).
- `q1-upgrade-autoro`: Legacy development benchmark (`b7321f8`).

## Environment Setup

Pinned dependencies are recorded in `requirements.txt` (Python 3.12).

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux / macOS / Google Colab:
pip install -r requirements.txt
```

## Exact Verification & Reproduction Commands

### 1. Verify Preregistered File Hashes & Paper Numbers (No Dataset Required)
```bash
python paper/scripts/check_numbers.py
```

### 2. Reproduce Frozen Results into `results/v3/repro/` (Never Overwrites `results/v2/`)
Download MILUV sequences from Figshare (`doi:10.25452/figshare.plus.28386041.v1`) or run `notebooks/repro_v2_colab.ipynb` in Google Colab:

```bash
# Pilot check on a single already-extracted sequence (e.g., default_3_random_0):
python scripts/repro_v2_to_v3.py --seqs default_3_random_0 --extract-if-missing

# Full unseen confirmatory cohort reproduction (requires all 8 unseen sequences):
python scripts/repro_v2_to_v3.py --cohort unseen --download-missing --prune-raw
```

## Directory Layout
- `audit/`: MILUV Figshare catalog (`miluv_catalog.json`).
- `configs/`: MILUV RealSense intrinsics and UWB tag/anchor configurations.
- `notebooks/`: Colab reproducibility notebook (`repro_v2_colab.ipynb`).
- `paper/`: Springer Nature (`sn-jnl`) LaTeX manuscript, tables, figures, `scripts/check_numbers.py`, `Q1_GAP_REPORT.md`, and `CHANGELOG.md`.
- `results/v2/`: Immutable frozen development (`task1`–`task3`), confirmatory (`task5`), dev-vs-unseen (`task6_dev_vs_unseen`), and figure (`task7_figures`) outputs.
- `results/v3/`: New reproducibility and post-hoc outputs.
- `scripts/` & `src/`: VO extraction, synthetic degradations, visual/UWB reliability calibration, and OASA-EKF fusion.

## License
Released under the [MIT License](LICENSE).
