# Safe & Calibrated Selective Cooperative Multi-UAV Localization

Research codebase for **Paper #2**: investigating **reliability-gated, calibrated cooperative UWB–visual localization** across multi-UAV teams on the **MILUV** dataset (`decargroup/miluv`), with focus on preventing **negative transfer** under asymmetric visual degradation (e.g., fog, low-light).

## Project Structure

```text
├── configs/                 # MILUV camera intrinsics & UWB tag/anchor configs
├── data/
│   ├── raw/                 # Raw MILUV sequences (git-ignored)
│   └── processed/           # Cached VO trajectories & indicators (git-ignored)
├── notebooks/
│   └── 02_oracle_colab.ipynb
├── scripts/
│   ├── 01_audit_miluv.py    # Audits MILUV sequences (agents, cameras, UWB, MoCap, sync)
│   ├── 02a_extract_vo.py    # Extracts ORB-VO trajectories & visual reliability indicators
│   └── 02b_oracle_test.py   # Evaluates 4-method oracle cooperative fusion on holdout
├── src/
│   ├── calibration/         # Confidence calibration models
│   ├── degradation/         # Synthetic fog, low-light, and combined corruptions
│   ├── evaluation/          # Trajectory & calibration metrics
│   ├── fusion/              # Cooperative EKF / selective UWB range fusion
│   └── vo/                  # MILUV data loader & visual odometry utilities
├── .gitignore
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux / macOS / Colab:
pip install -r requirements.txt
```

## Quickstart (Pilot Sequence: `default_3_random_0`)

1. Place `default_3_random_0` under `data/raw/default_3_random_0/`.
2. Audit dataset streams & cross-agent sync:
   ```bash
   python scripts/01_audit_miluv.py
   ```
3. Extract monocular ORB-VO trajectories (first 25% calibration Sim(3) alignment, last 75% holdout) under clean and asymmetric fog+low-light scenarios:
   ```bash
   python scripts/02a_extract_vo.py
   ```
4. Run the 4-method Oracle Feasibility Test on the 75% holdout:
   ```bash
   python scripts/02b_oracle_test.py
   ```
