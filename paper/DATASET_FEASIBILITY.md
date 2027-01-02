# W2 Dataset Feasibility Gate (`GO / NO-GO`)

**Gate Criteria (`paper/MASTER.md`):**
1. $\ge 2$ moving robots with inter-robot UWB ranging
2. Raw camera images usable by our VO front-end
3. Reference ground truth
4. Research-permitting license
5. $\ge 8$ independent flight/run sequences (required for exact paired Wilcoxon + Holm statistical power)

---

## Candidate Evaluation (Metadata, Papers, File Lists Only)

| Dataset | Link & What Was Opened | License | Moving Robots & UWB | Raw Images | Ground Truth | Indep. Flights | Verdict |
|---|---|---|---|---|---|---|---|
| **S3E** (`PengYu-Team/S3E`) | [HF Repo](https://huggingface.co/datasets/PengYu-Team/S3E) — opened HF API tree + all 18 `metadata.yaml` + `README.md` | `cc-by-4.0` (HF README) | `S3Ev2` (6 seqs): 3 UGVs + `nlink_linktrack_nodeframe2` UWB; `S3Ev1` (12 seqs): **no UWB** | `S3Ev1`: stereo compressed; `S3Ev2`: **no camera topics** | `*_gt.txt` (4 `Laboratory_*` seqs have start/end only) | **0** with both Cam+UWB | **FAIL** (Cam & UWB in disjoint sub-releases) |
| **Omni-swarm** (`HKUST-Aerial-Robotics`) | [GitHub](https://github.com/HKUST-Aerial-Robotics/Omni-swarm) — opened `README.md` via `gh api` + MILUV IJRR 2026 Table 1 | `GPLv3` (repo) | 2 quadcopters, inter-UAV UWB | Stereo fisheye / pinhole | MoCap (`unverified` bag inspection) | **5** (MILUV Table 1) | **FAIL** ($< 8$ independent flights) |
| **D2SLAM** (`HKUST-Aerial-Robotics`) | [GitHub](https://github.com/HKUST-Aerial-Robotics/D2SLAM) — `search_web` summary only (`unverified` raw bags; Baidu Pan `D2SL` gated) | `unverified` | Multi-UAV (`unverified` UWB coverage) | Quad-fisheye / RealSense | `unverified` | `unverified` ($< 8$ accessible UWB+vision) | **FAIL** (gated access / unverified UWB) |
| **TIERS MRS UWB** | [GitHub](https://github.com/TIERS/uwb-cooperative-mrs-localization) — opened `README.md` via `gh api` | `unverified` (open academic) | 2–4 TurtleBots + UWB | RGB-D / YOLOv4 detections | `unverified` | ~4–5 bags listed in README | **FAIL** ($< 8$ independent flights) |
| **TIERS UWB-VIO / Drone** | [uwb-vio-lidar-fusion](https://github.com/TIERS/uwb-vio-lidar-fusion) — `search_web` summary only | `unverified` | Single robot + static anchors | T265 (`unverified`) | `unverified` | Single-agent | **FAIL** ($< 2$ moving robots) |
| **STAR-loc** (`utiasASRL/starloc`) | [GitHub](https://github.com/utiasASRL/starloc) — `search_web` summary only | `unverified` | Single mobile rig + static anchors | Stereo | Vicon MoCap | Single-agent | **FAIL** ($< 2$ moving robots) |
| **MURP** (`mit-acl/murp-datasets`) | [GitHub](https://github.com/mit-acl/murp-datasets) — `search_web` summary only | `unverified` | Multi-quadrotor, UWB | **None** (UWB-only) | MoCap | >200 h UWB | **FAIL** (no raw camera images) |
| **MILUV 3-UAV** (`decargroup/miluv`) | [Figshare](https://doi.org/10.25452/figshare.plus.28386041.v1) — opened `audit/miluv_catalog.json` + `config/experiments.csv` | CC BY 4.0 / MIT | 3 UAVs, inter-UAV UWB | Stereo + bottom | Vicon MoCap | 16 total (all 16 spent) | **SPENT** (0 unseen 3-UAV seqs left) |

---

## Gate Decision: **NO-GO** (for a second multi-UAV cooperative dataset)
No publicly accessible, research-licensed dataset outside MILUV satisfies all W2 requirements. We therefore proceed with **Option 3 + W6** for the cooperative multi-UAV evaluation, **plus** the Add-On confirmatory component validation on the **16 unused moving single-UAV MILUV flights with 6 static UWB anchors**.
