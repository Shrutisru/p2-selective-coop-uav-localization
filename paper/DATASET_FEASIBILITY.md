# W2 Dataset Feasibility Gate (`GO / NO-GO`)

**Gate Criteria (`paper/MASTER.md`):**
1. $\ge 2$ moving robots with inter-robot UWB ranging
2. Raw camera images usable by our VO front-end
3. Reference ground truth
4. Research-permitting license
5. $\ge 8$ independent flight/run sequences (required for exact paired Wilcoxon + Holm statistical power)

---

## Candidate Evaluation (Metadata, Papers, File Lists Only)

| Dataset | Link | License | Moving Robots & UWB | Raw Images | Ground Truth | Indep. Flights | Verdict |
|---|---|---|---|---|---|---|---|
| **S3E** (`PengYu-Team/S3E`) | [GitHub](https://github.com/PengYu-Team/S3E) / [HF](https://huggingface.co/datasets/PengYu-Team/S3E) | Apache-2.0 / CC BY 4.0 | `S3Ev2` (6 seqs): 3 UGVs + `nlink_linktrack_nodeframe2` UWB; `S3Ev1` (12 seqs): **no UWB** | `S3Ev1`: stereo compressed; `S3Ev2`: **no camera topics** | RTK-GNSS/INS (4 `Laboratory_*` seqs have start/end only) | 0 with both Cam+UWB | **FAIL** (Cam and UWB are in disjoint sub-releases) |
| **Omni-swarm** (`HKUST-Aerial-Robotics`) | [GitHub](https://github.com/HKUST-Aerial-Robotics/Omni-swarm) / [arXiv:2103.04131](https://arxiv.org/abs/2103.04131) | GPLv3 | 2 quadcopters, inter-UAV UWB | Stereo fisheye / pinhole | MoCap | **5** (per MILUV IJRR 2026 Table 1) | **FAIL** ($< 8$ independent sequences) |
| **D2SLAM** (`HKUST-Aerial-Robotics`) | [GitHub](https://github.com/HKUST-Aerial-Robotics/D2SLAM) | Open academic (repo) | Multi-UAV (optional UWB) | Quad-fisheye / RealSense | MoCap / aligned TUM | $< 8$ UWB+vision flights; Baidu Pan gated (`D2SL`) | **FAIL** (access & $< 8$ UWB+vision flights) |
| **TIERS MRS UWB** | [GitHub](https://github.com/TIERS/uwb-cooperative-mrs-localization) / [arXiv:2304.06264](https://arxiv.org/abs/2304.06264) | Open academic | 2–4 TurtleBots + UWB | RGB-D / YOLOv4 spatial detections | MoCap / odom | ~4–5 bags | **FAIL** ($< 8$ independent sequences) |
| **TIERS UWB-VIO / Drone** | [uwb-vio-lidar-fusion](https://github.com/TIERS/uwb-vio-lidar-fusion), [uwb-drone-dataset](https://github.com/TIERS/uwb-drone-dataset) | Open academic | Single robot + static anchors | T265 (VIO) / none | MoCap | Single-agent | **FAIL** ($< 2$ moving robots) |
| **STAR-loc** (`utiasASRL/starloc`) | [GitHub](https://github.com/utiasASRL/starloc) / [arXiv:2309.05518](https://arxiv.org/abs/2309.05518) | Open academic | Single mobile rig + static anchors | Stereo | Vicon MoCap | Single-agent | **FAIL** ($< 2$ moving robots) |
| **MURP** (`mit-acl/murp-datasets`) | [GitHub](https://github.com/mit-acl/murp-datasets) | Open academic | Multi-quadrotor, 6 UWB antennas/agent | **None** (UWB-only) | MoCap | >200 h UWB | **FAIL** (no raw camera images) |
| **MILUV** (`decargroup/miluv`) | [Figshare](https://doi.org/10.25452/figshare.plus.28386041.v1) / [GitHub](https://github.com/decargroup/miluv) | CC BY 4.0 / MIT | 3 UAVs, inter-UAV UWB | Stereo + bottom | Vicon MoCap | 16 total (all 16 already spent) | **SPENT** (0 unseen 3-UAV seqs left) |

---

## Gate Decision: **NO-GO**
No publicly accessible, research-licensed dataset outside MILUV satisfies all W2 requirements (specifically $\ge 2$ moving robots with inter-robot UWB, raw camera images, ground truth, and $\ge 8$ independent flights).

**Fallback Action (per `paper/MASTER.md`):**
Proceed directly to **W6 (Extras)** — implement published cooperative-localization baselines on MILUV (descriptive only, no new $p$-values), run a $>3$ UAV scalability study in simulation (clearly labelled simulation), and frame the paper in **W7–W9** as a **preregistered evaluation of when selective asymmetric fusion helps and fails**.
