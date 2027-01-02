#!/usr/bin/env python3
"""Confirmatory Component Validation on Unused Single-UAV MILUV Flights (v4).

Strictly follows results/v4/PREREGISTRATION.md (tag: prereg-v4).
Downloads each eligible single-UAV flight sequentially with MD5 verification,
extracts stereo KLT-PnP VO + 6 synthetic visual faults (reusing frozen
02c_extract_multi_seq.py logic), runs anchor-aided OASA-EKF and 4 comparators,
saves per-flight incremental checkpoints to results/v4/, and computes exact
two-sided paired Wilcoxon + Holm-Bonferroni statistics on the 14 non-obstacle
flights (while reporting the 2 real-obstacle flights separately & descriptively).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.anchor_aided import (
    AnchorMode,
    calibrate_anchor_uwb_het_model,
    load_anchor_positions,
    load_single_uav_anchor_uwb,
    run_anchor_aided_ekf,
)
from src.reliability.model import calibrate_visual_model, compute_calibration_kinematics
from src.vo.miluv_loader import (
    common_overlap_window,
    interpolate_mocap_positions,
    load_camera_intrinsics,
    load_mocap,
    load_stereo_baseline,
    pair_stereo_images,
)

NON_OBSTACLE_FLIGHTS = [
    "default_1_random3_0",
    "default_1_random3_1",
    "default_1_random3_2",
    "default_1_remoteControlLowPace_0",
    "default_1_remoteControlLowPace_0_v2",
    "default_1_circular2D_0",
    "default_1_circular3D_0",
    "default_1_remoteControlHighPace_0",
    "default_1_remoteControlHighPace_1",
    "default_1_remoteControlHighPace_2",
    "oneTagPerRobot_1_random3_0",
    "cir_1_circular2D_0",
    "noAprilTags_1_remoteControlHighPace_2b",
    "noAprilTags_1_random3_2b",
]

OBSTACLE_FLIGHTS = [
    "cirObstacles_1_random3_0",
    "obstacles_1_random3_0b",
]

SINGLE_ASYM_CONDS = [
    "severe_fog",
    "depth_fog",
    "mild_fog_lowlight",
    "motion_blur",
    "intermittent_fog",
    "camera_blackout",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

METHODS: list[tuple[str, AnchorMode]] = [
    ("OASA-EKF (Anchor)", "oasa_anchor"),
    ("VO Only", "vo_only"),
    ("Sym Chi2 (NoVis)", "sym_chi2_novis"),
    ("Soft-Weighted", "soft_weighted"),
    ("OASA-EKF (Homog)", "oasa_homog"),
]


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def download_single_uav(seq: str, catalog: dict, prune_raw: bool = True) -> None:
    raw_dir = PROJECT_ROOT / "data" / "raw" / seq
    if raw_dir.exists() and (raw_dir / "ifo001" / "mocap.csv").exists():
        return
    entry = None
    for item in catalog.get("one_uav_sequences", []) + catalog.get("files", []):
        if item.get("name", "").replace(".zip", "") == seq:
            entry = item
            break
    if entry is None:
        raise ValueError(f"Sequence {seq} not found in audit/miluv_catalog.json")

    zip_path = PROJECT_ROOT / "data" / "raw" / f"{seq}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {seq} ({entry.get('size', 0)/1e9:.2f} GB) ...", flush=True)
    urlretrieve(entry["download_url"], zip_path)

    exp_md5 = entry.get("supplied_md5") or entry.get("md5")
    if exp_md5:
        got_md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
        if got_md5 != exp_md5:
            raise RuntimeError(f"MD5 mismatch for {seq}: {got_md5} != {exp_md5}")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(PROJECT_ROOT / "data" / "raw")
    zip_path.unlink(missing_ok=True)
    if prune_raw:
        for bag in raw_dir.glob("*.bag"):
            bag.unlink(missing_ok=True)


def extract_single_uav_vo(seq: str, ext_mod, prune_raw: bool = True) -> Path:
    proc_dir = PROJECT_ROOT / "data" / "processed" / seq
    if (proc_dir / "depth_fog" / "ifo001.npz").exists():
        return proc_dir

    seq_dir = PROJECT_ROOT / "data" / "raw" / seq
    mocap = load_mocap(seq_dir, "ifo001")
    t_start, t_end = common_overlap_window({"ifo001": mocap})
    t_split = t_start + 0.25 * (t_end - t_start)

    k_mat, _ = load_camera_intrinsics("ifo001")
    baseline_m = load_stereo_baseline("ifo001")
    pairs = pair_stereo_images(seq_dir, "ifo001", t_min=t_start, t_max=t_end)[::3]
    pos_gt = interpolate_mocap_positions(mocap, np.array([t for t, _, _ in pairs]))

    proc_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seq_dir": f"data/raw/{seq}",
        "robots": ["ifo001"],
        "t_start": t_start,
        "t_end": t_end,
        "t_split": t_split,
        "cal_frac": 0.25,
        "stride": 3,
    }
    (proc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    deg_jobs = [
        ("clean", 42),
        ("severe_fog", 123),
        ("mild_fog_lowlight", 124),
        ("motion_blur", 125),
        ("intermittent_fog", 126),
        ("camera_blackout", 127),
        ("depth_fog", 128),
    ]
    for mode_name, seed in deg_jobs:
        vo_out, gt_clean_hold = ext_mod.run_stereo_vo_mode(
            pairs, k_mat, baseline_m, t_split, deg_mode=mode_name, seed=seed
        )
        ext_mod.align_and_save(
            vo_out, pos_gt, t_split, proc_dir / mode_name / "ifo001.npz", sidecar=gt_clean_hold
        )

    if prune_raw:
        for stream in ("infra1", "infra2", "color", "bottom"):
            sdir = seq_dir / "ifo001" / stream
            if sdir.exists():
                import shutil
                shutil.rmtree(sdir, ignore_errors=True)
    return proc_dir


def run_one_flight(
    seq: str,
    constellation: str,
    is_obstacle: bool,
    ext_mod,
    t3_mod,
    catalog: dict,
    download_missing: bool,
    prune_raw: bool,
) -> list[dict]:
    if download_missing:
        download_single_uav(seq, catalog, prune_raw=prune_raw)
    proc_dir = extract_single_uav_vo(seq, ext_mod, prune_raw=prune_raw)

    meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
    t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])
    seq_dir = PROJECT_ROOT / meta["seq_dir"]

    clean_npz = dict(np.load(proc_dir / "clean" / "ifo001.npz"))
    clean_vo = {"ifo001": clean_npz}
    anchors = load_anchor_positions(constellation)
    uwb_all = load_single_uav_anchor_uwb(seq_dir, "ifo001", t_min=t_start, t_max=t_end)
    uwb_cal = uwb_all[uwb_all["timestamp"] <= t_split].copy().reset_index(drop=True)
    uwb_hold = uwb_all[uwb_all["timestamp"] > t_split].copy().reset_index(drop=True)

    het_model, uwb_sigma = calibrate_anchor_uwb_het_model(uwb_cal, clean_npz, anchors)
    vis_model = calibrate_visual_model(clean_vo, ["ifo001"], t_start, t_split)
    vo_sigma = t3_mod.calibrate_vo_sigma(clean_vo, ["ifo001"], t_start, t_split)
    kin = compute_calibration_kinematics(clean_vo, ["ifo001"], t_start, t_split, source_key="pos_gt")
    cv_alpha = kin["vel_alpha_lag1"]
    cv_sig_a = kin["accel_axis_std"]
    cv_v0 = max(kin["speed_axis_rms"], 0.25)

    if "from_robot" not in uwb_hold.columns:
        uwb_hold["from_robot"] = "ifo001"
    if "to_robot" not in uwb_hold.columns:
        uwb_hold["to_robot"] = "anchor_" + uwb_hold["anchor_id"].astype(str)

    uwb_nlos10 = t3_mod.inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
    uwb_burst = t3_mod.inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo001", burst_s=5.0, seed=99)
    rows = []
    conds = ["clean", "clean+uwb_nlos10"] + SINGLE_ASYM_CONDS
    for cond in conds:
        if cond in ("clean", "clean+uwb_nlos10"):
            vo_d = clean_npz
            is_asym = False
        elif cond.startswith("severe_fog"):
            vo_d = dict(np.load(proc_dir / "severe_fog" / "ifo001.npz"))
            is_asym = True
        else:
            vo_d = dict(np.load(proc_dir / cond / "ifo001.npz"))
            is_asym = True

        if cond in ("clean+uwb_nlos10", "severe_fog+uwb_nlos10"):
            uwb_c = uwb_nlos10
        elif cond == "severe_fog+uwb_nlos_burst":
            uwb_c = uwb_burst
        else:
            uwb_c = uwb_hold
        s_het = het_model.predict_sigma(uwb_c)

        for m_name, mode in METHODS:
            out = run_anchor_aided_ekf(
                vo_d, uwb_c, anchors, t_split, t_end, mode=mode,
                vis_model=vis_model, uwb_sigma=uwb_sigma, uwb_edge_sigmas=s_het,
                base_vo_sigma=vo_sigma, cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
            )
            rows.append({
                "seq": seq,
                "is_obstacle": is_obstacle,
                "cond": cond,
                "is_asym": is_asym,
                "method": m_name,
                "n_uwb_cal": len(uwb_cal),
                "n_uwb_hold": len(uwb_c),
                **out,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Confirmatory v4 Single-UAV Evaluation.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--prune-raw", action="store_true")
    parser.add_argument("--seqs", nargs="*", default=None)
    args = parser.parse_args()

    exp_df = pd.read_csv(PROJECT_ROOT / "configs" / "miluv_experiments.csv")
    const_map = dict(zip(exp_df["experiment"], exp_df["anchor_constellation"].astype(str)))
    catalog = json.loads((PROJECT_ROOT / "audit" / "miluv_catalog.json").read_text(encoding="utf-8"))

    ext_mod = _load_mod("extract_multi", "scripts/02c_extract_multi_seq.py")
    t3_mod = _load_mod("task3_additions", "scripts/06_task3_additions.py")
    st_mod = _load_mod("task3_stats", "scripts/06_task3_stats.py")

    out_dir = PROJECT_ROOT / "results" / "v4"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    target_seqs = args.seqs if args.seqs else (NON_OBSTACLE_FLIGHTS + OBSTACLE_FLIGHTS)
    all_rows = []
    for i, seq in enumerate(target_seqs, 1):
        ckpt = ckpt_dir / f"{seq}.csv"
        if ckpt.exists():
            print(f"[{i}/{len(target_seqs)}] Resuming {seq} from checkpoint.", flush=True)
            all_rows.extend(pd.read_csv(ckpt).to_dict(orient="records"))
            continue
        is_obs = seq in OBSTACLE_FLIGHTS
        t0 = time.time()
        rows = run_one_flight(
            seq, const_map[seq], is_obs, ext_mod, t3_mod, catalog,
            download_missing=args.download_missing, prune_raw=args.prune_raw,
        )
        pd.DataFrame(rows).to_csv(ckpt, index=False)
        all_rows.extend(rows)
        print(f"[{i}/{len(target_seqs)}] {seq} done in {time.time()-t0:.1f}s.", flush=True)

    df_runs = pd.DataFrame(all_rows)
    df_runs.to_csv(out_dir / "v4_runs.csv", index=False)

    # Confirmatory stats strictly on NON-OBSTACLE flights (N=14 if full)
    df_conf = df_runs[(~df_runs["is_obstacle"]) & (df_runs["is_asym"])].copy()
    seq_df = df_conf.groupby(["seq", "method"], as_index=False)[["rmse", "cov95", "anees", "abs_pr_err", "uwb_rej"]].mean()
    seq_df.to_csv(out_dir / "v4_per_flight_non_obstacle.csv", index=False)

    n_flights = seq_df["seq"].nunique()
    if n_flights >= 8:
        stats_rows = []
        piv_rmse = seq_df.pivot(index="seq", columns="method", values="rmse")
        piv_cov = seq_df.pivot(index="seq", columns="method", values="cov95")
        for fam, piv, lower_better in [("rmse_k4", piv_rmse, True), ("cov95_k4", piv_cov, False)]:
            raw_p = []
            tmp = []
            for comp_name, _ in METHODS[1:]:
                a = piv["OASA-EKF (Anchor)"].to_numpy()
                b = piv[comp_name].to_numpy()
                d = (a - b) if lower_better else (b - a)
                wx = st_mod.exact_paired_wilcoxon(d)
                raw_p.append(float(wx["p_exact"]))
                tmp.append({
                    "family": fam, "comparator": comp_name, "n_flights": n_flights,
                    "mean_anchor": float(a.mean()), "mean_comp": float(b.mean()),
                    "mean_diff_a_minus_b": float((a - b).mean()),
                    "wins": int(np.sum(d < 0.0)), "losses": int(np.sum(d > 0.0)),
                    "p_exact": float(wx["p_exact"]),
                })
            p_adj = st_mod.holm_adjust(raw_p)
            for row, pa in zip(tmp, p_adj):
                row["p_holm"] = float(pa)
                row["sig_005"] = bool(pa < 0.05)
                stats_rows.append(row)
        pd.DataFrame(stats_rows).to_csv(out_dir / "v4_confirmatory_stats.csv", index=False)

    # Separate descriptive summary for obstacle flights (real NLOS)
    df_obs = df_runs[df_runs["is_obstacle"]].copy()
    if len(df_obs) > 0:
        obs_sum = df_obs.groupby(["seq", "is_asym", "method"], as_index=False)[["rmse", "cov95", "uwb_rej"]].mean()
        obs_sum.to_csv(out_dir / "v4_obstacle_flights_desc.csv", index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
