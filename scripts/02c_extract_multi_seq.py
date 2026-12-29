#!/usr/bin/env python3
"""Download (optional), extract clean & degraded Stereo KLT-PnP VO for multiple MILUV sequences,
and optionally prune heavy raw images while preserving mocap.csv + uwb_range.csv."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.degradation.transforms import (
    apply_camera_blackout,
    apply_depth_aware_fog_stereo,
    apply_fog_and_low_light,
    apply_motion_blur,
)
from src.vo.miluv_loader import (
    common_overlap_window,
    interpolate_mocap_positions,
    load_camera_intrinsics,
    load_mocap,
    load_stereo_baseline,
    pair_stereo_images,
)

ROBOTS = ["ifo001", "ifo002", "ifo003"]


def kabsch_se3(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    cov = ((dst - mu_dst).T @ (src - mu_src)) / src.shape[0]
    u_mat, _, vt_mat = np.linalg.svd(cov)
    s_sign = np.eye(3, dtype=np.float64)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
        s_sign[2, 2] = -1.0
    r_mat = u_mat @ s_sign @ vt_mat
    return r_mat, mu_dst - (r_mat @ mu_src)


def _triangulate_stereo_klt(img_l: np.ndarray, img_r: np.ndarray, k_mat: np.ndarray, baseline_m: float):
    pts_l = cv2.goodFeaturesToTrack(img_l, maxCorners=600, qualityLevel=0.01, minDistance=12, blockSize=7)
    if pts_l is None or len(pts_l) < 15:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), 0
    n_det = len(pts_l)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    pts_r, st_lr, _ = cv2.calcOpticalFlowPyrLK(img_l, img_r, pts_l, None, **lk)
    pts_lb, st_rl, _ = cv2.calcOpticalFlowPyrLK(img_r, img_l, pts_r, None, **lk)
    fb_err = np.linalg.norm(pts_l.reshape(-1, 2) - pts_lb.reshape(-1, 2), axis=1)
    p_l, p_r = pts_l.reshape(-1, 2), pts_r.reshape(-1, 2)
    disp = p_l[:, 0] - p_r[:, 0]
    epi = np.abs(p_l[:, 1] - p_r[:, 1])
    valid = (st_lr.ravel() == 1) & (st_rl.ravel() == 1) & (fb_err < 1.5) & (epi <= 2.5) & (disp > 0.6) & (disp < 140.0)
    if np.sum(valid) < 12:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), n_det
    p_lv, dv = p_l[valid], disp[valid]
    fx, fy, cx, cy = k_mat[0, 0], k_mat[1, 1], k_mat[0, 2], k_mat[1, 2]
    z_m = (fx * baseline_m) / dv
    dm = (z_m >= 0.25) & (z_m <= 12.0)
    if np.sum(dm) < 12:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), n_det
    p_lv, z_m = p_lv[dm], z_m[dm]
    pts_3d = np.column_stack([(p_lv[:, 0] - cx) * z_m / fx, (p_lv[:, 1] - cy) * z_m / fy, z_m]).astype(np.float64)
    return p_lv.astype(np.float32), pts_3d, n_det


def run_stereo_vo_mode(
    stereo_pairs: list[tuple[float, Path, Path]],
    k_mat: np.ndarray,
    baseline_m: float,
    t_split: float,
    deg_mode: str = "clean",
    seed: int = 123,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    n = len(stereo_pairs)
    timestamps = np.array([t for t, _, _ in stereo_pairs], dtype=np.float64)
    pos_local = np.zeros((n, 3), dtype=np.float64)
    feature_count = np.zeros(n, dtype=np.int32)
    inlier_count = np.zeros(n, dtype=np.int32)
    inlier_ratio = np.zeros(n, dtype=np.float32)
    mean_parallax = np.zeros(n, dtype=np.float32)
    valid_transition = np.zeros(n, dtype=np.int32)
    img_brightness = np.zeros(n, dtype=np.float32)
    img_lapvar = np.zeros(n, dtype=np.float32)

    rng = np.random.default_rng(seed)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    r_wc = np.eye(3, dtype=np.float64)
    p_wc = np.zeros(3, dtype=np.float64)
    prev_step = np.zeros(3, dtype=np.float64)
    prev_img_l = prev_pts_2d = prev_pts_3d = None

    gt_clean_hold = []
    hold_k = 0

    for idx, (ts, pl_p, pr_p) in enumerate(
        tqdm(stereo_pairs, desc=f"  VO[{deg_mode}]", leave=False, mininterval=8.0)
    ):
        img_l = cv2.imread(str(pl_p), cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(str(pr_p), cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            pos_local[idx] = p_wc
            continue

        if deg_mode != "clean" and ts > t_split:
            is_clean_frame = False
            if deg_mode == "severe_fog":
                img_l = apply_fog_and_low_light(img_l, fog_severity=0.84, low_light_gain=0.22, gamma=2.8, noise_std=14.0, rng=rng)
                img_r = apply_fog_and_low_light(img_r, fog_severity=0.84, low_light_gain=0.22, gamma=2.8, noise_std=14.0, rng=rng)
            elif deg_mode == "mild_fog_lowlight":
                img_l = apply_fog_and_low_light(img_l, fog_severity=0.55, low_light_gain=0.45, gamma=1.8, noise_std=8.0, rng=rng)
                img_r = apply_fog_and_low_light(img_r, fog_severity=0.55, low_light_gain=0.45, gamma=1.8, noise_std=8.0, rng=rng)
            elif deg_mode == "motion_blur":
                img_l = apply_motion_blur(img_l, kernel_size=19, angle_deg=15.0, intensity_scale=0.80, noise_std=6.0, rng=rng)
                img_r = apply_motion_blur(img_r, kernel_size=19, angle_deg=15.0, intensity_scale=0.80, noise_std=6.0, rng=rng)
            elif deg_mode == "intermittent_fog":
                if 50 <= (hold_k % 200) < 150:
                    img_l = apply_fog_and_low_light(img_l, fog_severity=0.84, low_light_gain=0.22, gamma=2.8, noise_std=14.0, rng=rng)
                    img_r = apply_fog_and_low_light(img_r, fog_severity=0.84, low_light_gain=0.22, gamma=2.8, noise_std=14.0, rng=rng)
                else:
                    is_clean_frame = True
            elif deg_mode == "camera_blackout":
                if 50 <= (hold_k % 200) < 130:
                    img_l = apply_camera_blackout(img_l, intensity_scale=0.03, noise_std=2.0, rng=rng)
                    img_r = apply_camera_blackout(img_r, intensity_scale=0.03, noise_std=2.0, rng=rng)
                else:
                    is_clean_frame = True
            elif deg_mode == "depth_fog":
                img_l, img_r = apply_depth_aware_fog_stereo(
                    img_l, img_r, fx=float(k_mat[0, 0]), baseline_m=baseline_m,
                    beta=0.50, low_light_gain=0.35, gamma=2.2, noise_std=10.0, rng=rng,
                )
            gt_clean_hold.append(is_clean_frame)
            hold_k += 1

        img_brightness[idx] = float(np.mean(img_l))
        img_lapvar[idx] = float(cv2.Laplacian(img_l, cv2.CV_64F).var())

        cur_pts_2d, cur_pts_3d, n_det = _triangulate_stereo_klt(img_l, img_r, k_mat, baseline_m)
        feature_count[idx] = n_det

        if idx == 0 or prev_img_l is None or prev_pts_2d is None or len(prev_pts_2d) < 15:
            pos_local[idx] = p_wc
            prev_img_l, prev_pts_2d, prev_pts_3d = img_l, cur_pts_2d, cur_pts_3d
            continue

        p_in = prev_pts_2d.reshape(-1, 1, 2)
        p_next, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_img_l, img_l, p_in, None, **lk)
        p_back, st_b, _ = cv2.calcOpticalFlowPyrLK(img_l, prev_img_l, p_next, None, **lk)
        fb_err = np.linalg.norm(prev_pts_2d - p_back.reshape(-1, 2), axis=1)
        h, w = img_l.shape
        p_n = p_next.reshape(-1, 2)
        in_b = (p_n[:, 0] >= 0) & (p_n[:, 0] < w) & (p_n[:, 1] >= 0) & (p_n[:, 1] < h)
        tm = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.5) & in_b
        n_tr = int(np.sum(tm))
        if n_tr < 15:
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step
            pos_local[idx] = p_wc
            prev_img_l, prev_pts_2d, prev_pts_3d = img_l, cur_pts_2d, cur_pts_3d
            continue

        obj_pts = prev_pts_3d[tm]
        img_pts = p_n[tm].astype(np.float64)
        mean_parallax[idx] = float(np.median(np.linalg.norm(img_pts - prev_pts_2d[tm], axis=1)))
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, k_mat, None,
            iterationsCount=200, reprojectionError=2.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
        n_inl = len(inliers) if (ok and inliers is not None) else 0
        inlier_count[idx] = n_inl
        inlier_ratio[idx] = float(n_inl) / float(n_tr)

        if ok and n_inl >= 15:
            r_rel, _ = cv2.Rodrigues(rvec)
            step_cam = -(r_rel.T @ tvec.ravel())
            if float(np.linalg.norm(step_cam)) < 0.8:
                step_w = r_wc @ step_cam
                p_wc = p_wc + step_w
                r_wc = r_wc @ r_rel.T
                prev_step = step_w
                valid_transition[idx] = 1
            else:
                p_wc = p_wc + 0.5 * prev_step
                prev_step = 0.5 * prev_step
        else:
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step

        pos_local[idx] = p_wc
        prev_img_l, prev_pts_2d, prev_pts_3d = img_l, cur_pts_2d, cur_pts_3d

    sidecar = np.array(gt_clean_hold, dtype=bool) if deg_mode in ("intermittent_fog", "camera_blackout") else None
    return {
        "timestamps": timestamps,
        "pos_local": pos_local,
        "feature_count": feature_count,
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "mean_parallax": mean_parallax,
        "valid_transition": valid_transition,
        "img_brightness": img_brightness,
        "img_lapvar": img_lapvar,
    }, sidecar


def align_and_save(vo_out: dict[str, np.ndarray], pos_gt: np.ndarray, t_split: float, out_path: Path, sidecar: np.ndarray | None = None) -> float:
    ts = vo_out["timestamps"]
    cal_mask = ts <= t_split
    hold_mask = ~cal_mask
    r_al, t_al = kabsch_se3(vo_out["pos_local"][cal_mask], pos_gt[cal_mask])
    pos_est = (vo_out["pos_local"] @ r_al.T) + t_al
    hold_rmse = float(np.sqrt(np.mean(np.sum((pos_est[hold_mask] - pos_gt[hold_mask]) ** 2, axis=1))))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        timestamps=ts,
        pos_est=pos_est,
        pos_gt=pos_gt,
        is_holdout=hold_mask,
        feature_count=vo_out["feature_count"],
        inlier_count=vo_out["inlier_count"],
        inlier_ratio=vo_out["inlier_ratio"],
        mean_parallax=vo_out["mean_parallax"],
        valid_transition=vo_out["valid_transition"],
        img_brightness=vo_out["img_brightness"],
        img_lapvar=vo_out["img_lapvar"],
    )
    if sidecar is not None:
        np.save(out_path.with_suffix(".gt_clean.npy"), sidecar)
    return hold_rmse


def download_sequence(seq: str, catalog_path: Path, raw_root: Path) -> Path:
    seq_dir = raw_root / seq
    if (seq_dir / "ifo001" / "infra1").exists():
        print(f"[SKIP DOWNLOAD] Raw images already present: {seq_dir}")
        return seq_dir
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))["files"]
    match = next((f for f in cat if f["name"] == f"{seq}.zip"), None)
    if match is None:
        raise FileNotFoundError(f"{seq}.zip not found in {catalog_path}")
    url = match["download_url"]
    zip_path = raw_root / f"{seq}.zip"
    raw_root.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {seq}.zip ({match['size_mb']:.1f} MB) from {url} ...")
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(zip_path), url], check=True)
    print(f"[EXTRACT] {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        tops = {Path(n).parts[0] for n in zf.namelist() if n.strip()}
        if seq in tops:
            zf.extractall(raw_root)
        else:
            seq_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(seq_dir)
    zip_path.unlink(missing_ok=True)
    return seq_dir


def prune_heavy_raw(seq_dir: Path) -> None:
    """Delete raw image folders & huge passive/CIR files; KEEP mocap.csv and uwb_range.csv!"""
    for r in ROBOTS:
        rdir = seq_dir / r
        if not rdir.exists():
            continue
        for sub in list(rdir.iterdir()):
            if sub.is_dir():
                shutil.rmtree(sub, ignore_errors=True)
            elif sub.is_file() and sub.name not in ("mocap.csv", "uwb_range.csv", "imu.csv"):
                sub.unlink(missing_ok=True)
    print(f"[PRUNED] Kept lightweight CSVs (mocap/uwb_range/imu) in {seq_dir}")


def process_sequence(seq: str, catalog_path: Path, raw_root: Path, proc_root: Path, cal_frac: float = 0.25, stride: int = 3, include_depth_fog: bool = True, prune_raw: bool = False) -> None:
    out_dir = proc_root / seq
    done_marker = out_dir / "degradations" / ("depth_fog" if include_depth_fog else "camera_blackout") / "ifo003.npz"
    if (out_dir / "metadata.json").exists() and done_marker.exists() and (raw_root / seq / "ifo001" / "uwb_range.csv").exists():
        print(f"[ALREADY PROCESSED] {seq} -> skipping.")
        return

    seq_dir = download_sequence(seq, catalog_path, raw_root)
    mocap_by_robot = {r: load_mocap(seq_dir, r) for r in ROBOTS}
    t_start, t_end = common_overlap_window(mocap_by_robot)
    t_split = t_start + cal_frac * (t_end - t_start)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seq_dir": f"data/raw/{seq}",
        "robots": ROBOTS,
        "t_start": t_start,
        "t_end": t_end,
        "t_split": t_split,
        "cal_frac": cal_frac,
        "vo_mode": "stereo_klt_pnp",
        "stride": stride,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n=== Extracting {seq} | overlap=[{t_start:.2f}, {t_end:.2f}]s (dur={t_end-t_start:.1f}s) ===")

    # 1) Clean VO for all 3 robots
    pairs_map, gt_map, k_map, base_map = {}, {}, {}, {}
    for r in ROBOTS:
        k_mat, _ = load_camera_intrinsics(r, config_dir=PROJECT_ROOT / "configs")
        base_m = load_stereo_baseline(r, config_dir=PROJECT_ROOT / "configs")
        pairs = pair_stereo_images(seq_dir, r, t_min=t_start, t_max=t_end)[::stride]
        pos_gt = interpolate_mocap_positions(mocap_by_robot[r], np.array([t for t, _, _ in pairs]))
        pairs_map[r], gt_map[r], k_map[r], base_map[r] = pairs, pos_gt, k_mat, base_m

        out_c = out_dir / "clean" / f"{r}.npz"
        if not out_c.exists():
            vo_c, _ = run_stereo_vo_mode(pairs, k_mat, base_m, t_split, deg_mode="clean")
            rmse = align_and_save(vo_c, pos_gt, t_split, out_c)
            print(f"  {r} clean ({len(pairs)} kf): hold_RMSE={rmse:.3f} m")

    # 2) Degraded runs (ifo003 all modes + ifo002 severe_fog for genuine two_agent_fog)
    deg_jobs = [
        ("severe_fog", "ifo003", 123),
        ("severe_fog", "ifo002", 456),
        ("mild_fog_lowlight", "ifo003", 124),
        ("motion_blur", "ifo003", 125),
        ("intermittent_fog", "ifo003", 126),
        ("camera_blackout", "ifo003", 127),
    ]
    if include_depth_fog:
        deg_jobs.append(("depth_fog", "ifo003", 128))

    for deg_name, r, sd in deg_jobs:
        out_p = out_dir / "degradations" / deg_name / f"{r}.npz"
        if out_p.exists():
            continue
        vo_d, sc = run_stereo_vo_mode(pairs_map[r], k_map[r], base_map[r], t_split, deg_mode=deg_name, seed=sd)
        rmse = align_and_save(vo_d, gt_map[r], t_split, out_p, sidecar=sc)
        print(f"  {r} {deg_name:<18}: hold_RMSE={rmse:.3f} m")

    if prune_raw:
        prune_heavy_raw(seq_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "audit/miluv_catalog.json")
    ap.add_argument("--prune-raw", action="store_true")
    ap.add_argument("--no-depth-fog", action="store_true")
    args = ap.parse_args()

    for seq in args.seqs:
        process_sequence(
            seq,
            catalog_path=args.catalog,
            raw_root=PROJECT_ROOT / "data/raw",
            proc_root=PROJECT_ROOT / "data/processed",
            include_depth_fog=not args.no_depth_fog,
            prune_raw=args.prune_raw,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
