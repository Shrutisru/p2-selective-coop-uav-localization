#!/usr/bin/env python3
"""Extract keyframe-stride Stereo KLT-PnP VO trajectories and visual indicators.

Uses calibrated stereo pairs (infra1 + infra2, ~5.0 cm baseline) so trajectories
have metric scale directly from stereo triangulation (no Sim(3) scale leakage).
Only rigid SE(3) alignment (R, t, unit scale) is fit on the first 25% calibration
split. In Scenario (b), fog + low-light degradation is applied to ifo003 ONLY on
the holdout window (t > t_split) so calibration stays clean and runtime failure is
evaluated cleanly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.degradation.transforms import apply_fog_and_low_light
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
    """Compute rigid SE(3) alignment (R, t) with unit scale minimizing || R @ src + t - dst ||^2."""
    assert src.shape == dst.shape and src.shape[0] >= 3
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / src.shape[0]
    u_mat, _, vt_mat = np.linalg.svd(cov)
    s_sign = np.eye(3, dtype=np.float64)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
        s_sign[2, 2] = -1.0
    r_mat = u_mat @ s_sign @ vt_mat
    t_vec = mu_dst - (r_mat @ mu_src)
    return r_mat, t_vec


def path_length(xyz: np.ndarray) -> float:
    if len(xyz) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))


def _triangulate_stereo_klt(
    img_l: np.ndarray,
    img_r: np.ndarray,
    k_mat: np.ndarray,
    baseline_m: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Detect corners in left image, KLT-match to right image, return (pts_2d, pts_3d, n_detected)."""
    pts_l = cv2.goodFeaturesToTrack(
        img_l, maxCorners=600, qualityLevel=0.01, minDistance=12, blockSize=7
    )
    if pts_l is None or len(pts_l) < 15:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), 0

    n_detected = len(pts_l)
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    pts_r, st_lr, _ = cv2.calcOpticalFlowPyrLK(img_l, img_r, pts_l, None, **lk_params)
    pts_l_back, st_rl, _ = cv2.calcOpticalFlowPyrLK(img_r, img_l, pts_r, None, **lk_params)

    fb_err = np.linalg.norm(pts_l.reshape(-1, 2) - pts_l_back.reshape(-1, 2), axis=1)
    p_l = pts_l.reshape(-1, 2)
    p_r = pts_r.reshape(-1, 2)

    disp = p_l[:, 0] - p_r[:, 0]
    epipolar_err = np.abs(p_l[:, 1] - p_r[:, 1])

    valid = (
        (st_lr.ravel() == 1)
        & (st_rl.ravel() == 1)
        & (fb_err < 1.5)
        & (epipolar_err <= 2.5)
        & (disp > 0.6)
        & (disp < 140.0)
    )
    if np.sum(valid) < 12:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), n_detected

    p_l_val = p_l[valid]
    disp_val = disp[valid]
    fx, fy = k_mat[0, 0], k_mat[1, 1]
    cx, cy = k_mat[0, 2], k_mat[1, 2]

    z_m = (fx * baseline_m) / disp_val
    depth_mask = (z_m >= 0.25) & (z_m <= 12.0)
    if np.sum(depth_mask) < 12:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), n_detected

    p_l_val = p_l_val[depth_mask]
    z_m = z_m[depth_mask]
    x_m = (p_l_val[:, 0] - cx) * z_m / fx
    y_m = (p_l_val[:, 1] - cy) * z_m / fy
    pts_3d = np.column_stack([x_m, y_m, z_m]).astype(np.float64)
    return p_l_val.astype(np.float32), pts_3d, n_detected


def run_stereo_vo(
    stereo_pairs: list[tuple[float, Path, Path]],
    k_mat: np.ndarray,
    baseline_m: float,
    degrade_after_t: float | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run keyframe-stride Stereo KLT-PnP VO on (t, left_path, right_path) pairs."""
    n = len(stereo_pairs)
    timestamps = np.array([t for t, _, _ in stereo_pairs], dtype=np.float64)
    pos_local = np.zeros((n, 3), dtype=np.float64)
    feature_count = np.zeros(n, dtype=np.int32)
    inlier_count = np.zeros(n, dtype=np.int32)
    inlier_ratio = np.zeros(n, dtype=np.float32)
    mean_parallax = np.zeros(n, dtype=np.float32)
    valid_transition = np.zeros(n, dtype=np.int32)

    rng = np.random.default_rng(seed)
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    r_wc = np.eye(3, dtype=np.float64)
    p_wc = np.zeros(3, dtype=np.float64)
    prev_step = np.zeros(3, dtype=np.float64)
    prev_img_l = None
    prev_pts_2d = None
    prev_pts_3d = None

    desc_label = "degraded-holdout" if degrade_after_t is not None else "clean"
    for idx, (ts, p_l_path, p_r_path) in enumerate(
        tqdm(stereo_pairs, desc=f"  StereoVO ({desc_label})", leave=False, mininterval=5.0)
    ):
        img_l = cv2.imread(str(p_l_path), cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(str(p_r_path), cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            pos_local[idx] = p_wc
            continue

        if degrade_after_t is not None and ts > degrade_after_t:
            img_l = apply_fog_and_low_light(img_l, fog_severity=0.84, low_light_gain=0.22, gamma=2.8, noise_std=14.0, rng=rng)
            img_r = apply_fog_and_low_light(img_r, fog_severity=0.84, low_light_gain=0.22, gamma=2.8, noise_std=14.0, rng=rng)

        cur_pts_2d, cur_pts_3d, n_det = _triangulate_stereo_klt(img_l, img_r, k_mat, baseline_m)
        feature_count[idx] = n_det

        if idx == 0 or prev_img_l is None or prev_pts_2d is None or len(prev_pts_2d) < 15:
            pos_local[idx] = p_wc
            prev_img_l, prev_pts_2d, prev_pts_3d = img_l, cur_pts_2d, cur_pts_3d
            continue

        # Track previous left 3D-backed features into current left image
        p_in = prev_pts_2d.reshape(-1, 1, 2)
        p_next, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_img_l, img_l, p_in, None, **lk_params)
        p_back, st_b, _ = cv2.calcOpticalFlowPyrLK(img_l, prev_img_l, p_next, None, **lk_params)

        fb_err = np.linalg.norm(prev_pts_2d - p_back.reshape(-1, 2), axis=1)
        h, w = img_l.shape
        p_n = p_next.reshape(-1, 2)
        in_bounds = (p_n[:, 0] >= 0) & (p_n[:, 0] < w) & (p_n[:, 1] >= 0) & (p_n[:, 1] < h)
        tracked_mask = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.5) & in_bounds

        n_tracked = int(np.sum(tracked_mask))
        if n_tracked < 15:
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step
            pos_local[idx] = p_wc
            prev_img_l, prev_pts_2d, prev_pts_3d = img_l, cur_pts_2d, cur_pts_3d
            continue

        obj_pts = prev_pts_3d[tracked_mask]
        img_pts = p_n[tracked_mask].astype(np.float64)
        parallax = float(np.median(np.linalg.norm(img_pts - prev_pts_2d[tracked_mask], axis=1)))
        mean_parallax[idx] = parallax

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            k_mat,
            None,
            iterationsCount=200,
            reprojectionError=2.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        n_inl = len(inliers) if (ok and inliers is not None) else 0
        inlier_count[idx] = n_inl
        inlier_ratio[idx] = float(n_inl) / float(n_tracked)

        if ok and n_inl >= 15:
            r_rel, _ = cv2.Rodrigues(rvec)
            step_cam = -(r_rel.T @ tvec.ravel())
            step_norm = float(np.linalg.norm(step_cam))
            if step_norm < 0.8:
                step_world = r_wc @ step_cam
                p_wc = p_wc + step_world
                r_wc = r_wc @ r_rel.T
                prev_step = step_world
                valid_transition[idx] = 1
            else:
                p_wc = p_wc + 0.5 * prev_step
                prev_step = 0.5 * prev_step
        else:
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step

        pos_local[idx] = p_wc
        prev_img_l, prev_pts_2d, prev_pts_3d = img_l, cur_pts_2d, cur_pts_3d

    return {
        "timestamps": timestamps,
        "pos_local": pos_local,
        "feature_count": feature_count,
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "mean_parallax": mean_parallax,
        "valid_transition": valid_transition,
    }


def align_and_save(
    vo_out: dict[str, np.ndarray],
    pos_gt: np.ndarray,
    t_split: float,
    out_path: Path,
) -> dict[str, float]:
    """Align metric Stereo VO via calibration-only SE(3) (unit scale) and save .npz."""
    ts = vo_out["timestamps"]
    cal_mask = ts <= t_split
    holdout_mask = ~cal_mask

    r_align, t_align = kabsch_se3(vo_out["pos_local"][cal_mask], pos_gt[cal_mask])
    pos_est = (vo_out["pos_local"] @ r_align.T) + t_align

    err = np.linalg.norm(pos_est - pos_gt, axis=1)
    cal_rmse = float(np.sqrt(np.mean(err[cal_mask] ** 2)))
    hold_rmse = float(np.sqrt(np.mean(err[holdout_mask] ** 2)))

    est_len = path_length(pos_est[holdout_mask])
    gt_len = path_length(pos_gt[holdout_mask])
    len_ratio = est_len / max(gt_len, 1e-6)
    valid_pct = 100.0 * float(np.mean(vo_out["valid_transition"][holdout_mask]))
    mean_inl = float(np.mean(vo_out["inlier_count"][holdout_mask]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        timestamps=ts,
        pos_est=pos_est,
        pos_gt=pos_gt,
        is_holdout=holdout_mask,
        feature_count=vo_out["feature_count"],
        inlier_count=vo_out["inlier_count"],
        inlier_ratio=vo_out["inlier_ratio"],
        mean_parallax=vo_out["mean_parallax"],
        valid_transition=vo_out["valid_transition"],
    )
    return {
        "cal_rmse": cal_rmse,
        "hold_rmse": hold_rmse,
        "path_len_ratio": len_ratio,
        "valid_pct": valid_pct,
        "mean_inliers": mean_inl,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract keyframe Stereo VO for MILUV pilot.")
    parser.add_argument("--seq-dir", type=Path, default=Path("data/raw/default_3_random_0"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/default_3_random_0"))
    parser.add_argument("--cal-frac", type=float, default=0.25)
    parser.add_argument("--stride", type=int, default=3, help="Keyframe stride on 30 Hz stereo pairs (default: 3 -> ~10 Hz).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mocap_by_robot = {r: load_mocap(args.seq_dir, r) for r in ROBOTS}
    t_start, t_end = common_overlap_window(mocap_by_robot)
    t_split = t_start + args.cal_frac * (t_end - t_start)

    print(f"Common overlap: [{t_start:.3f}, {t_end:.3f}] s (dur={t_end - t_start:.3f} s)")
    print(f"Calibration split (first {args.cal_frac*100:.0f}%): <= {t_split:.3f} s | Holdout: > {t_split:.3f} s")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seq_dir": str(args.seq_dir),
        "robots": ROBOTS,
        "t_start": t_start,
        "t_end": t_end,
        "t_split": t_split,
        "cal_frac": args.cal_frac,
        "vo_mode": "stereo_klt_pnp",
        "stride": args.stride,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for r in ROBOTS:
        k_mat, _ = load_camera_intrinsics(r)
        baseline_m = load_stereo_baseline(r)
        pairs = pair_stereo_images(args.seq_dir, r, t_min=t_start, t_max=t_end)[:: args.stride]
        pos_gt = interpolate_mocap_positions(mocap_by_robot[r], np.array([t for t, _, _ in pairs]))

        print(f"\nProcessing {r} (clean, {len(pairs)} keyframes, baseline={baseline_m*100:.2f} cm)...")
        vo_clean = run_stereo_vo(pairs, k_mat, baseline_m, degrade_after_t=None)
        st_c = align_and_save(vo_clean, pos_gt, t_split, args.out_dir / "clean" / f"{r}.npz")
        print(
            f"  {r} [clean]   : cal_RMSE={st_c['cal_rmse']:.3f} m | holdout_RMSE={st_c['hold_rmse']:.3f} m | "
            f"path_ratio={st_c['path_len_ratio']:.2f} | valid_tx={st_c['valid_pct']:.1f}% | "
            f"mean_inliers={st_c['mean_inliers']:.1f}"
        )

        if r in ("ifo001", "ifo002"):
            align_and_save(vo_clean, pos_gt, t_split, args.out_dir / "degraded" / f"{r}.npz")
        else:
            print(f"Processing {r} (degraded holdout > {t_split:.3f}s: fog + low-light)...")
            vo_deg = run_stereo_vo(pairs, k_mat, baseline_m, degrade_after_t=t_split, seed=123)
            st_d = align_and_save(vo_deg, pos_gt, t_split, args.out_dir / "degraded" / f"{r}.npz")
            print(
                f"  {r} [degraded]: cal_RMSE={st_d['cal_rmse']:.3f} m | holdout_RMSE={st_d['hold_rmse']:.3f} m | "
                f"path_ratio={st_d['path_len_ratio']:.2f} | valid_tx={st_d['valid_pct']:.1f}% | "
                f"mean_inliers={st_d['mean_inliers']:.1f}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
