#!/usr/bin/env python3
"""Extract lightweight monocular ORB-VO trajectories and visual indicators.

Runs on infra1/ for ifo001, ifo002, and ifo003 under two scenarios:
  (a) clean: all 3 UAVs use raw infra1 images
  (b) degraded: ifo001 & ifo002 clean, ifo003 with synthetic heavy fog + low-light

Aligns local VO to MoCap ground truth using ONLY the first 25% calibration split
(Umeyama Sim(3)) to prevent holdout leakage, and caches results to
data/processed/default_3_random_0/.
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
    list_images,
    load_camera_intrinsics,
    load_mocap,
)

ROBOTS = ["ifo001", "ifo002", "ifo003"]


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Sim(3) alignment (s, R, t) minimizing || s * R @ src + t - dst ||^2."""
    assert src.shape == dst.shape and src.shape[0] >= 3
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_src < 1e-9:
        return 1.0, np.eye(3, dtype=np.float64), mu_dst - mu_src

    cov = (dst_c.T @ src_c) / src.shape[0]
    u_mat, d_vec, vt_mat = np.linalg.svd(cov)
    s_sign = np.eye(3, dtype=np.float64)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
        s_sign[2, 2] = -1.0

    r_mat = u_mat @ s_sign @ vt_mat
    scale = float(np.sum(d_vec * np.diag(s_sign)) / var_src)
    scale = float(np.clip(scale, 0.05, 50.0))
    t_vec = mu_dst - scale * (r_mat @ mu_src)
    return scale, r_mat, t_vec


def run_orb_vo(
    images: list[tuple[float, Path]],
    k_mat: np.ndarray,
    degrade: bool = False,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run lightweight ORB monocular VO on an image sequence."""
    n = len(images)
    timestamps = np.array([t for t, _ in images], dtype=np.float64)
    pos_local = np.zeros((n, 3), dtype=np.float64)
    feature_count = np.zeros(n, dtype=np.int32)
    inlier_count = np.zeros(n, dtype=np.int32)
    inlier_ratio = np.zeros(n, dtype=np.float32)
    mean_parallax = np.zeros(n, dtype=np.float32)

    orb = cv2.ORB_create(nfeatures=800, fastThreshold=15)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    rng = np.random.default_rng(seed)

    r_wc = np.eye(3, dtype=np.float64)
    p_wc = np.zeros(3, dtype=np.float64)
    prev_step = np.zeros(3, dtype=np.float64)
    prev_kp = None
    prev_des = None

    desc_label = "degraded" if degrade else "clean"
    for idx, (_, img_path) in enumerate(
        tqdm(images, desc=f"  VO ({desc_label})", leave=False, mininterval=5.0)
    ):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            pos_local[idx] = p_wc
            continue

        if degrade:
            img = apply_fog_and_low_light(img, rng=rng)

        kp, des = orb.detectAndCompute(img, None)
        feature_count[idx] = len(kp) if kp is not None else 0

        if idx == 0 or prev_des is None or des is None or len(kp) < 12 or len(prev_kp) < 12:
            pos_local[idx] = p_wc
            prev_kp, prev_des = kp, des
            continue

        matches = matcher.match(prev_des, des)
        if len(matches) < 12:
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step
            pos_local[idx] = p_wc
            prev_kp, prev_des = kp, des
            continue

        matches = sorted(matches, key=lambda m: m.distance)[:150]
        pts1 = np.float64([prev_kp[m.queryIdx].pt for m in matches])
        pts2 = np.float64([kp[m.trainIdx].pt for m in matches])

        parallax = float(np.median(np.linalg.norm(pts2 - pts1, axis=1)))
        mean_parallax[idx] = parallax

        if parallax < 0.35:
            pos_local[idx] = p_wc
            prev_kp, prev_des = kp, des
            continue

        try:
            e_mat, mask_e = cv2.findEssentialMat(
                pts1, pts2, k_mat, method=cv2.RANSAC, prob=0.999, threshold=1.5
            )
        except cv2.error:
            e_mat, mask_e = None, None
        if e_mat is None or mask_e is None or e_mat.shape != (3, 3):
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step
            pos_local[idx] = p_wc
            prev_kp, prev_des = kp, des
            continue

        try:
            inliers, r_rel, t_rel, _ = cv2.recoverPose(e_mat, pts1, pts2, k_mat, mask=mask_e)
        except cv2.error:
            inliers, r_rel, t_rel = 0, np.eye(3), np.zeros((3, 1))
        inlier_count[idx] = int(inliers)
        inlier_ratio[idx] = float(inliers) / float(len(matches))

        if inliers >= 12:
            r_wc = r_wc @ r_rel.T
            step = -(r_wc @ t_rel.ravel())
            p_wc = p_wc + step
            prev_step = step
        else:
            p_wc = p_wc + 0.5 * prev_step
            prev_step = 0.5 * prev_step

        pos_local[idx] = p_wc
        prev_kp, prev_des = kp, des

    return {
        "timestamps": timestamps,
        "pos_local": pos_local,
        "feature_count": feature_count,
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "mean_parallax": mean_parallax,
    }


def align_and_save(
    vo_out: dict[str, np.ndarray],
    pos_gt: np.ndarray,
    t_split: float,
    out_path: Path,
) -> tuple[float, float, float]:
    """Align local VO using calibration split (<= t_split) and save .npz."""
    ts = vo_out["timestamps"]
    cal_mask = ts <= t_split
    holdout_mask = ~cal_mask

    scale, r_align, t_align = umeyama_sim3(vo_out["pos_local"][cal_mask], pos_gt[cal_mask])
    pos_est = scale * (vo_out["pos_local"] @ r_align.T) + t_align

    err = np.linalg.norm(pos_est - pos_gt, axis=1)
    cal_rmse = float(np.sqrt(np.mean(err[cal_mask] ** 2)))
    hold_rmse = float(np.sqrt(np.mean(err[holdout_mask] ** 2)))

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
        sim3_scale=np.array([scale], dtype=np.float64),
    )
    return scale, cal_rmse, hold_rmse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract ORB-VO trajectories for MILUV pilot.")
    parser.add_argument("--seq-dir", type=Path, default=Path("data/raw/default_3_random_0"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/default_3_random_0"))
    parser.add_argument("--cal-frac", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mocap_by_robot = {r: load_mocap(args.seq_dir, r) for r in ROBOTS}
    t_start, t_end = common_overlap_window(mocap_by_robot)
    t_split = t_start + args.cal_frac * (t_end - t_start)

    print(f"Common overlap: [{t_start:.3f}, {t_end:.3f}] s (dur={t_end - t_start:.3f} s)")
    print(f"Calibration split (first {args.cal_frac*100:.0f}%): <= {t_split:.3f} s | Holdout: > {t_split:.3f} s")

    # Save sequence split metadata
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seq_dir": str(args.seq_dir),
        "robots": ROBOTS,
        "t_start": t_start,
        "t_end": t_end,
        "t_split": t_split,
        "cal_frac": args.cal_frac,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for r in ROBOTS:
        print(f"\nProcessing {r} (clean)...")
        k_mat, _ = load_camera_intrinsics(r)
        images = list_images(args.seq_dir, r, stream="infra1", t_min=t_start, t_max=t_end)
        pos_gt = interpolate_mocap_positions(mocap_by_robot[r], np.array([t for t, _ in images]))
        vo_clean = run_orb_vo(images, k_mat, degrade=False)
        scale, cal_rmse, hold_rmse = align_and_save(
            vo_clean, pos_gt, t_split, args.out_dir / "clean" / f"{r}.npz"
        )
        print(
            f"  {r} [clean]   : frames={len(images)}, scale={scale:.3f}, "
            f"cal_RMSE={cal_rmse:.3f} m, holdout_RMSE={hold_rmse:.3f} m, "
            f"mean_inliers={vo_clean['inlier_count'].mean():.1f}"
        )

        # In Scenario (b), ifo001 and ifo002 remain clean.
        if r in ("ifo001", "ifo002"):
            align_and_save(vo_clean, pos_gt, t_split, args.out_dir / "degraded" / f"{r}.npz")
        else:
            print(f"Processing {r} (degraded: fog + low-light)...")
            vo_deg = run_orb_vo(images, k_mat, degrade=True, seed=123)
            scale_d, cal_d, hold_d = align_and_save(
                vo_deg, pos_gt, t_split, args.out_dir / "degraded" / f"{r}.npz"
            )
            print(
                f"  {r} [degraded]: frames={len(images)}, scale={scale_d:.3f}, "
                f"cal_RMSE={cal_d:.3f} m, holdout_RMSE={hold_d:.3f} m, "
                f"mean_inliers={vo_deg['inlier_count'].mean():.1f}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
