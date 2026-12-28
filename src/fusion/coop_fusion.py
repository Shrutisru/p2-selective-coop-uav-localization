"""Cooperative multi-UAV EKF/WLS range fusion methods for oracle feasibility testing."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

FusionMode = Literal["independent", "equal", "oracle_weighted", "oracle_selective"]


def _interp_3d(t_src: np.ndarray, xyz_src: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            np.interp(t_query, t_src, xyz_src[:, 0]),
            np.interp(t_query, t_src, xyz_src[:, 1]),
            np.interp(t_query, t_src, xyz_src[:, 2]),
        ]
    )


def run_cooperative_fusion(
    vo_by_robot: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    mode: FusionMode,
    grid_hz: float = 15.0,
    uwb_sigma: float = 0.18,
    base_vo_sigma: float = 0.04,
    oracle_err_thresh: float = 0.75,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Run cooperative localization on the holdout segment under the selected fusion mode.

    Returns per-robot estimated positions, ground-truth positions, and holdout ATE RMSE.
    """
    n_robots = len(robots)
    robot_to_idx = {r: i for i, r in enumerate(robots)}
    dt = 1.0 / grid_hz
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)

    pos_vo = {}
    pos_gt = {}
    local_err = {}
    for r in robots:
        d = vo_by_robot[r]
        t_src = d["timestamps"]
        p_est = _interp_3d(t_src, d["pos_est"], t_grid)
        p_gt = _interp_3d(t_src, d["pos_gt"], t_grid)
        pos_vo[r] = p_est
        pos_gt[r] = p_gt
        # Rolling RMS of true local VO error (used ONLY by oracle_* modes)
        raw_err = np.linalg.norm(p_est - p_gt, axis=1)
        local_err[r] = pd.Series(raw_err).rolling(window=15, min_periods=1).mean().to_numpy()

    # Filter UWB measurements to holdout window and map to nearest grid step
    uwb_hold = uwb_df[
        (uwb_df["timestamp"] >= t_hold_start) & (uwb_df["timestamp"] <= t_hold_end)
    ].copy()
    uwb_t = uwb_hold["timestamp"].to_numpy(dtype=np.float64)
    step_indices = np.clip(np.round((uwb_t - t_hold_start) / dt).astype(int), 0, n_steps - 1)
    uwb_by_step: list[list[tuple[int, int, float]]] = [[] for _ in range(n_steps)]
    for k_step, (_, row) in zip(step_indices, uwb_hold.iterrows()):
        i = robot_to_idx[row["from_robot"]]
        j = robot_to_idx[row["to_robot"]]
        uwb_by_step[k_step].append((i, j, float(row["range"])))

    # Initialize state from VO at t_hold_start (no GT leakage)
    x = np.concatenate([pos_vo[r][0] for r in robots])
    p_cov = np.eye(3 * n_robots, dtype=np.float64) * (0.25 ** 2)
    r_meas = uwb_sigma ** 2

    traj_est = np.zeros((n_steps, n_robots, 3), dtype=np.float64)
    traj_est[0] = x.reshape(n_robots, 3)

    for k in range(1, n_steps):
        # 1. VO odometry prediction
        for i, r in enumerate(robots):
            sl = slice(3 * i, 3 * i + 3)
            delta = pos_vo[r][k] - pos_vo[r][k - 1]
            x[sl] = x[sl] + delta

            if mode in ("oracle_weighted", "oracle_selective"):
                sigma_i = max(base_vo_sigma, 0.35 * float(local_err[r][k]))
            else:
                sigma_i = base_vo_sigma
            p_cov[sl, sl] += (sigma_i ** 2) * np.eye(3)

        # 2. UWB range updates
        if mode != "independent":
            for i, j, z_range in uwb_by_step[k]:
                sl_i = slice(3 * i, 3 * i + 3)
                sl_j = slice(3 * j, 3 * j + 3)
                diff = x[sl_i] - x[sl_j]
                dist = float(np.linalg.norm(diff))
                if dist < 1e-4:
                    continue
                innov = z_range - dist
                if abs(innov) > 12.0:
                    continue

                u_vec = diff / dist
                h_row = np.zeros((1, 3 * n_robots), dtype=np.float64)
                h_row[0, sl_i] = u_vec
                h_row[0, sl_j] = -u_vec

                s_innov = float((h_row @ p_cov @ h_row.T)[0, 0] + r_meas)
                if s_innov <= 1e-9:
                    continue
                k_gain = (p_cov @ h_row.T) / s_innov  # (9, 1)

                if mode == "oracle_selective":
                    rel_i = float(local_err[robots[i]][k]) < oracle_err_thresh
                    rel_j = float(local_err[robots[j]][k]) < oracle_err_thresh
                    if not rel_i and not rel_j:
                        continue
                    # Asymmetric gating: reliable agents reject updates from degraded agents
                    if rel_i and not rel_j:
                        k_gain[sl_i, 0] = 0.0
                    elif rel_j and not rel_i:
                        k_gain[sl_j, 0] = 0.0

                x = x + (k_gain[:, 0] * innov)
                i_kh = np.eye(3 * n_robots) - k_gain @ h_row
                # Joseph form guarantees symmetric PSD covariance even with masked gain
                p_cov = i_kh @ p_cov @ i_kh.T + (k_gain @ k_gain.T) * r_meas

        traj_est[k] = x.reshape(n_robots, 3)

    results: dict[str, dict[str, np.ndarray | float]] = {}
    all_sq_errs = []
    for i, r in enumerate(robots):
        est_r = traj_est[:, i, :]
        gt_r = pos_gt[r]
        sq_err = np.sum((est_r - gt_r) ** 2, axis=1)
        all_sq_errs.append(sq_err)
        rmse = float(np.sqrt(np.mean(sq_err)))
        results[r] = {"pos_est": est_r, "pos_gt": gt_r, "rmse": rmse}

    results["__aggregate__"] = {
        "rmse": float(np.sqrt(np.mean(np.concatenate(all_sq_errs))))
    }
    return results
