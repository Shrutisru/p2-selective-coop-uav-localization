"""Cooperative multi-UAV EKF range fusion with bounded covariance & strict asymmetric gating."""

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


def _path_length(xyz: np.ndarray) -> float:
    if len(xyz) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))


def run_cooperative_fusion(
    vo_by_robot: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    mode: FusionMode,
    grid_hz: float = 10.0,
    uwb_sigma: float = 0.18,
    base_vo_sigma: float = 0.04,
    max_vo_sigma: float = 0.35,
    max_pos_std: float = 3.0,
    nis_gate: float = 16.0,
    oracle_err_thresh: float = 1.0,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Run cooperative localization on the holdout segment under the selected fusion mode."""
    n_robots = len(robots)
    robot_to_idx = {r: i for i, r in enumerate(robots)}
    dt = 1.0 / grid_hz
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)

    pos_vo = {}
    pos_gt = {}
    local_err = {}
    local_step_err = {}
    for r in robots:
        d = vo_by_robot[r]
        t_src = d["timestamps"]
        p_est = _interp_3d(t_src, d["pos_est"], t_grid)
        p_gt = _interp_3d(t_src, d["pos_gt"], t_grid)
        pos_vo[r] = p_est
        pos_gt[r] = p_gt

        raw_err = np.linalg.norm(p_est - p_gt, axis=1)
        local_err[r] = pd.Series(raw_err).rolling(window=10, min_periods=1).mean().to_numpy()
        # Incremental step error (used for bounded process noise scaling in oracle_weighted)
        step_est = np.vstack([np.zeros((1, 3)), np.diff(p_est, axis=0)])
        step_gt = np.vstack([np.zeros((1, 3)), np.diff(p_gt, axis=0)])
        step_diff = np.linalg.norm(step_est - step_gt, axis=1)
        local_step_err[r] = pd.Series(step_diff).rolling(window=10, min_periods=1).mean().to_numpy()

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

    x = np.concatenate([pos_vo[r][0] for r in robots])
    p_cov = np.eye(3 * n_robots, dtype=np.float64) * (0.20 ** 2)
    r_meas = uwb_sigma ** 2
    max_var = max_pos_std ** 2

    traj_est = np.zeros((n_steps, n_robots, 3), dtype=np.float64)
    traj_est[0] = x.reshape(n_robots, 3)

    for k in range(1, n_steps):
        # 1. VO odometry prediction with bounded covariance inflation
        for i, r in enumerate(robots):
            sl = slice(3 * i, 3 * i + 3)
            delta = pos_vo[r][k] - pos_vo[r][k - 1]
            x[sl] = x[sl] + delta

            if mode == "oracle_weighted":
                sigma_i = float(np.clip(base_vo_sigma + local_step_err[r][k], base_vo_sigma, max_vo_sigma))
            else:
                sigma_i = base_vo_sigma
            p_cov[sl, sl] += (sigma_i ** 2) * np.eye(3)

            # Cap per-axis variance to prevent covariance explosion on rank-1 updates
            for d_idx in range(3 * i, 3 * i + 3):
                if p_cov[d_idx, d_idx] > max_var:
                    p_cov[d_idx, d_idx] = max_var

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
                u_vec = diff / dist

                if mode == "oracle_selective":
                    rel_i = float(local_err[robots[i]][k]) < oracle_err_thresh
                    rel_j = float(local_err[robots[j]][k]) < oracle_err_thresh
                    if not rel_i and not rel_j:
                        continue

                    if rel_i and not rel_j:
                        # Strict directional update: i is untouched (state & covariance)
                        p_ii = p_cov[sl_i, sl_i]
                        p_jj = p_cov[sl_j, sl_j]
                        s_innov = float(u_vec @ (p_ii + p_jj) @ u_vec + r_meas)
                        if s_innov <= 1e-9 or (innov ** 2) / s_innov > nis_gate:
                            continue
                        h_j = -u_vec.reshape(1, 3)
                        k_j = (p_jj @ h_j.T) / s_innov  # (3, 1)
                        x[sl_j] = x[sl_j] + (k_j[:, 0] * innov)
                        i_kh_j = np.eye(3) - k_j @ h_j
                        r_eff = r_meas + float(u_vec @ p_ii @ u_vec)
                        p_cov[sl_j, sl_j] = i_kh_j @ p_jj @ i_kh_j.T + (k_j @ k_j.T) * r_eff
                        # Clear cross-covariance between i and j so i remains isolated
                        p_cov[sl_i, sl_j] = 0.0
                        p_cov[sl_j, sl_i] = 0.0
                        continue

                    if rel_j and not rel_i:
                        # Strict directional update: j is untouched (state & covariance)
                        p_ii = p_cov[sl_i, sl_i]
                        p_jj = p_cov[sl_j, sl_j]
                        s_innov = float(u_vec @ (p_ii + p_jj) @ u_vec + r_meas)
                        if s_innov <= 1e-9 or (innov ** 2) / s_innov > nis_gate:
                            continue
                        h_i = u_vec.reshape(1, 3)
                        k_i = (p_ii @ h_i.T) / s_innov  # (3, 1)
                        x[sl_i] = x[sl_i] + (k_i[:, 0] * innov)
                        i_kh_i = np.eye(3) - k_i @ h_i
                        r_eff = r_meas + float(u_vec @ p_jj @ u_vec)
                        p_cov[sl_i, sl_i] = i_kh_i @ p_ii @ i_kh_i.T + (k_i @ k_i.T) * r_eff
                        p_cov[sl_i, sl_j] = 0.0
                        p_cov[sl_j, sl_i] = 0.0
                        continue

                # Symmetric update (equal, oracle_weighted, or reliable-to-reliable in oracle_selective)
                h_row = np.zeros((1, 3 * n_robots), dtype=np.float64)
                h_row[0, sl_i] = u_vec
                h_row[0, sl_j] = -u_vec
                s_innov = float((h_row @ p_cov @ h_row.T)[0, 0] + r_meas)
                if s_innov <= 1e-9 or (innov ** 2) / s_innov > nis_gate:
                    continue
                k_gain = (p_cov @ h_row.T) / s_innov
                x = x + (k_gain[:, 0] * innov)
                i_kh = np.eye(3 * n_robots) - k_gain @ h_row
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
        plen_ratio = _path_length(est_r) / max(_path_length(gt_r), 1e-6)
        results[r] = {
            "pos_est": est_r,
            "pos_gt": gt_r,
            "rmse": rmse,
            "path_length_ratio": plen_ratio,
        }

    results["__aggregate__"] = {
        "rmse": float(np.sqrt(np.mean(np.concatenate(all_sq_errs))))
    }
    return results
