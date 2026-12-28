"""Cooperative multi-UAV EKF range fusion with PSD-safe covariance & strict asymmetric gating."""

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


def _cap_covariance_psd(p_cov: np.ndarray, n_robots: int, max_var: float) -> None:
    """Cap per-robot variance via congruence scaling D @ P @ D (preserves symmetry & PSD)."""
    for i in range(n_robots):
        sl = slice(3 * i, 3 * i + 3)
        max_d = float(np.max(np.diag(p_cov[sl, sl])))
        if max_d > max_var:
            s = float(np.sqrt(max_var / max_d))
            p_cov[sl, :] *= s
            p_cov[:, sl] *= s


def run_cooperative_fusion(
    vo_by_robot: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    mode: FusionMode,
    grid_hz: float = 10.0,
    uwb_sigma: float = 0.34,
    base_vo_sigma: float = 0.011,
    init_pos_std: float = 0.12,
    max_vo_sigma: float = 0.15,
    degraded_vo_sigma: float = 0.12,
    max_pos_std: float = 2.5,
    nis_gate: float = 16.0,
    nis_gate_degraded: float = 36.0,
    huber_delta: float = 0.45,
    oracle_err_thresh: float = 0.5,
    unreliable_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Run cooperative localization on the holdout segment under the selected fusion mode."""
    n_robots = len(robots)
    robot_to_idx = {r: i for i, r in enumerate(robots)}
    dt = 1.0 / grid_hz
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)

    pos_vo: dict[str, np.ndarray] = {}
    pos_gt: dict[str, np.ndarray] = {}
    local_err: dict[str, np.ndarray] = {}
    local_step_err: dict[str, np.ndarray] = {}

    for r in robots:
        d = vo_by_robot[r]
        t_src = d["timestamps"]
        p_est = _interp_3d(t_src, d["pos_est"], t_grid)
        p_gt = _interp_3d(t_src, d["pos_gt"], t_grid)
        pos_vo[r] = p_est
        pos_gt[r] = p_gt

        raw_err = np.linalg.norm(p_est - p_gt, axis=1)
        local_err[r] = pd.Series(raw_err).rolling(window=10, min_periods=1).mean().to_numpy()
        step_est = np.vstack([np.zeros((1, 3)), np.diff(p_est, axis=0)])
        step_gt = np.vstack([np.zeros((1, 3)), np.diff(p_gt, axis=0)])
        step_diff = np.linalg.norm(step_est - step_gt, axis=1)
        local_step_err[r] = pd.Series(step_diff).rolling(window=10, min_periods=1).mean().to_numpy()

    if unreliable_mask is not None:
        rel_flags = np.ones((n_steps, n_robots), dtype=bool)
        for i, r in enumerate(robots):
            if r in unreliable_mask:
                m = np.asarray(unreliable_mask[r], dtype=bool)
                if len(m) != n_steps:
                    raise ValueError(f"unreliable_mask[{r}] length {len(m)} != {n_steps}")
                rel_flags[:, i] = ~m
    else:
        rel_flags = np.column_stack(
            [local_err[r] < oracle_err_thresh for r in robots]
        )

    uwb_hold = uwb_df[
        (uwb_df["timestamp"] >= t_hold_start)
        & (uwb_df["timestamp"] <= t_hold_end)
        & uwb_df["from_robot"].isin(robots)
        & uwb_df["to_robot"].isin(robots)
        & (uwb_df["from_robot"] != uwb_df["to_robot"])
    ].copy()
    uwb_t = uwb_hold["timestamp"].to_numpy(dtype=np.float64)
    step_indices = np.clip(np.round((uwb_t - t_hold_start) / dt).astype(int), 0, n_steps - 1)
    uwb_by_step: list[list[tuple[int, int, float]]] = [[] for _ in range(n_steps)]
    for k_step, (_, row) in zip(step_indices, uwb_hold.iterrows()):
        i = robot_to_idx[row["from_robot"]]
        j = robot_to_idx[row["to_robot"]]
        uwb_by_step[k_step].append((i, j, float(row["range"])))

    x = np.concatenate([pos_vo[r][0] for r in robots])
    p_cov = np.eye(3 * n_robots, dtype=np.float64) * (init_pos_std ** 2)
    r_meas = uwb_sigma ** 2
    max_var = max_pos_std ** 2
    eye3 = np.eye(3, dtype=np.float64)
    eye3n = np.eye(3 * n_robots, dtype=np.float64)

    traj_est = np.zeros((n_steps, n_robots, 3), dtype=np.float64)
    traj_est[0] = x.reshape(n_robots, 3)

    n_total = 0
    n_sym = 0
    n_dir = 0
    n_rej = 0
    min_eig = float(np.linalg.eigvalsh(p_cov)[0])

    for k in range(1, n_steps):
        is_rel = rel_flags[k]

        # 1. VO prediction
        for i, r in enumerate(robots):
            sl = slice(3 * i, 3 * i + 3)
            x[sl] = x[sl] + (pos_vo[r][k] - pos_vo[r][k - 1])

            if mode == "oracle_weighted":
                sigma_i = float(np.clip(base_vo_sigma + local_step_err[r][k], base_vo_sigma, max_vo_sigma))
            elif mode == "oracle_selective" and not is_rel[i]:
                sigma_i = degraded_vo_sigma
            else:
                sigma_i = base_vo_sigma

            p_cov[sl, sl] += (sigma_i ** 2) * eye3

        # Guarantee block isolation of unreliable robots (exact principal submatrices -> PSD)
        if mode == "oracle_selective":
            for i in range(n_robots):
                if not is_rel[i]:
                    sl_i = slice(3 * i, 3 * i + 3)
                    for o in range(n_robots):
                        if o != i:
                            sl_o = slice(3 * o, 3 * o + 3)
                            p_cov[sl_i, sl_o] = 0.0
                            p_cov[sl_o, sl_i] = 0.0

        _cap_covariance_psd(p_cov, n_robots, max_var)

        # 2. UWB range updates
        if mode != "independent":
            for i, j, z_range in uwb_by_step[k]:
                n_total += 1
                sl_i = slice(3 * i, 3 * i + 3)
                sl_j = slice(3 * j, 3 * j + 3)
                diff = x[sl_i] - x[sl_j]
                dist = float(np.linalg.norm(diff))
                if dist < 0.05:
                    n_rej += 1
                    continue
                innov = z_range - dist
                u_vec = diff / dist

                if mode == "oracle_selective":
                    rel_i = bool(is_rel[i])
                    rel_j = bool(is_rel[j])
                    if not rel_i and not rel_j:
                        n_rej += 1
                        continue

                    if rel_i != rel_j:
                        # Strict directional update: reliable anchor untouched (state & covariance)
                        anc_sl = sl_i if rel_i else sl_j
                        tgt_sl = sl_j if rel_i else sl_i
                        h_tgt = (-u_vec if rel_i else u_vec).reshape(1, 3)

                        p_anc = p_cov[anc_sl, anc_sl]
                        p_tgt = p_cov[tgt_sl, tgt_sl]
                        r_eff = r_meas + float(u_vec @ p_anc @ u_vec)
                        s_raw = float((h_tgt @ p_tgt @ h_tgt.T)[0, 0] + r_eff)
                        if s_raw <= 1e-9 or (innov ** 2) / s_raw > nis_gate_degraded:
                            n_rej += 1
                            continue

                        r_rob = r_eff * (abs(innov) / huber_delta if abs(innov) > huber_delta else 1.0)
                        s_rob = float((h_tgt @ p_tgt @ h_tgt.T)[0, 0] + r_rob)
                        k_tgt = (p_tgt @ h_tgt.T) / s_rob
                        x[tgt_sl] = x[tgt_sl] + (k_tgt[:, 0] * innov)
                        i_kh_tgt = eye3 - k_tgt @ h_tgt
                        p_new = i_kh_tgt @ p_tgt @ i_kh_tgt.T + (k_tgt @ k_tgt.T) * r_rob
                        p_cov[tgt_sl, tgt_sl] = 0.5 * (p_new + p_new.T)
                        n_dir += 1
                        continue

                # Symmetric update (equal, oracle_weighted, or reliable-to-reliable in oracle_selective)
                h_row = np.zeros((1, 3 * n_robots), dtype=np.float64)
                h_row[0, sl_i] = u_vec
                h_row[0, sl_j] = -u_vec
                s_raw = float((h_row @ p_cov @ h_row.T)[0, 0] + r_meas)
                if s_raw <= 1e-9 or (innov ** 2) / s_raw > nis_gate:
                    n_rej += 1
                    continue

                r_rob = r_meas * (abs(innov) / huber_delta if abs(innov) > huber_delta else 1.0)
                s_rob = float((h_row @ p_cov @ h_row.T)[0, 0] + r_rob)
                k_gain = (p_cov @ h_row.T) / s_rob
                x = x + (k_gain[:, 0] * innov)
                i_kh = eye3n - k_gain @ h_row
                p_cov = i_kh @ p_cov @ i_kh.T + (k_gain @ k_gain.T) * r_rob
                p_cov = 0.5 * (p_cov + p_cov.T)
                n_sym += 1

        if k % 10 == 0:
            min_eig = min(min_eig, float(np.linalg.eigvalsh(p_cov)[0]))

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
            "timestamps": t_grid,
            "pos_est": est_r,
            "pos_gt": gt_r,
            "rmse": rmse,
            "path_length_ratio": plen_ratio,
        }

    results["__aggregate__"] = {
        "rmse": float(np.sqrt(np.mean(np.concatenate(all_sq_errs))))
    }
    results["__stats__"] = {
        "uwb_total": float(n_total),
        "uwb_sym": float(n_sym),
        "uwb_dir": float(n_dir),
        "uwb_rej": float(n_rej),
        "min_eig": min_eig,
    }
    return results
