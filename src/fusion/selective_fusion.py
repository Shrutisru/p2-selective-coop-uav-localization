"""Baseline selective cooperative EKF policies (independent, equal, soft_weighted, selective_rw, selective_cv)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.fusion.advanced_selective import _ensure_psd, _sever_cross_cov, _traj_metrics


def run_selective_fusion(
    vo_data: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    policy: str = "equal",
    grid_hz: float = 10.0,
    uwb_sigma: float = 0.35,
    uwb_edge_sigmas: np.ndarray | None = None,
    base_vo_sigma: float = 0.0080,
    cv_alpha: float = 0.95,
    cv_sigma_a: float = 0.35,
    cv_init_vel_std: float = 0.35,
    rel_prob: dict[str, np.ndarray] | None = None,
    rel_flags_override: dict[str, np.ndarray] | None = None,
    rw_sigma: float = 0.14,
    soft_max_sigma: float = 0.15,
    init_from_est: bool = True,
) -> dict:
    """Run baseline cooperative EKF policies on the common 10 Hz 6D state grid."""
    dt = 1.0 / grid_hz
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)
    n_rob = len(robots)
    r_idx = {r: i for i, r in enumerate(robots)}
    is_sel = policy in ("selective_rw", "selective_cv")

    vo_est, vo_gt = {}, {}
    for r in robots:
        d = vo_data[r]
        t_src = np.asarray(d["timestamps"], dtype=np.float64)
        vo_est[r] = np.column_stack([np.interp(t_grid, t_src, d["pos_est"][:, c]) for c in range(3)])
        vo_gt[r] = np.column_stack([np.interp(t_grid, t_src, d["pos_gt"][:, c]) for c in range(3)])

    dim = 6 * n_rob
    x = np.zeros(dim, dtype=np.float64)
    P = np.zeros((dim, dim), dtype=np.float64)
    vel_ema = np.zeros((n_rob, 3), dtype=np.float64)
    prev_rel = np.ones(n_rob, dtype=bool)

    for i, r in enumerate(robots):
        sp = slice(6 * i, 6 * i + 3)
        sv = slice(6 * i + 3, 6 * i + 6)
        x[sp] = vo_est[r][0] if init_from_est else vo_gt[r][0]
        P[sp, sp] = (0.05 ** 2) * np.eye(3)
        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)

    uwb_valid = uwb_df.reset_index(drop=True)
    sig_arr = (
        np.asarray(uwb_edge_sigmas, dtype=np.float64)
        if uwb_edge_sigmas is not None
        else np.full(len(uwb_valid), float(uwb_sigma), dtype=np.float64)
    )
    order = np.argsort(uwb_valid["timestamp"].to_numpy(dtype=np.float64))
    t_uwb = uwb_valid["timestamp"].to_numpy(dtype=np.float64)[order]
    rg_uwb = uwb_valid["range"].to_numpy(dtype=np.float64)[order]
    fr_uwb = uwb_valid["from_robot"].to_numpy()[order]
    to_uwb = uwb_valid["to_robot"].to_numpy()[order]
    sg_uwb = sig_arr[order]
    u_ptr = 0
    n_uwb = len(t_uwb)
    while u_ptr < n_uwb and t_uwb[u_ptr] < t_grid[0]:
        u_ptr += 1

    est_hist = np.zeros((n_steps, n_rob, 3), dtype=np.float64)
    cov_pos_hist = np.zeros((n_steps, n_rob, 3, 3), dtype=np.float64)
    for i in range(n_rob):
        est_hist[0, i] = x[6 * i:6 * i + 3]
        cov_pos_hist[0, i] = P[6 * i:6 * i + 3, 6 * i:6 * i + 3]

    min_eig_all = float("inf")
    uwb_sym = uwb_dir = uwb_rej = 0
    I_dim = np.eye(dim, dtype=np.float64)

    G_cv = np.vstack([0.5 * (dt ** 2) * np.eye(3), dt * np.eye(3)])
    Q_cv = (cv_sigma_a ** 2) * (G_cv @ G_cv.T)
    Q_cv[:3, :3] += 1e-6 * np.eye(3)
    F_cv = np.eye(6, dtype=np.float64)
    F_cv[:3, 3:] = cv_alpha * dt * np.eye(3)
    F_cv[3:, 3:] = cv_alpha * np.eye(3)

    for k in range(1, n_steps):
        tk = t_grid[k]
        cur_rel = np.ones(n_rob, dtype=bool)
        if is_sel:
            for i, r in enumerate(robots):
                if rel_flags_override is not None:
                    cur_rel[i] = bool(rel_flags_override[r][k])
                elif rel_prob is not None:
                    cur_rel[i] = bool(rel_prob[r][k] >= 0.5)

        F = np.zeros((dim, dim), dtype=np.float64)
        Q = np.zeros((dim, dim), dtype=np.float64)
        for i, r in enumerate(robots):
            sl = slice(6 * i, 6 * i + 6)
            sp = slice(6 * i, 6 * i + 3)
            sv = slice(6 * i + 3, 6 * i + 6)
            dvo = vo_est[r][k] - vo_est[r][k - 1]
            v_meas = dvo / dt

            if policy == "soft_weighted":
                p_k = float(rel_prob[r][k]) if rel_prob is not None else 1.0
                p_eff = float(np.clip(p_k, 0.05, 1.0))
                sig_vo = float(min(base_vo_sigma / p_eff, soft_max_sigma))
                x[sp] = x[sp] + dvo
                F[sp, sp] = np.eye(3)
                Q[sp, sp] = (sig_vo ** 2) * np.eye(3)
                vel_ema[i] = 0.65 * vel_ema[i] + 0.35 * np.clip(v_meas, -2.5, 2.5)
                x[sv] = vel_ema[i]
                P[sv, :] = 0.0
                P[:, sv] = 0.0
                P[sv, sv] = (0.20 ** 2) * np.eye(3)
                Q[sv, sv] = (0.05 ** 2) * np.eye(3)
            elif (not is_sel) or cur_rel[i]:
                x[sp] = x[sp] + dvo
                F[sp, sp] = np.eye(3)
                Q[sp, sp] = (base_vo_sigma ** 2) * np.eye(3)
                vel_ema[i] = 0.65 * vel_ema[i] + 0.35 * np.clip(v_meas, -2.5, 2.5)
                x[sv] = vel_ema[i]
                P[sv, :] = 0.0
                P[:, sv] = 0.0
                P[sv, sv] = (0.20 ** 2) * np.eye(3)
                Q[sv, sv] = (0.05 ** 2) * np.eye(3)
            elif policy == "selective_rw":
                # Random-walk coasting (zero velocity prediction, inflated position Q)
                F[sp, sp] = np.eye(3)
                Q[sp, sp] = (rw_sigma ** 2) * np.eye(3)
                x[sv] = 0.0
                P[sv, :] = 0.0
                P[:, sv] = 0.0
                P[sv, sv] = (0.20 ** 2) * np.eye(3)
                Q[sv, sv] = (0.05 ** 2) * np.eye(3)
            else:
                # selective_cv: 6D damped constant velocity
                if prev_rel[i]:
                    x[sv] = vel_ema[i].copy()
                    P[sv, :] = 0.0
                    P[:, sv] = 0.0
                    P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                x[sl] = F_cv @ x[sl]
                F[sl, sl] = F_cv
                Q[sl, sl] = Q_cv

        P = F @ P @ F.T + Q
        P, me = _ensure_psd(P)
        min_eig_all = min(min_eig_all, me)

        if is_sel:
            _sever_cross_cov(P, n_rob, cur_rel)

        # UWB updates
        while u_ptr < n_uwb and t_uwb[u_ptr] <= tk:
            fr, to = fr_uwb[u_ptr], to_uwb[u_ptr]
            z = float(rg_uwb[u_ptr])
            sig_r = float(max(sg_uwb[u_ptr], 0.05))
            u_ptr += 1

            if policy == "independent":
                continue
            if (fr not in r_idx) or (to not in r_idx) or (fr == to):
                continue
            if not np.isfinite(z) or z <= 0.05 or z >= 50.0:
                uwb_rej += 1
                continue

            i, j = r_idx[fr], r_idx[to]
            diff = x[6 * i:6 * i + 3] - x[6 * j:6 * j + 3]
            d_hat = float(np.linalg.norm(diff))
            if d_hat < 0.05:
                uwb_rej += 1
                continue
            u = diff / d_hat
            innov = z - d_hat
            rel_i, rel_j = bool(cur_rel[i]), bool(cur_rel[j])

            if is_sel and (not rel_i) and (not rel_j):
                uwb_rej += 1
                continue

            if (not is_sel) or (rel_i and rel_j):
                H = np.zeros((1, dim), dtype=np.float64)
                H[0, 6 * i:6 * i + 3] = u
                H[0, 6 * j:6 * j + 3] = -u
                r_var = sig_r ** 2
                S = float((H @ P @ H.T)[0, 0] + r_var)
                nis_signed = innov / float(np.sqrt(max(S, 1e-12)))
                if (nis_signed ** 2) > 16.0:
                    uwb_rej += 1
                    continue
                w_huber = max(1.0, abs(nis_signed) / 2.0)
                R_eff = r_var * w_huber
                S_eff = float((H @ P @ H.T)[0, 0] + R_eff)
                K = (P @ H.T) / S_eff
                x = x + (K[:, 0] * innov)
                IKH = I_dim - K @ H
                P = IKH @ P @ IKH.T + (K @ K.T) * R_eff
                P, me = _ensure_psd(P)
                min_eig_all = min(min_eig_all, me)
                uwb_sym += 1
            else:
                if (not rel_i) and rel_j:
                    t_ag, a_ag, sign_u = i, j, 1.0
                else:
                    t_ag, a_ag, sign_u = j, i, -1.0
                u_t = sign_u * u
                slt = slice(6 * t_ag, 6 * t_ag + 6)
                spa = slice(6 * a_ag, 6 * a_ag + 3)

                H_loc = np.zeros((1, 6), dtype=np.float64)
                H_loc[0, :3] = u_t
                r_var = sig_r ** 2 + float(u_t @ P[spa, spa] @ u_t)
                P_loc = P[slt, slt]
                S = float((H_loc @ P_loc @ H_loc.T)[0, 0] + r_var)
                nis_signed = innov / float(np.sqrt(max(S, 1e-12)))
                if (nis_signed ** 2) > 36.0:
                    uwb_rej += 1
                    continue
                w_huber = max(1.0, abs(nis_signed) / 2.0)
                R_eff = r_var * w_huber
                S_eff = float((H_loc @ P_loc @ H_loc.T)[0, 0] + R_eff)
                K_loc = (P_loc @ H_loc.T) / S_eff
                x[slt] = x[slt] + (K_loc[:, 0] * innov)
                IKH_loc = np.eye(6) - K_loc @ H_loc
                P[slt, slt] = IKH_loc @ P_loc @ IKH_loc.T + (K_loc @ K_loc.T) * R_eff
                P[slt, slt], me = _ensure_psd(P[slt, slt])
                _sever_cross_cov(P, n_rob, cur_rel)
                min_eig_all = min(min_eig_all, me)
                uwb_dir += 1

        prev_rel = cur_rel.copy()
        for i in range(n_rob):
            est_hist[k, i] = x[6 * i:6 * i + 3]
            cov_pos_hist[k, i] = P[6 * i:6 * i + 3, 6 * i:6 * i + 3]

    out = {}
    all_sq = []
    for i, r in enumerate(robots):
        tm = _traj_metrics(est_hist[:, i], vo_gt[r])
        tm["cov_pos"] = cov_pos_hist[:, i]
        out[r] = tm
        all_sq.append(np.sum((est_hist[:, i] - vo_gt[r]) ** 2, axis=1))
    out["__aggregate__"] = {"rmse": float(np.sqrt(np.mean(np.concatenate(all_sq))))}
    out["__stats__"] = {
        "min_eig": min_eig_all,
        "uwb_sym": uwb_sym,
        "uwb_dir": uwb_dir,
        "uwb_rej": uwb_rej,
    }
    return out
