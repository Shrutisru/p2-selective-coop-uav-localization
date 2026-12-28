"""PSD-safe cooperative EKF baselines, Safe-Sel v2, and 3-regime Observability+Severity-Aware Safe-Sel v3."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ensure_psd(P: np.ndarray, eig_floor: float = 1e-6) -> tuple[np.ndarray, float]:
    P = 0.5 * (P + P.T)
    vals, vecs = np.linalg.eigh(P)
    min_eig = float(vals[0])
    if min_eig < eig_floor:
        vals = np.maximum(vals, eig_floor)
        P = (vecs * vals) @ vecs.T
        P = 0.5 * (P + P.T)
    return P, min_eig


def _traj_metrics(est: np.ndarray, gt: np.ndarray) -> dict[str, float | np.ndarray]:
    err = np.linalg.norm(est - gt, axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    gt_steps = np.linalg.norm(np.diff(gt, axis=0), axis=1)
    est_steps = np.linalg.norm(np.diff(est, axis=0), axis=1)
    pr = float(np.sum(est_steps) / max(np.sum(gt_steps), 1e-6))
    p99_step = float(np.percentile(est_steps, 99)) if len(est_steps) else 0.0
    return {
        "rmse": rmse,
        "path_length_ratio": pr,
        "p99_step": p99_step,
        "pos_est": est.copy(),
        "pos_gt": gt.copy(),
    }


def _sever_cross_cov(P: np.ndarray, n_rob: int, eff_rel: np.ndarray) -> None:
    """Zero cross-covariance between any unreliable/guarded UAV and all reliable peers."""
    for i in range(n_rob):
        if not eff_rel[i]:
            sli = slice(6 * i, 6 * i + 6)
            for j in range(n_rob):
                if j != i and eff_rel[j]:
                    slj = slice(6 * j, 6 * j + 6)
                    P[sli, slj] = 0.0
                    P[slj, sli] = 0.0


def run_advanced_fusion(
    vo_data: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    mode: str = "safe_sel_v3",
    grid_hz: float = 10.0,
    uwb_sigma: float = 0.35,
    uwb_edge_sigmas: np.ndarray | None = None,
    base_vo_sigma: float = 0.0080,
    cv_alpha: float = 0.95,
    cv_sigma_a: float = 0.35,
    cv_init_vel_std: float = 0.35,
    rel_flags: dict[str, np.ndarray] | None = None,
    p_raw: dict[str, np.ndarray] | None = None,
    p_ema: dict[str, np.ndarray] | None = None,
    guard_raw_thresh: float = 0.15,
    min_track_inliers: float = 35.0,
    uwb_starve_s: float = 2.0,
    init_from_est: bool = True,
) -> dict:
    """
    Modes:
      - 'equal_no_gate'  : Equal-Weight EKF parity reference (4-sigma sanity gate)
      - 'equal_nis_only' : Classic Chi2_99% Mahalanobis/NIS UWB gate (NO visual scorer)
      - 'safe_sel_v2'    : Binary 6D damped CV + pre-isolation raw-drop guard (Q inflated) + asymmetric NLOS gate
      - 'safe_sel_v3'    : 3-regime Observability+Severity-Aware selective EKF:
                           (1) Clean: nominal VO + symmetric UWB
                           (2) Partial/mild deg (vtx==1 & inliers>=min_track_inliers): keep VO with
                               reliability-scaled Q inflation + exact outgoing directional isolation
                           (3) Severe failure/blackout: 6D damped CV if reliable UWB age <= uwb_starve_s,
                               else velocity-damped starved fallback (prevents sparse-UWB CV runaway)
                           + guard + asymmetric NLOS gate in all non-clean states.
    """
    dt = 1.0 / grid_hz
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)
    n_rob = len(robots)
    r_idx = {r: i for i, r in enumerate(robots)}
    is_sel = mode in ("safe_sel_v2", "safe_sel_v3")

    vo_est, vo_gt, vo_inl, vo_vtx = {}, {}, {}, {}
    for r in robots:
        d = vo_data[r]
        t_src = np.asarray(d["timestamps"], dtype=np.float64)
        vo_est[r] = np.column_stack([np.interp(t_grid, t_src, d["pos_est"][:, c]) for c in range(3)])
        vo_gt[r] = np.column_stack([np.interp(t_grid, t_src, d["pos_gt"][:, c]) for c in range(3)])
        sidx = np.clip(np.searchsorted(t_src, t_grid, side="right") - 1, 0, len(t_src) - 1)
        vo_inl[r] = d["inlier_count"][sidx].astype(np.float64)
        vo_vtx[r] = d["valid_transition"][sidx].astype(np.float64)

    dim = 6 * n_rob
    x = np.zeros(dim, dtype=np.float64)
    P = np.zeros((dim, dim), dtype=np.float64)
    vel_ema = np.zeros((n_rob, 3), dtype=np.float64)
    prev_eff_rel = np.ones(n_rob, dtype=bool)
    last_rel_uwb_t = np.full(n_rob, t_grid[0], dtype=np.float64)

    for i, r in enumerate(robots):
        sp = slice(6 * i, 6 * i + 3)
        sv = slice(6 * i + 3, 6 * i + 6)
        x[sp] = vo_est[r][0] if init_from_est else vo_gt[r][0]
        P[sp, sp] = (0.05 ** 2) * np.eye(3)
        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)

    uwb_valid = uwb_df.reset_index(drop=True)
    sig_arr = np.asarray(uwb_edge_sigmas, dtype=np.float64) if uwb_edge_sigmas is not None else np.full(len(uwb_valid), float(uwb_sigma), dtype=np.float64)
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
    for i in range(n_rob):
        est_hist[0, i] = x[6 * i:6 * i + 3]

    min_eig_all = float("inf")
    uwb_sym = uwb_dir = uwb_rej = uwb_guard = 0
    reg_clean = reg_soft_vo = reg_cv = reg_starved = 0
    I_dim = np.eye(dim, dtype=np.float64)

    G_cv = np.vstack([0.5 * (dt ** 2) * np.eye(3), dt * np.eye(3)])
    Q_cv = (cv_sigma_a ** 2) * (G_cv @ G_cv.T)
    Q_cv[:3, :3] += 1e-6 * np.eye(3)
    F_cv = np.eye(6, dtype=np.float64)
    F_cv[:3, 3:] = cv_alpha * dt * np.eye(3)
    F_cv[3:, 3:] = cv_alpha * np.eye(3)

    # Stronger damping for UWB-starved severe outage fallback
    F_starved = np.eye(6, dtype=np.float64)
    F_starved[:3, 3:] = 0.75 * dt * np.eye(3)
    F_starved[3:, 3:] = 0.75 * np.eye(3)
    Q_starved = (0.20 ** 2) * (G_cv @ G_cv.T)
    Q_starved[:3, :3] += (0.04 ** 2) * np.eye(3)

    for k in range(1, n_steps):
        tk = t_grid[k]

        cur_rel = np.ones(n_rob, dtype=bool)
        cur_guard = np.zeros(n_rob, dtype=bool)
        eff_rel = np.ones(n_rob, dtype=bool)
        if is_sel:
            for i, r in enumerate(robots):
                is_rel = bool(rel_flags[r][k]) if rel_flags is not None else True
                pr_k = float(p_raw[r][k]) if p_raw is not None else 1.0
                cur_rel[i] = is_rel
                if is_rel and pr_k < guard_raw_thresh:
                    cur_guard[i] = True
                eff_rel[i] = bool(is_rel and (not cur_guard[i]))

        # 1. Prediction step per UAV
        F = np.zeros((dim, dim), dtype=np.float64)
        Q = np.zeros((dim, dim), dtype=np.float64)
        for i, r in enumerate(robots):
            sl = slice(6 * i, 6 * i + 6)
            sp = slice(6 * i, 6 * i + 3)
            sv = slice(6 * i + 3, 6 * i + 6)
            dvo = vo_est[r][k] - vo_est[r][k - 1]
            v_meas = dvo / dt
            pr_k = float(p_raw[r][k]) if p_raw is not None else 1.0
            pe_k = float(p_ema[r][k]) if p_ema is not None else 1.0

            if eff_rel[i]:
                # Regime 1: Nominal reliable VO
                x[sp] = x[sp] + dvo
                F[sp, sp] = np.eye(3)
                Q[sp, sp] = (base_vo_sigma ** 2) * np.eye(3)
                if pr_k >= 0.70:
                    vel_ema[i] = 0.65 * vel_ema[i] + 0.35 * np.clip(v_meas, -2.5, 2.5)
                x[sv] = vel_ema[i]
                P[sv, :] = 0.0
                P[:, sv] = 0.0
                P[sv, sv] = (0.20 ** 2) * np.eye(3)
                Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                reg_clean += 1
            elif mode == "safe_sel_v2":
                if cur_guard[i]:
                    # Guarded pre-isolation step: heavily inflate VO uncertainty
                    dvo_norm = float(np.linalg.norm(dvo))
                    x[sp] = x[sp] + (dvo * (0.25 / dvo_norm) if dvo_norm > 0.25 else dvo)
                    F[sp, sp] = np.eye(3)
                    Q[sp, sp] = (0.10 ** 2) * np.eye(3)
                    x[sv] = vel_ema[i]
                    P[sv, :] = 0.0
                    P[:, sv] = 0.0
                    P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    reg_soft_vo += 1
                else:
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0
                        P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    x[sl] = F_cv @ x[sl]
                    F[sl, sl] = F_cv
                    Q[sl, sl] = Q_cv
                    reg_cv += 1
            else:
                # mode == "safe_sel_v3" (3-Regime Observability & Severity-Aware)
                tracking_intact = (vo_vtx[r][k] > 0.0) and (vo_inl[r][k] >= min_track_inliers)
                uwb_age = float(tk - last_rel_uwb_t[i])
                if tracking_intact:
                    # Regime 2: Partial / mild degradation -> keep intact VO with reliability-scaled Q inflation
                    p_eff = float(np.clip(pe_k, 0.05, 1.0))
                    sig_vo_eff = float(min(base_vo_sigma / p_eff, 0.15))
                    dvo_norm = float(np.linalg.norm(dvo))
                    x[sp] = x[sp] + (dvo * (0.30 / dvo_norm) if dvo_norm > 0.30 else dvo)
                    F[sp, sp] = np.eye(3)
                    Q[sp, sp] = (sig_vo_eff ** 2) * np.eye(3)
                    # Gently track velocity without poison spikes
                    v_safe = np.clip(v_meas, -2.0, 2.0)
                    vel_ema[i] = 0.85 * vel_ema[i] + 0.15 * v_safe
                    x[sv] = vel_ema[i]
                    P[sv, :] = 0.0
                    P[:, sv] = 0.0
                    P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                    reg_soft_vo += 1
                elif uwb_age <= uwb_starve_s:
                    # Regime 3a: Severe failure / blackout WITH dense UWB anchor -> 6D Damped CV
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0
                        P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    x[sl] = F_cv @ x[sl]
                    F[sl, sl] = F_cv
                    Q[sl, sl] = Q_cv
                    reg_cv += 1
                else:
                    # Regime 3b: Severe failure AND UWB-starved -> strongly damped CV (prevents runaway!)
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0
                        P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    x[sl] = F_starved @ x[sl]
                    F[sl, sl] = F_starved
                    Q[sl, sl] = Q_starved
                    reg_starved += 1

        P = F @ P @ F.T + Q
        P, me = _ensure_psd(P)
        min_eig_all = min(min_eig_all, me)

        # Sever cross-covariance BEFORE UWB updates so even pre-isolation guarded steps cannot leak!
        if is_sel:
            _sever_cross_cov(P, n_rob, eff_rel)

        # 2. Causal UWB range updates in (t_{k-1}, t_k]
        while u_ptr < n_uwb and t_uwb[u_ptr] <= tk:
            fr, to = fr_uwb[u_ptr], to_uwb[u_ptr]
            z = float(rg_uwb[u_ptr])
            sig_r = float(max(sg_uwb[u_ptr], 0.05))
            u_ptr += 1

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

            rel_i, rel_j = bool(eff_rel[i]), bool(eff_rel[j])
            if cur_guard[i] or cur_guard[j]:
                uwb_guard += 1

            if (not is_sel) or (rel_i == rel_j):
                H = np.zeros((1, dim), dtype=np.float64)
                H[0, 6 * i:6 * i + 3] = u
                H[0, 6 * j:6 * j + 3] = -u
                r_var = sig_r ** 2
                S = float((H @ P @ H.T)[0, 0] + r_var)
                nis_signed = innov / float(np.sqrt(max(S, 1e-12)))
                nis = nis_signed ** 2

                if mode == "equal_no_gate":
                    if nis > 16.0:
                        uwb_rej += 1
                        continue
                    w_huber = max(1.0, abs(nis_signed) / 2.0)
                elif mode == "equal_nis_only":
                    if nis > 6.635:
                        uwb_rej += 1
                        continue
                    w_huber = max(1.0, abs(nis_signed) / 1.345)
                else:
                    # Physics-informed asymmetric NLOS gate
                    if nis_signed > 2.2 or nis_signed < -3.5:
                        uwb_rej += 1
                        continue
                    w_huber = max(1.0, abs(nis_signed) / 1.345)

                R_eff = r_var * w_huber
                S_eff = float((H @ P @ H.T)[0, 0] + R_eff)
                K = (P @ H.T) / S_eff
                x = x + (K[:, 0] * innov)
                IKH = I_dim - K @ H
                P = IKH @ P @ IKH.T + (K @ K.T) * R_eff
                P, me = _ensure_psd(P)
                min_eig_all = min(min_eig_all, me)
                uwb_sym += 1
                if rel_i and rel_j:
                    last_rel_uwb_t[i] = tk
                    last_rel_uwb_t[j] = tk
            else:
                # Exact decoupled directional update (clean anchor corrects degraded peer; zero leak!)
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
                if nis_signed > 2.2 or nis_signed < -3.5:
                    uwb_rej += 1
                    continue
                w_huber = max(1.0, abs(nis_signed) / 1.345)
                R_eff = r_var * w_huber
                S_eff = float((H_loc @ P_loc @ H_loc.T)[0, 0] + R_eff)
                K_loc = (P_loc @ H_loc.T) / S_eff
                x[slt] = x[slt] + (K_loc[:, 0] * innov)
                IKH_loc = np.eye(6) - K_loc @ H_loc
                P[slt, slt] = IKH_loc @ P_loc @ IKH_loc.T + (K_loc @ K_loc.T) * R_eff
                P[slt, slt], me = _ensure_psd(P[slt, slt])
                _sever_cross_cov(P, n_rob, eff_rel)
                min_eig_all = min(min_eig_all, me)
                uwb_dir += 1
                last_rel_uwb_t[t_ag] = tk

        prev_eff_rel = eff_rel.copy()
        for i in range(n_rob):
            est_hist[k, i] = x[6 * i:6 * i + 3]

    out = {}
    all_sq = []
    for i, r in enumerate(robots):
        tm = _traj_metrics(est_hist[:, i], vo_gt[r])
        out[r] = tm
        all_sq.append(np.sum((est_hist[:, i] - vo_gt[r]) ** 2, axis=1))
    out["__aggregate__"] = {"rmse": float(np.sqrt(np.mean(np.concatenate(all_sq))))}
    out["__stats__"] = {
        "min_eig": min_eig_all,
        "uwb_sym": uwb_sym, "uwb_dir": uwb_dir, "uwb_rej": uwb_rej, "uwb_guard": uwb_guard,
        "reg_clean": reg_clean, "reg_soft_vo": reg_soft_vo, "reg_cv": reg_cv, "reg_starved": reg_starved,
    }
    return out
