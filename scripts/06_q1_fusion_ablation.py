"""Task 2 ablation copy of src/fusion/q1_fusion.py (commit b7321f8).

Leaves src/fusion/q1_fusion.py untouched. Adds explicit on/off switches whose
defaults reproduce run_q1_fusion() verbatim:
  - use_sever_cross_cov      (True/False)
  - use_directional_update   (True/False)
  - asym_gate_mode           ("asym" | "sym_chi2" | "sym_4s" | "none")
  - use_recovery_window      (True/False)
  - use_mild_deg_regime      (True/False)
  - use_observability_switch (True/False)
  - force_baseline_asym_gate (True/False; gives Soft-Weighted and range-only
                              baselines the same [-4.0, 2.6] asymmetric gate)
Also logs raw min eigenvalue (pre-PSD projection), PSD clip count, max |P[R,U]|,
and regime step counts for diagnostics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.fusion.advanced_selective import _ensure_psd, _traj_metrics

CHI2_3_95 = 7.814727903251179  # 95% quantile of chi2(df=3)


def _sever_cross_cov(P: np.ndarray, n_rob: int, anchor_rel: np.ndarray, sever_uu: bool = False) -> None:
    """Zero cross-covariance between reliable anchor set R and degraded/relocking set U.
    If sever_uu=True, also severs U <-> U blocks."""
    for i in range(n_rob):
        for j in range(i + 1, n_rob):
            if sever_uu:
                do_sever = (not anchor_rel[i]) or (not anchor_rel[j])
            else:
                do_sever = bool(anchor_rel[i]) != bool(anchor_rel[j])
            if do_sever:
                sli = slice(6 * i, 6 * i + 6)
                slj = slice(6 * j, 6 * j + 6)
                P[sli, slj] = 0.0
                P[slj, sli] = 0.0


def _max_pru_abs(P: np.ndarray, n_rob: int, anchor_rel: np.ndarray) -> float:
    mx = 0.0
    for i in range(n_rob):
        for j in range(i + 1, n_rob):
            if bool(anchor_rel[i]) != bool(anchor_rel[j]):
                blk = P[6 * i:6 * i + 6, 6 * j:6 * j + 6]
                v = float(np.max(np.abs(blk)))
                if v > mx:
                    mx = v
    return mx


def compute_consistency_metrics(est: np.ndarray, gt: np.ndarray, cov_pos: np.ndarray) -> dict[str, float]:
    """Compute 3D ANEES (ideal = 3.0) and empirical 95% confidence-ellipsoid coverage."""
    err = est - gt
    n = len(err)
    nees = np.empty(n, dtype=np.float64)
    for k in range(n):
        Pk = 0.5 * (cov_pos[k] + cov_pos[k].T) + 1e-9 * np.eye(3)
        try:
            sol = np.linalg.solve(Pk, err[k])
            nees[k] = float(err[k] @ sol)
        except np.linalg.LinAlgError:
            nees[k] = float(err[k] @ (np.linalg.pinv(Pk) @ err[k]))
    return {
        "anees": float(np.mean(nees)),
        "nees_median": float(np.median(nees)),
        "cov95": float(np.mean(nees <= CHI2_3_95)),
    }


def _split_ci_scalar_update(
    x_i: np.ndarray,
    P_i: np.ndarray,
    u_i: np.ndarray,
    innov: float,
    r_peer: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Split-CI (Covariance Intersection) update minimizing tr(P_post(omega))."""
    Ph = P_i[:, :3] @ u_i  # (6,)
    s_prior = float(u_i @ Ph[:3])
    ph_sq = float(np.dot(Ph, Ph))
    tr_P = float(np.trace(P_i))

    ws = np.linspace(0.10, 0.98, 23)
    denom = (s_prior / ws) + (r_peer / (1.0 - ws))
    traces = (tr_P / ws) - (ph_sq / (ws ** 2)) / np.maximum(denom, 1e-12)
    w_opt = float(ws[int(np.argmin(traces))])

    P_prior = P_i / w_opt
    Ph_p = Ph / w_opt
    R_ci = r_peer / (1.0 - w_opt)
    S_ci = float(s_prior / w_opt + R_ci)
    k_vec = Ph_p / max(S_ci, 1e-12)
    x_new = x_i + k_vec * innov
    P_new = P_prior - np.outer(k_vec, Ph_p) - np.outer(Ph_p, k_vec) + S_ci * np.outer(k_vec, k_vec)
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new


def _fast_sym_range_update(
    x: np.ndarray,
    P: np.ndarray,
    spi: slice,
    spj: slice,
    u: np.ndarray,
    innov: float,
    R_eff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Algebraically exact Joseph-form scalar range update."""
    Ph = P[:, spi] @ u - P[:, spj] @ u
    hPh = float(u @ Ph[spi] - u @ Ph[spj])
    S_eff = max(hPh + R_eff, 1e-12)
    k_vec = Ph / S_eff
    x = x + k_vec * innov
    P = P - np.outer(k_vec, Ph) - np.outer(Ph, k_vec) + S_eff * np.outer(k_vec, k_vec)
    P = 0.5 * (P + P.T)
    return x, P


def _fast_dir_range_update(
    x_loc: np.ndarray,
    P_loc: np.ndarray,
    u_t: np.ndarray,
    innov: float,
    R_eff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Joseph-form 6D decoupled directional range update."""
    Ph = P_loc[:, :3] @ u_t
    hPh = float(u_t @ Ph[:3])
    S_eff = max(hPh + R_eff, 1e-12)
    k_vec = Ph / S_eff
    x_loc = x_loc + k_vec * innov
    P_loc = P_loc - np.outer(k_vec, Ph) - np.outer(Ph, k_vec) + S_eff * np.outer(k_vec, k_vec)
    P_loc = 0.5 * (P_loc + P_loc.T)
    return x_loc, P_loc


def _eval_v4_gate(nis_signed: float, pos_gate: float, neg_gate: float, asym_gate_mode: str) -> tuple[bool, float]:
    nis = nis_signed ** 2
    if asym_gate_mode == "asym":
        if nis_signed > pos_gate or nis_signed < neg_gate:
            return False, 0.0
        return True, max(1.0, abs(nis_signed) / 1.345)
    if asym_gate_mode == "sym_chi2":
        if nis > 6.635:
            return False, 0.0
        return True, max(1.0, abs(nis_signed) / 1.345)
    if asym_gate_mode == "sym_4s":
        if nis > 16.0:
            return False, 0.0
        return True, max(1.0, abs(nis_signed) / 2.0)
    if asym_gate_mode == "none":
        return True, 1.0
    raise ValueError(f"Unknown asym_gate_mode: {asym_gate_mode}")


def run_q1_fusion_ablation(
    vo_data: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    mode: str = "safe_sel_v4_oasa",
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
    # Safe-Sel v4 (OASA-EKF) hyperparameters (unchanged from commit b7321f8)
    alpha_obs: float = 0.40,
    q_obs_pos: float = 0.12,
    q_unobs_pos: float = 0.030,
    mild_cap: float = 0.030,
    pos_gate: float = 2.6,
    neg_gate: float = -4.0,
    rec_min_outage_s: float = 0.5,
    rec_relax_s: float = 2.0,
    init_from_est: bool = True,
    # Task 2 on/off ablation switches (defaults reproduce q1_fusion.py verbatim)
    use_sever_cross_cov: bool = True,
    use_directional_update: bool = True,
    asym_gate_mode: str = "asym",
    use_recovery_window: bool = True,
    use_mild_deg_regime: bool = True,
    use_observability_switch: bool = True,
    force_baseline_asym_gate: bool = False,
) -> dict:
    """Unified Q1 cooperative localization EKF runner with component ablation switches."""
    dt = 1.0 / grid_hz
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)
    n_rob = len(robots)
    r_idx = {r: i for i, r in enumerate(robots)}

    is_v4 = mode == "safe_sel_v4_oasa"
    is_sel = mode in ("selective_cv", "safe_sel_v2", "safe_sel_v3_orig", "safe_sel_v3_fix", "safe_sel_v4_oasa")
    use_guard = mode in ("safe_sel_v2", "safe_sel_v3_orig", "safe_sel_v3_fix", "safe_sel_v4_oasa")
    use_nlos_gate = mode in ("safe_sel_v2", "safe_sel_v3_orig", "safe_sel_v3_fix", "safe_sel_v4_oasa")
    block_uu = mode in ("selective_cv", "safe_sel_v3_fix")
    sever_uu = mode in ("selective_cv", "safe_sel_v3_fix")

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
    unrel_streak = np.zeros(n_rob, dtype=np.float64)
    rec_until_t = np.full(n_rob, -1e9, dtype=np.float64)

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
    u_ptr, n_uwb = 0, len(t_uwb)
    while u_ptr < n_uwb and t_uwb[u_ptr] < t_grid[0]:
        u_ptr += 1

    est_hist = np.zeros((n_steps, n_rob, 3), dtype=np.float64)
    cov_pos_hist = np.zeros((n_steps, n_rob, 3, 3), dtype=np.float64)
    eff_rel_hist = np.ones((n_steps, n_rob), dtype=bool)
    for i in range(n_rob):
        est_hist[0, i] = x[6 * i:6 * i + 3]
        cov_pos_hist[0, i] = P[6 * i:6 * i + 3, 6 * i:6 * i + 3]

    min_eig_all = float("inf")
    min_eig_raw = float("inf")
    n_psd_clips = 0
    max_pru_abs = 0.0
    uwb_sym = uwb_dir = uwb_rej = uwb_uu_blk = 0
    reg_clean = reg_soft_vo = reg_cv = reg_starved = 0
    n_rec_steps = n_unobs_steps = n_mild_steps = 0

    G_cv = np.vstack([0.5 * (dt ** 2) * np.eye(3), dt * np.eye(3)])
    Q_cv = (cv_sigma_a ** 2) * (G_cv @ G_cv.T)
    Q_cv[:3, :3] += 1e-6 * np.eye(3)
    F_cv = np.eye(6, dtype=np.float64)
    F_cv[:3, 3:] = cv_alpha * dt * np.eye(3)
    F_cv[3:, 3:] = cv_alpha * np.eye(3)

    F_starved = np.eye(6, dtype=np.float64)
    F_starved[:3, 3:] = 0.75 * dt * np.eye(3)
    F_starved[3:, 3:] = 0.75 * np.eye(3)
    Q_starved = (0.20 ** 2) * (G_cv @ G_cv.T)
    Q_starved[:3, :3] += (0.04 ** 2) * np.eye(3)

    F_obs = np.eye(6, dtype=np.float64)
    F_obs[:3, 3:] = alpha_obs * dt * np.eye(3)
    F_obs[3:, 3:] = alpha_obs * np.eye(3)
    Q_obs = (cv_sigma_a ** 2) * (G_cv @ G_cv.T)
    Q_obs[:3, :3] += (q_obs_pos ** 2) * np.eye(3)

    F_unobs = np.eye(6, dtype=np.float64)
    F_unobs[:3, 3:] = 0.65 * dt * np.eye(3)
    F_unobs[3:, 3:] = 0.65 * np.eye(3)
    Q_unobs = (0.20 ** 2) * (G_cv @ G_cv.T)
    Q_unobs[:3, :3] += (q_unobs_pos ** 2) * np.eye(3)

    for k in range(1, n_steps):
        tk = t_grid[k]

        cur_guard = np.zeros(n_rob, dtype=bool)
        eff_rel = np.ones(n_rob, dtype=bool)
        if is_sel:
            for i, r in enumerate(robots):
                is_rel = bool(rel_flags[r][k]) if rel_flags is not None else True
                pr_k = float(p_raw[r][k]) if p_raw is not None else 1.0
                if use_guard and is_rel and pr_k < guard_raw_thresh:
                    cur_guard[i] = True
                eff_rel[i] = bool(is_rel and (not cur_guard[i]))
                if is_v4 and use_recovery_window:
                    if not eff_rel[i]:
                        unrel_streak[i] += dt
                    else:
                        if unrel_streak[i] >= rec_min_outage_s:
                            rec_until_t[i] = tk + rec_relax_s
                        unrel_streak[i] = 0.0

        in_rec = ((tk <= rec_until_t) & eff_rel) if (is_v4 and use_recovery_window) else np.zeros(n_rob, dtype=bool)
        anchor_rel = (eff_rel & (~in_rec)) if (is_v4 and use_recovery_window) else eff_rel
        n_anchors = int(np.sum(anchor_rel))
        eff_rel_hist[k] = anchor_rel
        n_rec_steps += int(np.sum(in_rec))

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

            if mode == "soft_weighted":
                p_eff = float(np.clip(pe_k, 0.05, 1.0))
                sig_vo = float(min(base_vo_sigma / p_eff, 0.15))
                x[sp] = x[sp] + dvo
                F[sp, sp] = np.eye(3)
                Q[sp, sp] = (sig_vo ** 2) * np.eye(3)
                vel_ema[i] = 0.65 * vel_ema[i] + 0.35 * np.clip(v_meas, -2.5, 2.5)
                x[sv] = vel_ema[i]
                P[sv, :] = 0.0; P[:, sv] = 0.0
                P[sv, sv] = (0.20 ** 2) * np.eye(3)
                Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                reg_soft_vo += 1
            elif eff_rel[i]:
                x[sp] = x[sp] + dvo
                F[sp, sp] = np.eye(3)
                sig_vo = 0.06 if in_rec[i] else base_vo_sigma
                Q[sp, sp] = (sig_vo ** 2) * np.eye(3)
                if (not is_sel) or (pr_k >= 0.70):
                    vel_ema[i] = 0.65 * vel_ema[i] + 0.35 * np.clip(v_meas, -2.5, 2.5)
                x[sv] = vel_ema[i]
                P[sv, :] = 0.0; P[:, sv] = 0.0
                P[sv, sv] = (0.20 ** 2) * np.eye(3)
                Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                reg_clean += 1
            elif mode in ("selective_cv", "safe_sel_v2"):
                if cur_guard[i]:
                    dvo_norm = float(np.linalg.norm(dvo))
                    x[sp] = x[sp] + (dvo * (0.25 / dvo_norm) if dvo_norm > 0.25 else dvo)
                    F[sp, sp] = np.eye(3)
                    Q[sp, sp] = (0.10 ** 2) * np.eye(3)
                    x[sv] = vel_ema[i]
                    P[sv, :] = 0.0; P[:, sv] = 0.0
                    P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    reg_soft_vo += 1
                else:
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0; P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    x[sl] = F_cv @ x[sl]
                    F[sl, sl] = F_cv; Q[sl, sl] = Q_cv
                    reg_cv += 1
            elif is_v4:
                tracking_intact = (vo_vtx[r][k] > 0.0) and (vo_inl[r][k] >= min_track_inliers)
                uwb_age = float(tk - last_rel_uwb_t[i])
                if use_mild_deg_regime and tracking_intact:
                    p_eff = float(np.clip(pe_k, 0.10, 1.0))
                    sig_vo = float(min(base_vo_sigma / np.sqrt(p_eff), mild_cap))
                    dvo_n = float(np.linalg.norm(dvo))
                    x[sp] = x[sp] + (dvo * (0.25 / dvo_n) if dvo_n > 0.25 else dvo)
                    F[sp, sp] = np.eye(3)
                    Q[sp, sp] = (sig_vo ** 2) * np.eye(3)
                    vel_ema[i] = 0.85 * vel_ema[i] + 0.15 * np.clip(v_meas, -2.0, 2.0)
                    x[sv] = vel_ema[i]
                    P[sv, :] = 0.0; P[:, sv] = 0.0
                    P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                    reg_soft_vo += 1
                    n_mild_steps += 1
                else:
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0; P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    is_observable = ((n_anchors >= 2) and (uwb_age <= 1.5)) if use_observability_switch else True
                    if is_observable:
                        x[sl] = F_obs @ x[sl]
                        F[sl, sl] = F_obs; Q[sl, sl] = Q_obs
                        reg_cv += 1
                    else:
                        if vo_vtx[r][k] > 0.0 and float(np.linalg.norm(dvo)) < 0.18:
                            x[sp] = x[sp] + dvo
                            F[sp, sp] = np.eye(3)
                            Q[sp, sp] = (q_unobs_pos ** 2) * np.eye(3)
                            x[sv] = 0.65 * x[sv]
                            F[sv, sv] = 0.65 * np.eye(3)
                            Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                        else:
                            x[sl] = F_unobs @ x[sl]
                            F[sl, sl] = F_unobs; Q[sl, sl] = Q_unobs
                        reg_starved += 1
                        n_unobs_steps += 1
            else:
                # safe_sel_v3_orig or safe_sel_v3_fix
                tracking_intact = (vo_vtx[r][k] > 0.0) and (vo_inl[r][k] >= min_track_inliers)
                uwb_age = float(tk - last_rel_uwb_t[i])
                if tracking_intact:
                    p_eff = float(np.clip(pe_k, 0.05, 1.0))
                    sig_vo_eff = float(min(base_vo_sigma / p_eff, 0.15))
                    dvo_norm = float(np.linalg.norm(dvo))
                    x[sp] = x[sp] + (dvo * (0.30 / dvo_norm) if dvo_norm > 0.30 else dvo)
                    F[sp, sp] = np.eye(3)
                    Q[sp, sp] = (sig_vo_eff ** 2) * np.eye(3)
                    vel_ema[i] = 0.85 * vel_ema[i] + 0.15 * np.clip(v_meas, -2.0, 2.0)
                    x[sv] = vel_ema[i]
                    P[sv, :] = 0.0; P[:, sv] = 0.0
                    P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    Q[sv, sv] = (0.05 ** 2) * np.eye(3)
                    reg_soft_vo += 1
                elif uwb_age <= uwb_starve_s:
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0; P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    x[sl] = F_cv @ x[sl]
                    F[sl, sl] = F_cv; Q[sl, sl] = Q_cv
                    reg_cv += 1
                else:
                    if prev_eff_rel[i]:
                        x[sv] = vel_ema[i].copy()
                        P[sv, :] = 0.0; P[:, sv] = 0.0
                        P[sv, sv] = (cv_init_vel_std ** 2) * np.eye(3)
                    x[sl] = F_starved @ x[sl]
                    F[sl, sl] = F_starved; Q[sl, sl] = Q_starved
                    reg_starved += 1

        P = F @ P @ F.T + Q
        if mode == "split_ci_novis":
            for i in range(n_rob):
                for j in range(i + 1, n_rob):
                    P[6 * i:6 * i + 6, 6 * j:6 * j + 6] = 0.0
                    P[6 * j:6 * j + 6, 6 * i:6 * i + 6] = 0.0
        me_raw = float(np.min(np.linalg.eigvalsh(0.5 * (P + P.T))))
        min_eig_raw = min(min_eig_raw, me_raw)
        if me_raw < 0.0:
            n_psd_clips += 1
        P, me = _ensure_psd(P)
        min_eig_all = min(min_eig_all, me)

        if is_sel and use_sever_cross_cov:
            _sever_cross_cov(P, n_rob, anchor_rel, sever_uu=sever_uu)
        elif is_sel:
            max_pru_abs = max(max_pru_abs, _max_pru_abs(P, n_rob, anchor_rel))

        # 2. Causal UWB range updates in (t_{k-1}, t_k]
        while u_ptr < n_uwb and t_uwb[u_ptr] <= tk:
            fr, to = fr_uwb[u_ptr], to_uwb[u_ptr]
            z = float(rg_uwb[u_ptr])
            sig_r = float(max(sg_uwb[u_ptr], 0.05))
            u_ptr += 1

            if mode == "independent":
                continue
            if (fr not in r_idx) or (to not in r_idx) or (fr == to):
                continue
            if not np.isfinite(z) or z <= 0.05 or z >= 50.0:
                uwb_rej += 1
                continue

            i, j = r_idx[fr], r_idx[to]
            spi, spj = slice(6 * i, 6 * i + 3), slice(6 * j, 6 * j + 3)
            diff = x[spi] - x[spj]
            d_hat = float(np.linalg.norm(diff))
            if d_hat < 0.05:
                uwb_rej += 1
                continue
            u = diff / d_hat
            innov = z - d_hat
            rel_i, rel_j = bool(anchor_rel[i]), bool(anchor_rel[j])

            if is_sel and block_uu and (not rel_i) and (not rel_j):
                uwb_uu_blk += 1
                uwb_rej += 1
                continue

            if mode == "split_ci_novis":
                sli, slj = slice(6 * i, 6 * i + 6), slice(6 * j, 6 * j + 6)
                Pi_pre, Pj_pre = P[sli, sli].copy(), P[slj, slj].copy()
                S_joint = float(u @ Pi_pre[:3, :3] @ u + u @ Pj_pre[:3, :3] @ u + sig_r ** 2)
                nis_s = innov / float(np.sqrt(max(S_joint, 1e-12)))
                if force_baseline_asym_gate:
                    if nis_s > pos_gate or nis_s < neg_gate:
                        uwb_rej += 1
                        continue
                    r_base = (sig_r ** 2) * max(1.0, abs(nis_s) / 1.345)
                else:
                    if (nis_s ** 2) > 16.0:
                        uwb_rej += 1
                        continue
                    r_base = (sig_r ** 2) * max(1.0, abs(nis_s) / 2.0)
                xi_new, Pi_new = _split_ci_scalar_update(x[sli], Pi_pre, u, innov, r_base + float(u @ Pj_pre[:3, :3] @ u))
                xj_new, Pj_new = _split_ci_scalar_update(x[slj], Pj_pre, -u, innov, r_base + float(u @ Pi_pre[:3, :3] @ u))
                x[sli], P[sli, sli] = xi_new, Pi_new
                x[slj], P[slj, slj] = xj_new, Pj_new
                uwb_sym += 1
                continue

            if (not is_sel) or (not use_directional_update) or (rel_i == rel_j):
                Ph_tmp = P[:, spi] @ u - P[:, spj] @ u
                hPh = float(u @ Ph_tmp[spi] - u @ Ph_tmp[spj])
                r_var = sig_r ** 2
                S = max(hPh + r_var, 1e-12)
                nis_signed = innov / float(np.sqrt(S))
                nis = nis_signed ** 2

                if mode in ("equal_no_gate", "soft_weighted", "selective_cv"):
                    if force_baseline_asym_gate and mode in ("equal_no_gate", "soft_weighted"):
                        ok, w_infl = _eval_v4_gate(nis_signed, pos_gate, neg_gate, "asym")
                        if not ok:
                            uwb_rej += 1; continue
                    else:
                        if nis > 16.0:
                            uwb_rej += 1; continue
                        w_infl = max(1.0, abs(nis_signed) / 2.0)
                elif mode == "equal_nis_only":
                    if force_baseline_asym_gate:
                        ok, w_infl = _eval_v4_gate(nis_signed, pos_gate, neg_gate, "asym")
                        if not ok:
                            uwb_rej += 1; continue
                    else:
                        if nis > 6.635:
                            uwb_rej += 1; continue
                        w_infl = max(1.0, abs(nis_signed) / 1.345)
                elif mode == "robust_cauchy_novis":
                    if force_baseline_asym_gate:
                        if nis_signed > pos_gate or nis_signed < neg_gate:
                            uwb_rej += 1; continue
                    else:
                        if nis > 100.0:
                            uwb_rej += 1; continue
                    w_infl = 1.0 + (nis_signed / 2.3849) ** 2
                elif is_v4:
                    ok, w_infl = _eval_v4_gate(nis_signed, pos_gate, neg_gate, asym_gate_mode)
                    if not ok:
                        uwb_rej += 1; continue
                else:
                    if nis_signed > 2.2 or nis_signed < -3.5:
                        uwb_rej += 1; continue
                    w_infl = max(1.0, abs(nis_signed) / 1.345)

                x, P = _fast_sym_range_update(x, P, spi, spj, u, innov, r_var * w_infl)
                uwb_sym += 1
                if rel_i and rel_j:
                    last_rel_uwb_t[i] = tk
                    last_rel_uwb_t[j] = tk
                elif is_sel and (rel_i != rel_j):
                    # When directional update is disabled, still mark the unreliable agent's
                    # anchor-range age so we do not confound directional vs observability switches.
                    last_rel_uwb_t[i if (not rel_i) else j] = tk
            else:
                t_ag, a_ag, sign_u = (i, j, 1.0) if ((not rel_i) and rel_j) else (j, i, -1.0)
                u_t = sign_u * u
                slt = slice(6 * t_ag, 6 * t_ag + 6)
                spa = slice(6 * a_ag, 6 * a_ag + 3)

                P_loc = P[slt, slt]
                hPh = float(u_t @ P_loc[:3, :3] @ u_t)
                r_var = sig_r ** 2 + float(u_t @ P[spa, spa] @ u_t)
                S = max(hPh + r_var, 1e-12)
                nis_signed = innov / float(np.sqrt(S))

                if is_v4:
                    ok, w_infl = _eval_v4_gate(nis_signed, pos_gate, neg_gate, asym_gate_mode)
                    if not ok:
                        uwb_rej += 1; continue
                elif use_nlos_gate:
                    if nis_signed > 2.2 or nis_signed < -3.5:
                        uwb_rej += 1; continue
                    w_infl = max(1.0, abs(nis_signed) / 1.345)
                else:
                    if (nis_signed ** 2) > 36.0:
                        uwb_rej += 1; continue
                    w_infl = max(1.0, abs(nis_signed) / 2.0)

                if sever_uu:
                    x[slt], P[slt, slt] = _fast_dir_range_update(x[slt], P_loc, u_t, innov, r_var * w_infl)
                else:
                    u_idx = np.where(~anchor_rel)[0]
                    if len(u_idx) == 1:
                        x[slt], P[slt, slt] = _fast_dir_range_update(x[slt], P_loc, u_t, innov, r_var * w_infl)
                    else:
                        u_dofs = np.concatenate([np.arange(6 * idx, 6 * idx + 6) for idx in u_idx])
                        t_pos = int(np.where(u_idx == t_ag)[0][0])
                        sp_t = slice(6 * t_ag, 6 * t_ag + 3)
                        Ph_u = P[u_dofs, sp_t] @ u_t
                        hPh_u = float(u_t @ Ph_u[6 * t_pos:6 * t_pos + 3])
                        R_eff = r_var * w_infl
                        S_eff = max(hPh_u + R_eff, 1e-12)
                        k_u = Ph_u / S_eff
                        x[u_dofs] = x[u_dofs] + k_u * innov
                        P_uu = P[np.ix_(u_dofs, u_dofs)]
                        P_uu = P_uu - np.outer(k_u, Ph_u) - np.outer(Ph_u, k_u) + S_eff * np.outer(k_u, k_u)
                        P[np.ix_(u_dofs, u_dofs)] = 0.5 * (P_uu + P_uu.T)
                uwb_dir += 1
                last_rel_uwb_t[t_ag] = tk

        # Per-step PSD check (logging raw pre-projection min eig) & R/U severing
        me_raw = float(np.min(np.linalg.eigvalsh(0.5 * (P + P.T))))
        min_eig_raw = min(min_eig_raw, me_raw)
        if me_raw < 0.0:
            n_psd_clips += 1
        P, me = _ensure_psd(P)
        min_eig_all = min(min_eig_all, me)
        if is_sel and use_sever_cross_cov:
            _sever_cross_cov(P, n_rob, anchor_rel, sever_uu=sever_uu)
        elif is_sel:
            max_pru_abs = max(max_pru_abs, _max_pru_abs(P, n_rob, anchor_rel))

        prev_eff_rel = eff_rel.copy()
        for i in range(n_rob):
            est_hist[k, i] = x[6 * i:6 * i + 3]
            cov_pos_hist[k, i] = P[6 * i:6 * i + 3, 6 * i:6 * i + 3]

    out = {}
    all_sq = []
    for i, r in enumerate(robots):
        tm = _traj_metrics(est_hist[:, i], vo_gt[r])
        cm = compute_consistency_metrics(est_hist[:, i], vo_gt[r], cov_pos_hist[:, i])
        tm.update(cm)
        tm["cov_pos"] = cov_pos_hist[:, i]
        tm["eff_rel"] = eff_rel_hist[:, i]
        out[r] = tm
        all_sq.append(np.sum((est_hist[:, i] - vo_gt[r]) ** 2, axis=1))
    out["__aggregate__"] = {"rmse": float(np.sqrt(np.mean(np.concatenate(all_sq))))}
    out["__stats__"] = {
        "min_eig": min_eig_all,
        "min_eig_raw": min_eig_raw,
        "n_psd_clips": n_psd_clips,
        "max_pru_abs": max_pru_abs,
        "uwb_sym": uwb_sym, "uwb_dir": uwb_dir, "uwb_rej": uwb_rej, "uwb_uu_blk": uwb_uu_blk,
        "reg_clean": reg_clean, "reg_soft_vo": reg_soft_vo, "reg_cv": reg_cv, "reg_starved": reg_starved,
        "n_rec_steps": n_rec_steps, "n_unobs_steps": n_unobs_steps, "n_mild_steps": n_mild_steps,
    }
    return out
