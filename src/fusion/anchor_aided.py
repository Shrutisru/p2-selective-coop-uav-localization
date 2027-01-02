"""Anchor-aided OASA-EKF component validation module (for single-UAV + 6 static anchors).

Treats static UWB anchors (from configs/uwb_anchors.yaml) as always-reliable fixed
reference points (zero position covariance) and reuses the exact same visual
reliability model, three-regime prediction, heteroscedastic UWB noise model, and
asymmetric positive-bias NLOS gate from OASA-EKF.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml

from src.fusion.advanced_selective import _ensure_psd, _traj_metrics
from src.reliability.model import UWBHeteroscedasticModel, VisualReliabilityModel

AnchorMode = Literal[
    "oasa_anchor",
    "vo_only",
    "sym_chi2_novis",
    "soft_weighted",
    "oasa_homog",
]

CHI2_3_95 = 7.814727903251179
CHI2_1_99 = 6.6348966010212145  # sqrt = 2.5758


def load_anchor_positions(
    constellation: str,
    config_path: Path = Path("configs/uwb_anchors.yaml"),
) -> dict[int, np.ndarray]:
    """Load {anchor_id: xyz_m} from configs/uwb_anchors.yaml."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if str(constellation) not in raw:
        raise KeyError(f"Anchor constellation '{constellation}' not in {config_path}")
    out: dict[int, np.ndarray] = {}
    for k, v in raw[str(constellation)].items():
        if isinstance(v, str):
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v)]
        else:
            nums = [float(x) for x in v]
        out[int(k)] = np.array(nums[:3], dtype=np.float64)
    return out


def load_single_uav_anchor_uwb(
    seq_dir: Path,
    robot_id: str = "ifo001",
    t_min: float | None = None,
    t_max: float | None = None,
    anchor_ids: set[int] = frozenset({0, 1, 2, 3, 4, 5}),
) -> pd.DataFrame:
    """Load UAV-to-anchor UWB rows from uwb_range.csv."""
    csv_path = seq_dir / robot_id / "uwb_range.csv"
    cols = ["timestamp", "from_id", "to_id", "range", "fpp1", "fpp2", "gt_range", "std"]
    avail = pd.read_csv(csv_path, nrows=0).columns.tolist()
    df = pd.read_csv(csv_path, usecols=[c for c in cols if c in avail])

    from_anc = df["from_id"].isin(anchor_ids)
    to_anc = df["to_id"].isin(anchor_ids)
    # Keep rows with exactly one anchor endpoint and one UAV tag endpoint
    df = df[from_anc ^ to_anc].copy()
    df["anchor_id"] = np.where(to_anc.loc[df.index], df["to_id"], df["from_id"]).astype(int)
    if t_min is not None:
        df = df[df["timestamp"] >= t_min]
    if t_max is not None:
        df = df[df["timestamp"] <= t_max]
    return df.sort_values("timestamp").reset_index(drop=True)


def calibrate_anchor_uwb_het_model(
    uwb_cal: pd.DataFrame,
    vo_cal: dict[str, np.ndarray],
    anchors: dict[int, np.ndarray],
    ridge_alpha: float = 10.0,
) -> tuple[UWBHeteroscedasticModel, float]:
    """Fit heteroscedastic UWB model and homogeneous fallback sigma on UAV-anchor calibration edges."""
    if len(uwb_cal) == 0:
        return (
            UWBHeteroscedasticModel(
                var_geom=0.0, var_rf_mean=0.12,
                feat_means=np.zeros(2), feat_stds=np.ones(2),
                coef=np.zeros(2), intercept=float(np.log(0.12)),
                cal_scale=1.0, var_body_fallback=0.12,
            ),
            0.35,
        )

    tu = uwb_cal["timestamp"].to_numpy(dtype=np.float64)
    p_uav = np.column_stack([np.interp(tu, vo_cal["timestamps"], vo_cal["pos_gt"][:, c]) for c in range(3)])
    p_anc = np.vstack([anchors[int(aid)] for aid in uwb_cal["anchor_id"]])
    d_body = np.linalg.norm(p_uav - p_anc, axis=1)
    z = uwb_cal["range"].to_numpy(dtype=np.float64)
    e_body = z - d_body
    var_body = float(max(np.mean(e_body**2), 1e-4))
    uwb_sigma = float(np.sqrt(var_body))

    if "gt_range" in uwb_cal.columns:
        gt_r = uwb_cal["gt_range"].to_numpy(dtype=np.float64)
        e_tag = np.where(np.isfinite(gt_r), z - gt_r, e_body)
    else:
        e_tag = e_body
    var_tag = float(max(np.mean(e_tag**2), 1e-4))
    var_geom = float(max(0.0, var_body - var_tag))

    std_col = uwb_cal["std"].to_numpy(dtype=np.float64) if "std" in uwb_cal.columns else np.zeros(len(uwb_cal))
    f1 = uwb_cal["fpp1"].to_numpy(dtype=np.float64) if "fpp1" in uwb_cal.columns else np.full(len(uwb_cal), -80.0)
    f2 = uwb_cal["fpp2"].to_numpy(dtype=np.float64) if "fpp2" in uwb_cal.columns else np.full(len(uwb_cal), -80.0)
    feats = np.column_stack([std_col, -np.minimum(f1, f2)])
    finite = np.all(np.isfinite(feats), axis=1) & np.isfinite(e_tag)

    if np.sum(finite) < 10:
        return (
            UWBHeteroscedasticModel(
                var_geom=var_geom, var_rf_mean=var_tag,
                feat_means=np.zeros(2), feat_stds=np.ones(2),
                coef=np.zeros(2), intercept=float(np.log(var_tag)),
                cal_scale=1.0, var_body_fallback=var_body,
            ),
            uwb_sigma,
        )

    x_f = feats[finite]
    f_mean = x_f.mean(axis=0)
    f_std = np.maximum(x_f.std(axis=0), 1e-6)
    x_n = (x_f - f_mean) / f_std
    y = np.log(e_tag[finite] ** 2 + 1e-4)
    b = float(np.mean(y))
    w = np.linalg.solve(x_n.T @ x_n + ridge_alpha * np.eye(2), x_n.T @ (y - b))
    w = np.maximum(w, 0.0)
    v_raw = np.exp(np.clip(x_n @ w + b, -12.0, 4.0))
    gamma = float(var_tag / max(np.mean(v_raw), 1e-9))

    return (
        UWBHeteroscedasticModel(
            var_geom=var_geom, var_rf_mean=var_tag,
            feat_means=f_mean, feat_stds=f_std,
            coef=w, intercept=b,
            cal_scale=gamma, var_body_fallback=var_body,
        ),
        uwb_sigma,
    )


def run_anchor_aided_ekf(
    vo_d: dict[str, np.ndarray],
    uwb_df: pd.DataFrame,
    anchors: dict[int, np.ndarray],
    t_hold_start: float,
    t_hold_end: float,
    mode: AnchorMode,
    vis_model: VisualReliabilityModel | None,
    uwb_sigma: float,
    uwb_edge_sigmas: np.ndarray | None,
    base_vo_sigma: float,
    cv_alpha: float,
    cv_sigma_a: float,
    cv_init_vel_std: float,
) -> dict[str, float]:
    """Run single-UAV anchor-aided EKF over [t_hold_start, t_hold_end)."""
    dt = 0.1
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)

    t_src = vo_d["timestamps"]
    vo_est = np.column_stack([np.interp(t_grid, t_src, vo_d["pos_est"][:, c]) for c in range(3)])
    vo_gt = np.column_stack([np.interp(t_grid, t_src, vo_d["pos_gt"][:, c]) for c in range(3)])
    v_tx = np.interp(t_grid, t_src, vo_d["valid_transition"].astype(np.float64)) > 0.5
    n_inl = np.interp(t_grid, t_src, vo_d["inlier_count"].astype(np.float64))

    if vis_model is not None and mode in ("oasa_anchor", "soft_weighted", "oasa_homog"):
        sc = vis_model.score_on_grid(vo_d, t_grid)
        rel_f = sc["rel_flag"] > 0.5
        p_raw = sc["p_raw"]
        p_ema = sc["p_ema"]
    else:
        rel_f = np.ones(n_steps, dtype=bool)
        p_raw = np.ones(n_steps, dtype=np.float64)
        p_ema = np.ones(n_steps, dtype=np.float64)

    # Map UWB anchor measurements to 10 Hz steps
    uwb_t = uwb_df["timestamp"].to_numpy(dtype=np.float64)
    steps = np.clip(np.round((uwb_t - t_hold_start) / dt).astype(int), 0, n_steps - 1)
    by_step: list[list[tuple[int, float, float]]] = [[] for _ in range(n_steps)]
    use_het = (mode != "oasa_homog") and (uwb_edge_sigmas is not None)
    for idx_row, (ks, (_, row)) in enumerate(zip(steps, uwb_df.iterrows())):
        sig = float(uwb_edge_sigmas[idx_row]) if use_het else float(uwb_sigma)
        by_step[ks].append((int(row["anchor_id"]), float(row["range"]), max(sig, 0.05)))

    x = np.concatenate([vo_est[0], np.zeros(3)])
    P = np.diag([0.05**2] * 3 + [cv_init_vel_std**2] * 3)
    vel_ema = np.zeros(3, dtype=np.float64)
    last_uwb_t = t_hold_start
    est_hist = np.zeros((n_steps, 3), dtype=np.float64)
    cov_hist = np.zeros((n_steps, 3, 3), dtype=np.float64)
    est_hist[0] = x[:3]
    cov_hist[0] = P[:3, :3]

    G_cv = np.vstack([0.5 * (dt**2) * np.eye(3), dt * np.eye(3)])
    Q_obs = (cv_sigma_a**2) * (G_cv @ G_cv.T)
    Q_obs[:3, :3] += (0.12**2) * np.eye(3)
    Q_unobs = (0.20**2) * (G_cv @ G_cv.T)
    Q_unobs[:3, :3] += (0.030**2) * np.eye(3)

    prev_rel = True
    uwb_rej = 0

    for k in range(1, n_steps):
        tk = float(t_grid[k])
        dvo = vo_est[k] - vo_est[k - 1]
        eff_rel = bool(rel_f[k] and (p_raw[k] >= 0.15))

        # 1. Prediction
        if mode in ("vo_only", "sym_chi2_novis"):
            x[:3] += dvo
            v_meas = np.clip(dvo / dt, -2.5, 2.5)
            x[3:] = 0.65 * x[3:] + 0.35 * v_meas
            P[:3, :3] += (base_vo_sigma**2) * np.eye(3)
            P[3:, 3:] = 0.65 * P[3:, 3:] + (0.05**2) * np.eye(3)
        elif mode == "soft_weighted":
            p_eff = float(np.clip(p_ema[k], 0.05, 1.0))
            sig_vo = min(base_vo_sigma / p_eff, 0.15)
            x[:3] += dvo
            v_meas = np.clip(dvo / dt, -2.5, 2.5)
            x[3:] = 0.65 * x[3:] + 0.35 * v_meas
            P[:3, :3] += (sig_vo**2) * np.eye(3)
            P[3:, 3:] = 0.65 * P[3:, 3:] + (0.05**2) * np.eye(3)
        else:  # oasa_anchor or oasa_homog
            if eff_rel:
                x[:3] += dvo
                v_meas = np.clip(dvo / dt, -2.5, 2.5)
                if p_raw[k] >= 0.70:
                    vel_ema = 0.65 * vel_ema + 0.35 * v_meas
                x[3:] = vel_ema
                P[:3, :3] += (base_vo_sigma**2) * np.eye(3)
                P[3:, 3:] = 0.20**2 * np.eye(3)
            elif bool(v_tx[k]) and float(n_inl[k]) >= 35.0:
                dvo_c = dvo if np.linalg.norm(dvo) <= 0.25 else dvo * (0.25 / max(float(np.linalg.norm(dvo)), 1e-9))
                p_eff = float(np.clip(p_ema[k], 0.10, 1.0))
                sig_vo = min(base_vo_sigma / np.sqrt(p_eff), 0.030)
                x[:3] += dvo_c
                vel_ema = 0.85 * vel_ema + 0.15 * np.clip(dvo_c / dt, -2.0, 2.0)
                x[3:] = vel_ema
                P[:3, :3] += (sig_vo**2) * np.eye(3)
                P[3:, 3:] += (0.05**2) * np.eye(3)
            else:
                if prev_rel:
                    x[3:] = vel_ema
                    P[3:, 3:] = (cv_init_vel_std**2) * np.eye(3)
                is_obs = (tk - last_uwb_t) <= 1.5
                alpha_k = 0.40 if is_obs else 0.65
                F_k = np.eye(6)
                F_k[:3, 3:] = alpha_k * dt * np.eye(3)
                F_k[3:, 3:] = alpha_k * np.eye(3)
                x = F_k @ x
                if (not is_obs) and bool(v_tx[k]) and float(np.linalg.norm(dvo)) < 0.18:
                    x[:3] += dvo
                P = F_k @ P @ F_k.T + (Q_obs if is_obs else Q_unobs)

        prev_rel = eff_rel

        # 2. Static-anchor UWB updates
        if mode != "vo_only":
            for anc_id, z, sig_r in by_step[k]:
                if anc_id not in anchors or z <= 0.05 or z >= 50.0:
                    continue
                diff = x[:3] - anchors[anc_id]
                d_hat = float(np.linalg.norm(diff))
                if d_hat < 0.05:
                    continue
                u = diff / d_hat
                innov = z - d_hat
                h = np.zeros((1, 6), dtype=np.float64)
                h[0, :3] = u
                s_val = float((h @ P @ h.T)[0, 0] + sig_r**2)
                nis_signed = innov / np.sqrt(max(s_val, 1e-12))

                if mode == "sym_chi2_novis":
                    if (nis_signed**2) > CHI2_1_99:
                        uwb_rej += 1
                        continue
                    w_infl = max(1.0, abs(nis_signed) / 1.345)
                else:
                    if nis_signed < -4.0 or nis_signed > 2.6:
                        uwb_rej += 1
                        continue
                    w_infl = max(1.0, abs(nis_signed) / 1.345)

                r_eff = w_infl * (sig_r**2)
                s_eff = float((h @ P @ h.T)[0, 0] + r_eff)
                k_vec = (P @ h.T) / max(s_eff, 1e-12)
                x = x + k_vec[:, 0] * innov
                i_kh = np.eye(6) - k_vec @ h
                P = i_kh @ P @ i_kh.T + (k_vec @ k_vec.T) * r_eff
                P = 0.5 * (P + P.T)
                last_uwb_t = tk

        P, _ = _ensure_psd(P)
        est_hist[k] = x[:3]
        cov_hist[k] = P[:3, :3]

    tm = _traj_metrics(est_hist, vo_gt)
    err = est_hist - vo_gt
    nees = np.array([float(e @ np.linalg.solve(0.5 * (c + c.T) + 1e-9 * np.eye(3), e)) for e, c in zip(err, cov_hist)])
    return {
        "rmse": float(tm["rmse"]),
        "anees": float(np.mean(nees)),
        "cov95": float(np.mean(nees <= CHI2_3_95)),
        "abs_pr_err": abs(float(tm["path_length_ratio"]) - 1.0),
        "uwb_rej": float(uwb_rej),
    }
