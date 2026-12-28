"""Leak-free calibrated reliability models for visual VO and UWB range edges."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _lower_mad_std(x: np.ndarray, floor: float) -> float:
    """Lower-tail robust spread that avoids collapsing to 0 on boundary-saturated metrics."""
    q05, q50 = np.percentile(x, [5.0, 50.0])
    mad_std = 1.4826 * float(np.median(np.abs(x - q50)))
    low_std = float(q50 - q05) / 1.6448536
    return float(max(mad_std, low_std, floor))


@dataclass
class VisualReliabilityModel:
    """One-class robust lower-tail reliability scorer calibrated ONLY on clean calibration frames."""

    med_log_inliers: float
    std_log_inliers: float
    med_inlier_ratio: float
    std_inlier_ratio: float
    z_crit: float = -4.5
    temp_z: float = 0.5
    lambda_down: float = 0.60
    lambda_up: float = 0.25
    tau_off: float = 0.35
    tau_on: float = 0.70
    confirm_k: int = 2

    def score_raw(
        self,
        inlier_count: np.ndarray,
        inlier_ratio: np.ndarray,
        valid_transition: np.ndarray,
    ) -> np.ndarray:
        """Compute instantaneous calibrated reliability probability in [0, 1]."""
        z1 = (np.log1p(np.maximum(inlier_count, 0.0)) - self.med_log_inliers) / self.std_log_inliers
        z2 = (np.clip(inlier_ratio, 0.0, 1.0) - self.med_inlier_ratio) / self.std_inlier_ratio
        # One-sided lower-tail deviations so excess inliers never mask collapsed ratio (and vice versa)
        z_comb = 0.5 * (np.minimum(z1, 0.0) + np.minimum(z2, 0.0))
        p_feat = np.asarray(_sigmoid((z_comb - self.z_crit) / self.temp_z), dtype=np.float64)
        vtx_ok = (valid_transition > 0).astype(np.float64)
        return p_feat * vtx_ok

    def score_on_grid(
        self,
        vo_dict: dict[str, np.ndarray],
        t_grid: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Causal nearest-past projection onto t_grid + asymmetric EMA + debounced hysteresis."""
        t_src = np.asarray(vo_dict["timestamps"], dtype=np.float64)
        idx = np.clip(np.searchsorted(t_src, t_grid, side="right") - 1, 0, len(t_src) - 1)

        inl = vo_dict["inlier_count"][idx].astype(np.float64)
        rat = vo_dict["inlier_ratio"][idx].astype(np.float64)
        vtx = vo_dict["valid_transition"][idx].astype(np.float64)
        p_raw = self.score_raw(inl, rat, vtx)

        n = len(t_grid)
        p_ema = np.ones(n, dtype=np.float64)
        rel_flag = np.ones(n, dtype=bool)
        state = True
        below_cnt = 0
        cur = 1.0
        for k in range(n):
            val = float(p_raw[k])
            if k == 0 and t_grid[0] <= t_src[0] + 1e-6:
                cur = val
            else:
                alpha = self.lambda_down if val < cur else self.lambda_up
                cur = (1.0 - alpha) * cur + alpha * val
            p_ema[k] = cur
            if state:
                if cur < self.tau_off:
                    below_cnt += 1
                    if below_cnt >= self.confirm_k:
                        state = False
                        below_cnt = 0
                else:
                    below_cnt = 0
            else:
                if cur >= self.tau_on:
                    state = True
                    below_cnt = 0
            rel_flag[k] = state

        return {
            "p_raw": p_raw,
            "p_ema": p_ema,
            "rel_flag": rel_flag,
        }


def calibrate_visual_model(
    clean_vo: dict[str, dict[str, np.ndarray]],
    robots: list[str],
    t_start: float,
    t_split: float,
    z_crit: float = -4.5,
    temp_z: float = 0.5,
    tau_off: float = 0.35,
    tau_on: float = 0.70,
    confirm_k: int = 2,
) -> VisualReliabilityModel:
    """Fit VisualReliabilityModel strictly on clean calibration frames [t_start, t_split]."""
    log_inl_list = []
    rat_list = []
    for r in robots:
        d = clean_vo[r]
        ts = d["timestamps"]
        mask = (ts >= t_start) & (ts <= t_split) & (d["valid_transition"] > 0)
        mask[0] = False
        if not np.any(mask):
            continue
        log_inl_list.append(np.log1p(np.maximum(d["inlier_count"][mask].astype(np.float64), 0.0)))
        rat_list.append(np.clip(d["inlier_ratio"][mask].astype(np.float64), 0.0, 1.0))

    if not log_inl_list:
        raise ValueError("No valid calibration frames found for VisualReliabilityModel.")

    x1 = np.concatenate(log_inl_list)
    x2 = np.concatenate(rat_list)
    return VisualReliabilityModel(
        med_log_inliers=float(np.median(x1)),
        std_log_inliers=_lower_mad_std(x1, floor=0.15),
        med_inlier_ratio=float(np.median(x2)),
        std_inlier_ratio=_lower_mad_std(x2, floor=0.05),
        z_crit=z_crit,
        temp_z=temp_z,
        tau_off=tau_off,
        tau_on=tau_on,
        confirm_k=confirm_k,
    )


@dataclass
class UWBHeteroscedasticModel:
    """Additive range variance model: var_body = var_geom + var_rf(std, fpp_min)."""

    var_geom: float
    var_rf_mean: float
    feat_means: np.ndarray
    feat_stds: np.ndarray
    coef: np.ndarray
    intercept: float
    cal_scale: float
    var_body_fallback: float

    def _extract_features(self, uwb_df: pd.DataFrame) -> np.ndarray:
        s = uwb_df["std"].to_numpy(dtype=np.float64) if "std" in uwb_df.columns else np.full(len(uwb_df), np.nan)
        if {"fpp1", "fpp2"}.issubset(uwb_df.columns):
            neg_fpp_min = -np.minimum(
                uwb_df["fpp1"].to_numpy(dtype=np.float64),
                uwb_df["fpp2"].to_numpy(dtype=np.float64),
            )
        else:
            neg_fpp_min = np.full(len(uwb_df), np.nan)
        x = np.column_stack([s, neg_fpp_min])
        for c in range(x.shape[1]):
            bad = ~np.isfinite(x[:, c])
            if np.any(bad):
                x[bad, c] = self.feat_means[c]
        return x

    def predict_sigma(self, uwb_df: pd.DataFrame) -> np.ndarray:
        """Predict per-edge body-center range standard deviation (m)."""
        if len(uwb_df) == 0:
            return np.zeros(0, dtype=np.float64)
        x = self._extract_features(uwb_df)
        z = (x - self.feat_means) / self.feat_stds
        log_var = np.clip(z @ self.coef + self.intercept, -12.0, 4.0)
        var_rf = np.exp(log_var) * self.cal_scale
        var_rf = np.clip(var_rf, 0.25 * self.var_rf_mean, 4.0 * self.var_rf_mean)
        return np.sqrt(self.var_geom + var_rf)


def calibrate_uwb_het_model(
    uwb_cal: pd.DataFrame,
    clean_vo: dict[str, dict[str, np.ndarray]],
    ridge_alpha: float = 10.0,
) -> UWBHeteroscedasticModel:
    """Fit additive geometric + RF heteroscedastic variance model strictly on calibration split."""
    body_err = []
    for _, row in uwb_cal.iterrows():
        tu = float(row["timestamp"])
        r1, r2 = row["from_robot"], row["to_robot"]
        p1 = np.array([np.interp(tu, clean_vo[r1]["timestamps"], clean_vo[r1]["pos_gt"][:, c]) for c in range(3)])
        p2 = np.array([np.interp(tu, clean_vo[r2]["timestamps"], clean_vo[r2]["pos_gt"][:, c]) for c in range(3)])
        body_err.append(float(row["range"]) - float(np.linalg.norm(p1 - p2)))
    body_err_arr = np.asarray(body_err, dtype=np.float64)
    var_body = float(max(np.mean(body_err_arr ** 2), 1e-4))

    if "bias" in uwb_cal.columns:
        tag_err_arr = uwb_cal["bias"].to_numpy(dtype=np.float64)
    elif "gt_range" in uwb_cal.columns:
        tag_err_arr = (uwb_cal["range"] - uwb_cal["gt_range"]).to_numpy(dtype=np.float64)
    else:
        tag_err_arr = body_err_arr

    var_tag = float(max(np.mean(tag_err_arr ** 2), 1e-4))
    var_geom = float(max(0.0, var_body - var_tag))

    has_rf = {"std", "fpp1", "fpp2"}.issubset(uwb_cal.columns)
    if has_rf:
        s_raw = uwb_cal["std"].to_numpy(dtype=np.float64)
        neg_fpp = -np.minimum(
            uwb_cal["fpp1"].to_numpy(dtype=np.float64),
            uwb_cal["fpp2"].to_numpy(dtype=np.float64),
        )
        x = np.column_stack([s_raw, neg_fpp])
        good = np.all(np.isfinite(x), axis=1) & np.isfinite(tag_err_arr)
        x = x[good]
        y = np.log(tag_err_arr[good] ** 2 + 1e-4)
    else:
        x = np.zeros((0, 2), dtype=np.float64)
        y = np.zeros(0, dtype=np.float64)

    if len(x) < 10:
        return UWBHeteroscedasticModel(
            var_geom=var_geom,
            var_rf_mean=var_tag,
            feat_means=np.zeros(2, dtype=np.float64),
            feat_stds=np.ones(2, dtype=np.float64),
            coef=np.zeros(2, dtype=np.float64),
            intercept=float(np.log(var_tag)),
            cal_scale=1.0,
            var_body_fallback=var_body,
        )

    feat_means = np.mean(x, axis=0)
    feat_stds = np.maximum(np.std(x, axis=0), 1e-6)
    z = (x - feat_means) / feat_stds

    intercept = float(np.mean(y))
    yc = y - intercept
    gram = z.T @ z + ridge_alpha * np.eye(z.shape[1])
    coef = np.linalg.solve(gram, z.T @ yc)
    coef = np.maximum(coef, 0.0)

    raw_pred_var = np.exp(np.clip(z @ coef + intercept, -12.0, 4.0))
    cal_scale = float(var_tag / max(np.mean(raw_pred_var), 1e-9))

    return UWBHeteroscedasticModel(
        var_geom=var_geom,
        var_rf_mean=var_tag,
        feat_means=feat_means,
        feat_stds=feat_stds,
        coef=coef,
        intercept=intercept,
        cal_scale=cal_scale,
        var_body_fallback=var_body,
    )


def compute_calibration_kinematics(
    clean_vo: dict[str, dict[str, np.ndarray]],
    robots: list[str],
    t_start: float,
    t_split: float,
    grid_hz: float = 10.0,
) -> dict[str, float]:
    """Extract leak-free motion statistics from clean calibration GT for 6D damped CV filter."""
    dt = 1.0 / grid_hz
    t_cal = np.arange(t_start, t_split, dt, dtype=np.float64)
    v_all, a_all, v_prev, v_next = [], [], [], []
    for r in robots:
        d = clean_vo[r]
        gt = np.column_stack([np.interp(t_cal, d["timestamps"], d["pos_gt"][:, c]) for c in range(3)])
        v = np.diff(gt, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        v_all.append(v)
        a_all.append(a)
        v_prev.append(v[:-1].ravel())
        v_next.append(v[1:].ravel())

    v_cat = np.vstack(v_all)
    a_cat = np.vstack(a_all)
    speeds = np.linalg.norm(v_cat, axis=1)
    corr_lag1 = float(np.corrcoef(np.concatenate(v_prev), np.concatenate(v_next))[0, 1])

    return {
        "speed_mean": float(np.mean(speeds)),
        "speed_rms": float(np.sqrt(np.mean(speeds ** 2))),
        "speed_p95": float(np.percentile(speeds, 95)),
        "speed_axis_rms": float(np.sqrt(np.mean(v_cat ** 2))),
        "accel_axis_std": float(np.std(a_cat)),
        "vel_alpha_lag1": float(np.clip(corr_lag1, 0.85, 0.98)),
    }


def compute_binary_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE) on binary reliability labels."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((y_p - y_t) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_p >= lo) & (y_p <= hi if b == n_bins - 1 else y_p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(y_p[mask])))
    return {"brier": brier, "ece": float(ece)}
