#!/usr/bin/env python3
"""Step 5 (Autonomous Robots Q1 Final Benchmark + Sensitivity Suite):
- All 8 diverse MILUV 3-UAV sequences (n=72 asymmetric runs)
- 11 conditions incl. physically-motivated depth_fog, intermittent_fog, camera_blackout, two_agent_fog, UWB NLOS
- 14 methods incl. Safe-Sel v4 (OASA-EKF, Ours), Safe-Sel v3, Safe-Sel v2, Inlier-Ratio Only (v4),
  Soft-Weighted (Vis), Split-CI, Cauchy M-Est, Chi2-NIS, Equal-Weight, Independent VO, Fair Oracle-Sel (v4-Exact)
- Exact 3D ANEES, 95% Coverage, Theorem-1 Exact Zero-Leakage (incl. two_agent_fog with U<->U active)
- Holm-Bonferroni corrected Paired Wilcoxon (run-level n=72 & seq-level n=8) + 2s block bootstrap 95% CIs
- 1D Hyperparameter Sensitivity Sweep over alpha_obs, q_obs_pos, pos_gate, mild_cap across all 72 runs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.q1_fusion import run_q1_fusion
from src.reliability.model import (
    VisualReliabilityModel,
    calibrate_uwb_het_model,
    calibrate_visual_model,
    compute_binary_calibration_metrics,
    compute_calibration_kinematics,
)
from src.vo.miluv_loader import load_uwb_ranges

ALL_SEQS = [
    "default_3_random_0",
    "default_3_random_0b",
    "cirObstacles_3_random_0",
    "noAprilTags_3_random3_2b",
    "oneTagPerRobot_3_random_0",
    "cir_3_random3_0",
    "default_3_movingTriangle_0b",
    "default_3_zigzag_0",
]

ASYM_CONDS = [
    "severe_fog",
    "depth_fog",
    "mild_fog_lowlight",
    "motion_blur",
    "intermittent_fog",
    "camera_blackout",
    "two_agent_fog",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]


def load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_seq_bundle(proc_dir: Path, robots: list[str]):
    clean = {r: load_npz_dict(proc_dir / "clean" / f"{r}.npz") for r in robots}
    degs, sidecars = {}, {}
    deg_root = proc_dir / "degradations"
    for name in ["severe_fog", "depth_fog", "mild_fog_lowlight", "motion_blur", "intermittent_fog", "camera_blackout"]:
        p = deg_root / name / "ifo003.npz"
        if p.exists():
            d = {r: clean[r] for r in robots}
            d["ifo003"] = load_npz_dict(p)
            degs[name] = d
            sc = p.with_suffix(".gt_clean.npy")
            if sc.exists():
                sidecars[name] = np.load(sc)
    p2, p3 = deg_root / "severe_fog" / "ifo002.npz", deg_root / "severe_fog" / "ifo003.npz"
    if p2.exists() and p3.exists():
        d2 = {r: clean[r] for r in robots}
        d2["ifo002"] = load_npz_dict(p2)
        d2["ifo003"] = load_npz_dict(p3)
        degs["two_agent_fog"] = d2
    return clean, degs, sidecars


def calibrate_uwb_body_sigma(uwb_cal: pd.DataFrame, clean_vo: dict) -> float:
    res = []
    for _, row in uwb_cal.iterrows():
        tu, rg = float(row["timestamp"]), float(row["range"])
        if not np.isfinite(rg) or rg <= 0.05 or rg >= 50.0:
            continue
        r1, r2 = row["from_robot"], row["to_robot"]
        p1 = np.array([np.interp(tu, clean_vo[r1]["timestamps"], clean_vo[r1]["pos_gt"][:, c]) for c in range(3)])
        p2 = np.array([np.interp(tu, clean_vo[r2]["timestamps"], clean_vo[r2]["pos_gt"][:, c]) for c in range(3)])
        res.append(rg - float(np.linalg.norm(p1 - p2)))
    return float(np.sqrt(np.mean(np.square(res)))) if res else 0.35


def calibrate_vo_sigma(clean_vo: dict, robots: list[str], t_start: float, t_split: float, grid_hz: float = 10.0) -> float:
    dt = 1.0 / grid_hz
    t_cal = np.arange(t_start, t_split, dt, dtype=np.float64)
    dur_cal = max(t_split - t_start, 1e-6)
    step_stds, drift_sigmas = [], []
    for r in robots:
        d = clean_vo[r]
        est = np.column_stack([np.interp(t_cal, d["timestamps"], d["pos_est"][:, c]) for c in range(3)])
        gt = np.column_stack([np.interp(t_cal, d["timestamps"], d["pos_gt"][:, c]) for c in range(3)])
        step_stds.append(float(np.sqrt(np.mean(np.diff(est - gt, axis=0) ** 2))))
        axis_rmse = float(np.sqrt(np.mean((est - gt) ** 2)))
        drift_sigmas.append(axis_rmse * np.sqrt(dt / dur_cal))
    return float(max(np.median(step_stds), np.median(drift_sigmas), 0.0080))


def inject_uwb_nlos_iid(uwb_hold: pd.DataFrame, frac: float = 0.10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = uwb_hold.copy().reset_index(drop=True)
    n_out = int(round(frac * len(df)))
    if n_out == 0:
        return df
    idx = rng.choice(len(df), size=n_out, replace=False)
    df.loc[idx, "range"] = df.loc[idx, "range"].to_numpy(dtype=np.float64) + rng.uniform(1.5, 4.0, size=n_out)
    return df


def inject_uwb_nlos_burst(uwb_hold: pd.DataFrame, t_split: float, t_end: float, target_robot: str = "ifo003", burst_s: float = 5.0, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = uwb_hold.copy().reset_index(drop=True)
    dur = t_end - t_split
    t_b0, t_b2 = t_split + 0.35 * dur, t_split + 0.72 * dur
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    in_r = ((df["from_robot"] == target_robot) | (df["to_robot"] == target_robot)).to_numpy()
    mask = in_r & (((ts >= t_b0) & (ts <= t_b0 + burst_s)) | ((ts >= t_b2) & (ts <= t_b2 + burst_s)))
    if np.any(mask):
        df.loc[mask, "range"] = df.loc[mask, "range"].to_numpy(dtype=np.float64) + rng.uniform(2.0, 4.0, size=int(np.sum(mask)))
    return df


def gt_rel_flags(deg_name: str, vo_data: dict, t_split: float, t_grid: np.ndarray, sidecars: dict) -> dict[str, np.ndarray]:
    n = len(t_grid)
    out = {"ifo001": np.ones(n, dtype=bool), "ifo002": np.ones(n, dtype=bool), "ifo003": np.ones(n, dtype=bool)}
    if deg_name == "clean":
        return out
    if deg_name == "two_agent_fog":
        out["ifo002"] = np.zeros(n, dtype=bool)
        out["ifo003"] = np.zeros(n, dtype=bool)
        return out
    if deg_name in ("intermittent_fog", "camera_blackout"):
        d3 = vo_data["ifo003"]
        t_src = d3["timestamps"]
        after_idx = np.where(t_src > t_split)[0]
        src_clean = np.ones(len(t_src), dtype=bool)
        if deg_name in sidecars and len(sidecars[deg_name]) == len(after_idx):
            src_clean[after_idx] = sidecars[deg_name].astype(bool)
        elif len(after_idx) > 0:
            k_after = np.arange(len(after_idx))
            high = 150 if deg_name == "intermittent_fog" else 130
            src_clean[after_idx] = ~((k_after % 200 >= 50) & (k_after % 200 < high))
        idx = np.clip(np.searchsorted(t_src, t_grid, side="right") - 1, 0, len(t_src) - 1)
        out["ifo003"] = src_clean[idx]
        return out
    out["ifo003"] = np.zeros(n, dtype=bool)
    return out


def score_single_cue_on_grid(vis_model: VisualReliabilityModel, vo_dict: dict, t_grid: np.ndarray, cue: str = "ratio") -> dict:
    t_src = np.asarray(vo_dict["timestamps"], dtype=np.float64)
    idx = np.clip(np.searchsorted(t_src, t_grid, side="right") - 1, 0, len(t_src) - 1)
    inl = vo_dict["inlier_count"][idx].astype(np.float64)
    rat = vo_dict["inlier_ratio"][idx].astype(np.float64)
    vtx = vo_dict["valid_transition"][idx].astype(np.float64)
    z1, z2, _ = vis_model.compute_z_components(inl, rat)
    z_use = np.minimum(z2, 0.0) if cue == "ratio" else np.minimum(z1, 0.0)
    x_clip = np.clip((z_use - vis_model.z_crit) / vis_model.temp_z, -30.0, 30.0)
    p_raw = (1.0 / (1.0 + np.exp(-x_clip))) * (vtx > 0).astype(np.float64)

    n = len(t_grid)
    p_ema = np.ones(n, dtype=np.float64)
    rel_flag = np.ones(n, dtype=bool)
    state, below_cnt, cur = True, 0, 1.0
    for k in range(n):
        val = float(p_raw[k])
        if k == 0 and t_grid[0] <= t_src[0] + 1e-6:
            cur = val
        else:
            alpha = vis_model.lambda_down if val < cur else vis_model.lambda_up
            cur = (1.0 - alpha) * cur + alpha * val
        p_ema[k] = cur
        if state:
            if cur < vis_model.tau_off:
                below_cnt += 1
                if below_cnt >= vis_model.confirm_k:
                    state, below_cnt = False, 0
            else:
                below_cnt = 0
        else:
            if cur >= vis_model.tau_on:
                state, below_cnt = True, 0
        rel_flag[k] = state
    return {"p_raw": p_raw, "p_ema": p_ema, "rel_flag": rel_flag}


def block_bootstrap_ci(diff_err: np.ndarray, block_len: int = 20, n_boot: int = 1000, seed: int = 7) -> tuple[float, float, float]:
    n = len(diff_err)
    if n < block_len:
        m = float(np.mean(diff_err))
        return m, m, m
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        means[b] = float(np.mean(diff_err[idx]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diff_err)), float(lo), float(hi)


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running_max = {}, 0.0
    for rank, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, p * (m - rank)))
        adj[k] = running_max
    return adj


def main() -> int:
    proc_root = PROJECT_ROOT / "data/processed"
    seqs = [s for s in ALL_SEQS if (proc_root / s / "metadata.json").exists()]
    print(f"=== AUTONOMOUS ROBOTS Q1 FINAL BENCHMARK: {len(seqs)} MILUV SEQUENCES ===")

    all_rows = []
    seq_summaries = {}
    pooled_vis = {"y": [], "p_dual": [], "p_rat": [], "p_inl": [], "conf_p_clean": []}
    uwb_corr_records, vo_kin_check, het_ablation_records, zero_leak_post_iso = [], [], [], []
    time_series_diffs = {}
    sens_cache = {}  # seq -> (robots, t_split, t_end, uwb_sigma, vo_sigma, kin_gt, scored_asym)

    t0_global = time.time()

    for seq in seqs:
        proc_dir = proc_root / seq
        meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
        robots = meta["robots"]
        t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])
        seq_dir = PROJECT_ROOT / meta["seq_dir"]
        clean_vo, degs, sidecars = load_seq_bundle(proc_dir, robots)

        uwb_all = load_uwb_ranges(seq_dir, robots, t_min=t_start, t_max=t_end)
        uwb_cal = uwb_all[uwb_all["timestamp"] <= t_split].copy().reset_index(drop=True)
        uwb_hold = uwb_all[uwb_all["timestamp"] > t_split].copy().reset_index(drop=True)

        uwb_sigma = calibrate_uwb_body_sigma(uwb_cal, clean_vo)
        vo_sigma = calibrate_vo_sigma(clean_vo, robots, t_start, t_split)
        vis_model = calibrate_visual_model(clean_vo, robots, t_start, t_split)
        uwb_het = calibrate_uwb_het_model(uwb_cal, clean_vo)
        kin_gt = compute_calibration_kinematics(clean_vo, robots, t_start, t_split, source_key="pos_gt")
        kin_vo = compute_calibration_kinematics(clean_vo, robots, t_start, t_split, source_key="pos_est")

        uwb_sig_het = uwb_het.predict_sigma(uwb_hold)
        hold_dur = max(t_end - t_split, 1e-6)
        uwb_hz = len(uwb_hold) / hold_dur

        if {"bias", "std", "fpp1", "fpp2"}.issubset(uwb_hold.columns) and len(uwb_hold) > 20:
            ab = np.abs(uwb_hold["bias"].to_numpy(dtype=np.float64))
            s_rf = uwb_hold["std"].to_numpy(dtype=np.float64)
            nfpp = -np.minimum(uwb_hold["fpp1"].to_numpy(dtype=np.float64), uwb_hold["fpp2"].to_numpy(dtype=np.float64))
            uwb_corr_records.append({
                "seq": seq, "uwb_hz": round(uwb_hz, 2), "n_uwb_hold": len(uwb_hold),
                "uwb_body_sigma": round(uwb_sigma, 4),
                "spearman_std_absbias": round(float(spearmanr(s_rf, ab, nan_policy="omit").statistic), 4),
                "spearman_negfpp_absbias": round(float(spearmanr(nfpp, ab, nan_policy="omit").statistic), 4),
            })

        # Clean peer references (never observe degraded UAVs)
        uwb_hold_12 = uwb_hold[(uwb_hold["from_robot"] != "ifo003") & (uwb_hold["to_robot"] != "ifo003")].copy().reset_index(drop=True)
        sig_het_12 = uwb_het.predict_sigma(uwb_hold_12)
        ref_2uav_eq = run_q1_fusion(
            {"ifo001": clean_vo["ifo001"], "ifo002": clean_vo["ifo002"]},
            uwb_hold_12, ["ifo001", "ifo002"], t_split, t_end,
            mode="equal_no_gate", uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
        )
        ref_2uav_v4 = run_q1_fusion(
            {"ifo001": clean_vo["ifo001"], "ifo002": clean_vo["ifo002"]},
            uwb_hold_12, ["ifo001", "ifo002"], t_split, t_end,
            mode="safe_sel_v4_oasa", uwb_sigma=uwb_sigma, uwb_edge_sigmas=sig_het_12,
            base_vo_sigma=vo_sigma, cv_alpha=kin_gt["vel_alpha_lag1"],
            cv_sigma_a=kin_gt["accel_axis_std"], cv_init_vel_std=max(kin_gt["speed_axis_rms"], 0.25),
        )
        ref_1uav_indep = run_q1_fusion(
            {"ifo001": clean_vo["ifo001"]}, uwb_hold_12.iloc[0:0], ["ifo001"],
            t_split, t_end, mode="independent", base_vo_sigma=vo_sigma,
        )

        uwb_nlos10 = inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
        uwb_nlos_burst = inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=99)
        sig_het_nlos10 = uwb_het.predict_sigma(uwb_nlos10)
        sig_het_burst = uwb_het.predict_sigma(uwb_nlos_burst)

        conds = [
            ("clean", clean_vo, uwb_hold, uwb_sig_het, "clean"),
            ("clean+uwb_nlos10", clean_vo, uwb_nlos10, sig_het_nlos10, "clean"),
            ("severe_fog", degs["severe_fog"], uwb_hold, uwb_sig_het, "severe_fog"),
            ("depth_fog", degs["depth_fog"], uwb_hold, uwb_sig_het, "depth_fog"),
            ("mild_fog_lowlight", degs["mild_fog_lowlight"], uwb_hold, uwb_sig_het, "mild_fog_lowlight"),
            ("motion_blur", degs["motion_blur"], uwb_hold, uwb_sig_het, "motion_blur"),
            ("intermittent_fog", degs["intermittent_fog"], uwb_hold, uwb_sig_het, "intermittent_fog"),
            ("camera_blackout", degs["camera_blackout"], uwb_hold, uwb_sig_het, "camera_blackout"),
            ("two_agent_fog", degs["two_agent_fog"], uwb_hold, uwb_sig_het, "two_agent_fog"),
            ("severe_fog+uwb_nlos10", degs["severe_fog"], uwb_nlos10, sig_het_nlos10, "severe_fog"),
            ("severe_fog+uwb_nlos_burst", degs["severe_fog"], uwb_nlos_burst, sig_het_burst, "severe_fog"),
        ]

        t_grid = np.arange(t_split, t_end, 0.1, dtype=np.float64)
        cv_alpha, cv_sig_a, cv_v0 = kin_gt["vel_alpha_lag1"], kin_gt["accel_axis_std"], max(kin_gt["speed_axis_rms"], 0.25)

        seq_summaries[seq] = {
            "hold_dur_s": hold_dur, "uwb_count": len(uwb_hold), "uwb_hz": uwb_hz,
            "uwb_sigma": uwb_sigma, "vo_sigma": vo_sigma, "cv_alpha": cv_alpha,
            "cal_z_q005": vis_model.cal_z_q005, "cal_z_q01": vis_model.cal_z_q01,
        }

        scored_asym = []
        for cond_name, vo_cur, uwb_cur, sig_het_cur, sched_name in conds:
            t0_s = time.perf_counter()
            scores_dual = {r: vis_model.score_on_grid(vo_cur[r], t_grid) for r in robots}
            score_ms = (time.perf_counter() - t0_s) * 1000.0 / max(len(t_grid), 1)
            scores_rat = {r: score_single_cue_on_grid(vis_model, vo_cur[r], t_grid, cue="ratio") for r in robots}
            scores_inl = {r: score_single_cue_on_grid(vis_model, vo_cur[r], t_grid, cue="inliers") for r in robots}

            gt_f = gt_rel_flags(sched_name, vo_cur, t_split, t_grid, sidecars)
            rel_flag = {r: scores_dual[r]["rel_flag"] for r in robots}
            p_raw = {r: scores_dual[r]["p_raw"] for r in robots}
            p_ema = {r: scores_dual[r]["p_ema"] for r in robots}
            rat_flag = {r: scores_rat[r]["rel_flag"] for r in robots}
            rat_praw = {r: scores_rat[r]["p_raw"] for r in robots}
            rat_pema = {r: scores_rat[r]["p_ema"] for r in robots}
            orac_praw = {r: gt_f[r].astype(np.float64) for r in robots}

            if cond_name in ASYM_CONDS:
                scored_asym.append((cond_name, vo_cur, uwb_cur, sig_het_cur, rel_flag, p_raw, p_ema))

            if cond_name in ("clean", "severe_fog", "depth_fog", "mild_fog_lowlight", "motion_blur", "intermittent_fog", "camera_blackout", "two_agent_fog"):
                pooled_vis["y"].append(np.concatenate([gt_f[r].astype(float) for r in robots]))
                pooled_vis["p_dual"].append(np.concatenate([scores_dual[r]["p_ema"] for r in robots]))
                pooled_vis["p_rat"].append(np.concatenate([scores_rat[r]["p_ema"] for r in robots]))
                pooled_vis["p_inl"].append(np.concatenate([scores_inl[r]["p_ema"] for r in robots]))
            if cond_name == "clean":
                pooled_vis["conf_p_clean"].append(np.concatenate([scores_dual[r]["conformal_p"] for r in robots]))

            y_all = np.concatenate([gt_f[r].astype(float) for r in robots])
            f_all = np.concatenate([rel_flag[r] for r in robots])
            c_m, d_m = y_all > 0.5, ~(y_all > 0.5)
            fpr = float(np.mean(~f_all[c_m])) if np.any(c_m) else 0.0
            tpr = float(np.mean(~f_all[d_m])) if np.any(d_m) else np.nan
            y3, f3 = gt_f["ifo003"], rel_flag["ifo003"]
            fd, ff = np.where(~y3)[0], np.where(~f3)[0]
            det_lag = float((ff[0] - fd[0]) / 10.0) if (len(fd) > 0 and len(ff) > 0) else np.nan

            specs = [
                ("Independent VO", "independent", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=None)),
                ("Equal-Weight UWB", "equal_no_gate", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=None)),
                ("Equal+Chi2-NIS (NoVis)", "equal_nis_only", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur)),
                ("Cauchy M-Est (NoVis)", "robust_cauchy_novis", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur)),
                ("Split-CI (NoVis)", "split_ci_novis", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur)),
                ("Soft-Weighted (Vis)", "soft_weighted", dict(rel_flags=None, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=None)),
                ("Cal-Sel (CV+Het)", "selective_cv", dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=sig_het_cur)),
                ("Safe-Sel v2 (BinCV+NLOS)", "safe_sel_v2", dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=sig_het_cur)),
                ("Safe-Sel v3 (HardGate)", "safe_sel_v3_orig", dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=sig_het_cur)),
                ("Inlier-Ratio Only (v4)", "safe_sel_v4_oasa", dict(rel_flags=rat_flag, p_raw=rat_praw, p_ema=rat_pema, uwb_edge_sigmas=sig_het_cur)),
                ("Safe-Sel v4 (OASA-EKF)", "safe_sel_v4_oasa", dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=sig_het_cur)),
                ("Oracle-Sel (v4-Exact)", "safe_sel_v4_oasa", dict(rel_flags=gt_f, p_raw=orac_praw, p_ema=orac_praw, uwb_edge_sigmas=sig_het_cur)),
            ]

            res_map = {}
            indep_peer_rmse = None

            for mname, mode_key, extra in specs:
                t0_m = time.perf_counter()
                out = run_q1_fusion(
                    vo_cur, uwb_cur, robots, t_split, t_end,
                    mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **extra,
                )
                ekf_ms = (time.perf_counter() - t0_m) * 1000.0 / max(len(t_grid), 1)
                tot_ms = ekf_ms + (score_ms if ("Vis" in mname or "Sel" in mname or "Ratio" in mname) and "Oracle" not in mname else 0.0)
                res_map[mname] = out

                clean_peers = ["ifo001"] if cond_name == "two_agent_fog" else ["ifo001", "ifo002"]
                peer_rmse = float(np.mean([out[r]["rmse"] for r in clean_peers]))
                if mname == "Independent VO":
                    indep_peer_rmse = peer_rmse
                d_peer = peer_rmse - indep_peer_rmse

                iso_leak = np.nan
                if cond_name in ("severe_fog", "depth_fog", "mild_fog_lowlight", "motion_blur", "intermittent_fog", "camera_blackout"):
                    ref_use = ref_2uav_v4 if ("v4" in mname or "v2" in mname or "v3" in mname) else ref_2uav_eq
                    diffs_p = [np.linalg.norm(out[r]["pos_est"] - ref_use[r]["pos_est"], axis=1) for r in ["ifo001", "ifo002"]]
                    iso_leak = float(np.sqrt(np.mean(np.square(np.concatenate(diffs_p)))))
                elif cond_name == "two_agent_fog":
                    d1 = np.linalg.norm(out["ifo001"]["pos_est"] - ref_1uav_indep["ifo001"]["pos_est"], axis=1)
                    iso_leak = float(np.sqrt(np.mean(d1 ** 2)))

                if mname == "Oracle-Sel (v4-Exact)" and cond_name in ("severe_fog", "depth_fog", "two_agent_fog"):
                    ref_use = ref_1uav_indep if cond_name == "two_agent_fog" else ref_2uav_v4
                    chk_r = ["ifo001"] if cond_name == "two_agent_fog" else ["ifo001", "ifo002"]
                    max_diff = max(float(np.max(np.linalg.norm(out[r]["pos_est"] - ref_use[r]["pos_est"], axis=1))) for r in chk_r)
                    zero_leak_post_iso.append({"seq": seq, "cond": cond_name, "oracle_v4_max_peer_diff_m": max_diff})

                all_rows.append({
                    "seq": seq, "cond": cond_name, "method": mname,
                    "agg_rmse": out["__aggregate__"]["rmse"],
                    "ifo001_rmse": out["ifo001"]["rmse"], "ifo002_rmse": out["ifo002"]["rmse"], "ifo003_rmse": out["ifo003"]["rmse"],
                    "clean_peer_rmse": peer_rmse, "clean_peer_delta": d_peer, "iso_leak": iso_leak,
                    "pr3": out["ifo003"]["path_length_ratio"], "p99_step3": out["ifo003"]["p99_step"],
                    "anees_peer": float(np.mean([out[r]["anees"] for r in clean_peers])),
                    "cov95_peer": float(np.mean([out[r]["cov95"] for r in clean_peers])),
                    "anees_deg": out["ifo003"]["anees"], "cov95_deg": out["ifo003"]["cov95"],
                    "min_eig": out["__stats__"]["min_eig"],
                    "ms_per_step": tot_ms, "ekf_ms": ekf_ms, "score_ms": score_ms,
                    "fpr": fpr, "tpr": tpr, "det_lag_s": det_lag,
                })

            if cond_name in ASYM_CONDS:
                def _agg_err_ts(m_res):
                    sq = np.mean([np.sum((m_res[r]["pos_est"] - m_res[r]["pos_gt"]) ** 2, axis=1) for r in robots], axis=0)
                    return np.sqrt(sq)
                for m1 in [
                    "Independent VO", "Equal-Weight UWB", "Equal+Chi2-NIS (NoVis)", "Cauchy M-Est (NoVis)",
                    "Split-CI (NoVis)", "Soft-Weighted (Vis)", "Safe-Sel v2 (BinCV+NLOS)",
                    "Safe-Sel v3 (HardGate)", "Inlier-Ratio Only (v4)",
                ]:
                    time_series_diffs.setdefault((m1, "Safe-Sel v4 (OASA-EKF)"), []).append(
                        _agg_err_ts(res_map[m1]) - _agg_err_ts(res_map["Safe-Sel v4 (OASA-EKF)"])
                    )

        sens_cache[seq] = (robots, t_split, t_end, uwb_sigma, vo_sigma, kin_gt, scored_asym)

        # VO-only kinematics & Homo vs Het UWB ablation on severe_fog
        sf_sc = {r: vis_model.score_on_grid(degs["severe_fog"][r], t_grid) for r in robots}
        sf_rf, sf_pr, sf_pe = {r: sf_sc[r]["rel_flag"] for r in robots}, {r: sf_sc[r]["p_raw"] for r in robots}, {r: sf_sc[r]["p_ema"] for r in robots}
        o_gt = run_q1_fusion(degs["severe_fog"], uwb_hold, robots, t_split, t_end, mode="safe_sel_v4_oasa",
                             uwb_sigma=uwb_sigma, uwb_edge_sigmas=uwb_sig_het, base_vo_sigma=vo_sigma,
                             cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                             rel_flags=sf_rf, p_raw=sf_pr, p_ema=sf_pe)
        o_vo = run_q1_fusion(degs["severe_fog"], uwb_hold, robots, t_split, t_end, mode="safe_sel_v4_oasa",
                             uwb_sigma=uwb_sigma, uwb_edge_sigmas=uwb_sig_het, base_vo_sigma=vo_sigma,
                             cv_alpha=kin_vo["vel_alpha_lag1"], cv_sigma_a=kin_vo["accel_axis_std"],
                             cv_init_vel_std=max(kin_vo["speed_axis_rms"], 0.25),
                             rel_flags=sf_rf, p_raw=sf_pr, p_ema=sf_pe)
        o_hm = run_q1_fusion(degs["severe_fog"], uwb_hold, robots, t_split, t_end, mode="safe_sel_v4_oasa",
                             uwb_sigma=uwb_sigma, uwb_edge_sigmas=None, base_vo_sigma=vo_sigma,
                             cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                             rel_flags=sf_rf, p_raw=sf_pr, p_ema=sf_pe)
        vo_kin_check.append({"seq": seq, "gt_kin_rmse": o_gt["__aggregate__"]["rmse"], "vo_kin_rmse": o_vo["__aggregate__"]["rmse"], "diff_m": o_vo["__aggregate__"]["rmse"] - o_gt["__aggregate__"]["rmse"]})
        het_ablation_records.append({"seq": seq, "homo_rmse": o_hm["__aggregate__"]["rmse"], "het_rmse": o_gt["__aggregate__"]["rmse"], "diff_m": o_gt["__aggregate__"]["rmse"] - o_hm["__aggregate__"]["rmse"]})
        print(f"  [DONE SEQ] {seq:<28} ({time.time()-t0_global:.1f}s elapsed)")

    # ==========================================================================
    # 1D HYPERPARAMETER SENSITIVITY SWEEP (ALL 8 SEQS x 9 ASYM = 72 RUNS EACH)
    # ==========================================================================
    print("\n=== RUNNING 1D HYPERPARAMETER SENSITIVITY SWEEP (n=72 runs per setting) ===")
    skip_sens = os.environ.get("SKIP_SENS", "0") == "1"
    if skip_sens:
        print("  [SKIP_SENS=1] Skipping sensitivity sweep (existing 05_q1_sensitivity.csv left untouched).")
        sens_rows = []
        df_sens = pd.DataFrame()
    else:
        t0_sens = time.time()
        sweep_grid = [
            ("alpha_obs", [0.25, 0.40, 0.55, 0.70, 0.85]),
            ("q_obs_pos", [0.06, 0.09, 0.12, 0.15, 0.18]),
            ("pos_gate",  [2.0,  2.3,  2.6,  3.0,  3.5]),
            ("mild_cap",  [0.015, 0.030, 0.050, 0.080, 0.120]),
        ]
        sens_rows = []
        for pname, vals in sweep_grid:
            for val in vals:
                rmses, prs, dpeers = [], [], []
                for seq in seqs:
                    robots, t_sp, t_e, uwb_sig, vo_sig, kin_gt, scored_asym = sens_cache[seq]
                    kw = {pname: val}
                    for cn, vc, uc, sh, rf, pr, pe in scored_asym:
                        out = run_q1_fusion(
                            vc, uc, robots, t_sp, t_e, mode="safe_sel_v4_oasa",
                            uwb_sigma=uwb_sig, uwb_edge_sigmas=sh, base_vo_sigma=vo_sig,
                            cv_alpha=kin_gt["vel_alpha_lag1"], cv_sigma_a=kin_gt["accel_axis_std"],
                            cv_init_vel_std=max(kin_gt["speed_axis_rms"], 0.25),
                            rel_flags=rf, p_raw=pr, p_ema=pe, **kw,
                        )
                        rmses.append(out["__aggregate__"]["rmse"])
                        prs.append(out["ifo003"]["path_length_ratio"])
                sens_rows.append({
                    "param": pname, "value": val,
                    "mean_agg_rmse": float(np.mean(rmses)),
                    "std_agg_rmse": float(np.std(rmses)),
                    "mean_pr3": float(np.mean(prs)),
                })
                print(f"  {pname:<10} = {val:<6} -> Agg RMSE = {np.mean(rmses):.3f}±{np.std(rmses):.3f} m | PR3 = {np.mean(prs):.2f}")
        df_sens = pd.DataFrame(sens_rows)
        print(f"Sensitivity sweep done in {time.time()-t0_sens:.1f} s")

    # ==========================================================================
    # AGGREGATION & STATISTICAL RIGOR
    # ==========================================================================
    df = pd.DataFrame(all_rows)
    df_asym = df[df["cond"].isin(ASYM_CONDS)].copy()
    df_clean = df[df["cond"] == "clean"].copy()
    n_runs = len(seqs) * len(ASYM_CONDS)

    method_order = [
        "Independent VO",
        "Equal-Weight UWB",
        "Equal+Chi2-NIS (NoVis)",
        "Cauchy M-Est (NoVis)",
        "Split-CI (NoVis)",
        "Soft-Weighted (Vis)",
        "Cal-Sel (CV+Het)",
        "Safe-Sel v2 (BinCV+NLOS)",
        "Safe-Sel v3 (HardGate)",
        "Inlier-Ratio Only (v4)",
        "Safe-Sel v4 (OASA-EKF)",
        "Oracle-Sel (v4-Exact)",
    ]

    print(f"\n{'='*145}")
    print(f"AUTONOMOUS ROBOTS Q1 FINAL SUMMARY: {len(seqs)} SEQUENCES x {len(ASYM_CONDS)} ASYMMETRIC FAULTS (n={n_runs} runs)")
    print(f"{'='*145}")
    print(f"{'Method':<26} | {'Agg RMSE':>13} | {'ifo3':>6} | {'dPeer':>7} | {'IsoLk':>7} | {'PR3':>5} | {'ANEESp':>6} | {'Cov95p':>6} | {'ANEES3':>6} | {'Cov95d':>6} | {'ms/st':>6}")
    print("-" * 145)
    asym_summary = {}
    for mn in method_order:
        sub = df_asym[df_asym["method"] == mn]
        rec = {
            "mean_agg_rmse": float(sub["agg_rmse"].mean()),
            "std_agg_rmse": float(sub["agg_rmse"].std()),
            "mean_ifo3_rmse": float(sub["ifo003_rmse"].mean()),
            "mean_clean_peer_delta": float(sub["clean_peer_delta"].mean()),
            "mean_iso_leak": float(sub["iso_leak"].dropna().mean()),
            "mean_pr3": float(sub["pr3"].mean()),
            "mean_anees_peer": float(sub["anees_peer"].mean()),
            "mean_cov95_peer": float(sub["cov95_peer"].mean()),
            "mean_anees_deg": float(sub["anees_deg"].mean()),
            "mean_cov95_deg": float(sub["cov95_deg"].mean()),
            "min_eig_all": float(sub["min_eig"].min()),
            "mean_ms_step": float(sub["ms_per_step"].mean()),
        }
        asym_summary[mn] = rec
        print(
            f"{mn:<26} | {rec['mean_agg_rmse']:5.3f}±{rec['std_agg_rmse']:5.3f}m | {rec['mean_ifo3_rmse']:5.3f}m | "
            f"{rec['mean_clean_peer_delta']:+6.3f}m | {rec['mean_iso_leak']:6.4f}m | {rec['mean_pr3']:5.2f} | "
            f"{rec['mean_anees_peer']:6.2f} | {rec['mean_cov95_peer']*100:5.1f}% | {rec['mean_anees_deg']:6.2f} | "
            f"{rec['mean_cov95_deg']*100:5.1f}% | {rec['mean_ms_step']:5.2f}"
        )

    print("\n--- CLEAN NOMINAL SANITY (8 SEQS) ---")
    clean_summary = {}
    for mn in ["Independent VO", "Equal-Weight UWB", "Equal+Chi2-NIS (NoVis)", "Cauchy M-Est (NoVis)", "Split-CI (NoVis)", "Safe-Sel v4 (OASA-EKF)"]:
        sub = df_clean[df_clean["method"] == mn]
        clean_summary[mn] = {"mean_agg_rmse": float(sub["agg_rmse"].mean()), "mean_anees_peer": float(sub["anees_peer"].mean())}
        print(f"  {mn:<26} | Clean Agg={sub['agg_rmse'].mean():.3f} m | ANEES={sub['anees_peer'].mean():.2f} | Cov95={sub['cov95_peer'].mean()*100:.1f}%")

    print("\n--- CONDITION-WISE MEAN AGGREGATE RMSE ACROSS 8 SEQUENCES ---")
    cond_piv = df.pivot_table(index="cond", columns="method", values="agg_rmse", aggfunc="mean")
    show_cols = [
        "Independent VO", "Equal-Weight UWB", "Equal+Chi2-NIS (NoVis)", "Cauchy M-Est (NoVis)",
        "Split-CI (NoVis)", "Soft-Weighted (Vis)", "Safe-Sel v2 (BinCV+NLOS)", "Safe-Sel v3 (HardGate)",
        "Inlier-Ratio Only (v4)", "Safe-Sel v4 (OASA-EKF)", "Oracle-Sel (v4-Exact)",
    ]
    cond_order = ["clean", "clean+uwb_nlos10"] + ASYM_CONDS
    print(cond_piv.loc[cond_order, show_cols].round(3).to_string())

    print("\n--- STATISTICAL RIGOR: HOLM-BONFERRONI PAIRED WILCOXON + 2s BLOCK BOOTSTRAP (POSITIVE = v4 OASA BETTER) ---")
    comp_list = [
        "Independent VO", "Equal-Weight UWB", "Equal+Chi2-NIS (NoVis)", "Cauchy M-Est (NoVis)",
        "Split-CI (NoVis)", "Soft-Weighted (Vis)", "Safe-Sel v2 (BinCV+NLOS)",
        "Safe-Sel v3 (HardGate)", "Inlier-Ratio Only (v4)",
    ]
    raw_p_run, raw_p_seq, stats_out = {}, {}, {}
    piv_run = df_asym.pivot(index=["seq", "cond"], columns="method", values="agg_rmse")
    piv_seq = df_asym.groupby(["seq", "method"])["agg_rmse"].mean().unstack()
    for m1 in comp_list:
        m2 = "Safe-Sel v4 (OASA-EKF)"
        key = f"{m1} -> {m2}"
        d_run = (piv_run[m1] - piv_run[m2]).to_numpy()
        d_seq = (piv_seq[m1] - piv_seq[m2]).to_numpy()
        _, pr = wilcoxon(d_run) if np.any(np.abs(d_run) > 1e-12) else (0.0, 1.0)
        _, ps = wilcoxon(d_seq) if np.any(np.abs(d_seq) > 1e-12) else (0.0, 1.0)
        raw_p_run[key], raw_p_seq[key] = float(pr), float(ps)
        bm, blo, bhi = block_bootstrap_ci(np.concatenate(time_series_diffs[(m1, m2)]))
        stats_out[key] = {
            "mean_diff_m": float(np.mean(d_run)),
            "win_rate_runs": float(np.mean(d_run > 1e-6)),
            "win_rate_seqs": float(np.mean(d_seq > 1e-6)),
            "p_run_raw": float(pr), "p_seq_raw": float(ps),
            "boot_mean_m": bm, "boot_ci_lo": blo, "boot_ci_hi": bhi,
        }
    adj_run, adj_seq = holm_bonferroni(raw_p_run), holm_bonferroni(raw_p_seq)
    for k, rec in stats_out.items():
        rec["p_run_holm"], rec["p_seq_holm"] = adj_run[k], adj_seq[k]
        print(
            f"  {k:<48} | d={rec['mean_diff_m']:+.3f}m | Boot=[{rec['boot_ci_lo']:+.3f},{rec['boot_ci_hi']:+.3f}] | "
            f"Win={rec['win_rate_runs']*100:4.1f}% ({int(round(rec['win_rate_seqs']*len(seqs)))}/{len(seqs)} seq) | "
            f"p_run(Holm)={rec['p_run_holm']:.2e} | p_seq(raw)={rec['p_seq_raw']:.4f}"
        )

    y_pool = np.concatenate(pooled_vis["y"])
    cue_ablation = {}
    for cname, key in [("Dual-Cue (log_inl + ratio)", "p_dual"), ("Single-Cue (inlier_ratio only)", "p_rat"), ("Single-Cue (log_inliers only)", "p_inl")]:
        pp = np.concatenate(pooled_vis[key])
        cue_ablation[cname] = {
            "auroc": float(roc_auc_score(y_pool, pp)),
            "auprc": float(average_precision_score(1.0 - y_pool, 1.0 - pp)),
            **compute_binary_calibration_metrics(y_pool, pp),
        }
    conf_p = np.concatenate(pooled_vis["conf_p_clean"])
    conformal_emp = {f"alpha_{a:.2f}": float(np.mean(conf_p <= a)) for a in [0.01, 0.02, 0.05]}
    max_orac_leak = max(r["oracle_v4_max_peer_diff_m"] for r in zero_leak_post_iso) if zero_leak_post_iso else float("nan")
    print(f"\n--- THEOREM 1 EXACT ZERO-LEAKAGE CHECK (Oracle-v4 across {len(zero_leak_post_iso)} runs incl. two_agent_fog) ---")
    print(f"  Max clean-peer position difference = {max_orac_leak:.3e} m")
    print(f"  VO-only vs GT kinematics mean diff = {np.mean([r['diff_m'] for r in vo_kin_check]):+.4f} m")
    print(f"  Het-UWB vs Homo-UWB mean diff      = {np.mean([r['diff_m'] for r in het_ablation_records]):+.4f} m")

    log_dir = PROJECT_ROOT / "results/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(log_dir / "05_q1_full_table.csv", index=False)
    if len(df_sens) > 0:
        df_sens.to_csv(log_dir / "05_q1_sensitivity.csv", index=False)
    payload = {
        "sequences": seqs, "asym_conditions": ASYM_CONDS, "n_asym_runs": n_runs,
        "seq_summaries": seq_summaries, "asym_summary": asym_summary, "clean_summary": clean_summary,
        "condition_mean_rmse": cond_piv.loc[cond_order, show_cols].to_dict(),
        "statistical_tests": stats_out, "cue_ablation": cue_ablation,
        "conformal_empirical_fa": conformal_emp, "theorem1_zero_leak_max_m": max_orac_leak,
        "vo_kin_check": vo_kin_check, "het_uwb_ablation": het_ablation_records,
        "uwb_rf_correlations": uwb_corr_records, "sensitivity_sweep": sens_rows,
    }
    (log_dir / "05_q1_full_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved final Q1 CSV/JSON outputs (total elapsed {time.time() - t0_global:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
