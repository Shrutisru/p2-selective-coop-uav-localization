#!/usr/bin/env python3
"""Task 1: Counterfactual healthy-peer isolation leakage benchmark.

For each method X and fault condition:
  - Counterfactual leakage (primary Task 1 metric):
      Healthy-peer position difference between
        (a) X run with degraded ifo003 (or ifo002+ifo003 in two_agent_fog)
        (b) the same X run with clean ifo003 (or clean ifo002+ifo003 in two_agent_fog)
      with identical UWB data and calibration parameters.
  - Drop-degraded diagnostic (secondary metric):
      Healthy-peer position difference between (a) and the same X run with the
      degraded agent(s) removed entirely.

Copies only the exact data-loading, calibration, NLOS-injection, and scoring helpers
from scripts/05_q1_full_benchmark.py (commit b7321f8). Does not modify existing files.
Writes outputs exclusively under results/v2/task1/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.q1_fusion import run_q1_fusion
from src.reliability.model import (
    VisualReliabilityModel,
    calibrate_uwb_het_model,
    calibrate_visual_model,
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

SINGLE_VIS_CONDS = [
    "severe_fog",
    "depth_fog",
    "mild_fog_lowlight",
    "motion_blur",
    "intermittent_fog",
    "camera_blackout",
]

SINGLE_ALL_CONDS = SINGLE_VIS_CONDS + [
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

PERSIST_FAULT_CONDS = [
    "severe_fog",
    "depth_fog",
    "mild_fog_lowlight",
    "motion_blur",
    "two_agent_fog",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

ASYM_CONDS = SINGLE_VIS_CONDS + [
    "two_agent_fog",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

OLD_ISO_CONDS = SINGLE_VIS_CONDS + ["two_agent_fog"]

METHOD_ORDER = [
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


# --- Verbatim helpers from scripts/05_q1_full_benchmark.py (commit b7321f8) ---
def load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_seq_bundle(proc_dir: Path, robots: list[str]):
    clean = {r: load_npz_dict(proc_dir / "clean" / f"{r}.npz") for r in robots}
    degs, sidecars = {}, {}
    deg_root = proc_dir / "degradations"
    for name in SINGLE_VIS_CONDS:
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


def inject_uwb_nlos_burst(
    uwb_hold: pd.DataFrame,
    t_split: float,
    t_end: float,
    target_robot: str = "ifo003",
    burst_s: float = 5.0,
    seed: int = 99,
) -> pd.DataFrame:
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


def build_specs(sig_het_cur, rel_flag, p_raw, p_ema, rat_flag, rat_praw, rat_pema, gt_f, orac_praw):
    return [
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


def _slice_sub(d: dict | None, sub_robots: list[str]) -> dict | None:
    if d is None:
        return None
    return {r: d[r] for r in sub_robots}


def _peer_diff_metrics(out_a: dict, out_b: dict, clean_peers: list[str]) -> tuple[float, float, float]:
    diffs = [np.linalg.norm(out_a[r]["pos_est"] - out_b[r]["pos_est"], axis=1) for r in clean_peers]
    cat = np.concatenate(diffs)
    return float(np.sqrt(np.mean(cat ** 2))), float(np.mean(cat)), float(np.max(cat))


def main() -> int:
    t0_all = time.time()
    proc_root = PROJECT_ROOT / "data/processed"
    out_dir = PROJECT_ROOT / "results/v2/task1"
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs = [s for s in ALL_SEQS if (proc_root / s / "metadata.json").exists()]
    print(f"=== TASK 1: COUNTERFACTUAL ISOLATION LEAKAGE ({len(seqs)} MILUV SEQUENCES) ===", flush=True)

    rows = []
    for seq in seqs:
        t0_seq = time.time()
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
        cv_alpha = kin_gt["vel_alpha_lag1"]
        cv_sig_a = kin_gt["accel_axis_std"]
        cv_v0 = max(kin_gt["speed_axis_rms"], 0.25)

        uwb_sig_het = uwb_het.predict_sigma(uwb_hold)
        uwb_nlos10 = inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
        uwb_nlos_burst = inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=99)
        sig_het_nlos10 = uwb_het.predict_sigma(uwb_nlos10)
        sig_het_burst = uwb_het.predict_sigma(uwb_nlos_burst)

        t_grid = np.arange(t_split, t_end, 0.1, dtype=np.float64)

        # Clean visual scores shared across all counterfactual (b) and drop-degraded runs
        cl_dual = {r: vis_model.score_on_grid(clean_vo[r], t_grid) for r in robots}
        cl_rat = {r: score_single_cue_on_grid(vis_model, clean_vo[r], t_grid, cue="ratio") for r in robots}
        cl_rf = {r: cl_dual[r]["rel_flag"] for r in robots}
        cl_pr = {r: cl_dual[r]["p_raw"] for r in robots}
        cl_pe = {r: cl_dual[r]["p_ema"] for r in robots}
        cl_rrf = {r: cl_rat[r]["rel_flag"] for r in robots}
        cl_rpr = {r: cl_rat[r]["p_raw"] for r in robots}
        cl_rpe = {r: cl_rat[r]["p_ema"] for r in robots}
        cl_gtf = gt_rel_flags("clean", clean_vo, t_split, t_grid, sidecars)
        cl_opr = {r: cl_gtf[r].astype(np.float64) for r in robots}

        uwb_sets = {
            "hold": (uwb_hold, uwb_sig_het),
            "nlos10": (uwb_nlos10, sig_het_nlos10),
            "burst": (uwb_nlos_burst, sig_het_burst),
        }

        # Counterfactual (b): each method X run on clean_vo with identical UWB data
        cf_cache: dict[str, dict[str, dict]] = {}
        drop2_cache: dict[str, dict[str, dict]] = {}
        for ukey, (u_df, s_het) in uwb_sets.items():
            cf_cache[ukey] = {}
            for mname, mode_key, extra in build_specs(s_het, cl_rf, cl_pr, cl_pe, cl_rrf, cl_rpr, cl_rpe, cl_gtf, cl_opr):
                cf_cache[ukey][mname] = run_q1_fusion(
                    clean_vo, u_df, robots, t_split, t_end,
                    mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **extra,
                )

            # Secondary diagnostic: same method X with ifo003 removed (2-UAV filter)
            r12 = ["ifo001", "ifo002"]
            m12 = ((u_df["from_robot"] != "ifo003") & (u_df["to_robot"] != "ifo003")).to_numpy()
            u12 = u_df.loc[m12].copy().reset_index(drop=True)
            s12 = s_het[m12]
            vo12 = _slice_sub(clean_vo, r12)
            drop2_cache[ukey] = {}
            for mname, mode_key, extra in build_specs(
                s12,
                _slice_sub(cl_rf, r12), _slice_sub(cl_pr, r12), _slice_sub(cl_pe, r12),
                _slice_sub(cl_rrf, r12), _slice_sub(cl_rpr, r12), _slice_sub(cl_rpe, r12),
                _slice_sub(cl_gtf, r12), _slice_sub(cl_opr, r12),
            ):
                drop2_cache[ukey][mname] = run_q1_fusion(
                    vo12, u12, r12, t_split, t_end,
                    mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **extra,
                )

        # Secondary diagnostic for two_agent_fog: same method X with ifo002 & ifo003 removed (1-UAV filter)
        r1 = ["ifo001"]
        u1 = uwb_hold.iloc[0:0].copy().reset_index(drop=True)
        s1 = np.zeros(0, dtype=np.float64)
        vo1 = _slice_sub(clean_vo, r1)
        drop1_cache: dict[str, dict] = {}
        for mname, mode_key, extra in build_specs(
            s1,
            _slice_sub(cl_rf, r1), _slice_sub(cl_pr, r1), _slice_sub(cl_pe, r1),
            _slice_sub(cl_rrf, r1), _slice_sub(cl_rpr, r1), _slice_sub(cl_rpe, r1),
            _slice_sub(cl_gtf, r1), _slice_sub(cl_opr, r1),
        ):
            drop1_cache[mname] = run_q1_fusion(
                vo1, u1, r1, t_split, t_end,
                mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                **extra,
            )

        conds = [
            ("clean", clean_vo, "hold", "clean", "identity_clean"),
            ("clean+uwb_nlos10", clean_vo, "nlos10", "clean", "identity_clean_nlos10"),
            ("severe_fog", degs["severe_fog"], "hold", "severe_fog", "clean_ifo003"),
            ("depth_fog", degs["depth_fog"], "hold", "depth_fog", "clean_ifo003"),
            ("mild_fog_lowlight", degs["mild_fog_lowlight"], "hold", "mild_fog_lowlight", "clean_ifo003"),
            ("motion_blur", degs["motion_blur"], "hold", "motion_blur", "clean_ifo003"),
            ("intermittent_fog", degs["intermittent_fog"], "hold", "intermittent_fog", "clean_ifo003"),
            ("camera_blackout", degs["camera_blackout"], "hold", "camera_blackout", "clean_ifo003"),
            ("two_agent_fog", degs["two_agent_fog"], "hold", "two_agent_fog", "clean_ifo002_ifo003"),
            ("severe_fog+uwb_nlos10", degs["severe_fog"], "nlos10", "severe_fog", "clean_ifo003"),
            ("severe_fog+uwb_nlos_burst", degs["severe_fog"], "burst", "severe_fog", "clean_ifo003"),
        ]

        for cond_name, vo_cur, ukey, sched_name, cf_type in conds:
            uwb_cur, sig_het_cur = uwb_sets[ukey]
            clean_peers = ["ifo001"] if cond_name == "two_agent_fog" else ["ifo001", "ifo002"]

            if cond_name in ("clean", "clean+uwb_nlos10"):
                res_a_map = cf_cache[ukey]
            else:
                sc_dual = {r: vis_model.score_on_grid(vo_cur[r], t_grid) for r in robots}
                sc_rat = {r: score_single_cue_on_grid(vis_model, vo_cur[r], t_grid, cue="ratio") for r in robots}
                rf = {r: sc_dual[r]["rel_flag"] for r in robots}
                pr = {r: sc_dual[r]["p_raw"] for r in robots}
                pe = {r: sc_dual[r]["p_ema"] for r in robots}
                rrf = {r: sc_rat[r]["rel_flag"] for r in robots}
                rpr = {r: sc_rat[r]["p_raw"] for r in robots}
                rpe = {r: sc_rat[r]["p_ema"] for r in robots}
                gt_f = gt_rel_flags(sched_name, vo_cur, t_split, t_grid, sidecars)
                opr = {r: gt_f[r].astype(np.float64) for r in robots}

                res_a_map = {}
                for mname, mode_key, extra in build_specs(sig_het_cur, rf, pr, pe, rrf, rpr, rpe, gt_f, opr):
                    res_a_map[mname] = run_q1_fusion(
                        vo_cur, uwb_cur, robots, t_split, t_end,
                        mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                        cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                        **extra,
                    )

            for mname in METHOD_ORDER:
                out_a = res_a_map[mname]
                out_b = cf_cache[ukey][mname]
                out_drop = drop1_cache[mname] if cond_name == "two_agent_fog" else drop2_cache[ukey][mname]

                cf_rmse, cf_mae, cf_max = _peer_diff_metrics(out_a, out_b, clean_peers)
                drop_rmse, drop_mae, drop_max = _peer_diff_metrics(out_a, out_drop, clean_peers)
                peer_rmse_deg = float(np.mean([out_a[r]["rmse"] for r in clean_peers]))
                peer_rmse_cln = float(np.mean([out_b[r]["rmse"] for r in clean_peers]))

                rows.append({
                    "seq": seq,
                    "cond": cond_name,
                    "method": mname,
                    "cf_type": cf_type,
                    "n_clean_peers": len(clean_peers),
                    "agg_rmse": out_a["__aggregate__"]["rmse"],
                    "peer_rmse_deg": peer_rmse_deg,
                    "peer_rmse_clean": peer_rmse_cln,
                    "cf_peer_rmse_delta": peer_rmse_deg - peer_rmse_cln,
                    "cf_iso_leak_rmse": cf_rmse,
                    "cf_iso_leak_mae": cf_mae,
                    "cf_iso_leak_max": cf_max,
                    "drop_deg_leak_rmse": drop_rmse,
                    "drop_deg_leak_mae": drop_mae,
                    "drop_deg_leak_max": drop_max,
                })

        print(f"  [DONE SEQ] {seq:<28} ({time.time() - t0_seq:.1f}s | cum {time.time() - t0_all:.1f}s)", flush=True)

    df = pd.DataFrame(rows)

    # Merge read-only baseline results/logs/05_q1_full_table.csv for parity & old-vs-new comparison
    orig_path = PROJECT_ROOT / "results/logs/05_q1_full_table.csv"
    df_orig = pd.read_csv(orig_path)[["seq", "cond", "method", "agg_rmse", "iso_leak"]].rename(
        columns={"agg_rmse": "agg_rmse_05", "iso_leak": "old_iso_leak"}
    )
    df = df.merge(df_orig, on=["seq", "cond", "method"], how="left", validate="one_to_one")
    df["agg_rmse_abs_diff_05"] = (df["agg_rmse"] - df["agg_rmse_05"]).abs()

    table_csv = out_dir / "task1_isolation_table.csv"
    df.to_csv(table_csv, index=False)

    # Build method-level summary across clearly labeled condition subsets
    sum_rows = []
    for mname in METHOD_ORDER:
        dm = df[df["method"] == mname]
        d_old56 = dm[dm["cond"].isin(OLD_ISO_CONDS)]
        d_vis48 = dm[dm["cond"].isin(SINGLE_VIS_CONDS)]
        d_sgl64 = dm[dm["cond"].isin(SINGLE_ALL_CONDS)]
        d_2fog8 = dm[dm["cond"] == "two_agent_fog"]
        d_asym72 = dm[dm["cond"].isin(ASYM_CONDS)]
        d_pers56 = dm[dm["cond"].isin(PERSIST_FAULT_CONDS)]
        d_cln16 = dm[dm["cond"].isin(["clean", "clean+uwb_nlos10"])]
        sum_rows.append({
            "method": mname,
            "old_iso_n56_mean": float(d_old56["old_iso_leak"].mean()),
            "cf_iso_n56_mean": float(d_old56["cf_iso_leak_rmse"].mean()),
            "cf_iso_n48_single_vis": float(d_vis48["cf_iso_leak_rmse"].mean()),
            "cf_iso_n64_single_all": float(d_sgl64["cf_iso_leak_rmse"].mean()),
            "cf_iso_n8_two_agent": float(d_2fog8["cf_iso_leak_rmse"].mean()),
            "cf_iso_n72_mean": float(d_asym72["cf_iso_leak_rmse"].mean()),
            "cf_iso_n72_std": float(d_asym72["cf_iso_leak_rmse"].std(ddof=1)),
            "cf_iso_n72_max": float(d_asym72["cf_iso_leak_max"].max()),
            "cf_dpeer_n72_mean": float(d_asym72["cf_peer_rmse_delta"].mean()),
            "drop_iso_n56_mean": float(d_old56["drop_deg_leak_rmse"].mean()),
            "drop_iso_n72_mean": float(d_asym72["drop_deg_leak_rmse"].mean()),
            "drop_max_persist56": float(d_pers56["drop_deg_leak_max"].max()),
            "clean_identity_max": float(d_cln16["cf_iso_leak_max"].max()),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "task1_isolation_summary.csv", index=False)

    # Condition-wise mean counterfactual leakage RMSE (n=8 seqs per cell)
    piv = (
        df[df["cond"].isin(ASYM_CONDS)]
        .pivot_table(index="cond", columns="method", values="cf_iso_leak_rmse", aggfunc="mean")
        .reindex(index=ASYM_CONDS, columns=METHOD_ORDER)
    )
    piv.to_csv(out_dir / "task1_isolation_by_cond.csv")

    # Sanity checks
    max_agg_diff = float(df["agg_rmse_abs_diff_05"].max())
    indep_asym = df[(df["method"] == "Independent VO") & (df["cond"].isin(ASYM_CONDS))]
    indep_cf_max = float(indep_asym["cf_iso_leak_max"].max())
    indep_cf_rmse_max = float(indep_asym["cf_iso_leak_rmse"].max())
    indep_drop_max = float(indep_asym["drop_deg_leak_max"].max())
    orac_pers = df[(df["method"] == "Oracle-Sel (v4-Exact)") & (df["cond"].isin(PERSIST_FAULT_CONDS))]
    orac_drop_pers_max = float(orac_pers["drop_deg_leak_max"].max())
    cln_all_max = float(df[df["cond"].isin(["clean", "clean+uwb_nlos10"])]["cf_iso_leak_max"].max())

    metrics = {
        "n_seqs": len(seqs),
        "n_rows": int(len(df)),
        "elapsed_s": float(time.time() - t0_all),
        "parity_max_abs_agg_rmse_diff_vs_05": max_agg_diff,
        "independent_vo_cf_iso_leak_rmse_max_n72": indep_cf_rmse_max,
        "independent_vo_cf_iso_leak_max_n72": indep_cf_max,
        "independent_vo_cf_iso_exact_zero": bool(indep_cf_max == 0.0),
        "independent_vo_drop_deg_max_n72": indep_drop_max,
        "oracle_v4_drop_deg_max_persist56": orac_drop_pers_max,
        "clean_identity_cf_max_all_methods": cln_all_max,
        "summary": sum_rows,
    }
    (out_dir / "task1_isolation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Print formatted results
    print("\n" + "=" * 136)
    print("TASK 1 SUMMARY: OLD iso_leak vs FIXED COUNTERFACTUAL LEAKAGE (CF) & DROP-DEGRADED DIAGNOSTIC")
    print("=" * 136)
    print(
        f"{'Method':<26} | {'Old(56)':>7} | {'CF(56)':>7} | {'CF(48)':>7} | {'CF(64)':>7} | {'2Fog(8)':>7} | "
        f"{'CF(72) mean±std':>15} | {'dPeerCF':>8} | {'Drop(56)':>8} | {'DropMxP':>9}"
    )
    print("-" * 136)
    for r in sum_rows:
        print(
            f"{r['method']:<26} | {r['old_iso_n56_mean']:6.4f}m | {r['cf_iso_n56_mean']:6.4f}m | "
            f"{r['cf_iso_n48_single_vis']:6.4f}m | {r['cf_iso_n64_single_all']:6.4f}m | {r['cf_iso_n8_two_agent']:6.4f}m | "
            f"{r['cf_iso_n72_mean']:6.4f}±{r['cf_iso_n72_std']:6.4f}m | {r['cf_dpeer_n72_mean']:+7.4f}m | "
            f"{r['drop_iso_n56_mean']:7.4f}m | {r['drop_max_persist56']:8.2e}"
        )

    print("\n--- CONDITION-WISE MEAN COUNTERFACTUAL LEAKAGE RMSE (m, n=8 seqs each) ---")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print(piv.round(4).to_string())

    print("\n--- VERIFICATION CHECKS ---")
    print(f"  Parity vs results/logs/05_q1_full_table.csv (1056 rows): max |agg_rmse diff| = {max_agg_diff:.3e}")
    print(f"  Independent VO counterfactual max ||p_a - p_b|| (n=72):  {indep_cf_max:.3e} m  (exact zero: {indep_cf_max == 0.0})")
    print(f"  Independent VO drop-degraded max ||p_a - p_drop|| (n=72):{indep_drop_max:.3e} m")
    print(f"  Clean / clean+uwb_nlos10 identity check (all methods):   {cln_all_max:.3e} m")
    print(f"  Oracle-Sel (v4-Exact) drop-degraded max (persist n=56):  {orac_drop_pers_max:.3e} m")
    print(f"  Saved outputs under {out_dir} (elapsed {time.time() - t0_all:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
