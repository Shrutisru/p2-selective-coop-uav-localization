#!/usr/bin/env python3
"""Phase 2 Post-Hoc Analyses (Strictly Descriptive; No Confirmatory p-Values).

Writes all outputs to results/v3/posthoc/ without modifying results/v2/ or any
frozen SHA-256 locked file.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reliability.model import (
    calibrate_uwb_het_model,
    calibrate_visual_model,
    compute_calibration_kinematics,
)
from src.vo.miluv_loader import load_uwb_ranges


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def analyze_unseen_csvs(out_dir: Path) -> dict[str, pd.DataFrame]:
    """2A: Descriptive post-hoc slices from frozen results/v2/task5/ CSVs."""
    runs = pd.read_csv(PROJECT_ROOT / "results" / "v2" / "task5" / "task5_runs.csv")
    cal = pd.read_csv(PROJECT_ROOT / "results" / "v2" / "task5" / "task5_calibration_audit.csv")

    # 1. Regime occupancy & recovery steps per fault condition (v4-NoRec vs Full)
    v4 = runs[runs["method"].isin(["v4-NoRec", "Safe-Sel v4 (Full)"])].copy()
    v4["total_steps"] = v4["reg_clean"] + v4["reg_soft_vo"] + v4["reg_cv"] + v4["reg_starved"]
    v4["det_outage_frac"] = (v4["reg_soft_vo"] + v4["reg_cv"] + v4["reg_starved"]) / v4["total_steps"].clip(lower=1)
    reg_cond = (
        v4.groupby(["method", "cond"], as_index=False)[
            ["det_outage_frac", "reg_clean", "reg_soft_vo", "reg_cv", "reg_starved", "n_rec_steps", "n_mild_steps", "uwb_rej", "agg_rmse"]
        ]
        .mean()
    )
    reg_cond.to_csv(out_dir / "unseen_regime_by_cond.csv", index=False)

    # 2. Zigzag peers vs non-zigzag unseen sequences
    asym = runs[runs["is_asym"]].copy()
    asym["is_zigzag"] = asym["seq"].str.contains("zigzag")
    zz_cmp = (
        asym.groupby(["is_zigzag", "method"], as_index=False)[
            ["agg_rmse", "ifo001_rmse", "ifo002_rmse", "ifo003_rmse", "clean_peer_rmse", "cf_iso_leak_rmse", "uwb_rej"]
        ]
        .mean()
    )
    zz_cmp.to_csv(out_dir / "unseen_zigzag_vs_other.csv", index=False)

    # 3. Sparse (cir_*) vs Dense (default_*) UWB
    asym["uwb_regime"] = np.where(asym["seq"].str.startswith("cir_"), "sparse", "dense")
    sp_cmp = (
        asym.groupby(["uwb_regime", "method"], as_index=False)[
            ["agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse", "anees_peer", "cov95_peer", "uwb_rej"]
        ]
        .mean()
    )
    sp_cmp.to_csv(out_dir / "unseen_sparse_vs_dense.csv", index=False)

    # 4. Calibration vo_sigma floor & covariance consistency summary
    cal_summary = cal[
        ["seq", "n_uwb_cal", "n_uwb_hold", "uwb_sigma", "vo_sigma", "clean_vo_hold_rmse_ifo001", "clean_vo_hold_rmse_ifo002", "clean_vo_hold_rmse_ifo003"]
    ].copy()
    cal_summary.to_csv(out_dir / "unseen_vo_sigma_and_clean_vo.csv", index=False)

    return {
        "reg_cond": reg_cond,
        "zz_cmp": zz_cmp,
        "sp_cmp": sp_cmp,
        "cal_summary": cal_summary,
    }


def _zoh_resample_vo(vo_dict: dict[str, dict[str, np.ndarray]], t_grid: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Replace pos_est with strictly causal Zero-Order Hold (ZOH) on t_grid."""
    out = {}
    for r, d in vo_dict.items():
        d_new = dict(d)
        t_src = d["timestamps"]
        idx = np.clip(np.searchsorted(t_src, t_grid, side="right") - 1, 0, len(t_src) - 1)
        d_new["timestamps"] = t_grid.copy()
        d_new["pos_est"] = d["pos_est"][idx].copy()
        d_new["pos_gt"] = np.column_stack([np.interp(t_grid, t_src, d["pos_gt"][:, c]) for c in range(3)])
        out[r] = d_new
    return out


def _calibrate_gt_free_uwb_sigma(uwb_cal: pd.DataFrame, clean_vo: dict[str, dict[str, np.ndarray]]) -> float:
    """Estimate homogeneous UWB sigma without MoCap using VO-only inter-robot distances."""
    if len(uwb_cal) < 5:
        return 0.35
    errs = []
    for (r1, r2), grp in uwb_cal.groupby(["from_robot", "to_robot"]):
        if r1 not in clean_vo or r2 not in clean_vo:
            continue
        tu = grp["timestamp"].to_numpy(dtype=np.float64)
        p1 = np.column_stack([np.interp(tu, clean_vo[r1]["timestamps"], clean_vo[r1]["pos_est"][:, c]) for c in range(3)])
        p2 = np.column_stack([np.interp(tu, clean_vo[r2]["timestamps"], clean_vo[r2]["pos_est"][:, c]) for c in range(3)])
        d_vo = np.linalg.norm(p1 - p2, axis=1)
        errs.append(grp["range"].to_numpy(dtype=np.float64) - d_vo)
    if not errs:
        return 0.35
    all_e = np.concatenate(errs)
    med = float(np.median(all_e))
    mad = float(1.4826 * np.median(np.abs(all_e - med)))
    return float(np.clip(mad, 0.08, 1.0))


def _calibrate_gt_free_vo_sigma(clean_vo: dict[str, dict[str, np.ndarray]], t_start: float, t_split: float, grid_hz: float = 10.0) -> float:
    """Estimate VO noise without MoCap from high-frequency increment jitter (second-difference MAD)."""
    t_cal = np.arange(t_start, t_split, 1.0 / grid_hz, dtype=np.float64)
    sigmas = []
    for d in clean_vo.values():
        pos = np.column_stack([np.interp(t_cal, d["timestamps"], d["pos_est"][:, c]) for c in range(3)])
        dd = np.diff(pos, n=2, axis=0)
        # Var(x_{k+1} - 2x_k + x_{k-1}) = 6 * sigma_step^2 for white step noise
        norm_dd = np.linalg.norm(dd, axis=1) / np.sqrt(6.0)
        if len(norm_dd) > 5:
            sigmas.append(float(1.4826 * np.median(norm_dd)))
    return float(max(np.median(sigmas) if sigmas else 0.02, 0.0080))


def run_pilot_posthoc(out_dir: Path) -> None:
    """2B: Local post-hoc experiments on default_3_random_0 (strictly descriptive)."""
    seq = "default_3_random_0"
    ab_mod = _load_mod("q1_fusion_ablation", "scripts/06_q1_fusion_ablation.py")
    t3_mod = _load_mod("task3_additions", "scripts/06_task3_additions.py")
    t5_mod = _load_mod("task5_eval", "scripts/06_task5_eval.py")
    run_fn = ab_mod.run_q1_fusion_ablation

    proc_dir = PROJECT_ROOT / "data" / "processed" / seq
    seq_dir = PROJECT_ROOT / "data" / "raw" / seq
    meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
    t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])
    robots = list(meta["robots"])

    clean_vo, degs = t3_mod.load_seq_bundle(proc_dir, robots)
    vis_model = calibrate_visual_model(clean_vo, robots, t_start, t_split)
    uwb_all = load_uwb_ranges(seq_dir, robots, inter_uav_only=True, t_min=t_start, t_max=t_end)
    uwb_cal = uwb_all[uwb_all["timestamp"] <= t_split].copy().reset_index(drop=True)
    uwb_hold = uwb_all[(uwb_all["timestamp"] > t_split) & (uwb_all["timestamp"] <= t_end)].copy().reset_index(drop=True)

    het_model = calibrate_uwb_het_model(uwb_cal, clean_vo)
    sig_het_cur = het_model.predict_sigma(uwb_hold)
    uwb_sigma_gt = t3_mod.calibrate_uwb_body_sigma(uwb_cal, clean_vo)
    vo_sigma_gt = t3_mod.calibrate_vo_sigma(clean_vo, robots, t_start, t_split)
    kin_gt = compute_calibration_kinematics(clean_vo, robots, t_start, t_split, source_key="pos_gt", grid_hz=10.0)
    cv_alpha = kin_gt["vel_alpha_lag1"]
    cv_sig_a = kin_gt["accel_axis_std"]
    cv_v0 = max(kin_gt["speed_axis_rms"], 0.25)

    t_grid = np.arange(t_split, t_end, 0.1, dtype=np.float64)

    def _vo_for_cond(cond: str) -> dict[str, dict[str, np.ndarray]]:
        if cond in ("clean", "clean+uwb_nlos10"):
            return clean_vo
        if cond.startswith("severe_fog"):
            return degs["severe_fog"]
        return degs[cond]

    def _score_vo(vo_c: dict[str, dict[str, np.ndarray]]):
        sc = {r: vis_model.score_on_grid(vo_c[r], t_grid) for r in robots}
        return (
            {r: sc[r]["rel_flag"] for r in robots},
            {r: sc[r]["p_raw"] for r in robots},
            {r: sc[r]["p_ema"] for r in robots},
            sc,
        )

    # 1. Detector TPR, FPR, and detection lag on default_3_random_0
    det_rows = []
    sc_clean = vis_model.score_on_grid(clean_vo["ifo003"], t_grid)
    clean_fpr = float(np.mean(sc_clean["rel_flag"] == 0))
    for cond in t5_mod.ASYM_CONDS:
        vo_c = _vo_for_cond(cond)
        d3 = vo_c["ifo003"]
        sc3 = vis_model.score_on_grid(d3, t_grid)
        flagged = sc3["rel_flag"] == 0
        if cond in ("intermittent_fog", "camera_blackout"):
            hold_ts = d3["timestamps"][d3["timestamps"] > t_split]
            idx_src = np.clip(np.searchsorted(hold_ts, t_grid, side="right") - 1, 0, len(hold_ts) - 1)
            period = 200
            hi = 150 if cond == "intermittent_fog" else 130
            fault_mask = ((idx_src % period) >= 50) & ((idx_src % period) < hi)
        else:
            fault_mask = np.ones(len(t_grid), dtype=bool)

        tpr = float(np.mean(flagged[fault_mask])) if np.any(fault_mask) else float("nan")
        fpr = float(np.mean(flagged[~fault_mask])) if np.any(~fault_mask) else clean_fpr
        onset_idx = int(np.argmax(fault_mask))
        flagged_after = np.where(flagged[onset_idx:])[0]
        lag_s = float(flagged_after[0] * 0.1) if len(flagged_after) > 0 else float("nan")
        det_rows.append({
            "seq": seq,
            "cond": cond,
            "tpr": tpr,
            "fpr": fpr,
            "lag_s": lag_s,
            "mean_p_ema_fault": float(np.mean(sc3["p_ema"][fault_mask])),
        })
    pd.DataFrame(det_rows).to_csv(out_dir / "pilot_detector_tpr_fpr_lag.csv", index=False)

    # 2. Causal ZOH vs np.interp (11 conditions, v4-NoRec & Full)
    zoh_rows = []
    for cond in t5_mod.ALL_CONDS:
        vo_c = _vo_for_cond(cond)
        vo_zoh = _zoh_resample_vo(vo_c, t_grid)
        rf, pr, pe, _ = _score_vo(vo_c)
        uwb_c = uwb_hold
        s_het_c = sig_het_cur
        if cond in ("clean+uwb_nlos10", "severe_fog+uwb_nlos10"):
            uwb_c = t3_mod.inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
            s_het_c = het_model.predict_sigma(uwb_c)
        elif cond == "severe_fog+uwb_nlos_burst":
            uwb_c = t3_mod.inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=99)
            s_het_c = het_model.predict_sigma(uwb_c)

        for method_name, use_rec in [("v4-NoRec", False), ("Safe-Sel v4 (Full)", True)]:
            for resamp, vo_in in [("interp", vo_c), ("causal_zoh", vo_zoh)]:
                res = run_fn(
                    vo_in, uwb_c, robots, t_split, t_end,
                    mode="safe_sel_v4_oasa",
                    rel_flags=rf, p_raw=pr, p_ema=pe,
                    uwb_sigma=uwb_sigma_gt, uwb_edge_sigmas=s_het_c,
                    base_vo_sigma=vo_sigma_gt,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    use_recovery_window=use_rec, asym_gate_mode="asym",
                )
                zoh_rows.append({
                    "cond": cond, "method": method_name, "resampling": resamp,
                    "agg_rmse": float(res["__aggregate__"]["rmse"]),
                    "abs_pr3_err": abs(float(res["ifo003"]["path_length_ratio"]) - 1.0),
                    "cov95_peer": float(np.mean([res[r]["cov95"] for r in ("ifo001", "ifo002")])),
                })
    pd.DataFrame(zoh_rows).to_csv(out_dir / "pilot_causal_zoh_vs_interp.csv", index=False)

    # 3. GT-free calibration vs GT-referenced calibration
    vo_sigma_free = _calibrate_gt_free_vo_sigma(clean_vo, t_start, t_split)
    uwb_sigma_free = _calibrate_gt_free_uwb_sigma(uwb_cal, clean_vo)
    kin_free = compute_calibration_kinematics(clean_vo, robots, t_start, t_split, source_key="pos_est", grid_hz=10.0)
    gtfree_rows = []
    for cond in t5_mod.ASYM_CONDS:
        vo_c = _vo_for_cond(cond)
        rf, pr, pe, _ = _score_vo(vo_c)
        uwb_c = uwb_hold
        s_het_c = sig_het_cur
        if cond == "severe_fog+uwb_nlos10":
            uwb_c = t3_mod.inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
            s_het_c = het_model.predict_sigma(uwb_c)
        elif cond == "severe_fog+uwb_nlos_burst":
            uwb_c = t3_mod.inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=99)
            s_het_c = het_model.predict_sigma(uwb_c)

        for calib_type, u_sig, u_edge, v_sig, kin in [
            ("gt_calibrated", uwb_sigma_gt, s_het_c, vo_sigma_gt, kin_gt),
            ("gt_free", uwb_sigma_free, None, vo_sigma_free, kin_free),
        ]:
            res = run_fn(
                vo_c, uwb_c, robots, t_split, t_end,
                mode="safe_sel_v4_oasa",
                rel_flags=rf, p_raw=pr, p_ema=pe,
                uwb_sigma=u_sig, uwb_edge_sigmas=u_edge,
                base_vo_sigma=v_sig,
                cv_alpha=kin["vel_alpha_lag1"],
                cv_sigma_a=kin["accel_axis_std"],
                cv_init_vel_std=max(kin["speed_axis_rms"], 0.25),
                use_recovery_window=False, asym_gate_mode="asym",
            )
            gtfree_rows.append({
                "cond": cond, "calibration": calib_type,
                "uwb_sigma": u_sig, "vo_sigma": v_sig,
                "agg_rmse": float(res["__aggregate__"]["rmse"]),
                "cov95_peer": float(np.mean([res[r]["cov95"] for r in ("ifo001", "ifo002")])),
            })
    pd.DataFrame(gtfree_rows).to_csv(out_dir / "pilot_gt_free_vs_gt_calib.csv", index=False)

    # 4. Five NLOS seeds (42..46) on severe_fog+uwb_nlos10 and severe_fog+uwb_nlos_burst
    vo_sev = _vo_for_cond("severe_fog")
    rf_s, pr_s, pe_s, _ = _score_vo(vo_sev)
    nlos_rows = []
    for seed in [42, 43, 44, 45, 46]:
        for nlos_kind in ["uwb_nlos10", "uwb_nlos_burst"]:
            if nlos_kind == "uwb_nlos10":
                uwb_c = t3_mod.inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=seed)
            else:
                uwb_c = t3_mod.inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=seed)
            s_het_c = het_model.predict_sigma(uwb_c)
            for m_label, mode_kw in [
                ("v4-NoRec", dict(mode="safe_sel_v4_oasa", rel_flags=rf_s, p_raw=pr_s, p_ema=pe_s, use_recovery_window=False, asym_gate_mode="asym")),
                ("Soft+Gate+Het", dict(mode="soft_weighted", rel_flags=rf_s, p_raw=pr_s, p_ema=pe_s, force_baseline_asym_gate=True)),
                ("Chi2+Gate", dict(mode="equal_nis_only", force_baseline_asym_gate=True)),
            ]:
                res = run_fn(
                    vo_sev, uwb_c, robots, t_split, t_end,
                    uwb_sigma=uwb_sigma_gt, uwb_edge_sigmas=s_het_c,
                    base_vo_sigma=vo_sigma_gt,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **mode_kw,
                )
                nlos_rows.append({
                    "seed": seed, "nlos_kind": nlos_kind, "method": m_label,
                    "agg_rmse": float(res["__aggregate__"]["rmse"]),
                    "abs_pr3_err": abs(float(res["ifo003"]["path_length_ratio"]) - 1.0),
                    "uwb_rej": float(res["__stats__"]["uwb_rej"]),
                })
    pd.DataFrame(nlos_rows).to_csv(out_dir / "pilot_5_nlos_seeds.csv", index=False)

    # 5. Covariance consistency sweep (base_vo_sigma multiplier 1x, 3x, 5x, 8x)
    cov_rows = []
    for mult in [1.0, 3.0, 5.0, 8.0]:
        res = run_fn(
            vo_sev, uwb_hold, robots, t_split, t_end,
            mode="safe_sel_v4_oasa", rel_flags=rf_s, p_raw=pr_s, p_ema=pe_s,
            uwb_sigma=uwb_sigma_gt, uwb_edge_sigmas=sig_het_cur,
            base_vo_sigma=vo_sigma_gt * mult,
            cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
            use_recovery_window=False, asym_gate_mode="asym",
        )
        cov_rows.append({
            "vo_sigma_mult": mult,
            "vo_sigma_eff": vo_sigma_gt * mult,
            "agg_rmse": float(res["__aggregate__"]["rmse"]),
            "anees_peer": float(np.mean([res[r]["anees"] for r in ("ifo001", "ifo002")])),
            "cov95_peer": float(np.mean([res[r]["cov95"] for r in ("ifo001", "ifo002")])),
            "anees_deg": float(res["ifo003"]["anees"]),
            "cov95_deg": float(res["ifo003"]["cov95"]),
        })
    pd.DataFrame(cov_rows).to_csv(out_dir / "pilot_cov_inflation_sweep.csv", index=False)

    # 6. Wall-clock runtime benchmark (20 repeats)
    n_steps = len(t_grid)
    times_ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        run_fn(
            vo_sev, uwb_hold, robots, t_split, t_end,
            mode="safe_sel_v4_oasa", rel_flags=rf_s, p_raw=pr_s, p_ema=pe_s,
            uwb_sigma=uwb_sigma_gt, uwb_edge_sigmas=sig_het_cur,
            base_vo_sigma=vo_sigma_gt,
            cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
            use_recovery_window=False, asym_gate_mode="asym",
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    rt_info = {
        "hardware_cpu": platform.processor(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "n_steps": n_steps,
        "mean_total_ms": float(np.mean(times_ms)),
        "std_total_ms": float(np.std(times_ms)),
        "ms_per_step": float(np.mean(times_ms) / n_steps),
        "hz": float(1000.0 * n_steps / np.mean(times_ms)),
    }
    (out_dir / "runtime_benchmark.json").write_text(json.dumps(rt_info, indent=2), encoding="utf-8")


def main() -> int:
    out_dir = PROJECT_ROOT / "results" / "v3" / "posthoc"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Running 2A: Unseen CSV diagnostics (n=8)...", flush=True)
    u_res = analyze_unseen_csvs(out_dir)
    print("  Saved unseen_regime_by_cond, unseen_zigzag_vs_other, unseen_sparse_vs_dense, unseen_vo_sigma_and_clean_vo.")

    print("Running 2B: Pilot post-hoc experiments on default_3_random_0...", flush=True)
    run_pilot_posthoc(out_dir)
    print("  Saved detector TPR/FPR/lag, causal ZOH, GT-free calib, 5 NLOS seeds, cov inflation sweep, runtime.")

    # Print concise summary tables
    print("\n--- Unseen Zigzag vs Non-Zigzag (9 asym faults) ---")
    print(u_res["zz_cmp"].to_string(index=False))
    print("\n--- Unseen Sparse vs Dense UWB (9 asym faults) ---")
    print(u_res["sp_cmp"].to_string(index=False))
    print("\n--- Pilot Detector TPR / FPR / Lag (default_3_random_0) ---")
    print(pd.read_csv(out_dir / "pilot_detector_tpr_fpr_lag.csv").to_string(index=False))
    print("\n--- Pilot Causal ZOH vs Interp (mean over 11 conds) ---")
    z = pd.read_csv(out_dir / "pilot_causal_zoh_vs_interp.csv")
    print(z.groupby(["method", "resampling"], as_index=False)[["agg_rmse", "abs_pr3_err", "cov95_peer"]].mean().to_string(index=False))
    print("\n--- Pilot GT-Free vs GT Calib (mean over 9 asym conds) ---")
    g = pd.read_csv(out_dir / "pilot_gt_free_vs_gt_calib.csv")
    print(g.groupby("calibration", as_index=False)[["uwb_sigma", "vo_sigma", "agg_rmse", "cov95_peer"]].mean().to_string(index=False))
    print("\n--- Pilot 5 NLOS Seeds (42..46) ---")
    n5 = pd.read_csv(out_dir / "pilot_5_nlos_seeds.csv")
    print(n5.groupby(["nlos_kind", "method"], as_index=False)[["agg_rmse", "abs_pr3_err", "uwb_rej"]].agg(["mean", "std"]).to_string())
    print("\n--- Pilot Covariance Inflation Sweep (severe_fog) ---")
    print(pd.read_csv(out_dir / "pilot_cov_inflation_sweep.csv").to_string(index=False))
    print("\n--- Runtime Benchmark ---")
    print((out_dir / "runtime_benchmark.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
