#!/usr/bin/env python3
"""Task 2: Component ablation of Safe-Sel v4 (OASA-EKF) + gated baseline controls.

Uses scripts/06_q1_fusion_ablation.py (copy of src/fusion/q1_fusion.py with on/off
switches). Leaves existing repo scripts and results/logs/ completely untouched.
Writes outputs exclusively under results/v2/task2/.
"""

from __future__ import annotations

import concurrent.futures as cf_exec
import importlib.util
import json
import multiprocessing as mp
import os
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


def _load_ablation_runner():
    mod_path = PROJECT_ROOT / "scripts/06_q1_fusion_ablation.py"
    spec = importlib.util.spec_from_file_location("q1_fusion_ablation", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_q1_fusion_ablation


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

PERSIST_FAULT_CONDS = [
    "severe_fog",
    "depth_fog",
    "mild_fog_lowlight",
    "motion_blur",
    "two_agent_fog",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

OLD_ISO_CONDS = SINGLE_VIS_CONDS + ["two_agent_fog"]

ASYM_CONDS = SINGLE_VIS_CONDS + [
    "two_agent_fog",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

ALL_CONDS = ["clean", "clean+uwb_nlos10"] + ASYM_CONDS

# (name, group)
METHOD_META = [
    ("Independent VO", "ref"),
    ("Safe-Sel v4 (Full)", "v4_full"),
    ("v4 - Cross-Cov Sever", "ablation"),
    ("v4 - Directional Update", "ablation"),
    ("v4 - Asym Gate (sym Chi2)", "ablation"),
    ("v4 - Asym Gate (sym 4sig)", "ablation_diag"),
    ("v4 - Recovery Window", "ablation"),
    ("v4 - Mild-Deg Regime", "ablation"),
    ("v4 - Observability Switch", "ablation"),
    ("v4 - Het UWB Noise", "ablation"),
    ("Equal-Weight UWB", "baseline"),
    ("Equal-Weight +AsymGate", "baseline_gated"),
    ("Equal+Chi2-NIS (NoVis)", "baseline"),
    ("Equal+AsymGate (NoVis)", "baseline_gated"),
    ("Cauchy M-Est (NoVis)", "baseline"),
    ("Cauchy M-Est +AsymGate", "baseline_gated"),
    ("Split-CI (NoVis)", "baseline"),
    ("Split-CI +AsymGate", "baseline_gated"),
    ("Soft-Weighted (Vis)", "baseline"),
    ("Soft-Weighted +AsymGate", "baseline_gated"),
]
METHOD_ORDER = [m for m, _ in METHOD_META]
METHOD_GROUP = dict(METHOD_META)

GATE_PAIRS = [
    ("Equal-Weight UWB", "Equal-Weight +AsymGate", "no_vis_homo"),
    ("Equal+Chi2-NIS (NoVis)", "Equal+AsymGate (NoVis)", "no_vis_het"),
    ("Cauchy M-Est (NoVis)", "Cauchy M-Est +AsymGate", "no_vis_het_cauchy_w"),
    ("Split-CI (NoVis)", "Split-CI +AsymGate", "no_vis_het_ci"),
    ("Soft-Weighted (Vis)", "Soft-Weighted +AsymGate", "vis_homo"),
    ("v4 - Asym Gate (sym Chi2)", "Safe-Sel v4 (Full)", "vis_sel_het_chi2"),
    ("v4 - Asym Gate (sym 4sig)", "Safe-Sel v4 (Full)", "vis_sel_het_4s"),
]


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


def build_specs(sig_het_cur, rel_flag, p_raw, p_ema):
    v4_base = dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=sig_het_cur)
    return [
        ("Independent VO", "independent", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=None)),
        ("Safe-Sel v4 (Full)", "safe_sel_v4_oasa", dict(**v4_base)),
        ("v4 - Cross-Cov Sever", "safe_sel_v4_oasa", dict(**v4_base, use_sever_cross_cov=False)),
        ("v4 - Directional Update", "safe_sel_v4_oasa", dict(**v4_base, use_directional_update=False)),
        ("v4 - Asym Gate (sym Chi2)", "safe_sel_v4_oasa", dict(**v4_base, asym_gate_mode="sym_chi2")),
        ("v4 - Asym Gate (sym 4sig)", "safe_sel_v4_oasa", dict(**v4_base, asym_gate_mode="sym_4s")),
        ("v4 - Recovery Window", "safe_sel_v4_oasa", dict(**v4_base, use_recovery_window=False)),
        ("v4 - Mild-Deg Regime", "safe_sel_v4_oasa", dict(**v4_base, use_mild_deg_regime=False)),
        ("v4 - Observability Switch", "safe_sel_v4_oasa", dict(**v4_base, use_observability_switch=False)),
        ("v4 - Het UWB Noise", "safe_sel_v4_oasa", dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=None)),
        ("Equal-Weight UWB", "equal_no_gate", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=None)),
        ("Equal-Weight +AsymGate", "equal_no_gate", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=None, force_baseline_asym_gate=True)),
        ("Equal+Chi2-NIS (NoVis)", "equal_nis_only", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur)),
        ("Equal+AsymGate (NoVis)", "equal_nis_only", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur, force_baseline_asym_gate=True)),
        ("Cauchy M-Est (NoVis)", "robust_cauchy_novis", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur)),
        ("Cauchy M-Est +AsymGate", "robust_cauchy_novis", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur, force_baseline_asym_gate=True)),
        ("Split-CI (NoVis)", "split_ci_novis", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur)),
        ("Split-CI +AsymGate", "split_ci_novis", dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=sig_het_cur, force_baseline_asym_gate=True)),
        ("Soft-Weighted (Vis)", "soft_weighted", dict(rel_flags=None, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=None)),
        ("Soft-Weighted +AsymGate", "soft_weighted", dict(rel_flags=None, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=None, force_baseline_asym_gate=True)),
    ]


def _slice_sub(d: dict | None, sub_robots: list[str]) -> dict | None:
    if d is None:
        return None
    return {r: d[r] for r in sub_robots}


def _peer_diff_metrics(out_a: dict, out_b: dict, clean_peers: list[str]) -> tuple[float, float]:
    diffs = [np.linalg.norm(out_a[r]["pos_est"] - out_b[r]["pos_est"], axis=1) for r in clean_peers]
    cat = np.concatenate(diffs)
    return float(np.sqrt(np.mean(cat ** 2))), float(np.max(cat))


def run_one_sequence(seq: str) -> tuple[str, float, list[dict]]:
    t0_seq = time.time()
    run_fn = _load_ablation_runner()
    proc_dir = PROJECT_ROOT / "data/processed" / seq
    meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
    robots = meta["robots"]
    t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])
    seq_dir = PROJECT_ROOT / meta["seq_dir"]
    clean_vo, degs, _ = load_seq_bundle(proc_dir, robots)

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
    cl_dual = {r: vis_model.score_on_grid(clean_vo[r], t_grid) for r in robots}
    cl_rf = {r: cl_dual[r]["rel_flag"] for r in robots}
    cl_pr = {r: cl_dual[r]["p_raw"] for r in robots}
    cl_pe = {r: cl_dual[r]["p_ema"] for r in robots}

    uwb_sets = {
        "hold": (uwb_hold, uwb_sig_het),
        "nlos10": (uwb_nlos10, sig_het_nlos10),
        "burst": (uwb_nlos_burst, sig_het_burst),
    }

    # Counterfactual (clean_vo, identical UWB) & drop-degraded caches
    cf_cache: dict[str, dict[str, dict]] = {}
    drop2_cache: dict[str, dict[str, dict]] = {}
    for ukey, (u_df, s_het) in uwb_sets.items():
        cf_cache[ukey] = {}
        for mname, mode_key, extra in build_specs(s_het, cl_rf, cl_pr, cl_pe):
            cf_cache[ukey][mname] = run_fn(
                clean_vo, u_df, robots, t_split, t_end,
                mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                **extra,
            )
        r12 = ["ifo001", "ifo002"]
        m12 = ((u_df["from_robot"] != "ifo003") & (u_df["to_robot"] != "ifo003")).to_numpy()
        u12 = u_df.loc[m12].copy().reset_index(drop=True)
        s12 = s_het[m12]
        vo12 = _slice_sub(clean_vo, r12)
        drop2_cache[ukey] = {}
        for mname, mode_key, extra in build_specs(s12, _slice_sub(cl_rf, r12), _slice_sub(cl_pr, r12), _slice_sub(cl_pe, r12)):
            if mname == "Independent VO":
                drop2_cache[ukey][mname] = cf_cache[ukey][mname]
                continue
            drop2_cache[ukey][mname] = run_fn(
                vo12, u12, r12, t_split, t_end,
                mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                **extra,
            )

    r1 = ["ifo001"]
    u1 = uwb_hold.iloc[0:0].copy().reset_index(drop=True)
    s1 = np.zeros(0, dtype=np.float64)
    vo1 = _slice_sub(clean_vo, r1)
    drop1_cache: dict[str, dict] = {}
    for mname, mode_key, extra in build_specs(s1, _slice_sub(cl_rf, r1), _slice_sub(cl_pr, r1), _slice_sub(cl_pe, r1)):
        if mname == "Independent VO":
            drop1_cache[mname] = cf_cache["hold"][mname]
            continue
        drop1_cache[mname] = run_fn(
            vo1, u1, r1, t_split, t_end,
            mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
            cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
            **extra,
        )

    conds = [
        ("clean", clean_vo, "hold"),
        ("clean+uwb_nlos10", clean_vo, "nlos10"),
        ("severe_fog", degs["severe_fog"], "hold"),
        ("depth_fog", degs["depth_fog"], "hold"),
        ("mild_fog_lowlight", degs["mild_fog_lowlight"], "hold"),
        ("motion_blur", degs["motion_blur"], "hold"),
        ("intermittent_fog", degs["intermittent_fog"], "hold"),
        ("camera_blackout", degs["camera_blackout"], "hold"),
        ("two_agent_fog", degs["two_agent_fog"], "hold"),
        ("severe_fog+uwb_nlos10", degs["severe_fog"], "nlos10"),
        ("severe_fog+uwb_nlos_burst", degs["severe_fog"], "burst"),
    ]

    rows = []
    for cond_name, vo_cur, ukey in conds:
        uwb_cur, sig_het_cur = uwb_sets[ukey]
        clean_peers = ["ifo001"] if cond_name == "two_agent_fog" else ["ifo001", "ifo002"]

        if cond_name in ("clean", "clean+uwb_nlos10"):
            res_a_map = cf_cache[ukey]
        else:
            sc_dual = {r: vis_model.score_on_grid(vo_cur[r], t_grid) for r in robots}
            rf = {r: sc_dual[r]["rel_flag"] for r in robots}
            pr = {r: sc_dual[r]["p_raw"] for r in robots}
            pe = {r: sc_dual[r]["p_ema"] for r in robots}
            res_a_map = {}
            for mname, mode_key, extra in build_specs(sig_het_cur, rf, pr, pe):
                if mname == "Independent VO":
                    # Independent VO ignores UWB and visual reliability flags, but ifo003/ifo002 VO is degraded
                    res_a_map[mname] = run_fn(
                        vo_cur, uwb_cur, robots, t_split, t_end,
                        mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                        cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                        **extra,
                    )
                    continue
                res_a_map[mname] = run_fn(
                    vo_cur, uwb_cur, robots, t_split, t_end,
                    mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **extra,
                )

        indep_peer_rmse = float(np.mean([res_a_map["Independent VO"][r]["rmse"] for r in clean_peers]))
        for mname in METHOD_ORDER:
            out_a = res_a_map[mname]
            out_b = cf_cache[ukey][mname]
            out_drop = drop1_cache[mname] if cond_name == "two_agent_fog" else drop2_cache[ukey][mname]
            cf_rmse, cf_max = _peer_diff_metrics(out_a, out_b, clean_peers)
            drop_rmse, drop_max = _peer_diff_metrics(out_a, out_drop, clean_peers)
            peer_rmse_deg = float(np.mean([out_a[r]["rmse"] for r in clean_peers]))
            peer_rmse_cln = float(np.mean([out_b[r]["rmse"] for r in clean_peers]))
            st = out_a["__stats__"]
            rows.append({
                "seq": seq,
                "cond": cond_name,
                "method": mname,
                "group": METHOD_GROUP[mname],
                "agg_rmse": out_a["__aggregate__"]["rmse"],
                "ifo001_rmse": out_a["ifo001"]["rmse"],
                "ifo002_rmse": out_a["ifo002"]["rmse"],
                "ifo003_rmse": out_a["ifo003"]["rmse"],
                "clean_peer_rmse": peer_rmse_deg,
                "clean_peer_delta": peer_rmse_deg - indep_peer_rmse,
                "cf_peer_rmse_delta": peer_rmse_deg - peer_rmse_cln,
                "cf_iso_leak_rmse": cf_rmse,
                "cf_iso_leak_max": cf_max,
                "drop_deg_leak_rmse": drop_rmse,
                "drop_deg_leak_max": drop_max,
                "pr3": out_a["ifo003"]["path_length_ratio"],
                "p99_step3": out_a["ifo003"]["p99_step"],
                "anees_peer": float(np.mean([out_a[r]["anees"] for r in clean_peers])),
                "cov95_peer": float(np.mean([out_a[r]["cov95"] for r in clean_peers])),
                "anees_deg": out_a["ifo003"]["anees"],
                "cov95_deg": out_a["ifo003"]["cov95"],
                "min_eig": st["min_eig"],
                "min_eig_raw": st["min_eig_raw"],
                "n_psd_clips": st["n_psd_clips"],
                "max_pru_abs": st["max_pru_abs"],
                "uwb_sym": st["uwb_sym"],
                "uwb_dir": st["uwb_dir"],
                "uwb_rej": st["uwb_rej"],
                "uwb_uu_blk": st["uwb_uu_blk"],
                "reg_clean": st["reg_clean"],
                "reg_soft_vo": st["reg_soft_vo"],
                "reg_cv": st["reg_cv"],
                "reg_starved": st["reg_starved"],
                "n_rec_steps": st["n_rec_steps"],
                "n_unobs_steps": st["n_unobs_steps"],
                "n_mild_steps": st["n_mild_steps"],
            })

    return seq, time.time() - t0_seq, rows


def main() -> int:
    t0_all = time.time()
    out_dir = PROJECT_ROOT / "results/v2/task2"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_root = PROJECT_ROOT / "data/processed"
    seqs = [s for s in ALL_SEQS if (proc_root / s / "metadata.json").exists()]
    n_workers = min(2, max(1, os.cpu_count() or 1), len(seqs))
    print(f"=== TASK 2: COMPONENT ABLATION + GATED BASELINES ({len(seqs)} SEQS, {len(METHOD_ORDER)} VARIANTS, workers={n_workers}) ===", flush=True)

    all_rows = []
    if n_workers == 1:
        for seq in seqs:
            s_name, dt_s, rows = run_one_sequence(seq)
            all_rows.extend(rows)
            print(f"  [DONE SEQ] {s_name:<28} ({dt_s:.1f}s | cum {time.time() - t0_all:.1f}s)", flush=True)
    else:
        ctx = mp.get_context("fork")
        with cf_exec.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = {ex.submit(run_one_sequence, s): s for s in seqs}
            for fut in cf_exec.as_completed(futs):
                s_name, dt_s, rows = fut.result()
                all_rows.extend(rows)
                print(f"  [DONE SEQ] {s_name:<28} ({dt_s:.1f}s | cum {time.time() - t0_all:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df["seq_ord"] = df["seq"].map({s: i for i, s in enumerate(ALL_SEQS)})
    df["cond_ord"] = df["cond"].map({c: i for i, c in enumerate(ALL_CONDS)})
    df["meth_ord"] = df["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    df = df.sort_values(["seq_ord", "cond_ord", "meth_ord"]).drop(columns=["seq_ord", "cond_ord", "meth_ord"]).reset_index(drop=True)

    # Parity check vs baseline 05_q1_full_table.csv on overlapping methods
    name_map_05 = {"Safe-Sel v4 (Full)": "Safe-Sel v4 (OASA-EKF)"}
    df_orig = pd.read_csv(PROJECT_ROOT / "results/logs/05_q1_full_table.csv")[["seq", "cond", "method", "agg_rmse"]].rename(
        columns={"agg_rmse": "agg_rmse_05"}
    )
    df["method_05"] = df["method"].map(lambda m: name_map_05.get(m, m))
    df = df.merge(df_orig, left_on=["seq", "cond", "method_05"], right_on=["seq", "cond", "method"], how="left", suffixes=("", "_y"))
    df = df.drop(columns=["method_y", "method_05"])
    df["agg_rmse_abs_diff_05"] = (df["agg_rmse"] - df["agg_rmse_05"]).abs()

    df.to_csv(out_dir / "task2_ablation_table.csv", index=False)

    # Reference mean across ASYM_CONDS for deltas
    v4_asym_rmse = float(df[(df["method"] == "Safe-Sel v4 (Full)") & (df["cond"].isin(ASYM_CONDS))]["agg_rmse"].mean())
    v4_seq_rmse = df[(df["method"] == "Safe-Sel v4 (Full)") & (df["cond"].isin(ASYM_CONDS))].groupby("seq")["agg_rmse"].mean()

    sum_rows = []
    for mname in METHOD_ORDER:
        dm = df[df["method"] == mname]
        da = dm[dm["cond"].isin(ASYM_CONDS)]
        d56 = dm[dm["cond"].isin(OLD_ISO_CONDS)]
        d_pers = dm[dm["cond"].isin(PERSIST_FAULT_CONDS)]
        seq_m = da.groupby("seq")["agg_rmse"].mean()
        d_vs_v4_seq = float((seq_m - v4_seq_rmse).mean())

        def _cm(cname):
            return float(dm[dm["cond"] == cname]["agg_rmse"].mean())

        sum_rows.append({
            "method": mname,
            "group": METHOD_GROUP[mname],
            "asym_agg_rmse_n72": float(da["agg_rmse"].mean()),
            "asym_agg_rmse_std72": float(da["agg_rmse"].std(ddof=1)),
            "delta_vs_v4_m": float(da["agg_rmse"].mean()) - v4_asym_rmse,
            "seq_mean_delta_vs_v4_m": d_vs_v4_seq,
            "ifo003_rmse_n72": float(da["ifo003_rmse"].mean()),
            "dpeer_indep_n72": float(da["clean_peer_delta"].mean()),
            "dpeer_cf_n72": float(da["cf_peer_rmse_delta"].mean()),
            "cf_iso_n72": float(da["cf_iso_leak_rmse"].mean()),
            "drop_iso_n56": float(d56["drop_deg_leak_rmse"].mean()),
            "drop_max_persist56": float(d_pers["drop_deg_leak_max"].max()),
            "pr3_n72": float(da["pr3"].mean()),
            "anees_peer_n72": float(da["anees_peer"].mean()),
            "cov95_peer_n72": float(da["cov95_peer"].mean()),
            "uwb_rej_n72_mean": float(da["uwb_rej"].mean()),
            "min_eig_raw_min": float(da["min_eig_raw"].min()),
            "psd_clips_sum": int(da["n_psd_clips"].sum()),
            "max_pru_abs_max": float(da["max_pru_abs"].max()),
            "rec_steps_sum": int(da["n_rec_steps"].sum()),
            "unobs_steps_sum": int(da["n_unobs_steps"].sum()),
            "mild_steps_sum": int(da["n_mild_steps"].sum()),
            "rmse_clean": _cm("clean"),
            "rmse_clean_nlos10": _cm("clean+uwb_nlos10"),
            "rmse_interm_fog": _cm("intermittent_fog"),
            "rmse_blackout": _cm("camera_blackout"),
            "rmse_two_agent": _cm("two_agent_fog"),
            "rmse_sf_nlos10": _cm("severe_fog+uwb_nlos10"),
            "rmse_sf_burst": _cm("severe_fog+uwb_nlos_burst"),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "task2_ablation_summary.csv", index=False)

    piv = (
        df.pivot_table(index="cond", columns="method", values="agg_rmse", aggfunc="mean")
        .reindex(index=ALL_CONDS, columns=METHOD_ORDER)
    )
    piv.to_csv(out_dir / "task2_ablation_by_cond.csv")

    # Gate isolation comparison table (each baseline before vs after +AsymGate, plus v4)
    gate_rows = []
    for m_sym, m_asym, note in GATE_PAIRS:
        rs = df_sum[df_sum["method"] == m_sym].iloc[0]
        ra = df_sum[df_sum["method"] == m_asym].iloc[0]
        gate_rows.append({
            "pair_note": note,
            "without_asym": m_sym,
            "with_asym": m_asym,
            "rmse_no_asym": float(rs["asym_agg_rmse_n72"]),
            "rmse_asym": float(ra["asym_agg_rmse_n72"]),
            "delta_asym_minus_no": float(ra["asym_agg_rmse_n72"] - rs["asym_agg_rmse_n72"]),
            "dpeer_cf_no_asym": float(rs["dpeer_cf_n72"]),
            "dpeer_cf_asym": float(ra["dpeer_cf_n72"]),
            "cf_iso_no_asym": float(rs["cf_iso_n72"]),
            "cf_iso_asym": float(ra["cf_iso_n72"]),
            "pr3_no_asym": float(rs["pr3_n72"]),
            "pr3_asym": float(ra["pr3_n72"]),
            "clean_nlos10_no": float(rs["rmse_clean_nlos10"]),
            "clean_nlos10_asym": float(ra["rmse_clean_nlos10"]),
            "sf_nlos10_no": float(rs["rmse_sf_nlos10"]),
            "sf_nlos10_asym": float(ra["rmse_sf_nlos10"]),
            "sf_burst_no": float(rs["rmse_sf_burst"]),
            "sf_burst_asym": float(ra["rmse_sf_burst"]),
            "uwb_rej_no": float(rs["uwb_rej_n72_mean"]),
            "uwb_rej_asym": float(ra["uwb_rej_n72_mean"]),
        })
    df_gate = pd.DataFrame(gate_rows)
    df_gate.to_csv(out_dir / "task2_gate_isolation.csv", index=False)

    # Parity & sanity checks
    ov = df[df["agg_rmse_05"].notna()]
    max_parity_diff = float(ov["agg_rmse_abs_diff_05"].max())
    parity_by_m = ov.groupby("method")["agg_rmse_abs_diff_05"].max().to_dict()
    indep_cf_max = float(df[(df["method"] == "Independent VO") & (df["cond"].isin(ASYM_CONDS))]["cf_iso_leak_max"].max())

    # Exact-difference check: ensure each switch actually executed (or explain if inactive)
    switch_diag = {}
    for r in sum_rows:
        if r["group"] in ("ablation", "ablation_diag"):
            m = r["method"]
            d_v4 = df[df["method"] == "Safe-Sel v4 (Full)"].sort_values(["seq", "cond"])
            d_ab = df[df["method"] == m].sort_values(["seq", "cond"])
            max_rmse_chg = float((d_ab["agg_rmse"].to_numpy() - d_v4["agg_rmse"].to_numpy()).__abs__().max())
            switch_diag[m] = {
                "max_abs_agg_rmse_diff_vs_v4": max_rmse_chg,
                "min_eig_raw_min": r["min_eig_raw_min"],
                "psd_clips_sum": r["psd_clips_sum"],
                "max_pru_abs_max": r["max_pru_abs_max"],
                "rec_steps_sum": r["rec_steps_sum"],
                "unobs_steps_sum": r["unobs_steps_sum"],
                "mild_steps_sum": r["mild_steps_sum"],
            }

    metrics = {
        "n_seqs": len(seqs),
        "n_methods": len(METHOD_ORDER),
        "n_rows": int(len(df)),
        "elapsed_s": float(time.time() - t0_all),
        "parity_max_abs_agg_rmse_diff_vs_05": max_parity_diff,
        "parity_by_method_vs_05": {k: float(v) for k, v in parity_by_m.items()},
        "independent_vo_cf_iso_max_n72": indep_cf_max,
        "switch_diagnostics": switch_diag,
        "summary": sum_rows,
        "gate_isolation": gate_rows,
    }
    (out_dir / "task2_ablation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Print readable tables
    print("\n" + "=" * 144)
    print("TASK 2A: LEAVE-ONE-OUT COMPONENT ABLATION OF Safe-Sel v4 (n=72 asymmetric runs; Δ = ablated - v4 Full; positive Δ = component HELPS)")
    print("=" * 144)
    print(
        f"{'Variant':<27} | {'AggRMSE':>7} | {'dVsV4':>8} | {'if3RMSE':>7} | {'dPeerCF':>8} | {'CF(72)':>7} | "
        f"{'Drop(56)':>8} | {'DropMxP':>8} | {'PR3':>5} | {'Rej':>5} | {'MinEigR':>9} | {'Clips':>5} | {'MaxPRU':>8}"
    )
    print("-" * 144)
    for r in sum_rows:
        if r["group"] in ("ref", "v4_full", "ablation", "ablation_diag"):
            print(
                f"{r['method']:<27} | {r['asym_agg_rmse_n72']:6.4f}m | {r['delta_vs_v4_m']:+7.4f}m | "
                f"{r['ifo003_rmse_n72']:6.4f}m | {r['dpeer_cf_n72']:+7.4f}m | {r['cf_iso_n72']:6.4f}m | "
                f"{r['drop_iso_n56']:7.4f}m | {r['drop_max_persist56']:8.2e} | {r['pr3_n72']:5.2f} | "
                f"{r['uwb_rej_n72_mean']:5.0f} | {r['min_eig_raw_min']:+9.2e} | {r['psd_clips_sum']:5d} | {r['max_pru_abs_max']:8.2e}"
            )

    print("\n" + "=" * 136)
    print("TASK 2B: ASYMMETRIC GATE [-4.0, 2.6] ISOLATION ON SOFT-WEIGHTED & RANGE-ONLY BASELINES (n=72 asymmetric runs)")
    print("=" * 136)
    print(
        f"{'No-Asym Variant':<25} -> {'+Asym Variant':<23} | {'NoAsym':>7} | {'Asym':>7} | {'Δ(A-N)':>8} | "
        f"{'dPCF_N':>7} | {'dPCF_A':>7} | {'PR3_N':>5} | {'PR3_A':>5} | {'ClnNLOS':>13}"
    )
    print("-" * 136)
    for g in gate_rows:
        print(
            f"{g['without_asym']:<25} -> {g['with_asym']:<23} | {g['rmse_no_asym']:6.4f}m | {g['rmse_asym']:6.4f}m | "
            f"{g['delta_asym_minus_no']:+7.4f}m | {g['dpeer_cf_no_asym']:+6.3f}m | {g['dpeer_cf_asym']:+6.3f}m | "
            f"{g['pr3_no_asym']:5.2f} | {g['pr3_asym']:5.2f} | {g['clean_nlos10_no']:5.3f}->{g['clean_nlos10_asym']:5.3f}"
        )

    print("\n--- CONDITION-WISE MEAN AGG RMSE (m, n=8 seqs each) : v4 ABLATIONS ---")
    ab_cols = [m for m, g in METHOD_META if g in ("ref", "v4_full", "ablation", "ablation_diag")]
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    print(piv[ab_cols].round(4).to_string())

    print("\n--- CONDITION-WISE MEAN AGG RMSE (m, n=8 seqs each) : +AsymGate BASELINES ---")
    bl_cols = [m for m, g in METHOD_META if g in ("baseline", "baseline_gated")]
    print(piv[bl_cols].round(4).to_string())

    print("\n--- PARITY & SWITCH DIAGNOSTICS ---")
    print(f"  Parity vs 05_q1_full_table.csv ({len(ov)} overlapping rows): max |agg_rmse diff| = {max_parity_diff:.3e}")
    for k, v in parity_by_m.items():
        print(f"    {k:<26}: {v:.3e}")
    print(f"  Independent VO cf_iso max (n=72): {indep_cf_max:.3e} m")
    print(f"  v4 Full regime step counts (n=72): rec={sum_rows[1]['rec_steps_sum']}, unobs={sum_rows[1]['unobs_steps_sum']}, mild={sum_rows[1]['mild_steps_sum']}")
    for m, sd in switch_diag.items():
        print(f"    {m:<27}: max|ΔRMSE|={sd['max_abs_agg_rmse_diff_vs_v4']:.4f}m | clips={sd['psd_clips_sum']:4d} | minEigRaw={sd['min_eig_raw_min']:+.2e} | max|PRU|={sd['max_pru_abs_max']:.2e}")
    print(f"  Saved outputs under {out_dir} (elapsed {time.time() - t0_all:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
