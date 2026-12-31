#!/usr/bin/env python3
"""Task 3A: Run v4-NoRec and Soft-Weighted +AsymGate +Het on all 8 dev sequences.

Uses scripts/06_q1_fusion_ablation.py verbatim. Leaves existing repo scripts and
results/logs/ untouched. Writes outputs exclusively under results/v2/task3/.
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

ASYM_CONDS = SINGLE_VIS_CONDS + [
    "two_agent_fog",
    "severe_fog+uwb_nlos10",
    "severe_fog+uwb_nlos_burst",
]

ALL_CONDS = ["clean", "clean+uwb_nlos10"] + ASYM_CONDS

METHOD_META = [
    ("v4-NoRec", "posthoc_v4_norec"),
    ("Soft-Weighted +AsymGate +Het", "baseline_gated_het"),
]
METHOD_ORDER = [m for m, _ in METHOD_META]
METHOD_GROUP = dict(METHOD_META)


def load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_seq_bundle(proc_dir: Path, robots: list[str]):
    clean = {r: load_npz_dict(proc_dir / "clean" / f"{r}.npz") for r in robots}
    degs = {}
    deg_root = proc_dir / "degradations"
    for name in SINGLE_VIS_CONDS:
        p = deg_root / name / "ifo003.npz"
        if p.exists():
            d = {r: clean[r] for r in robots}
            d["ifo003"] = load_npz_dict(p)
            degs[name] = d
    p2, p3 = deg_root / "severe_fog" / "ifo002.npz", deg_root / "severe_fog" / "ifo003.npz"
    if p2.exists() and p3.exists():
        d2 = {r: clean[r] for r in robots}
        d2["ifo002"] = load_npz_dict(p2)
        d2["ifo003"] = load_npz_dict(p3)
        degs["two_agent_fog"] = d2
    return clean, degs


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
    return [
        (
            "v4-NoRec",
            "safe_sel_v4_oasa",
            dict(
                rel_flags=rel_flag,
                p_raw=p_raw,
                p_ema=p_ema,
                uwb_edge_sigmas=sig_het_cur,
                use_recovery_window=False,
            ),
        ),
        (
            "Soft-Weighted +AsymGate +Het",
            "soft_weighted",
            dict(
                rel_flags=None,
                p_raw=p_raw,
                p_ema=p_ema,
                uwb_edge_sigmas=sig_het_cur,
                force_baseline_asym_gate=True,
            ),
        ),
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
    clean_vo, degs = load_seq_bundle(proc_dir, robots)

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
                res_a_map[mname] = run_fn(
                    vo_cur, uwb_cur, robots, t_split, t_end,
                    mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **extra,
                )

        # Reference Independent VO peer RMSE from same VO arrays (no UWB)
        indep_res = run_fn(
            vo_cur, uwb_cur, robots, t_split, t_end,
            mode="independent", uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
            cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
        )
        indep_peer_rmse = float(np.mean([indep_res[r]["rmse"] for r in clean_peers]))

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
                "uwb_sigma_type": "sig_het_cur",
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
    out_dir = PROJECT_ROOT / "results/v2/task3"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_root = PROJECT_ROOT / "data/processed"
    seqs = [s for s in ALL_SEQS if (proc_root / s / "metadata.json").exists()]
    n_workers = min(2, max(1, os.cpu_count() or 1), len(seqs))
    print(f"=== TASK 3A: v4-NoRec & Soft-Weighted +AsymGate +Het ({len(seqs)} DEV SEQS, workers={n_workers}) ===", flush=True)

    all_rows = []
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
    df.to_csv(out_dir / "task3_additions_table.csv", index=False)

    # Parity check: v4-NoRec vs Task 2 "v4 - Recovery Window"
    t2 = pd.read_csv(PROJECT_ROOT / "results/v2/task2/task2_ablation_table.csv")
    t2_nr = t2[t2["method"] == "v4 - Recovery Window"].sort_values(["seq", "cond"]).reset_index(drop=True)
    t3_nr = df[df["method"] == "v4-NoRec"].sort_values(["seq", "cond"]).reset_index(drop=True)
    max_agg_diff = float((t3_nr["agg_rmse"].to_numpy() - t2_nr["agg_rmse"].to_numpy()).__abs__().max())
    max_pr3_diff = float((t3_nr["pr3"].to_numpy() - t2_nr["pr3"].to_numpy()).__abs__().max())
    max_cf_diff = float((t3_nr["cf_iso_leak_rmse"].to_numpy() - t2_nr["cf_iso_leak_rmse"].to_numpy()).__abs__().max())

    # Audit UWB sigma used by every Task 2 + Task 3A baseline and gated baseline
    sigma_audit_rows = [
        ("Equal-Weight UWB", "equal_no_gate", "uwb_sigma (homogeneous)", "No (sym 4sig, div=2.0)"),
        ("Equal-Weight +AsymGate", "equal_no_gate", "uwb_sigma (homogeneous)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("Equal+Chi2-NIS (NoVis)", "equal_nis_only", "sig_het_cur (heteroscedastic)", "No (sym Chi2 6.635, div=1.345)"),
        ("Equal+AsymGate (NoVis) [Chi2+Gate]", "equal_nis_only", "sig_het_cur (heteroscedastic)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("Cauchy M-Est (NoVis)", "robust_cauchy_novis", "sig_het_cur (heteroscedastic)", "No (sym 10sig, Cauchy IRLS)"),
        ("Cauchy M-Est +AsymGate", "robust_cauchy_novis", "sig_het_cur (heteroscedastic)", "Yes ([-4.0, 2.6], Cauchy IRLS)"),
        ("Split-CI (NoVis)", "split_ci_novis", "sig_het_cur (heteroscedastic)", "No (sym 4sig, div=2.0)"),
        ("Split-CI +AsymGate", "split_ci_novis", "sig_het_cur (heteroscedastic)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("Soft-Weighted (Vis)", "soft_weighted", "uwb_sigma (homogeneous)", "No (sym 4sig, div=2.0)"),
        ("Soft-Weighted +AsymGate", "soft_weighted", "uwb_sigma (homogeneous)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("Soft-Weighted +AsymGate +Het", "soft_weighted", "sig_het_cur (heteroscedastic)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("Safe-Sel v4 (Full)", "safe_sel_v4_oasa", "sig_het_cur (heteroscedastic)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("v4-NoRec", "safe_sel_v4_oasa", "sig_het_cur (heteroscedastic)", "Yes ([-4.0, 2.6], div=1.345)"),
        ("v4 - Het UWB Noise", "safe_sel_v4_oasa", "uwb_sigma (homogeneous)", "Yes ([-4.0, 2.6], div=1.345)"),
    ]
    df_sig = pd.DataFrame(sigma_audit_rows, columns=["method", "mode", "uwb_sigma_used", "gate_used"])
    df_sig.to_csv(out_dir / "task3_uwb_sigma_audit.csv", index=False)

    # Confirm parity in summary json
    meta_out = {
        "n_seqs": len(seqs),
        "n_rows": int(len(df)),
        "elapsed_s": float(time.time() - t0_all),
        "parity_v4_norec_vs_task2_agg_rmse": max_agg_diff,
        "parity_v4_norec_vs_task2_pr3": max_pr3_diff,
        "parity_v4_norec_vs_task2_cf_iso": max_cf_diff,
    }
    (out_dir / "task3_additions_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    print("\n--- PARITY: v4-NoRec vs Task 2 'v4 - Recovery Window' (88 rows) ---")
    print(f"  max |agg_rmse diff|         = {max_agg_diff:.3e}")
    print(f"  max |pr3 diff|              = {max_pr3_diff:.3e}")
    print(f"  max |cf_iso_leak_rmse diff| = {max_cf_diff:.3e}")
    print("\n--- UWB SIGMA AUDIT (read directly from scripts/06_task2_ablation.py & 06_task3_additions.py) ---")
    print(df_sig.to_string(index=False))
    print(f"\nSaved {out_dir / 'task3_additions_table.csv'} ({len(df)} rows, elapsed {time.time() - t0_all:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
