#!/usr/bin/env python3
"""Step 4: Multi-sequence, multi-degradation, zero-shot transfer & UWB NLOS benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.selective_fusion import run_selective_fusion
from src.reliability.model import (
    calibrate_uwb_het_model,
    calibrate_visual_model,
    compute_binary_calibration_metrics,
    compute_calibration_kinematics,
)
from src.vo.miluv_loader import load_uwb_ranges


def load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_seq_bundle(proc_dir: Path, robots: list[str]) -> tuple[dict, dict[str, dict]]:
    clean = {r: load_npz_dict(proc_dir / "clean" / f"{r}.npz") for r in robots}
    degs = {}
    deg_root = proc_dir / "degradations"
    for name in ["severe_fog", "mild_fog_lowlight", "motion_blur", "intermittent_fog"]:
        p = deg_root / name / "ifo003.npz"
        if p.exists():
            d = {r: clean[r] for r in robots}
            d["ifo003"] = load_npz_dict(p)
            degs[name] = d
    return clean, degs


def calibrate_uwb_body_sigma(uwb_cal: pd.DataFrame, clean_vo: dict) -> float:
    res = []
    for _, row in uwb_cal.iterrows():
        tu = float(row["timestamp"])
        r1, r2 = row["from_robot"], row["to_robot"]
        p1 = np.array([np.interp(tu, clean_vo[r1]["timestamps"], clean_vo[r1]["pos_gt"][:, c]) for c in range(3)])
        p2 = np.array([np.interp(tu, clean_vo[r2]["timestamps"], clean_vo[r2]["pos_gt"][:, c]) for c in range(3)])
        res.append(float(row["range"]) - float(np.linalg.norm(p1 - p2)))
    return float(np.sqrt(np.mean(np.square(res))))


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


def inject_uwb_nlos(uwb_hold: pd.DataFrame, frac: float = 0.10, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    df = uwb_hold.copy().reset_index(drop=True)
    n = len(df)
    n_out = int(round(frac * n))
    idx = rng.choice(n, size=n_out, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    df.loc[idx, "range"] = df.loc[idx, "range"].to_numpy(dtype=np.float64) + rng.uniform(1.5, 4.0, size=n_out)
    return df, mask


def gt_rel_flag_ifo003(deg_name: str, deg_d3: dict[str, np.ndarray], t_split: float, t_grid: np.ndarray) -> np.ndarray:
    """True if ifo003 frame is clean, False if degraded under the known injection schedule."""
    if deg_name == "clean":
        return np.ones(len(t_grid), dtype=bool)
    if deg_name == "intermittent_fog":
        t_src = deg_d3["timestamps"]
        after_idx = np.where(t_src > t_split)[0]
        src_clean = np.ones(len(t_src), dtype=bool)
        if len(after_idx) > 0:
            k_after = np.arange(len(after_idx))
            src_clean[after_idx] = ~((k_after % 200 >= 50) & (k_after % 200 < 150))
        idx = np.clip(np.searchsorted(t_src, t_grid, side="right") - 1, 0, len(t_src) - 1)
        return src_clean[idx]
    return np.zeros(len(t_grid), dtype=bool)


def run_eval_case(
    seq: str,
    calib_mode: str,
    cond_name: str,
    vo_data: dict,
    clean_ref_vo: dict,
    uwb_hold: pd.DataFrame,
    uwb_sig_het: np.ndarray,
    robots: list[str],
    t_split: float,
    t_end: float,
    uwb_sigma: float,
    base_vo_sigma: float,
    vis_model,
    kin: dict[str, float],
    deg_schedule_name: str,
    grid_hz: float = 10.0,
) -> tuple[list[dict], dict, dict]:
    t_grid = np.arange(t_split, t_end, 1.0 / grid_hz, dtype=np.float64)
    scores = {r: vis_model.score_on_grid(vo_data[r], t_grid) for r in robots}
    rel_prob = {r: scores[r]["p_ema"] for r in robots}
    rel_flag = {r: scores[r]["rel_flag"] for r in robots}

    y3_clean = gt_rel_flag_ifo003(deg_schedule_name, vo_data["ifo003"], t_split, t_grid)
    exact_flag = {
        "ifo001": np.ones(len(t_grid), dtype=bool),
        "ifo002": np.ones(len(t_grid), dtype=bool),
        "ifo003": y3_clean,
    }

    # Reliability classification metrics (on clean 1,2 + ifo003)
    y_all = np.concatenate([np.ones(len(t_grid)), np.ones(len(t_grid)), y3_clean.astype(float)])
    p_all = np.concatenate([scores["ifo001"]["p_ema"], scores["ifo002"]["p_ema"], scores["ifo003"]["p_ema"]])
    clean_flags = np.concatenate([rel_flag["ifo001"], rel_flag["ifo002"], rel_flag["ifo003"][y3_clean]])
    deg_flags = rel_flag["ifo003"][~y3_clean]
    fpr = float(np.mean(~clean_flags)) if len(clean_flags) > 0 else 0.0
    tpr = float(np.mean(~deg_flags)) if len(deg_flags) > 0 else np.nan
    ece = compute_binary_calibration_metrics(y_all, p_all)["ece"]
    auroc = float(roc_auc_score(y_all, p_all)) if len(np.unique(y_all)) > 1 else np.nan

    first_deg_idx = np.where(~y3_clean)[0]
    first_flag_idx = np.where(~rel_flag["ifo003"])[0]
    if len(first_deg_idx) > 0 and len(first_flag_idx) > 0:
        lag = float((first_flag_idx[0] - first_deg_idx[0]) / grid_hz)
    else:
        lag = np.nan

    cv_alpha = kin["vel_alpha_lag1"]
    cv_sig_a = kin["accel_axis_std"]
    cv_v0 = max(kin["speed_axis_rms"], 0.25)

    methods = [
        ("Independent VO", "independent", dict(rel_prob=None, rel_flags_override=None, uwb_edge_sigmas=None)),
        ("Equal-Weight UWB", "equal", dict(rel_prob=None, rel_flags_override=None, uwb_edge_sigmas=None)),
        ("Soft-Weighted (Vis)", "soft_weighted", dict(rel_prob=rel_prob, rel_flags_override=None, uwb_edge_sigmas=None)),
        ("Cal-Selective (RW)", "selective_rw", dict(rel_prob=rel_prob, rel_flags_override=rel_flag, uwb_edge_sigmas=None)),
        ("Cal-Selective (CV)", "selective_cv", dict(rel_prob=rel_prob, rel_flags_override=rel_flag, uwb_edge_sigmas=None)),
        ("Cal-Sel (CV+UWB-het)", "selective_cv", dict(rel_prob=rel_prob, rel_flags_override=rel_flag, uwb_edge_sigmas=uwb_sig_het)),
        ("Oracle-Sel (CV,exact)", "selective_cv", dict(rel_prob=None, rel_flags_override=exact_flag, uwb_edge_sigmas=None)),
    ]

    rows = []
    trajs = {}
    base_clean = {}
    for m_name, policy, extra in methods:
        res = run_selective_fusion(
            vo_data, uwb_hold, robots=robots, t_hold_start=t_split, t_hold_end=t_end,
            policy=policy, grid_hz=grid_hz, uwb_sigma=uwb_sigma, base_vo_sigma=base_vo_sigma,
            cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0, **extra,
        )
        r1 = float(res["ifo001"]["rmse"])
        r2 = float(res["ifo002"]["rmse"])
        r3 = float(res["ifo003"]["rmse"])
        agg = float(res["__aggregate__"]["rmse"])
        if policy == "independent":
            base_clean = {"ifo001": r1, "ifo002": r2}
            d1, d2 = 0.0, 0.0
        else:
            d1, d2 = r1 - base_clean["ifo001"], r2 - base_clean["ifo002"]
        rows.append({
            "sequence": seq,
            "calib_mode": calib_mode,
            "condition": cond_name,
            "method": m_name,
            "ifo001_rmse": r1,
            "ifo002_rmse": r2,
            "ifo003_rmse": r3,
            "agg_rmse": agg,
            "pr1": float(res["ifo001"]["path_length_ratio"]),
            "pr2": float(res["ifo002"]["path_length_ratio"]),
            "pr3": float(res["ifo003"]["path_length_ratio"]),
            "p99_step3": float(res["ifo003"]["p99_step"]),
            "d1_vs_indep": d1,
            "d2_vs_indep": d2,
            "neg_transfer": bool((d1 > 1e-3) or (d2 > 1e-3)) if policy != "independent" else False,
            "min_eig": float(res["__stats__"]["min_eig"]),
            "uwb_sym": int(res["__stats__"]["uwb_sym"]),
            "uwb_dir": int(res["__stats__"]["uwb_dir"]),
            "uwb_rej": int(res["__stats__"]["uwb_rej"]),
            "auroc": auroc,
            "ece": ece,
            "fpr": fpr,
            "tpr": tpr,
            "lag_s": lag,
        })
        if m_name in ("Independent VO", "Equal-Weight UWB", "Cal-Sel (CV+UWB-het)", "Oracle-Sel (CV,exact)"):
            trajs[m_name] = {
                "t": t_grid - t_split,
                "est3": res["ifo003"]["pos_est"],
                "gt3": res["ifo003"]["pos_gt"],
            }

    diag = {"auroc": auroc, "ece": ece, "fpr": fpr, "tpr": tpr, "lag_s": lag}
    return rows, diag, {"trajs": trajs, "scores3": scores["ifo003"], "y3_clean": y3_clean, "t": t_grid - t_split}


def main() -> int:
    proc_root = PROJECT_ROOT / "data" / "processed"
    seq_names = ["default_3_random_0", "default_3_random_0b", "cirObstacles_3_random_0"]
    seqs = [s for s in seq_names if (proc_root / s / "metadata.json").exists()]
    if not seqs:
        raise FileNotFoundError("No processed sequences found.")

    all_rows = []
    cal_models = {}
    plot_cache = {}
    print(f"Benchmarking {len(seqs)} MILUV sequences: {seqs}")

    for seq in seqs:
        pdir = proc_root / seq
        meta = json.loads((pdir / "metadata.json").read_text(encoding="utf-8"))
        s_path = Path(meta["seq_dir"])
        seq_dir = s_path if s_path.is_absolute() else (PROJECT_ROOT / s_path)
        robots = meta["robots"]
        t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])

        clean_vo, deg_map = load_seq_bundle(pdir, robots)
        uwb_cal = load_uwb_ranges(seq_dir, robots, inter_uav_only=True, t_min=t_start, t_max=t_split)
        uwb_hold = load_uwb_ranges(seq_dir, robots, inter_uav_only=True, t_min=t_split, t_max=t_end)
        uwb_nlos, nlos_mask = inject_uwb_nlos(uwb_hold, frac=0.10, seed=42)

        # Leak-free in-sequence calibration strictly on [t_start, t_split]
        uwb_sigma = calibrate_uwb_body_sigma(uwb_cal, clean_vo)
        base_vo_sigma = calibrate_vo_sigma(clean_vo, robots, t_start, t_split)
        vis_model = calibrate_visual_model(clean_vo, robots, t_start, t_split)  # frozen z=-4.5, tau=0.35, k=2
        uwb_het = calibrate_uwb_het_model(uwb_cal, clean_vo)
        kin = compute_calibration_kinematics(clean_vo, robots, t_start, t_split)
        cal_models[seq] = (uwb_sigma, base_vo_sigma, vis_model, uwb_het, kin)

        sig_het_hold = uwb_het.predict_sigma(uwb_hold)
        sig_het_nlos = uwb_het.predict_sigma(uwb_nlos)

        print(f"\n{'='*118}")
        print(f"SEQ: {seq} | cal=[{t_start:.1f},{t_split:.1f}]s | hold=[{t_split:.1f},{t_end:.1f}]s | uwb_msgs={len(uwb_hold):,} | uwb_sig={uwb_sigma:.3f}m | vo_sig={base_vo_sigma:.4f}m | alpha={kin['vel_alpha_lag1']:.3f}")
        print(f"{'='*118}")

        conditions = [
            ("clean", clean_vo, uwb_hold, sig_het_hold, "clean"),
            ("severe_fog", deg_map["severe_fog"], uwb_hold, sig_het_hold, "severe_fog"),
            ("mild_fog_lowlight", deg_map["mild_fog_lowlight"], uwb_hold, sig_het_hold, "mild_fog_lowlight"),
            ("motion_blur", deg_map["motion_blur"], uwb_hold, sig_het_hold, "motion_blur"),
            ("intermittent_fog", deg_map["intermittent_fog"], uwb_hold, sig_het_hold, "intermittent_fog"),
            ("clean+uwb_nlos10", clean_vo, uwb_nlos, sig_het_nlos, "clean"),
            ("severe_fog+uwb_nlos10", deg_map["severe_fog"], uwb_nlos, sig_het_nlos, "severe_fog"),
        ]

        # Build calibrated-mode evaluations
        print(f"{'Condition':<23} | {'Indep':>6} | {'Equal':>6} | {'Soft':>6} | {'CalCV':>6} | {'CalCV+H':>7} | {'Oracle':>6} | {'ifo3(E->H)':>13} | {'PR3(H)':>6} | {'FPR/TPR/Lag':>16}")
        print("-" * 118)
        for cond, vo_d, uwb_d, sig_h, sched in conditions:
            if cond not in ("clean", "clean+uwb_nlos10") and sched not in deg_map:
                continue
            rows, diag, pdata = run_eval_case(
                seq, "in_seq_cal", cond, vo_d, clean_vo, uwb_d, sig_h, robots,
                t_split, t_end, uwb_sigma, base_vo_sigma, vis_model, kin, sched,
            )
            all_rows.extend(rows)
            rmap = {r["method"]: r for r in rows}
            tpr_s = f"{diag['tpr']*100:5.1f}%" if np.isfinite(diag["tpr"]) else "   n/a"
            lag_s = f"{diag['lag_s']:3.1f}s" if np.isfinite(diag["lag_s"]) else " n/a"
            print(
                f"{cond:<23} | {rmap['Independent VO']['agg_rmse']:6.3f} | {rmap['Equal-Weight UWB']['agg_rmse']:6.3f} | "
                f"{rmap['Soft-Weighted (Vis)']['agg_rmse']:6.3f} | {rmap['Cal-Selective (CV)']['agg_rmse']:6.3f} | "
                f"{rmap['Cal-Sel (CV+UWB-het)']['agg_rmse']:7.3f} | {rmap['Oracle-Sel (CV,exact)']['agg_rmse']:6.3f} | "
                f"{rmap['Equal-Weight UWB']['ifo003_rmse']:5.2f}->{rmap['Cal-Sel (CV+UWB-het)']['ifo003_rmse']:5.2f} | "
                f"{rmap['Cal-Sel (CV+UWB-het)']['pr3']:6.2f} | {diag['fpr']*100:4.1f}%/{tpr_s}/{lag_s}"
            )
            if seq == "default_3_random_0" and cond == "intermittent_fog":
                plot_cache["intermittent"] = pdata
            if seq == "default_3_random_0" and cond == "severe_fog":
                plot_cache["severe"] = pdata

        # Zero-shot cross-sequence transfer: models trained ONLY on default_3_random_0!
        if seq != "default_3_random_0" and "default_3_random_0" in cal_models:
            z_uwb_sig, z_vo_sig, z_vis, z_het, z_kin = cal_models["default_3_random_0"]
            z_sig_hold = z_het.predict_sigma(uwb_hold)
            print(f"\n  [ZERO-SHOT TRANSFER from default_3_random_0 -> {seq} (NO recalibration)]")
            for cond, vo_d, sched in [
                ("clean", clean_vo, "clean"),
                ("severe_fog", deg_map["severe_fog"], "severe_fog"),
                ("mild_fog_lowlight", deg_map["mild_fog_lowlight"], "mild_fog_lowlight"),
                ("intermittent_fog", deg_map["intermittent_fog"], "intermittent_fog"),
            ]:
                z_rows, z_diag, _ = run_eval_case(
                    seq, "zeroshot_from_default0", cond, vo_d, clean_vo, uwb_hold, z_sig_hold,
                    robots, t_split, t_end, z_uwb_sig, z_vo_sig, z_vis, z_kin, sched,
                )
                all_rows.extend(z_rows)
                rmap = {r["method"]: r for r in z_rows}
                tpr_s = f"{z_diag['tpr']*100:5.1f}%" if np.isfinite(z_diag["tpr"]) else "n/a"
                print(
                    f"    {cond:<20} | Equal={rmap['Equal-Weight UWB']['agg_rmse']:.3f} | "
                    f"CalCV+H(ZS)={rmap['Cal-Sel (CV+UWB-het)']['agg_rmse']:.3f} | "
                    f"Oracle={rmap['Oracle-Sel (CV,exact)']['agg_rmse']:.3f} | "
                    f"FPR={z_diag['fpr']*100:.2f}%, TPR={tpr_s}"
                )

    # Save flat CSV & structured JSON
    df = pd.DataFrame(all_rows)
    out_csv = PROJECT_ROOT / "results/logs/04_multi_seq_table.csv"
    out_json = PROJECT_ROOT / "results/logs/04_multi_seq_metrics.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Overall summary across all in-seq asymmetric conditions
    in_seq = df[df["calib_mode"] == "in_seq_cal"].copy()
    asym_df = in_seq[in_seq["condition"].isin(["severe_fog", "mild_fog_lowlight", "motion_blur", "intermittent_fog", "severe_fog+uwb_nlos10"])]
    summary_stats = {}
    print(f"\n{'='*90}")
    print(f"AGGREGATE SUMMARY ACROSS {len(seqs)} SEQUENCES × ASYMMETRIC DEGRADATIONS (n={asym_df[asym_df['method']=='Independent VO'].shape[0]} runs)")
    print(f"{'='*90}")
    for m_name in ["Independent VO", "Equal-Weight UWB", "Soft-Weighted (Vis)", "Cal-Selective (RW)", "Cal-Selective (CV)", "Cal-Sel (CV+UWB-het)", "Oracle-Sel (CV,exact)"]:
        sub = asym_df[asym_df["method"] == m_name]
        neg_rate = float(np.mean(sub["neg_transfer"])) * 100.0
        rec = {
            "mean_agg_rmse": float(sub["agg_rmse"].mean()),
            "std_agg_rmse": float(sub["agg_rmse"].std()),
            "mean_ifo003_rmse": float(sub["ifo003_rmse"].mean()),
            "mean_pr3": float(sub["pr3"].mean()),
            "neg_transfer_rate_pct": neg_rate,
        }
        summary_stats[m_name] = rec
        print(
            f"  {m_name:<23} | mean Agg={rec['mean_agg_rmse']:.3f} ± {rec['std_agg_rmse']:.3f} m | "
            f"mean ifo003={rec['mean_ifo003_rmse']:.3f} m | mean PR3={rec['mean_pr3']:.2f} | NegTransfer={neg_rate:4.1f}%"
        )

    out_json.write_text(json.dumps({
        "sequences": seqs,
        "frozen_visual_params": {"z_crit": -4.5, "temp_z": 0.5, "tau_off": 0.35, "tau_on": 0.70, "confirm_k": 2},
        "asymmetric_summary": summary_stats,
        "num_rows": len(all_rows),
    }, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Publication-Quality Figures
    # ------------------------------------------------------------------
    fig_dir = PROJECT_ROOT / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Grouped Bar Chart of Mean Agg RMSE by Condition (across sequences)
    cond_order = ["clean", "severe_fog", "mild_fog_lowlight", "motion_blur", "intermittent_fog", "clean+uwb_nlos10", "severe_fog+uwb_nlos10"]
    cond_present = [c for c in cond_order if c in set(in_seq["condition"])]
    bar_methods = ["Independent VO", "Equal-Weight UWB", "Soft-Weighted (Vis)", "Cal-Sel (CV+UWB-het)", "Oracle-Sel (CV,exact)"]
    colors = ["#7f8c8d", "#c0392b", "#f39c12", "#1f77b4", "#27ae60"]

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    x = np.arange(len(cond_present))
    w = 0.16
    for mi, (mn, col) in enumerate(zip(bar_methods, colors)):
        vals = [in_seq[(in_seq["condition"] == c) & (in_seq["method"] == mn)]["agg_rmse"].mean() for c in cond_present]
        ax.bar(x + (mi - 2) * w, vals, width=w, label=mn, color=col, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in cond_present], fontsize=9)
    ax.set_ylabel("Mean Aggregate RMSE (m)")
    ax.set_title(f"Multi-UAV Cooperative Localization Across {len(seqs)} MILUV Sequences & Degradation Modes")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=3, frameon=True, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_summary_rmse.png", dpi=180)
    plt.close(fig)

    # Figure 2: Intermittent Fog Recovery & Reliability Probability Timeline (default_3_random_0)
    if "intermittent" in plot_cache:
        pdata = plot_cache["intermittent"]
        t = pdata["t"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        gt3 = pdata["trajs"]["Independent VO"]["gt3"]
        for mn, col, ls in [
            ("Independent VO", "#7f8c8d", "--"),
            ("Equal-Weight UWB", "#c0392b", "-"),
            ("Cal-Sel (CV+UWB-het)", "#1f77b4", "-"),
            ("Oracle-Sel (CV,exact)", "#27ae60", ":"),
        ]:
            err = np.linalg.norm(pdata["trajs"][mn]["est3"] - gt3, axis=1)
            ax1.plot(t, err, label=mn, color=col, linestyle=ls, linewidth=1.7)
        y_deg = ~pdata["y3_clean"]
        ax1.fill_between(t, 0, ax1.get_ylim()[1], where=y_deg, color="#e74c3c", alpha=0.10, label="Degraded interval")
        ax1.set_ylabel("ifo003 Position Error (m)")
        ax1.set_title("Intermittent Fog+Low-Light Recovery Timeline (default_3_random_0)")
        ax1.grid(linestyle="--", alpha=0.4)
        ax1.legend(ncol=3, fontsize=8.5, loc="upper left")

        ax2.plot(t, pdata["scores3"]["p_ema"], color="#1f77b4", label="p_ema (calibrated)", linewidth=1.5)
        ax2.axhline(0.35, color="#c0392b", linestyle="--", linewidth=1.0, label="tau_off=0.35")
        ax2.axhline(0.70, color="#27ae60", linestyle="--", linewidth=1.0, label="tau_on=0.70")
        ax2.fill_between(t, 0, 1, where=y_deg, color="#e74c3c", alpha=0.10)
        ax2.set_ylabel("Reliability P")
        ax2.set_xlabel("Holdout Time (s)")
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(linestyle="--", alpha=0.4)
        ax2.legend(ncol=3, fontsize=8.5, loc="lower left")
        fig.tight_layout()
        fig.savefig(fig_dir / "04_ifo003_intermittent_recovery.png", dpi=180)
        plt.close(fig)

    print(f"\nSaved: {out_csv}, {out_json}, and figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
