#!/usr/bin/env python3
"""W6 Extras (Descriptive Only, No p-Values):
1. Fair published cooperative-localization baselines on MILUV pilot (default_3_random_0):
   - Every baseline uses the SAME heteroscedastic UWB noise model (sig_het_cur).
   - Every baseline is evaluated BOTH without and with the SAME asymmetric gate ([-4.0, 2.6]sigma, Huber 1.345).
   - Simplifications vs. original papers are documented explicitly.
2. >3 UAV scalability simulation (N in {3, 6, 10, 15}, 5 seeds, real VisualReliabilityModel detector,
   mean +/- SD across all 4 methods at every N, clearly labelled SIMULATION).

Saves all outputs to results/v3/w6/.
"""

from __future__ import annotations

import importlib.util
import json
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


def run_luft2018_decentralized_ekf(
    vo_data: dict[str, dict[str, np.ndarray]],
    uwb_df: pd.DataFrame,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    uwb_sigma: float,
    uwb_edge_sigmas: np.ndarray | None,
    base_vo_sigma: float,
    cv_init_vel_std: float,
    use_asym_gate: bool = False,
) -> dict[str, float]:
    """Adapted decentralized EKF inspired by Luft et al. (IJRR 2018).

    Simplifications vs. original paper:
      - Adapted from full SE(3) pose + landmark/odometry factorization to 3D position + CV state.
      - Tracks only pairwise 6x6 cross-covariances between communicating pairs with a 0.99/step
        decay factor rather than full exact recursive factorized cross-covariance updates.
    Uses the shared heteroscedastic UWB noise (uwb_edge_sigmas) and optionally the shared
    asymmetric gate ([-4.0, 2.6]sigma, Huber divisor 1.345).
    """
    n_rob = len(robots)
    r_idx = {r: i for i, r in enumerate(robots)}
    dt = 0.1
    t_grid = np.arange(t_hold_start, t_hold_end, dt, dtype=np.float64)
    n_steps = len(t_grid)

    vo_est = {r: np.column_stack([np.interp(t_grid, vo_data[r]["timestamps"], vo_data[r]["pos_est"][:, c]) for c in range(3)]) for r in robots}
    vo_gt = {r: np.column_stack([np.interp(t_grid, vo_data[r]["timestamps"], vo_data[r]["pos_gt"][:, c]) for c in range(3)]) for r in robots}

    x_list = [np.concatenate([vo_est[r][0], np.zeros(3)]) for r in robots]
    p_list = [np.diag([0.05**2]*3 + [cv_init_vel_std**2]*3) for _ in range(n_rob)]
    cross: dict[tuple[int, int], np.ndarray] = {}

    uwb_t = uwb_df["timestamp"].to_numpy(dtype=np.float64)
    steps = np.clip(np.round((uwb_t - t_hold_start) / dt).astype(int), 0, n_steps - 1)
    by_step: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n_steps)]
    for idx_row, (ks, (_, row)) in enumerate(zip(steps, uwb_df.iterrows())):
        sig_m = float(uwb_edge_sigmas[idx_row]) if uwb_edge_sigmas is not None else float(uwb_sigma)
        sig_m = max(sig_m, 0.05)
        by_step[ks].append((r_idx[row["from_robot"]], r_idx[row["to_robot"]], float(row["range"]), sig_m))

    est_hist = np.zeros((n_steps, n_rob, 3))
    for i in range(n_rob):
        est_hist[0, i] = x_list[i][:3]

    q_pos = (base_vo_sigma**2) * np.eye(3)
    q_vel = (0.05**2) * np.eye(3)

    for k in range(1, n_steps):
        for i, r in enumerate(robots):
            dvo = vo_est[r][k] - vo_est[r][k - 1]
            x_list[i][:3] += dvo
            v_meas = np.clip(dvo / dt, -2.5, 2.5)
            x_list[i][3:] = 0.65 * x_list[i][3:] + 0.35 * v_meas
            p_list[i][:3, :3] += q_pos
            p_list[i][3:, 3:] = 0.65 * p_list[i][3:, 3:] + q_vel
            for pair in list(cross.keys()):
                if i in pair:
                    cross[pair] *= 0.99

        for i, j, z, sig_r in by_step[k]:
            if z <= 0.05 or z >= 50.0:
                continue
            diff = x_list[i][:3] - x_list[j][:3]
            d_hat = float(np.linalg.norm(diff))
            if d_hat < 0.05:
                continue
            u = diff / d_hat
            innov = z - d_hat

            p_ij = cross.get((i, j), cross.get((j, i), np.zeros((6, 6))).T)
            p_2 = np.block([[p_list[i], p_ij], [p_ij.T, p_list[j]]])
            h_2 = np.zeros((1, 12))
            h_2[0, :3] = u
            h_2[0, 6:9] = -u
            s_val = float((h_2 @ p_2 @ h_2.T)[0, 0] + sig_r**2)
            nis_signed = innov / np.sqrt(max(s_val, 1e-12))

            if use_asym_gate:
                if nis_signed < -4.0 or nis_signed > 2.6:
                    continue
                w_infl = max(1.0, abs(nis_signed) / 1.345)
            else:
                if abs(nis_signed) > 4.0:
                    continue
                w_infl = 1.0

            r_eff = w_infl * (sig_r**2)
            s_eff = float((h_2 @ p_2 @ h_2.T)[0, 0] + r_eff)
            k_2 = (p_2 @ h_2.T) / max(s_eff, 1e-12)
            dx = k_2[:, 0] * innov
            x_list[i] += dx[:6]
            x_list[j] += dx[6:]
            i_kh = np.eye(12) - k_2 @ h_2
            p_2_post = i_kh @ p_2 @ i_kh.T + (k_2 @ k_2.T) * r_eff
            p_2_post = 0.5 * (p_2_post + p_2_post.T)
            p_list[i] = p_2_post[:6, :6]
            p_list[j] = p_2_post[6:, 6:]
            if i < j:
                cross[(i, j)] = p_2_post[:6, 6:]
            else:
                cross[(j, i)] = p_2_post[6:, :6]

        for i in range(n_rob):
            est_hist[k, i] = x_list[i][:3]

    sq_all = [np.sum((est_hist[:, i] - vo_gt[r]) ** 2, axis=1) for i, r in enumerate(robots)]
    clean_peer = float(np.mean([np.sqrt(np.mean(sq_all[0])), np.sqrt(np.mean(sq_all[1]))]))
    return {
        "agg_rmse": float(np.sqrt(np.mean(np.concatenate(sq_all)))),
        "clean_peer_rmse": clean_peer,
        "ifo003_rmse": float(np.sqrt(np.mean(sq_all[2]))),
    }


def run_miluv_published_baselines(out_dir: Path) -> pd.DataFrame:
    """Fair comparison on default_3_random_0: all methods share sig_het_cur, tested with and without asym gate."""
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

    uwb_all = load_uwb_ranges(seq_dir, robots, inter_uav_only=True, t_min=t_start, t_max=t_end)
    uwb_cal = uwb_all[uwb_all["timestamp"] <= t_split].copy().reset_index(drop=True)
    uwb_hold = uwb_all[uwb_all["timestamp"] > t_split].copy().reset_index(drop=True)

    uwb_sigma = t3_mod.calibrate_uwb_body_sigma(uwb_cal, clean_vo)
    vo_sigma = t3_mod.calibrate_vo_sigma(clean_vo, robots, t_start, t_split)
    vis_model = calibrate_visual_model(clean_vo, robots, t_start, t_split)
    het_model = calibrate_uwb_het_model(uwb_cal, clean_vo)
    kin = compute_calibration_kinematics(clean_vo, robots, t_start, t_split, source_key="pos_gt")
    cv_alpha, cv_sig_a, cv_v0 = kin["vel_alpha_lag1"], kin["accel_axis_std"], max(kin["speed_axis_rms"], 0.25)

    t_grid = np.arange(t_split, t_end, 0.1, dtype=np.float64)
    rows = []
    for cond in t5_mod.ASYM_CONDS:
        vo_c = degs["severe_fog"] if cond.startswith("severe_fog") else degs[cond]
        uwb_c = uwb_hold
        if cond == "severe_fog+uwb_nlos10":
            uwb_c = t3_mod.inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
        elif cond == "severe_fog+uwb_nlos_burst":
            uwb_c = t3_mod.inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=99)
        s_het = het_model.predict_sigma(uwb_c)
        sc = {r: vis_model.score_on_grid(vo_c[r], t_grid) for r in robots}
        rf = {r: sc[r]["rel_flag"] for r in robots}
        pr = {r: sc[r]["p_raw"] for r in robots}
        pe = {r: sc[r]["p_ema"] for r in robots}

        specs = [
            ("Independent VO", "None", dict(mode="independent")),
            ("Roumeliotis & Bekey (2002) Joint EKF", "Sym 4s", dict(mode="equal", force_baseline_asym_gate=False)),
            ("Roumeliotis & Bekey (2002) +AsymGate", "Asym [-4,2.6]", dict(mode="equal_nis_only", force_baseline_asym_gate=True)),
            ("Julier & Uhlmann (2001) Split-CI", "Sym 4s", dict(mode="split_ci", force_baseline_asym_gate=False)),
            ("Julier & Uhlmann (2001) Split-CI +AsymGate", "Asym [-4,2.6]", dict(mode="split_ci", force_baseline_asym_gate=True)),
            ("Agamennoni (2012) / Welsch Cauchy M-Est", "Sym 10s", dict(mode="cauchy", force_baseline_asym_gate=False)),
            ("Agamennoni (2012) / Welsch Cauchy +AsymGate", "Asym [-4,2.6]", dict(mode="cauchy", force_baseline_asym_gate=True)),
            ("Soft-Weighted (Het, Sym 4s)", "Sym 4s", dict(mode="soft_weighted", rel_flags=rf, p_raw=pr, p_ema=pe, force_baseline_asym_gate=False)),
            ("Soft-Weighted +AsymGate +Het", "Asym [-4,2.6]", dict(mode="soft_weighted", rel_flags=rf, p_raw=pr, p_ema=pe, force_baseline_asym_gate=True)),
            ("OASA-EKF (v4-NoRec)", "Asym [-4,2.6]", dict(mode="safe_sel_v4_oasa", rel_flags=rf, p_raw=pr, p_ema=pe, use_recovery_window=False, asym_gate_mode="asym")),
        ]
        for label, gate_lbl, kw in specs:
            res = run_fn(
                vo_c, uwb_c, robots, t_split, t_end,
                uwb_sigma=uwb_sigma, uwb_edge_sigmas=s_het,
                base_vo_sigma=vo_sigma, cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                **kw,
            )
            rows.append({
                "cond": cond, "method": label, "gate": gate_lbl,
                "agg_rmse": float(res["__aggregate__"]["rmse"]),
                "clean_peer_rmse": float(np.mean([res["ifo001"]["rmse"], res["ifo002"]["rmse"]])),
                "ifo003_rmse": float(res["ifo003"]["rmse"]),
            })

        for gate_lbl, ug in [("Sym 4s", False), ("Asym [-4,2.6]", True)]:
            luft = run_luft2018_decentralized_ekf(
                vo_c, uwb_c, robots, t_split, t_end, uwb_sigma, s_het, vo_sigma, cv_v0, use_asym_gate=ug
            )
            rows.append({
                "cond": cond,
                "method": f"Luft et al. (2018) Decentr. EKF ({gate_lbl})",
                "gate": gate_lbl,
                **luft,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "miluv_published_baselines_pilot.csv", index=False)
    return df


def run_scalability_simulation(out_dir: Path) -> pd.DataFrame:
    """SIMULATION ONLY: N in {3, 6, 10, 15} UAVs, 5 seeds, REAL VisualReliabilityModel detector."""
    ab_mod = _load_mod("q1_fusion_ablation", "scripts/06_q1_fusion_ablation.py")
    run_fn = ab_mod.run_q1_fusion_ablation

    t_all = np.arange(0.0, 75.0, 0.1, dtype=np.float64)
    t_split = 15.0  # [0, 15) clean calibration; [15, 75) holdout
    n_all = len(t_all)
    n_hold = int(np.sum(t_all >= t_split))
    sim_rows = []

    for seed in range(2027, 2032):
        rng = np.random.default_rng(seed)
        for n_uav in [3, 6, 10, 15]:
            robots = [f"uav{i+1:02d}" for i in range(n_uav)]
            n_deg = max(1, n_uav // 3)
            deg_set = set(robots[-n_deg:])

            vo_data = {}
            gt_pos = {}
            for i, r in enumerate(robots):
                phase = 2.0 * np.pi * i / n_uav
                rad = 3.0 + 0.5 * (i % 3)
                gt = np.column_stack([
                    rad * np.cos(0.25 * t_all + phase),
                    rad * np.sin(0.25 * t_all + phase),
                    1.5 + 0.4 * np.sin(0.4 * t_all + phase),
                ])
                gt_pos[r] = gt

                step_noise = rng.normal(0.0, 0.015, size=(n_all, 3))
                inl_cnt = np.clip(rng.normal(200, 20, size=n_all), 60, 400).astype(np.int32)
                inl_rat = np.clip(rng.normal(0.84, 0.04, size=n_all), 0.55, 0.98).astype(np.float32)
                v_tx = np.ones(n_all, dtype=np.int32)

                if r in deg_set:
                    fm = t_all >= (t_split + 2.0)  # fault onset 2s into holdout
                    nf = int(np.sum(fm))
                    step_noise[fm] += rng.normal(0.03, 0.025, size=(nf, 3))
                    inl_cnt[fm] = np.clip(rng.normal(14, 5, size=nf), 0, 35).astype(np.int32)
                    inl_rat[fm] = np.clip(rng.normal(0.12, 0.05, size=nf), 0.0, 0.35).astype(np.float32)
                    v_tx[fm] = (rng.random(nf) > 0.35).astype(np.int32)

                est = gt[0] + np.cumsum(np.vstack([np.zeros((1, 3)), np.diff(gt, axis=0) + step_noise[1:]]), axis=0)
                vo_data[r] = {
                    "timestamps": t_all, "pos_est": est, "pos_gt": gt,
                    "inlier_count": inl_cnt, "inlier_ratio": inl_rat, "valid_transition": v_tx,
                }

            # Calibrate REAL VisualReliabilityModel on clean [0, 15) s window (zero holdout access)
            vis_model = calibrate_visual_model(vo_data, robots, 0.0, t_split)
            t_hold_grid = t_all[t_all >= t_split]
            sc = {r: vis_model.score_on_grid(vo_data[r], t_hold_grid) for r in robots}
            rel_flags = {r: sc[r]["rel_flag"] for r in robots}
            p_raw = {r: sc[r]["p_raw"] for r in robots}
            p_ema = {r: sc[r]["p_ema"] for r in robots}

            uwb_rows = []
            hold_idx = np.where(t_all >= t_split)[0]
            for k in hold_idx[1:]:
                tk = float(t_all[k])
                n_edges = min(n_uav * (n_uav - 1) // 2, 3 * n_uav // 2)
                for _ in range(n_edges):
                    a, b = rng.choice(n_uav, size=2, replace=False)
                    ra, rb = robots[a], robots[b]
                    d_true = float(np.linalg.norm(gt_pos[ra][k] - gt_pos[rb][k]))
                    bias = float(rng.uniform(1.5, 3.5)) if rng.random() < 0.10 else 0.0
                    uwb_rows.append({"timestamp": tk, "from_robot": ra, "to_robot": rb, "range": d_true + rng.normal(0.0, 0.25) + bias})
            uwb_df = pd.DataFrame(uwb_rows)
            clean_robots = [r for r in robots if r not in deg_set]

            for m_label, kw in [
                ("Independent VO", dict(mode="independent")),
                ("Equal-Weight EKF", dict(mode="equal_nis_only", force_baseline_asym_gate=False)),
                ("Soft-Weighted +AsymGate", dict(mode="soft_weighted", rel_flags=rel_flags, p_raw=p_raw, p_ema=p_ema, force_baseline_asym_gate=True)),
                ("OASA-EKF (v4-NoRec)", dict(mode="safe_sel_v4_oasa", rel_flags=rel_flags, p_raw=p_raw, p_ema=p_ema, use_recovery_window=False, asym_gate_mode="asym")),
            ]:
                t0 = time.perf_counter()
                res = run_fn(
                    vo_data, uwb_df, robots, t_split, 75.0,
                    uwb_sigma=0.25, base_vo_sigma=0.02,
                    cv_alpha=0.92, cv_sigma_a=0.35, cv_init_vel_std=0.40,
                    **kw,
                )
                ms_step = (time.perf_counter() - t0) * 1000.0 / n_hold
                sim_rows.append({
                    "seed": seed, "n_uav": n_uav, "n_degraded": n_deg, "method": m_label,
                    "agg_rmse": float(res["__aggregate__"]["rmse"]),
                    "clean_peer_rmse": float(np.mean([res[r]["rmse"] for r in clean_robots])),
                    "deg_rmse": float(np.mean([res[r]["rmse"] for r in deg_set])),
                    "ms_per_step": ms_step,
                })

    df_sim = pd.DataFrame(sim_rows)
    df_sim.to_csv(out_dir / "sim_scalability_gt3_uavs.csv", index=False)
    return df_sim


def main() -> int:
    out_dir = PROJECT_ROOT / "results" / "v3" / "w6"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_base = run_miluv_published_baselines(out_dir)
    print("=== W6.1: Fair Baselines (Shared sig_het_cur, With & Without AsymGate) ===")
    print(df_base.groupby(["method", "gate"], as_index=False)[["agg_rmse", "clean_peer_rmse", "ifo003_rmse"]].mean().sort_values("agg_rmse").to_string(index=False))

    df_sim = run_scalability_simulation(out_dir)
    print("\n=== W6.2: Simulation Scalability (5 seeds, real detector, mean +/- SD) ===")
    agg = df_sim.groupby(["n_uav", "method"], as_index=False)[["agg_rmse", "clean_peer_rmse", "deg_rmse", "ms_per_step"]].agg(["mean", "std"])
    print(agg.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
