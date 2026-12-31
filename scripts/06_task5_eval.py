#!/usr/bin/env python3
"""Task 5 Confirmatory Evaluation on the 8 preregistered unseen MILUV 3-UAV sequences.

Strictly follows results/v2/PREREGISTRATION.md (tag: prereg-task5-v1, commit 88b835a).
Reuses frozen scripts/06_q1_fusion_ablation.py, scripts/06_task3_additions.py helpers,
and scripts/06_task3_stats.py statistical routines verbatim. Writes exclusively to
results/v2/task5/ and mirrors to Google Drive when mounted.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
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

UNSEEN_SEQS = [
    "cir_3_random3_1",
    "cir_3_random3_2",
    "default_3_random2_0",
    "default_3_random3_0b",
    "default_3_random3_1",
    "default_3_random3_2",
    "default_3_zigzag_1",
    "default_3_zigzag_2",
]
DEV_SEQS = {
    "cirObstacles_3_random_0",
    "cir_3_random3_0",
    "default_3_movingTriangle_0b",
    "default_3_random_0",
    "default_3_random_0b",
    "default_3_zigzag_0",
    "noAprilTags_3_random3_2b",
    "oneTagPerRobot_3_random_0",
}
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
PERSISTENT_CONDS = [c for c in ASYM_CONDS if c not in ("intermittent_fog", "camera_blackout")]
ALL_CONDS = ["clean", "clean+uwb_nlos10"] + ASYM_CONDS

METHOD_META = [
    ("v4-NoRec", "primary_v4_norec"),
    ("Safe-Sel v4 (Full)", "comparator_v4_full"),
    ("Soft-Weighted +AsymGate +Het", "comparator_soft_gated_het"),
    ("Equal+AsymGate (NoVis)", "comparator_chi2_gated_novis"),
    ("Independent VO", "comparator_independent"),
]
METHOD_ORDER = [m for m, _ in METHOD_META]
METHOD_GROUP = dict(METHOD_META)


def _load_mod(name: str, rel_path: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_state() -> str:
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    tag_commit = subprocess.check_output(["git", "rev-parse", "--short", "prereg-task5-v1^{commit}"], cwd=PROJECT_ROOT, text=True).strip()
    diff_tracked = subprocess.check_output(["git", "diff", "--name-only"], cwd=PROJECT_ROOT, text=True).strip()
    if diff_tracked:
        raise RuntimeError(f"Tracked files modified since preregistration:\n{diff_tracked}")

    prereg = (PROJECT_ROOT / "results/v2/PREREGISTRATION.md").read_text(encoding="utf-8")
    sec7 = prereg.split("## 7.")[1]
    checked = 0
    for line in sec7.splitlines():
        if line.startswith("| `") and "` |" in line:
            parts = [x.strip().strip("`") for x in line.strip("|").split("|")]
            if len(parts) == 2 and len(parts[1]) == 64:
                rel, exp = parts
                act = sha256_file(PROJECT_ROOT / rel)
                if act != exp:
                    raise RuntimeError(f"Frozen SHA-256 mismatch: {rel}")
                checked += 1
    if checked != 8:
        raise RuntimeError(f"Expected 8 locked hashes, checked {checked}")
    assert len(set(UNSEEN_SEQS) & DEV_SEQS) == 0, "Cohort overlap detected!"
    print(f"[LOCK CHECK OK] HEAD={head} (tag prereg-task5-v1={tag_commit}) | {checked}/8 SHA-256 match | tracked diff clean", flush=True)
    return head


def build_task5_specs(sig_het_cur, rel_flag, p_raw, p_ema):
    """Exact method definitions from PREREGISTRATION.md Section 2 / task2_ablation.py / task3_additions.py."""
    v4_base = dict(rel_flags=rel_flag, p_raw=p_raw, p_ema=p_ema, uwb_edge_sigmas=sig_het_cur)
    return [
        ("v4-NoRec", "safe_sel_v4_oasa", dict(**v4_base, use_recovery_window=False)),
        ("Safe-Sel v4 (Full)", "safe_sel_v4_oasa", dict(**v4_base)),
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
        (
            "Equal+AsymGate (NoVis)",
            "equal_nis_only",
            dict(
                rel_flags=None,
                p_raw=None,
                p_ema=None,
                uwb_edge_sigmas=sig_het_cur,
                force_baseline_asym_gate=True,
            ),
        ),
        (
            "Independent VO",
            "independent",
            dict(rel_flags=None, p_raw=None, p_ema=None, uwb_edge_sigmas=None),
        ),
    ]


def _extract_bootstrap_ci(st_mod, d: np.ndarray, b_iter: int = 10000, seed: int = 7) -> tuple[float, float]:
    res = st_mod.bootstrap_seq_ci(d, b_iter=b_iter, seed=seed)
    # Cross-check percentile CI independently with identical RNG/seed
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(b_iter, len(d)))
    b_means = d[idx].mean(axis=1)
    lo_ref, hi_ref = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
    lo_mod = res.get("ci_low", res.get("ci_lo", res.get("lo", res.get("ci95_lo", res.get("low")))))
    hi_mod = res.get("ci_high", res.get("ci_hi", res.get("hi", res.get("ci95_hi", res.get("high")))))
    if lo_mod is not None and hi_mod is not None:
        if abs(float(lo_mod) - lo_ref) > 1e-12 or abs(float(hi_mod) - hi_ref) > 1e-12:
            raise RuntimeError(f"Bootstrap CI mismatch: mod=({lo_mod},{hi_mod}) vs ref=({lo_ref},{hi_ref})")
        return float(lo_mod), float(hi_mod)
    return lo_ref, hi_ref


def run_one_sequence(seq: str, run_fn, t3_mod) -> tuple[float, dict, list[dict]]:
    t0 = time.time()
    proc_dir = PROJECT_ROOT / "data/processed" / seq
    meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["seq_dir"] == f"data/raw/{seq}", f"Unexpected seq_dir in {seq}: {meta['seq_dir']}"
    robots = meta["robots"]
    assert robots == ["ifo001", "ifo002", "ifo003"], f"Unexpected robots: {robots}"
    t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])
    seq_dir = PROJECT_ROOT / meta["seq_dir"]
    clean_vo, degs = t3_mod.load_seq_bundle(proc_dir, robots)

    uwb_all = load_uwb_ranges(seq_dir, robots, t_min=t_start, t_max=t_end)
    uwb_cal = uwb_all[uwb_all["timestamp"] <= t_split].copy().reset_index(drop=True)
    uwb_hold = uwb_all[uwb_all["timestamp"] > t_split].copy().reset_index(drop=True)

    uwb_sigma = t3_mod.calibrate_uwb_body_sigma(uwb_cal, clean_vo)
    vo_sigma = t3_mod.calibrate_vo_sigma(clean_vo, robots, t_start, t_split)
    vis_model = calibrate_visual_model(clean_vo, robots, t_start, t_split)
    uwb_het = calibrate_uwb_het_model(uwb_cal, clean_vo)
    kin_gt = compute_calibration_kinematics(clean_vo, robots, t_start, t_split, source_key="pos_gt")
    cv_alpha = kin_gt["vel_alpha_lag1"]
    cv_sig_a = kin_gt["accel_axis_std"]
    cv_v0 = max(kin_gt["speed_axis_rms"], 0.25)

    # Record descriptive per-sequence calibration diagnostics
    cal_info = {
        "seq": seq,
        "dur_s": round(t_end - t_start, 2),
        "n_uwb_cal": int(len(uwb_cal)),
        "n_uwb_hold": int(len(uwb_hold)),
        "uwb_sigma": round(float(uwb_sigma), 4),
        "vo_sigma": round(float(vo_sigma), 5),
        "uwb_var_geom": round(float(uwb_het.var_geom), 5),
        "uwb_var_rf_mean": round(float(uwb_het.var_rf_mean), 5),
        "uwb_het_coef_std": round(float(uwb_het.coef[0]), 5),
        "uwb_het_coef_negfpp": round(float(uwb_het.coef[1]), 5),
        "cv_alpha": round(float(cv_alpha), 4),
        "cv_sig_a": round(float(cv_sig_a), 4),
        "cv_v0": round(float(cv_v0), 4),
    }
    for r in robots:
        hm = clean_vo[r]["is_holdout"].astype(bool)
        pe = clean_vo[r]["pos_est"][hm]
        pg = clean_vo[r]["pos_gt"][hm]
        cal_info[f"clean_vo_hold_rmse_{r}"] = round(float(np.sqrt(np.mean(np.sum((pe - pg) ** 2, axis=1)))), 4)

    uwb_sig_het = uwb_het.predict_sigma(uwb_hold)
    uwb_nlos10 = t3_mod.inject_uwb_nlos_iid(uwb_hold, frac=0.10, seed=42)
    uwb_nlos_burst = t3_mod.inject_uwb_nlos_burst(uwb_hold, t_split, t_end, target_robot="ifo003", burst_s=5.0, seed=99)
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
        for mname, mode_key, extra in build_task5_specs(s_het, cl_rf, cl_pr, cl_pe):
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
        vo12 = t3_mod._slice_sub(clean_vo, r12)
        drop2_cache[ukey] = {}
        for mname, mode_key, extra in build_task5_specs(
            s12, t3_mod._slice_sub(cl_rf, r12), t3_mod._slice_sub(cl_pr, r12), t3_mod._slice_sub(cl_pe, r12)
        ):
            drop2_cache[ukey][mname] = run_fn(
                vo12, u12, r12, t_split, t_end,
                mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                **extra,
            )

    r1 = ["ifo001"]
    u1 = uwb_hold.iloc[0:0].copy().reset_index(drop=True)
    s1 = np.zeros(0, dtype=np.float64)
    vo1 = t3_mod._slice_sub(clean_vo, r1)
    drop1_cache: dict[str, dict] = {}
    for mname, mode_key, extra in build_task5_specs(
        s1, t3_mod._slice_sub(cl_rf, r1), t3_mod._slice_sub(cl_pr, r1), t3_mod._slice_sub(cl_pe, r1)
    ):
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
            for mname, mode_key, extra in build_task5_specs(sig_het_cur, rf, pr, pe):
                res_a_map[mname] = run_fn(
                    vo_cur, uwb_cur, robots, t_split, t_end,
                    mode=mode_key, uwb_sigma=uwb_sigma, base_vo_sigma=vo_sigma,
                    cv_alpha=cv_alpha, cv_sigma_a=cv_sig_a, cv_init_vel_std=cv_v0,
                    **extra,
                )

        indep_res = res_a_map["Independent VO"]
        indep_peer_rmse = float(np.mean([indep_res[r]["rmse"] for r in clean_peers]))

        for mname in METHOD_ORDER:
            out_a = res_a_map[mname]
            out_b = cf_cache[ukey][mname]
            out_drop = drop1_cache[mname] if cond_name == "two_agent_fog" else drop2_cache[ukey][mname]
            cf_rmse, cf_max = t3_mod._peer_diff_metrics(out_a, out_b, clean_peers)
            drop_rmse, drop_max = t3_mod._peer_diff_metrics(out_a, out_drop, clean_peers)
            peer_rmse_deg = float(np.mean([out_a[r]["rmse"] for r in clean_peers]))
            peer_rmse_cln = float(np.mean([out_b[r]["rmse"] for r in clean_peers]))
            pr3 = float(out_a["ifo003"]["path_length_ratio"])
            st = out_a["__stats__"]
            rows.append({
                "seq": seq,
                "cond": cond_name,
                "is_asym": cond_name in ASYM_CONDS,
                "is_persistent": cond_name in PERSISTENT_CONDS,
                "method": mname,
                "group": METHOD_GROUP[mname],
                "agg_rmse": float(out_a["__aggregate__"]["rmse"]),
                "ifo001_rmse": float(out_a["ifo001"]["rmse"]),
                "ifo002_rmse": float(out_a["ifo002"]["rmse"]),
                "ifo003_rmse": float(out_a["ifo003"]["rmse"]),
                "clean_peer_rmse": peer_rmse_deg,
                "clean_peer_delta": peer_rmse_deg - indep_peer_rmse,
                "cf_peer_rmse_delta": peer_rmse_deg - peer_rmse_cln,
                "cf_iso_leak_rmse": float(cf_rmse),
                "cf_iso_leak_max": float(cf_max),
                "drop_deg_leak_rmse": float(drop_rmse),
                "drop_deg_leak_max": float(drop_max),
                "pr3": pr3,
                "abs_pr3_err": abs(pr3 - 1.0),
                "p99_step3": float(out_a["ifo003"]["p99_step"]),
                "anees_peer": float(np.mean([out_a[r]["anees"] for r in clean_peers])),
                "cov95_peer": float(np.mean([out_a[r]["cov95"] for r in clean_peers])),
                "anees_deg": float(out_a["ifo003"]["anees"]),
                "cov95_deg": float(out_a["ifo003"]["cov95"]),
                "min_eig": float(st["min_eig"]),
                "min_eig_raw": float(st["min_eig_raw"]),
                "n_psd_clips": int(st["n_psd_clips"]),
                "max_pru_abs": float(st["max_pru_abs"]),
                "uwb_sym": int(st["uwb_sym"]),
                "uwb_dir": int(st["uwb_dir"]),
                "uwb_rej": int(st["uwb_rej"]),
                "uwb_uu_blk": int(st["uwb_uu_blk"]),
                "reg_clean": int(st["reg_clean"]),
                "reg_soft_vo": int(st["reg_soft_vo"]),
                "reg_cv": int(st["reg_cv"]),
                "reg_starved": int(st["reg_starved"]),
                "n_rec_steps": int(st["n_rec_steps"]),
                "n_unobs_steps": int(st["n_unobs_steps"]),
                "n_mild_steps": int(st["n_mild_steps"]),
            })
    return time.time() - t0, cal_info, rows


def compute_family(seq_df: pd.DataFrame, st_mod, family_name: str, specs: list[tuple[str, str, str]]) -> list[dict]:
    raw_rows = []
    for m_a, m_b, metric in specs:
        da = seq_df[seq_df["method"] == m_a].set_index("seq")[metric].reindex(UNSEEN_SEQS)
        db = seq_df[seq_df["method"] == m_b].set_index("seq")[metric].reindex(UNSEEN_SEQS)
        assert da.notna().all() and db.notna().all(), f"NaN in {family_name} {m_a} vs {m_b} ({metric})"
        d = (da - db).to_numpy(dtype=np.float64)
        wx = st_mod.exact_two_sided_wilcoxon(d)
        ci_lo, ci_hi = _extract_bootstrap_ci(st_mod, d, b_iter=10000, seed=7)
        raw_rows.append({
            "family": family_name,
            "metric": metric,
            "method_a": m_a,
            "method_b": m_b,
            "n_eval": int(len(d)),
            "n_nonzero": int(wx["n_nonzero"]),
            "mean_a": float(da.mean()),
            "mean_b": float(db.mean()),
            "mean_diff": float(np.mean(d)),
            "median_diff": float(np.median(d)),
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "wins": int(np.sum(d < 0.0)),
            "losses": int(np.sum(d > 0.0)),
            "ties": int(np.sum(d == 0.0)),
            "w_plus": float(wx["w_plus"]),
            "w_minus": float(wx["w_minus"]),
            "w_stat": float(wx["w_stat"]),
            "has_ties": bool(wx["has_ties"]),
            "scipy_p_diff": None if not np.isfinite(wx["scipy_p_diff"]) else float(wx["scipy_p_diff"]),
            "p_exact": float(wx["p_exact"]),
        })
    p_adj = st_mod.holm_adjust([r["p_exact"] for r in raw_rows])
    for r, pa in zip(raw_rows, p_adj):
        r["p_holm"] = float(pa)
        r["sig_005"] = bool(pa < 0.05)
    return raw_rows


def df_to_md(df: pd.DataFrame, float_fmt: dict[str, str] | None = None) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if float_fmt and c in float_fmt and isinstance(v, (int, float, np.floating, np.integer)):
                cells.append(format(float(v), float_fmt[c]))
            elif isinstance(v, (float, np.floating)):
                cells.append("nan" if not np.isfinite(v) else f"{float(v):.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    t_all = time.time()
    head_sha = verify_frozen_state()

    # Load frozen runner and exact stats helpers verbatim
    ab_mod = _load_mod("q1_fusion_ablation", "scripts/06_q1_fusion_ablation.py")
    t3_mod = _load_mod("task3_additions", "scripts/06_task3_additions.py")
    st_mod = _load_mod("task3_stats", "scripts/06_task3_stats.py")
    run_fn = ab_mod.run_q1_fusion_ablation

    out_dir = PROJECT_ROOT / "results/v2/task5"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows, cal_rows = [], []
    print(f"\n=== RUNNING TASK 5 ON {len(UNSEEN_SEQS)} UNSEEN SEQUENCES (11 conds x 5 methods = 440 runs) ===", flush=True)
    for i, seq in enumerate(UNSEEN_SEQS, 1):
        elapsed, cal_info, seq_rows = run_one_sequence(seq, run_fn, t3_mod)
        all_rows.extend(seq_rows)
        cal_rows.append(cal_info)
        df_s = pd.DataFrame(seq_rows)
        df_sa = df_s[df_s["is_asym"]]
        v4n = df_sa[df_sa["method"] == "v4-NoRec"]["agg_rmse"].mean()
        v4f = df_sa[df_sa["method"] == "Safe-Sel v4 (Full)"]["agg_rmse"].mean()
        sft = df_sa[df_sa["method"] == "Soft-Weighted +AsymGate +Het"]["agg_rmse"].mean()
        chi = df_sa[df_sa["method"] == "Equal+AsymGate (NoVis)"]["agg_rmse"].mean()
        ind = df_sa[df_sa["method"] == "Independent VO"]["agg_rmse"].mean()
        print(
            f"  [{i}/{len(UNSEEN_SEQS)}] {seq:<22} ({elapsed:5.1f}s) | 9-asym AggRMSE: "
            f"NoRec={v4n:.3f} Full={v4f:.3f} Soft={sft:.3f} Chi2={chi:.3f} Ind={ind:.3f}",
            flush=True,
        )

    df_runs = pd.DataFrame(all_rows)
    assert len(df_runs) == 8 * 11 * 5, f"Expected 440 rows, got {len(df_runs)}"
    for col in ("agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse"):
        assert np.all(np.isfinite(df_runs[col].to_numpy(dtype=np.float64))), f"Non-finite values in {col}"

    df_cal = pd.DataFrame(cal_rows)
    df_runs.to_csv(out_dir / "task5_runs.csv", index=False)
    df_cal.to_csv(out_dir / "task5_calibration_audit.csv", index=False)

    # Sequence-level table averaged over the 9 asymmetric conditions
    df_asym = df_runs[df_runs["is_asym"]].copy()
    seq_cols = [
        "agg_rmse", "ifo001_rmse", "ifo002_rmse", "ifo003_rmse",
        "clean_peer_rmse", "clean_peer_delta", "cf_peer_rmse_delta",
        "cf_iso_leak_rmse", "cf_iso_leak_max",
        "drop_deg_leak_rmse", "drop_deg_leak_max",
        "pr3", "abs_pr3_err", "p99_step3",
        "anees_peer", "cov95_peer", "anees_deg", "cov95_deg",
        "min_eig_raw", "n_psd_clips", "uwb_rej",
        "n_rec_steps", "n_unobs_steps", "n_mild_steps",
    ]
    df_seq = (
        df_asym.groupby(["method", "seq"], as_index=False)[seq_cols]
        .mean()
    )
    # Also attach persistent-fault drop_deg_leak stats (descriptive)
    df_pers = (
        df_runs[df_runs["is_persistent"]]
        .groupby(["method", "seq"], as_index=False)[["drop_deg_leak_rmse", "drop_deg_leak_max"]]
        .mean()
        .rename(columns={
            "drop_deg_leak_rmse": "drop_deg_leak_rmse_pers7",
            "drop_deg_leak_max": "drop_deg_leak_max_pers7",
        })
    )
    df_seq = df_seq.merge(df_pers, on=["method", "seq"], how="left")
    df_seq["method_ord"] = df_seq["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    df_seq = df_seq.sort_values(["method_ord", "seq"]).drop(columns=["method_ord"]).reset_index(drop=True)
    df_seq.to_csv(out_dir / "task5_per_sequence.csv", index=False)

    # Confirmatory families (PREREGISTRATION.md Section 5)
    primary_specs = [
        ("v4-NoRec", "Safe-Sel v4 (Full)", "agg_rmse"),
        ("v4-NoRec", "Soft-Weighted +AsymGate +Het", "agg_rmse"),
        ("v4-NoRec", "Equal+AsymGate (NoVis)", "agg_rmse"),
        ("v4-NoRec", "Independent VO", "agg_rmse"),
    ]
    secondary_specs = [
        ("v4-NoRec", "Soft-Weighted +AsymGate +Het", "abs_pr3_err"),
        ("v4-NoRec", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse"),
    ]
    stats_rows = (
        compute_family(df_seq, st_mod, "primary_agg_rmse_k4", primary_specs)
        + compute_family(df_seq, st_mod, "secondary_k2", secondary_specs)
    )
    df_stats = pd.DataFrame(stats_rows)
    df_stats.to_csv(out_dir / "task5_confirmatory_stats.csv", index=False)

    # Per-sequence paired difference table (A - B, negative favors v4-NoRec)
    diff_rows = []
    for seq in UNSEEN_SEQS:
        row = {"seq": seq}
        v4n = df_seq[(df_seq["method"] == "v4-NoRec") & (df_seq["seq"] == seq)].iloc[0]
        for label, m_b, metric in [
            ("d_agg_vs_full", "Safe-Sel v4 (Full)", "agg_rmse"),
            ("d_agg_vs_soft", "Soft-Weighted +AsymGate +Het", "agg_rmse"),
            ("d_agg_vs_chi2", "Equal+AsymGate (NoVis)", "agg_rmse"),
            ("d_agg_vs_ind", "Independent VO", "agg_rmse"),
            ("d_abspr3_vs_soft", "Soft-Weighted +AsymGate +Het", "abs_pr3_err"),
            ("d_cfleak_vs_soft", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse"),
        ]:
            vb = df_seq[(df_seq["method"] == m_b) & (df_seq["seq"] == seq)].iloc[0]
            row[label] = float(v4n[metric] - vb[metric])
        diff_rows.append(row)
    df_diffs = pd.DataFrame(diff_rows)
    df_diffs.to_csv(out_dir / "task5_per_sequence_diffs.csv", index=False)

    # Condition-wise means across all 11 conditions
    cond_cols = ["agg_rmse", "ifo003_rmse", "clean_peer_rmse", "cf_iso_leak_rmse", "drop_deg_leak_rmse", "abs_pr3_err", "anees_peer", "cov95_peer", "uwb_rej"]
    df_cond = df_runs.groupby(["cond", "method"], as_index=False)[cond_cols].mean()
    df_cond["cond_ord"] = df_cond["cond"].map({c: i for i, c in enumerate(ALL_CONDS)})
    df_cond["method_ord"] = df_cond["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    df_cond = df_cond.sort_values(["cond_ord", "method_ord"]).drop(columns=["cond_ord", "method_ord"]).reset_index(drop=True)
    df_cond.to_csv(out_dir / "task5_condition_means.csv", index=False)

    # Descriptive run-level distribution (N_eval x 9 = 72 runs/method; NO p-values)
    rl_rows = []
    for m in METHOD_ORDER:
        sub = df_asym[df_asym["method"] == m]
        for metric in ("agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse", "drop_deg_leak_rmse"):
            vals = sub[metric].to_numpy(dtype=np.float64)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            rl_rows.append({
                "method": m,
                "metric": metric,
                "n_runs": int(len(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "median": float(q50),
                "iqr": float(q75 - q25),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            })
    df_rl = pd.DataFrame(rl_rows)
    df_rl.to_csv(out_dir / "task5_run_level_desc.csv", index=False)

    # Method-level descriptive summary (sequence-mean over 8 seqs + descriptive metrics)
    desc_cols = [
        "agg_rmse", "abs_pr3_err", "pr3", "cf_iso_leak_rmse", "cf_iso_leak_max",
        "drop_deg_leak_rmse", "drop_deg_leak_rmse_pers7", "drop_deg_leak_max_pers7",
        "cf_peer_rmse_delta", "anees_peer", "cov95_peer", "n_psd_clips", "min_eig_raw", "uwb_rej",
    ]
    df_msum = df_seq.groupby("method", as_index=False)[desc_cols].mean()
    df_msum["method_ord"] = df_msum["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    df_msum = df_msum.sort_values("method_ord").drop(columns=["method_ord"]).reset_index(drop=True)

    # Pivot AggRMSE per sequence x method for easy reading
    piv_agg = df_seq.pivot(index="seq", columns="method", values="agg_rmse").reindex(index=UNSEEN_SEQS, columns=METHOD_ORDER).reset_index()

    # Build JSON record
    payload = {
        "git_head": head_sha,
        "prereg_tag": "prereg-task5-v1",
        "unseen_seqs": UNSEEN_SEQS,
        "n_eval": len(UNSEEN_SEQS),
        "n_asym_conds": len(ASYM_CONDS),
        "n_total_runs": int(len(df_runs)),
        "elapsed_s": round(time.time() - t_all, 2),
        "confirmatory_stats": stats_rows,
    }
    (out_dir / "task5_confirmatory_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build compact markdown summary
    md_parts = [
        "# Task 5 Confirmatory Evaluation Summary (Unseen MILUV Cohort, N = 8)",
        f"**HEAD:** `{head_sha}` (`prereg-task5-v1`) | **Runs:** `{len(df_runs)}` (`8 seqs x 11 conds x 5 methods`) | **Elapsed:** `{time.time()-t_all:.1f}s`",
        "Sign convention: `d_s = metric(v4-NoRec)_s - metric(B)_s`; `d_s < 0` favors `v4-NoRec`.",
        "",
        "## 1. Confirmatory Tests (Holm-Adjusted Exact Two-Sided Wilcoxon)",
        df_to_md(df_stats[[
            "family", "metric", "method_b", "mean_a", "mean_b",
            "mean_diff", "median_diff", "ci95_lo", "ci95_hi",
            "wins", "losses", "ties", "w_stat", "p_exact", "p_holm", "sig_005",
        ]], {"mean_a": ".4f", "mean_b": ".4f", "mean_diff": "+.4f", "median_diff": "+.4f", "ci95_lo": "+.4f", "ci95_hi": "+.4f", "p_exact": ".6f", "p_holm": ".6f"}),
        "",
        "## 2. Method Means Over 8 Unseen Sequences (9 Asymmetric Faults)",
        df_to_md(df_msum[["method", "agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse", "drop_deg_leak_rmse_pers7", "drop_deg_leak_max_pers7", "cf_peer_rmse_delta", "anees_peer", "cov95_peer", "n_psd_clips", "min_eig_raw", "uwb_rej"]]),
        "",
        "## 3. Per-Sequence Mean AggRMSE (9 Asymmetric Faults)",
        df_to_md(piv_agg),
        "",
        "## 4. Per-Sequence Paired Differences (v4-NoRec minus Comparator)",
        df_to_md(df_diffs, {c: "+.4f" for c in df_diffs.columns if c != "seq"}),
        "",
        "## 5. Condition-Wise Mean AggRMSE (All 11 Conditions)",
        df_to_md(df_cond.pivot(index="cond", columns="method", values="agg_rmse").reindex(index=ALL_CONDS, columns=METHOD_ORDER).reset_index()),
        "",
        "## 6. Condition-Wise Mean cf_iso_leak_rmse (All 11 Conditions)",
        df_to_md(df_cond.pivot(index="cond", columns="method", values="cf_iso_leak_rmse").reindex(index=ALL_CONDS, columns=METHOD_ORDER).reset_index()),
        "",
        "## 7. Run-Level Descriptive Distribution (72 runs/method, NO p-values)",
        df_to_md(df_rl[df_rl["metric"].isin(["agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse"])]),
        "",
        "## 8. Per-Sequence Frozen Calibration Diagnostics",
        df_to_md(df_cal),
    ]
    md_text = "\n".join(md_parts) + "\n"
    (out_dir / "TASK5_SUMMARY.md").write_text(md_text, encoding="utf-8")

    # Mirror outputs to Google Drive
    drive_dir = Path("/content/drive/MyDrive/p2_v2_results/task5")
    if drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fp in out_dir.iterdir():
            if fp.is_file():
                shutil.copy2(fp, drive_dir / fp.name)
        print(f"\n[DRIVE BACKUP OK] Mirrored {len(list(out_dir.iterdir()))} files to {drive_dir}", flush=True)

    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
