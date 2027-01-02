#!/usr/bin/env python3
"""Development test of anchor_aided.py on SPENT 3-UAV sequence default_3_random_0 (ifo003 + 6 anchors)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.anchor_aided import (
    calibrate_anchor_uwb_het_model,
    load_anchor_positions,
    load_single_uav_anchor_uwb,
    run_anchor_aided_ekf,
)
from src.reliability.model import calibrate_visual_model, compute_calibration_kinematics


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    seq = "default_3_random_0"
    t3_mod = _load_mod("task3_additions", "scripts/06_task3_additions.py")
    t5_mod = _load_mod("task5_eval", "scripts/06_task5_eval.py")

    proc_dir = PROJECT_ROOT / "data" / "processed" / seq
    seq_dir = PROJECT_ROOT / "data" / "raw" / seq
    meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
    t_start, t_split, t_end = float(meta["t_start"]), float(meta["t_split"]), float(meta["t_end"])
    clean_vo, degs = t3_mod.load_seq_bundle(proc_dir, list(meta["robots"]))

    anchors = load_anchor_positions("0")
    uwb_all = load_single_uav_anchor_uwb(seq_dir, "ifo003", t_min=t_start, t_max=t_end)
    uwb_cal = uwb_all[uwb_all["timestamp"] <= t_split].copy().reset_index(drop=True)
    uwb_hold = uwb_all[uwb_all["timestamp"] > t_split].copy().reset_index(drop=True)

    het_model, uwb_sigma = calibrate_anchor_uwb_het_model(uwb_cal, clean_vo["ifo003"], anchors)
    sig_het = het_model.predict_sigma(uwb_hold)
    vis_model = calibrate_visual_model(clean_vo, ["ifo003"], t_start, t_split)
    vo_sigma = t3_mod.calibrate_vo_sigma(clean_vo, ["ifo003"], t_start, t_split)
    kin = compute_calibration_kinematics(clean_vo, ["ifo003"], t_start, t_split, source_key="pos_gt")

    rows = []
    for cond in t5_mod.ASYM_CONDS:
        if cond == "two_agent_fog":
            continue
        vo_d = degs["severe_fog"]["ifo003"] if cond.startswith("severe_fog") else degs[cond]["ifo003"]
        for m_name, mode in [
            ("OASA-EKF (Anchor)", "oasa_anchor"),
            ("VO Only", "vo_only"),
            ("Sym Chi2 (NoVis)", "sym_chi2_novis"),
            ("Soft-Weighted", "soft_weighted"),
            ("OASA-EKF (Homog)", "oasa_homog"),
        ]:
            out = run_anchor_aided_ekf(
                vo_d, uwb_hold, anchors, t_split, t_end, mode=mode,
                vis_model=vis_model, uwb_sigma=uwb_sigma, uwb_edge_sigmas=sig_het,
                base_vo_sigma=vo_sigma, cv_alpha=kin["vel_alpha_lag1"],
                cv_sigma_a=kin["accel_axis_std"], cv_init_vel_std=max(kin["speed_axis_rms"], 0.25),
            )
            rows.append({"cond": cond, "method": m_name, **out})

    df = pd.DataFrame(rows)
    print(f"Dev Anchor-Aided Check on {seq}/ifo003 (uwb_cal={len(uwb_cal)}, uwb_hold={len(uwb_hold)}, sigma={uwb_sigma:.3f}m):")
    print(df.groupby("method", as_index=False)[["rmse", "cov95", "abs_pr_err", "uwb_rej"]].mean().sort_values("rmse").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
