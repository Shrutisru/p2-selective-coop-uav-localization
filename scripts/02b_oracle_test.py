#!/usr/bin/env python3
"""Oracle feasibility test comparing cooperative fusion modes on MILUV holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.coop_fusion import run_cooperative_fusion
from src.vo.miluv_loader import load_uwb_ranges


def load_cached_scenario(proc_dir: Path, scenario: str, robots: list[str]) -> dict[str, dict[str, np.ndarray]]:
    data: dict[str, dict[str, np.ndarray]] = {}
    for r in robots:
        npz = np.load(proc_dir / scenario / f"{r}.npz")
        data[r] = {k: npz[k] for k in npz.files}
    return data


def calibrate_noise_on_cal_split(
    clean_vo: dict[str, dict[str, np.ndarray]],
    seq_dir: Path,
    robots: list[str],
    t_start: float,
    t_split: float,
    grid_hz: float = 10.0,
) -> tuple[float, float, float]:
    """Estimate leak-free UWB range sigma & clean VO drift sigma strictly on [t_start, t_split]."""
    dt = 1.0 / grid_hz
    t_cal = np.arange(t_start, t_split, dt, dtype=np.float64)
    dur_cal = max(t_split - t_start, 1e-6)

    step_stds = []
    drift_sigmas = []
    for r in robots:
        d = clean_vo[r]
        est = np.column_stack([np.interp(t_cal, d["timestamps"], d["pos_est"][:, c]) for c in range(3)])
        gt = np.column_stack([np.interp(t_cal, d["timestamps"], d["pos_gt"][:, c]) for c in range(3)])
        se = np.diff(est - gt, axis=0)
        step_stds.append(float(np.sqrt(np.mean(se ** 2))))
        # Drift-rate-matched per-axis sigma over calibration duration (random-walk equivalent)
        axis_rmse = float(np.sqrt(np.mean((est - gt) ** 2)))
        drift_sigmas.append(axis_rmse * np.sqrt(dt / dur_cal))

    uwb_cal = load_uwb_ranges(seq_dir, robots, inter_uav_only=True, t_min=t_start, t_max=t_split)
    res_cal = []
    for _, row in uwb_cal.iterrows():
        tu = float(row["timestamp"])
        r1, r2 = row["from_robot"], row["to_robot"]
        p1 = np.array([np.interp(tu, clean_vo[r1]["timestamps"], clean_vo[r1]["pos_gt"][:, c]) for c in range(3)])
        p2 = np.array([np.interp(tu, clean_vo[r2]["timestamps"], clean_vo[r2]["pos_gt"][:, c]) for c in range(3)])
        res_cal.append(float(row["range"]) - float(np.linalg.norm(p1 - p2)))

    uwb_sigma_cal = float(np.sqrt(np.mean(np.square(res_cal))))
    raw_step_std = float(np.median(step_stds))
    # Combine step noise floor with drift-rate equivalent so filter tracks actual drift speed
    vo_sigma_cal = float(max(raw_step_std, np.median(drift_sigmas), 0.008))
    return uwb_sigma_cal, vo_sigma_cal, raw_step_std


def print_pair_counts(uwb_df, label: str) -> None:
    pairs = {}
    for _, row in uwb_df.iterrows():
        key = tuple(sorted([row["from_robot"], row["to_robot"]]))
        pairs[key] = pairs.get(key, 0) + 1
    parts = [f"{a}<->{b}:{c}" for (a, b), c in sorted(pairs.items())]
    print(f"  {label}: {len(uwb_df):,} msgs ({', '.join(parts)})")


def evaluate_scenario(
    scenario_label: str,
    scenario_key: str,
    proc_dir: Path,
    uwb_df,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
    uwb_sigma: float,
    base_vo_sigma: float,
    grid_hz: float = 10.0,
) -> dict[str, dict[str, float]]:
    vo_data = load_cached_scenario(proc_dir, scenario_key, robots)
    t_grid = np.arange(t_hold_start, t_hold_end, 1.0 / grid_hz, dtype=np.float64)
    full_deg_mask = {r: np.zeros(len(t_grid), dtype=bool) for r in robots}
    if scenario_key == "degraded":
        full_deg_mask["ifo003"][:] = True

    methods = [
        ("1. Independent VO", "independent", {}),
        ("2. Equal-Weight UWB", "equal", {}),
        ("3. Oracle-Weighted", "oracle_weighted", {}),
        ("4a. Oracle-Sel (e>0.5m)", "oracle_selective", {"oracle_err_thresh": 0.5}),
        ("4b. Oracle-Sel (exact)", "oracle_selective", {"unreliable_mask": full_deg_mask}),
    ]

    print("\n" + "=" * 126)
    print(f"SCENARIO: {scenario_label} | Holdout UWB inter-UAV msgs: {len(uwb_df):,}")
    print("=" * 126)
    header = (
        f"{'Method':<24} | {'ifo001':>7} | {'ifo002':>7} | {'ifo003':>7} | "
        f"{'Agg':>6} | {'PathRatio (1,2,3)':>17} | {'Neg. Transfer (1,2)':>20} | {'sym/dir/rej':>13} | {'minEig':>8}"
    )
    print(header)
    print("-" * len(header))

    baseline_clean: dict[str, float] = {}
    summary: dict[str, dict[str, float]] = {}
    for label, mode, extra in methods:
        res = run_cooperative_fusion(
            vo_data,
            uwb_df,
            robots=robots,
            t_hold_start=t_hold_start,
            t_hold_end=t_hold_end,
            mode=mode,
            grid_hz=grid_hz,
            uwb_sigma=uwb_sigma,
            base_vo_sigma=base_vo_sigma,
            **extra,
        )
        r1 = float(res["ifo001"]["rmse"])
        r2 = float(res["ifo002"]["rmse"])
        r3 = float(res["ifo003"]["rmse"])
        agg = float(res["__aggregate__"]["rmse"])
        pr_str = f"{res['ifo001']['path_length_ratio']:.2f}, {res['ifo002']['path_length_ratio']:.2f}, {res['ifo003']['path_length_ratio']:.2f}"
        st = res["__stats__"]
        cnt_str = f"{int(st['uwb_sym'])}/{int(st['uwb_dir'])}/{int(st['uwb_rej'])}"
        min_eig = float(st["min_eig"])

        if mode == "independent":
            baseline_clean = {"ifo001": r1, "ifo002": r2}
            neg_str = "baseline"
        else:
            d1 = r1 - baseline_clean["ifo001"]
            d2 = r2 - baseline_clean["ifo002"]
            worse = (d1 > 1e-3) or (d2 > 1e-3)
            neg_str = f"{'YES' if worse else 'NO'} ({d1:+.3f}, {d2:+.3f})"

        key = label.split(". ")[0]
        summary[key] = {"ifo001": r1, "ifo002": r2, "ifo003": r3, "agg": agg}
        print(
            f"{label:<24} | {r1:7.3f} | {r2:7.3f} | {r3:7.3f} | "
            f"{agg:6.3f} | {pr_str:>17} | {neg_str:>20} | {cnt_str:>13} | {min_eig:8.1e}"
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Oracle Feasibility Test on MILUV holdout.")
    parser.add_argument("--proc-dir", type=Path, default=Path("data/processed/default_3_random_0"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    meta = json.loads((args.proc_dir / "metadata.json").read_text(encoding="utf-8"))
    seq_dir = Path(meta["seq_dir"])
    robots: list[str] = meta["robots"]
    t_start = float(meta["t_start"])
    t_hold_start = float(meta["t_split"])
    t_hold_end = float(meta["t_end"])

    clean_vo = load_cached_scenario(args.proc_dir, "clean", robots)
    uwb_sigma_cal, vo_sigma_cal, raw_step_std = calibrate_noise_on_cal_split(
        clean_vo, seq_dir, robots, t_start, t_hold_start
    )

    all_uwb = load_uwb_ranges(
        seq_dir, robots, inter_uav_only=False, t_min=t_hold_start, t_max=t_hold_end
    )
    inter_uwb = all_uwb[
        all_uwb["from_robot"].isin(robots)
        & all_uwb["to_robot"].isin(robots)
        & (all_uwb["from_robot"] != all_uwb["to_robot"])
    ].reset_index(drop=True)
    anchor_uwb_count = len(all_uwb) - len(inter_uwb)

    print(
        f"Holdout: [{t_hold_start:.3f}, {t_hold_end:.3f}] s (dur={t_hold_end - t_hold_start:.3f} s) "
        f"| VO mode: {meta.get('vo_mode', 'unknown')}"
    )
    print(
        f"Leak-free calibration ([{t_start:.2f}, {t_hold_start:.2f}] s): "
        f"uwb_sigma={uwb_sigma_cal:.4f} m | vo_step_std_raw={raw_step_std:.4f} m | "
        f"base_vo_sigma={vo_sigma_cal:.4f} m"
    )
    print(
        f"Holdout UWB breakdown: {len(inter_uwb):,} inter-UAV rows (ALL robots merged) | "
        f"{anchor_uwb_count:,} anchor-UAV rows (excluded)"
    )
    print_pair_counts(inter_uwb, "Inter-UAV pairs")

    evaluate_scenario(
        "(a) All 3 Agents Clean",
        "clean",
        args.proc_dir,
        inter_uwb,
        robots,
        t_hold_start,
        t_hold_end,
        uwb_sigma=uwb_sigma_cal,
        base_vo_sigma=vo_sigma_cal,
    )
    sum_deg = evaluate_scenario(
        "(b) Asymmetric Degradation (ifo001 & ifo002 Clean, ifo003 Fog+Low-Light Holdout)",
        "degraded",
        args.proc_dir,
        inter_uwb,
        robots,
        t_hold_start,
        t_hold_end,
        uwb_sigma=uwb_sigma_cal,
        base_vo_sigma=vo_sigma_cal,
    )

    # Exact directional isolation invariant: compare 4b (ifo003 flagged unreliable)
    # against clean 2-robot fusion (ifo001 & ifo002 only, zero ifo003 edges).
    deg_vo = load_cached_scenario(args.proc_dir, "degraded", robots)
    ref_12 = run_cooperative_fusion(
        deg_vo,
        inter_uwb,
        robots=["ifo001", "ifo002"],
        t_hold_start=t_hold_start,
        t_hold_end=t_hold_end,
        mode="equal",
        uwb_sigma=uwb_sigma_cal,
        base_vo_sigma=vo_sigma_cal,
    )
    sel_exact = sum_deg["4b"]
    d1 = abs(sel_exact["ifo001"] - float(ref_12["ifo001"]["rmse"]))
    d2 = abs(sel_exact["ifo002"] - float(ref_12["ifo002"]["rmse"]))
    print("\n[Exact Directional-Isolation Invariant: 4b Oracle-Sel(exact) vs Clean 2-UAV Fusion (ifo001, ifo002 only)]")
    print(f"  2-UAV ref: ifo001={float(ref_12['ifo001']['rmse']):.4f} m, ifo002={float(ref_12['ifo002']['rmse']):.4f} m")
    print(f"  |delta_ifo001| = {d1:.6f} m | |delta_ifo002| = {d2:.6f} m")
    if d1 < 1e-6 and d2 < 1e-6:
        print("  PASS (MACHINE PRECISION): ZERO information leaked from degraded ifo003 to clean agents.")
    else:
        print("  CHECK: Non-zero delta detected.")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
