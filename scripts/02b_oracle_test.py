#!/usr/bin/env python3
"""Oracle feasibility test comparing 4 cooperative fusion modes on MILUV holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.coop_fusion import FusionMode, run_cooperative_fusion
from src.vo.miluv_loader import load_uwb_ranges

METHODS: list[tuple[str, FusionMode]] = [
    ("1. Independent VO", "independent"),
    ("2. Equal-Weight UWB", "equal"),
    ("3. Oracle-Weighted", "oracle_weighted"),
    ("4. Oracle-Selective", "oracle_selective"),
]


def load_cached_scenario(proc_dir: Path, scenario: str, robots: list[str]) -> dict[str, dict[str, np.ndarray]]:
    data: dict[str, dict[str, np.ndarray]] = {}
    for r in robots:
        npz = np.load(proc_dir / scenario / f"{r}.npz")
        data[r] = {k: npz[k] for k in npz.files}
    return data


def evaluate_scenario(
    scenario_label: str,
    scenario_key: str,
    proc_dir: Path,
    seq_dir: Path,
    robots: list[str],
    t_hold_start: float,
    t_hold_end: float,
) -> dict[str, dict[str, float]]:
    vo_data = load_cached_scenario(proc_dir, scenario_key, robots)
    uwb_df = load_uwb_ranges(
        seq_dir, robots, inter_uav_only=True, t_min=t_hold_start, t_max=t_hold_end
    )

    print("\n" + "=" * 108)
    print(f"SCENARIO: {scenario_label} | Holdout UWB inter-UAV msgs: {len(uwb_df):,}")
    print("=" * 108)
    header = (
        f"{'Method':<22} | {'ifo001 (m)':>10} | {'ifo002 (m)':>10} | "
        f"{'ifo003 (m)':>10} | {'Agg RMSE':>9} | {'PathRatio (1,2,3)':>19} | {'Neg. Transfer (1,2)':>20}"
    )
    print(header)
    print("-" * len(header))

    baseline_clean: dict[str, float] = {}
    summary: dict[str, dict[str, float]] = {}
    for label, mode in METHODS:
        res = run_cooperative_fusion(
            vo_data,
            uwb_df,
            robots=robots,
            t_hold_start=t_hold_start,
            t_hold_end=t_hold_end,
            mode=mode,
        )
        r1 = float(res["ifo001"]["rmse"])
        r2 = float(res["ifo002"]["rmse"])
        r3 = float(res["ifo003"]["rmse"])
        agg = float(res["__aggregate__"]["rmse"])
        pr1 = float(res["ifo001"]["path_length_ratio"])
        pr2 = float(res["ifo002"]["path_length_ratio"])
        pr3 = float(res["ifo003"]["path_length_ratio"])
        pr_str = f"{pr1:.2f}, {pr2:.2f}, {pr3:.2f}"

        if mode == "independent":
            baseline_clean = {"ifo001": r1, "ifo002": r2}
            neg_str = "baseline"
        else:
            d1 = r1 - baseline_clean["ifo001"]
            d2 = r2 - baseline_clean["ifo002"]
            worse = (d1 > 1e-3) or (d2 > 1e-3)
            flag = "YES" if worse else "NO"
            neg_str = f"{flag} ({d1:+.3f}, {d2:+.3f})"

        summary[mode] = {"ifo001": r1, "ifo002": r2, "ifo003": r3, "agg": agg}
        print(
            f"{label:<22} | {r1:10.3f} | {r2:10.3f} | {r3:10.3f} | {agg:9.3f} | {pr_str:>19} | {neg_str:>20}"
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
    t_hold_start = float(meta["t_split"])
    t_hold_end = float(meta["t_end"])

    all_uwb = load_uwb_ranges(
        seq_dir, robots, inter_uav_only=False, t_min=t_hold_start, t_max=t_hold_end
    )
    inter_uwb = all_uwb[
        all_uwb["from_robot"].isin(robots)
        & all_uwb["to_robot"].isin(robots)
        & (all_uwb["from_robot"] != all_uwb["to_robot"])
    ]
    anchor_uwb_count = len(all_uwb) - len(inter_uwb)

    print(
        f"Holdout window: [{t_hold_start:.3f}, {t_hold_end:.3f}] s "
        f"(dur={t_hold_end - t_hold_start:.3f} s) | VO mode: {meta.get('vo_mode', 'unknown')}"
    )
    print(
        f"Holdout UWB breakdown: {len(inter_uwb):,} inter-UAV rows (used in benchmark) | "
        f"{anchor_uwb_count:,} anchor-UAV rows (excluded from main benchmark)"
    )

    sum_clean = evaluate_scenario(
        "(a) All 3 Agents Clean",
        "clean",
        args.proc_dir,
        seq_dir,
        robots,
        t_hold_start,
        t_hold_end,
    )
    sum_deg = evaluate_scenario(
        "(b) Asymmetric Degradation (ifo001 & ifo002 Clean, ifo003 Fog+Low-Light Holdout)",
        "degraded",
        args.proc_dir,
        seq_dir,
        robots,
        t_hold_start,
        t_hold_end,
    )

    # Automated directional-gating invariant check
    sel_a = sum_clean["oracle_selective"]
    sel_b = sum_deg["oracle_selective"]
    diff_1 = abs(sel_b["ifo001"] - sel_a["ifo001"])
    diff_2 = abs(sel_b["ifo002"] - sel_a["ifo002"])
    print("\n[Directional-Gating Invariant Check: Oracle-Selective Scenario (b) vs (a)]")
    print(f"  |delta_ifo001| = {diff_1:.4f} m | |delta_ifo002| = {diff_2:.4f} m")
    if diff_1 < 0.05 and diff_2 < 0.05:
        print("  PASS: Clean agents ifo001/ifo002 are isolated from degraded ifo003.")
    else:
        print("  NOTE: Clean agents shifted > 0.05 m (check if ifo003 was temporarily below oracle_err_thresh early in holdout).")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
