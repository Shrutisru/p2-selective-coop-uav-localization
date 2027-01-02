#!/usr/bin/env python3
"""Reproduce frozen results/v2/ evaluations into results/v3/repro/ and compare.

Never modifies results/v2/ or any frozen SHA-256 locked file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def download_and_extract_seq(seq: str, catalog: dict, prune_raw: bool = True) -> None:
    raw_dir = PROJECT_ROOT / "data" / "raw" / seq
    if raw_dir.exists() and (raw_dir / "ifo001" / "mocap.csv").exists():
        return
    entry = None
    for item in catalog.get("three_uav_sequences", []):
        if item.get("name", "").replace(".zip", "") == seq:
            entry = item
            break
    if entry is None:
        raise ValueError(f"Sequence {seq} not found in audit/miluv_catalog.json")

    zip_path = PROJECT_ROOT / "data" / "raw" / f"{seq}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    url = entry["download_url"]
    print(f"[DOWNLOAD] {seq} from {url} ...", flush=True)
    urlretrieve(url, zip_path)

    exp_md5 = entry.get("supplied_md5")
    if exp_md5:
        got_md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
        if got_md5 != exp_md5:
            raise RuntimeError(f"MD5 mismatch for {seq}: {got_md5} != {exp_md5}")

    print(f"[EXTRACT] {zip_path} -> data/raw/ ...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(PROJECT_ROOT / "data" / "raw")
    zip_path.unlink(missing_ok=True)

    if prune_raw:
        for bag in raw_dir.glob("*.bag"):
            bag.unlink(missing_ok=True)


def compare_against_frozen(df_repro: pd.DataFrame, seqs: list[str], out_dir: Path) -> pd.DataFrame:
    """Compare reproduced runs against frozen results/v2/task5 or task3 CSVs."""
    t5_path = PROJECT_ROOT / "results" / "v2" / "task5" / "task5_runs.csv"
    t3_comb_path = PROJECT_ROOT / "results" / "v2" / "task3" / "task3_combined_table.csv"
    t3_add_path = PROJECT_ROOT / "results" / "v2" / "task3" / "task3_additions_table.csv"

    ref_frames = []
    if t5_path.exists():
        ref_frames.append(pd.read_csv(t5_path))
    if t3_comb_path.exists():
        ref_frames.append(pd.read_csv(t3_comb_path))
    if t3_add_path.exists():
        ref_frames.append(pd.read_csv(t3_add_path))

    df_ref = pd.concat(ref_frames, ignore_index=True)
    if "abs_pr3_err" not in df_ref.columns and "abs_pr3_m1" in df_ref.columns:
        df_ref["abs_pr3_err"] = df_ref["abs_pr3_m1"]
    elif "abs_pr3_err" in df_ref.columns and "abs_pr3_m1" in df_ref.columns:
        df_ref["abs_pr3_err"] = df_ref["abs_pr3_err"].fillna(df_ref["abs_pr3_m1"])
    if "abs_pr3_err" in df_ref.columns and "pr3" in df_ref.columns:
        df_ref["abs_pr3_err"] = df_ref["abs_pr3_err"].fillna(np.abs(df_ref["pr3"] - 1.0))
    df_ref = df_ref[df_ref["seq"].isin(seqs)].drop_duplicates(subset=["seq", "cond", "method"])

    merged = df_repro.merge(
        df_ref,
        on=["seq", "cond", "method"],
        suffixes=("_repro", "_frozen"),
        how="inner",
    )

    diffs = []
    for col in ("agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse"):
        c_rep = f"{col}_repro"
        c_frz = f"{col}_frozen"
        if c_rep in merged.columns and c_frz in merged.columns:
            abs_d = np.abs(merged[c_rep] - merged[c_frz])
            diffs.append({
                "metric": col,
                "n_matched_runs": int(len(merged)),
                "max_abs_diff": float(abs_d.max()) if len(abs_d) else float("nan"),
                "mean_abs_diff": float(abs_d.mean()) if len(abs_d) else float("nan"),
            })
    df_diff = pd.DataFrame(diffs)
    df_diff.to_csv(out_dir / "repro_vs_frozen_diff.csv", index=False)
    return df_diff


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce results/v2 into results/v3/repro.")
    parser.add_argument("--cohort", choices=["unseen", "dev", "custom"], default="unseen")
    parser.add_argument("--seqs", nargs="*", default=None, help="Explicit sequence names if --cohort custom or subset.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--extract-if-missing", action="store_true")
    parser.add_argument("--prune-raw", action="store_true")
    args = parser.parse_args()

    t5_mod = _load_mod("task5_eval", "scripts/06_task5_eval.py")
    ab_mod = _load_mod("q1_fusion_ablation", "scripts/06_q1_fusion_ablation.py")
    t3_mod = _load_mod("task3_additions", "scripts/06_task3_additions.py")
    ext_mod = _load_mod("extract_multi", "scripts/02c_extract_multi_seq.py")

    if args.seqs:
        seqs = args.seqs
    elif args.cohort == "unseen":
        seqs = list(t5_mod.UNSEEN_SEQS)
    else:
        seqs = sorted(t5_mod.DEV_SEQS)

    catalog = json.loads((PROJECT_ROOT / "audit" / "miluv_catalog.json").read_text(encoding="utf-8"))

    out_dir = PROJECT_ROOT / "results" / "v3" / "repro"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows, cal_rows = [], []
    for i, seq in enumerate(seqs, 1):
        if args.download_missing:
            download_and_extract_seq(seq, catalog, prune_raw=args.prune_raw)

        proc_dir = PROJECT_ROOT / "data" / "processed" / seq
        if args.extract_if_missing and not (proc_dir / "depth_fog" / "ifo003.npz").exists():
            print(f"[EXTRACT VO] {seq} ...", flush=True)
            ext_mod.process_sequence(
                seq=seq,
                catalog_path=PROJECT_ROOT / "audit" / "miluv_catalog.json",
                raw_root=PROJECT_ROOT / "data" / "raw",
                proc_root=PROJECT_ROOT / "data" / "processed",
                prune_raw=args.prune_raw,
            )

        print(f"[{i}/{len(seqs)}] Running {seq} ...", flush=True)
        elapsed, cal_info, seq_rows = t5_mod.run_one_sequence(seq, ab_mod.run_q1_fusion_ablation, t3_mod)
        all_rows.extend(seq_rows)
        cal_rows.append(cal_info)
        print(f"  Done in {elapsed:.1f}s ({len(seq_rows)} runs)", flush=True)

    df_runs = pd.DataFrame(all_rows)
    df_cal = pd.DataFrame(cal_rows)
    df_runs.to_csv(out_dir / "repro_runs.csv", index=False)
    df_cal.to_csv(out_dir / "repro_calibration_audit.csv", index=False)

    df_diff = compare_against_frozen(df_runs, seqs, out_dir)
    print("\n=== Reproducibility Comparison vs Frozen results/v2/ ===")
    print(df_diff.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
