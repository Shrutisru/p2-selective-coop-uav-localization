#!/usr/bin/env python3
"""Audit MILUV dataset sequences located in data/raw/.

Scans for MILUV sequence directories and reports:
  1. Available UAV/robot IDs and folder contents.
  2. Camera image counts, resolutions, and inferred timestamp ranges.
  3. UWB CSV files: columns, row counts, and presence of range, RSSI, CIR,
     and LOS/NLOS fields.
  4. Ground-truth (MoCap/Vicon) timestamp range, duration, sampling rate,
     and inter-sample gaps.
  5. Cross-agent timestamp overlap, offsets, and synchronization gaps.

Usage:
    python scripts/01_audit_miluv.py
    python scripts/01_audit_miluv.py --data-dir data/raw --gap-threshold 0.1
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
UWB_KEYWORDS = ("uwb", "ranging", "range", "passive", "cir")
GT_KEYWORDS = ("mocap", "vicon", "ground_truth", "groundtruth", "gt", "optitrack", "pose")
ROBOT_ID_PATTERNS = (
    re.compile(r"^ifo\d+$", re.IGNORECASE),
    re.compile(r"^(uav|drone|robot|agent|quad|cf)[-_]?\d+$", re.IGNORECASE),
)
TIMESTAMP_COL_CANDIDATES = (
    "timestamp",
    "time",
    "stamp",
    "t",
    "ts",
    "time_s",
    "time_sec",
    "time_ns",
    "header.stamp",
    "ros_time",
    "elapsed",
)
# Matches MILUV-style timestamps in filenames, e.g., 1600000000_123456.jpg or 1600000000.123456.png
FILENAME_TS_UNDERSCORE = re.compile(r"(\d{9,11})_(\d{3,9})")
FILENAME_TS_NUMERIC = re.compile(r"(\d{9,19}(?:\.\d+)?)")

UWB_FIELD_GROUPS = {
    "range": (
        "range",
        "dist",
        "distance",
        "twr",
        "tof",
        "measured_range",
        "uwb_range",
    ),
    "rssi": (
        "rssi",
        "rx_power",
        "rx_pwr",
        "fp_power",
        "fp_pwr",
        "fpp",
        "power",
        "snr",
        "cir_pwr",
        "std_noise",
        "rxpacc",
    ),
    "cir": (
        "cir",
        "lde",
        "fp_index",
        "fp_idx",
        "fp_amp",
        "peak",
        "preamble",
        "max_growth",
        "max_noise",
        "first_path",
    ),
    "los_nlos": (
        "los",
        "nlos",
        "is_los",
        "is_nlos",
        "visibility",
        "occlusion",
        "line_of_sight",
    ),
}


@dataclass
class TimeSeriesStats:
    label: str
    agent: str
    source_path: Path
    ts_column: str
    unit: str
    count: int
    start_s: float
    end_s: float
    median_dt_s: Optional[float]
    mean_dt_s: Optional[float]
    max_dt_s: Optional[float]
    p99_dt_s: Optional[float]
    large_gap_count: int = 0
    large_gap_spans: list[tuple[float, float, float]] = field(default_factory=list)
    timestamps_s: Optional[np.ndarray] = None

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    @property
    def median_hz(self) -> Optional[float]:
        if self.median_dt_s and self.median_dt_s > 0:
            return 1.0 / self.median_dt_s
        return None

    @property
    def mean_hz(self) -> Optional[float]:
        if self.mean_dt_s and self.mean_dt_s > 0:
            return 1.0 / self.mean_dt_s
        return None


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def count_csv_rows(path: Path) -> int:
    """Count data rows (excluding header) efficiently in binary mode."""
    line_count = 0
    ends_with_newline = True
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            line_count += chunk.count(b"\n")
            ends_with_newline = chunk.endswith(b"\n")
    if line_count == 0 and not ends_with_newline:
        return 0
    if not ends_with_newline:
        line_count += 1
    return max(0, line_count - 1)


def is_robot_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(pat.match(path.name) for pat in ROBOT_ID_PATTERNS)


def has_sensor_data(path: Path) -> bool:
    """Heuristic check if a directory directly holds CSV sensor logs or images."""
    if not path.is_dir():
        return False
    for child in path.iterdir():
        if child.is_file() and child.suffix.lower() in (IMAGE_EXTS | {".csv"}):
            return True
        if child.is_dir():
            for grandchild in child.iterdir():
                if grandchild.is_file() and grandchild.suffix.lower() in (IMAGE_EXTS | {".csv"}):
                    return True
    return False


def discover_sequences(data_dir: Path) -> list[tuple[Path, list[Path]]]:
    """Return list of (sequence_dir, [robot_dirs]) discovered under data_dir."""
    if not data_dir.exists() or not data_dir.is_dir():
        return []

    sequences: list[tuple[Path, list[Path]]] = []
    visited: set[Path] = set()

    def scan(directory: Path, depth: int) -> None:
        resolved = directory.resolve()
        if resolved in visited or depth > 3:
            return
        visited.add(resolved)

        subdirs = sorted([p for p in directory.iterdir() if p.is_dir()], key=lambda p: p.name)
        robot_dirs = [d for d in subdirs if is_robot_dir(d)]

        if robot_dirs:
            sequences.append((directory, robot_dirs))
            return

        # Fallback: detect a sequence directory whose subdirectories each contain sensor logs
        # (ignoring metadata/config folders).
        if depth >= 1:
            candidate_agents = [
                d
                for d in subdirs
                if d.name.lower() not in {"config", "configs", "calibration", "meta", "metadata"}
                and has_sensor_data(d)
            ]
            has_top_csv = any(p.is_file() and p.suffix.lower() == ".csv" for p in directory.iterdir())
            if len(candidate_agents) >= 2 and (has_top_csv or all(has_sensor_data(d) for d in candidate_agents)):
                sequences.append((directory, candidate_agents))
                return

        for d in subdirs:
            scan(d, depth + 1)

    scan(data_dir, 0)

    # Fallback: if data_dir directly contains CSVs/images with no robot subdirs
    if not sequences:
        direct_files = [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in (IMAGE_EXTS | {".csv"})]
        if direct_files:
            sequences.append((data_dir, []))

    return sequences


def detect_timestamp_column(columns: list[str]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in TIMESTAMP_COL_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    for c_low, orig in lower_map.items():
        if "timestamp" in c_low or c_low.endswith("_time") or c_low.endswith("_stamp") or c_low == "t_s":
            return orig
    return None


def infer_time_unit_and_scale(values: np.ndarray, col_name: str) -> tuple[str, float]:
    """Infer timestamp unit (ns/us/ms/s) and multiplier to convert to seconds."""
    low = col_name.lower()
    if low.endswith(("_ns", "nsec", "nanos")):
        return "ns", 1e-9
    if low.endswith(("_us", "usec", "micros")):
        return "us", 1e-6
    if low.endswith(("_ms", "msec", "millis")):
        return "ms", 1e-3
    if low.endswith(("_s", "_sec")):
        return "s", 1.0

    abs_med = float(np.nanmedian(np.abs(values)))
    if abs_med >= 1e17:
        return "ns", 1e-9
    if abs_med >= 1e14:
        return "us", 1e-6
    if abs_med >= 1e11:
        return "ms", 1e-3
    return "s", 1.0


def parse_timestamp_from_filename(name: str) -> Optional[float]:
    stem = Path(name).stem
    m = FILENAME_TS_UNDERSCORE.search(stem)
    if m:
        sec_str, frac_str = m.group(1), m.group(2)
        return float(f"{sec_str}.{frac_str}")
    m = FILENAME_TS_NUMERIC.search(stem)
    if m:
        val = float(m.group(1))
        if val >= 1e17:
            return val * 1e-9
        if val >= 1e14:
            return val * 1e-6
        if val >= 1e11:
            return val * 1e-3
        return val
    return None


def compute_time_stats(
    timestamps_s: np.ndarray,
    label: str,
    agent: str,
    source_path: Path,
    ts_column: str,
    unit: str,
    gap_threshold_s: float,
    keep_array: bool = False,
) -> Optional[TimeSeriesStats]:
    ts = np.asarray(timestamps_s, dtype=np.float64)
    ts = ts[np.isfinite(ts)]
    if ts.size == 0:
        return None
    ts.sort()
    start_s = float(ts[0])
    end_s = float(ts[-1])
    if ts.size < 2:
        return TimeSeriesStats(
            label=label,
            agent=agent,
            source_path=source_path,
            ts_column=ts_column,
            unit=unit,
            count=int(ts.size),
            start_s=start_s,
            end_s=end_s,
            median_dt_s=None,
            mean_dt_s=None,
            max_dt_s=None,
            p99_dt_s=None,
            timestamps_s=ts if keep_array else None,
        )

    diffs = np.diff(ts)
    pos_diffs = diffs[diffs > 0]
    median_dt = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.0
    mean_dt = float(np.mean(diffs))
    max_dt = float(np.max(diffs))
    p99_dt = float(np.percentile(diffs, 99))

    effective_gap = max(gap_threshold_s, 5.0 * median_dt) if median_dt > 0 else gap_threshold_s
    gap_idx = np.where(diffs > effective_gap)[0]
    gap_spans = [
        (float(ts[i]), float(ts[i + 1]), float(diffs[i]))
        for i in gap_idx[:5]
    ]

    return TimeSeriesStats(
        label=label,
        agent=agent,
        source_path=source_path,
        ts_column=ts_column,
        unit=unit,
        count=int(ts.size),
        start_s=start_s,
        end_s=end_s,
        median_dt_s=median_dt if median_dt > 0 else None,
        mean_dt_s=mean_dt if mean_dt > 0 else None,
        max_dt_s=max_dt,
        p99_dt_s=p99_dt,
        large_gap_count=int(gap_idx.size),
        large_gap_spans=gap_spans,
        timestamps_s=ts if keep_array else None,
    )


def load_csv_timestamps(path: Path, max_rows: Optional[int] = None) -> tuple[Optional[np.ndarray], Optional[str], Optional[str]]:
    """Read only the timestamp column (or sec+nsec) from a CSV file."""
    try:
        header_df = pd.read_csv(path, nrows=5)
    except Exception:
        return None, None, None

    cols = [str(c) for c in header_df.columns]
    ts_col = detect_timestamp_column(cols)
    if ts_col is not None:
        try:
            df = pd.read_csv(path, usecols=[ts_col], nrows=max_rows)
            raw = pd.to_numeric(df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
            raw = raw[np.isfinite(raw)]
            if raw.size == 0:
                return None, ts_col, None
            unit, scale = infer_time_unit_and_scale(raw, ts_col)
            return raw * scale, ts_col, unit
        except Exception:
            return None, ts_col, None

    # Fallback: ROS-style sec/nsec columns
    lower_map = {c.strip().lower(): c for c in cols}
    if "sec" in lower_map and ("nsec" in lower_map or "nanosec" in lower_map):
        sec_col = lower_map["sec"]
        nsec_col = lower_map.get("nsec") or lower_map["nanosec"]
        try:
            df = pd.read_csv(path, usecols=[sec_col, nsec_col], nrows=max_rows)
            sec = pd.to_numeric(df[sec_col], errors="coerce").to_numpy(dtype=np.float64)
            nsec = pd.to_numeric(df[nsec_col], errors="coerce").to_numpy(dtype=np.float64)
            ts = sec + nsec * 1e-9
            ts = ts[np.isfinite(ts)]
            if ts.size == 0:
                return None, f"{sec_col}+{nsec_col}", None
            return ts, f"{sec_col}+{nsec_col}", "s (sec+nsec)"
        except Exception:
            return None, f"{sec_col}+{nsec_col}", None

    return None, None, None


def match_uwb_fields(columns: list[str]) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {group: [] for group in UWB_FIELD_GROUPS}
    for col in columns:
        low = col.strip().lower()
        for group, keywords in UWB_FIELD_GROUPS.items():
            # Avoid classifying total CIR power ("cir_pwr"/"cir_power") as raw CIR waveform/LDE data.
            if group == "cir" and ("cir_pwr" in low or "cir_power" in low):
                continue
            if any(re.search(rf"(^|[_.\-\s]){re.escape(kw)}([_.\-\s]|$)", low) or kw in low for kw in keywords):
                if col not in matches[group]:
                    matches[group].append(col)
    return matches


def is_uwb_csv(path: Path) -> bool:
    name = path.name.lower()
    if any(kw in name for kw in UWB_KEYWORDS):
        return True
    try:
        cols = [str(c).lower() for c in pd.read_csv(path, nrows=0).columns]
    except Exception:
        return False
    return any("range" in c or "rssi" in c or "cir" in c or "nlos" in c for c in cols) and "height" not in name


def is_gt_csv(path: Path) -> bool:
    name = path.name.lower()
    if any(kw in name for kw in ("imu", "uwb", "range", "passive", "cir", "height", "baro", "mag", "odom")):
        return False
    return any(kw in name for kw in GT_KEYWORDS)


def summarize_folder(folder: Path) -> str:
    items = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    parts: list[str] = []
    for item in items:
        if item.is_dir():
            sub_count = sum(1 for p in item.iterdir())
            parts.append(f"{item.name}/ ({sub_count} items)")
        else:
            parts.append(f"{item.name} ({human_size(item.stat().st_size)})")
    return ", ".join(parts) if parts else "(empty)"


def audit_images(seq_dir: Path, robot_dirs: list[Path], gap_threshold_s: float) -> list[TimeSeriesStats]:
    print("\n  [Camera / Images]")
    image_dirs: dict[Path, list[Path]] = {}
    for p in sorted(seq_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            image_dirs.setdefault(p.parent, []).append(p)

    if not image_dirs:
        print("    No image files found.")
        return []

    cam_stats: list[TimeSeriesStats] = []
    for img_dir, files in sorted(image_dirs.items(), key=lambda kv: str(kv[0])):
        files.sort(key=lambda p: p.name)
        rel_dir = img_dir.relative_to(seq_dir)
        sample_indices = sorted({0, len(files) // 2, len(files) - 1})
        resolutions: set[str] = set()
        for idx in sample_indices:
            img = cv2.imread(str(files[idx]), cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    h, w = img.shape
                    resolutions.add(f"{w}x{h}x1 (gray)")
                else:
                    h, w, c = img.shape
                    resolutions.add(f"{w}x{h}x{c}")
        res_str = ", ".join(sorted(resolutions)) if resolutions else "unreadable"
        print(f"    - {rel_dir}/ : {len(files):,} images | resolution: {res_str}")

        parsed_ts = [parse_timestamp_from_filename(f.name) for f in files]
        valid_ts = np.array([t for t in parsed_ts if t is not None], dtype=np.float64)
        if valid_ts.size >= 2:
            agent = infer_agent_name(img_dir, seq_dir, robot_dirs)
            stats = compute_time_stats(
                valid_ts,
                label=f"cam:{rel_dir}",
                agent=agent,
                source_path=img_dir,
                ts_column="filename",
                unit="s",
                gap_threshold_s=gap_threshold_s,
            )
            if stats:
                hz_str = f"{stats.median_hz:.2f} Hz" if stats.median_hz else "n/a"
                eff_thresh = max(gap_threshold_s, 5.0 * stats.median_dt_s) if stats.median_dt_s else gap_threshold_s
                print(
                    f"      timestamps: [{stats.start_s:.3f}, {stats.end_s:.3f}] s "
                    f"(dur={stats.duration_s:.2f} s, median={hz_str}, gaps>{eff_thresh:.2f}s: {stats.large_gap_count})"
                )
                cam_stats.append(stats)

    return cam_stats


def infer_agent_name(path: Path, seq_dir: Path, robot_dirs: list[Path]) -> str:
    resolved_path = path.resolve()
    for rdir in robot_dirs:
        try:
            resolved_path.relative_to(rdir.resolve())
            return rdir.name
        except ValueError:
            continue
    stem = path.stem
    for pat in (re.compile(r"(ifo\d+)", re.IGNORECASE), re.compile(r"((?:uav|drone|robot|agent|quad|cf)[-_]?\d+)", re.IGNORECASE)):
        m = pat.search(stem)
        if m:
            return m.group(1)
    if path.parent.resolve() != seq_dir.resolve():
        return path.parent.name
    return "shared"


def audit_uwb(seq_dir: Path, robot_dirs: list[Path], gap_threshold_s: float) -> list[TimeSeriesStats]:
    print("\n  [UWB Ranging / Signal Files]")
    csv_files = sorted(seq_dir.rglob("*.csv"))
    uwb_files = [p for p in csv_files if is_uwb_csv(p)]
    if not uwb_files:
        print("    No UWB CSV files found.")
        return []

    uwb_stats: list[TimeSeriesStats] = []
    for path in uwb_files:
        rel_path = path.relative_to(seq_dir)
        size_str = human_size(path.stat().st_size)
        try:
            sample_df = pd.read_csv(path, nrows=5)
            cols = [str(c) for c in sample_df.columns]
        except Exception as exc:
            print(f"    - {rel_path} ({size_str}) : ERROR reading header ({exc})")
            continue

        row_count = count_csv_rows(path)
        fields = match_uwb_fields(cols)
        print(f"    - {rel_path} ({size_str}) : {row_count:,} rows | {len(cols)} cols")
        if len(cols) <= 25:
            print(f"      columns: {cols}")
        else:
            print(f"      columns (first 20/{len(cols)}): {cols[:20]} ...")

        flags = []
        for key, label in (
            ("range", "Range"),
            ("rssi", "RSSI/Power"),
            ("cir", "CIR/LDE"),
            ("los_nlos", "LOS/NLOS"),
        ):
            matched = fields[key]
            if matched:
                preview = ", ".join(matched[:5]) + (" ..." if len(matched) > 5 else "")
                flags.append(f"{label}=YES ({preview})")
            else:
                flags.append(f"{label}=NO")
        print(f"      fields : {' | '.join(flags)}")

        # Avoid loading multi-hundred-MB CIR files completely just for timestamps
        is_large_cir = "cir" in path.name.lower() and path.stat().st_size > 100 * 1024 * 1024
        if not is_large_cir:
            ts, ts_col, unit = load_csv_timestamps(path)
            if ts is not None and ts_col and unit:
                agent = infer_agent_name(path, seq_dir, robot_dirs)
                stats = compute_time_stats(
                    ts,
                    label=f"uwb:{rel_path}",
                    agent=agent,
                    source_path=path,
                    ts_column=ts_col,
                    unit=unit,
                    gap_threshold_s=gap_threshold_s,
                )
                if stats:
                    hz_str = f"{stats.median_hz:.2f} Hz" if stats.median_hz else "n/a"
                    print(
                        f"      time   : [{stats.start_s:.3f}, {stats.end_s:.3f}] s "
                        f"(col='{ts_col}', unit={unit}, dur={stats.duration_s:.2f} s, median={hz_str})"
                    )
                    uwb_stats.append(stats)
        else:
            print("      time   : skipped full timestamp scan (file > 100 MB)")

    return uwb_stats


def audit_ground_truth(seq_dir: Path, robot_dirs: list[Path], gap_threshold_s: float) -> list[TimeSeriesStats]:
    print("\n  [Ground-Truth (MoCap / Vicon)]")
    csv_files = sorted(seq_dir.rglob("*.csv"))
    gt_files = [p for p in csv_files if is_gt_csv(p)]
    if not gt_files:
        print("    No ground-truth (MoCap/Vicon/pose) CSV files found.")
        return []

    gt_stats: list[TimeSeriesStats] = []
    for path in gt_files:
        rel_path = path.relative_to(seq_dir)
        size_str = human_size(path.stat().st_size)
        row_count = count_csv_rows(path)
        ts, ts_col, unit = load_csv_timestamps(path)
        if ts is None or ts_col is None or unit is None:
            print(f"    - {rel_path} ({size_str}) : {row_count:,} rows | no numeric timestamp column detected")
            continue

        agent = infer_agent_name(path, seq_dir, robot_dirs)
        stats = compute_time_stats(
            ts,
            label=str(rel_path),
            agent=agent,
            source_path=path,
            ts_column=ts_col,
            unit=unit,
            gap_threshold_s=gap_threshold_s,
            keep_array=True,
        )
        if stats is None:
            print(f"    - {rel_path} ({size_str}) : {row_count:,} rows | empty timestamps")
            continue

        gt_stats.append(stats)
        med_hz = f"{stats.median_hz:.2f} Hz" if stats.median_hz else "n/a"
        mean_hz = f"{stats.mean_hz:.2f} Hz" if stats.mean_hz else "n/a"
        max_gap_ms = f"{stats.max_dt_s * 1000:.2f} ms" if stats.max_dt_s is not None else "n/a"
        p99_ms = f"{stats.p99_dt_s * 1000:.2f} ms" if stats.p99_dt_s is not None else "n/a"
        print(
            f"    - {rel_path} [agent={agent}] ({size_str}, {row_count:,} rows, col='{ts_col}', unit={unit})"
        )
        print(
            f"      range  : [{stats.start_s:.6f}, {stats.end_s:.6f}] s | duration: {stats.duration_s:.3f} s"
        )
        print(
            f"      rate   : median={med_hz} | mean={mean_hz} | p99_dt={p99_ms} | max_dt={max_gap_ms}"
        )
        if stats.large_gap_count > 0:
            preview = ", ".join(f"{dt:.3f}s@({s:.2f}->{e:.2f})" for s, e, dt in stats.large_gap_spans[:3])
            print(f"      gaps   : {stats.large_gap_count} large gap(s) -> {preview}")

    return gt_stats


def audit_cross_agent_sync(
    gt_stats: list[TimeSeriesStats],
    uwb_stats: list[TimeSeriesStats],
    cam_stats: list[TimeSeriesStats],
    gap_threshold_s: float,
) -> None:
    print("\n  [Cross-Agent Timestamp Overlap & Sync Gaps]")
    # Prefer GT streams per agent for sync analysis; fall back to UWB/camera per agent if GT is missing.
    source_name = "Ground-Truth (MoCap)"
    per_agent: dict[str, TimeSeriesStats] = {}
    for st in gt_stats:
        if st.agent == "shared":
            continue
        prev = per_agent.get(st.agent)
        if prev is None or st.count > prev.count:
            per_agent[st.agent] = st

    if len(per_agent) < 2:
        fallback_streams = [s for s in (uwb_stats + cam_stats) if s.agent != "shared"]
        if fallback_streams:
            source_name = "UWB/Camera (GT has <2 per-agent streams)"
            for st in fallback_streams:
                prev = per_agent.get(st.agent)
                if prev is None or st.duration_s > prev.duration_s:
                    per_agent[st.agent] = st

    if len(per_agent) < 2:
        print(
            f"    Need at least 2 distinct agents with timestamps to compute cross-agent overlap "
            f"(found {len(per_agent)})."
        )
        return

    agents = sorted(per_agent.keys())
    global_min = min(per_agent[a].start_s for a in agents)
    global_max = max(per_agent[a].end_s for a in agents)
    common_start = max(per_agent[a].start_s for a in agents)
    common_end = min(per_agent[a].end_s for a in agents)
    common_overlap = common_end - common_start

    print(f"    Reference streams ({source_name}):")
    for a in agents:
        st = per_agent[a]
        print(
            f"      - {a:<10} : [{st.start_s - global_min:8.3f}, {st.end_s - global_min:8.3f}] s (rel) | "
            f"dur={st.duration_s:.3f} s | start_offset={st.start_s - global_min:.3f} s | "
            f"end_deficit={global_max - st.end_s:.3f} s"
        )

    if common_overlap > 0:
        print(
            f"    Common overlap (all {len(agents)} agents): {common_overlap:.3f} s "
            f"([{common_start - global_min:.3f}, {common_end - global_min:.3f}] s rel, "
            f"abs [{common_start:.3f}, {common_end:.3f}])"
        )
    else:
        print(
            f"    WARNING: NO common overlap across all {len(agents)} agents "
            f"(gap of {-common_overlap:.3f} s between latest start and earliest end)."
        )

    print("    Pairwise overlap:")
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a, b = agents[i], agents[j]
            ov = min(per_agent[a].end_s, per_agent[b].end_s) - max(per_agent[a].start_s, per_agent[b].start_s)
            if ov > 0:
                print(f"      - {a} <-> {b}: {ov:.3f} s overlap")
            else:
                print(f"      - {a} <-> {b}: NO OVERLAP (separated by {-ov:.3f} s)")

    # Check intra-overlap gaps when exact timestamp arrays are available (from GT)
    if common_overlap > 0 and all(per_agent[a].timestamps_s is not None for a in agents):
        print(f"    Sync/dropout gaps inside common overlap (min threshold > {gap_threshold_s:.3f} s):")
        any_gap = False
        for a in agents:
            ts = per_agent[a].timestamps_s
            assert ts is not None
            in_win = ts[(ts >= common_start) & (ts <= common_end)]
            if in_win.size < 2:
                print(f"      - {a}: <2 samples in overlap window!")
                any_gap = True
                continue
            diffs = np.diff(in_win)
            med_dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.0
            thresh = max(gap_threshold_s, 5.0 * med_dt) if med_dt > 0 else gap_threshold_s
            gap_idx = np.where(diffs > thresh)[0]
            if gap_idx.size > 0:
                any_gap = True
                worst = float(np.max(diffs[gap_idx]))
                print(f"      - {a}: {gap_idx.size} gap(s) > {thresh:.3f} s (worst={worst:.3f} s)")
        if not any_gap:
            print("      None detected.")


def audit_sequence(seq_dir: Path, robot_dirs: list[Path], gap_threshold_s: float) -> None:
    print("=" * 78)
    print(f"SEQUENCE: {seq_dir}")
    print("=" * 78)

    print("\n  [UAV / Robot IDs & Folder Contents]")
    if robot_dirs:
        print(f"    Detected agents ({len(robot_dirs)}): {', '.join(r.name for r in robot_dirs)}")
        for rdir in robot_dirs:
            print(f"    - {rdir.name}/ : {summarize_folder(rdir)}")
    else:
        print("    No per-robot subdirectories detected (scanning sequence root directly).")

    other_entries = sorted(
        [p for p in seq_dir.iterdir() if p not in robot_dirs],
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    if other_entries:
        formatted = []
        for entry in other_entries:
            if entry.is_dir():
                formatted.append(f"{entry.name}/ ({sum(1 for _ in entry.iterdir())} items)")
            else:
                formatted.append(f"{entry.name} ({human_size(entry.stat().st_size)})")
        print(f"    Sequence-level entries: {', '.join(formatted)}")

    cam_stats = audit_images(seq_dir, robot_dirs, gap_threshold_s)
    uwb_stats = audit_uwb(seq_dir, robot_dirs, gap_threshold_s)
    gt_stats = audit_ground_truth(seq_dir, robot_dirs, gap_threshold_s)
    audit_cross_agent_sync(gt_stats, uwb_stats, cam_stats, gap_threshold_s)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit MILUV dataset sequences in data/raw/."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory to scan for MILUV sequences (default: data/raw).",
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=0.1,
        help="Threshold in seconds for flagging large timestamp/sync gaps (default: 0.1).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir: Path = args.data_dir

    if not data_dir.exists():
        print(f"[INFO] Data directory does not exist: {data_dir.resolve()}")
        return 0

    sequences = discover_sequences(data_dir)
    if not sequences:
        print(f"[INFO] No MILUV sequences found in: {data_dir.resolve()}")
        print(
            "       Expected a sequence folder containing robot subdirs "
            "(e.g., data/raw/default_3_random_0/ifo001/, ifo002/, ifo003/)."
        )
        return 0

    print(f"Found {len(sequences)} sequence(s) under {data_dir.resolve()}")
    for seq_dir, robot_dirs in sequences:
        audit_sequence(seq_dir, robot_dirs, args.gap_threshold)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
