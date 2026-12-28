"""Reusable data loader for the MILUV multi-UAV dataset."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

# Default mapping from MILUV UWB tag IDs to robot IDs (matches configs/uwb_tags.yaml).
DEFAULT_TAG_TO_ROBOT: dict[int, str] = {
    10: "ifo001",
    11: "ifo001",
    20: "ifo002",
    21: "ifo002",
    30: "ifo003",
    31: "ifo003",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_UNDERSCORE_TS_RE = re.compile(r"^(\d+)_(\d+)$")


def parse_image_timestamp(path: Path) -> float:
    """Parse MILUV image filename into float seconds.

    Supports both direct float-second stems (e.g., ``0.005082368850708008.jpeg``)
    and ``sec_nsec`` stems (e.g., ``1_234567890.png``).
    """
    stem = path.stem
    m = _UNDERSCORE_TS_RE.match(stem)
    if m:
        sec_str, nsec_str = m.group(1), m.group(2)
        return float(sec_str) + float(nsec_str) / (10.0 ** len(nsec_str))
    return float(stem)


def load_tag_to_robot(config_path: Optional[Path] = Path("configs/uwb_tags.yaml")) -> dict[int, str]:
    """Load UWB tag ID -> robot ID mapping from YAML, with default fallback."""
    if config_path is not None and config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        mapping: dict[int, str] = {}
        for robot_id, tags in (raw or {}).items():
            if isinstance(tags, dict):
                for tag_id in tags:
                    mapping[int(tag_id)] = str(robot_id)
        if mapping:
            return mapping
    return dict(DEFAULT_TAG_TO_ROBOT)


def load_camera_intrinsics(
    robot_id: str,
    config_dir: Path = Path("configs"),
    cam_key: str = "cam0",
) -> tuple[np.ndarray, np.ndarray]:
    """Load 3x3 camera intrinsic matrix K and distortion coefficients."""
    cfg_path = config_dir / f"{robot_id}_intrinsics.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Camera intrinsics file not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cam = data[cam_key]
    fx, fy, cx, cy = [float(v) for v in cam["intrinsics"]]
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([float(v) for v in cam.get("distortion_coeffs", [0, 0, 0, 0])], dtype=np.float64)
    return k_mat, dist


def load_stereo_baseline(
    robot_id: str,
    config_dir: Path = Path("configs"),
) -> float:
    """Load stereo baseline (meters, positive) from cam1.T_cn_cnm1."""
    cfg_path = config_dir / f"{robot_id}_intrinsics.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    t_mat = np.array(data["cam1"]["T_cn_cnm1"], dtype=np.float64)
    return float(abs(t_mat[0, 3]))


def pair_stereo_images(
    seq_dir: Path,
    robot_id: str,
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    max_dt: float = 0.01,
) -> list[tuple[float, Path, Path]]:
    """Pair infra1 and infra2 images by nearest timestamp within max_dt seconds."""
    left = list_images(seq_dir, robot_id, stream="infra1", t_min=t_min, t_max=t_max)
    right = list_images(seq_dir, robot_id, stream="infra2", t_min=t_min, t_max=t_max)
    if not left or not right:
        return []

    t_r = np.array([t for t, _ in right], dtype=np.float64)
    pairs: list[tuple[float, Path, Path]] = []
    for t_l, p_l in left:
        idx = int(np.searchsorted(t_r, t_l))
        best_idx = idx
        if idx >= len(t_r):
            best_idx = len(t_r) - 1
        elif idx > 0 and abs(t_r[idx - 1] - t_l) < abs(t_r[idx] - t_l):
            best_idx = idx - 1
        if abs(t_r[best_idx] - t_l) <= max_dt:
            pairs.append((t_l, p_l, right[best_idx][1]))
    return pairs


def load_mocap(seq_dir: Path, robot_id: str) -> pd.DataFrame:
    """Load and normalize MoCap ground-truth poses for one robot."""
    csv_path = seq_dir / robot_id / "mocap.csv"
    df = pd.read_csv(csv_path)
    rename_map = {
        "pose.position.x": "x",
        "pose.position.y": "y",
        "pose.position.z": "z",
        "pose.orientation.x": "qx",
        "pose.orientation.y": "qy",
        "pose.orientation.z": "qz",
        "pose.orientation.w": "qw",
    }
    df = df.rename(columns=rename_map)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return df


def common_overlap_window(mocap_by_robot: dict[str, pd.DataFrame]) -> tuple[float, float]:
    """Return (t_start, t_end) of the common timestamp overlap across all robots."""
    t_start = max(float(df["timestamp"].iloc[0]) for df in mocap_by_robot.values())
    t_end = min(float(df["timestamp"].iloc[-1]) for df in mocap_by_robot.values())
    if t_end <= t_start:
        raise ValueError(f"No common overlap across robots: [{t_start}, {t_end}]")
    return t_start, t_end


def interpolate_mocap_positions(mocap_df: pd.DataFrame, query_timestamps: np.ndarray) -> np.ndarray:
    """Linearly interpolate 3D MoCap positions (N, 3) at query_timestamps."""
    t_gt = mocap_df["timestamp"].to_numpy(dtype=np.float64)
    pos = np.column_stack(
        [
            np.interp(query_timestamps, t_gt, mocap_df["x"].to_numpy(dtype=np.float64)),
            np.interp(query_timestamps, t_gt, mocap_df["y"].to_numpy(dtype=np.float64)),
            np.interp(query_timestamps, t_gt, mocap_df["z"].to_numpy(dtype=np.float64)),
        ]
    )
    return pos


def list_images(
    seq_dir: Path,
    robot_id: str,
    stream: str = "infra1",
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
) -> list[tuple[float, Path]]:
    """Return sorted (timestamp_s, image_path) pairs for a robot's camera stream."""
    img_dir = seq_dir / robot_id / stream
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    entries: list[tuple[float, Path]] = []
    for p in img_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        ts = parse_image_timestamp(p)
        if t_min is not None and ts < t_min:
            continue
        if t_max is not None and ts > t_max:
            continue
        entries.append((ts, p))
    entries.sort(key=lambda item: item[0])
    return entries


def load_uwb_ranges(
    seq_dir: Path,
    robots: list[str],
    inter_uav_only: bool = True,
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    tag_to_robot: Optional[dict[int, str]] = None,
) -> pd.DataFrame:
    """Load UWB range measurements across ALL robots and deduplicate shared transactions."""
    if tag_to_robot is None:
        tag_to_robot = load_tag_to_robot()

    # In MILUV, each robot's uwb_range.csv logs transactions involving THAT robot only.
    # Reading all robots and deduplicating recovers all inter-UAV pairs (e.g., ifo002<->ifo003).
    cols = [
        "timestamp", "from_id", "to_id", "range", "range_raw", "gt_range",
        "bias", "bias_raw", "std", "fpp1", "fpp2", "skew1", "skew2",
    ]
    df_list = []
    for robot_id in robots:
        csv_path = seq_dir / robot_id / "uwb_range.csv"
        if csv_path.exists():
            available = pd.read_csv(csv_path, nrows=0).columns.tolist()
            usecols = [c for c in cols if c in available]
            df_list.append(pd.read_csv(csv_path, usecols=usecols))

    if not df_list:
        raise FileNotFoundError(f"No uwb_range.csv found under {seq_dir} for {robots}")

    df = pd.concat(df_list, ignore_index=True)
    df["from_robot"] = df["from_id"].map(tag_to_robot)
    df["to_robot"] = df["to_id"].map(tag_to_robot)

    if inter_uav_only:
        df = df[
            df["from_robot"].isin(robots)
            & df["to_robot"].isin(robots)
            & (df["from_robot"] != df["to_robot"])
        ]

    if t_min is not None:
        df = df[df["timestamp"] >= t_min]
    if t_max is not None:
        df = df[df["timestamp"] <= t_max]

    df = df.copy()
    df["_ts_key"] = df["timestamp"].round(6)
    df = (
        df.sort_values(["_ts_key", "from_id", "to_id"])
        .drop_duplicates(subset=["_ts_key", "from_id", "to_id"])
        .drop(columns=["_ts_key"])
        .reset_index(drop=True)
    )
    return df

