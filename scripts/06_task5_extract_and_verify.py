#!/usr/bin/env python3
"""Task 5 operational wrapper (v4): MD5-verified download, pre-fusion integrity checks,
in-process call to frozen scripts/02c_extract_multi_seq.py process_sequence(..., prune_raw=True),
per-VO-job Drive checkpointing via in-memory align_and_save hook, *.npz corruption checks,
top-level *.bag pruning, and final Drive backup.

Leaves every SHA-256 locked file in PREREGISTRATION.md untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vo.miluv_loader import common_overlap_window, load_mocap, pair_stereo_images

ROBOTS = ["ifo001", "ifo002", "ifo003"]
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
REQUIRED_DEGS = [
    ("severe_fog", "ifo003"),
    ("severe_fog", "ifo002"),
    ("mild_fog_lowlight", "ifo003"),
    ("motion_blur", "ifo003"),
    ("intermittent_fog", "ifo003"),
    ("camera_blackout", "ifo003"),
    ("depth_fog", "ifo003"),
]
REQUIRED_SIDECARS = {
    ("intermittent_fog", "ifo003"),
    ("camera_blackout", "ifo003"),
}


class _CompactTqdm:
    """In-memory tqdm replacement emitting compact 60s progress ticks (no edits to 02c)."""

    def __init__(self, iterable, desc: str = "", **kwargs):
        self._it = iterable
        self._desc = desc or "job"
        self._total = len(iterable) if hasattr(iterable, "__len__") else None
        self._t0 = time.time()
        self._last = self._t0

    def __iter__(self):
        for i, item in enumerate(self._it, 1):
            now = time.time()
            if now - self._last >= 60.0 or (self._total and i == self._total):
                dt = now - self._t0
                pct = f"{100.0 * i / self._total:5.1f}%" if self._total else f"{i}"
                rate = i / max(dt, 1e-3)
                print(
                    f"    [{self._desc}] {i}/{self._total or '?'} ({pct}, {rate:.1f} it/s, {dt:.0f}s)",
                    flush=True,
                )
                self._last = now
            yield item

    def set_postfix(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass

    def close(self):
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_prereg_hashes() -> None:
    prereg = (PROJECT_ROOT / "results/v2/PREREGISTRATION.md").read_text(encoding="utf-8")
    sec7 = prereg.split("## 7.")[1]
    checked = 0
    for line in sec7.splitlines():
        if line.startswith("| `") and "` |" in line:
            parts = [x.strip().strip("`") for x in line.strip("|").split("|")]
            if len(parts) == 2 and len(parts[1]) == 64:
                rel, expected = parts
                actual = sha256_file(PROJECT_ROOT / rel)
                if actual != expected:
                    raise RuntimeError(f"Frozen file hash mismatch: {rel} ({actual} != {expected})")
                checked += 1
    if checked < 8:
        raise RuntimeError(f"Expected >= 8 locked hashes in PREREGISTRATION.md, checked {checked}")
    print(f"[HASH CHECK OK] All {checked} frozen files match PREREGISTRATION.md", flush=True)


def load_frozen_02c():
    path = PROJECT_ROOT / "scripts/02c_extract_multi_seq.py"
    spec = importlib.util.spec_from_file_location("frozen_02c_extract", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_unseen_catalog(catalog_path: Path) -> dict[str, dict]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    out = {}
    for entry in cat["files"]:
        nm = entry["name"]
        if nm.endswith(".zip") and "_3_" in nm:
            seq = nm[:-4]
            if seq not in DEV_SEQS:
                out[seq] = entry
    if len(out) != 8:
        raise RuntimeError(f"Expected 8 unseen 3-UAV sequences in catalog, got {len(out)}")
    return out


def _npz_valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path) as data:
            _ = data["timestamps"]
            _ = data["pos_est"]
            _ = data["pos_gt"]
        return True
    except Exception:
        return False


def _npy_valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        _ = np.load(path)
        return True
    except Exception:
        return False


def _copy_verified(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst.exists() and dst.stat().st_size == src.stat().st_size


def _mirror_proc_file(src: Path, proc_root: Path, drive_cache: Path) -> None:
    if not drive_cache.parent.exists() or not src.exists():
        return
    try:
        rel = src.relative_to(proc_root)
        dst = drive_cache / "processed" / rel
        _copy_verified(src, dst)
    except OSError as exc:
        print(f"    [drive-ckpt WARN] {src.name}: {exc}", flush=True)


def _mirror_raw_csvs(seq: str, raw_root: Path, drive_cache: Path) -> None:
    if not drive_cache.parent.exists():
        return
    try:
        dst_raw = drive_cache / "raw_csv" / seq
        dst_raw.mkdir(parents=True, exist_ok=True)
        ts_yaml = raw_root / seq / "timeshift.yaml"
        if ts_yaml.exists():
            _copy_verified(ts_yaml, dst_raw / "timeshift.yaml")
        for r in ROBOTS:
            r_src = raw_root / seq / r
            r_dst = dst_raw / r
            r_dst.mkdir(parents=True, exist_ok=True)
            for csv_name in ("mocap.csv", "uwb_range.csv", "imu.csv"):
                fp = r_src / csv_name
                if fp.exists():
                    _copy_verified(fp, r_dst / csv_name)
    except OSError as exc:
        print(f"    [drive-raw WARN] {seq}: {exc}", flush=True)


def sync_and_validate_partial_proc(seq: str, proc_root: Path, drive_cache: Path) -> tuple[int, int]:
    """Validate local outputs, restore any missing valid outputs from Drive partial cache,
    and mirror any valid local outputs missing on Drive. Returns (n_valid_npz, n_restored)."""
    jobs = [("clean", r) for r in ROBOTS] + list(REQUIRED_DEGS)
    local_dir = proc_root / seq
    drive_dir = drive_cache / "processed" / seq
    n_valid, n_restored = 0, 0

    if (drive_dir / "metadata.json").exists() and not (local_dir / "metadata.json").exists():
        if _copy_verified(drive_dir / "metadata.json", local_dir / "metadata.json"):
            n_restored += 1
    elif (local_dir / "metadata.json").exists():
        _mirror_proc_file(local_dir / "metadata.json", proc_root, drive_cache)

    for grp, r in jobs:
        rel = Path("clean") / f"{r}.npz" if grp == "clean" else Path("degradations") / grp / f"{r}.npz"
        lp = local_dir / rel
        dp = drive_dir / rel
        need_sc = (grp, r) in REQUIRED_SIDECARS
        lsc = lp.with_suffix(".gt_clean.npy")
        dsc = dp.with_suffix(".gt_clean.npy")

        # Delete corrupt local files so frozen 02c regenerates cleanly
        if lp.exists() and not _npz_valid(lp):
            print(f"  [CLEANUP] removing corrupt local {rel}", flush=True)
            lp.unlink(missing_ok=True)
        if need_sc and lsc.exists() and not _npy_valid(lsc):
            print(f"  [CLEANUP] removing corrupt local {lsc.name}", flush=True)
            lsc.unlink(missing_ok=True)
        if need_sc and lp.exists() and not lsc.exists() and not _npy_valid(dsc):
            print(f"  [CLEANUP] removing {rel} (missing required sidecar)", flush=True)
            lp.unlink(missing_ok=True)

        # Restore from Drive partial cache if missing locally
        if not lp.exists() and _npz_valid(dp):
            if _copy_verified(dp, lp):
                n_restored += 1
        if need_sc and not lsc.exists() and _npy_valid(dsc):
            if _copy_verified(dsc, lsc):
                n_restored += 1

        # Re-check local validity & mirror to Drive if not yet backed up
        ok_here = _npz_valid(lp) and ((not need_sc) or _npy_valid(lsc))
        if ok_here:
            n_valid += 1
            if not dp.exists() or dp.stat().st_size != lp.stat().st_size:
                _mirror_proc_file(lp, proc_root, drive_cache)
            if need_sc and (not dsc.exists() or dsc.stat().st_size != lsc.stat().st_size):
                _mirror_proc_file(lsc, proc_root, drive_cache)

    return n_valid, n_restored


def is_fully_processed(seq: str, raw_root: Path, proc_root: Path) -> bool:
    pdir = proc_root / seq
    rdir = raw_root / seq
    if not (pdir / "metadata.json").exists():
        return False
    for r in ROBOTS:
        if not _npz_valid(pdir / "clean" / f"{r}.npz"):
            return False
        if not (rdir / r / "mocap.csv").exists() or not (rdir / r / "uwb_range.csv").exists():
            return False
    for deg, r in REQUIRED_DEGS:
        p = pdir / "degradations" / deg / f"{r}.npz"
        if not _npz_valid(p):
            return False
        if (deg, r) in REQUIRED_SIDECARS and not _npy_valid(p.with_suffix(".gt_clean.npy")):
            return False
    return True


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (2 ** 20)


def prune_leftover_bags(seq_dir: Path) -> float:
    freed_mb = 0.0
    if not seq_dir.exists():
        return freed_mb
    for bag in list(seq_dir.rglob("*.bag")):
        if bag.is_file():
            freed_mb += bag.stat().st_size / (2 ** 20)
            bag.unlink(missing_ok=True)
    return freed_mb


def backup_sequence_to_drive(seq: str, raw_root: Path, proc_root: Path, drive_cache: Path) -> dict:
    if not drive_cache.parent.exists():
        return {"backed_up": False, "reason": "drive_root_missing"}
    free_gib = shutil.disk_usage(drive_cache.parent).free / (2 ** 30)
    if free_gib < 1.0:
        return {"backed_up": False, "reason": f"drive_low_space_{free_gib:.2f}GiB"}
    dst_proc = drive_cache / "processed" / seq
    dst_raw = drive_cache / "raw_csv" / seq
    shutil.copytree(proc_root / seq, dst_proc, dirs_exist_ok=True)
    _mirror_raw_csvs(seq, raw_root, drive_cache)
    return {
        "backed_up": True,
        "drive_proc_mb": round(dir_size_mb(dst_proc), 2),
        "drive_raw_csv_mb": round(dir_size_mb(dst_raw), 2),
        "drive_free_gib_after": round(shutil.disk_usage(drive_cache.parent).free / (2 ** 30), 2),
    }


def download_with_progress(url: str, zip_path: Path, expected_mb: float, resume: bool = False) -> float:
    cmd = ["curl", "-fLsS", "--retry", "5", "--retry-delay", "5"]
    if resume and zip_path.exists():
        cmd.extend(["-C", "-"])
    cmd.extend(["-o", str(zip_path), url])

    stop_evt = threading.Event()
    t0 = time.time()

    def _monitor():
        while not stop_evt.wait(30.0):
            if zip_path.exists():
                got_mb = zip_path.stat().st_size / 1e6
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"    [dl] {got_mb:7.1f} / ~{expected_mb:.1f} MB ({got_mb/dt:5.1f} MB/s avg, {dt:5.0f}s)",
                    flush=True,
                )

    th = threading.Thread(target=_monitor, daemon=True)
    th.start()
    try:
        subprocess.run(cmd, check=True)
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
    return time.time() - t0


def download_and_verify_zip(seq: str, entry: dict, raw_root: Path, max_attempts: int = 2) -> dict:
    url = entry["download_url"]
    expected_md5 = entry["supplied_md5"].lower()
    expected_mb = float(entry["size_mb"])
    zip_path = raw_root / f"{seq}.zip"
    raw_root.mkdir(parents=True, exist_ok=True)

    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            use_resume = (attempt == 1 and zip_path.exists())
            print(f"  [DOWNLOAD] attempt {attempt}/{max_attempts}: {seq}.zip ({expected_mb:.2f} MB) ...", flush=True)
            try:
                dl_s = download_with_progress(url, zip_path, expected_mb, resume=use_resume)
            except subprocess.CalledProcessError:
                if use_resume:
                    print("    [dl] resume failed, retrying fresh download ...", flush=True)
                    zip_path.unlink(missing_ok=True)
                    dl_s = download_with_progress(url, zip_path, expected_mb, resume=False)
                else:
                    raise
            actual_bytes = zip_path.stat().st_size
            t_md5 = time.time()
            actual_md5 = md5_file(zip_path)
            md5_s = time.time() - t_md5
            rate = (actual_bytes / 1e6) / max(dl_s, 1e-3)
            print(
                f"  [MD5] actual={actual_md5} expected={expected_md5} "
                f"({actual_bytes/1e6:.1f} MB in {dl_s:.1f}s = {rate:.1f} MB/s; md5 {md5_s:.1f}s)",
                flush=True,
            )
            if actual_md5 == expected_md5:
                return {
                    "ok": True,
                    "attempts": attempt,
                    "zip_bytes": actual_bytes,
                    "actual_md5": actual_md5,
                    "expected_md5": expected_md5,
                    "download_s": round(dl_s, 2),
                    "download_mb_s": round(rate, 2),
                    "md5_s": round(md5_s, 2),
                }
            last_err = f"md5_mismatch: actual={actual_md5} expected={expected_md5}"
            print(f"  [MD5 FAIL] {last_err}; deleting zip.", flush=True)
            zip_path.unlink(missing_ok=True)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"  [DOWNLOAD FAIL] attempt {attempt}: {last_err}", flush=True)
            zip_path.unlink(missing_ok=True)
    return {
        "ok": False,
        "attempts": max_attempts,
        "expected_md5": expected_md5,
        "error": last_err,
    }


def extract_zip_like_02c(seq: str, zip_path: Path, raw_root: Path) -> float:
    t0 = time.time()
    seq_dir = raw_root / seq
    with zipfile.ZipFile(zip_path, "r") as zf:
        tops = {Path(n).parts[0] for n in zf.namelist() if n.strip() and Path(n).parts}
        if seq in tops:
            zf.extractall(raw_root)
        else:
            seq_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(seq_dir)
    return time.time() - t0


def check_prefusion_streams(seq_dir: Path, cal_frac: float = 0.25, stride: int = 3) -> dict:
    missing = []
    for r in ROBOTS:
        for fn in ("mocap.csv", "uwb_range.csv"):
            fp = seq_dir / r / fn
            if not fp.exists() or fp.stat().st_size == 0:
                missing.append(f"{r}/{fn}")
        if not (seq_dir / r / "infra1").exists():
            missing.append(f"{r}/infra1")
    if missing:
        return {"ok": False, "reason": f"missing_streams: {missing}"}

    mocap_by_robot = {r: load_mocap(seq_dir, r) for r in ROBOTS}
    t_start, t_end = common_overlap_window(mocap_by_robot)
    if not (np.isfinite(t_start) and np.isfinite(t_end) and t_end > t_start):
        return {"ok": False, "reason": f"empty_overlap: [{t_start}, {t_end}]"}
    t_split = t_start + cal_frac * (t_end - t_start)

    pair_counts, cal_counts, hold_counts = {}, {}, {}
    for r in ROBOTS:
        pairs = pair_stereo_images(seq_dir, r, t_min=t_start, t_max=t_end)[::stride]
        ts = np.array([t for t, _, _ in pairs], dtype=np.float64)
        n_cal = int(np.sum(ts <= t_split))
        n_hold = int(np.sum(ts > t_split))
        pair_counts[r], cal_counts[r], hold_counts[r] = len(pairs), n_cal, n_hold
        if n_cal < 2 or n_hold < 1:
            return {
                "ok": False,
                "reason": f"empty_split_{r}: total={len(pairs)}, cal={n_cal}, hold={n_hold}",
            }

    return {
        "ok": True,
        "t_start": round(float(t_start), 4),
        "t_split": round(float(t_split), 4),
        "t_end": round(float(t_end), 4),
        "duration_s": round(float(t_end - t_start), 2),
        "pair_counts_strided": pair_counts,
        "cal_counts_strided": cal_counts,
        "hold_counts_strided": hold_counts,
    }


def save_and_mirror_manifest(manifest_path: Path, manifest: dict, drive_cache: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    if drive_cache.parent.exists():
        drive_manifest = drive_cache.parent / "task5" / "task5_download_integrity.json"
        drive_manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, drive_manifest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--drive-cache", type=Path, default=Path("/content/drive/MyDrive/p2_v2_results/task5_cache"))
    args = ap.parse_args()

    verify_prereg_hashes()
    catalog_path = PROJECT_ROOT / "audit/miluv_catalog.json"
    unseen_map = load_unseen_catalog(catalog_path)

    for s in args.seqs:
        if s in DEV_SEQS:
            raise RuntimeError(f"Refusing to process development sequence in Task 5: {s}")
        if s not in unseen_map:
            raise RuntimeError(f"Sequence not in preregistered unseen 8: {s}")

    raw_root = PROJECT_ROOT / "data/raw"
    proc_root = PROJECT_ROOT / "data/processed"
    out_dir = PROJECT_ROOT / "results/v2/task5"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "task5_download_integrity.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"sequences": {}}

    mod_02c = load_frozen_02c()
    mod_02c.tqdm = _CompactTqdm
    orig_align_and_save = mod_02c.align_and_save

    for idx, seq in enumerate(args.seqs, 1):
        entry = unseen_map[seq]
        t_seq0 = time.time()
        print(f"\n=== [{idx}/{len(args.seqs)}] {seq} (id={entry['id']}, {float(entry['size_mb']):.2f} MB) ===", flush=True)

        # Sync/validate any partial outputs before deciding whether to run
        n_valid, n_restored = sync_and_validate_partial_proc(seq, proc_root, args.drive_cache)
        if n_valid or n_restored:
            print(f"  [PARTIAL CACHE] valid={n_valid}/10 (restored_from_drive={n_restored})", flush=True)

        seq_dir = raw_root / seq
        if is_fully_processed(seq, raw_root, proc_root):
            mod_02c.prune_heavy_raw(seq_dir)
            freed = prune_leftover_bags(seq_dir)
            print(f"  [ALREADY COMPLETE] {seq} (bags freed={freed:.1f} MB) -> verifying Drive backup.", flush=True)
            rec = manifest["sequences"].get(seq, {"seq": seq, "status": "ok"})
            rec["status"] = "ok"
            rec["raw_pruned_mb"] = round(dir_size_mb(seq_dir), 2)
            rec["processed_mb"] = round(dir_size_mb(proc_root / seq), 2)
            rec["drive_backup"] = backup_sequence_to_drive(seq, raw_root, proc_root, args.drive_cache)
            manifest["sequences"][seq] = rec
            save_and_mirror_manifest(manifest_path, manifest, args.drive_cache)
            continue

        free_gib = shutil.disk_usage(raw_root if raw_root.exists() else PROJECT_ROOT).free / (2 ** 30)
        size_gib = float(entry["size_mb"]) / 1024.0
        min_need_gib = max(35.0, 3.5 * size_gib)
        print(f"  [DISK] /content free={free_gib:.1f} GiB (need >= {min_need_gib:.1f} GiB)", flush=True)
        if free_gib < min_need_gib:
            raise RuntimeError(f"Insufficient disk space for {seq}: {free_gib:.1f} GiB < {min_need_gib:.1f} GiB")

        zip_path = raw_root / f"{seq}.zip"
        prev_rec = manifest["sequences"].get(seq, {})
        rec = {
            **prev_rec,
            "seq": seq,
            "figshare_id": entry["id"],
            "catalog_size_mb": float(entry["size_mb"]),
            "supplied_md5": entry["supplied_md5"].lower(),
            "status": "pending",
        }

        try:
            if not (seq_dir / "ifo001" / "infra1").exists():
                dl_info = download_and_verify_zip(seq, entry, raw_root, max_attempts=2)
                rec["download"] = dl_info
                if not dl_info["ok"]:
                    rec["status"] = "excluded_md5_or_download"
                    manifest["sequences"][seq] = rec
                    save_and_mirror_manifest(manifest_path, manifest, args.drive_cache)
                    continue

                print(f"  [EXTRACT] {zip_path.name} ...", flush=True)
                ext_s = extract_zip_like_02c(seq, zip_path, raw_root)
                zip_path.unlink(missing_ok=True)
                peak_raw_mb = dir_size_mb(seq_dir)
                free_post_ext = shutil.disk_usage(raw_root).free / (2 ** 30)
                rec["extract_s"] = round(ext_s, 2)
                rec["raw_unpruned_mb"] = round(peak_raw_mb, 2)
                rec["free_gib_after_extract"] = round(free_post_ext, 2)
                print(
                    f"  [EXTRACTED] {peak_raw_mb:.1f} MB in {ext_s:.1f}s (zip deleted; /content free={free_post_ext:.1f} GiB)",
                    flush=True,
                )
            else:
                print(f"  [RAW PRESENT] skipping download/extract for {seq_dir}", flush=True)
                rec.setdefault("raw_unpruned_mb", round(dir_size_mb(seq_dir), 2))

            stream_info = check_prefusion_streams(seq_dir, cal_frac=0.25, stride=3)
            rec["stream_check"] = stream_info
            if not stream_info["ok"]:
                print(f"  [EXCLUDED STREAM FAIL] {stream_info['reason']}", flush=True)
                rec["status"] = "excluded_stream_integrity"
                mod_02c.prune_heavy_raw(seq_dir)
                prune_leftover_bags(seq_dir)
                manifest["sequences"][seq] = rec
                save_and_mirror_manifest(manifest_path, manifest, args.drive_cache)
                continue
            print(
                f"  [STREAMS OK] dur={stream_info['duration_s']:.1f}s "
                f"pairs={stream_info['pair_counts_strided']} cal={stream_info['cal_counts_strided']} hold={stream_info['hold_counts_strided']}",
                flush=True,
            )

            # Mirror lightweight CSVs before VO starts
            _mirror_raw_csvs(seq, raw_root, args.drive_cache)

            # In-memory hook: mirror each completed .npz (+ .gt_clean.npy + metadata.json) immediately to Drive
            def _align_and_save_ckpt(vo_out, pos_gt, t_split, out_path, sidecar=None, _seq=seq):
                rmse = orig_align_and_save(vo_out, pos_gt, t_split, out_path, sidecar=sidecar)
                _mirror_proc_file(out_path, proc_root, args.drive_cache)
                sc_path = out_path.with_suffix(".gt_clean.npy")
                if sc_path.exists():
                    _mirror_proc_file(sc_path, proc_root, args.drive_cache)
                meta_path = proc_root / _seq / "metadata.json"
                if meta_path.exists():
                    _mirror_proc_file(meta_path, proc_root, args.drive_cache)
                print(f"    [drive-ckpt] saved {out_path.relative_to(proc_root)}", flush=True)
                return rmse

            mod_02c.align_and_save = _align_and_save_ckpt

            t_vo = time.time()
            mod_02c.process_sequence(
                seq,
                catalog_path=catalog_path,
                raw_root=raw_root,
                proc_root=proc_root,
                cal_frac=0.25,
                stride=3,
                include_depth_fog=True,
                prune_raw=True,
            )
            vo_s = time.time() - t_vo
            rec["vo_extract_and_prune_s"] = round(vo_s, 2)
            rec["vo_workers"] = 1

            if not is_fully_processed(seq, raw_root, proc_root):
                rec["status"] = "excluded_incomplete_outputs"
            else:
                mod_02c.prune_heavy_raw(seq_dir)
                bags_freed = prune_leftover_bags(seq_dir)
                rec["status"] = "ok"
                rec["bags_freed_mb"] = round(bags_freed, 2)
                rec["raw_pruned_mb"] = round(dir_size_mb(seq_dir), 2)
                rec["processed_mb"] = round(dir_size_mb(proc_root / seq), 2)
                rec["drive_backup"] = backup_sequence_to_drive(seq, raw_root, proc_root, args.drive_cache)
                free_post = shutil.disk_usage(raw_root).free / (2 ** 30)
                print(
                    f"  [OK] {seq} in {time.time()-t_seq0:.1f}s (VO={vo_s:.1f}s) | "
                    f"bags_freed={bags_freed:.1f} MB | pruned_raw={rec['raw_pruned_mb']:.2f} MB | "
                    f"processed={rec['processed_mb']:.2f} MB | /content free={free_post:.1f} GiB | "
                    f"drive={rec['drive_backup']}",
                    flush=True,
                )
        except Exception as exc:
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-1500:]
            print(f"  [ERROR] {seq}: {rec['error']}", flush=True)
            zip_path.unlink(missing_ok=True)
            if seq_dir.exists():
                mod_02c.prune_heavy_raw(seq_dir)
                prune_leftover_bags(seq_dir)

        rec["total_s"] = round(time.time() - t_seq0, 2)
        manifest["sequences"][seq] = rec
        save_and_mirror_manifest(manifest_path, manifest, args.drive_cache)

    print("\n=== SUMMARY OF MANIFEST ===", flush=True)
    for s, r in sorted(manifest["sequences"].items()):
        vo_t = r.get("vo_extract_and_prune_s", r.get("vo_extract_s", 0))
        print(
            f"  {s:<24} status={r['status']:<26} total={r.get('total_s', 0):6.1f}s "
            f"vo={vo_t:6.1f}s pruned={r.get('raw_pruned_mb', 0):6.2f}MB"
        )
    print(f"/content free now: {shutil.disk_usage(raw_root).free / (2 ** 30):.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
