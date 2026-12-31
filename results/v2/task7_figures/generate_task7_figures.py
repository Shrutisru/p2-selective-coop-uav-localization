#!/usr/bin/env python3
"""Task 7: Publication-ready figures strictly from saved CSVs.

Inputs (read-only):
  - results/v2/task3/task3_seq_stats.csv              (dev n=8, NOT confirmatory)
  - results/v2/task3/task3_key_methods_by_cond.csv    (dev n=8, dynamic schema check)
  - results/v2/task5/task5_confirmatory_stats.csv     (unseen n=8, prereg-task5-v1)
  - results/v2/task5/task5_condition_means.csv        (unseen n=8, prereg-task5-v1)
  - results/v2/task6_dev_vs_unseen/per_sequence_all16_descriptive.csv
  - results/v2/task6_dev_vs_unseen/task5_cond_gap_diag.csv

Outputs (exclusively under results/v2/task7_figures/):
  - fig1_forest_confirmatory_vs_dev.{png,pdf}
  - fig2_forest_task3_dev_ablations.{png,pdf}
  - fig3_slope_dev_vs_unseen_key_pairs.{png,pdf}
  - fig4_slope_all5_methods_profiles.{png,pdf}
  - fig5_heatmap_unseen_conditions.{png,pdf}
  - fig6_heatmap_dev_vs_unseen_and_gaps.{png,pdf}
  - task7_figures_manifest.csv
  - TASK7_FIGURES_MANIFEST.md

Zero reruns, zero tuning, zero new p-values, zero new bootstrap CIs.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# results/v2/task7_figures/generate_task7_figures.py -> repo root is parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent

METHODS = [
    "v4-NoRec",
    "Safe-Sel v4 (Full)",
    "Soft-Weighted +AsymGate +Het",
    "Equal+AsymGate (NoVis)",
    "Independent VO",
]
METHOD_SHORT = {
    "v4-NoRec": "v4-NoRec*",
    "Safe-Sel v4 (Full)": "v4 Full",
    "Soft-Weighted +AsymGate +Het": "Soft+Gate\n+Het",
    "Equal+AsymGate (NoVis)": "Chi2+Gate\n(NoVis)",
    "Independent VO": "Indep.\nVO",
}
METHOD_SHORT_1L = {
    "v4-NoRec": "v4-NoRec",
    "Safe-Sel v4 (Full)": "v4 Full",
    "Soft-Weighted +AsymGate +Het": "Soft+Gate+Het",
    "Equal+AsymGate (NoVis)": "Chi2+Gate",
    "Independent VO": "Indep. VO",
}
METHOD_ALIASES = {
    "v4-NoRec": "v4-NoRec",
    "v4 - Recovery Window": "v4-NoRec",
    "Safe-Sel v4 (Full)": "Safe-Sel v4 (Full)",
    "v4 Full": "Safe-Sel v4 (Full)",
    "Soft-Weighted +AsymGate +Het": "Soft-Weighted +AsymGate +Het",
    "Soft+Gate+Het": "Soft-Weighted +AsymGate +Het",
    "Equal+AsymGate (NoVis)": "Equal+AsymGate (NoVis)",
    "Chi2+Gate": "Equal+AsymGate (NoVis)",
    "Equal+AsymGate (NoVis) [Chi2+Gate]": "Equal+AsymGate (NoVis)",
    "Independent VO": "Independent VO",
}
WIDE_MAP = {
    "v4NoRec": "v4-NoRec",
    "v4Full": "Safe-Sel v4 (Full)",
    "SoftGH": "Soft-Weighted +AsymGate +Het",
    "Chi2G": "Equal+AsymGate (NoVis)",
    "Indep": "Independent VO",
}

ALL_CONDS = [
    "clean",
    "clean+uwb_nlos10",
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
COND_LABEL = {
    "clean": "Clean (sanity)",
    "clean+uwb_nlos10": "Clean + UWB NLOS 10% (sanity)",
    "severe_fog": "Severe Fog",
    "depth_fog": "Depth Fog",
    "mild_fog_lowlight": "Mild Fog + Low Light",
    "motion_blur": "Motion Blur",
    "intermittent_fog": "Intermittent Fog",
    "camera_blackout": "Camera Blackout",
    "two_agent_fog": "Two-Agent Fog (ifo002+003)",
    "severe_fog+uwb_nlos10": "Severe Fog + UWB NLOS 10%",
    "severe_fog+uwb_nlos_burst": "Severe Fog + UWB Burst",
}
SEQ_SHORT = {
    "cirObstacles_3_random_0": "cirObs_r0",
    "cir_3_random3_0": "cir_r3_0",
    "default_3_movingTriangle_0b": "def_movTri_0b",
    "default_3_random_0": "def_rand_0",
    "default_3_random_0b": "def_rand_0b",
    "default_3_zigzag_0": "def_zig_0",
    "noAprilTags_3_random3_2b": "noTag_r3_2b",
    "oneTagPerRobot_3_random_0": "oneTag_r0",
    "cir_3_random3_1": "cir_r3_1",
    "cir_3_random3_2": "cir_r3_2",
    "default_3_random2_0": "def_r2_0",
    "default_3_random3_0b": "def_r3_0b",
    "default_3_random3_1": "def_r3_1",
    "default_3_random3_2": "def_r3_2",
    "default_3_zigzag_1": "def_zig_1",
    "default_3_zigzag_2": "def_zig_2",
}

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"       # favors A (lower) / confirmed win
C_VERM = "#D55E00"       # favors B / reversed significant
C_GREEN = "#009E73"      # cir* family
C_PURPLE = "#CC79A7"     # special geometry dev seqs
C_SLATE = "#5C6F84"      # dev cohort hollow marker
C_DARK = "#333333"       # unseen n.s. / summary mean
C_LIGHT_GRAY = "#D9DEE3"
C_GRID = "#E5E8EC"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_repo() -> tuple[str, int]:
    head = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    diff_tracked = subprocess.check_output(
        ["git", "diff", "--name-only"], cwd=PROJECT_ROOT, text=True
    ).strip()
    if diff_tracked:
        raise RuntimeError(f"Tracked files are modified:\n{diff_tracked}")
    prereg = (PROJECT_ROOT / "results/v2/PREREGISTRATION.md").read_text(encoding="utf-8")
    sec7 = prereg.split("## 7.")[1]
    checked = 0
    for line in sec7.splitlines():
        if line.startswith("| `") and "` |" in line:
            parts = [x.strip().strip("`") for x in line.strip("|").split("|")]
            if len(parts) == 2 and len(parts[1]) == 64:
                rel, exp = parts
                if sha256_file(PROJECT_ROOT / rel) != exp:
                    raise RuntimeError(f"Frozen SHA-256 mismatch: {rel}")
                checked += 1
    assert checked == 8, f"Expected 8 locked hashes, checked {checked}"
    return head, checked


def save_fig(fig: plt.Figure, stem: str, manifest: list[dict], title: str, cohorts: str, sources: str, caption: str) -> None:
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    manifest.append({
        "figure": stem,
        "title": title,
        "cohorts": cohorts,
        "sources": sources,
        "png_file": png_path.name,
        "pdf_file": pdf_path.name,
        "png_kb": round(png_path.stat().st_size / 1024.0, 1),
        "pdf_kb": round(pdf_path.stat().st_size / 1024.0, 1),
        "png_sha256_16": sha256_file(png_path)[:16],
        "caption": caption,
    })
    print(f"  [SAVED] {png_path.name} ({png_path.stat().st_size/1024:.1f} KB) + {pdf_path.name}", flush=True)


def repel_y(vals: np.ndarray, y_lo: float, y_hi: float, min_gap: float) -> np.ndarray:
    """Deterministic vertical label separation preserving sort order."""
    n = len(vals)
    if n <= 1:
        return vals.copy()
    order = np.argsort(vals)
    pos = vals[order].astype(np.float64).copy()
    span = y_hi - y_lo
    gap = min(min_gap, span / max(n - 1, 1) * 0.96)
    pos = np.clip(pos, y_lo, y_hi)
    # Forward pass
    for i in range(1, n):
        if pos[i] < pos[i - 1] + gap:
            pos[i] = pos[i - 1] + gap
    # Shift down if overflowed top
    overflow = pos[-1] - y_hi
    if overflow > 0:
        pos -= overflow
    # Backward pass
    for i in range(n - 2, -1, -1):
        if pos[i] > pos[i + 1] - gap:
            pos[i] = pos[i + 1] - gap
    # Shift up if underflowed bottom
    underflow = y_lo - pos[0]
    if underflow > 0:
        pos += underflow
    out = np.empty_like(vals, dtype=np.float64)
    out[order] = np.clip(pos, y_lo, y_hi)
    return out


def seq_family_color(seq: str) -> tuple[str, str]:
    if seq.startswith("cir_") or seq.startswith("cirObstacles"):
        return C_GREEN, "cir* / cirObstacles*"
    if "zigzag" in seq:
        return C_VERM, "default_*zigzag*"
    if seq.startswith("default_3_random"):
        return C_BLUE, "default_*random*"
    return C_PURPLE, "movingTriangle / Tag variants"


def load_dev_cond_matrix(path: Path) -> tuple[pd.DataFrame | None, str]:
    """Dynamically parse task3_key_methods_by_cond.csv (long or wide) for mean AggRMSE."""
    if not path.exists():
        return None, f"missing: {path.name}"
    df = pd.read_csv(path)
    cols = list(df.columns)
    print(f"[SCHEMA] {path.name} ({len(df)} rows): {cols}", flush=True)

    cond_col = next((c for c in ["cond", "condition"] if c in cols), None)
    if cond_col is None:
        return None, f"no cond column in {path.name}"

    if "method" in cols:
        agg_col = next((c for c in ["agg_rmse", "AggRMSE", "agg_rmse_mean"] if c in cols), None)
        if agg_col is None:
            return None, f"no agg_rmse column in {path.name}"
        d = df.copy()
        d["_cond"] = d[cond_col].astype(str).str.strip()
        d["_method"] = d["method"].astype(str).map(lambda x: METHOD_ALIASES.get(x.strip(), x.strip()))
        d["_val"] = pd.to_numeric(d[agg_col], errors="coerce")
        piv = d[d["_method"].isin(METHODS)].pivot_table(
            index="_cond", columns="_method", values="_val", aggfunc="mean"
        )
        piv = piv.reindex(index=ALL_CONDS, columns=METHODS)
        n_valid = int(np.isfinite(piv.to_numpy(dtype=float)).sum())
        return piv, f"long-format {path.name} ({agg_col}, {n_valid}/55 cells populated)"

    # Wide format fallback (e.g., v4NoRec_Agg, v4Full_Agg, ...)
    wide_cols = {f"{pfx}_Agg": m for pfx, m in WIDE_MAP.items() if f"{pfx}_Agg" in cols}
    if wide_cols:
        mat = {}
        for col_name, mname in wide_cols.items():
            mat[mname] = df.groupby(df[cond_col].astype(str).str.strip())[col_name].mean()
        piv = pd.DataFrame(mat).reindex(index=ALL_CONDS, columns=METHODS)
        n_valid = int(np.isfinite(piv.to_numpy(dtype=float)).sum())
        return piv, f"wide-format {path.name} (*_Agg, {n_valid}/55 cells populated)"

    # Alternate wide format: raw method names as columns
    direct_cols = {c: METHOD_ALIASES[c.strip()] for c in cols if c.strip() in METHOD_ALIASES}
    if len(direct_cols) >= 3:
        mat = {}
        for col_name, mname in direct_cols.items():
            mat[mname] = pd.to_numeric(df[col_name], errors="coerce").groupby(
                df[cond_col].astype(str).str.strip()
            ).mean()
        piv = pd.DataFrame(mat).reindex(index=ALL_CONDS, columns=METHODS)
        n_valid = int(np.isfinite(piv.to_numpy(dtype=float)).sum())
        return piv, f"direct-wide {path.name} ({n_valid}/55 cells populated)"

    return None, f"unrecognized schema in {path.name}: {cols}"


def _seq_diffs_array(df16: pd.DataFrame, cohort: str, ma: str, mb: str, metric: str) -> np.ndarray:
    sub = df16[df16["cohort"] == cohort]
    da = sub[sub["method"] == ma].set_index("seq")[metric]
    db = sub[sub["method"] == mb].set_index("seq")[metric]
    common = sorted(set(da.index) & set(db.index))
    return (da.reindex(common) - db.reindex(common)).to_numpy(dtype=np.float64)


def _draw_forest_pair_panel(
    ax: plt.Axes,
    entries: list[dict],
    xlim: tuple[float, float],
    xlabel: str,
    title: str,
    show_header: bool = True,
) -> None:
    """Draw paired dev (hollow) vs unseen (solid) rows with right-aligned stats table."""
    n = len(entries)
    y_centers = np.arange(n)[::-1].astype(np.float64)
    offset = 0.19
    rng = np.random.default_rng(17)

    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=0.95, zorder=1)
    ax.grid(axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.62, n - 0.38)
    ax.set_yticks(y_centers)
    ax.set_yticklabels([e["label"] for e in entries], fontsize=8.8)
    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_title(title, loc="left", pad=10, fontsize=10.2)

    # Subtle alternating group shading
    for i, yc in enumerate(y_centers):
        if i % 2 == 1:
            ax.axhspan(yc - 0.48, yc + 0.48, color="#F6F8FA", zorder=0)

    # Column header for right-side stats table
    tx = 1.02
    if show_header:
        ax.text(
            tx, 1.015,
            "Cohort  Mean [95% Boot CI]        W/L   p_exact / p_holm",
            transform=ax.transAxes,
            fontsize=7.3,
            fontfamily="DejaVu Sans Mono",
            fontweight="bold",
            color="#333333",
            ha="left", va="bottom", clip_on=False,
        )

    for yc, e in zip(y_centers, entries):
        # --- Dev n=8 (top sub-row, hollow slate circle) ---
        yd = yc + offset
        d_dev = e["dev_seq_diffs"]
        jit_d = rng.uniform(-0.045, 0.045, size=len(d_dev))
        ax.scatter(
            d_dev, np.full_like(d_dev, yd) + jit_d,
            s=14, color=C_SLATE, alpha=0.28, linewidths=0.0, zorder=2,
        )
        ax.errorbar(
            e["dev_mean"], yd,
            xerr=[[e["dev_mean"] - e["dev_lo"]], [e["dev_hi"] - e["dev_mean"]]],
            fmt="o", markersize=5.8, markerfacecolor="white", markeredgecolor=C_SLATE,
            markeredgewidth=1.4, ecolor=C_SLATE, elinewidth=1.45, capsize=3.2, capthick=1.1,
            zorder=3,
        )
        dev_txt = (
            f"Dev8   {e['dev_mean']:+.3f} [{e['dev_lo']:+.3f},{e['dev_hi']:+.3f}]  "
            f"{e['dev_w']}/{e['dev_l']}   {e['dev_p']:.4f} / no Holm"
        )
        ax.text(
            tx, yd, dev_txt,
            transform=ax.get_yaxis_transform(),
            fontsize=6.9, fontfamily="DejaVu Sans Mono", color=C_SLATE,
            ha="left", va="center", clip_on=False,
        )

        # --- Unseen n=8 confirmatory (bottom sub-row, filled diamond/square) ---
        yu = yc - offset
        if e["unseen_sig"]:
            col = C_BLUE if e["unseen_mean"] < 0 else C_VERM
            marker = "D"
            fw = "bold"
        else:
            col = C_DARK
            marker = "s"
            fw = "normal"

        d_uns = e["unseen_seq_diffs"]
        jit_u = rng.uniform(-0.045, 0.045, size=len(d_uns))
        ax.scatter(
            d_uns, np.full_like(d_uns, yu) + jit_u,
            s=14, color=col, alpha=0.30, linewidths=0.0, zorder=2,
        )
        ax.errorbar(
            e["unseen_mean"], yu,
            xerr=[[e["unseen_mean"] - e["unseen_lo"]], [e["unseen_hi"] - e["unseen_mean"]]],
            fmt=marker, markersize=6.0, markerfacecolor=col, markeredgecolor="white",
            markeredgewidth=0.6, ecolor=col, elinewidth=1.8, capsize=3.4, capthick=1.3,
            zorder=4,
        )
        sig_tag = " *" if e["unseen_sig"] else ""
        uns_txt = (
            f"Uns8   {e['unseen_mean']:+.3f} [{e['unseen_lo']:+.3f},{e['unseen_hi']:+.3f}]  "
            f"{e['unseen_w']}/{e['unseen_l']}   {e['unseen_p']:.4f} / {e['unseen_ph']:.4f}{sig_tag}"
        )
        ax.text(
            tx, yu, uns_txt,
            transform=ax.get_yaxis_transform(),
            fontsize=6.9, fontfamily="DejaVu Sans Mono", color=col, fontweight=fw,
            ha="left", va="center", clip_on=False,
        )


def build_fig1_forest_confirmatory_vs_dev(
    df_t3: pd.DataFrame, df_t5: pd.DataFrame, df16: pd.DataFrame, manifest: list[dict]
) -> None:
    """Fig 1: Paired-difference forest plot (v4-NoRec vs comparators; Dev n=8 vs Unseen n=8)."""
    t3_map = df_t3.set_index("test_id")
    t5_map = df_t5.set_index(["metric", "method_b"])

    def pack(label: str, t3_id: str, t5_key: tuple[str, str], metric16: str, mb: str) -> dict:
        r3 = t3_map.loc[t3_id]
        r5 = t5_map.loc[t5_key]
        return {
            "label": label,
            "dev_mean": float(r3["mean_diff_a_minus_b"]),
            "dev_lo": float(r3["boot_mean_ci_lo"]),
            "dev_hi": float(r3["boot_mean_ci_hi"]),
            "dev_w": int(r3["wins_a_lt_b"]),
            "dev_l": int(r3["losses_a_gt_b"]),
            "dev_p": float(r3["p_raw_exact"]),
            "unseen_mean": float(r5["mean_diff"]),
            "unseen_lo": float(r5["ci95_lo"]),
            "unseen_hi": float(r5["ci95_hi"]),
            "unseen_w": int(r5["wins"]),
            "unseen_l": int(r5["losses"]),
            "unseen_p": float(r5["p_exact"]),
            "unseen_ph": float(r5["p_holm"]),
            "unseen_sig": bool(r5["sig_005"]),
            "dev_seq_diffs": _seq_diffs_array(df16, "dev", "v4-NoRec", mb, metric16),
            "unseen_seq_diffs": _seq_diffs_array(df16, "unseen", "v4-NoRec", mb, metric16),
        }

    prim_entries = [
        pack("vs. Safe-Sel v4 (Full)", "PH1_v4NoRec_vs_v4Full_AggRMSE", ("agg_rmse", "Safe-Sel v4 (Full)"), "agg_rmse", "Safe-Sel v4 (Full)"),
        pack("vs. Soft+Gate+Het", "PH2_v4NoRec_vs_SoftGateHet_AggRMSE", ("agg_rmse", "Soft-Weighted +AsymGate +Het"), "agg_rmse", "Soft-Weighted +AsymGate +Het"),
        pack("vs. Chi2+Gate (NoVis)", "PH3_v4NoRec_vs_Chi2Gate_AggRMSE", ("agg_rmse", "Equal+AsymGate (NoVis)"), "agg_rmse", "Equal+AsymGate (NoVis)"),
        pack("vs. Independent VO", "PH4_v4NoRec_vs_IndepVO_AggRMSE", ("agg_rmse", "Independent VO"), "agg_rmse", "Independent VO"),
    ]
    sec_pr3 = [
        pack("vs. Soft+Gate+Het\n(|PR3 − 1|)", "PH5_v4NoRec_vs_SoftGateHet_absPR3m1", ("abs_pr3_err", "Soft-Weighted +AsymGate +Het"), "abs_pr3_err", "Soft-Weighted +AsymGate +Het"),
    ]
    sec_cf = [
        pack("vs. Soft+Gate+Het\n(cf_iso_leak_rmse)", "PH6_v4NoRec_vs_SoftGateHet_cfIso", ("cf_iso_leak_rmse", "Soft-Weighted +AsymGate +Het"), "cf_iso_leak_rmse", "Soft-Weighted +AsymGate +Het"),
    ]

    fig = plt.figure(figsize=(11.8, 7.3))
    gs = gridspec.GridSpec(3, 1, height_ratios=[3.6, 1.15, 1.15], hspace=0.58)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])

    _draw_forest_pair_panel(
        ax0, prim_entries, xlim=(-0.56, 0.20),
        xlabel="Mean sequence difference: AggRMSE(v4-NoRec) − AggRMSE(Comparator) [m]   (← favors v4-NoRec | favors Comparator →)",
        title="A. Primary Family — AggRMSE (Unseen Holm k = 4; Dev post-hoc, no Holm)",
        show_header=True,
    )
    _draw_forest_pair_panel(
        ax1, sec_pr3, xlim=(-2.50, 0.15),
        xlabel="Mean sequence difference: |PR3 − 1|(v4-NoRec) − |PR3 − 1|(Soft+Gate+Het)   (← favors v4-NoRec)",
        title="B. Secondary Family — Path-Length Error |PR3 − 1| (Unseen Holm k = 2; Dev post-hoc, no Holm)",
        show_header=False,
    )
    _draw_forest_pair_panel(
        ax2, sec_cf, xlim=(-0.18, 0.30),
        xlabel="Mean sequence difference: cf_iso_leak_rmse(v4-NoRec) − cf_iso_leak_rmse(Soft+Gate+Het) [m]   (favors Soft+Gate+Het →)",
        title="C. Secondary Family — Counterfactual Peer Isolation Leakage (Unseen Holm k = 2; Dev post-hoc, no Holm)",
        show_header=False,
    )

    legend_handles = [
        mlines.Line2D([], [], color=C_SLATE, marker="o", mfc="white", mec=C_SLATE, mew=1.4, markersize=6, lw=1.4,
                      label="Dev (n = 8, NOT confirmatory; v4-NoRec post-hoc, dev-chosen)"),
        mlines.Line2D([], [], color=C_BLUE, marker="D", mfc=C_BLUE, mec="white", markersize=6.5, lw=1.7,
                      label="Unseen (n = 8, prereg-task5-v1): p_holm < 0.05 favors v4-NoRec"),
        mlines.Line2D([], [], color=C_VERM, marker="D", mfc=C_VERM, mec="white", markersize=6.5, lw=1.7,
                      label="Unseen (n = 8, prereg-task5-v1): p_holm < 0.05 favors comparator (REVERSED)"),
        mlines.Line2D([], [], color=C_DARK, marker="s", mfc=C_DARK, mec="white", markersize=6.0, lw=1.7,
                      label="Unseen (n = 8, prereg-task5-v1): n.s. (p_holm ≥ 0.05)"),
        mlines.Line2D([], [], color="#777777", marker="o", linestyle="None", alpha=0.35, markersize=4.5,
                      label="Individual sequence paired differences (8 dots/row)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, 0.945),
        ncol=2, frameon=True, fontsize=7.6, columnspacing=1.6,
    )
    fig.suptitle(
        "Paired-Difference Forest Plot: v4-NoRec vs. Comparators (Dev n = 8 Post-Hoc vs. Unseen n = 8 Confirmatory)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    caption = (
        "Cohort note: Unseen cohort (n = 8, tag prereg-task5-v1) shows confirmatory exact two-sided Wilcoxon tests with Holm correction "
        "(* denotes p_holm < 0.05; min achievable p_holm at n=8 is 0.03125 for k=4, 0.015625 for k=2). Development cohort (n = 8, NOT confirmatory) "
        "is shown strictly as exploratory reference; v4-NoRec was post-hoc, chosen on development data (no Holm adjustment). Error bars are saved "
        "95% percentile bootstrap CIs for the mean (B = 10,000, seed = 7, resampling whole sequences). "
        "Sources: task3/task3_seq_stats.csv, task5/task5_confirmatory_stats.csv, task6_dev_vs_unseen/per_sequence_all16_descriptive.csv."
    )
    fig.subplots_adjust(left=0.17, right=0.59, top=0.835, bottom=0.135)
    fig.text(0.02, 0.018, caption, fontsize=7.1, color="#333333", ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#DDDDDD", lw=0.6))

    save_fig(
        fig, "fig1_forest_confirmatory_vs_dev", manifest,
        title="Paired-Difference Forest Plot: v4-NoRec vs. Comparators (Dev n=8 vs. Unseen n=8)",
        cohorts="Dev n=8 (NOT confirmatory, v4-NoRec post-hoc) + Unseen n=8 (confirmatory, prereg-task5-v1)",
        sources="task3/task3_seq_stats.csv; task5/task5_confirmatory_stats.csv; task6_dev_vs_unseen/per_sequence_all16_descriptive.csv",
        caption=caption,
    )


def build_fig2_forest_task3_dev_ablations(df_t3: pd.DataFrame, manifest: list[dict]) -> None:
    """Fig 2: Development-cohort (n=8) Safe-Sel v4 (Full) baselines & exploratory ablations."""
    t3 = df_t3.set_index("test_id")
    left_specs = [
        ("P1: vs. Soft+Gate+Het", "P1_v4_vs_SoftGateHet_AggRMSE", "primary", "#0072B2"),
        ("P2: vs. Chi2+Gate (NoVis)", "P2_v4_vs_Chi2Gate_AggRMSE", "primary", "#0072B2"),
        ("P3: vs. Independent VO", "P3_v4_vs_IndepVO_AggRMSE", "primary", "#0072B2"),
        ("A1: vs. − Cross-Cov Sever", "A1_v4_vs_noCrossCovSever", "ablation", C_SLATE),
        ("A2: vs. − Directional Update", "A2_v4_vs_noDirectional", "ablation", C_SLATE),
        ("A3: vs. − Asym Gate (sym χ²)", "A3_v4_vs_symChi2Gate", "ablation", C_SLATE),
        ("A4: vs. − Recovery Window*", "A4_v4_vs_noRecovery", "ablation_hl", C_VERM),
        ("A5: vs. − Mild-Deg Regime", "A5_v4_vs_noMildDeg", "ablation", C_SLATE),
        ("A6: vs. − Observability Switch", "A6_v4_vs_noObsSwitch", "ablation", C_SLATE),
        ("A7: vs. − Het UWB Noise", "A7_v4_vs_noHetUWB", "ablation", C_SLATE),
        ("AD1: vs. sym 4σ (uncounted)", "AD1_v4_vs_sym4sigGate_uncounted", "diag", "#888888"),
    ]

    fig = plt.figure(figsize=(12.2, 6.7))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.0, 1.0], wspace=0.35, hspace=0.55)
    axL = fig.add_subplot(gs[:, 0])
    axR1 = fig.add_subplot(gs[0, 1])
    axR2 = fig.add_subplot(gs[1, 1])

    # Left panel: AggRMSE comparisons for Safe-Sel v4 (Full)
    y_pos = np.array([12.0, 11.0, 10.0, 8.2, 7.2, 6.2, 5.2, 4.2, 3.2, 2.2, 0.7])
    axL.axvline(0.0, color="#222222", ls="--", lw=0.95, zorder=1)
    axL.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
    axL.axhline(9.1, color="#CCCCCC", lw=0.9, ls="-")
    axL.axhline(1.45, color="#CCCCCC", lw=0.9, ls="-")

    axL.text(-0.44, 12.62, "Primary Baseline Comparisons (Holm k = 3, dev n = 8)", fontsize=8.0, fontweight="bold", color=C_BLUE)
    axL.text(-0.44, 8.75, "Exploratory Ablations (Holm k = 7; min p_holm = 0.0547 — no significance claimed)", fontsize=7.6, fontweight="bold", color=C_SLATE)
    axL.text(-0.44, 1.15, "Uncounted Threshold-Width Diagnostic (outside k = 7)", fontsize=7.6, fontweight="bold", color="#666666")

    for yp, (lbl, tid, grp, col) in zip(y_pos, left_specs):
        r = t3.loc[tid]
        m = float(r["mean_diff_a_minus_b"])
        lo, hi = float(r["boot_mean_ci_lo"]), float(r["boot_mean_ci_hi"])
        w, l_ = int(r["wins_a_lt_b"]), int(r["losses_a_gt_b"])
        pr, ph = float(r["p_raw_exact"]), r["p_holm"]
        mfc = col if grp == "primary" else ("white" if grp != "ablation_hl" else C_VERM)
        mk = "D" if grp == "primary" else ("s" if grp == "diag" else "o")
        axL.errorbar(
            m, yp, xerr=[[m - lo], [hi - m]],
            fmt=mk, markersize=6.0, mfc=mfc, mec=col, mew=1.4,
            ecolor=col, elinewidth=1.6, capsize=3.2, capthick=1.1, zorder=3,
        )
        ph_str = f"{float(ph):.4f}" if pd.notna(ph) else " N/A  "
        note = f"{m:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{l_} p={pr:.4f} ph={ph_str}"
        axL.text(0.165, yp, note, fontsize=6.5, fontfamily="DejaVu Sans Mono", color=col, va="center", ha="left")

    axL.set_yticks(y_pos)
    axL.set_yticklabels([s[0] for s in left_specs], fontsize=8.3)
    axL.set_xlim(-0.46, 0.155)
    axL.set_ylim(-0.1, 13.05)
    axL.set_xlabel("AggRMSE(Safe-Sel v4 Full) − AggRMSE(Comparator) [m]   (← favors Full)")
    axL.set_title("A. AggRMSE — Primary (k=3) & Exploratory Ablations (k=7)", loc="left", pad=8)

    # Right top: S1 |PR3 - 1|
    r_s1 = t3.loc["S1_v4_vs_SoftGateHet_absPR3m1"]
    m1, lo1, hi1 = float(r_s1["mean_diff_a_minus_b"]), float(r_s1["boot_mean_ci_lo"]), float(r_s1["boot_mean_ci_hi"])
    axR1.axvline(0.0, color="#222222", ls="--", lw=0.95)
    axR1.grid(axis="x", color=C_GRID, lw=0.7)
    axR1.errorbar(m1, 0.0, xerr=[[m1 - lo1], [hi1 - m1]], fmt="D", markersize=7.0, color=C_BLUE, ecolor=C_BLUE, elinewidth=1.9, capsize=4)
    axR1.text(m1, 0.28, f"{m1:+.3f} [{lo1:+.3f}, {hi1:+.3f}]\nW/L = {int(r_s1['wins_a_lt_b'])}/{int(r_s1['losses_a_gt_b'])} | p_holm = {float(r_s1['p_holm']):.4f}",
              ha="center", va="bottom", fontsize=7.6, fontfamily="DejaVu Sans Mono", color=C_BLUE)
    axR1.set_yticks([0.0])
    axR1.set_yticklabels(["S1:\nvs. Soft+Gate+Het"])
    axR1.set_xlim(-1.60, 0.18)
    axR1.set_ylim(-0.55, 0.75)
    axR1.set_xlabel("Δ|PR3 − 1|   (← favors Full)")
    axR1.set_title("B. Dev Secondary S1 (Holm k = 2): |PR3 − 1|", loc="left", pad=8)

    # Right bottom: S2 cf_iso_leak_rmse
    r_s2 = t3.loc["S2_v4_vs_SoftGateHet_cfIso"]
    m2, lo2, hi2 = float(r_s2["mean_diff_a_minus_b"]), float(r_s2["boot_mean_ci_lo"]), float(r_s2["boot_mean_ci_hi"])
    axR2.axvline(0.0, color="#222222", ls="--", lw=0.95)
    axR2.grid(axis="x", color=C_GRID, lw=0.7)
    axR2.errorbar(m2, 0.0, xerr=[[m2 - lo2], [hi2 - m2]], fmt="D", markersize=7.0, color=C_VERM, ecolor=C_VERM, elinewidth=1.9, capsize=4)
    axR2.text(m2, 0.28, f"{m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]\nW/L = {int(r_s2['wins_a_lt_b'])}/{int(r_s2['losses_a_gt_b'])} | p_holm = {float(r_s2['p_holm']):.4f}",
              ha="center", va="bottom", fontsize=7.6, fontfamily="DejaVu Sans Mono", color=C_VERM)
    axR2.set_yticks([0.0])
    axR2.set_yticklabels(["S2:\nvs. Soft+Gate+Het"])
    axR2.set_xlim(-0.04, 0.13)
    axR2.set_ylim(-0.55, 0.75)
    axR2.set_xlabel("Δcf_iso_leak_rmse [m]   (favors Soft+Gate+Het →)")
    axR2.set_title("C. Dev Secondary S2 (Holm k = 2): cf_iso_leak", loc="left", pad=8)

    # Make room in axL for inline right text annotations by turning off right-side clipping via bbox
    fig.suptitle(
        "Development Cohort Only (n = 8, NOT Confirmatory): Safe-Sel v4 (Full) Baselines & Exploratory Ablations",
        fontsize=11.6, fontweight="bold", y=0.975,
    )
    caption = (
        "Cohort note: ALL 8 sequences shown here are DEVELOPMENT DATA (NOT confirmatory). Exploratory ablations (A1–A7, Holm k = 7) cannot achieve "
        "p_holm < 0.05 at n = 8 (minimum possible p_holm = 0.0547); effect sizes and 95% bootstrap CIs (B = 10,000, seed = 7) are descriptive only, "
        "with no ablation claimed as a win or strong evidence. *A4 marks the recovery-window ablation that motivated post-hoc v4-NoRec before Task 5 "
        "preregistration (which reversed sign on unseen data). Source: results/v2/task3/task3_seq_stats.csv."
    )
    fig.subplots_adjust(left=0.18, right=0.97, top=0.885, bottom=0.15)
    fig.text(0.02, 0.018, caption, fontsize=7.1, color="#333333", ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#DDDDDD", lw=0.6))

    save_fig(
        fig, "fig2_forest_task3_dev_ablations", manifest,
        title="Task 3 Development-Cohort (n=8) Safe-Sel v4 (Full) Baselines & Exploratory Ablations",
        cohorts="Development cohort ONLY (n=8, NOT confirmatory)",
        sources="task3/task3_seq_stats.csv",
        caption=caption,
    )


def build_fig3_slope_key_pairs(df16: pd.DataFrame, manifest: list[dict]) -> None:
    """Fig 3: 2x3 paired slope charts comparing Dev (n=8) vs Unseen (n=8) on key reversals/drivers."""
    panels = [
        ("agg_rmse", "v4-NoRec", "Safe-Sel v4 (Full)", "AggRMSE (m)\nv4-NoRec vs. Safe-Sel v4 (Full)", "AggRMSE (m)"),
        ("agg_rmse", "v4-NoRec", "Soft-Weighted +AsymGate +Het", "AggRMSE (m)\nv4-NoRec vs. Soft+Gate+Het", "AggRMSE (m)"),
        ("cf_iso_leak_rmse", "v4-NoRec", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse (m)\nv4-NoRec vs. Soft+Gate+Het", "cf_iso_leak_rmse (m)"),
    ]

    # Shared y-limits per column so dev vs unseen shifts are visually honest
    col_ylims = []
    for metric, ma, mb, _, _ in panels:
        vals = df16[df16["method"].isin([ma, mb])][metric].to_numpy(dtype=float)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        pad = 0.09 * (hi - lo)
        col_ylims.append((max(0.0, lo - pad), hi + pad))

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.6), sharex=False, sharey=False)
    for row_i, (cohort, row_tag) in enumerate([
        ("dev", "DEV (n = 8, NOT confirmatory)"),
        ("unseen", "UNSEEN (n = 8, prereg-task5-v1)"),
    ]):
        sub = df16[df16["cohort"] == cohort]
        for col_i, (metric, ma, mb, col_title, ylabel) in enumerate(panels):
            ax = axes[row_i, col_i]
            yl = col_ylims[col_i]
            da = sub[sub["method"] == ma].set_index("seq")[metric].sort_index()
            db = sub[sub["method"] == mb].set_index("seq")[metric].sort_index()
            seqs = list(da.index)
            va = da.to_numpy(dtype=float)
            vb = db.to_numpy(dtype=float)

            n_lt = int(np.sum(va < vb))
            n_gt = int(np.sum(va > vb))

            min_gap = 0.056 * (yl[1] - yl[0])
            la_y = repel_y(va, yl[0] + 0.03 * (yl[1] - yl[0]), yl[1] - 0.03 * (yl[1] - yl[0]), min_gap)
            lb_y = repel_y(vb, yl[0] + 0.03 * (yl[1] - yl[0]), yl[1] - 0.03 * (yl[1] - yl[0]), min_gap)

            for s, y0, y1, ly0, ly1 in zip(seqs, va, vb, la_y, lb_y):
                c = C_BLUE if y0 < y1 else C_VERM
                ax.plot([0.0, 1.0], [y0, y1], color=c, lw=1.35, alpha=0.72, zorder=2)
                ax.scatter([0.0, 1.0], [y0, y1], color=c, s=26, zorder=3, edgecolor="white", linewidth=0.4)
                lbl = SEQ_SHORT[s]
                # Subtle leader lines + labels
                ax.plot([-0.03, -0.09], [y0, ly0], color=c, lw=0.45, alpha=0.45)
                ax.plot([1.03, 1.09], [y1, ly1], color=c, lw=0.45, alpha=0.45)
                ax.text(-0.10, ly0, f"{lbl} ({y0:.2f})", fontsize=6.4, color="#222222", ha="right", va="center")
                ax.text(1.10, ly1, f"({y1:.2f})", fontsize=6.4, color="#444444", ha="left", va="center")

            # Cohort mean line
            ma_mean, mb_mean = float(np.mean(va)), float(np.mean(vb))
            ax.plot([0.0, 1.0], [ma_mean, mb_mean], color="#111111", lw=2.3, ls="--", zorder=4)
            ax.scatter([0.0, 1.0], [ma_mean, mb_mean], color="#111111", s=44, marker="D", zorder=5)

            ax.set_xlim(-0.78, 1.50)
            ax.set_ylim(*yl)
            ax.set_xticks([0.0, 1.0])
            ax.set_xticklabels([METHOD_SHORT_1L[ma], METHOD_SHORT_1L[mb]], fontsize=8.3, fontweight="bold")
            ax.grid(axis="y", color=C_GRID, lw=0.7, zorder=0)
            if col_i == 0:
                ax.set_ylabel(f"{row_tag}\n{ylabel}", fontsize=8.5, fontweight="bold")
            else:
                ax.set_ylabel(ylabel, fontsize=8.0)

            d_mean = ma_mean - mb_mean
            sub_hdr = f"mean Δ = {d_mean:+.3f} | {n_lt}/{n_gt} (L<R / L>R)"
            if row_i == 0:
                ax.set_title(f"{col_title}\n[{sub_hdr}]", fontsize=9.1, pad=8)
            else:
                ax.set_title(f"[{sub_hdr}]", fontsize=8.4, color="#333333", pad=6)

    legend_handles = [
        mlines.Line2D([], [], color=C_BLUE, lw=1.8, marker="o", markersize=5, label="v4-NoRec lower than comparator (blue)"),
        mlines.Line2D([], [], color=C_VERM, lw=1.8, marker="o", markersize=5, label="Comparator lower than v4-NoRec (vermilion)"),
        mlines.Line2D([], [], color="#111111", lw=2.3, ls="--", marker="D", markersize=5.5, label="Cohort mean (dashed black)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.94), ncol=3, fontsize=8.2)
    fig.suptitle(
        "Per-Sequence Paired Slope Charts: Dev (n = 8, NOT Confirmatory) vs. Unseen (n = 8, prereg-task5-v1) — All 16 Sequences",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    caption = (
        "Cohort note: Top row = development cohort (n = 8, NOT confirmatory; v4-NoRec post-hoc, chosen on dev data). "
        "Bottom row = unseen confirmatory holdout (n = 8, tag prereg-task5-v1). Each line is one sequence's 9-asymmetric-condition mean. "
        "Y-axes are shared vertically per column to expose cohort-level shifts. No p-values are computed here; shows single-sequence drivers "
        "(e.g., dev def_rand_0b & oneTag_r0 for recovery window; dev cirObs_r0 vs. unseen def_zig_1 for Soft+Gate+Het; unseen def_zig_1 & def_zig_2 "
        "for cf_iso_leak_rmse). Source: results/v2/task6_dev_vs_unseen/per_sequence_all16_descriptive.csv."
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.845, bottom=0.115, wspace=0.22, hspace=0.30)
    fig.text(0.02, 0.015, caption, fontsize=7.1, color="#333333", ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#DDDDDD", lw=0.6))

    save_fig(
        fig, "fig3_slope_dev_vs_unseen_key_pairs", manifest,
        title="Per-Sequence Paired Slope Charts: Dev (n=8) vs. Unseen (n=8) on Key Reversals & Drivers",
        cohorts="Top: Dev n=8 (NOT confirmatory, v4-NoRec post-hoc) | Bottom: Unseen n=8 (prereg-task5-v1)",
        sources="task6_dev_vs_unseen/per_sequence_all16_descriptive.csv",
        caption=caption,
    )


def build_fig4_slope_all5_profiles(df16: pd.DataFrame, manifest: list[dict]) -> None:
    """Fig 4: 2x3 multi-method profile slope charts across all 5 methods (Dev n=8 vs Unseen n=8)."""
    metric_specs = [
        ("agg_rmse", "AggRMSE (m)"),
        ("abs_pr3_err", "|PR3 − 1|"),
        ("cf_iso_leak_rmse", "cf_iso_leak_rmse (m)"),
    ]
    x = np.arange(len(METHODS), dtype=float)
    col_ylims = []
    for met, _ in metric_specs:
        vals = df16[met].to_numpy(dtype=float)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        pad = 0.08 * (hi - lo)
        col_ylims.append((max(0.0, lo - pad) if lo >= 0 else lo - pad, hi + pad))

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.9), sharex=True, sharey=False)
    fam_seen = {}

    for row_i, (cohort, row_tag) in enumerate([
        ("dev", "DEV (n = 8, NOT confirmatory)"),
        ("unseen", "UNSEEN (n = 8, prereg-task5-v1)"),
    ]):
        sub = df16[df16["cohort"] == cohort]
        for col_i, (met, label) in enumerate(metric_specs):
            ax = axes[row_i, col_i]
            piv = sub.pivot(index="seq", columns="method", values=met).reindex(columns=METHODS)
            for seq, row_vals in piv.iterrows():
                y = row_vals.to_numpy(dtype=float)
                fc, fl = seq_family_color(str(seq))
                fam_seen[fl] = fc
                ax.plot(x, y, color=fc, lw=1.25, alpha=0.68, marker="o", markersize=3.2, zorder=2)

            means = piv.mean(axis=0).to_numpy(dtype=float)
            ax.plot(x, means, color="#111111", lw=2.5, marker="D", markersize=5.2, zorder=4)
            # Annotate cohort mean values softly above black diamonds for clarity
            offset_y = 0.032 * (col_ylims[col_i][1] - col_ylims[col_i][0])
            for xi, mv in zip(x, means):
                ax.text(xi, mv + offset_y, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#111111")

            ax.set_ylim(*col_ylims[col_i])
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_SHORT[m] for m in METHODS], fontsize=7.6)
            ax.grid(axis="y", color=C_GRID, lw=0.7, zorder=0)
            if col_i == 0:
                ax.set_ylabel(f"{row_tag}\n{label}", fontsize=8.5, fontweight="bold")
            else:
                ax.set_ylabel(label, fontsize=8.0)
            if row_i == 0:
                ax.set_title(label, fontsize=10.3, pad=8)

    legend_handles = [
        mlines.Line2D([], [], color=fam_seen[k], lw=1.8, marker="o", markersize=4.5, label=k)
        for k in ["cir* / cirObstacles*", "default_*random*", "default_*zigzag*", "movingTriangle / Tag variants"]
        if k in fam_seen
    ] + [
        mlines.Line2D([], [], color="#111111", lw=2.5, marker="D", markersize=5.5, label="Cohort mean (n = 8)")
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.94), ncol=5, fontsize=7.8)
    fig.suptitle(
        "All-5-Method Per-Sequence Profiles: Dev (n = 8, NOT Confirmatory) vs. Unseen (n = 8, prereg-task5-v1)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    caption = (
        "Cohort note: Top row = development cohort (n = 8, NOT confirmatory; *v4-NoRec post-hoc, chosen on dev data). "
        "Bottom row = unseen confirmatory holdout (n = 8, tag prereg-task5-v1). Each colored curve shows one sequence's 9-asymmetric-condition mean; "
        "shared y-axes per column allow direct visual comparison across cohorts. Combined n = 16 descriptive pooling is not tested statistically. "
        "Independent VO has cf_iso_leak_rmse = 0 identically by construction. Source: results/v2/task6_dev_vs_unseen/per_sequence_all16_descriptive.csv."
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.14, wspace=0.22, hspace=0.22)
    fig.text(0.02, 0.015, caption, fontsize=7.1, color="#333333", ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#DDDDDD", lw=0.6))

    save_fig(
        fig, "fig4_slope_all5_methods_profiles", manifest,
        title="All-5-Method Per-Sequence Profile Slope Charts (Dev n=8 vs. Unseen n=8)",
        cohorts="Top: Dev n=8 (NOT confirmatory) | Bottom: Unseen n=8 (prereg-task5-v1)",
        sources="task6_dev_vs_unseen/per_sequence_all16_descriptive.csv",
        caption=caption,
    )


def _draw_seq_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    cmap_name: str,
    vmin: float,
    vmax: float,
    title: str,
    cbar_label: str,
    fmt: str = ".3f",
    bold_row_min: bool = True,
    show_yticks: bool = True,
    divider_after: int | None = 1,
    zero_note_col: int | None = None,
) -> None:
    cmap = matplotlib.colormaps[cmap_name].copy()
    cmap.set_bad(color="#E8ECEF")
    masked = np.ma.masked_invalid(mat)
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=7.6)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels if show_yticks else [], fontsize=7.9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#AAAAAA")
        sp.set_linewidth(0.7)

    if divider_after is not None:
        ax.axhline(divider_after + 0.5, color="#111111", lw=1.7)

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    for i in range(mat.shape[0]):
        row_vals = mat[i]
        finite_idx = np.where(np.isfinite(row_vals))[0]
        row_min = float(np.min(row_vals[finite_idx])) if len(finite_idx) else np.nan
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=6.6, color="#666666")
                continue
            rgba = cmap(norm(v))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            tcol = "white" if lum < 0.52 else "#111111"
            is_best = (
                bold_row_min
                and (zero_note_col is None or j != zero_note_col)
                and np.isfinite(row_min)
                and abs(v - row_min) < 1e-9
            )
            txt = format(v, fmt)
            if is_best:
                ax.add_patch(mpatches.Rectangle((j - 0.47, i - 0.45), 0.94, 0.90, fill=False, edgecolor=tcol, lw=1.3))
            ax.text(
                j, i, txt, ha="center", va="center",
                fontsize=6.9, color=tcol, fontweight="bold" if is_best else "normal",
            )

    cbar = plt.colorbar(im, ax=ax, location="top", shrink=0.96, pad=0.035, aspect=24)
    cbar.ax.tick_params(labelsize=7.0, pad=1)
    cbar.set_label(cbar_label, fontsize=7.6, labelpad=3)
    cbar.ax.set_title(title, fontsize=9.8, fontweight="bold", pad=16)


def build_fig5_heatmap_unseen_conditions(df_t5_cond: pd.DataFrame, manifest: list[dict]) -> None:
    """Fig 5: Condition-wise heatmaps across all 11 conditions on Unseen n=8 cohort."""
    row_labels = [COND_LABEL[c] for c in ALL_CONDS]
    col_labels = [METHOD_SHORT[m] for m in METHODS]

    piv_agg = df_t5_cond.pivot(index="cond", columns="method", values="agg_rmse").reindex(index=ALL_CONDS, columns=METHODS).to_numpy(dtype=float)
    piv_pr3 = df_t5_cond.pivot(index="cond", columns="method", values="abs_pr3_err").reindex(index=ALL_CONDS, columns=METHODS).to_numpy(dtype=float)
    piv_cf = df_t5_cond.pivot(index="cond", columns="method", values="cf_iso_leak_rmse").reindex(index=ALL_CONDS, columns=METHODS).to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 6.8), gridspec_kw={"wspace": 0.10})
    _draw_seq_heatmap(
        axes[0], piv_agg, row_labels, col_labels, "YlGnBu",
        vmin=float(np.nanmin(piv_agg)), vmax=float(np.nanmax(piv_agg)),
        title="A. Mean AggRMSE (m)", cbar_label="meters (lower is better)",
        bold_row_min=True, show_yticks=True, divider_after=1,
    )
    _draw_seq_heatmap(
        axes[1], piv_pr3, row_labels, col_labels, "YlOrBr",
        vmin=0.0, vmax=float(np.nanmax(piv_pr3)),
        title="B. Mean |PR3 − 1|", cbar_label="abs path-length ratio error (lower is better)",
        bold_row_min=True, show_yticks=False, divider_after=1,
    )
    _draw_seq_heatmap(
        axes[2], piv_cf, row_labels, col_labels, "PuRd",
        vmin=0.0, vmax=float(np.nanmax(piv_cf)),
        title="C. Mean cf_iso_leak_rmse (m)", cbar_label="meters (lower is better; Indep.=0 by def.)",
        bold_row_min=True, show_yticks=False, divider_after=1, zero_note_col=4,
    )

    fig.suptitle(
        "Unseen Confirmatory Cohort (n = 8, prereg-task5-v1) — Condition-Wise Means Across All 11 Conditions (Descriptive Breakdown)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    caption = (
        "Cohort note: UNSEEN COHORT ONLY (n = 8 sequences, tag prereg-task5-v1). Condition-wise rows are descriptive breakdowns (no per-condition p-values; "
        "confirmatory inference ran solely on sequence-level 9-fault means). Top two rows above the thick line are clean sanity conditions excluded from "
        "confirmatory tests. Boxed bold numbers mark the lowest value among fused methods per row (Panel C excludes Independent VO, which is 0.000 by construction; "
        "clean rows are 0.000 by definition). Source: results/v2/task5/task5_condition_means.csv."
    )
    fig.subplots_adjust(left=0.175, right=0.985, top=0.77, bottom=0.16)
    fig.text(0.02, 0.018, caption, fontsize=7.1, color="#333333", ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#DDDDDD", lw=0.6))

    save_fig(
        fig, "fig5_heatmap_unseen_conditions", manifest,
        title="Unseen Cohort (n=8, prereg-task5-v1) Condition-Wise Heatmaps (11 Conditions x 5 Methods)",
        cohorts="Unseen confirmatory cohort ONLY (n=8, prereg-task5-v1; condition breakdown descriptive)",
        sources="task5/task5_condition_means.csv",
        caption=caption,
    )


def build_fig6_heatmap_dev_vs_unseen_and_gaps(
    dev_piv: pd.DataFrame | None,
    dev_note: str,
    df_t5_cond: pd.DataFrame,
    df_cg: pd.DataFrame,
    manifest: list[dict],
) -> None:
    """Fig 6: Dev vs Unseen AggRMSE heatmaps (shared scale) + Unseen diverging gap heatmap."""
    col_labels = [METHOD_SHORT[m] for m in METHODS]
    row_labels_11 = [COND_LABEL[c] for c in ALL_CONDS]
    uns_mat = df_t5_cond.pivot(index="cond", columns="method", values="agg_rmse").reindex(index=ALL_CONDS, columns=METHODS).to_numpy(dtype=float)

    asym_order = ALL_CONDS[2:]
    cg_idx = df_cg.set_index("cond").reindex(asym_order)
    gap_cols = [
        "d_agg_norec_vs_full",
        "d_ifo003_norec_vs_full",
        "d_agg_norec_vs_soft",
        "d_cfleak_norec_vs_soft",
    ]
    gap_labels = [
        "ΔAgg\nNoRec−Full",
        "Δifo003\nNoRec−Full",
        "ΔAgg\nNoRec−Soft",
        "ΔcfLeak\nNoRec−Soft",
    ]
    gap_mat = cg_idx[gap_cols].to_numpy(dtype=float)
    gap_row_labels = [
        f"{COND_LABEL[c]}  (rec={cg_idx.loc[c, 'full_n_rec_steps']:.0f})"
        for c in asym_order
    ]

    if dev_piv is not None:
        dev_mat = dev_piv.to_numpy(dtype=float)
        vmin_shared = float(np.nanmin(np.concatenate([dev_mat[np.isfinite(dev_mat)], uns_mat[np.isfinite(uns_mat)]])))
        vmax_shared = float(np.nanmax(np.concatenate([dev_mat[np.isfinite(dev_mat)], uns_mat[np.isfinite(uns_mat)]])))
        fig = plt.figure(figsize=(15.8, 6.9))
        gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.92], wspace=0.38)
        ax0 = fig.add_subplot(gs[0])
        ax1 = fig.add_subplot(gs[1])
        ax2 = fig.add_subplot(gs[2])

        _draw_seq_heatmap(
            ax0, dev_mat, row_labels_11, col_labels, "YlGnBu",
            vmin=vmin_shared, vmax=vmax_shared,
            title="A. Dev (n = 8, NOT confirmatory)\nMean AggRMSE (m)",
            cbar_label="meters (shared scale A & B)",
            bold_row_min=True, show_yticks=True, divider_after=1,
        )
        _draw_seq_heatmap(
            ax1, uns_mat, row_labels_11, col_labels, "YlGnBu",
            vmin=vmin_shared, vmax=vmax_shared,
            title="B. Unseen (n = 8, prereg-task5-v1)\nMean AggRMSE (m)",
            cbar_label="meters (shared scale A & B)",
            bold_row_min=True, show_yticks=False, divider_after=1,
        )
        abs_max = max(0.22, float(np.nanmax(np.abs(gap_mat))))
        _draw_seq_heatmap(
            ax2, gap_mat, gap_row_labels, gap_labels, "RdBu_r",
            vmin=-abs_max, vmax=abs_max,
            title="C. Unseen (n = 8) Pairwise Gaps\n(Descriptive, 9 Faults)",
            cbar_label="blue < 0 favors v4-NoRec | red > 0 favors comparator [m]",
            fmt="+.3f", bold_row_min=False, show_yticks=True, divider_after=None,
        )
        sources = "task3/task3_key_methods_by_cond.csv; task5/task5_condition_means.csv; task6_dev_vs_unseen/task5_cond_gap_diag.csv"
        cohorts = "A: Dev n=8 (NOT confirmatory) | B & C: Unseen n=8 (prereg-task5-v1; descriptive breakdowns)"
        left_margin = 0.165
    else:
        fig = plt.figure(figsize=(11.8, 6.8))
        gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 0.95], wspace=0.45)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
        _draw_seq_heatmap(
            ax1, uns_mat, row_labels_11, col_labels, "YlGnBu",
            vmin=float(np.nanmin(uns_mat)), vmax=float(np.nanmax(uns_mat)),
            title="A. Unseen (n = 8, prereg-task5-v1)\nMean AggRMSE (m)",
            cbar_label="meters (lower is better)",
            bold_row_min=True, show_yticks=True, divider_after=1,
        )
        abs_max = max(0.22, float(np.nanmax(np.abs(gap_mat))))
        _draw_seq_heatmap(
            ax2, gap_mat, gap_row_labels, gap_labels, "RdBu_r",
            vmin=-abs_max, vmax=abs_max,
            title="B. Unseen (n = 8) Pairwise Gaps\n(Descriptive, 9 Faults)",
            cbar_label="blue < 0 favors v4-NoRec | red > 0 favors comparator [m]",
            fmt="+.3f", bold_row_min=False, show_yticks=True, divider_after=None,
        )
        sources = "task5/task5_condition_means.csv; task6_dev_vs_unseen/task5_cond_gap_diag.csv"
        cohorts = "Unseen n=8 (prereg-task5-v1; dev condition heatmap unavailable: " + dev_note + ")"
        left_margin = 0.175

    fig.suptitle(
        "Condition-Wise Dev (n = 8, NOT Confirmatory) vs. Unseen (n = 8, prereg-task5-v1) & Unseen Recovery/Leakage Gaps",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    caption = (
        f"Cohort note: Panel A (if shown) = development cohort (n = 8, NOT confirmatory; parsed via {dev_note}). "
        "Unseen panels = prereg-task5-v1 holdout (n = 8); condition-wise values and pairwise gaps are strictly descriptive (no per-condition p-values). "
        "Note 'rec=' gives mean Safe-Sel v4 (Full) recovery-window steps per run; mild_fog_lowlight triggers the most recovery steps (271) yet favors "
        "v4-NoRec on AggRMSE (−0.080 m), whereas camera_blackout, depth_fog, motion_blur, and intermittent_fog favor Full. Sources: " + sources + "."
    )
    fig.subplots_adjust(left=left_margin, right=0.985, top=0.745, bottom=0.165)
    fig.text(0.02, 0.018, caption, fontsize=7.0, color="#333333", ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#DDDDDD", lw=0.6))

    save_fig(
        fig, "fig6_heatmap_dev_vs_unseen_and_gaps", manifest,
        title="Condition-Wise Dev vs. Unseen AggRMSE & Unseen Recovery/Leakage Gap Heatmaps",
        cohorts=cohorts,
        sources=sources,
        caption=caption,
    )


def main() -> int:
    setup_style()
    head_sha, n_hashes = verify_locked_repo()
    print(f"[LOCK OK] HEAD={head_sha} | {n_hashes}/8 frozen SHA-256 match | tracked diff clean", flush=True)

    p_t3_stats = PROJECT_ROOT / "results/v2/task3/task3_seq_stats.csv"
    p_t3_cond = PROJECT_ROOT / "results/v2/task3/task3_key_methods_by_cond.csv"
    p_t5_stats = PROJECT_ROOT / "results/v2/task5/task5_confirmatory_stats.csv"
    p_t5_cond = PROJECT_ROOT / "results/v2/task5/task5_condition_means.csv"
    p_all16 = PROJECT_ROOT / "results/v2/task6_dev_vs_unseen/per_sequence_all16_descriptive.csv"
    p_cg = PROJECT_ROOT / "results/v2/task6_dev_vs_unseen/task5_cond_gap_diag.csv"

    df_t3 = pd.read_csv(p_t3_stats)
    df_t5 = pd.read_csv(p_t5_stats)
    df_t5_cond = pd.read_csv(p_t5_cond)
    df16 = pd.read_csv(p_all16)
    df_cg = pd.read_csv(p_cg)
    dev_piv, dev_note = load_dev_cond_matrix(p_t3_cond)
    print(f"[DEV COND] {dev_note}", flush=True)

    manifest: list[dict] = []
    build_fig1_forest_confirmatory_vs_dev(df_t3, df_t5, df16, manifest)
    build_fig2_forest_task3_dev_ablations(df_t3, manifest)
    build_fig3_slope_key_pairs(df16, manifest)
    build_fig4_slope_all5_profiles(df16, manifest)
    build_fig5_heatmap_unseen_conditions(df_t5_cond, manifest)
    build_fig6_heatmap_dev_vs_unseen_and_gaps(dev_piv, dev_note, df_t5_cond, df_cg, manifest)

    df_man = pd.DataFrame(manifest)
    df_man.to_csv(OUT_DIR / "task7_figures_manifest.csv", index=False)

    md_lines = [
        "# Task 7 Figures Manifest (Read-Only from Saved CSVs)",
        f"**Repo HEAD:** `{head_sha}` (`{n_hashes}/8` frozen SHA-256 hashes verified) | **Zero reruns, zero tuning, zero new p-values or bootstrap CIs.**",
        "",
        "| Figure | Cohorts | PNG (KB) | PDF (KB) | PNG SHA-256 (16) | Source CSVs |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for m in manifest:
        md_lines.append(
            f"| `{m['figure']}` | {m['cohorts']} | {m['png_kb']:.1f} | {m['pdf_kb']:.1f} | `{m['png_sha256_16']}` | `{m['sources']}` |"
        )
    md_lines.append("\n## Captions (Cohort Labels Embedded Verbatim in Every Figure)\n")
    for m in manifest:
        md_lines.append(f"### `{m['figure']}` — {m['title']}\n> {m['caption']}\n")
    (OUT_DIR / "TASK7_FIGURES_MANIFEST.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Mirror outputs to Google Drive when mounted
    drive_dir = Path("/content/drive/MyDrive/p2_v2_results/task7_figures")
    if drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        n_copied = 0
        for fp in OUT_DIR.iterdir():
            if fp.is_file():
                shutil.copy2(fp, drive_dir / fp.name)
                n_copied += 1
        print(f"\n[DRIVE BACKUP OK] Mirrored {n_copied} files to {drive_dir}", flush=True)

    print(f"\n[DONE] Generated {len(manifest)} publication-ready figures (PNG 300 DPI + PDF) under {OUT_DIR.relative_to(PROJECT_ROOT)}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
