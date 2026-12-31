#!/usr/bin/env python3
"""Task 6 (post-hoc, read-only): Dev (n=8) vs Unseen (n=8) comparison,
strictly descriptive 16-sequence summary (NO confirmatory p-values), and
saved-CSV diagnostic slice from task5_runs.csv.

Reads exclusively from existing saved CSVs under results/v2/{task2,task3,task5}/.
Writes exclusively to results/v2/task6_dev_vs_unseen/. Zero reruns, zero tuning.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEV_SEQS = [
    "cirObstacles_3_random_0",
    "cir_3_random3_0",
    "default_3_movingTriangle_0b",
    "default_3_random_0",
    "default_3_random_0b",
    "default_3_zigzag_0",
    "noAprilTags_3_random3_2b",
    "oneTagPerRobot_3_random_0",
]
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
METHODS = [
    "v4-NoRec",
    "Safe-Sel v4 (Full)",
    "Soft-Weighted +AsymGate +Het",
    "Equal+AsymGate (NoVis)",
    "Independent VO",
]
WIDE_MAP = {
    "v4NoRec": "v4-NoRec",
    "v4Full": "Safe-Sel v4 (Full)",
    "SoftGH": "Soft-Weighted +AsymGate +Het",
    "Chi2G": "Equal+AsymGate (NoVis)",
    "Indep": "Independent VO",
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
    "Independent VO": "Independent VO",
}
EXTRA_DESC_COLS = [
    "drop_deg_leak_rmse",
    "cf_peer_rmse_delta",
    "anees_peer",
    "cov95_peer",
    "uwb_rej",
    "n_psd_clips",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_repo() -> tuple[str, int]:
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    diff_tracked = subprocess.check_output(["git", "diff", "--name-only"], cwd=PROJECT_ROOT, text=True).strip()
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
    assert len(set(DEV_SEQS) & set(UNSEEN_SEQS)) == 0, "Dev/unseen cohort overlap!"
    return head, checked


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def df_to_md(df: pd.DataFrame, float_fmt: dict[str, str] | None = None, default_fmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
                cells.append("N/A")
            elif isinstance(v, (bool, np.bool_)):
                cells.append(str(bool(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif float_fmt and c in float_fmt and isinstance(v, (float, np.floating)):
                cells.append(format(float(v), float_fmt[c]))
            elif isinstance(v, (float, np.floating)):
                cells.append(format(float(v), default_fmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    head_sha, n_hashes = verify_locked_repo()

    t3_dir = PROJECT_ROOT / "results/v2/task3"
    t5_dir = PROJECT_ROOT / "results/v2/task5"
    out_dir = PROJECT_ROOT / "results/v2/task6_dev_vs_unseen"
    out_dir.mkdir(parents=True, exist_ok=True)

    p_t3_seq = t3_dir / "task3_per_sequence.csv"
    p_t3_all22 = t3_dir / "task3_seq_means_all22.csv"
    p_t3_stats = t3_dir / "task3_seq_stats.csv"
    p_t3_uwb = t3_dir / "task3_uwb_sigma_audit.csv"
    p_t3_desc72 = t3_dir / "task3_descriptive_72runs.csv"

    p_t5_seq = t5_dir / "task5_per_sequence.csv"
    p_t5_runs = t5_dir / "task5_runs.csv"
    p_t5_cal = t5_dir / "task5_calibration_audit.csv"
    p_t5_stats = t5_dir / "task5_confirmatory_stats.csv"

    # ------------------------------------------------------------------
    # 1) Parse wide-format task3_per_sequence.csv strictly
    # ------------------------------------------------------------------
    df_t3_raw = pd.read_csv(p_t3_seq)
    print(f"[LOCK OK] HEAD={head_sha} | {n_hashes}/8 frozen SHA-256 match | tracked diff clean")
    print(f"[SCHEMA] task3_per_sequence.csv ({len(df_t3_raw)} rows): {list(df_t3_raw.columns)}")

    assert "seq" in df_t3_raw.columns, "Missing 'seq' column in task3_per_sequence.csv"
    assert len(df_t3_raw) == 8 and set(df_t3_raw["seq"].astype(str)) == set(DEV_SEQS), (
        f"Unexpected dev sequence set: {sorted(df_t3_raw['seq'].astype(str))}"
    )

    dev_rows = []
    min_pr3m1 = {}
    for pfx, mname in WIDE_MAP.items():
        c_agg = f"{pfx}_Agg"
        c_pr3 = f"{pfx}_PR3m1"
        c_cf = f"{pfx}_cfIso"
        for c in (c_agg, c_pr3, c_cf):
            assert c in df_t3_raw.columns, f"Missing expected wide column: {c}"
        min_pr3m1[mname] = float(df_t3_raw[c_pr3].astype(float).min())
        for _, r in df_t3_raw.iterrows():
            dev_rows.append({
                "cohort": "dev",
                "seq": str(r["seq"]),
                "method": mname,
                "agg_rmse": float(r[c_agg]),
                "abs_pr3_err": float(r[c_pr3]),
                "cf_iso_leak_rmse": float(r[c_cf]),
            })
    dev_sel = pd.DataFrame(dev_rows)
    for col in EXTRA_DESC_COLS:
        dev_sel[col] = np.nan

    neg_pr3 = {k: v for k, v in min_pr3m1.items() if v < 0.0}
    print(f"[CHECK] task3 *_PR3m1 min values: {min_pr3m1}")
    if neg_pr3:
        print(f"[WARN] Negative values in *_PR3m1 (may be signed PR3-1): {neg_pr3}")

    dev_col_sources = {
        "agg_rmse": "task3_per_sequence.csv:*_Agg",
        "abs_pr3_err": "task3_per_sequence.csv:*_PR3m1",
        "cf_iso_leak_rmse": "task3_per_sequence.csv:*_cfIso",
    }

    # Optionally enrich extra descriptive dev columns from task3_seq_means_all22.csv
    if p_t3_all22.exists():
        d22 = pd.read_csv(p_t3_all22)
        print(f"[SCHEMA] task3_seq_means_all22.csv ({len(d22)} rows): {list(d22.columns)}")
        s22 = find_col(d22, ["seq", "sequence"])
        m22 = find_col(d22, ["method"])
        if s22 and m22:
            d22 = d22.copy()
            d22["_seq"] = d22[s22].astype(str)
            d22["_meth"] = d22[m22].astype(str).map(lambda x: METHOD_ALIASES.get(x.strip(), x.strip()))
            d22 = d22[d22["_seq"].isin(DEV_SEQS) & d22["_meth"].isin(METHODS)].copy()
            # Cross-check agg_rmse / abs_pr3_err / cf_iso_leak_rmse if available
            chk_agg = find_col(d22, ["agg_rmse"])
            if chk_agg and len(d22) == 40:
                mg = dev_sel[["seq", "method", "agg_rmse"]].merge(
                    d22[["_seq", "_meth", chk_agg]], left_on=["seq", "method"], right_on=["_seq", "_meth"]
                )
                max_diff = float(np.max(np.abs(mg["agg_rmse"].astype(float) - mg[chk_agg].astype(float))))
                print(f"[CROSS-CHECK] task3_per_sequence vs task3_seq_means_all22 max |agg_rmse diff| = {max_diff:.3e}")
            for col in EXTRA_DESC_COLS:
                if col in d22.columns and d22.groupby("_meth")["_seq"].nunique().to_dict() == {m: 8 for m in METHODS}:
                    lk = d22.set_index(["_seq", "_meth"])[col].astype(float).to_dict()
                    dev_sel[col] = [lk.get((s, m), np.nan) for s, m in zip(dev_sel["seq"], dev_sel["method"])]
                    dev_col_sources[col] = f"task3_seq_means_all22.csv:{col}"
                else:
                    dev_col_sources[col] = "N/A (not present for all 5x8 in all22)"
        else:
            for col in EXTRA_DESC_COLS:
                dev_col_sources[col] = "N/A (task3_seq_means_all22 not long-format)"
    else:
        for col in EXTRA_DESC_COLS:
            dev_col_sources[col] = "N/A (task3_seq_means_all22 missing)"

    # Load unseen Task 5 per-sequence CSV
    df_t5_seq = pd.read_csv(p_t5_seq)
    df_t5_runs = pd.read_csv(p_t5_runs)
    df_t5_cal = pd.read_csv(p_t5_cal)

    unseen_sel = pd.DataFrame({
        "cohort": "unseen",
        "seq": df_t5_seq["seq"].astype(str),
        "method": df_t5_seq["method"].astype(str),
    })
    for col in ["agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse"] + EXTRA_DESC_COLS:
        unseen_sel[col] = df_t5_seq[col].astype(float) if col in df_t5_seq.columns else np.nan
    unseen_sel = unseen_sel[unseen_sel["seq"].isin(UNSEEN_SEQS) & unseen_sel["method"].isin(METHODS)].copy()
    assert len(unseen_sel) == 40, f"Expected 40 unseen rows, got {len(unseen_sel)}"

    df_all16 = pd.concat([dev_sel, unseen_sel], ignore_index=True)
    m_ord = {m: i for i, m in enumerate(METHODS)}
    c_ord = {"dev": 0, "unseen": 1}
    df_all16["c_ord"] = df_all16["cohort"].map(c_ord)
    df_all16["m_ord"] = df_all16["method"].map(m_ord)
    df_all16 = df_all16.sort_values(["c_ord", "m_ord", "seq"]).drop(columns=["c_ord", "m_ord"]).reset_index(drop=True)
    df_all16.to_csv(out_dir / "per_sequence_all16_descriptive.csv", index=False)

    # ------------------------------------------------------------------
    # 2) Cohort means & descriptive 16-sequence summary (NO p-values)
    # ------------------------------------------------------------------
    metrics_sum = ["agg_rmse", "abs_pr3_err", "cf_iso_leak_rmse"] + EXTRA_DESC_COLS
    cohort_rows = []
    for cohort_label, sub_df in [("dev_n8", dev_sel), ("unseen_n8", unseen_sel), ("combined_n16_desc", df_all16)]:
        for m in METHODS:
            sm = sub_df[sub_df["method"] == m]
            row = {"cohort": cohort_label, "method": m, "n_seq": int(len(sm))}
            for met in metrics_sum:
                vals = sm[met].dropna().to_numpy(dtype=np.float64)
                row[f"{met}_n"] = int(len(vals))
                row[f"{met}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
                row[f"{met}_median"] = float(np.median(vals)) if len(vals) else np.nan
                if cohort_label == "combined_n16_desc":
                    row[f"{met}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            cohort_rows.append(row)
    df_cohort = pd.DataFrame(cohort_rows)
    df_cohort.to_csv(out_dir / "cohort_comparison_dev_vs_unseen_vs_16.csv", index=False)

    comp_rows = []
    for m in METHODS:
        rd = df_cohort[(df_cohort["cohort"] == "dev_n8") & (df_cohort["method"] == m)].iloc[0]
        ru = df_cohort[(df_cohort["cohort"] == "unseen_n8") & (df_cohort["method"] == m)].iloc[0]
        rc = df_cohort[(df_cohort["cohort"] == "combined_n16_desc") & (df_cohort["method"] == m)].iloc[0]
        label = f"{m} (post-hoc, dev-chosen)" if m == "v4-NoRec" else m
        comp_rows.append({
            "method": label,
            "dev_agg": float(rd["agg_rmse_mean"]),
            "unseen_agg": float(ru["agg_rmse_mean"]),
            "all16_agg": float(rc["agg_rmse_mean"]),
            "dev_abs_pr3": float(rd["abs_pr3_err_mean"]),
            "unseen_abs_pr3": float(ru["abs_pr3_err_mean"]),
            "all16_abs_pr3": float(rc["abs_pr3_err_mean"]),
            "dev_cf_leak": float(rd["cf_iso_leak_rmse_mean"]),
            "unseen_cf_leak": float(ru["cf_iso_leak_rmse_mean"]),
            "all16_cf_leak": float(rc["cf_iso_leak_rmse_mean"]),
            "unseen_anees": float(ru["anees_peer_mean"]),
            "unseen_cov95": float(ru["cov95_peer_mean"]),
        })
    df_comp_md = pd.DataFrame(comp_rows)

    # ------------------------------------------------------------------
    # 3) Paired differences (A - B, NO p-values) across dev, unseen, 16
    # ------------------------------------------------------------------
    pair_specs = [
        ("v4-NoRec", "Safe-Sel v4 (Full)", "agg_rmse"),
        ("v4-NoRec", "Soft-Weighted +AsymGate +Het", "agg_rmse"),
        ("v4-NoRec", "Equal+AsymGate (NoVis)", "agg_rmse"),
        ("v4-NoRec", "Independent VO", "agg_rmse"),
        ("Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "agg_rmse"),
        ("Safe-Sel v4 (Full)", "Equal+AsymGate (NoVis)", "agg_rmse"),
        ("Safe-Sel v4 (Full)", "Independent VO", "agg_rmse"),
        ("v4-NoRec", "Soft-Weighted +AsymGate +Het", "abs_pr3_err"),
        ("v4-NoRec", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse"),
        ("Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "abs_pr3_err"),
        ("Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse"),
    ]
    pdiff_rows = []
    for cohort_label, sub_df, seq_order in [
        ("dev_n8", dev_sel, DEV_SEQS),
        ("unseen_n8", unseen_sel, UNSEEN_SEQS),
        ("combined_n16_desc", df_all16, DEV_SEQS + UNSEEN_SEQS),
    ]:
        for ma, mb, met in pair_specs:
            da = sub_df[sub_df["method"] == ma].set_index("seq")[met].reindex(seq_order)
            db = sub_df[sub_df["method"] == mb].set_index("seq")[met].reindex(seq_order)
            valid = da.notna() & db.notna()
            d = (da[valid] - db[valid]).to_numpy(dtype=np.float64)
            pdiff_rows.append({
                "cohort": cohort_label,
                "metric": met,
                "method_a": ma,
                "method_b": mb,
                "n": int(len(d)),
                "mean_diff": float(np.mean(d)),
                "median_diff": float(np.median(d)),
                "n_lt0_favor_a": int(np.sum(d < 0.0)),
                "n_gt0_favor_b": int(np.sum(d > 0.0)),
                "n_eq0": int(np.sum(d == 0.0)),
                "min_diff": float(np.min(d)),
                "max_diff": float(np.max(d)),
            })
    df_pdiff = pd.DataFrame(pdiff_rows)
    df_pdiff.to_csv(out_dir / "paired_diffs_desc_dev_unseen_16.csv", index=False)

    piv16_agg = df_all16.pivot(index=["cohort", "seq"], columns="method", values="agg_rmse").reindex(columns=METHODS).reset_index()
    piv16_agg["c_ord"] = piv16_agg["cohort"].map(c_ord)
    piv16_agg = piv16_agg.sort_values(["c_ord", "seq"]).drop(columns=["c_ord"]).reset_index(drop=True)

    piv16_cf = df_all16.pivot(index=["cohort", "seq"], columns="method", values="cf_iso_leak_rmse").reindex(columns=METHODS).reset_index()
    piv16_cf["c_ord"] = piv16_cf["cohort"].map(c_ord)
    piv16_cf = piv16_cf.sort_values(["c_ord", "seq"]).drop(columns=["c_ord"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 4) Read-only saved-CSV diagnostic slice from task5_runs.csv
    # ------------------------------------------------------------------
    t5_asym = df_t5_runs[df_t5_runs["is_asym"]].copy()

    rec_rows = []
    for seq in UNSEEN_SEQS:
        a = t5_asym[(t5_asym["seq"] == seq) & (t5_asym["method"] == "v4-NoRec")]
        b = t5_asym[(t5_asym["seq"] == seq) & (t5_asym["method"] == "Safe-Sel v4 (Full)")]
        rec_rows.append({
            "seq": seq,
            "d_agg_norec_minus_full": float(a["agg_rmse"].mean() - b["agg_rmse"].mean()),
            "d_ifo003_norec_minus_full": float(a["ifo003_rmse"].mean() - b["ifo003_rmse"].mean()),
            "d_peer_norec_minus_full": float(a["clean_peer_rmse"].mean() - b["clean_peer_rmse"].mean()),
            "d_cfleak_norec_minus_full": float(a["cf_iso_leak_rmse"].mean() - b["cf_iso_leak_rmse"].mean()),
            "full_n_rec_steps_mean": float(b["n_rec_steps"].mean()),
            "norec_uwb_rej_mean": float(a["uwb_rej"].mean()),
            "full_uwb_rej_mean": float(b["uwb_rej"].mean()),
            "d_uwb_rej": float(a["uwb_rej"].mean() - b["uwb_rej"].mean()),
        })
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(out_dir / "task5_recovery_window_diag.csv", index=False)

    cal_uwb = df_t5_cal.set_index("seq")["n_uwb_hold"].to_dict()
    leak_rows = []
    for seq in UNSEEN_SEQS:
        a = t5_asym[(t5_asym["seq"] == seq) & (t5_asym["method"] == "v4-NoRec")]
        b = t5_asym[(t5_asym["seq"] == seq) & (t5_asym["method"] == "Soft-Weighted +AsymGate +Het")]
        leak_rows.append({
            "seq": seq,
            "n_uwb_hold": int(cal_uwb[seq]),
            "d_cfleak_norec_minus_soft": float(a["cf_iso_leak_rmse"].mean() - b["cf_iso_leak_rmse"].mean()),
            "norec_cfleak": float(a["cf_iso_leak_rmse"].mean()),
            "soft_cfleak": float(b["cf_iso_leak_rmse"].mean()),
            "d_cf_peer_rmse_delta": float(a["cf_peer_rmse_delta"].mean() - b["cf_peer_rmse_delta"].mean()),
            "d_dropleak": float(a["drop_deg_leak_rmse"].mean() - b["drop_deg_leak_rmse"].mean()),
            "d_ifo001": float(a["ifo001_rmse"].mean() - b["ifo001_rmse"].mean()),
            "d_ifo002": float(a["ifo002_rmse"].mean() - b["ifo002_rmse"].mean()),
            "norec_reg_cv": float(a["reg_cv"].mean()),
            "norec_reg_starved": float(a["reg_starved"].mean()),
            "norec_n_unobs": float(a["n_unobs_steps"].mean()),
            "norec_uwb_rej": float(a["uwb_rej"].mean()),
            "soft_uwb_rej": float(b["uwb_rej"].mean()),
        })
    df_leak = pd.DataFrame(leak_rows)
    df_leak.to_csv(out_dir / "task5_peer_leakage_diag.csv", index=False)

    cg_rows = []
    for cond in ASYM_CONDS if "ASYM_CONDS" in globals() else sorted(t5_asym["cond"].unique()):
        n_ = t5_asym[(t5_asym["cond"] == cond) & (t5_asym["method"] == "v4-NoRec")]
        f_ = t5_asym[(t5_asym["cond"] == cond) & (t5_asym["method"] == "Safe-Sel v4 (Full)")]
        s_ = t5_asym[(t5_asym["cond"] == cond) & (t5_asym["method"] == "Soft-Weighted +AsymGate +Het")]
        cg_rows.append({
            "cond": cond,
            "d_agg_norec_vs_full": float(n_["agg_rmse"].mean() - f_["agg_rmse"].mean()),
            "d_ifo003_norec_vs_full": float(n_["ifo003_rmse"].mean() - f_["ifo003_rmse"].mean()),
            "full_n_rec_steps": float(f_["n_rec_steps"].mean()),
            "d_agg_norec_vs_soft": float(n_["agg_rmse"].mean() - s_["agg_rmse"].mean()),
            "d_cfleak_norec_vs_soft": float(n_["cf_iso_leak_rmse"].mean() - s_["cf_iso_leak_rmse"].mean()),
            "d_abspr3_norec_vs_soft": float(n_["abs_pr3_err"].mean() - s_["abs_pr3_err"].mean()),
            "d_uwb_rej_norec_vs_full": float(n_["uwb_rej"].mean() - f_["uwb_rej"].mean()),
        })
    df_cg = pd.DataFrame(cg_rows)
    df_cg.to_csv(out_dir / "task5_cond_gap_diag.csv", index=False)

    # ------------------------------------------------------------------
    # 5) Assemble markdown report with strict cohort labels in captions
    # ------------------------------------------------------------------
    md = [
        "# Task 6 (Post-Hoc, Read-Only): Dev vs. Unseen Cohort Comparison & Saved-CSV Diagnostics",
        f"**Repo HEAD:** `{head_sha}` (`{n_hashes}/8` frozen SHA-256 hashes verified) | **Zero reruns, zero tuning, zero new p-values.**",
        "",
        "## 1. Cohort Comparison: Dev (`n = 8`) vs. Unseen (`n = 8`) vs. Combined (`n = 16`, Descriptive Only)",
        "*Table 1 caption:* Sequence means over the 9 asymmetric fault conditions. Development cohort (`n = 8` development sequences) is NOT confirmatory; unseen cohort (`n = 8`) is the preregistered `prereg-task5-v1` holdout; combined (`n = 16`) is strictly descriptive/supplementary with NO confirmatory p-values. `v4-NoRec` is post-hoc, chosen on development data. (`SoftG_*` in `task3_per_sequence.csv` omits `+Het` and is excluded from this 5-method comparison.)",
        df_to_md(df_comp_md),
        f"\n*Dev column sources:* `{dev_col_sources}`",
        "",
        "## 2. Paired Differences Across Cohorts (A minus B; Descriptive, NO New p-Values)",
        "*Table 2 caption:* Negative differences favor `method_a` (lower is better on all metrics). Development cohort (`n = 8` development sequences) is NOT confirmatory; combined (`n = 16`) is descriptive/supplementary ONLY (no p-values).",
        df_to_md(df_pdiff, {"mean_diff": "+.4f", "median_diff": "+.4f", "min_diff": "+.4f", "max_diff": "+.4f"}),
        "",
        "## 3. Per-Sequence Mean AggRMSE — All 16 Sequences (9 Asymmetric Faults)",
        "*Table 3a caption:* Rows with `cohort=dev` are development data (`n = 8`, NOT confirmatory); rows with `cohort=unseen` are unseen holdout data (`n = 8`, `prereg-task5-v1`). Combined listing is descriptive only to expose single-sequence drivers.",
        df_to_md(piv16_agg),
        "",
        "*Table 3b caption:* Per-sequence `cf_iso_leak_rmse` across all 16 sequences (`cohort=dev`: development data, NOT confirmatory; `cohort=unseen`: `prereg-task5-v1` holdout). Descriptive only.",
        df_to_md(piv16_cf),
        "",
        "## 4. Saved Pre-Existing Test Records (Copied Verbatim, No Recomputation)",
    ]

    if p_t3_stats.exists():
        md.append("\n*Table 4a caption:* Development cohort (`n = 8` development sequences; NOT confirmatory; `v4-NoRec` post-hoc, chosen on development data) — copied verbatim from `results/v2/task3/task3_seq_stats.csv`.")
        md.append(df_to_md(pd.read_csv(p_t3_stats)))

    if p_t5_stats.exists():
        md.append("\n*Table 4b caption:* Unseen confirmatory cohort (`n = 8` unseen sequences; `prereg-task5-v1`) — copied verbatim from `results/v2/task5/task5_confirmatory_stats.csv`.")
        md.append(df_to_md(pd.read_csv(p_t5_stats), {"p_exact": ".6f", "p_holm": ".6f", "mean_diff": "+.4f", "median_diff": "+.4f", "ci95_lo": "+.4f", "ci95_hi": "+.4f"}))

    if p_t3_uwb.exists():
        md.append("\n*Table 4c caption:* UWB sigma audit for gated baselines on development cohort (`n = 8` development sequences; NOT confirmatory) — copied verbatim from `results/v2/task3/task3_uwb_sigma_audit.csv`.")
        md.append(df_to_md(pd.read_csv(p_t3_uwb)))

    if p_t3_desc72.exists():
        md.append("\n*Table 4d caption:* Development cohort run-level descriptive table (`72` runs/method = `8` dev sequences x `9` asymmetric faults; descriptive ONLY, NO p-values) — copied verbatim from `results/v2/task3/task3_descriptive_72runs.csv`.")
        md.append(df_to_md(pd.read_csv(p_t3_desc72)))

    md.extend([
        "",
        "## 5. Post-Hoc Diagnostic Slice from `task5_runs.csv` (Unseen Cohort, `n = 8`, Descriptive Only)",
        "*Table 5a caption:* Recovery-window reversal (`v4-NoRec` minus `Safe-Sel v4 (Full)`), unseen cohort (`n = 8`, averaged over 9 asymmetric faults per sequence; descriptive only, no p-values).",
        df_to_md(df_rec, {"d_agg_norec_minus_full": "+.4f", "d_ifo003_norec_minus_full": "+.4f", "d_peer_norec_minus_full": "+.4f", "d_cfleak_norec_minus_full": "+.4f", "d_uwb_rej": "+.1f"}),
        "",
        "*Table 5b caption:* Peer-leakage decomposition (`v4-NoRec` minus `Soft-Weighted +AsymGate +Het`), unseen cohort (`n = 8`, averaged over 9 asymmetric faults per sequence; descriptive only, no p-values).",
        df_to_md(df_leak, {"d_cfleak_norec_minus_soft": "+.4f", "d_cf_peer_rmse_delta": "+.4f", "d_dropleak": "+.4f", "d_ifo001": "+.4f", "d_ifo002": "+.4f"}),
        "",
        "*Table 5c caption:* Condition-wise gaps across the 9 asymmetric faults, unseen cohort (`n = 8`; descriptive only, no p-values).",
        df_to_md(df_cg, {"d_agg_norec_vs_full": "+.4f", "d_ifo003_norec_vs_full": "+.4f", "d_agg_norec_vs_soft": "+.4f", "d_cfleak_norec_vs_soft": "+.4f", "d_abspr3_norec_vs_soft": "+.4f", "d_uwb_rej_norec_vs_full": "+.1f"}),
        "",
    ])

    report = "\n".join(md)
    (out_dir / "TASK6_DEV_VS_UNSEEN.md").write_text(report, encoding="utf-8")

    drive_dir = Path("/content/drive/MyDrive/p2_v2_results/task6_dev_vs_unseen")
    if drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fp in out_dir.iterdir():
            if fp.is_file():
                shutil.copy2(fp, drive_dir / fp.name)
        print(f"[DRIVE BACKUP OK] Mirrored {len(list(out_dir.iterdir()))} files to {drive_dir}")

    print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
