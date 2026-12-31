#!/usr/bin/env python3
"""Task 3B: Sequence-level (n=8 development data) paired Wilcoxon + Holm statistics.

Follows results/v2/STATS_PLAN.md committed prior to execution.
Reads exclusively saved CSVs from results/v2/task1, results/v2/task2, results/v2/task3.
Writes outputs exclusively under results/v2/task3/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALL_SEQS = [
    "default_3_random_0",
    "default_3_random_0b",
    "cirObstacles_3_random_0",
    "noAprilTags_3_random3_2b",
    "oneTagPerRobot_3_random_0",
    "cir_3_random3_0",
    "default_3_movingTriangle_0b",
    "default_3_zigzag_0",
]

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

ALL_CONDS = ["clean", "clean+uwb_nlos10"] + ASYM_CONDS


def exact_two_sided_wilcoxon(d: np.ndarray) -> dict:
    """Exact two-sided paired Wilcoxon signed-rank test via full 2^m integer enumeration."""
    nz = d[d != 0.0]
    m = len(nz)
    if m == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "w_stat": 0.0, "p_exact": 1.0, "has_ties": False, "scipy_p_diff": 0.0}
    abs_nz = np.abs(nz)
    ranks = rankdata(abs_nz, method="average")
    has_ties = len(np.unique(abs_nz)) < m
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    # Exact integer arithmetic (2 * mid-rank is always an exact integer)
    r2 = np.rint(2.0 * ranks).astype(np.int64)
    sum_r2 = int(r2.sum())
    w_plus2_obs = int(r2[nz > 0.0].sum())
    dev_obs = abs(2 * w_plus2_obs - sum_r2)

    n_states = 1 << m
    masks = np.arange(n_states, dtype=np.uint32)[:, None]
    bits = (masks >> np.arange(m, dtype=np.uint32)[None, :]) & 1
    w_plus2_all = bits @ r2
    dev_all = np.abs(2 * w_plus2_all - sum_r2)
    p_exact = float(np.mean(dev_all >= dev_obs))

    scipy_p_diff = float("nan")
    if not has_ties:
        try:
            sp = wilcoxon(d, alternative="two-sided", method="exact")
        except TypeError:
            sp = wilcoxon(d, alternative="two-sided", mode="exact")
        scipy_p_diff = float(abs(p_exact - float(sp.pvalue)))

    return {
        "n_nonzero": m,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "w_stat": w_stat,
        "p_exact": p_exact,
        "has_ties": bool(has_ties),
        "scipy_p_diff": scipy_p_diff,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_i, orig_idx in enumerate(order):
        val = (m - rank_i) * float(pvals[orig_idx])
        running_max = max(running_max, val)
        adj[orig_idx] = min(1.0, running_max)
    return adj.tolist()


def bootstrap_seq_ci(d: np.ndarray, b_iter: int = 10000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(b_iter, len(d)))
    samples = d[idx]
    b_means = samples.mean(axis=1)
    b_meds = np.median(samples, axis=1)
    m_lo, m_hi = np.quantile(b_means, [0.025, 0.975])
    md_lo, md_hi = np.quantile(b_meds, [0.025, 0.975])
    return {
        "mean_ci_lo": float(m_lo),
        "mean_ci_hi": float(m_hi),
        "med_ci_lo": float(md_lo),
        "med_ci_hi": float(md_hi),
    }


def run_family(seq_df: pd.DataFrame, family_name: str, specs: list[tuple[str, str, str, str]], apply_holm: bool, label: str) -> list[dict]:
    """specs: list of (test_id, method_a, method_b, metric_col). d = A - B; lower is better."""
    raw_rows = []
    for tid, m_a, m_b, metric in specs:
        da = seq_df[seq_df["method"] == m_a].set_index("seq").reindex(ALL_SEQS)[metric].to_numpy(dtype=np.float64)
        db = seq_df[seq_df["method"] == m_b].set_index("seq").reindex(ALL_SEQS)[metric].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(da)) and np.all(np.isfinite(db)), f"Missing seq data for {tid}"
        d = da - db
        w = exact_two_sided_wilcoxon(d)
        ci = bootstrap_seq_ci(d, b_iter=10000, seed=7)
        raw_rows.append({
            "family": family_name,
            "family_label": label,
            "test_id": tid,
            "method_a": m_a,
            "method_b": m_b,
            "metric": metric,
            "n_seqs": len(d),
            "mean_a": float(np.mean(da)),
            "mean_b": float(np.mean(db)),
            "mean_diff_a_minus_b": float(np.mean(d)),
            "median_diff_a_minus_b": float(np.median(d)),
            "std_diff": float(np.std(d, ddof=1)),
            "boot_mean_ci_lo": ci["mean_ci_lo"],
            "boot_mean_ci_hi": ci["mean_ci_hi"],
            "boot_med_ci_lo": ci["med_ci_lo"],
            "boot_med_ci_hi": ci["med_ci_hi"],
            "wins_a_lt_b": int(np.sum(d < 0.0)),
            "losses_a_gt_b": int(np.sum(d > 0.0)),
            "ties_a_eq_b": int(np.sum(d == 0.0)),
            "w_plus": w["w_plus"],
            "w_minus": w["w_minus"],
            "w_stat": w["w_stat"],
            "n_nonzero": w["n_nonzero"],
            "has_ties": w["has_ties"],
            "p_raw_exact": w["p_exact"],
            "scipy_p_diff": w["scipy_p_diff"],
            "n_holm_tests": len(specs) if apply_holm else 0,
        })

    if apply_holm:
        adj = holm_adjust([r["p_raw_exact"] for r in raw_rows])
        for r, pa in zip(raw_rows, adj):
            r["p_holm"] = pa
    else:
        for r in raw_rows:
            r["p_holm"] = float("nan")
    return raw_rows


def main() -> int:
    t1_path = PROJECT_ROOT / "results/v2/task1/task1_isolation_table.csv"
    t2_path = PROJECT_ROOT / "results/v2/task2/task2_ablation_table.csv"
    t3_path = PROJECT_ROOT / "results/v2/task3/task3_additions_table.csv"
    out_dir = PROJECT_ROOT / "results/v2/task3"

    df_t1 = pd.read_csv(t1_path)
    df_t2 = pd.read_csv(t2_path)
    df_t3 = pd.read_csv(t3_path)

    # Cross-check Task 2 vs Task 1 parity on overlapping methods
    t1_map = {
        "Safe-Sel v4 (OASA-EKF)": "Safe-Sel v4 (Full)",
        "Independent VO": "Independent VO",
        "Equal-Weight UWB": "Equal-Weight UWB",
        "Equal+Chi2-NIS (NoVis)": "Equal+Chi2-NIS (NoVis)",
        "Cauchy M-Est (NoVis)": "Cauchy M-Est (NoVis)",
        "Split-CI (NoVis)": "Split-CI (NoVis)",
        "Soft-Weighted (Vis)": "Soft-Weighted (Vis)",
    }
    t1_ov = df_t1[df_t1["method"].isin(t1_map.keys())].copy()
    t1_ov["method_t2"] = t1_ov["method"].map(t1_map)
    m_chk = t1_ov.merge(
        df_t2[["seq", "cond", "method", "agg_rmse", "cf_iso_leak_rmse"]],
        left_on=["seq", "cond", "method_t2"],
        right_on=["seq", "cond", "method"],
        suffixes=("_t1", "_t2"),
        validate="one_to_one",
    )
    t1_t2_agg_diff = float((m_chk["agg_rmse_t1"] - m_chk["agg_rmse_t2"]).abs().max())
    t1_t2_cf_diff = float((m_chk["cf_iso_leak_rmse_t1"] - m_chk["cf_iso_leak_rmse_t2"]).abs().max())

    # Combine Task 2 (20 methods) + Task 3A (2 methods) into unified table
    common_cols = [c for c in df_t2.columns if c in df_t3.columns]
    df_all = pd.concat([df_t2[common_cols], df_t3[common_cols]], ignore_index=True)
    df_all["abs_pr3_m1"] = (df_all["pr3"] - 1.0).abs()
    assert len(df_all) == 22 * 88, f"Unexpected row count {len(df_all)}"
    df_all.to_csv(out_dir / "task3_combined_table.csv", index=False)

    # Filter 9 asymmetric conditions (72 runs per method)
    df_asym = df_all[df_all["cond"].isin(ASYM_CONDS)].copy()
    assert len(df_asym) == 22 * 72

    # 72-run descriptive table ONLY (strictly NO p-values)
    desc_rows = []
    for m in sorted(df_asym["method"].unique(), key=lambda x: list(df_all["method"].unique()).index(x)):
        dm = df_asym[df_asym["method"] == m]
        d_cln = df_all[(df_all["method"] == m) & (df_all["cond"] == "clean")]
        d_cnlos = df_all[(df_all["method"] == m) & (df_all["cond"] == "clean+uwb_nlos10")]
        row = {
            "method": m,
            "n_runs": len(dm),
            "agg_rmse_mean72": float(dm["agg_rmse"].mean()),
            "agg_rmse_std72": float(dm["agg_rmse"].std(ddof=1)),
            "agg_rmse_med72": float(dm["agg_rmse"].median()),
            "agg_rmse_iqr72": float(dm["agg_rmse"].quantile(0.75) - dm["agg_rmse"].quantile(0.25)),
            "agg_rmse_min72": float(dm["agg_rmse"].min()),
            "agg_rmse_max72": float(dm["agg_rmse"].max()),
            "pr3_mean72": float(dm["pr3"].mean()),
            "abs_pr3_m1_mean72": float(dm["abs_pr3_m1"].mean()),
            "abs_pr3_m1_std72": float(dm["abs_pr3_m1"].std(ddof=1)),
            "cf_iso_mean72": float(dm["cf_iso_leak_rmse"].mean()),
            "cf_iso_std72": float(dm["cf_iso_leak_rmse"].std(ddof=1)),
            "cf_iso_med72": float(dm["cf_iso_leak_rmse"].median()),
            "drop_iso_mean72": float(dm["drop_deg_leak_rmse"].mean()),
            "dpeer_cf_mean72": float(dm["cf_peer_rmse_delta"].mean()),
            "clean_agg_rmse_mean8": float(d_cln["agg_rmse"].mean()),
            "clean_nlos10_agg_rmse_mean8": float(d_cnlos["agg_rmse"].mean()),
        }
        desc_rows.append(row)
    df_desc72 = pd.DataFrame(desc_rows)
    df_desc72.to_csv(out_dir / "task3_descriptive_72runs.csv", index=False)

    # Sequence-level means across the 9 asymmetric conditions (n=8 per method)
    seq_df = (
        df_asym.groupby(["method", "seq"], as_index=False)[
            ["agg_rmse", "abs_pr3_m1", "pr3", "cf_iso_leak_rmse", "drop_deg_leak_rmse", "cf_peer_rmse_delta"]
        ]
        .mean()
    )
    assert len(seq_df) == 22 * 8
    seq_df.to_csv(out_dir / "task3_seq_means_all22.csv", index=False)

    # Define statistical families exactly as committed in results/v2/STATS_PLAN.md
    primary_specs = [
        ("P1_v4_vs_SoftGateHet_AggRMSE", "Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "agg_rmse"),
        ("P2_v4_vs_Chi2Gate_AggRMSE", "Safe-Sel v4 (Full)", "Equal+AsymGate (NoVis)", "agg_rmse"),
        ("P3_v4_vs_IndepVO_AggRMSE", "Safe-Sel v4 (Full)", "Independent VO", "agg_rmse"),
    ]
    secondary_specs = [
        ("S1_v4_vs_SoftGateHet_absPR3m1", "Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "abs_pr3_m1"),
        ("S2_v4_vs_SoftGateHet_cfIso", "Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse"),
    ]
    ablation_specs = [
        ("A1_v4_vs_noCrossCovSever", "Safe-Sel v4 (Full)", "v4 - Cross-Cov Sever", "agg_rmse"),
        ("A2_v4_vs_noDirectional", "Safe-Sel v4 (Full)", "v4 - Directional Update", "agg_rmse"),
        ("A3_v4_vs_symChi2Gate", "Safe-Sel v4 (Full)", "v4 - Asym Gate (sym Chi2)", "agg_rmse"),
        ("A4_v4_vs_noRecovery", "Safe-Sel v4 (Full)", "v4 - Recovery Window", "agg_rmse"),
        ("A5_v4_vs_noMildDeg", "Safe-Sel v4 (Full)", "v4 - Mild-Deg Regime", "agg_rmse"),
        ("A6_v4_vs_noObsSwitch", "Safe-Sel v4 (Full)", "v4 - Observability Switch", "agg_rmse"),
        ("A7_v4_vs_noHetUWB", "Safe-Sel v4 (Full)", "v4 - Het UWB Noise", "agg_rmse"),
    ]
    ablation_diag_specs = [
        ("AD1_v4_vs_sym4sigGate_uncounted", "Safe-Sel v4 (Full)", "v4 - Asym Gate (sym 4sig)", "agg_rmse"),
    ]
    posthoc_specs = [
        ("PH1_v4NoRec_vs_v4Full_AggRMSE", "v4-NoRec", "Safe-Sel v4 (Full)", "agg_rmse"),
        ("PH2_v4NoRec_vs_SoftGateHet_AggRMSE", "v4-NoRec", "Soft-Weighted +AsymGate +Het", "agg_rmse"),
        ("PH3_v4NoRec_vs_Chi2Gate_AggRMSE", "v4-NoRec", "Equal+AsymGate (NoVis)", "agg_rmse"),
        ("PH4_v4NoRec_vs_IndepVO_AggRMSE", "v4-NoRec", "Independent VO", "agg_rmse"),
        ("PH5_v4NoRec_vs_SoftGateHet_absPR3m1", "v4-NoRec", "Soft-Weighted +AsymGate +Het", "abs_pr3_m1"),
        ("PH6_v4NoRec_vs_SoftGateHet_cfIso", "v4-NoRec", "Soft-Weighted +AsymGate +Het", "cf_iso_leak_rmse"),
    ]

    all_stat_rows = []
    all_stat_rows.extend(run_family(seq_df, "primary", primary_specs, apply_holm=True, label="Primary (Holm k=3, dev data n=8)"))
    all_stat_rows.extend(run_family(seq_df, "secondary", secondary_specs, apply_holm=True, label="Secondary (Holm k=2, dev data n=8)"))
    all_stat_rows.extend(run_family(seq_df, "ablation_exploratory", ablation_specs, apply_holm=True, label="Exploratory ablation (Holm k=7; min possible p_holm=0.0547, no significance claimed)"))
    all_stat_rows.extend(run_family(seq_df, "ablation_diag_uncounted", ablation_diag_specs, apply_holm=False, label="Uncounted threshold-width diagnostic (outside k=7 family)"))
    all_stat_rows.extend(run_family(seq_df, "posthoc_v4_norec", posthoc_specs, apply_holm=False, label="post-hoc, chosen on development data (exploratory, no Holm)"))

    df_stats = pd.DataFrame(all_stat_rows)
    df_stats.to_csv(out_dir / "task3_seq_stats.csv", index=False)

    # Also build condition-level mean table for Task 3A new methods + key comparators (descriptive, no p-values)
    key_methods = [
        "Independent VO",
        "Equal+AsymGate (NoVis)",
        "Soft-Weighted +AsymGate",
        "Soft-Weighted +AsymGate +Het",
        "Safe-Sel v4 (Full)",
        "v4-NoRec",
    ]
    piv_cond = (
        df_all[df_all["method"].isin(key_methods)]
        .pivot_table(index="cond", columns="method", values="agg_rmse", aggfunc="mean")
        .reindex(index=ALL_CONDS, columns=key_methods)
    )
    piv_cond.to_csv(out_dir / "task3_key_methods_by_cond.csv")

    # Per-sequence raw table for key methods
    ps_rows = []
    for s in ALL_SEQS:
        row = {"seq": s}
        for m, tag in [
            ("v4-NoRec", "v4NoRec"),
            ("Safe-Sel v4 (Full)", "v4Full"),
            ("Soft-Weighted +AsymGate +Het", "SoftGH"),
            ("Soft-Weighted +AsymGate", "SoftG"),
            ("Equal+AsymGate (NoVis)", "Chi2G"),
            ("Independent VO", "Indep"),
        ]:
            sub = seq_df[(seq_df["method"] == m) & (seq_df["seq"] == s)].iloc[0]
            row[f"{tag}_Agg"] = float(sub["agg_rmse"])
            row[f"{tag}_PR3m1"] = float(sub["abs_pr3_m1"])
            row[f"{tag}_cfIso"] = float(sub["cf_iso_leak_rmse"])
        ps_rows.append(row)
    df_ps = pd.DataFrame(ps_rows)
    df_ps.to_csv(out_dir / "task3_per_sequence.csv", index=False)

    # Per-sequence paired differences for every tested pair
    diff_rows = []
    for s_idx, s in enumerate(ALL_SEQS):
        drow = {"seq": s}
        for tid, m_a, m_b, metric in (primary_specs + secondary_specs + ablation_specs + posthoc_specs[:4]):
            va = float(seq_df[(seq_df["method"] == m_a) & (seq_df["seq"] == s)][metric].iloc[0])
            vb = float(seq_df[(seq_df["method"] == m_b) & (seq_df["seq"] == s)][metric].iloc[0])
            drow[tid] = va - vb
        diff_rows.append(drow)
    df_pdiff = pd.DataFrame(diff_rows)
    df_pdiff.to_csv(out_dir / "task3_per_sequence_diffs.csv", index=False)

    # Sanity metadata
    max_scipy_diff = float(df_stats["scipy_p_diff"].dropna().max()) if df_stats["scipy_p_diff"].notna().any() else float("nan")
    meta = {
        "n_seqs": len(ALL_SEQS),
        "n_asym_conds": len(ASYM_CONDS),
        "bootstrap_B": 10000,
        "bootstrap_seed": 7,
        "min_possible_p_raw_n8": 2.0 / 256.0,
        "min_possible_p_holm_k7_n8": 7.0 * 2.0 / 256.0,
        "parity_task1_vs_task2_agg_rmse": t1_t2_agg_diff,
        "parity_task1_vs_task2_cf_iso": t1_t2_cf_diff,
        "wilcoxon_max_diff_vs_scipy": max_scipy_diff,
        "any_ties": bool(df_stats["has_ties"].any()),
        "all_development_data": True,
    }
    (out_dir / "task3_stats_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Print formatted outputs
    print("\n=== PARITY CHECKS ===")
    print(f"  Task 1 vs Task 2 overlapping rows ({len(m_chk)}): max |agg_rmse diff| = {t1_t2_agg_diff:.3e}, max |cf_iso diff| = {t1_t2_cf_diff:.3e}")
    print(f"  Exact 2^m Wilcoxon vs SciPy exact: max |p diff| = {max_scipy_diff:.3e}, any_ties = {meta['any_ties']}")
    print(f"  n=8 exact limits: min raw p = {meta['min_possible_p_raw_n8']:.7f}, min Holm p (k=7) = {meta['min_possible_p_holm_k7_n8']:.7f}")

    def _print_fam(fam_key: str, title: str):
        print("\n" + "=" * 146)
        print(title)
        print("NOTE: All 8 sequences are development data. Sign convention: d = A - B; lower is better, so d < 0 favors A (wins = #(A < B)).")
        print("=" * 146)
        print(
            f"{'Test ID':<36} | {'Metric':<10} | {'Mean(d)':>9} | {'Med(d)':>9} | {'95% Boot CI (mean)':>21} | "
            f"{'W+/W-':>9} | {'Win':>4} | {'p_raw':>8} | {'p_holm':>8}"
        )
        print("-" * 146)
        sub = df_stats[df_stats["family"] == fam_key]
        for _, r in sub.iterrows():
            ph = f"{r['p_holm']:8.4f}" if np.isfinite(r["p_holm"]) else "     N/A"
            print(
                f"{r['test_id']:<36} | {r['metric']:<10} | {r['mean_diff_a_minus_b']:+9.4f} | {r['median_diff_a_minus_b']:+9.4f} | "
                f"[{r['boot_mean_ci_lo']:+8.4f}, {r['boot_mean_ci_hi']:+8.4f}] | "
                f"{int(r['w_plus']):2d}/{int(r['w_minus']):2d}    | {int(r['wins_a_lt_b'])}/8  | {r['p_raw_exact']:8.5f} | {ph}"
            )

    _print_fam("primary", "TABLE 3.1 — PRIMARY FAMILY (AggRMSE, Holm k=3) [All 8 sequences are development data]")
    _print_fam("secondary", "TABLE 3.2 — SECONDARY FAMILY (|PR3 - 1| & cf_iso, Holm k=2) [All 8 sequences are development data]")
    _print_fam("ablation_exploratory", "TABLE 3.3 — EXPLORATORY ABLATION FAMILY (AggRMSE, Holm k=7; min p_holm=0.0547, no significance claimed) [All 8 sequences are development data]")
    _print_fam("ablation_diag_uncounted", "TABLE 3.3b — UNCOUNTED THRESHOLD-WIDTH DIAGNOSTIC (outside Holm k=7 family) [All 8 sequences are development data]")
    _print_fam("posthoc_v4_norec", "TABLE 3.4 — v4-NoRec: POST-HOC, CHOSEN ON DEVELOPMENT DATA (exploratory, no Holm) [All 8 sequences are development data]")

    print("\n" + "=" * 124)
    print("TABLE 3.5 — KEY METHODS: 72-RUN DESCRIPTIVE SUMMARY ONLY (NO p-VALUES) [All 8 sequences are development data]")
    print("=" * 124)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    dshow = df_desc72[df_desc72["method"].isin(key_methods)].copy()
    dshow["ord"] = dshow["method"].map({m: i for i, m in enumerate(key_methods)})
    dshow = dshow.sort_values("ord").drop(columns=["ord"])
    print(dshow[["method", "agg_rmse_mean72", "agg_rmse_std72", "agg_rmse_med72", "agg_rmse_iqr72", "pr3_mean72", "abs_pr3_m1_mean72", "cf_iso_mean72", "drop_iso_mean72", "dpeer_cf_mean72", "clean_agg_rmse_mean8", "clean_nlos10_agg_rmse_mean8"]].round(4).to_string(index=False))

    print("\n--- TABLE 3.6 — CONDITION-WISE MEAN AggRMSE (n=8 seqs each, descriptive, no p-values) [All 8 sequences are development data] ---")
    print(piv_cond.round(4).to_string())

    print("\n--- TABLE 3.7 — PER-SEQUENCE MEAN AggRMSE (over 9 asymmetric conds) [All 8 sequences are development data] ---")
    print(df_ps[["seq", "Indep_Agg", "Chi2G_Agg", "SoftG_Agg", "SoftGH_Agg", "v4Full_Agg", "v4NoRec_Agg"]].round(4).to_string(index=False))

    print("\n--- TABLE 3.8 — PER-SEQUENCE MEAN |PR3 - 1| & cf_iso (over 9 asymmetric conds) [All 8 sequences are development data] ---")
    print(df_ps[["seq", "SoftGH_PR3m1", "v4Full_PR3m1", "v4NoRec_PR3m1", "SoftGH_cfIso", "v4Full_cfIso", "v4NoRec_cfIso"]].round(4).to_string(index=False))

    print("\n--- TABLE 3.9 — PER-SEQUENCE PAIRED DIFFERENCES (d = A - B; primary & secondary) [All 8 sequences are development data] ---")
    pcols = ["seq"] + [s[0] for s in primary_specs + secondary_specs]
    print(df_pdiff[pcols].round(4).to_string(index=False))

    print("\n--- TABLE 3.10 — PER-SEQUENCE PAIRED DIFFERENCES (d = v4Full - ablated; ablations) [All 8 sequences are development data] ---")
    acols = ["seq"] + [s[0] for s in ablation_specs]
    print(df_pdiff[acols].round(4).to_string(index=False))

    print(f"\nSaved Task 3B outputs under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
