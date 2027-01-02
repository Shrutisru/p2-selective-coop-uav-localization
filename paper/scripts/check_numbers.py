#!/usr/bin/env python3
"""Verify frozen PREREGISTRATION.md SHA-256 hashes, LaTeX tables, and prose numbers
against the immutable CSVs in results/v2/.

Usage:
    python paper/scripts/check_numbers.py
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
V2 = ROOT / "results" / "v2"


def verify_prereg_hashes(prereg_path: Path, title: str) -> tuple[int, int]:
    print(f"=== {title} SHA-256 Verification ===")
    md = prereg_path.read_text(encoding="utf-8")
    pat = re.compile(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|")
    rows = pat.findall(md)
    ok_count = 0
    for rel, exp in rows:
        p = ROOT / rel
        if not p.exists():
            print(f"  [MISSING] {rel}")
            continue
        raw = p.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        got_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        if got == exp:
            ok_count += 1
            print(f"  [OK]      {rel} ({got[:12]}...)")
        elif got_lf == exp:
            ok_count += 1
            print(f"  [OK-LF]   {rel} ({got_lf[:12]}...; Windows CRLF normalized to LF)")
        else:
            print(f"  [MISMATCH] {rel}: got {got[:12]} (LF {got_lf[:12]}) != exp {exp[:12]}")
    print(f"  Summary: {ok_count}/{len(rows)} hashes matched.\n")
    return ok_count, len(rows)


def _clean_tex_cell(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textsc\{([^}]*)\}", r"\1", s)
    s = s.replace("$^{*}$", "").replace("$^*$", "").replace("*", "")
    s = s.replace("\\_", "_").replace("~", " ").replace(",", "")
    s = s.replace("$", "").replace("\\", "")
    return s.strip()


def _parse_tex_rows(tex_path: Path) -> list[list[str]]:
    lines = tex_path.read_text(encoding="utf-8").splitlines()
    rows: list[list[str]] = []
    in_tabular = False
    for line in lines:
        s = line.strip()
        if "\\begin{tabular}" in s:
            in_tabular = True
            continue
        if "\\end{tabular}" in s:
            break
        if not in_tabular or not s or s.startswith("%"):
            continue
        if any(s.startswith(cmd) for cmd in ("\\toprule", "\\midrule", "\\bottomrule", "\\hline", "\\cmidrule")):
            continue
        if "&" not in s:
            continue
        s = re.sub(r"\\\\.*$", "", s)
        cells = [_clean_tex_cell(c) for c in s.split("&")]
        rows.append(cells)
    return rows


def _close(val_str: str, truth: float, tol: float) -> bool:
    try:
        v = float(val_str)
    except ValueError:
        return False
    return abs(v - truth) <= tol


def check_table1_unseen() -> list[str]:
    mismatches: list[str] = []
    df = pd.read_csv(V2 / "task5" / "task5_calibration_audit.csv")
    rows = _parse_tex_rows(PAPER / "table1.tex")[1:]
    for r in rows:
        cohort, seq, _hz, edges_s, sig_s = r[:5]
        if cohort != "Unseen":
            continue
        sub = df[df["seq"] == seq]
        if len(sub) != 1:
            mismatches.append(f"table1: missing unseen seq {seq}")
            continue
        row = sub.iloc[0]
        if not _close(edges_s, float(row["n_uwb_hold"]), 0.5):
            mismatches.append(f"table1 ({seq}) edges: tex={edges_s} vs csv={row['n_uwb_hold']}")
        if not _close(sig_s, float(row["uwb_sigma"]), 5.5e-4):
            mismatches.append(f"table1 ({seq}) sigma: tex={sig_s} vs csv={row['uwb_sigma']:.6f}")
    return mismatches


def check_table4() -> list[str]:
    mismatches: list[str] = []
    df = pd.read_csv(V2 / "task3" / "task3_seq_stats.csv")
    rows = _parse_tex_rows(PAPER / "table4.tex")[1:]
    for r in rows:
        tid_prefix = r[0]
        diff_s, _ci_s, wl_s, pe_s, ph_s = r[4:9]
        sub = df[df["test_id"].str.startswith(f"{tid_prefix}_")]
        if len(sub) != 1:
            mismatches.append(f"table4: cannot match test_id prefix '{tid_prefix}'")
            continue
        row = sub.iloc[0]
        if not _close(diff_s, float(row["mean_diff_a_minus_b"]), 5.5e-4):
            mismatches.append(f"table4 ({tid_prefix}) diff: tex={diff_s} vs csv={row['mean_diff_a_minus_b']:.6f}")
        exp_wl = f"{int(row['wins_a_lt_b'])}/{int(row['losses_a_gt_b'])}"
        if wl_s != exp_wl:
            mismatches.append(f"table4 ({tid_prefix}) W/L: tex={wl_s} vs csv={exp_wl}")
        if not _close(pe_s, float(row["p_raw_exact"]), 5.5e-5):
            mismatches.append(f"table4 ({tid_prefix}) p_exact: tex={pe_s} vs csv={row['p_raw_exact']:.6f}")
        if ph_s not in ("--", "-", "–") and not _close(ph_s, float(row["p_holm"]), 5.5e-4):
            mismatches.append(f"table4 ({tid_prefix}) p_holm: tex={ph_s} vs csv={row['p_holm']:.6f}")
    return mismatches


def check_table3() -> list[str]:
    mismatches: list[str] = []
    df = pd.read_csv(V2 / "task5" / "task5_confirmatory_stats.csv")
    rows = _parse_tex_rows(PAPER / "table3.tex")[1:]  # skip header
    comp_map = {
        "v4 Full": "Safe-Sel v4 (Full)",
        "Soft+Gate+Het": "Soft-Weighted +AsymGate +Het",
        "Chi2+Gate": "Equal+AsymGate (NoVis)",
        "Indep. VO": "Independent VO",
    }
    met_map = {
        "RMSE (m)": "agg_rmse",
        "|PR3 - 1|": "abs_pr3_err",
        "|PR3 − 1|": "abs_pr3_err",
        "PR3 - 1": "abs_pr3_err",
        "Leakage (m)": "cf_iso_leak_rmse",
    }
    for r in rows:
        met_tex, comp_tex, norec_s, comp_s, diff_s, ci_s, wl_s, pe_s, ph_s = r[:9]
        met = met_map.get(met_tex.replace("−", "-").strip())
        if met is None and "PR3" in met_tex:
            met = "abs_pr3_err"
        comp = comp_map.get(comp_tex, comp_tex)
        sub = df[(df["metric"] == met) & (df["method_b"] == comp)]
        if len(sub) != 1:
            mismatches.append(f"table3: cannot match row ({met_tex}, {comp_tex})")
            continue
        row = sub.iloc[0]
        checks = [
            ("mean_a", norec_s, row["mean_a"], 5.5e-4),
            ("mean_b", comp_s, row["mean_b"], 5.5e-4),
            ("mean_diff", diff_s, row["mean_diff"], 5.5e-4),
            ("p_exact", pe_s, row["p_exact"], 5.5e-5),
            ("p_holm", ph_s, row["p_holm"], 5.5e-4),
        ]
        for name, val_s, truth, tol in checks:
            if not _close(val_s, float(truth), tol):
                mismatches.append(f"table3 ({met}, {comp}) {name}: tex={val_s} vs csv={truth:.6f}")
        exp_wl = f"{int(row['wins'])}/{int(row['losses'])}"
        if wl_s != exp_wl:
            mismatches.append(f"table3 ({met}, {comp}) W/L: tex={wl_s} vs csv={exp_wl}")
    return mismatches


def check_table5() -> list[str]:
    mismatches: list[str] = []
    df = pd.read_csv(V2 / "task3" / "task3_descriptive_72runs.csv")
    rows = _parse_tex_rows(PAPER / "table5.tex")[1:]
    for r in rows:
        method, rmse_s, sd_s, pr3_s, leak_s = r[:5]
        m_norm = method.replace("4sig", "4sig")
        sub = df[df["method"] == m_norm]
        if len(sub) != 1:
            mismatches.append(f"table5: cannot match method '{method}'")
            continue
        row = sub.iloc[0]
        for col, tex_v in [
            ("agg_rmse_mean72", rmse_s),
            ("agg_rmse_std72", sd_s),
            ("abs_pr3_m1_mean72", pr3_s),
            ("cf_iso_mean72", leak_s),
        ]:
            if not _close(tex_v, float(row[col]), 5.5e-4):
                mismatches.append(f"table5 ({method}) {col}: tex={tex_v} vs csv={row[col]:.6f}")
    return mismatches


def check_table6() -> list[str]:
    mismatches: list[str] = []
    df = pd.read_csv(V2 / "task6_dev_vs_unseen" / "cohort_comparison_dev_vs_unseen_vs_16.csv")
    rows = _parse_tex_rows(PAPER / "table6.tex")[1:]
    cohort_map = {"Dev (8)": "dev_n8", "Unseen (8)": "unseen_n8", "Combined (16)": "combined_n16_desc"}
    meth_map = {
        "v4-NoRec": "v4-NoRec",
        "v4 Full": "Safe-Sel v4 (Full)",
        "Soft+Gate+Het": "Soft-Weighted +AsymGate +Het",
        "Chi2+Gate": "Equal+AsymGate (NoVis)",
        "Indep. VO": "Independent VO",
    }
    for r in rows:
        coh_t, meth_t, rmse_s, pr3_s, leak_s, deg_s = r[:6]
        coh = cohort_map.get(coh_t, coh_t)
        meth = meth_map.get(meth_t, meth_t)
        sub = df[(df["cohort"] == coh) & (df["method"] == meth)]
        if len(sub) != 1:
            mismatches.append(f"table6: cannot match ({coh_t}, {meth_t})")
            continue
        row = sub.iloc[0]
        for col, tex_v in [
            ("agg_rmse_mean", rmse_s),
            ("abs_pr3_err_mean", pr3_s),
            ("cf_iso_leak_rmse_mean", leak_s),
            ("drop_deg_leak_rmse_mean", deg_s),
        ]:
            if not _close(tex_v, float(row[col]), 5.5e-4):
                mismatches.append(f"table6 ({coh}, {meth}) {col}: tex={tex_v} vs csv={row[col]:.6f}")
    return mismatches


def check_table7() -> list[str]:
    mismatches: list[str] = []
    df = pd.read_csv(V2 / "task6_dev_vs_unseen" / "per_sequence_all16_descriptive.csv")
    rows = _parse_tex_rows(PAPER / "table7.tex")[1:]
    cols = ["v4-NoRec", "Safe-Sel v4 (Full)", "Soft-Weighted +AsymGate +Het", "Equal+AsymGate (NoVis)", "Independent VO"]
    for r in rows:
        _, seq = r[0], r[1]
        for meth, tex_v in zip(cols, r[2:7]):
            sub = df[(df["seq"] == seq) & (df["method"] == meth)]
            if len(sub) != 1:
                mismatches.append(f"table7: cannot match ({seq}, {meth})")
                continue
            truth = float(sub.iloc[0]["agg_rmse"])
            if not _close(tex_v, truth, 5.5e-4):
                mismatches.append(f"table7 ({seq}, {meth}): tex={tex_v} vs csv={truth:.6f}")
    return mismatches


def check_table8_9_10() -> list[str]:
    mismatches: list[str] = []
    df8 = pd.read_csv(V2 / "task6_dev_vs_unseen" / "task5_recovery_window_diag.csv")
    for r in _parse_tex_rows(PAPER / "table8.tex")[1:]:
        seq = r[0]
        sub = df8[df8["seq"] == seq]
        if len(sub) != 1:
            mismatches.append(f"table8: missing seq {seq}")
            continue
        row = sub.iloc[0]
        pairs = [
            ("d_agg_norec_minus_full", r[1], 5.5e-4),
            ("d_ifo003_norec_minus_full", r[2], 5.5e-4),
            ("d_peer_norec_minus_full", r[3], 5.5e-4),
            ("d_cfleak_norec_minus_full", r[4], 5.5e-4),
            ("full_n_rec_steps_mean", r[5], 0.055),
            ("d_uwb_rej", r[6], 0.055),
        ]
        for col, tex_v, tol in pairs:
            if not _close(tex_v, float(row[col]), tol):
                mismatches.append(f"table8 ({seq}) {col}: tex={tex_v} vs csv={row[col]:.6f}")

    df9 = pd.read_csv(V2 / "task6_dev_vs_unseen" / "task5_cond_gap_diag.csv")
    for r in _parse_tex_rows(PAPER / "table9.tex")[1:]:
        cond = r[0]
        sub = df9[df9["cond"] == cond]
        if len(sub) != 1:
            mismatches.append(f"table9: missing cond {cond}")
            continue
        row = sub.iloc[0]
        pairs = [
            ("d_agg_norec_vs_full", r[1], 5.5e-4),
            ("d_ifo003_norec_vs_full", r[2], 5.5e-4),
            ("full_n_rec_steps", r[3], 0.055),
            ("d_uwb_rej_norec_vs_full", r[4], 0.055),
            ("d_agg_norec_vs_soft", r[5], 5.5e-4),
            ("d_cfleak_norec_vs_soft", r[6], 5.5e-4),
            ("d_abspr3_norec_vs_soft", r[7], 5.5e-4),
        ]
        for col, tex_v, tol in pairs:
            if not _close(tex_v, float(row[col]), tol):
                mismatches.append(f"table9 ({cond}) {col}: tex={tex_v} vs csv={row[col]:.6f}")

    df10 = pd.read_csv(V2 / "task6_dev_vs_unseen" / "task5_peer_leakage_diag.csv")
    for r in _parse_tex_rows(PAPER / "table10.tex")[1:]:
        seq = r[0]
        sub = df10[df10["seq"] == seq]
        if len(sub) != 1:
            mismatches.append(f"table10: missing seq {seq}")
            continue
        row = sub.iloc[0]
        pairs = [
            ("n_uwb_hold", r[1], 0.5),
            ("norec_cfleak", r[2], 5.5e-4),
            ("soft_cfleak", r[3], 5.5e-4),
            ("d_cfleak_norec_minus_soft", r[4], 5.5e-4),
            ("d_cf_peer_rmse_delta", r[5], 5.5e-4),
            ("norec_uwb_rej", r[6], 0.055),
            ("soft_uwb_rej", r[7], 0.055),
        ]
        for col, tex_v, tol in pairs:
            if not _close(tex_v, float(row[col]), tol):
                mismatches.append(f"table10 ({seq}) {col}: tex={tex_v} vs csv={row[col]:.6f}")
    return mismatches


def check_sn_article_structural() -> list[str]:
    issues: list[str] = []
    tex = (PAPER / "sn-article.tex").read_text(encoding="utf-8")
    lines = tex.splitlines()

    # Check if \abstract is commented out
    for idx, line in enumerate(lines, 1):
        if "\\abstract{" in line and line.lstrip().startswith("%"):
            issues.append(f"sn-article.tex line {idx}: \\abstract{{...}} is commented out! PDF has NO abstract.")

    # Check \ref vs \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    for t_idx in range(1, 11):
        t_path = PAPER / f"table{t_idx}.tex"
        if t_path.exists():
            labels.update(re.findall(r"\\label\{([^}]+)\}", t_path.read_text(encoding="utf-8")))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
    missing_labels = sorted(refs - labels)
    if missing_labels:
        issues.append(f"sn-article.tex unresolved \\ref labels: {missing_labels}")

    # Check \cite vs \bibitem
    cites: set[str] = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in m.split(","):
            cites.add(k.strip())
    bibitems = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    missing_cites = sorted(cites - bibitems)
    if missing_cites:
        issues.append(f"sn-article.tex unresolved \\cite keys: {missing_cites}")

    # Check Table 5 caption count (says 22 baselines vs Table 5 has 21 rows)
    if "22 baselines and ablations" in tex:
        rows5 = _parse_tex_rows(PAPER / "table5.tex")[1:]
        issues.append(
            f"sn-article.tex line 405 caption says '22 baselines and ablations', "
            f"while table5.tex caption says '21 distinct variants' and has {len(rows5)} rows."
        )

    # Check internal task/file names in main text
    internal_hits = []
    for pat in ("Task~3", "Task~5", "Task 3", "Task 5", "Task~6", "Task~7", "results/v2", "task3_", "task5_runs.csv", "sig_het_cur", "cf_iso_leak_rmse", "norec_reg_starved"):
        if pat in tex:
            internal_hits.append(pat)
    if internal_hits:
        issues.append(f"sn-article.tex contains internal artifact/code identifiers in main text: {internal_hits}")

    return issues


def check_v3_and_prose() -> list[str]:
    """Verify Section 6.7, Tables 12-13, Abstract, and HOSTILE_REVIEWS.md against results/v2 & v3."""
    mismatches: list[str] = []
    tex = (PAPER / "sn-article.tex").read_text(encoding="utf-8")
    hostile = (PAPER / "HOSTILE_REVIEWS.md").read_text(encoding="utf-8")
    t5_stats = pd.read_csv(V2 / "task5" / "task5_confirmatory_stats.csv")

    # Abstract key numbers against task5_confirmatory_stats.csv
    ind = t5_stats[t5_stats["method_b"] == "Independent VO"].iloc[0]
    sft_rmse = t5_stats[(t5_stats["method_b"] == "Soft-Weighted +AsymGate +Het") & (t5_stats["metric"] == "agg_rmse")].iloc[0]
    sft_pr3 = t5_stats[(t5_stats["method_b"] == "Soft-Weighted +AsymGate +Het") & (t5_stats["metric"] == "abs_pr3_err")].iloc[0]
    sft_leak = t5_stats[(t5_stats["method_b"] == "Soft-Weighted +AsymGate +Het") & (t5_stats["metric"] == "cf_iso_leak_rmse")].iloc[0]

    for label, val in [
        ("Abstract Indep RMSE a", f"{ind['mean_a']:.3f}"),
        ("Abstract Indep RMSE b", f"{ind['mean_b']:.3f}"),
        ("Abstract PR3 a", f"{sft_pr3['mean_a']:.3f}"),
        ("Abstract PR3 b", f"{sft_pr3['mean_b']:.3f}"),
        ("Abstract Leak a", f"{sft_leak['mean_a']:.3f}"),
        ("Abstract Leak b", f"{sft_leak['mean_b']:.3f}"),
        ("Abstract RMSE p_holm", f"{sft_rmse['p_holm']:.3f}"),
    ]:
        if val not in tex:
            mismatches.append(f"sn-article.tex missing {label}={val}")

    # Verify results/v3/posthoc & w6 numbers in Section 6.7 and HOSTILE_REVIEWS.md
    v3_ph = ROOT / "results" / "v3" / "posthoc"
    v3_w6 = ROOT / "results" / "v3" / "w6"
    zoh = pd.read_csv(v3_ph / "pilot_causal_zoh_vs_interp.csv")
    zoh_nr = zoh[zoh["method"] == "v4-NoRec"].groupby("resampling")[["agg_rmse", "abs_pr3_err"]].mean()
    for resamp in ("interp", "causal_zoh"):
        r_s = f"{zoh_nr.loc[resamp, 'agg_rmse']:.3f}"
        p_s = f"{zoh_nr.loc[resamp, 'abs_pr3_err']:.3f}"
        if r_s not in tex or p_s not in tex:
            mismatches.append(f"Section 6.7/Table 12 missing ZOH/interp ({resamp}): rmse={r_s}, pr3={p_s}")
        if resamp == "causal_zoh" and r_s not in hostile:
            mismatches.append(f"HOSTILE_REVIEWS.md missing causal_zoh rmse={r_s}")

    cov = pd.read_csv(v3_ph / "pilot_cov_inflation_sweep.csv").set_index("vo_sigma_mult")
    if f"{cov.loc[3.0, 'agg_rmse']:.3f}" not in tex or f"{cov.loc[3.0, 'anees_peer']:.2f}" not in tex:
        mismatches.append("Section 6.7/Table 12 missing 3x covariance inflation numbers")
    if f"{cov.loc[3.0, 'anees_peer']:.2f}" not in hostile:
        mismatches.append("HOSTILE_REVIEWS.md missing 3x ANEES=1.25")

    sim = pd.read_csv(v3_w6 / "sim_scalability_gt3_uavs.csv")
    sim15 = sim[(sim["n_uav"] == 15) & (sim["method"] == "OASA-EKF (v4-NoRec)")]["agg_rmse"]
    s15_mean = f"{sim15.mean():.3f}"
    if s15_mean not in tex:
        mismatches.append(f"Table 13 missing N=15 OASA-EKF mean={s15_mean}")

    return mismatches


def main() -> int:
    ok_h2, tot_h2 = verify_prereg_hashes(V2 / "PREREGISTRATION.md", "1a. v2 PREREGISTRATION.md")
    ok_h4, tot_h4 = verify_prereg_hashes(ROOT / "results" / "v4" / "PREREGISTRATION.md", "1b. v4 PREREGISTRATION.md")

    print("=== 2. LaTeX Table Verification Against results/v2/ & v3/ CSVs ===")
    all_mismatches: list[str] = []
    for name, fn in [
        ("table1.tex", check_table1_unseen),
        ("table3.tex", check_table3),
        ("table4.tex", check_table4),
        ("table5.tex", check_table5),
        ("table6.tex", check_table6),
        ("table7.tex", check_table7),
        ("table8-10.tex", check_table8_9_10),
        ("sec6.7/abs/v3", check_v3_and_prose),
    ]:
        mm = fn()
        print(f"  {name:<14}: {len(mm)} mismatch(es)")
        for m in mm:
            print(f"    - {m}")
        all_mismatches.extend(mm)

    print("\n=== 3. sn-article.tex Structural & Editorial Audit ===")
    struct_issues = check_sn_article_structural()
    print(f"  Found {len(struct_issues)} issue(s):")
    for iss in struct_issues:
        print(f"    - {iss}")

    return 0 if (ok_h2 == tot_h2 and ok_h4 == tot_h4 and not all_mismatches) else 1


if __name__ == "__main__":
    sys.exit(main())
