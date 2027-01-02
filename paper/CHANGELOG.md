# Changelog (`paper-v1`)

## Phase 0 — Setup and Audit
- Created branch `paper-v1` from `q1-v2-audit` (`381d45a`).
- Extracted `OASA_EKF_fixed_source.zip` into `paper/` (keeping `results/v2/` and frozen code untouched).
- Added `paper/scripts/check_numbers.py` to verify `results/v2/PREREGISTRATION.md` SHA-256 hashes (8/8 matched after Windows CRLF->LF normalization) and cross-check `table1.tex`, `table3.tex`–`table10.tex` against `results/v2/` CSVs (0 mismatches).
- Added `paper/Q1_GAP_REPORT.md` documenting ranked Q1 rejection risks and structural issues (including commented-out `\abstract` in `paper/sn-article.tex`, missing local `pdflatex`, `22` vs `21` Table 5 caption mismatch, and internal `Task` identifiers in prose).
