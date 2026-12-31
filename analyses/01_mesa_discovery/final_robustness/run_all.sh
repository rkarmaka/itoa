#!/usr/bin/env bash
# ITOA final targeted robustness analysis: full pipeline (about 20 min on a 12-core M2 Pro).
# r01 refuses to overwrite the design lock; on a re-run it is skipped (the lock and the weight cache are reused).
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
S=analyses/aging/final_robustness/scripts
$PY -m pytest -q tests/test_balancing.py
$PY -I $S/r00_covariate_audit.py
[ -f analyses/aging/final_robustness/reference/design_lock.json ] || $PY -I $S/r01_design_lock.py
$PY -I $S/r02_compute.py          # ~11 min: one pass over the monocyte beta cache (R0-R3, REG; B = 500)
$PY -I $S/r03_statistics.py
$PY -I $S/r03b_donor_level_posthoc.py   # post hoc (outside the lock)
$PY -I $S/r04_cd4_paired.py       # ~5 min: paired monocyte + CD4 pass
$PY -I $S/r05_validate.py
$PY -I $S/r06_figure.py
$PY -I $S/r08_check_report_numbers.py      # requires the written reports
$PY -I $S/r07_manifest.py
