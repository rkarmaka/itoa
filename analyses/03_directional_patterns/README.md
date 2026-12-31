# 03 — Directional Methylation Patterns

Cross-sectional directional slope models (`s03_directional_models.py`), zero-crossing estimation, low-reference gain fractions, and paired donor-cluster lineage contrasts (`exploratory_hyp/`).

## Contents
- `s03_directional_models.py` — Linear vs. exponential directional trajectory models.
- `exploratory_hyp/prep.py` — Prepares binned directional cache matrices from public cohorts (`ITOA_HYP_CACHE_DIR`).
- `exploratory_hyp/e5_crossing.py`, `e6_final.py`, `e6_contrast.py` — Zero-crossing estimates, low-$q$ gain fractions, and paired donor-cluster bootstrap contrasts.

## Running
```bash
./run_all.sh --dry-run run-analysis 03
```
