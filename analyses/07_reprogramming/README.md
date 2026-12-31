# 07 — Partial Reprogramming

Count-based quadratic decomposition, chromatin-matched Polycomb/bivalent contrasts, and fixed-depth youthful-reference mutual information ($I_m$) for mouse OSK RRBS and public reprogramming datasets (`GSE165179`, `GSE156557`, `GSE247179`).

## Contents
- `osk_polycomb/` — Genome-wide and Polycomb/bivalent `mm10` analyses (`run_step0_reproduction.py`, `run_step1_regions.py`, `run_step2_contrasts.py`, `fetch_mm10_annotations.py`).
- `osk_mutual_information/` — Exact hypergeometric fixed-depth mutual information (`mi.py`, `split.py`).
- `public_reprogramming/` — Public cohort analyses (`GSE165179`, `GSE247179`).

## Data Access
Private mouse OSK RRBS files are excluded from this repository. Local execution against authorized collaborator files requires explicit `--allow-private-osk --private-osk-dir <PATH>` arguments.
