# 08 — Clinical Benchmarking and Mixture Controls

Nested cross-validation benchmarking of bulk-blood ITOA metrics alongside epigenetic clocks and leukocyte deconvolution across public intervention and longitudinal cohorts, plus artificial cell-mixture controls (`GSE110554`).

## Contents
- `scripts/01`–`03*.py` — Public cohort inventory and download utilities.
- `scripts/04_build_references_and_deconv_bench.py` — Reference construction and deconvolution benchmark.
- `scripts/05_extract_cohort_features.py` — Cohort feature, clock, and deconvolution extraction.
- `scripts/06_run_clinical_validation.py` — Nested cross-validation benchmarking and decoupling analyses.
- `scripts/07_generate_figures.py` — Clinical benchmark figure generation.

## Running Tests
```bash
pytest tests/statistical/test_clinical_validation.py
```
