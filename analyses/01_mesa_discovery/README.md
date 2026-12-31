# 01 — MESA Discovery Analysis

Discovery and robustness analysis of MESA CD14+ monocytes (`GSE56046`) and paired CD4+ T cells (`GSE56581`).

## Contents
- `framework_stages/` — Core moment, decomposition, and sensitivity scripts (`s01`–`s07`).
- `final_robustness/` — Covariate-balanced (`R0`–`R3`) band contrasts, category contrasts, and paired CD4+ comparisons.
- `exploratory_hyp/` — Alignment, tail, and variance-to-MI approximation checks (`e1`–`e3`).
- `package_validation/` — Package parity and bootstrap scripts.
- `legacy_a1/` — Original regional analysis scripts (`--self-test` isolated).

## Running
```bash
python -m itoa.cli study run config/studies/gse56046_cd14_benchmark.yaml
```
