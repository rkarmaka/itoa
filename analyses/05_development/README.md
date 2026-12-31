# 05 — Developmental Remodeling

Reference-based departure and systematic-vs-dispersion decomposition across human developmental cohorts (`GSE289184` SATB2+ neurons, `GSE288076` naive CD4+ T cells, `GSE159526` placental cell types).

## Running
```bash
./run_all.sh --dry-run run-analysis 05
# Or run individual developmental configs:
for cfg in config/developmental/*.yaml; do python -m itoa.cli developmental run "$cfg"; done
```
