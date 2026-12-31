# 02 — Cross-Population Replication

Prespecified and exploratory replication across 15 public human cohorts (26 prespecified and 5 exploratory sorted cell populations) plus 6 within-study paired lineage contrasts.

## Contents
- `replication_plan/` — Pre-defined estimands (`estimands.csv`), designs, and power tables.
- `../studies.yaml` — Declarative study/manifest cross-reference registry.

## Running
```bash
./run_all.sh --dry-run run-analysis 02
# Or execute all study and paired configs via the CLI:
for cfg in config/studies/*.yaml; do python -m itoa.cli study run "$cfg"; done
for cfg in config/paired/*.yaml; do python -m itoa.cli paired run "$cfg"; done
```
