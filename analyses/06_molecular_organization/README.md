# 06 — Single-Molecule and Joint Organization

Multi-CpG joint entropy ($H_{\mathrm{joint}}$), total correlation ($\mathrm{TC}$), and count-based sequencing analyses across WGBS and single-cell/bulk RRBS cohorts (`GSE104405`, `GSE110728`, `GSE158067`, `GSE222340`, `GSE186458`).

## Contents
- `s04_joint_organization.py` — Multi-CpG joint entropy and total correlation estimation.
- `build_loyfer_v4_slope_table.py` — Donor-level slope aggregation for WGBS multi-CpG summaries.
- `figure_readlevel_entropy.py` — Read-level entropy summary plots.

## Running
```bash
./run_all.sh --dry-run run-analysis 06
```
