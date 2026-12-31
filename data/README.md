# Data Manifests, Download Scripts, and Public Annotations

Raw biological methylation datasets (~110 GB across public GEO/ArrayExpress studies) and unpublished collaborator sequencing files are not stored in Git.

## Directory Contents
- `manifest.csv` — Master inventory of `71` datasets (`68` public GEO/ArrayExpress cohorts, `1` restricted unpublished mouse OSK RRBS dataset, `2` controlled-access clinical trials).
- `download_scripts/fetch_public_dataset.py` — Downloads and SHA-256-verifies individual public datasets into `ITOA_DATA_ROOT` (refuses private/controlled datasets).
- `download_scripts/fetch_annotations.py` — Fetches and verifies public human reference annotations listed in `config/references/assets.yaml`.
- `annotations/` — Lightweight public clock coefficient tables (`Hannum`, `Horvath`, `PhenoAge`, clinical clock reference files), Loyfer published blood-lineage marker panels, and annotation fetch inventories.
- `raw/` — Default local download directory (git-ignored).

## Quick Usage
```bash
export ITOA_DATA_ROOT=/path/to/itoa_data
./run_all.sh download list
./run_all.sh --dry-run download GSE87640
./run_all.sh download GSE87640
./run_all.sh --dry-run prepare-annotations
```

## Restricted & Controlled-Access Datasets
1. **Unpublished Mouse OSK RRBS (`UNPUBLISHED_MOUSE_OSK_RRBS`):** Private collaborator dataset (Sinclair laboratory); raw FASTQ/Bismark files are excluded from this repository. Local execution of `analyses/07_reprogramming/` scripts against authorized files requires `--allow-private-osk --private-osk-dir <PATH>`.
2. **Controlled-Access Clinical Trials (`CALERIE`, `DIRECT PLUS`):** Require formal Data Access Committee (DAC) applications through the respective study portals and are excluded from automated download scripts.
