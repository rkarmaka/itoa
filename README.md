# ITOA

Code and mathematical framework for **An information-theoretic framework for epigenetic aging** (Ranit Karmakar, Sun Maybury-Lewis, and David A. Sinclair).

## Structure

- `src/itoa/` — Python package implementing reference-based departure, KL/entropy decompositions, finite-sample estimators, sequencing/array I/O, clinical benchmarking, and the `itoa` CLI.
- `framework/` — Canonical mathematical definitions (`core_identities.py`, `METRICS.md`), estimator index, and synthetic verification scripts (`run_simulations.py`, `verify_math_notes.py`).
- `analyses/` — Analysis scripts organized by study domain (`01_mesa_discovery/` through `08_clinical_benchmarking/`, plus cross-cohort validation scripts under `analyses/validation/`).
- `config/` — Dataset manifests (`68` public GEO/ArrayExpress entries), study/paired/developmental/sequencing YAML configs, reference annotation catalog, and pinned dependency constraints.
- `data/` — Master dataset table (`manifest.csv`), public GEO/annotation download scripts (`download_scripts/`), and public clock/lineage annotation tables (`annotations/`).
- `figures/scripts/` — Matplotlib scripts for reproducing manuscript figures from analysis outputs.
- `tests/` — Unit, statistical, synthetic, and integration tests.
- `environment/` — `Dockerfile`, `requirements.txt`, `environment.yml`, and requirements.
- `docs/examples/` — Minimal synthetic example demonstrating dataset onboarding and analysis execution.

## Installation

Requires Python 3.10+ (tested on Python 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[test,analysis]"
# Optional sequencing extras (polars, py2bit):
pip install -e ".[test,analysis,sequencing]"
```

Pinned versions used in testing are in [`config/environment/constraints-py3.12-macos-arm64.txt`](config/environment/constraints-py3.12-macos-arm64.txt); a container definition is in [`environment/Dockerfile`](environment/Dockerfile).

## Testing

All mathematical identities, finite-sample estimators, and synthetic tests run without external datasets:

```bash
./run_all.sh check-env
./run_all.sh validate-manifest
./run_all.sh test-math
./run_all.sh test-all
```

To run the slower Monte Carlo calibration suite (`@pytest.mark.slow`):

```bash
pytest tests/statistical/test_band_inference_calibration.py
```

## Public Data & Running Analyses

Raw methylation datasets (~110 GB across public GEO/ArrayExpress studies) are not stored in Git. Set `ITOA_DATA_ROOT` (or copy `config/itoa.local.example.yaml` to `itoa.local.yaml`) and fetch public datasets and annotations (see [`data/README.md`](data/README.md)):

```bash
export ITOA_DATA_ROOT=/path/to/itoa_data
./run_all.sh download list
./run_all.sh download GSE87640
./run_all.sh prepare-annotations
./run_all.sh --dry-run run-analysis 02 --out-dir outputs
```

### Access Notes
- **Public datasets:** Downloadable via `data/download_scripts/fetch_public_dataset.py` and `config/manifests/*.yaml`.
- **Unpublished mouse OSK RRBS (`UNPUBLISHED_MOUSE_OSK_RRBS`):** Private collaborator sequencing data are not included in this repository. Scripts in `analyses/07_reprogramming/` use anonymized sample identifiers (`YR1-C`–`O5-D*`) and require explicit `--allow-private-osk --private-osk-dir <PATH>` flags for local execution against authorized files.
- **Controlled-access clinical trials (`CALERIE`, `DIRECT PLUS`):** Excluded due to Data Access Committee restrictions.

## License & Citation

MIT License — see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
