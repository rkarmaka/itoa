#!/usr/bin/env bash
# Top-level non-destructive execution interface for ITOA (v1.0.0 public code release).
#
# Safeguards:
#   1. All generated outputs default to an isolated directory (validation_outputs/).
#   2. Supports --dry-run on every command.
#   3. Private collaborator OSK analyses strictly require BOTH --allow-private-osk AND
#      --private-osk-dir <PATH>.
#   4. Blocked analyses explicitly report BLOCKED and exit cleanly without pretending they can run.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/itoa_mplconfig}"
mkdir -p "$MPLCONFIGDIR"

DRY_RUN=0
OUT_DIR="${ITOA_OUTPUT_DIR:-$REPO_ROOT/validation_outputs}"
DATA_ROOT="${ITOA_DATA_ROOT:-$REPO_ROOT/data/raw}"
ALLOW_PRIVATE_OSK=0
PRIVATE_OSK_DIR="${ITOA_PRIVATE_OSK_DIR:-}"
PYTHON_BIN="${ITOA_PYTHON:-}"

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "ERROR: No python3 interpreter found. Set ITOA_PYTHON=/path/to/python." >&2
    exit 1
  fi
fi

usage() {
  cat <<'EOF'
Usage: ./run_all.sh [OPTIONS] <COMMAND> [ARGS]

Global Options:
  --dry-run                    Print actions without executing commands
  --out-dir <DIR>              Isolated output directory (default: ./validation_outputs)
  --data-root <DIR>            Public data root (default: $ITOA_DATA_ROOT or ./data/raw)
  --allow-private-osk          Explicit authorization flag for private collaborator OSK RRBS analyses
  --private-osk-dir <DIR>      Explicit path to local private OSK RRBS directory
  -h, --help                   Show this help message

Commands:
  check-env                    Verify Python version, package imports, itoa checkout path, and CLI tools
  validate-manifest            Validate data/manifest.csv and all YAML dataset manifests
  download <DATASET|list>      Download a single public dataset (refuses private/controlled datasets)
  prepare-annotations          Download/verify public human reference annotations (assets.yaml)
  test-math                    Run mathematical identity pytest suite and deterministic simulations
  test-all                     Run complete non-destructive pytest suite (unit/stat/synthetic/integration)
  run-analysis <01..08>        Run or report readiness/blockers for a specific analysis domain (01..08)
  generate-figures [FIG]       Run manuscript figure scripts into isolated --out-dir/figures
  run-public                   Run all locally executable, public-data-independent verification steps
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --allow-private-osk) ALLOW_PRIVATE_OSK=1; shift ;;
    --private-osk-dir) PRIVATE_OSK_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

if [[ ${#POSITIONAL[@]} -eq 0 ]]; then
  usage
  exit 1
fi

CMD="${POSITIONAL[0]}"
ARG1="${POSITIONAL[1]:-}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN] %s\n' "$*"
  else
    "$@"
  fi
}

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND="Agg"
export ITOA_REPO_ROOT="$REPO_ROOT"
export ITOA_DATA_ROOT="$DATA_ROOT"
export ITOA_RESULTS_ROOT="$OUT_DIR/results"

case "$CMD" in
  check-env)
    echo "=== ITOA Environment Check ==="
    echo "Repository:  $REPO_ROOT"
    echo "Python:      $PYTHON_BIN"
    echo "Data root:   $DATA_ROOT"
    echo "Output dir:  $OUT_DIR"
    run_cmd "$PYTHON_BIN" -c "
import sys, pathlib, itoa
import numpy, scipy, pandas, matplotlib, statsmodels, yaml, pytest
print('Python version:', sys.version.split()[0])
print('itoa package:  ', pathlib.Path(itoa.__file__).resolve())
assert pathlib.Path(itoa.__file__).resolve().is_relative_to(pathlib.Path('$REPO_ROOT/src').resolve()), 'Wrong itoa checkout!'
for mod in [numpy, scipy, pandas, matplotlib, statsmodels, yaml, pytest]:
    print(f'  {mod.__name__:12s} {getattr(mod, \"__version__\", \"ok\")}')
for opt in ['pyarrow', 'polars', 'PIL', 'py2bit', 'bioframe']:
    try:
        m = __import__(opt)
        print(f'  {opt:12s} {getattr(m, \"__version__\", \"installed\")}')
    except ImportError:
        print(f'  {opt:12s} NOT INSTALLED (optional)')
"
    for bin_name in git shasum; do
      if command -v "$bin_name" >/dev/null 2>&1; then
        echo "  CLI $bin_name: $(command -v "$bin_name")"
      else
        echo "  CLI $bin_name: NOT FOUND"
      fi
    done
    ;;

  validate-manifest)
    echo "=== Validating data/manifest.csv and YAML manifests ==="
    run_cmd "$PYTHON_BIN" -c "
import csv, pathlib
from itoa.manifests import load_manifests
root = pathlib.Path('$REPO_ROOT')
with (root / 'data/manifest.csv').open() as f:
    rows = list(csv.DictReader(f))
print(f'data/manifest.csv rows: {len(rows)} (public={sum(r[\"access_status\"]==\"public\" for r in rows)}, private={sum(r[\"access_status\"]==\"private_restricted\" for r in rows)}, controlled={sum(r[\"access_status\"]==\"controlled_access_not_downloaded\" for r in rows)})')
ym = load_manifests(root / 'config/manifests')
print(f'YAML manifests loaded cleanly: {len(ym)}')
"
    ;;

  download)
    if [[ -z "$ARG1" ]]; then
      echo "ERROR: Specify a public dataset accession or 'list' (e.g., ./run_all.sh download GSE87640)." >&2
      exit 1
    fi
    EXTRA=()
    [[ "$DRY_RUN" -eq 1 ]] && EXTRA+=("--dry-run")
    "$PYTHON_BIN" "$REPO_ROOT/data/download_scripts/fetch_public_dataset.py" --dataset "$ARG1" --data-root "$DATA_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;

  prepare-annotations)
    EXTRA=()
    [[ "$DRY_RUN" -eq 1 ]] && EXTRA+=("--dry-run")
    "$PYTHON_BIN" "$REPO_ROOT/data/download_scripts/fetch_annotations.py" --data-root "$DATA_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;

  test-math)
    echo "=== Running Mathematical Identity Tests & Deterministic Simulations ==="
    run_cmd env -u ITOA_DATA_ROOT -u ITOA_RESULTS_ROOT -u ITOA_REPO_ROOT "$PYTHON_BIN" -m pytest -q tests/mathematical/
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/framework/simulations/run_simulations.py" --out-dir "$OUT_DIR/simulations"
    ;;

  test-all)
    echo "=== Running Full Non-Destructive Test Suite (excluding @pytest.mark.slow MC harness) ==="
    run_cmd env -u ITOA_DATA_ROOT -u ITOA_RESULTS_ROOT -u ITOA_REPO_ROOT "$PYTHON_BIN" -m pytest -q -m "not slow" tests/
    ;;

  generate-figures)
    FIG_OUT="$OUT_DIR/figures"
    echo "=== Generating Figures into Isolated Directory: $FIG_OUT ==="
    export ITOA_FIG_OUT_DIR="$FIG_OUT"
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/itoa_mpl"
    if [[ -n "$ARG1" ]]; then
      SCRIPT="$(ls "$REPO_ROOT/figures/scripts/${ARG1}"*_make_*.py 2>/dev/null | head -n 1 || true)"
      if [[ -z "$SCRIPT" ]]; then
        echo "ERROR: No figure script matching prefix '$ARG1' (use 01..16 or 18..25)." >&2
        exit 1
      fi
      run_cmd "$PYTHON_BIN" "$SCRIPT"
    else
      for s in "$REPO_ROOT"/figures/scripts/[0-2][0-9]_make_*.py; do
        run_cmd "$PYTHON_BIN" "$s"
      done
    fi
    echo "Note: figures/scripts/17_export_osk_s4_s5_data.py requires private OSK data and is skipped here."
    ;;

  run-analysis)
    case "$ARG1" in
      01|01_mesa_discovery)
        echo "Analysis 01 (MESA Discovery): Public common pipeline READY TO RUN (requires GSE56046 under $DATA_ROOT)."
        run_cmd "$PYTHON_BIN" -m itoa.cli study run "$REPO_ROOT/config/studies/gse56046_cd14_benchmark.yaml"
        ;;
      02|02_cross_population_replication)
        echo "Analysis 02 (Cross-Population Replication): READY TO RUN with 15 public GEO cohorts under $DATA_ROOT."
        for cfg in "$REPO_ROOT"/config/studies/*.yaml; do
          run_cmd "$PYTHON_BIN" -m itoa.cli study run "$cfg"
        done
        for cfg in "$REPO_ROOT"/config/paired/*.yaml; do
          run_cmd "$PYTHON_BIN" -m itoa.cli paired run "$cfg"
        done
        ;;
      03|03_directional_patterns)
        echo "Analysis 03 (Directional Patterns): Rebuilds ITOA_HYP_CACHE_DIR via prep.py from public GEO cohorts."
        export ITOA_HYP_CACHE_DIR="$OUT_DIR/03_hyp"
        run_cmd "$PYTHON_BIN" "$REPO_ROOT/analyses/03_directional_patterns/exploratory_hyp/prep.py"
        run_cmd "$PYTHON_BIN" "$REPO_ROOT/analyses/03_directional_patterns/exploratory_hyp/e5_crossing.py"
        run_cmd "$PYTHON_BIN" "$REPO_ROOT/analyses/03_directional_patterns/exploratory_hyp/e6_final.py"
        ;;
      04|04_functional_architecture)
        echo "Analysis 04 (Functional Architecture): 26-pop replication READY TO RUN via Analysis 02; MESA lineage/functional scripts under analyses/04_functional_architecture/."
        run_cmd "$PYTHON_BIN" -m pytest -q "$REPO_ROOT/tests/statistical/test_category_aging.py" "$REPO_ROOT/tests/statistical/test_marker_fidelity.py"
        ;;
      05|05_development)
        echo "Analysis 05 (Development): Human V1 developmental cohorts READY TO RUN."
        for cfg in "$REPO_ROOT"/config/developmental/*.yaml; do
          run_cmd "$PYTHON_BIN" -m itoa.cli developmental run "$cfg"
        done
        ;;
      06|06_molecular_organization)
        echo "Analysis 06 (Molecular Organization): Wave 4 sequencing READY TO RUN."
        for cfg in "$REPO_ROOT"/config/sequencing/*.yaml; do
          run_cmd "$PYTHON_BIN" -m itoa.cli sequencing run "$cfg"
        done
        ;;
      07|07_reprogramming)
        if [[ "$ALLOW_PRIVATE_OSK" -ne 1 || -z "$PRIVATE_OSK_DIR" ]]; then
          echo "BLOCKED: Analysis 07 mouse OSK RRBS uses private unpublished collaborator data." >&2
          echo "To run authorized local OSK reproduction, pass BOTH:" >&2
          echo "  --allow-private-osk --private-osk-dir <PATH_TO_PRIVATE_OSK_DIR>" >&2
          echo "Public GSE165179 can be run directly via analyses/07_reprogramming/public_reprogramming/." >&2
          exit 2
        fi
        echo "Authorized private OSK run -> isolated output dir: $OUT_DIR/07_reprogramming"
        run_cmd "$PYTHON_BIN" "$REPO_ROOT/analyses/07_reprogramming/osk_mutual_information/mi.py" \
          --allow-private-osk --private-osk-dir "$PRIVATE_OSK_DIR" --out-dir "$OUT_DIR/07_reprogramming/osk_mi"
        run_cmd "$PYTHON_BIN" "$REPO_ROOT/figures/scripts/17_export_osk_s4_s5_data.py" \
          --allow-private-osk --private-osk-dir "$PRIVATE_OSK_DIR" --out-dir "$OUT_DIR/07_reprogramming/osk_s4_s5"
        ;;
      08|08_clinical_benchmarking)
        echo "Analysis 08 (Clinical Benchmarking): READY TO RUN after downloading public cohorts via scripts/03*.py."
        echo "Note: CALERIE and DIRECT PLUS are controlled-access and explicitly excluded."
        run_cmd "$PYTHON_BIN" -m pytest -q "$REPO_ROOT/tests/statistical/test_clinical_validation.py"
        ;;
      *)
        echo "ERROR: Specify analysis 01..08 (e.g., ./run_all.sh --dry-run run-analysis 02)." >&2
        exit 1
        ;;
    esac
    ;;

  run-public)
    echo "=== Running Public Verification Workflow (Dry-run=$DRY_RUN) ==="
    "$0" $([[ "$DRY_RUN" -eq 1 ]] && echo "--dry-run") --out-dir "$OUT_DIR" --data-root "$DATA_ROOT" check-env
    "$0" $([[ "$DRY_RUN" -eq 1 ]] && echo "--dry-run") --out-dir "$OUT_DIR" --data-root "$DATA_ROOT" validate-manifest
    "$0" $([[ "$DRY_RUN" -eq 1 ]] && echo "--dry-run") --out-dir "$OUT_DIR" --data-root "$DATA_ROOT" test-math
    "$0" $([[ "$DRY_RUN" -eq 1 ]] && echo "--dry-run") --out-dir "$OUT_DIR" --data-root "$DATA_ROOT" test-all
    ;;

  *)
    echo "ERROR: Unknown command '$CMD'." >&2
    usage
    exit 1
    ;;
esac
