"""Run the Loyfer published-biomarker extension end to end (restartable; the lock stage never re-runs).

Usage (from this folder):
  ../../../.venv/bin/python run_published_markers.py            # run every stage whose outputs are missing
  ../../../.venv/bin/python run_published_markers.py --force    # re-run every stage except p02 (lock)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = str((ROOT / "../../../.venv/bin/python").resolve())
STAGES = [
    ("p00_table_s12", ["scripts/p00_table_s12.py"], ["reference/loyfer_table_s12_all.csv"]),
    ("p01_markers", ["scripts/p01_markers.py"], ["reference/published_markers_verified.csv"]),
    ("p02_panels", ["scripts/p02_panels.py"], ["reference/lock.json"]),                       # never forced
    ("p03_compute_normalized", ["scripts/p03_compute.py", "--beta", "normalized"], ["results/_cache/normalized_cpg_boot.npz"]),
    ("p03_compute_raw", ["scripts/p03_compute.py", "--beta", "raw"], ["results/_cache/raw_cpg_boot.npz"]),
    ("p04_tests_normalized", ["scripts/p04_tests.py", "--beta", "normalized"], ["results/normalized/primary_test.csv"]),
    ("p04_tests_raw", ["scripts/p04_tests.py", "--beta", "raw"], ["results/raw/primary_test.csv"]),
    ("p04b_posthoc_contamination", ["scripts/p04b_posthoc_contamination.py"], ["results/normalized/posthoc_contamination_adjusted.csv"]),
    ("p05_figures", ["scripts/p05_figures.py"], ["figures/Fig6_cpg_age_effect_distributions.pdf"]),
    ("p06_summary", ["scripts/p06_summary.py"], ["results/statistical_tests.csv"]),
]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    force = ap.parse_args().force
    (ROOT / "logs").mkdir(exist_ok=True)
    for name, cmd, sentinels in STAGES:
        done = all((ROOT / s).exists() for s in sentinels)
        if done and (not force or name == "p02_panels"):
            print(f"skip {name}"); continue
        print(f"run  {name}", flush=True)
        with (ROOT / "logs" / f"{name}.log").open("w") as log:
            r = subprocess.run([PY, "-I", *cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            print(f"{name} failed; see logs/{name}.log"); return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
