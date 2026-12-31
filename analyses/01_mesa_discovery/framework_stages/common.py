"""Paths and prespecified constants for the ITOA final-framework analyses (results/itoa_framework_final).

Written before any new age statistic of Stages 1-4 was computed (2026-12-08). Inputs are read-only:
* analyses/aging/functional_methylation_aging (A2): locked cohorts (held-out 45-54 reference R_mono, 197 donors;
  1,003 outcome donors), 360,284-CpG universe, categories, matched controls (primary specification), per-CpG slopes.
* data/mesa/derived/beta_v1: GEO-normalized GSE56046 beta cache.
* ~/Downloads/ITOA_FIGURE_REVIEW_PACKET.zip: Loyfer (GSE186458) read-level per-sample metrics and displayed reads.

Prespecified choices (Stage 1-2):
* Youngest evaluation group = outcome band 45-54 (n = 200). Primary change = band 65-74 (n = 341) minus 45-54
  (largest old band); 55-64 and 75+ (n = 90) are reported as trajectory points.
* Category contrast = category change minus matched-control change (A2 primary matching; controls weight 1/k).
* Primary Stage 1 metrics: Delta D (raw; no differential small-sample bias), Delta B_c (finite-sample corrected
  drift), Delta s^2 (unbiased between-donor variance), Delta I(M;S). Raw Delta B and Delta N are reported for the
  exact identity only. Holm within each metric over the 16 primary categories.
* Uncertainty: B = 500 donor-bootstrap replicates (outcome donors resampled within band, reference donors
  independently); a second interval adds 1 Mb genomic-block resampling (A2 block ids). Basic intervals.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

A2 = REPO / "analyses/04_functional_architecture/functional_methylation_aging"
OUT = Path(os.environ.get("ITOA_FRAMEWORK_OUT_DIR", str(REPO / "validation_outputs/framework_stages")))
TAB, FIG, LOG = OUT / "tables", OUT / "figures", OUT / "logs"
CACHE = OUT / "_cache"
BETA_CACHE = REPO / "data/mesa/derived/beta_v1"
PACKET = Path(os.environ.get("ITOA_REVIEW_PACKET_ZIP", str(REPO / "data/raw/ITOA_FIGURE_REVIEW_PACKET.zip")))
PACKET_ROOT = "ITOA_FIGURE_HANDOFF/"

CELL = "Monocyte"
BANDS = ["45-54", "55-64", "65-74", "75+"]
YOUNG, PRIMARY_OLD = "45-54", "65-74"
REF_AGE, DECADE = 50.0, 10.0

N_BOOT = 500
SEED_OUTCOME, SEED_REF, SEED_BLOCK = 20261208, 20261209, 20261210
CHUNK = 4000
KL_EPS_GRID = [0.0, 1e-6, 1e-4, 1e-3, 1e-2]       # regularization sensitivity (0 = none; MESA betas are interior)
Q_BIN_EDGES = np.round(np.linspace(0, 1, 21), 2)  # 20 bins of width 0.05 for youthful methylation q
Q_STRATA = [(0.0, 0.2, "low"), (0.2, 0.8, "mid"), (0.8, 1.0001, "high")]

# Stage 3 (model comparison)
SUBSET_PER_QBIN = 1000      # stratified CpG subset: up to 1,000 CpGs per 0.05-wide q bin
SUBSET_SEED = 20261211
CV_FOLDS, CV_SEED = 5, 20261212
RATE_GRID = np.concatenate([[0.0], np.geomspace(1e-4, 3.0, 160)])   # per decade
STABLE_SLOPE = 0.001         # |b| < 0.001 beta/decade and BH q >= 0.05 -> "stable" (descriptive)


def primary_categories() -> list[str]:
    import pandas as pd
    d = pd.read_csv(A2 / "reference/category_definitions.csv")
    return d.loc[d.tier == "primary", "category"].tolist()


def log_run(stage: str, info: dict) -> None:
    import datetime
    LOG.mkdir(parents=True, exist_ok=True)
    rec = dict(stage=stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               numpy=np.__version__, **info)
    with (LOG / "run_history.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
