"""Paths and prespecified constants for the Loyfer published-biomarker extension of the MESA–Loyfer identity analysis.

This analysis reuses, read-only, the cohort tables, beta caches, probe harmonization and Loyfer references of
``analyses/aging/mesa_loyfer_identity`` (the "base analysis"). It never writes into the base analysis. The base
analysis lock is verified on import of the base helpers, so cohorts, age definitions and the locked 8,577-CpG
panel are exactly those of the base run.

Every number that shapes panels, matching, models and resampling is defined here; stage p02 hashes these
constants with the panel tables into reference/lock.json before any age-dependent statistic is computed, and
later stages refuse to run if the hash changes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                     # analyses/aging/mesa_loyfer_published_markers
REPO = HERE.parents[3]
BASE = REPO / "analyses/aging/mesa_loyfer_identity"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(1, str(BASE / "scripts"))             # base helpers: common (as BC), data_access (as BA)

import common as BC  # noqa: E402
import data_access as BA  # noqa: E402

REF, RES, FIG, REPORTS, LOGS = (ROOT / s for s in ("reference", "results", "figures", "reports", "logs"))
LOCK_FILE = REF / "lock.json"
CACHE = RES / "_cache"

# ---------------------------------------------------------------- published biomarkers (Loyfer et al. 2023, Nature 613:355)
DOI = "10.1038/s41586-022-05580-6"
S12_URL = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05580-6/MediaObjects/"
           "41586_2022_5580_MOESM4_ESM.xlsx")
S12_FILE = REPO / "data/GSE186458/metadata/41586_2022_5580_MOESM4_ESM.xlsx"
S12_SHA256 = "b29ff29097f6bc990c81516c5b1fa0b461bff257dbe57c78dca6a622e88a5e7a"   # publisher download 2026-12-07
S12_SHEET = "Table S12"
# Table S12 lists the top-25 cell-type-specific UNMETHYLATED markers per atlas group that overlap the 450K array.
# 'Blood-T' is the atlas's pooled T-cell group (CD4 and CD8 and their subsets): these are broad T-cell markers.
# No CD4-specific group exists in Table S12 (nor in Tables S4A or S13).
TARGET_GROUPS = {"Blood-Mono+Macro": "published_mono", "Blood-T": "published_T"}
OTHER_BLOOD_GROUPS = ["Blood-B", "Blood-NK", "Blood-Granul"]       # reported for context only, never analysed

# ---------------------------------------------------------------- Loyfer specificity verification (single 450K CpG)
LOYFER_PROFILES = {                                   # label -> filename prefix pattern in the local Loyfer folders
    "Monocyte": "Blood-Monocytes", "CD4": "Blood-T-CD4", "CD8": "Blood-T-CD8", "NK": "Blood-NK",
    "B": "Blood-B", "Granulocyte": "Blood-Granulocytes",
    "CD4_naive": "Blood-T-Naive-CD4", "CD4_central_memory": "Blood-T-CenMem-CD4", "CD4_effector_memory": "Blood-T-EffMem-CD4",
}
SPEC_MIN_COV = 10                 # reads per profile for a single-CpG Loyfer value (same as base MIN_COV)
SPEC_TAU = 0.30                   # specificity margin (same as base TAU)

# ---------------------------------------------------------------- panels
NONID_MAX_DIFF = 0.10             # non-identity pool: |q_Mono - q_CD4_total| <= this (Loyfer means) ...
NONID_MAX_SUBTYPE_DIFF = 0.20     # ... and |q_Mono - q_CD4 subtype| <= this for every subtype; identity sets excluded
CGI_CLASS = {"Island": "Island", "N_Shore": "Shore", "S_Shore": "Shore", "N_Shelf": "Shelf", "S_Shelf": "Shelf",
             "OpenSea": "OpenSea"}
MATCH_FEATURES = ["q_loyfer_own", "young_mean", "young_log_sd"]   # cell-type-specific, age-slope-blind
MATCH_CALIPERS = [0.05, 0.03, 0.25]                               # beta, beta, natural-log SD units (box caliper)
K_PUBLISHED = 20                  # controls per published marker per cell type
K_LOCKED = 1                      # controls per locked identity CpG per cell type
MATCH_SEED = 20261209

# ---------------------------------------------------------------- cohort, ages, models (inherited, not redefined)
REF_AGE = BC.REF_AGE              # 50
OLD_AGE = BC.OLD_AGE              # 75
DECADE = BC.DECADE
YOUNG_BAND = BC.REF_BAND          # (45, 54): younger MESA reference band
OLD_BAND = (65, 120)              # older band used only for descriptive young-vs-old displays
GRID = (45, 75)                   # base evaluation grid (2.5th-97.5th percentile of matched age)

# ---------------------------------------------------------------- resampling and numerics
N_BOOT = 2000
BOOT_SEED = 11                    # same draws as the base s04 bootstrap (paired donors)
N_SET_BOOT = 2000                 # matched-set resampling for the generalization interval
SET_BOOT_SEED = 21
N_PERM = 2000                     # within-matched-set label permutation
PERM_SEED = 22
KL_EPS = 1e-6                     # clip for logs on raw-intensity betas (counts reported); normalized betas need none
CHUNK = 4000                      # CpGs per block in replicate regressions

PRIMARY = ("Primary: mean over CpGs of |per-CpG age slope| (beta per decade; OLS beta ~ 1 + (age-50)/10 + sex within "
           "cell type, matched cohort), published Loyfer 450K markers minus their cell-type-matched non-identity "
           "controls, averaged over monocytes and CD4 with equal weight. Resistance is concluded only when the 95% paired "
           "donor-bootstrap interval AND the donor x matched-set interval both lie entirely below 0; a difference whose "
           "donor-bootstrap interval alone excludes 0 is reported as specific to these CpGs.")


def constants() -> dict:
    keys = ["DOI", "S12_URL", "S12_SHA256", "S12_SHEET", "TARGET_GROUPS", "LOYFER_PROFILES", "SPEC_MIN_COV", "SPEC_TAU",
            "NONID_MAX_DIFF", "NONID_MAX_SUBTYPE_DIFF", "CGI_CLASS", "MATCH_FEATURES", "MATCH_CALIPERS", "K_PUBLISHED",
            "K_LOCKED", "MATCH_SEED", "REF_AGE", "OLD_AGE", "DECADE", "YOUNG_BAND", "OLD_BAND", "GRID", "N_BOOT",
            "BOOT_SEED", "N_SET_BOOT", "SET_BOOT_SEED", "N_PERM", "PERM_SEED", "KL_EPS", "PRIMARY"]
    g = globals()
    return {k: g[k] for k in keys}


def constants_hash() -> str:
    return hashlib.sha256(json.dumps(constants(), sort_keys=True, default=str).encode()).hexdigest()


sha256 = BC.sha256
md_table = BC.md_table

LOCKED_FILES = ["reference/published_markers_verified.csv", "reference/panels.json", "reference/matched_controls.csv"]


def verify_lock() -> dict:
    """Refuse to run if this analysis' lock or the base analysis' lock no longer holds."""
    BC.verify_lock()
    if not LOCK_FILE.exists():
        raise SystemExit("No lock: run p02_panels first")
    lock = json.loads(LOCK_FILE.read_text())
    if lock["constants_sha256"] != constants_hash():
        raise SystemExit("Constants changed after the lock; write a new dated lock")
    for rel, h in lock["files_sha256"].items():
        if sha256(ROOT / rel) != h:
            raise SystemExit(f"Locked file changed: {rel}")
    if lock["base_lock_sha256"] != sha256(BC.LOCK_FILE):
        raise SystemExit("Base analysis lock changed")
    return lock


def panels() -> dict:
    return json.loads((REF / "panels.json").read_text())


def log_run(stage: str, info: dict) -> None:
    import datetime
    LOGS.mkdir(exist_ok=True)
    rec = dict(stage=stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               numpy=np.__version__, **info)
    with (LOGS / "run_history.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
