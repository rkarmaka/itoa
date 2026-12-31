"""Paths, prespecified constants and covariate design for the ITOA final targeted robustness analysis.

Question: in MESA CD14+ monocytes, do the age-associated reference-departure results of the ITOA framework
(results/itoa_framework_final, Stage 1-2: D = B + N and E KL(P_s||Q) = KL(Pbar||Q) + I(M;S), 65-74 vs 45-54) persist
when every age group, including the independent 45-54 reference, is standardized to one common distribution of measured
donor covariates? A secondary part repeats the unadjusted decompositions in the paired MESA CD4+ T-cell cohort.

Everything that shapes the covariate design, the balancing target, the specifications and the resampling is defined
here. r01_design_lock.py hashes this file and the derived weight cache before any adjusted methylation statistic is
computed; r02+ refuse to run if the hash changes. Inputs (read-only, never modified):
  * analyses/aging/functional_methylation_aging (A2): locked cohorts, categories, matched controls, CpG features.
  * analyses/itoa_framework_final (s01): column definitions, bootstrap seeds and the stage-1 replicate cache.
  * analyses/aging/mesa_loyfer_identity/metadata/sample_metadata_harmonized_with_ids.csv: GEO covariates.
  * data/mesa/derived/beta_v1 (GSE56046) and data/GSE56581/derived/beta_v1 (CD4) beta caches.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                            # analyses/01_mesa_discovery/final_robustness
REPO = HERE.parents[3]
DATA_ROOT = Path(os.environ.get("ITOA_DATA_ROOT", str(REPO / "data")))
sys.path.insert(0, str(REPO / "src"))
FW_DIR = REPO / "analyses/01_mesa_discovery/framework_stages"
if not FW_DIR.exists():
    FW_DIR = REPO / "analyses/itoa_framework_final"
sys.path.insert(1, str(FW_DIR))

A2 = REPO / "analyses/04_functional_architecture/functional_methylation_aging"
if not A2.exists():
    A2 = REPO / "analyses/aging/functional_methylation_aging"
BASE_META = REPO / "analyses/04_functional_architecture/mesa_loyfer_identity/metadata/sample_metadata_harmonized_with_ids.csv"
BASE_PAIRS = REPO / "analyses/04_functional_architecture/mesa_loyfer_identity/metadata/matched_donors_with_ids.csv"
MONO_CACHE = DATA_ROOT / "mesa/derived/beta_v1"
CD4_CACHE = DATA_ROOT / "GSE56581/derived/beta_v1"
FW_TAB = REPO / "results/discovery"
FW_CACHE = Path(os.environ.get("ITOA_MESA_CACHE_DIR", str(REPO / "validation_outputs/mesa_cache")))
OUT = Path(os.environ.get("ITOA_OUTPUT_DIR", str(REPO / "validation_outputs/final_robustness")))
TAB, CACHE, LOGS, FIGDIR = OUT / "tables", OUT / "_cache", OUT / "logs", OUT / "figure"
LOCK_FILE = ROOT / "reference/design_lock.json"

# ---------------------------------------------------------------- groups (A2 locked cohorts; never re-split)
GROUPS = ["REF", "45-54", "55-64", "65-74", "75+"]       # REF = 197 held-out 45-54 reference donors (R_mono)
BANDS = ["45-54", "55-64", "65-74", "75+"]
YOUNG, PRIMARY_OLD = "45-54", "65-74"
PRIMARY_GROUPS = ["REF", "45-54", "65-74"]                 # the locked primary contrast and its reference
EXPECTED_N = {"REF": 197, "45-54": 200, "55-64": 372, "65-74": 341, "75+": 90}
N_CPG_EXPECTED = 360_284

# ---------------------------------------------------------------- covariates (GEO GSE56046 characteristics)
CONTAM = ["bcell", "tcell", "nkcell", "neutro"]            # GSEA expression enrichment scores (provider-supplied indices)
# Pooling rule for sparse categorical levels (covariate counts only; no outcome): a level is kept if it has at least
# POOL_MIN donors in every group of POOL_GROUPS; other levels are pooled. Race/gender/site codes are pooled within the
# sex implied by the code (majority array-inferred sex); chip barcode-prefix groups into one "other" level.
POOL_MIN = 10
POOL_GROUPS = ["REF", "45-54", "55-64", "65-74"]
LOT_PREFIX_DIGITS = 7                                      # chip barcode prefix = proxy for BeadChip lot / processing period

# ---------------------------------------------------------------- specifications (staged, fixed before results)
SPECS = {
    "R0": [],                                              # original analysis, equal donor weights
    "R1": ["rgs"],                                         # demographic: race x gender x site (joint, pooled levels)
    "R2": ["rgs", "row", "lot"],                           # + array row (R01-R06) + chip barcode-prefix group
    "R3": ["rgs", "row", "lot", "contam"],                 # + contamination indices (mean and second moment)
}
WEIGHTED_SPECS = ["R1", "R2", "R3"]
FINAL_SPEC = "R3"                                          # final adjusted primary specification
REG_SPEC = "REG"                                           # secondary: logit-scale regression standardization
CONTAM_MOMENTS = 2                                         # balance E[x] and E[x^2] of each score (dispersion is 2nd-order)
TARGET = "pooled covariate distribution of all 1,200 monocyte donors (REF + 1,003 evaluation donors)"

# entropy balancing numerics and prespecified stability criteria (covariates only)
EB_TOL = 1e-8                                              # max |standardized imbalance|
EB_MAX_ITER = 200
STABLE_MIN_ESS_FRAC = 0.5                                  # Kish ESS / n
STABLE_MAX_WEIGHT_RATIO = 10.0                             # max weight x n
STABLE_MAX_FAIL_FRAC = 0.05                                # bootstrap refits that fail
SMD_THRESHOLD = 0.10

# regression standardization (secondary sensitivity)
LOGIT_EPS = 1e-6                                           # clip to [eps, 1 - eps] before logit (inactive: MESA beta in [0.0055, 0.9944])
REG_COVARIATES = ["rgs (pooled levels)", "row", "chip (108 fixed effects)", "contamination indices (linear)"]

# ---------------------------------------------------------------- resampling (identical to s01 for the monocyte cohort)
N_BOOT = 500
SEED_OUTCOME, SEED_REF, SEED_BLOCK = 20261208, 20261209, 20261210   # = analyses/itoa_framework_final/common.py
CHUNK = 4000
VALIDATION_CPGS, VALIDATION_SEED = 2000, 20261230

# ---------------------------------------------------------------- CD4 paired cohort (secondary)
CD4_SEED_OUTCOME, CD4_SEED_REF, CD4_SEED_BLOCK = 20261231, 20261232, 20261233
CD4_N_BOOT = 500
CD4_MIN_BAND_N = 30                                        # bands with fewer outcome donors are not analysed (75+: 7)

# ---------------------------------------------------------------- display decision (fixed before results)
# Supplementary Fig. 14d shows category excess for the same estimators as manuscript Fig. 2 (corrected drift and
# unbiased variance, weighted versions); raw-component contrasts are tabulated alongside.


def log_run(stage: str, info: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    rec = dict(stage=stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               numpy=np.__version__, pandas=pd.__version__, python=sys.version.split()[0], **info)
    with (LOGS / "run_history.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------- donor tables
def monocyte_donors() -> pd.DataFrame:
    """1,200 A2 monocyte-cohort donors with role, group and GEO covariates (participant ids stay local)."""
    co = pd.read_csv(A2 / "metadata/cohorts_with_ids.csv", dtype={"participant": str})
    co = co[co.cohort == "monocyte"].copy()
    h = pd.read_csv(BASE_META, dtype={"participant": str})
    h = h[h.cell_type == "Monocyte"][["participant", "chip", "well", "racegendersite", *CONTAM, "sex_inferred",
                                      "age_recorded", "GSM"]]
    d = co.merge(h, on="participant", how="left", validate="1:1")
    d["group"] = np.where(d.role == "reference", "REF", d.age_band)
    d["row"] = d.well.str[:3]
    d["lot"] = d.chip.astype(np.int64).astype(str).str[:LOT_PREFIX_DIGITS]
    d["rgs"] = d.racegendersite.astype(int)
    return d.reset_index(drop=True)


def pooled_levels(d: pd.DataFrame, col: str, by_sex: bool) -> tuple[pd.Series, dict]:
    """Apply the prespecified pooling rule to categorical column ``col``; returns pooled labels and the level map."""
    tab = pd.crosstab(d[col], d.group).reindex(columns=GROUPS, fill_value=0)
    keep = tab[POOL_GROUPS].min(axis=1) >= POOL_MIN
    if by_sex:
        sex = d.groupby(col).sex_inferred.agg(lambda s: s.value_counts().idxmax())
        mapping = {lv: (str(lv) if keep[lv] else f"other_{sex[lv]}") for lv in tab.index}
    else:
        mapping = {lv: (str(lv) if keep[lv] else "other") for lv in tab.index}
    return d[col].map(mapping).astype(str), mapping


def design_frame(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Donor-level balancing variables (pooled categorical levels and contamination scores)."""
    out = pd.DataFrame(index=d.index)
    out["rgs"], m_rgs = pooled_levels(d, "rgs", by_sex=True)
    out["lot"], m_lot = pooled_levels(d, "lot", by_sex=False)
    out["row"] = d.row.astype(str)
    for c in CONTAM:
        out[c] = d[c].astype(float)
    return out, dict(rgs=m_rgs, lot=m_lot)


def constraint_matrix(X: pd.DataFrame, blocks: list[str]) -> tuple[np.ndarray, list[str]]:
    """Constraint functions for entropy balancing: indicators of all but the first (sorted) level of each categorical
    block; contamination scores and their squares (CONTAM_MOMENTS = 2)."""
    cols, names = [], []
    for b in blocks:
        if b in ("rgs", "row", "lot"):
            levels = sorted(X[b].unique())
            for lv in levels[1:]:
                cols.append((X[b] == lv).to_numpy(float)); names.append(f"{b}={lv}")
        elif b == "contam":
            for c in CONTAM:
                x = X[c].to_numpy(float)
                cols.append(x); names.append(f"{c}")
                if CONTAM_MOMENTS >= 2:
                    cols.append(x * x); names.append(f"{c}^2")
        else:
            raise ValueError(b)
    if not cols:
        return np.zeros((len(X), 0)), []
    return np.column_stack(cols), names


def diagnostic_matrix(d: pd.DataFrame, X: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """Covariate terms on which balance is reported (original, unpooled levels as well as pooled ones)."""
    cols, names, kinds = [], [], []

    def add(v, nm, kind):
        cols.append(np.asarray(v, dtype=float)); names.append(nm); kinds.append(kind)
    add(d.sex_inferred.eq("F"), "female (array-inferred)", "binary")
    for lv in sorted(d.rgs.unique()):
        add(d.rgs.eq(lv), f"rgs code {lv}", "binary")
    for lv in sorted(X.rgs.unique()):
        add(X.rgs.eq(lv), f"rgs pooled {lv}", "binary")
    for lv in sorted(d.row.unique()):
        add(d.row.eq(lv), f"row {lv}", "binary")
    for lv in sorted(d.lot.unique()):
        add(d.lot.eq(lv), f"chip lot {lv}", "binary")
    for lv in sorted(X.lot.unique()):
        add(X.lot.eq(lv), f"chip lot pooled {lv}", "binary")
    for c in CONTAM:
        add(d[c], f"{c} score", "continuous")
    return np.column_stack(cols), names, kinds


def verify_lock() -> dict:
    """Refuse to run if this file, the weight cache or the A2 locked inputs changed after the design lock."""
    if not LOCK_FILE.exists():
        raise SystemExit("design lock missing: run r01_design_lock.py first")
    lock = json.loads(LOCK_FILE.read_text())
    for rel, h in lock["hashes"].items():
        p = REPO / rel
        if sha256(p) != h:
            raise SystemExit(f"locked input changed after the design lock: {rel}")
    return lock
