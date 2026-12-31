"""Paths and prespecified constants for the MESA–Loyfer cellular-identity information analysis.

Every number that shapes the identity panel, the cohorts, the age grid, the reference age, the
models and the resampling plans is defined here before any age-dependent result exists. Stage
s05_lock hashes these constants together with the panel and cohort tables; later stages refuse to
run if the hash changes. Changing a value requires a new, dated lock.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # analyses/aging/mesa_loyfer_identity
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))

# ---------------------------------------------------------------- output folders
META, REF, RES, FIG, SUPP, REPORTS, LOGS = (ROOT / s for s in
                                            ("metadata", "reference", "results", "figures",
                                             "supplementary_figures", "reports", "logs"))
LOCK_FILE = REF / "lock.json"

# ---------------------------------------------------------------- inputs
MONO_SERIES = REPO / "data/mesa/GSE56046_series_matrix.txt.gz"
MONO_CACHE = REPO / "data/mesa/derived/beta_v1"
MONO_RAWBETA = REPO / "data/mesa/derived/raw_beta_paired_v1"
CD4_SERIES = REPO / "data/GSE56581/metadata/GSE56581_series_matrix.txt.gz"
CD4_RAW = REPO / "data/GSE56581/raw"
CD4_CACHE = REPO / "data/GSE56581/derived/beta_v1"
CD4_RAWBETA = REPO / "data/GSE56581/derived/raw_beta_v1"
LOYFER_ROOT = Path(os.environ.get("ITOA_LOYFER_DIR", str(REPO / "data/raw/loyfer")))
LOYFER_MANIFEST = LOYFER_ROOT / "manifest.csv"
LOYFER_RAW = LOYFER_ROOT / "blood_hg38_beta"                     # core blood (existing)
LOYFER_SUBTYPE_DIR = LOYFER_ROOT / "cd4_subtypes_hg38_beta"      # added by s00_fetch
CPG_INDEX = REPO / "data/GSE186458/derived/hg38_cpg_index"
HM450_HG38 = REPO / "data/annotations/infinium/HM450.hg38.manifest.tsv.gz"
HM450_MASK = REPO / "data/annotations/infinium/HM450.hg38.mask.tsv.gz"
HM450_ILLUMINA = REPO / "data/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
E029 = REPO / "data/E029_15_coreMarks_mnemonics.bed.gz"
EXISTING_LOCKED_PANEL = REPO / "locked_cpgs.csv"                 # monocyte-vs-5-lineage panel (preserved, not used as primary)
EXISTING_IF_PANEL = REPO / "results/identity_fidelity/02_panel/identity_panel.csv"

# ---------------------------------------------------------------- Loyfer reference definitions
# Core blood profiles share donors 49, 51, 54 (paired); CD4 subtype profiles come from other donors.
LOYFER_GROUPS = {
    "Monocyte": "Blood-Monocytes",
    "CD4_total": "Blood-T-CD4",
    "CD4_naive": "Blood-T-Naive-CD4",
    "CD4_central_memory": "Blood-T-CenMem-CD4",
    "CD4_effector_memory": "Blood-T-EffMem-CD4",
}
CD4_SUBTYPES = ["CD4_naive", "CD4_central_memory", "CD4_effector_memory"]
POOLED_CD4_WEIGHTS = {"CD4_naive": 1 / 3, "CD4_central_memory": 1 / 3, "CD4_effector_memory": 1 / 3}  # equal, documented
PRIMARY_CD4_REFERENCE = "CD4_total"          # matches the MESA anti-CD4 bead gate (total CD4)

# ---------------------------------------------------------------- probe harmonization (age-blind)
AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
MASK_RULE = "exclude any probe listed with a non-empty Zhou maskUniq (non-unique, mapping and all SNP masks, any population)"
MIN_COV = 10                     # reads in every Loyfer profile used for selection
MAX_DET_FAIL_FRAC = 0.01         # detection P > 0.01 in at most 1% of arrays, separately in each series

# ---------------------------------------------------------------- identity panel rule (Loyfer only)
TAU = 0.30                       # |monocyte - CD4| >= TAU, same sign, in every paired donor (total CD4) ...
TAU_SUBTYPE = 0.30               # ... and against every CD4 subtype profile (lineage identity, subtype-robust)
SUBTYPE_RANGE_MAX = 0.20         # 'subtype-variable' identity CpGs: CD4 subtype means range > this (analysed separately)
PANEL_SIZES = [100, 500, 1000, 5000, "all"]
LODO_RETENTION_MIN = 0.95        # primary = largest prespecified size whose LODO retention >= this
LODO_HALF_MARGIN = 0.5           # retained = same sign and |diff| >= TAU * LODO_HALF_MARGIN in the held-out donor
INVARIANT_MAX = 0.05             # Loyfer-invariant control CpGs: |monocyte - CD4| < this in every donor and subtype
N_RANDOM_PANELS = 20
PANEL_SEED = 20261208

# ---------------------------------------------------------------- cohorts and ages (recorded GEO age = MESA Exam 1 age)
MIN_AGE = 45                     # the monocyte series has 2 arrays below 45; previous analyses used >= 45
AGE_BANDS_PROVISIONAL = [(45, 54), (55, 64), (65, 74), (75, 120)]
MIN_DONORS_PER_BAND = 20         # bands below this merge into the adjacent younger band (rule fixed before MI)
REF_AGE = 50.0                   # younger-adult reference age for retention and dB scores
REF_BAND = (45, 54)              # donors used where a same-platform reference band is required
ALT_REF_AGES = [47.5, 55.0]      # sensitivity
OLD_AGE = 75.0                   # contrast age: change per decade = (I(75) - I(50)) / 2.5
GRID_QUANTILES = (0.025, 0.975)  # evaluation grid limited to these quantiles of matched-donor recorded age
DECADE = 10.0

# ---------------------------------------------------------------- models and resampling
CLIP_EPS = 1e-6                  # primary clip for logs that need it (reverse KL, raw-intensity betas)
CLIP_SENSITIVITY = [1e-3, 1e-4, 1e-6, 1e-9]
N_BOOT = 2000
BOOT_SEED = 11
N_PERM = 1000
PERM_SEED = 12
N_BALANCED = 200                 # balanced-subsampling replicates for band comparisons
BALANCED_SEED = 13
DECODER_FOLDS = 10
DECODER_SEED = 14
DECODER_LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
YOUNG_TRAIN_MAX_AGE = 59         # younger-trained decoder: train on recorded age <= 59, test on >= 60
CONTAM_MONO = ["bcell", "tcell", "nkcell", "neutro"]   # GSE56046 expression-based contamination scores
CONTAM_CD4 = ["bcell", "mono", "nkcell", "neutro"]     # GSE56581 (no tcell score; 'mono' is monocyte contamination)
N_BACKGROUND = 20000             # fixed random background panel for genome-wide disorder metrics
BACKGROUND_SEED = 15


def constants() -> dict:
    keys = ["LOYFER_GROUPS", "CD4_SUBTYPES", "POOLED_CD4_WEIGHTS", "PRIMARY_CD4_REFERENCE", "AUTOSOMES", "MASK_RULE",
            "MIN_COV", "MAX_DET_FAIL_FRAC", "TAU", "TAU_SUBTYPE", "SUBTYPE_RANGE_MAX", "PANEL_SIZES", "LODO_RETENTION_MIN",
            "LODO_HALF_MARGIN", "INVARIANT_MAX", "N_RANDOM_PANELS", "PANEL_SEED", "MIN_AGE", "AGE_BANDS_PROVISIONAL",
            "MIN_DONORS_PER_BAND", "REF_AGE", "REF_BAND", "ALT_REF_AGES", "OLD_AGE", "GRID_QUANTILES", "DECADE",
            "CLIP_EPS", "CLIP_SENSITIVITY", "N_BOOT", "BOOT_SEED", "N_PERM", "PERM_SEED", "N_BALANCED", "BALANCED_SEED",
            "DECODER_FOLDS", "DECODER_SEED", "DECODER_LAMBDAS", "YOUNG_TRAIN_MAX_AGE", "CONTAM_MONO", "CONTAM_CD4",
            "N_BACKGROUND", "BACKGROUND_SEED"]
    g = globals()
    return {k: g[k] for k in keys}


def constants_hash() -> str:
    return hashlib.sha256(json.dumps(constants(), sort_keys=True, default=str).encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frame_hash(df) -> str:
    return hashlib.sha256(df.to_csv(index=True).encode()).hexdigest()


def verify_lock() -> dict:
    """Refuse to continue if the lock is missing or constants/locked tables changed."""
    if not LOCK_FILE.exists():
        raise SystemExit("No lock: run stage s05_lock first")
    lock = json.loads(LOCK_FILE.read_text())
    if lock["constants_sha256"] != constants_hash():
        raise SystemExit("Constants changed after the lock; write a new dated lock")
    for rel, h in lock["files_sha256"].items():
        if sha256(ROOT / rel) != h:
            raise SystemExit(f"Locked file changed: {rel}")
    return lock


def md_table(header, rows) -> str:
    def fmt(x):
        if isinstance(x, (bool, np.bool_)):
            return "yes" if x else "no"
        if isinstance(x, (int, np.integer)):
            return f"{int(x):,}"
        if isinstance(x, (float, np.floating)):
            return "NA" if not np.isfinite(x) else f"{x:.4g}"
        return str(x)
    out = ["| " + " | ".join(map(str, header)) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(out)
