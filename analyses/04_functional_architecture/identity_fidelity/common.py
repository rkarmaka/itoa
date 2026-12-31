"""Shared paths and prespecified constants for the identity-fidelity study.

Every number that shapes the marker panel, the matched controls, the reference or the age
model is defined here, before any age-effect result exists, and is hashed into the lock file
(04_lock.py). Changing a value after the lock invalidates the lock.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

OUT = REPO / "results/identity_fidelity"
AUDIT, PANEL, TRANSFER, LOCK, AGE, FIGURES = (OUT / s for s in
                                              ("01_audit", "02_panel", "03_transfer", "04_lock", "05_monocyte_age", "06_figures"))

# ----- inputs
LOYFER_RAW = Path(os.environ.get("ITOA_LOYFER_DIR", str(REPO / "data/raw/loyfer"))) / "blood_hg38_beta"
LOYFER_CACHED = Path(os.environ.get("ITOA_LOYFER_DIR", str(REPO / "data/raw/loyfer"))) / "beta"          # earlier full-genome .npy caches
CPG_INDEX = REPO / "data/GSE186458/derived/hg38_cpg_index"
LOYFER_DERIVED = REPO / "data/GSE186458/derived/blood_panel_v1"
FEAS_MANIFEST = REPO / "results/identity_feasibility/sample_manifest.csv"
HM450_HG38 = REPO / "data/annotations/infinium/HM450.hg38.manifest.tsv.gz"
EPIC_HG38 = REPO / "data/annotations/infinium/EPIC.hg38.manifest.tsv.gz"
HM450_ILLUMINA = REPO / "data/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
E029 = REPO / "data/E029_15_coreMarks_mnemonics.bed.gz"                          # hg19, descriptive only
MESA_SERIES = REPO / "data/mesa/GSE56046_series_matrix.txt.gz"
MESA_CACHE = REPO / "data/mesa/derived/beta_v1"
MESA_SPLIT = REPO / "results/aging/GSE56046/regional/donor_manifest.csv"         # frozen 45-49 reference split
CD4_SERIES = REPO / "data/GSE56581/metadata/GSE56581_series_matrix.txt.gz"
ROY_CACHE = REPO / "data/GSE184269/derived/epic_qc_v1"
ROY_PREDICTIONS = REPO / "results/identity_decoding/heldout_predictions.csv"

# ----- atlas lineages (Loyfer core blood populations; three donors each, paired)
LINEAGES = ["Monocyte", "Granulocyte", "B", "NK", "CD4_T", "CD8_T"]
LOYFER_POPULATION = {"Monocyte": "Blood-Monocytes", "Granulocyte": "Blood-Granulocytes", "B": "Blood-B",
                     "NK": "Blood-NK", "CD4_T": "Blood-T-CD4", "CD8_T": "Blood-T-CD8"}
TARGET = "Monocyte"
COMPARATORS = [x for x in LINEAGES if x != TARGET]      # equal weights 1/5
ROY_LINEAGE = {"Monocyte": "Monocyte", "Naive_B": "B", "Naive_CD4_T": "CD4_T", "NK": "NK"}

# ----- prespecified panel rules (fixed before any age-effect estimate)
MIN_COV = 10              # reads, in every one of the 18 core atlas samples
TAU = 0.30                # stable margin: target beyond every comparator by >= tau in every atlas donor
TAU_FALLBACK = 0.20       # used only if TAU yields fewer than MIN_MATCHED_TOTAL matched identity sites
MIN_MATCHED_TOTAL = 100   # minimum matched identity sites for the primary endpoint
MIN_MATCHED_DIRECTION = 25  # minimum per direction for the hyper/hypo secondary panels
CONTROL_MAX_RANGE = 0.10  # weakly cell-type-specific: max - min of the six atlas lineage means
CALIPER_Q = 0.02          # |reference mean difference| (MESA 45-49 reference, beta scale)
CALIPER_LOGSD = 0.20      # |log reference SD difference|
N_CONTROL_DRAWS = 20      # independent matched control panels for sensitivity (draw 0 is primary)
MATCH_SEED = 20261207
MESA_MAX_DET_FAIL_FRAC = 0.01  # a probe may fail detection (P > 0.01) in at most 1% of MESA samples

# ----- prespecified transfer and feasibility gates
GATE = dict(lodo_retention_min=0.90, roy_sign_agreement_min=0.90, roy_fingerprint_min=0.95,
            mesa_closer_to_target_min=0.90, min_donors_age_ge70=100, min_age_span_years=30,
            max_chip_adj_r2_for_age=0.10)

# ----- prespecified age model
N_BOOT = 2000
BOOT_SEED = 7
DECADE = 10.0
CONTAMINATION = ["bcell", "tcell", "nkcell", "neutro"]
# Meaningful effect: change per decade in D_id - D_control equal to 10% of the expected
# reference-level identity-panel distance mean_j s_j^2 (1 + 1/n_ref); resolved when the 95% CI
# half-width is at most half that effect. Signed atlas-contrast slope: 1% of the mean absolute
# atlas contrast per decade, same resolution rule.
MEANINGFUL_EXCESS_FRACTION = 0.10
MEANINGFUL_SIGNED_FRACTION = 0.01
USABLE_CHIP = dict(min_eval_under60=2, min_eval_70plus=2)   # chips kept in the batch-restricted sensitivity


def constants() -> dict:
    keys = ["LINEAGES", "TARGET", "COMPARATORS", "ROY_LINEAGE", "MIN_COV", "TAU", "TAU_FALLBACK", "MIN_MATCHED_TOTAL",
            "MIN_MATCHED_DIRECTION", "CONTROL_MAX_RANGE", "CALIPER_Q", "CALIPER_LOGSD", "N_CONTROL_DRAWS", "MATCH_SEED",
            "MESA_MAX_DET_FAIL_FRAC", "GATE", "N_BOOT", "BOOT_SEED", "DECADE", "CONTAMINATION",
            "MEANINGFUL_EXCESS_FRACTION", "MEANINGFUL_SIGNED_FRACTION", "USABLE_CHIP"]
    g = globals()
    return {k: g[k] for k in keys}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def constants_hash() -> str:
    return hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()


def prepare(out: Path, overwrite: bool) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not overwrite:
        raise SystemExit(f"{out} already holds files; pass --overwrite")
    return out


def md_table(header: list[str], rows: list[list]) -> str:
    def fmt(x):
        if isinstance(x, (bool, np.bool_)):
            return "yes" if x else "no"
        return f"{x:,}" if isinstance(x, int) else (f"{x:.4g}" if isinstance(x, float) else str(x))
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)
