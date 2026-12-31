"""Paths and prespecified constants for the functional methylation-aging analysis.

Question: do functionally distinct CpG categories (lineage identity, Polycomb, bivalent, clock, other regulatory states)
age differently in purified MESA monocytes (GSE56046) and CD4+ T cells (GSE56581)?

This analysis reuses, read-only, the cohort tables, beta caches, probe harmonization and Loyfer references of
``analyses/aging/mesa_loyfer_identity`` (the "base analysis") and the verified Table S12 markers of
``analyses/aging/mesa_loyfer_published_markers``. It never writes into either. Roy (GSE184269) is not used.

Every number that shapes cohorts, reference subsets, categories, matching, models and resampling is defined here;
stage f04_lock hashes these constants with the panel, control and cohort tables before any new age statistic is
computed, and later stages refuse to run if the hash or a locked file changes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                     # analyses/aging/functional_methylation_aging
REPO = HERE.parents[3]
BASE = REPO / "analyses/aging/mesa_loyfer_identity"
PUB = REPO / "analyses/aging/mesa_loyfer_published_markers"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(1, str(BASE / "scripts"))

import common as BC  # noqa: E402  (base constants; verify_lock available)
import data_access as BA  # noqa: E402

REF, RES, FIG, REPORTS, LOGS, CONFIG = (ROOT / s for s in ("reference", "results", "figures", "reports", "logs", "config"))
CACHE = RES / "_cache"
LOCK_FILE = REF / "lock.json"

# ---------------------------------------------------------------- annotation inputs (downloaded by f00_fetch_annotations)
ANNO = REPO / "data/annotations/functional_methylation_aging"
REMC_15 = ANNO / "zhou_infinium/HM450.hg19.REMC.chromHMM.tsv.gz"           # Roadmap 15-state core model, per probe (hg19)
KYCG = ANNO / "kycg_hm450"
ENCODE_DIR = ANNO / "encode"
CLOCK_DIR = ANNO / "clocks_biolearn"
HORVATH_ORIGINAL = ANNO / "clocks_original/horvath2013_AF3.csv"
ILLUMINA_MANIFEST = REPO / "data/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
E029_BED_LOCAL = REPO / "data/E029_15_coreMarks_mnemonics.bed.gz"            # cross-check of the Zhou per-probe table
CPG_INDEX = BC.CPG_INDEX
GSE59065 = REPO / "data/GSE59065"

# ---------------------------------------------------------------- epigenomes (Roadmap IDs) and ENCODE files
OWN_EPIGENOME = {"Monocyte": "E029", "CD4": "E043"}   # E029 primary monocytes; E043 primary T helper cells (CD4+ CD25-)
ESC_EPIGENOME = "E003"                                 # H1 embryonic stem cells (developmental reference)
ALT_ESC_EPIGENOME = "E008"                             # H9 (sensitivity)
ALT_CD4_EPIGENOMES = ["E038", "E040"]                  # naive / memory T helper (reported, not primary)
ENCODE_FILES = {                                       # accession: (mark, cell); GRCh38 BED; see reference/annotation_inventory.csv
    "ENCFF946MXS": ("H3K27me3", "Monocyte"), "ENCFF310UPS": ("H3K27me3", "CD4"), "ENCFF156RHD": ("H3K27me3", "H1"),
    "ENCFF112PES": ("H3K4me3", "Monocyte"), "ENCFF093RDC": ("H3K4me3", "CD4"), "ENCFF744ORJ": ("H3K4me3", "H1"),
    "ENCFF414CAB": ("EZH2", "H1"), "ENCFF615NYO": ("EZH2", "GM12878"), "ENCFF434OEY": ("EZH2", "B_cell"),
    "ENCFF508TID": ("EZH2", "DND-41"), "ENCFF671SZQ": ("SUZ12", "H1"), "ENCFF938PCI": ("SUZ12", "H1_USC"),
    "ENCFF894BBO": ("SUZ12", "GM12878"), "ENCFF476EKR": ("CTCF", "Monocyte"), "ENCFF858TLX": ("CTCF", "CD4"),
    "ENCFF825NNH": ("EpiMap18", "Monocyte"), "ENCFF862CYU": ("EpiMap18", "CD4"),
}
CLOCKS_PRIMARY = {"Horvath2013": "Horvath1", "Hannum2013": "Hannum", "PhenoAge2018": "PhenoAge"}
CLOCKS_SECONDARY = {"SkinBlood2018": "Horvath2", "DunedinPACE2022": "DunedinPACE", "Zhang2019": "Zhang2019",
                    "EpiTOC2016": "EpiTOC1", "CausAge2024": "YingCausAge", "DamAge2024": "YingDamAge",
                    "AdaptAge2024": "YingAdaptAge"}

# ---------------------------------------------------------------- feature definitions (age-blind)
DENSITY_HALF_WINDOW = 500           # CpGs within +/- 500 bp of the probe CpG (hg38 reference CpGs, self excluded)
BLOCK_SIZE = 1_000_000              # genomic-block resampling unit (hg38, 1 Mb windows)
LI_TOP_QUANTILE = 0.95              # custom continuous-score identity panel: top 5% of Loyfer lineage information
N_LI_BINS = 10                      # deciles of Loyfer lineage information over the eligible universe
NONID_MAX_DIFF = 0.10               # non-identity pool (as published-marker extension)
NONID_MAX_SUBTYPE_DIFF = 0.20
LARGE_CATEGORY_SUBSAMPLE = 20_000   # categories larger than this: matching and donor-level metrics on a seeded subsample
SUBSAMPLE_SEED = 31

# ---------------------------------------------------------------- cohorts and held-out reference subsets
REF_AGE, OLD_AGE, DECADE = 50.0, 75.0, 10.0
YOUNG_BAND = (45, 54)
REFERENCE_FRACTION = 0.5            # fraction of 45-54 donors (stratified by sex) held out as the reference subset
REFERENCE_SEED = 20261210
OLDEST_EXCLUSION_AGE = 75           # sensitivity: drop recorded age >= 75 (sparsely sampled)
AGE_BANDS = [(45, 54), (55, 64), (65, 74), (75, 120)]

# ---------------------------------------------------------------- matching (nested specifications)
MATCH_SPECS = {
    # name: (exact strata, caliper features, calipers)
    "primary": (["probe_class", "cgi_class"], ["young_mean", "young_log_sd", "log2_density"], [0.03, 0.25, 0.50]),
    "minimal": (["probe_class", "cgi_class"], ["young_mean"], [0.03]),
    "context": (["probe_class", "cgi_class", "gene_region", "pmd"], ["young_mean", "young_log_sd", "log2_density"],
                [0.03, 0.25, 0.50]),
    "tight": (["probe_class", "cgi_class"], ["young_mean", "young_log_sd", "log2_density"], [0.015, 0.125, 0.25]),
}
K_RULE = [(200, 10), (2000, 4), (10 ** 9, 1)]   # controls per category CpG by category size
MATCH_SEED = 20261211

# ---------------------------------------------------------------- models, resampling, numerics
N_BOOT = 2000
BOOT_SEED = 41                      # outcome-donor resampling (paired donors keep both cell types)
REF_BOOT_SEED = 42                  # reference-donor resampling (independent: disjoint donors)
BLOCK_BOOT_SEED = 43
N_BOOT_SENS = 500                   # sensitivity analyses
KL_EPS = 1e-6                       # clip for logs (raw-intensity betas only; normalized betas are inside (0, 1))
CHUNK = 4000
FDR_CPG = 0.05                      # per-CpG BH threshold for descriptive hyper/hypo fractions
ALPHA = 0.05
POWER = 0.80
MI_MIN_BASELINE = 0.01              # retention I(75)/I(50) reported only when I(50) >= this (bits/CpG)
MAINTAINED_BOUND = 0.10             # "maintained despite departure": 95% interval of dI within +/-10% of I(50)
Q7_SPLINE_KNOTS = 5                 # natural cubic spline knots (quantiles) for baseline mean in Q7 models M2/M3

PRIMARY_RULE = ("Primary contrast per category and cell type: noise-corrected mean squared age effect "
                "S2 = mean_j (b_j^2 - v_j) of the category minus its matched non-category controls (controls weight 1/k "
                "within a matched set), with b_j the OLS age slope (beta per decade; beta ~ 1 + (age-50)/10 + sex) on "
                "outcome donors and v_j its HC3 variance. A category ages faster (slower) than matched background when "
                "the 95% basic donor-bootstrap interval excludes 0 AND the Holm-adjusted p (family: all primary categories "
                "x cell types within a cohort) is < 0.05; the donor x genomic-block interval is reported as the "
                "generalization interval. A non-significant contrast is reported as unresolved, never as equal.")


def constants() -> dict:
    keys = ["OWN_EPIGENOME", "ESC_EPIGENOME", "ALT_ESC_EPIGENOME", "ALT_CD4_EPIGENOMES", "ENCODE_FILES", "CLOCKS_PRIMARY",
            "CLOCKS_SECONDARY", "DENSITY_HALF_WINDOW", "BLOCK_SIZE", "LI_TOP_QUANTILE", "N_LI_BINS", "NONID_MAX_DIFF",
            "NONID_MAX_SUBTYPE_DIFF", "LARGE_CATEGORY_SUBSAMPLE", "SUBSAMPLE_SEED", "REF_AGE", "OLD_AGE", "DECADE",
            "YOUNG_BAND", "REFERENCE_FRACTION", "REFERENCE_SEED", "OLDEST_EXCLUSION_AGE", "AGE_BANDS", "MATCH_SPECS",
            "K_RULE", "MATCH_SEED", "N_BOOT", "BOOT_SEED", "REF_BOOT_SEED", "BLOCK_BOOT_SEED", "N_BOOT_SENS", "KL_EPS",
            "CHUNK", "FDR_CPG", "ALPHA", "POWER", "MI_MIN_BASELINE", "MAINTAINED_BOUND", "Q7_SPLINE_KNOTS",
            "PRIMARY_RULE"]
    g = globals()
    return {k: g[k] for k in keys}


def constants_hash() -> str:
    return hashlib.sha256(json.dumps(constants(), sort_keys=True, default=str).encode()).hexdigest()


sha256 = BC.sha256
md_table = BC.md_table

LOCKED_FILES = ["reference/cpg_features.csv.gz", "reference/categories.json", "reference/category_definitions.csv",
                "reference/cohorts.csv", "reference/matched_controls.csv.gz", "reference/analysis_plan.md"]


def verify_lock() -> dict:
    """Refuse to run if this analysis' lock (or the base analysis lock) no longer holds."""
    BC.verify_lock()
    if not LOCK_FILE.exists():
        raise SystemExit("No lock: run f04_lock first")
    lock = json.loads(LOCK_FILE.read_text())
    if lock["constants_sha256"] != constants_hash():
        raise SystemExit("Constants changed after the lock; write a new dated lock")
    for rel, h in lock["files_sha256"].items():
        if sha256(ROOT / rel) != h:
            raise SystemExit(f"Locked file changed: {rel}")
    if lock["base_lock_sha256"] != sha256(BC.LOCK_FILE):
        raise SystemExit("Base analysis lock changed")
    return lock


def log_run(stage: str, info: dict) -> None:
    import datetime
    LOGS.mkdir(exist_ok=True)
    rec = dict(stage=stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               numpy=np.__version__, **info)
    with (LOGS / "run_history.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
