"""Prespecified constants for the composition sensitivity analysis (stages 07-10).

Separate from common.py so that the original lock (04_lock, which hashes common.py) stays valid.
Question: is the small signed shift of identity CpGs toward the comparator lineages sensitive to
an estimated non-monocyte contribution? The original lock and primary results are not changed.
"""
from __future__ import annotations

import hashlib
import json

import common as C

COMP_LOCK = C.OUT / "07_composition_lock"
COMP_VALID = C.OUT / "08_composition_validation"
COMP_SENS = C.OUT / "09_composition_sensitivity"

# ----- estimator (age- and outcome-blind)
DECONV_LINEAGES = ["Granulocyte", "B", "NK", "CD4_T", "CD8_T"]   # non-monocyte lineages; monocyte is the base
WINDOW_BP = 5000          # drop marker sites within +/- 5 kb (hg38) of any scoring CpG
ESTIMATOR = ("per-donor least squares of (beta - q_ref) on atlas contrasts (lineage mean - monocyte mean), "
             "equal-donor-weight atlas means from all 3 donors, no intercept, unconstrained; "
             "output: per-lineage contributions and their sum T = estimated non-monocyte contribution "
             "relative to the 45-49 reference donors (not an absolute fraction)")

# ----- validation (must pass before any adjusted model is fitted)
SIM_FRACTIONS = [0.0, 0.02, 0.05, 0.10, 0.20]
VALID = dict(sim_spearman_min=0.80, sim_slope_min=0.50, sim_monotone=True,
             score_rho_min=0.10, score_pairs_min=3)
SCORE_PAIRS = {"B": ["bcell"], "T (CD4+CD8)": ["tcell"], "NK": ["nkcell"], "Granulocyte": ["neutro"]}

# ----- sensitivity models (same 1,106 evaluation donors)
MODELS = {"no_composition": [], "original_scores": C.CONTAMINATION,
          "estimated_contribution": [f"est_{x}" for x in DECONV_LINEAGES]}
OUTCOMES = ["S_id", "S_diff", "S_control"]          # S_id is the focus
N_BOOT = 2000
BOOT_SEED = 13

INTERPRETATION = {
    "attenuated": ("|slope| smaller under the estimated contribution than under the original adjustment and the paired 95% CI "
                   "of the change excludes 0: the shift is sensitive to estimated sample composition, which supports a "
                   "contribution from composition as estimated"),
    "similar": ("paired 95% CI of the change includes 0: the shift is robust to this particular composition estimate"),
    "strengthened": ("|slope| larger with the paired 95% CI of the change excluding 0: composition as estimated does not "
                     "account for the shift"),
    "always": ("Either outcome leaves cell-intrinsic change and shifts within the CD14+ population (subsets absent from the "
               "atlas) open; the estimate is a relative contribution, not a validated absolute fraction."),
}


def constants() -> dict:
    g = globals()
    keys = ["DECONV_LINEAGES", "WINDOW_BP", "ESTIMATOR", "SIM_FRACTIONS", "VALID", "SCORE_PAIRS", "MODELS", "OUTCOMES",
            "N_BOOT", "BOOT_SEED", "INTERPRETATION"]
    return {k: g[k] for k in keys}


def constants_hash() -> str:
    return hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
