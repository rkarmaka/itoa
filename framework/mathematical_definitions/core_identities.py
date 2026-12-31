"""Thin re-export of canonical ITOA mathematical definitions from src/itoa/core/ (zero code duplication).

See docs/MATHEMATICAL_CROSSWALK.md for exact the manuscript equation mappings (Eqs. 1–10).
"""
from itoa.core.metrics import (
    bce,
    cohort,
    corrected_drift,
    distortion,
    entropy,
    forward_kl,
    heterogeneity_approximation,
    jsd,
    mae,
    mismatch,
    molecular,
    power_db,
    probability,
    regularize,
    reverse_kl,
    sdr,
)
from itoa.core.stochastic import (
    asymmetric,
    infer_symmetric_rate,
    symmetric,
)

__all__ = [
    "probability",
    "entropy",
    "bce",
    "forward_kl",
    "reverse_kl",
    "jsd",
    "regularize",
    "distortion",
    "mae",
    "power_db",
    "sdr",
    "mismatch",
    "molecular",
    "cohort",
    "corrected_drift",
    "heterogeneity_approximation",
    "symmetric",
    "asymmetric",
    "infer_symmetric_rate",
]
