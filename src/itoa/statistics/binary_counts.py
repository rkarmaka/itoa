"""Binary reference-state metrics from sequencing read counts (mathematics only).

The per-site quantities are the ITOA binary-reference definitions (THEORY §4.3–4.10; ``itoa.core.molecular`` and the
MESA ``binary_metrics``), evaluated on read counts and accumulated as additive sums so that chromosomes merge exactly.

Definitions
-----------
Site j has k methylated reads out of n. With binary reference state y_j in {0, 1}, the mismatching reads are
r = k (y = 0) or r = n - k (y = 1), and the plug-in mismatch is e = r / n = |k/n - y|.

Plug-in metrics (identical to ``itoa.core.molecular`` / MESA ``binary_metrics`` applied to e):
    MeanError N_M = mean e;  IdealDistortion D* = mean e^2;  WithinSiteVariance V_M = mean e(1 - e)
    AcrossCpGErrorVariance = population variance of e across sites = D* - N_M^2
    IdealSDR_dB = 10 log10(1 / (4 D*));  IdealEntropy = mean H(e)
    IdealBCE_exact = mean -log2(1 - e), +inf if any e = 1 (BCE(y, beta) at a binary reference)

Read-sampling-aware variants. Under independent binomial sampling of reads (r ~ Bin(n, e_true)):
    E[e] = e_true, so N_M is unbiased.
    r(r-1) / (n(n-1)) is unbiased for e_true^2, and r(n-r) / (n(n-1)) is unbiased for e_true(1 - e_true) (n >= 2).
    Their means give D*_unbiased and V_M,unbiased. N_M = D*_unbiased + V_M,unbiased holds exactly, and
    AcrossCpGErrorVariance_unbiased = D*_unbiased - N_M^2 estimates the across-site variance of e_true.
    It is not truncated at zero. Its error from squaring the mean is O(1/J) and is ignored.
    Entropy and BCE have no unbiased estimator. They are compared only at equal read depth. ``IdealBCE_jeffreys``
    uses e = (r + 1/2) / (n + 1), the Beta(1/2, 1/2) posterior mean, which is finite for all r.

Classification (MESA rule on counts): a site is binary when q = k/n <= t or q >= 1 - t, with n >= a minimum depth;
y = 1 if q >= 0.5. This is a reference *measurement* threshold. The MESA between-reference-donor SD criterion needs
two or more reference individuals and is not computed here.
"""
from __future__ import annotations

import math

import numpy as np

from ..core import entropy, power_db

LN2 = math.log(2.0)


def _counts(k, n):
    k = np.asarray(k, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    if k.shape != n.shape or k.ndim != 1:
        raise ValueError("k and n must be aligned 1-D arrays")
    if np.any(n < 1) or np.any(k < 0) or np.any(k > n):
        raise ValueError("require 0 <= k <= n and n >= 1")
    return k, n


def classify(k, n, *, threshold: float, min_depth: int) -> np.ndarray:
    """Binary reference state per site: 0, 1, or -1 (not binary / insufficient depth)."""
    if not 0 <= threshold < 0.5 or min_depth < 1:
        raise ValueError("threshold must be in [0, 0.5) and min_depth >= 1")
    k, n = _counts(k, n)
    q = k / n
    y = np.full(k.shape, -1, np.int8)
    ok = n >= min_depth
    y[ok & (q <= threshold)] = 0
    y[ok & (q >= 1 - threshold)] = 1
    return y


def downsample(k, n, depth: int, rng: np.random.Generator) -> np.ndarray:
    """Methylated count among ``depth`` reads drawn without replacement from each site's n reads."""
    k, n = _counts(k, n)
    if depth < 1 or np.any(n < depth):
        raise ValueError("every site needs at least `depth` reads")
    return rng.hypergeometric(k, n - k, depth).astype(np.int64)


def holdout(k, n, depth: int, rng: np.random.Generator):
    """Split each site's reads into a held-out draw of exactly ``depth`` reads and the remainder.

    Returns (k_heldout, k_rest, n_rest). The two parts share no reads.
    """
    kb = downsample(k, n, depth, rng)
    k, n = _counts(k, n)
    return kb, k - kb, n - depth


SUM_KEYS = ("n_sites", "sum_beta", "sum_e", "sum_e2", "sum_evar", "sum_h", "sum_bce", "n_bce_divergent",
            "sum_bce_jeffreys", "sum_e2_unbiased", "sum_evar_unbiased", "sum_depth")


def binary_sums(k, n, y) -> dict:
    """Additive float64 sums of the per-site binary-reference quantities for sites with y in {0, 1}."""
    k, n = _counts(k, n)
    y = np.asarray(y)
    if y.shape != k.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("y must be aligned and binary")
    r = np.where(y == 1, n - k, k).astype(np.float64)
    nf = n.astype(np.float64)
    e = r / nf
    with np.errstate(divide="ignore"):
        bce = -np.log1p(-e) / LN2
    ej = (r + 0.5) / (nf + 1.0)
    if np.any(n < 2):
        raise ValueError("unbiased terms need n >= 2")
    den = nf * (nf - 1.0)
    return dict(n_sites=int(e.size), sum_beta=float((k / nf).sum()), sum_e=float(e.sum()), sum_e2=float(e @ e),
                sum_evar=float((e * (1 - e)).sum()), sum_h=float(entropy(e).sum()),
                sum_bce=float(bce.sum()), n_bce_divergent=int((~np.isfinite(bce)).sum()),
                sum_bce_jeffreys=float((-np.log1p(-ej) / LN2).sum()),
                sum_e2_unbiased=float((r * (r - 1.0) / den).sum()),
                sum_evar_unbiased=float((r * (nf - r) / den).sum()), sum_depth=float(nf.sum()))


def merge_sums(parts) -> dict:
    parts = list(parts)
    if not parts:
        raise ValueError("nothing to merge")
    return {key: (int(sum(p[key] for p in parts)) if key in ("n_sites", "n_bce_divergent")
                  else math.fsum(p[key] for p in parts)) for key in SUM_KEYS}


def binary_from_sums(s: dict) -> dict:
    """Plug-in MESA/ITOA binary metrics plus read-sampling-aware variants from merged sums."""
    m = s["n_sites"]
    if m <= 0:
        raise ValueError("no sites")
    mu, d, vm = s["sum_e"] / m, s["sum_e2"] / m, s["sum_evar"] / m
    du, vu = s["sum_e2_unbiased"] / m, s["sum_evar_unbiased"] / m
    return dict(N_sites=m, MeanBeta=s["sum_beta"] / m, MeanDepth=s["sum_depth"] / m, MeanError=mu,
                AcrossCpGErrorVariance=d - mu * mu, IdealDistortion=d, WithinSiteVariance=vm,
                IdealSDR_dB=float(power_db(1.0, 4 * d)), IdealEntropy=s["sum_h"] / m,
                IdealBCE_exact=s["sum_bce"] / m, IdealBCE_divergent_fraction=s["n_bce_divergent"] / m,
                IdealBCE_jeffreys=s["sum_bce_jeffreys"] / m,
                IdealDistortion_unbiased=du, WithinSiteVariance_unbiased=vu,
                AcrossCpGErrorVariance_unbiased=du - mu * mu,
                IdealSDR_dB_unbiased=float(power_db(1.0, 4 * du)) if du > 0 else float("nan"))


def mismatch_histogram(k, n_depth: int, y) -> np.ndarray:
    """Counts of sites with r = 0..n_depth mismatching reads, for sites all at depth ``n_depth``."""
    k = np.asarray(k, dtype=np.int64)
    y = np.asarray(y)
    r = np.where(y == 1, n_depth - k, k)
    if r.size and (r.min() < 0 or r.max() > n_depth):
        raise ValueError("counts exceed depth")
    return np.bincount(r, minlength=n_depth + 1).astype(np.int64)
