"""Marker-fidelity mathematics for the identity-fidelity study.

Definitions only (no I/O); every reduction is float64.

* Atlas markers: P has shape (lineages, donors, sites) and holds per-donor methylation
  fractions in a paired design (every donor contributes every lineage). A site is a
  hypomethylated marker of the target when, in every donor, the target is below every
  comparator by at least tau; hypermethylated markers are the mirror image. The stable
  margin is the smallest such gap over donors and comparators.
* Matched controls: greedy 1:1 matching without replacement inside exact strata with
  per-feature calipers; candidates are drawn at random (seeded) or taken nearest-first.
* Reference distance: D_i = mean_j (beta_ij - q_j)^2 over a fixed panel.
* Age slopes: ordinary least squares on a fixed design; uncertainty by resampling donors.
  Linear donor scores (e.g. signed mean methylation) have slopes equal to the mean of
  per-site slopes, so the signed atlas-contrast slope is the slope of one donor score.
* Label information: I(C; M_j) = H(sum_c pi_c p_cj) - sum_c pi_c H(p_cj), with H the
  binary entropy in bits, for one binary methylation state under fixed lineage weights.
* Target mismatch: mean over sites of -y_j log2(b_ij) - (1 - y_j) log2(1 - b_ij) for idealized
  binary targets y_j, with b clipped to [eps, 1 - eps] and the number of clipped values reported.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.metrics import bce, entropy, probability, regularize


# --------------------------------------------------------------------------- atlas markers
def fractions(meth: ArrayLike, cov: ArrayLike, min_cov: int) -> NDArray[np.float64]:
    """Methylated / covered reads, NaN where coverage is below min_cov (min_cov >= 1)."""
    if min_cov < 1:
        raise ValueError("min_cov must be >= 1")
    m = np.asarray(meth, dtype=np.float64); c = np.asarray(cov, dtype=np.float64)
    if m.shape != c.shape or np.any(m < 0) or np.any(m > c):
        raise ValueError("Counts must have equal shapes with 0 <= methylated <= covered")
    out = np.full(m.shape, np.nan)
    ok = c >= min_cov
    out[ok] = m[ok] / c[ok]
    return out


def lineage_means(P: ArrayLike) -> NDArray[np.float64]:
    """Equal-donor-weight lineage means, shape (lineages, sites)."""
    return np.asarray(P, dtype=np.float64).mean(axis=1)


def marker_margins(P: ArrayLike, target: int, comparators) -> tuple[NDArray, NDArray]:
    """Per-donor margins, shapes (donors, sites): hypo = min_c(P_c - P_t), hyper = min_c(P_t - P_c)."""
    P = np.asarray(P, dtype=np.float64)
    comp = list(comparators)
    if P.ndim != 3 or target in comp or not comp:
        raise ValueError("P must be (lineages, donors, sites); target must not be a comparator")
    gap = P[comp] - P[target][None]          # (comparators, donors, sites)
    return gap.min(axis=0), (-gap).min(axis=0)


def classify_markers(P: ArrayLike, target: int, comparators, tau: float, donors=None):
    """Direction (+1 hyper, -1 hypo, 0 neither) and stable margin (min over the given donors).

    The margin of a site in direction d is min over donors of the per-donor margin; a site is a
    marker when that margin is >= tau (> 0). Sites with any missing value are never markers.
    """
    if not tau > 0:
        raise ValueError("tau must be positive")
    hypo, hyper = marker_margins(P, target, comparators)
    if donors is not None:
        hypo, hyper = hypo[list(donors)], hyper[list(donors)]
    with np.errstate(invalid="ignore"):
        lo, hi = hypo.min(axis=0), hyper.min(axis=0)
        direction = np.where(hi >= tau, 1, np.where(lo >= tau, -1, 0)).astype(np.int8)
    margin = np.where(direction == 1, hi, np.where(direction == -1, lo, np.fmax(lo, hi)))
    return direction, margin


def atlas_contrast(P: ArrayLike, target: int, comparators, weights=None) -> NDArray[np.float64]:
    """Target minus weighted comparator mean of equal-donor-weight lineage means."""
    mu = lineage_means(P); comp = list(comparators)
    w = np.full(len(comp), 1 / len(comp)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(comp),) or not np.isclose(w.sum(), 1) or np.any(w < 0):
        raise ValueError("Comparator weights must be non-negative and sum to 1")
    return mu[target] - w @ mu[comp]


def lodo_retention(P: ArrayLike, target: int, comparators, tau: float) -> list[dict]:
    """Select on all-but-one donor; report how many markers keep their direction in the held-out donor.

    Retained: the held-out donor's margin in the selected direction is > 0 (target beyond every
    comparator); sign_retained: the held-out target-minus-comparator-mean contrast has the same sign.
    """
    P = np.asarray(P, dtype=np.float64); n = P.shape[1]
    if n < 2:
        raise ValueError("Need at least two atlas donors")
    hypo, hyper = marker_margins(P, target, comparators); comp = list(comparators)
    rows = []
    for d in range(n):
        keep = [k for k in range(n) if k != d]
        direction, _ = classify_markers(P, target, comp, tau, donors=keep)
        held = np.where(direction == 1, hyper[d], hypo[d])
        contrast = P[target, d] - P[comp, d].mean(axis=0)
        for s, label in [(1, "hyper"), (-1, "hypo")]:
            sel = direction == s
            rows.append(dict(held_out=d, direction=label, n_selected=int(sel.sum()),
                             n_retained=int(np.sum(held[sel] > 0)),
                             n_sign_retained=int(np.sum(np.sign(contrast[sel]) == s))))
    return rows


def lineage_range(P: ArrayLike) -> NDArray[np.float64]:
    """Max minus min of equal-donor-weight lineage means (low = weakly cell-type-specific)."""
    mu = lineage_means(P)
    return mu.max(axis=0) - mu.min(axis=0)


# --------------------------------------------------------------------------- matching
def caliper_match(treated: ArrayLike, pool: ArrayLike, treated_strata: ArrayLike, pool_strata: ArrayLike,
                  calipers: ArrayLike, rng: np.random.Generator, mode: str = "random") -> NDArray[np.int64]:
    """1:1 matching without replacement; returns a pool index per treated row (-1 if unmatched).

    A candidate is eligible when it shares the stratum and |feature difference| <= caliper for
    every feature. Treated rows are processed in random order. mode='random' draws uniformly among
    eligible candidates; mode='nearest' takes the smallest caliper-scaled Euclidean distance.
    """
    t = np.asarray(treated, dtype=np.float64); p = np.asarray(pool, dtype=np.float64)
    cal = np.asarray(calipers, dtype=np.float64)
    if t.ndim != 2 or p.ndim != 2 or t.shape[1] != p.shape[1] or cal.shape != (t.shape[1],) or np.any(cal <= 0):
        raise ValueError("treated/pool must be (n, k) with k positive calipers")
    if mode not in ("random", "nearest"):
        raise ValueError("mode must be 'random' or 'nearest'")
    ts = np.asarray(treated_strata); ps = np.asarray(pool_strata)
    out = np.full(len(t), -1, dtype=np.int64)
    by_stratum = {s: np.flatnonzero(ps == s) for s in np.unique(ts)}
    used = np.zeros(len(p), dtype=bool)
    for i in rng.permutation(len(t)):
        cand = by_stratum.get(ts[i], np.empty(0, dtype=np.int64))
        cand = cand[~used[cand]]
        if not len(cand):
            continue
        z = np.abs(p[cand] - t[i]) / cal
        ok = np.all(z <= 1, axis=1)
        if not ok.any():
            continue
        cand, z = cand[ok], z[ok]
        j = cand[rng.integers(len(cand))] if mode == "random" else cand[np.argmin((z * z).sum(axis=1))]
        out[i] = j; used[j] = True
    return out


def standardized_mean_difference(a: ArrayLike, b: ArrayLike) -> float:
    """(mean a - mean b) / sqrt((var a + var b) / 2), ddof=1."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


# --------------------------------------------------------------------------- reference distance
def mean_squared_distance(beta: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Per-donor mean over sites of (beta - q)^2; beta is donors x sites, q is sites."""
    b = probability(beta); r = probability(q)
    if b.ndim != 2 or r.shape != (b.shape[1],):
        raise ValueError("beta must be donors x sites and q must have one value per site")
    return ((b - r[None]) ** 2).mean(axis=1)


def band_decomposition(beta: ArrayLike, q: ArrayLike) -> dict:
    """Exact identity mean_ij (b-q)^2 = mean_j (mu_j-q_j)^2 + mean_j var_i(b_ij) (ddof=0)."""
    b = probability(beta); r = probability(q)
    mu = b.mean(axis=0)
    total = float(((b - r[None]) ** 2).mean()); shift = float(((mu - r) ** 2).mean())
    dispersion = float(b.var(axis=0, ddof=0).mean())
    if not np.isclose(total, shift + dispersion, rtol=1e-10, atol=1e-14):
        raise AssertionError("Squared-distance decomposition failed")
    return dict(total=total, mean_shift=shift, dispersion=dispersion, n_donors=b.shape[0], n_sites=b.shape[1])


# --------------------------------------------------------------------------- age slopes
def ols(X: ArrayLike, Y: ArrayLike) -> NDArray[np.float64]:
    """Least-squares coefficients (minimum norm if rank deficient); Y may hold several outcomes."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def hc3(X: ArrayLike, y: ArrayLike, term: int) -> tuple[float, float]:
    """Estimate and HC3 standard error for one coefficient of a full-rank design."""
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("HC3 requires a full-rank design")
    xtx_inv = np.linalg.inv(X.T @ X); beta = xtx_inv @ X.T @ y; e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    if np.any(h >= 1 - 1e-10):
        raise ValueError("HC3 undefined: an observation has leverage 1")
    meat = (X * (e / (1 - h))[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv
    return float(beta[term]), float(np.sqrt(cov[term, term]))


def bootstrap_term(X: ArrayLike, Y: ArrayLike, term: int, n_boot: int, rng: np.random.Generator) -> NDArray:
    """Coefficient `term` for every outcome column over donor (row) resamples; shape (n_boot, outcomes)."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    Y2 = Y[:, None] if Y.ndim == 1 else Y
    out = np.empty((n_boot, Y2.shape[1]))
    n = len(X)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        out[b] = np.linalg.pinv(X[i])[term] @ Y2[i]
    return out


def signed_score(beta: ArrayLike, signs: ArrayLike, weights: ArrayLike | None = None) -> NDArray[np.float64]:
    """Donor score sum_j w_j s_j beta_ij (equal weights by default).

    Its age slope equals the weighted mean of per-site slopes multiplied by s_j, so with
    s_j = sign(target - comparator) a negative slope means movement toward the comparators.
    """
    b = np.asarray(beta, dtype=np.float64); s = np.asarray(signs, dtype=np.float64)
    if b.ndim != 2 or s.shape != (b.shape[1],) or not np.all(np.isin(s, (-1, 1))):
        raise ValueError("beta must be donors x sites and signs must be +/-1 per site")
    w = np.full(len(s), 1 / len(s)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != s.shape or not np.isclose(w.sum(), 1):
        raise ValueError("weights must have one value per site and sum to 1")
    return b @ (w * s)


# --------------------------------------------------------------------------- label information
def label_information(p: ArrayLike, weights: ArrayLike) -> NDArray[np.float64]:
    """Single-CpG plug-in I(C; M_j) in bits; p is (lineages, sites), weights are pi_c (sum 1)."""
    p = probability(p); w = np.asarray(weights, dtype=np.float64)
    if p.ndim != 2 or w.shape != (p.shape[0],) or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("p must be (lineages, sites) and weights a probability vector over lineages")
    return entropy(w @ p) - w @ entropy(p)


def weighted_lineage_means(beta: ArrayLike, lineage: ArrayLike, n_lineages: int,
                           donor_weights: ArrayLike | None = None) -> NDArray[np.float64]:
    """Per-lineage weighted mean profile, shape (lineages, sites).

    beta is profiles x sites (one profile per donor and lineage, all finite); lineage holds the
    lineage index 0..n_lineages-1 of each profile; donor_weights are non-negative per-profile
    weights (e.g. donor bootstrap multiplicities copied to every profile of the donor). Equal
    weights give the donor-weighted mean. A lineage with zero total weight raises.
    """
    b = probability(beta); lab = np.asarray(lineage)
    w = np.ones(len(b)) if donor_weights is None else np.asarray(donor_weights, dtype=np.float64)
    if b.ndim != 2 or lab.shape != (len(b),) or w.shape != (len(b),) or np.any(w < 0):
        raise ValueError("beta must be profiles x sites with one lineage index and weight per profile")
    if lab.min() < 0 or lab.max() >= n_lineages:
        raise ValueError("lineage indices must be in 0..n_lineages-1")
    W = np.zeros((n_lineages, len(b))); W[lab, np.arange(len(b))] = w
    tot = W.sum(axis=1)
    if np.any(tot <= 0):
        raise ValueError("every lineage needs positive total weight")
    return (W @ b) / tot[:, None]


# --------------------------------------------------------------------------- target mismatch
def target_cross_entropy(beta: ArrayLike, target: ArrayLike, epsilon: float) -> tuple[NDArray[np.float64], int]:
    """Per-row mean binary cross-entropy (bits) of beta against fixed binary targets, and the clip count.

    beta is rows (donors) x sites; target is 0/1 per site. Beta is clipped to [epsilon, 1 - epsilon]
    before the logs: loss_ij = -y_j log2(b_ij) - (1 - y_j) log2(1 - b_ij). The count is the number of
    beta values changed by the clip. This measures mismatch from idealized targets; it is not an
    entropy of the cell population.
    """
    b = probability(beta); y = np.asarray(target, dtype=np.float64)
    if b.ndim != 2 or y.shape != (b.shape[1],) or not np.all(np.isin(y, (0, 1))):
        raise ValueError("beta must be rows x sites and target must be 0/1 per site")
    bc, info = regularize(b, epsilon)
    return bce(np.broadcast_to(y, bc.shape), bc).mean(axis=1), info["affected"]


# --------------------------------------------------------------------------- composition
def contrast_contributions(delta: ArrayLike, contrasts: ArrayLike) -> NDArray[np.float64]:
    """Per-sample least-squares contributions f in delta_j ~ sum_c f_c (mu_cj - mu_tj).

    delta is samples x sites (sample minus a target-type reference, same platform); contrasts is
    sites x lineages (atlas lineage mean minus atlas target mean). No intercept, no constraint:
    f is a contribution relative to the reference's own composition and may be negative.
    Missing values in delta are dropped per sample.
    """
    D = np.atleast_2d(np.asarray(delta, dtype=np.float64)); A = np.asarray(contrasts, dtype=np.float64)
    if A.ndim != 2 or D.shape[1] != A.shape[0] or not np.isfinite(A).all():
        raise ValueError("delta must be samples x sites and contrasts finite sites x lineages")
    out = np.full((D.shape[0], A.shape[1]), np.nan)
    full = np.isfinite(D).all(axis=1)
    if full.any():
        out[full] = np.linalg.lstsq(A, D[full].T, rcond=None)[0].T
    for i in np.flatnonzero(~full):
        ok = np.isfinite(D[i])
        if ok.sum() > A.shape[1]:
            out[i] = np.linalg.lstsq(A[ok], D[i, ok], rcond=None)[0]
    return out
