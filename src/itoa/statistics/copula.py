"""Gaussian benchmarks for mutual information and Gaussian-copula surrogates (mathematics only).

Definitions
-----------
Gaussian MI from a correlation r:  I_G(r) = -1/2 log2(1 - r^2) bits. This is the MI of a bivariate normal with
correlation r. Applied to Pearson r it is the "conventional correlation" benchmark.

Tie-aware normal scores. Sort the n values. A block of t tied values occupying cumulative-probability interval
(a, b] = ((c - t)/n, c/n] receives the conditional mean of a standard normal over that interval,
    z = [phi(Phi^-1(a)) - phi(Phi^-1(b))] / (b - a),   with phi(Phi^-1(0)) = phi(Phi^-1(1)) = 0.
Tied values therefore share one score, the scores have mean exactly 0, and without ties each value gets
E[Z | Z in its rank interval]. Nothing is randomised.

Gaussian-copula MI (GCMI; Ince et al. 2017, bivariate): I_GC = I_G(r_z), where r_z is the Pearson correlation of the
two normal-score vectors. It is the MI of the Gaussian copula fitted to the ranks and does not depend on the
marginals.

Gaussian-copula surrogate: draw latent (u, v) bivariate normal with correlation rho, then replace u and v by the
observed values of X and Y in the rank order of u and v (x_s[argsort(u)] = sort(x)). The surrogate X and Y
marginals are exactly the observed multisets, and the dependence is a Gaussian copula with parameter rho.
``calibrate_rho`` chooses rho so that the surrogate Spearman correlation (average ranks) equals the observed one.
Observed and surrogate data share the same tie structure, so the calibration absorbs the attenuation that ties
cause.

Statistical note: these are descriptive quantities of an empirical distribution. Spatially autocorrelated windows
are not independent samples, so no window-level test is implied.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats


def gaussian_mi(r) -> float:
    r = float(r)
    if not -1.0 <= r <= 1.0 or math.isnan(r):
        raise ValueError("r must be in [-1, 1]")
    return float("inf") if abs(r) == 1.0 else -0.5 * math.log2(1.0 - r * r)


def normal_scores(x) -> np.ndarray:
    """Tie-aware normal scores (conditional normal mean over each tied block's probability interval)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("x must be a finite 1-D array with at least two values")
    n = x.size
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    counts = np.diff(np.r_[starts, n])
    upper = np.cumsum(counts) / n
    lower = upper - counts / n
    with np.errstate(divide="ignore", invalid="ignore"):
        pa = stats.norm.pdf(stats.norm.ppf(lower))
        pb = stats.norm.pdf(stats.norm.ppf(upper))
    pa[lower <= 0] = 0.0
    pb[upper >= 1] = 0.0
    block = (pa - pb) / (upper - lower)
    z = np.empty(n)
    z[order] = np.repeat(block, counts)
    return z


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dx, dy = x - x.mean(), y - y.mean()
    den = math.sqrt(float(dx @ dx) * float(dy @ dy))
    return float(dx @ dy) / den if den > 0 else float("nan")


def spearman(x, y) -> float:
    """Spearman correlation with average ranks for ties."""
    return pearson(stats.rankdata(x, method="average"), stats.rankdata(y, method="average"))


def gcmi(x, y) -> dict:
    r = pearson(normal_scores(x), normal_scores(y))
    return dict(normal_score_r=r, gcmi=gaussian_mi(r))


def surrogate(x, y, rho: float, rng: np.random.Generator, *, latent=None):
    """Gaussian-copula surrogate with the exact empirical marginals of x and y. ``latent`` = (u, e) reuses draws."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be aligned 1-D arrays")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    u, e = latent if latent is not None else (rng.standard_normal(x.size), rng.standard_normal(x.size))
    v = rho * u + math.sqrt(1.0 - rho * rho) * e
    xs = np.empty_like(x)
    ys = np.empty_like(y)
    xs[np.argsort(u, kind="stable")] = np.sort(x, kind="stable")
    ys[np.argsort(v, kind="stable")] = np.sort(y, kind="stable")
    return xs, ys


def calibrate_rho(x, y, target_spearman: float, rng: np.random.Generator, *, n_cal: int = 1_000_000,
                  xtol: float = 1e-4) -> dict:
    """rho such that the Gaussian-copula surrogate of a random subsample reproduces ``target_spearman``.

    Common random numbers make the objective deterministic in rho. The subsample keeps the marginal tie structure in
    expectation.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    idx = rng.choice(x.size, size=min(n_cal, x.size), replace=False)
    xs, ys = x[idx], y[idx]
    latent = (rng.standard_normal(idx.size), rng.standard_normal(idx.size))

    def f(rho):
        a, b = surrogate(xs, ys, rho, rng, latent=latent)
        return spearman(a, b) - target_spearman

    lo, hi = -0.999, 0.999
    rho = optimize.brentq(f, lo, hi, xtol=xtol)
    return dict(rho=float(rho), n_cal=int(idx.size), residual=float(f(rho)))
