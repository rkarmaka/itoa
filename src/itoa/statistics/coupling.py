"""Regional CG–CA methylation coupling: definitions and estimators (mathematics only).

Definitions
-----------
- Tile: for width W, the 1-based interval [k*W + 1, (k+1)*W]. A site at 1-based position p is in tile
  k = (p - 1) // W. This is the grid of methylKit ``tileMethylCounts(win.size=W, step.size=W)`` and of the
  authors' portable re-implementation (window start ``((pos-1) %/% W)*W + 1``).
- Regional counts: sums of methylated (M) and unmethylated (U) read counts over the retained sites of a tile.
  Both strands are pooled (methylKit ``strand.aware=FALSE``).
- beta = M / (M + U), in [0, 1]. Undefined (NaN) when M + U = 0.
- M-value = log2((M + c) / (U + c)) with pseudocount c > 0 (c = 0.1 in the authors' code).
- Coupling slope: ordinary least-squares slope of the CA M-value on the CG M-value across tiles.

Statistical assumptions are stated in the docstrings. Tiles are spatially autocorrelated, so the
tile-level p-values from ``ols`` are descriptive only. Donor-level associations (``association``) treat
donors as the independent units. No biological interpretation is encoded here.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

PSEUDOCOUNT = 0.1
TILE_WIDTH = 100


# --------------------------------------------------------------------------- tiling
def tile_ids(positions, width: int = TILE_WIDTH) -> np.ndarray:
    """0-based tile index of 1-based positions."""
    if int(width) < 1:
        raise ValueError("width must be >= 1")
    p = np.asarray(positions, dtype=np.int64)
    if p.size and p.min() < 1:
        raise ValueError("positions must be 1-based (>= 1)")
    return (p - 1) // int(width)


def aggregate_tiles(tiles, meth, unmeth):
    """Sum counts per tile. ``tiles`` must be non-decreasing (sites sorted by position).

    Returns (tile, meth_sum, unmeth_sum, n_sites) as int64 arrays.
    """
    t = np.asarray(tiles, dtype=np.int64)
    m = np.asarray(meth)
    u = np.asarray(unmeth)
    if not (t.shape == m.shape == u.shape) or t.ndim != 1:
        raise ValueError("tiles, meth and unmeth must be 1-D arrays of equal length")
    if t.size == 0:
        e = np.empty(0, np.int64)
        return e, e.copy(), e.copy(), e.copy()
    if np.any(t[1:] < t[:-1]):
        raise ValueError("tiles must be non-decreasing")
    if np.any(m < 0) or np.any(u < 0):
        raise ValueError("counts must be non-negative")
    starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    n = np.diff(np.r_[starts, t.size]).astype(np.int64)
    return (t[starts], np.add.reduceat(m, starts, dtype=np.int64),
            np.add.reduceat(u, starts, dtype=np.int64), n)


def intersect_sorted(arrays):
    """Intersection of sorted unique 1-D arrays."""
    arrays = list(arrays)
    if not arrays:
        raise ValueError("need at least one array")
    out = np.asarray(arrays[0])
    for a in arrays[1:]:
        out = np.intersect1d(out, a, assume_unique=True)
    return out


# --------------------------------------------------------------------------- per-tile values
def _counts(meth, unmeth):
    m = np.asarray(meth, dtype=np.float64)
    u = np.asarray(unmeth, dtype=np.float64)
    m, u = np.broadcast_arrays(m, u)
    if not (np.isfinite(m).all() and np.isfinite(u).all()):
        raise ValueError("counts must be finite")
    if np.any(m < 0) or np.any(u < 0):
        raise ValueError("counts must be non-negative")
    return m, u


def beta_values(meth, unmeth) -> np.ndarray:
    """beta = M / (M + U) in [0, 1]; NaN where M + U = 0."""
    m, u = _counts(meth, unmeth)
    n = m + u
    out = np.full(n.shape, np.nan)
    np.divide(m, n, out=out, where=n > 0)
    return out


def m_values(meth, unmeth, pseudocount: float = PSEUDOCOUNT) -> np.ndarray:
    """M = log2((M + c) / (U + c)), c > 0. Finite for all non-negative counts."""
    c = float(pseudocount)
    if not (c > 0 and math.isfinite(c)):
        raise ValueError("pseudocount must be a positive finite number")
    m, u = _counts(meth, unmeth)
    return np.log2((m + c) / (u + c))


def binomial_thin(meth, unmeth, keep: float, rng: np.random.Generator):
    """Independently retain each read with probability ``keep`` (0 < keep <= 1).

    Assumption: reads at a site are exchangeable, so thinning emulates shallower sequencing of the same library.
    """
    keep = float(keep)
    if not (0.0 < keep <= 1.0):
        raise ValueError("keep must be in (0, 1]")
    m = np.asarray(meth, dtype=np.int64)
    u = np.asarray(unmeth, dtype=np.int64)
    if keep == 1.0:
        return m.copy(), u.copy()
    return rng.binomial(m, keep), rng.binomial(u, keep)


# --------------------------------------------------------------------------- tile-level estimators
def _xy(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite")
    return x, y


def ols(x, y) -> dict:
    """OLS of y on x (float64, centred sums). The p-value assumes independent normal errors."""
    x, y = _xy(x, y)
    n = x.size
    if n < 3:
        raise ValueError("need at least 3 points")
    xm, ym = x.mean(), y.mean()
    dx, dy = x - xm, y - ym
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    if sxx <= 0:
        raise ValueError("x is constant")
    slope = sxy / sxx
    rss = max(syy - slope * sxy, 0.0)
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else float("nan")
    se = math.sqrt(rss / (n - 2) / sxx)
    t = slope / se if se > 0 else float("inf")
    return dict(n=n, slope=slope, intercept=ym - slope * xm, r2=r2,
                adj_r2=1 - (1 - r2) * (n - 1) / (n - 2) if n > 2 else float("nan"),
                slope_se=se, p_value=float(2 * stats.t.sf(abs(t), n - 2)))


def pearson(x, y) -> float:
    x, y = _xy(x, y)
    dx, dy = x - x.mean(), y - y.mean()
    den = math.sqrt(float(dx @ dx) * float(dy @ dy))
    return float(dx @ dy) / den if den > 0 else float("nan")


def spearman(x, y) -> float:
    """Spearman rho with average ranks for ties (as R ``cor(method='spearman')``)."""
    x, y = _xy(x, y)
    return pearson(stats.rankdata(x), stats.rankdata(y))


@dataclass
class Moments:
    """Mergeable first and second moments of (x, y) for streaming OLS and Pearson (Chan et al. update)."""
    n: int = 0
    mean_x: float = 0.0
    mean_y: float = 0.0
    sxx: float = 0.0
    syy: float = 0.0
    sxy: float = 0.0

    @classmethod
    def of(cls, x, y) -> "Moments":
        x, y = _xy(x, y)
        if x.size == 0:
            return cls()
        dx, dy = x - x.mean(), y - y.mean()
        return cls(int(x.size), float(x.mean()), float(y.mean()), float(dx @ dx), float(dy @ dy), float(dx @ dy))

    def merge(self, other: "Moments") -> "Moments":
        if other.n == 0:
            return self
        if self.n == 0:
            return other
        n = self.n + other.n
        d_x, d_y = other.mean_x - self.mean_x, other.mean_y - self.mean_y
        f = self.n * other.n / n
        return Moments(n, self.mean_x + d_x * other.n / n, self.mean_y + d_y * other.n / n,
                       self.sxx + other.sxx + d_x * d_x * f, self.syy + other.syy + d_y * d_y * f,
                       self.sxy + other.sxy + d_x * d_y * f)

    def slope(self) -> float:
        return self.sxy / self.sxx if self.sxx > 0 else float("nan")

    def intercept(self) -> float:
        return self.mean_y - self.slope() * self.mean_x

    def pearson(self) -> float:
        den = math.sqrt(self.sxx * self.syy)
        return self.sxy / den if den > 0 else float("nan")


def coupling_metrics(cg_meth, cg_unmeth, ca_meth, ca_unmeth, pseudocount: float = PSEUDOCOUNT) -> dict:
    """Per-donor coupling metrics over aligned tiles.

    - ``slope``/``intercept``/``r2``/``adj_r2``: OLS of CA M-value on CG M-value (authors: ``lm(CA_M ~ CG_M)``).
    - ``pearson_m``: Pearson r of the M-values. Equals sign(slope)·sqrt(r2).
    - ``spearman_beta``: Spearman rho of the betas (authors' statistic). ``spearman_m``: Spearman rho of the M-values.
    - ``pearson_beta``: Pearson r of the betas.
    - ``mean_*_beta``: unweighted mean of the tile betas.
    """
    cg_b, ca_b = beta_values(cg_meth, cg_unmeth), beta_values(ca_meth, ca_unmeth)
    if np.isnan(cg_b).any() or np.isnan(ca_b).any():
        raise ValueError("every tile needs coverage in both contexts")
    cg_mv, ca_mv = m_values(cg_meth, cg_unmeth, pseudocount), m_values(ca_meth, ca_unmeth, pseudocount)
    fit = ols(cg_mv, ca_mv)
    return dict(n_windows=fit["n"], slope=fit["slope"], intercept=fit["intercept"], r2=fit["r2"],
                adj_r2=fit["adj_r2"], slope_se=fit["slope_se"], pearson_m=pearson(cg_mv, ca_mv),
                spearman_m=spearman(cg_mv, ca_mv), spearman_beta=spearman(cg_b, ca_b),
                pearson_beta=pearson(cg_b, ca_b), mean_cg_beta=float(cg_b.mean()), mean_ca_beta=float(ca_b.mean()),
                mean_cg_m=float(cg_mv.mean()), mean_ca_m=float(ca_mv.mean()))


# --------------------------------------------------------------------------- donor-level association
def _perm_iter(n: int, rng: np.random.Generator, exact_limit: int, n_random: int):
    if n <= exact_limit:
        return (np.array(p) for p in itertools.permutations(range(n))), math.factorial(n), True
    return (rng.permutation(n) for _ in range(n_random)), n_random, False


def association(values, covariate, *, n_boot: int = 1000, seed: int = 123, exact_limit: int = 9,
                n_random_perm: int = 100000) -> dict:
    """Association of a donor-level metric (y) with a donor covariate such as age (x).

    Donors are the independent units. Reports the OLS of y on x (slope per covariate unit, R², t-test p),
    Pearson r, and Spearman rho (average ranks). Permutation p-values are two-sided on |r| and |rho|.
    The |r| version equals the authors' ``mean(perm_R2 >= obs_R2)``. Permutations are enumerated exactly
    when n <= ``exact_limit``. The percentile bootstrap CI of R² resamples donor pairs (authors'
    procedure); resamples with a constant covariate are discarded and counted.
    """
    y = np.asarray(values, dtype=np.float64)
    x = np.asarray(covariate, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("values and covariate must be 1-D and aligned")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    out = dict(n_donors=n)
    if n < 3 or np.ptp(x) == 0:
        return out | dict(slope=np.nan, intercept=np.nan, r2=np.nan, p_ols=np.nan, pearson_r=np.nan,
                          spearman_rho=np.nan, p_perm_pearson=np.nan, p_perm_spearman=np.nan)
    if np.ptp(y) == 0:
        return out | dict(slope=0.0, intercept=float(y[0]), r2=np.nan, p_ols=np.nan, pearson_r=np.nan,
                          spearman_rho=np.nan, p_perm_pearson=np.nan, p_perm_spearman=np.nan)
    fit = ols(x, y)
    r = pearson(x, y)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rho = pearson(rx, ry)
    rng = np.random.default_rng(seed)
    perms, total, exact = _perm_iter(n, rng, exact_limit, n_random_perm)
    tol = 1e-12
    hit_r = hit_rho = 0
    for p in perms:
        hit_r += abs(pearson(x, y[p])) >= abs(r) - tol
        hit_rho += abs(pearson(rx, ry[p])) >= abs(rho) - tol
    out |= dict(slope=fit["slope"], intercept=fit["intercept"], r2=fit["r2"], p_ols=fit["p_value"],
                pearson_r=r, spearman_rho=rho, p_perm_pearson=hit_r / total, p_perm_spearman=hit_rho / total,
                perm_exact=exact, n_perm=total)
    if n_boot:
        boot = []
        degenerate = 0
        for _ in range(int(n_boot)):
            idx = rng.integers(0, n, n)
            if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
                degenerate += 1
                continue
            boot.append(pearson(x[idx], y[idx]) ** 2)
        boot = np.asarray(boot)
        out |= dict(r2_boot_lo=float(np.quantile(boot, 0.025)) if boot.size else np.nan,
                    r2_boot_hi=float(np.quantile(boot, 0.975)) if boot.size else np.nan,
                    n_boot=int(boot.size), n_boot_degenerate=degenerate)
    return out


def leave_one_out(values, covariate, labels) -> list[dict]:
    """``association`` (no bootstrap) after dropping each donor in turn."""
    y = np.asarray(values, dtype=np.float64)
    x = np.asarray(covariate, dtype=np.float64)
    rows = []
    for i, lab in enumerate(labels):
        keep = np.arange(y.size) != i
        rows.append(dict(excluded=lab) | association(y[keep], x[keep], n_boot=0))
    return rows


# --------------------------------------------------------------------------- Figure 1b transform
def figure1b_relative_lines(slopes, intercepts, reference_index: int, x=None):
    """Reproduce the authors' Figure 1b transform (``01_SlopesPlot.R``).

    y_i(x) = slope_i·x + intercept_i, y_norm_i = y_i + |y_i(x_0)|, relative_i = y_norm_i − y_norm_ref.
    When y_i(x_0) < 0 this equals (slope_i − slope_ref)·(x − x_0). Returns (x, relative, shift_positive)
    where ``shift_positive`` flags lines with y_i(x_0) > 0, for which the authors' abs() shift does not
    re-zero the line.
    """
    x = np.arange(-15, 16, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    s = np.asarray(slopes, dtype=np.float64)[:, None]
    b = np.asarray(intercepts, dtype=np.float64)[:, None]
    y = s * x[None, :] + b
    y0 = y[:, :1]
    y_norm = y + np.abs(y0)
    return x, y_norm - y_norm[reference_index], (y0[:, 0] > 0)
