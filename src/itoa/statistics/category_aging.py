"""Category-level methylation-aging mathematics: noise-corrected age-effect magnitudes, held-out references,
replicate (bootstrap) excess cross-entropy with refitted references, genomic-block resampling, multiplicity.

Definitions only (no I/O); every reduction is float64.

Notation: donors i, CpGs j, per-CpG age slope b_j (beta per decade) with sampling variance v_j, CpG weights w_j >= 0
summing to 1 over a category.

* Noise-corrected mean squared age effect. E[b_hat^2] = b^2 + v, so S2 = sum_j w_j (b_hat_j^2 - v_hat_j) is unbiased
  for sum_j w_j b_j^2 when v_hat_j is unbiased; the root mean square true effect is sqrt(max(S2, 0)). The raw mean
  |b_hat| is biased upward by noise (about sqrt(2 v / pi) for b = 0) and is reported only for continuity.
* Excess binary cross-entropy against a reference m (mean of reference donors) for donor i:
      KL_i = sum_j w_j KL(m_j || beta_ij)
           = -sum_j w_j h(m_j) - sum_j w_j m_j L_ij - sum_j w_j G_ij,
  with L_ij = log2(beta_ij / (1 - beta_ij)), G_ij = log2(1 - beta_ij) (exact identity). With reference-donor counts c_r
  in a bootstrap replicate, m*_j = sum_r c_r y_rj / sum_r c_r and
      sum_j w_j m*_j L_ij = (1 / sum_r c_r) sum_r c_r A_ri,   A_ri = sum_j w_j y_rj L_ij,
  so the reference is refitted in every replicate at the cost of one (B x n_ref) @ (n_ref x n_donor) product.
* Jensen gap: h(mean_i beta_ij) - mean_i h(beta_ij) = I(M; S) >= 0, the information that the individual carries about
  methylation at a site (equal donor weights); it is zero only when all donors share the same value.
* Genomic-block bootstrap: CpGs are grouped in fixed windows; blocks are resampled with replacement and every CpG
  inherits its block's count, so dependence between neighbouring CpGs is kept inside resampled units.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ..core.metrics import entropy, probability


# --------------------------------------------------------------------------- age-effect magnitudes
def debiased_mean_square(b: ArrayLike, v: ArrayLike, w: ArrayLike | None = None) -> float:
    """sum_j w_j (b_j^2 - v_j) with weights normalized to 1 (unbiased for the weighted mean squared true effect)."""
    b = np.asarray(b, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    if b.shape != v.shape or not (np.isfinite(b).all() and np.isfinite(v).all()) or np.any(v < 0):
        raise ValueError("b and v must be finite, same shape, v >= 0")
    w = np.full(b.shape, 1.0 / b.size) if w is None else _weights(w, b.shape)
    return float(np.sum(w * (b * b - v)))


def rms_from_mean_square(s2: ArrayLike) -> NDArray[np.float64]:
    """Root mean square effect sqrt(max(S2, 0)); a negative S2 means the signal is not distinguishable from noise."""
    return np.sqrt(np.maximum(np.asarray(s2, dtype=np.float64), 0.0))


def _weights(w: ArrayLike, shape) -> NDArray[np.float64]:
    w = np.asarray(w, dtype=np.float64)
    if w.shape != shape or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, finite, same shape, positive sum")
    return w / w.sum()


# --------------------------------------------------------------------------- held-out reference subsets
def stratified_subset(strata: ArrayLike, frac: float, seed: int) -> NDArray[np.bool_]:
    """Boolean mask selecting round(frac * n_s) members of every stratum s at random (seeded, order-independent)."""
    if not 0 < frac < 1:
        raise ValueError("frac must be in (0, 1)")
    s = np.asarray(strata)
    rng = np.random.default_rng(seed)
    out = np.zeros(len(s), dtype=bool)
    for level in sorted(set(s.tolist()), key=str):
        idx = np.flatnonzero(s == level)
        k = int(round(frac * len(idx)))
        out[rng.choice(idx, size=k, replace=False)] = True
    return out


def matching_k(n: int, rule: list[tuple[int, int]]) -> int:
    """Controls per treated CpG from a size rule [(max_n, k), ...] sorted by max_n (last entry applies above)."""
    for max_n, k in rule:
        if n <= max_n:
            return k
    return rule[-1][1]


# --------------------------------------------------------------------------- excess BCE with refitted references
def logit2(beta: ArrayLike) -> NDArray[np.float64]:
    b = np.asarray(beta, dtype=np.float64)
    if np.any((b <= 0) | (b >= 1)):
        raise ValueError("beta must lie strictly inside (0, 1)")
    return np.log2(b) - np.log2(1.0 - b)


def kl_point(m: ArrayLike, beta: ArrayLike, w: ArrayLike) -> NDArray[np.float64]:
    """Per-donor sum_j w_j KL(m_j || beta_ij) in bits (direct definition; beta donors x sites in (0, 1))."""
    m = probability(m); b = np.asarray(beta, dtype=np.float64); w = _weights(w, m.shape)
    if np.any((b <= 0) | (b >= 1)):
        raise ValueError("beta must lie strictly inside (0, 1)")
    kl = (m * (np.log2(np.where(m > 0, m, 1.0)) - np.log2(b)) +
          (1 - m) * (np.log2(np.where(m < 1, 1 - m, 1.0)) - np.log2(1 - b)))
    return kl @ w


def kl_decomposition_terms(Y_ref: ArrayLike, beta: ArrayLike, W: ArrayLike) -> dict[str, NDArray[np.float64]]:
    """Terms for replicate KL: A (K, n_ref, n_donor) = sum_j W_jk y_rj L_ij and Gsum (n_donor, K) = G @ W.

    Y_ref (n_ref x sites) reference-donor betas; beta (n_donor x sites) in (0, 1); W (sites x K) column weights
    (each column summing to 1). Accumulate over site chunks by adding the returned arrays.
    """
    Y_ref = np.asarray(Y_ref, dtype=np.float64); b = np.asarray(beta, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    L = logit2(b); G = np.log2(1.0 - b)
    A = np.einsum("rj,jk,ij->kri", Y_ref, W, L, optimize=True)
    return dict(A=A, Gsum=G @ W)


def kl_from_terms(Hm: ArrayLike, A: ArrayLike, Gsum: ArrayLike, ref_counts: ArrayLike) -> NDArray[np.float64]:
    """Replicate KL (B, n_donor) for one weight column: -Hm_b - (c_b . A[:, i]) / sum(c_b) - Gsum_i.

    Hm (B,) = sum_j w_j h(m*_bj) for the replicate references; A (n_ref, n_donor); Gsum (n_donor,);
    ref_counts (B, n_ref) resampling counts of the reference donors.
    """
    c = np.asarray(ref_counts, dtype=np.float64)
    tot = c.sum(axis=1)
    if np.any(tot <= 0):
        raise ValueError("every replicate needs at least one reference donor")
    return -np.asarray(Hm, dtype=np.float64)[:, None] - (c @ np.asarray(A, dtype=np.float64)) / tot[:, None] \
        - np.asarray(Gsum, dtype=np.float64)[None, :]


def replicate_reference_entropy(Y_ref: ArrayLike, W: ArrayLike, ref_counts: ArrayLike, eps: float = 0.0) -> NDArray:
    """(B, K) sum_j W_jk h(m*_bj) for replicate reference means m*_b = c_b Y_ref / sum c_b (chunk-additive)."""
    c = np.asarray(ref_counts, dtype=np.float64)
    m = (c @ np.asarray(Y_ref, dtype=np.float64)) / c.sum(axis=1, keepdims=True)
    if eps:
        m = np.clip(m, eps, 1 - eps)
    return entropy(m) @ np.asarray(W, dtype=np.float64)


def replicate_slopes_varying(X: ArrayLike, Yb: ArrayLike, counts: ArrayLike, inv: ArrayLike, term: int = 1
                             ) -> NDArray[np.float64]:
    """Coefficient ``term`` per replicate when the response differs by replicate: Yb (B, n), counts (B, n)."""
    X = np.asarray(X, dtype=np.float64); Yb = np.asarray(Yb, dtype=np.float64); c = np.asarray(counts, dtype=np.float64)
    XtWy = np.einsum("bn,nk,bn->bk", c, X, Yb)
    return np.einsum("bk,bk->b", np.asarray(inv, dtype=np.float64)[:, term, :], XtWy)


# --------------------------------------------------------------------------- entropy decomposition
def jensen_gap(beta: ArrayLike) -> NDArray[np.float64]:
    """Per-site h(mean_i beta_ij) - mean_i h(beta_ij) = I(M; S) (bits) for equally weighted donors (rows)."""
    b = probability(beta)
    return entropy(b.mean(axis=0)) - entropy(b).mean(axis=0)


# --------------------------------------------------------------------------- resampling
def genomic_blocks(chrom: ArrayLike, pos: ArrayLike, size: int) -> NDArray[np.int64]:
    """Integer block id per CpG: consecutive ``size``-bp windows within each chromosome (ids are dense, 0..n-1)."""
    c = np.asarray(chrom).astype(str); p = np.asarray(pos, dtype=np.int64)
    if size <= 0 or np.any(p < 0):
        raise ValueError("size must be positive and positions non-negative")
    keys = np.char.add(np.char.add(c, ":"), (p // size).astype(str))
    _, ids = np.unique(keys, return_inverse=True)
    return ids.astype(np.int64)


def block_count_matrix(n_blocks: int, n_boot: int, seed: int) -> NDArray[np.int32]:
    """(n_boot, n_blocks) counts of blocks drawn with replacement (n_blocks draws per replicate)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, n_blocks), dtype=np.int32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
    return out


def bootstrap_summary(estimate: float, reps: ArrayLike, alpha: float = 0.05) -> dict:
    """Percentile and basic intervals, bootstrap SE and bias, normal-approximation two-sided p for 0.

    The basic (pivot) interval [2 est - q_hi, 2 est - q_lo] corrects a shift between the bootstrap distribution and
    the estimate (e.g. the noise inflation of squared slopes); p = 2 Phi(-|est| / SE).
    """
    r = np.asarray(reps, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 10 or not np.isfinite(estimate):
        return dict(estimate=estimate, se=np.nan, ci_lo=np.nan, ci_hi=np.nan, basic_lo=np.nan, basic_hi=np.nan,
                    bias=np.nan, p=np.nan, n_rep=int(r.size))
    lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
    se = float(r.std(ddof=1))
    p = float(2 * stats.norm.sf(abs(estimate) / se)) if se > 0 else np.nan
    return dict(estimate=float(estimate), se=se, ci_lo=float(lo), ci_hi=float(hi), basic_lo=float(2 * estimate - hi),
                basic_hi=float(2 * estimate - lo), bias=float(r.mean() - estimate), p=p, n_rep=int(r.size))


def holm(p: ArrayLike) -> NDArray[np.float64]:
    """Holm step-down adjusted p-values (NaN kept as NaN)."""
    p = np.asarray(p, dtype=np.float64); out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return out
    o = ok[np.argsort(p[ok])]; m = o.size
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out[o] = np.minimum(adj, 1.0)
    return out


def bh(p: ArrayLike) -> NDArray[np.float64]:
    """Benjamini-Hochberg adjusted p-values (NaN kept as NaN)."""
    p = np.asarray(p, dtype=np.float64); out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return out
    o = ok[np.argsort(p[ok])]; m = o.size
    adj = np.minimum.accumulate((m / np.arange(m, 0, -1) * p[o][::-1]))[::-1]
    out[o] = np.minimum(adj, 1.0)
    return out


def minimum_detectable_difference(se: ArrayLike, alpha: float = 0.05, power: float = 0.80) -> NDArray[np.float64]:
    """(z_{1 - alpha/2} + z_power) * SE: the true difference detected with the given power by a two-sided z test."""
    return (stats.norm.isf(alpha / 2) + stats.norm.ppf(power)) * np.asarray(se, dtype=np.float64)


# --------------------------------------------------------------------------- synthetic data
def simulate_cpg_aging(n_donors: int, slopes: ArrayLike, intercepts: ArrayLike, sd: ArrayLike, rng: np.random.Generator,
                       age_range=(45.0, 80.0), sd_slope: ArrayLike | None = None, ref_age: float = 50.0
                       ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Ages and betas (donors x sites): beta = a + b x + e, x = (age - ref)/10, SD(e) = sd * (1 + sd_slope x).

    Values are clipped to [1e-4, 1 - 1e-4] (synthetic only). Returns (age, beta).
    """
    age = rng.uniform(*age_range, n_donors)
    x = (age - ref_age) / 10.0
    b = np.asarray(slopes, dtype=np.float64); a = np.asarray(intercepts, dtype=np.float64)
    s = np.asarray(sd, dtype=np.float64) * np.ones_like(b)
    g = np.zeros_like(b) if sd_slope is None else np.asarray(sd_slope, dtype=np.float64) * np.ones_like(b)
    scale = s[None, :] * np.maximum(1 + g[None, :] * x[:, None], 0.05)
    y = a[None, :] + b[None, :] * x[:, None] + scale * rng.standard_normal((n_donors, b.size))
    return age, np.clip(y, 1e-4, 1 - 1e-4)


# --------------------------------------------------------------------------- regression helpers
def hc3_contrast(X: ArrayLike, Y: ArrayLike, c: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Linear combination c' coef and its HC3 standard error for every column of Y (donors x sites).

    Uses the Moore-Penrose inverse of X'X, so rank-deficient designs (e.g. collinear indicator sets) are allowed as long
    as c' coef is estimable (c in the row space of X), which is checked.
    """
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64); c = np.asarray(c, dtype=np.float64)
    XtXi = np.linalg.pinv(X.T @ X, hermitian=True)
    if not np.allclose(c @ XtXi @ (X.T @ X), c, atol=1e-8):
        raise ValueError("contrast is not estimable in this design")
    a = c @ XtXi @ X.T                                       # (n,)
    est = a @ Y
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    if np.any(h >= 1 - 1e-10):
        raise ValueError("HC3 undefined: leverage 1")
    coef = XtXi @ (X.T @ Y)
    R = (Y - X @ coef) / (1 - h)[:, None]
    return est, np.sqrt((a ** 2) @ (R ** 2))


def natural_spline_basis(x: ArrayLike, knots: ArrayLike) -> NDArray[np.float64]:
    """Natural cubic spline basis without intercept: columns x, d_1 - d_{K-1}, ..., d_{K-2} - d_{K-1} (K knots).

    d_k(x) = [(x - xi_k)_+^3 - (x - xi_K)_+^3] / (xi_K - xi_k) (Hastie, Tibshirani & Friedman, eq. 5.4-5.5);
    the basis is linear beyond the boundary knots.
    """
    x = np.asarray(x, dtype=np.float64); k = np.sort(np.asarray(knots, dtype=np.float64))
    if k.size < 3 or np.any(np.diff(k) <= 0):
        raise ValueError("need >= 3 strictly increasing knots")
    K = k.size

    def dk(j):
        return (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[K - 1], 0) ** 3) / (k[K - 1] - k[j])
    cols = [x] + [dk(j) - dk(K - 2) for j in range(K - 2)]
    return np.column_stack(cols)
