"""Panel-contrast mathematics: matched control CpGs, replicate (bootstrap) regressions, lineage scores.

Definitions only (no I/O); every reduction is float64.

* Matched controls: for each treated CpG, ``k`` control CpGs drawn without replacement from a pool,
  inside exact strata, nearest-first in caliper-scaled Euclidean distance, subject to a box caliper
  (|feature difference| <= caliper for every feature). Controls are assigned round-robin (every
  treated CpG receives its r-th control before any receives its (r+1)-th) in a seeded random order,
  so early treated CpGs cannot exhaust the closest candidates.
* Replicate regressions: a donor bootstrap that resamples rows with replacement is equivalent to a
  weighted least-squares fit with integer weights equal to the number of times each row is drawn.
  ``bootstrap_counts`` reproduces the draws of ``rng.integers(0, n, n)`` replicate by replicate, and
  ``replicate_coefficients`` returns the OLS coefficients of every replicate for many outcomes at once.
* Lineage margin: for a donor profile beta and two references (own q_s, other q_o),
  CE(q_o, beta) - CE(q_s, beta) = (q_s - q_o) * log2(beta / (1 - beta)) per site (exact identity), so
  the cross-lineage minus own-lineage cross-entropy is a linear score in logit2(beta).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..core.metrics import bce, probability


# --------------------------------------------------------------------------- matching
def knn_match(treated: ArrayLike, pool: ArrayLike, treated_strata: ArrayLike, pool_strata: ArrayLike, k: int,
              calipers: ArrayLike, rng: np.random.Generator) -> NDArray[np.int64]:
    """Round-robin nearest-neighbour 1:k matching without replacement; returns (n_treated, k) pool indices, -1 if none.

    treated, pool: (n, d) features; calipers: (d,) positive box calipers (features are divided by them, so the
    distance is caliper-scaled). A candidate is eligible when it shares the stratum, is unused, and every scaled
    absolute difference is <= 1.
    """
    t = np.asarray(treated, dtype=np.float64); p = np.asarray(pool, dtype=np.float64)
    cal = np.asarray(calipers, dtype=np.float64)
    if t.ndim != 2 or p.ndim != 2 or t.shape[1] != p.shape[1] or cal.shape != (t.shape[1],) or np.any(cal <= 0):
        raise ValueError("treated/pool must be (n, d) with d positive calipers")
    if k < 1:
        raise ValueError("k must be >= 1")
    if not (np.isfinite(t).all() and np.isfinite(p).all()):
        raise ValueError("features must be finite")
    ts = np.asarray(treated_strata); ps = np.asarray(pool_strata)
    ts_, ps_ = t / cal, p / cal
    out = np.full((len(t), k), -1, dtype=np.int64)
    used = np.zeros(len(p), dtype=bool)
    trees = {}
    for s in np.unique(ts):
        members = np.flatnonzero(ps == s)
        trees[s] = (members, cKDTree(ps_[members]) if len(members) else None)
    order = rng.permutation(len(t))
    max_dist = np.sqrt(t.shape[1])                      # a box-caliper-compatible candidate lies within this radius
    for r in range(k):
        for i in order:
            members, tree = trees[ts[i]]
            if tree is None:
                continue
            q = min(len(members), 32 * (r + 1))
            while True:
                d, j = tree.query(ts_[i], k=q)
                d = np.atleast_1d(d); j = np.atleast_1d(j)
                cand = members[j]
                ok = ~used[cand] & np.all(np.abs(ps_[cand] - ts_[i]) <= 1, axis=1)
                if ok.any():
                    pick = cand[np.flatnonzero(ok)[0]]
                    out[i, r] = pick; used[pick] = True
                    break
                if q >= len(members) or d[-1] > max_dist:
                    break
                q = min(len(members), 4 * q)
    return out


def balance_table(treated: ArrayLike, controls: ArrayLike, names, control_weights: ArrayLike | None = None) -> list[dict]:
    """Per-feature balance: means, standardized mean difference (pooled SD), variance ratio, KS distance.

    ``control_weights`` (non-negative) weight control rows, e.g. 1/k for 1:k matched sets.
    """
    t = np.asarray(treated, dtype=np.float64); c = np.asarray(controls, dtype=np.float64)
    w = np.ones(len(c)) if control_weights is None else np.asarray(control_weights, dtype=np.float64)
    w = w / w.sum()
    rows = []
    for f, name in enumerate(names):
        a, b = t[:, f], c[:, f]
        mb = float(np.sum(w * b)); vb = float(np.sum(w * (b - mb) ** 2))
        va = float(a.var(ddof=0))
        sd = np.sqrt((va + vb) / 2)
        grid = np.unique(np.concatenate([a, b]))
        Fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
        ob = np.argsort(b); cw = np.cumsum(w[ob])
        Fb = np.concatenate([[0.0], cw])[np.searchsorted(b[ob], grid, side="right")]
        rows.append(dict(feature=name, treated_mean=float(a.mean()), control_mean=mb,
                         smd=float((a.mean() - mb) / sd) if sd > 0 else 0.0,
                         variance_ratio=float(va / vb) if vb > 0 else np.nan, ks=float(np.max(np.abs(Fa - Fb)))))
    return rows


# --------------------------------------------------------------------------- replicate regressions
def bootstrap_counts(n: int, n_boot: int, seed: int) -> NDArray[np.int64]:
    """(n_boot, n) resampling counts, identical to drawing ``rng.integers(0, n, n)`` n_boot times in order."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return out


def replicate_inverse(X: ArrayLike, counts: ArrayLike, pseudo: bool = False) -> NDArray[np.float64]:
    """(B, k, k) inverses of X' diag(w_b) X for every replicate's count vector w_b.

    pseudo=True uses the Moore-Penrose pseudo-inverse (minimum-norm coefficients), for designs with indicator columns
    that can be absent from a resample; estimable coefficients (e.g. the age slope) are unaffected.
    """
    X = np.asarray(X, dtype=np.float64); W = np.asarray(counts, dtype=np.float64)
    G = np.einsum("bn,nk,nl->bkl", W, X, X)
    return np.linalg.pinv(G, hermitian=True) if pseudo else np.linalg.inv(G)


def replicate_coefficients(X: ArrayLike, Y: ArrayLike, counts: ArrayLike, inv: ArrayLike | None = None,
                           pseudo: bool = False) -> NDArray[np.float64]:
    """(B, k, sites) weighted-OLS coefficients of Y (donors x sites) for every replicate (row-resampling equivalent)."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    W = np.asarray(counts, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    Ginv = replicate_inverse(X, W, pseudo) if inv is None else np.asarray(inv, dtype=np.float64)
    XtWY = np.stack([(W * X[:, j]) @ Y for j in range(X.shape[1])], axis=1)      # (B, k, sites)
    return np.einsum("bkl,bls->bks", Ginv, XtWY)


def hc3_columns(X: ArrayLike, Y: ArrayLike, term: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """OLS coefficient ``term`` and its HC3 standard error for every column of Y (donors x sites)."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    XtXi = np.linalg.inv(X.T @ X); A = XtXi @ X.T                      # (k, n)
    coef = A @ Y
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    if np.any(h >= 1 - 1e-10):
        raise ValueError("HC3 undefined: leverage 1")
    R = (Y - X @ coef) / (1 - h)[:, None]
    se = np.sqrt((A[term] ** 2) @ (R ** 2))
    return coef[term], se


# --------------------------------------------------------------------------- lineage scores
def lineage_margin_bits(beta: ArrayLike, q_own: ArrayLike, q_other: ArrayLike) -> NDArray[np.float64]:
    """Per-donor mean over sites of CE(q_other, beta) - CE(q_own, beta) = (q_own - q_other) * logit2(beta).

    beta (donors x sites) must lie strictly inside (0, 1); the exact identity is checked.
    """
    b = probability(beta); qs = probability(q_own); qo = probability(q_other)
    if np.any((b <= 0) | (b >= 1)):
        raise ValueError("beta must lie strictly inside (0, 1) for the logit form")
    score = ((qs - qo)[None, :] * (np.log2(b) - np.log2(1 - b))).mean(axis=1)
    direct = (bce(np.broadcast_to(qo, b.shape), b) - bce(np.broadcast_to(qs, b.shape), b)).mean(axis=1)
    if not np.allclose(score, direct, rtol=1e-9, atol=1e-12):
        raise AssertionError("cross-entropy margin identity failed")
    return score


def toward_signs(q_own: ArrayLike, q_other: ArrayLike) -> NDArray[np.float64]:
    """+1 where the other lineage's reference is higher (an increase moves toward it), -1 where lower, 0 if equal."""
    return np.sign(np.asarray(q_other, dtype=np.float64) - np.asarray(q_own, dtype=np.float64))
