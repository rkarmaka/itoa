"""Reference-free age slopes for comparing cohorts: per-site mean slopes, donor-level spread and directional scores.

Mathematical definitions only; no dataset constants. Arrays are donors x sites, float64 reductions.

For design X (n x q, intercept included, time in column k) and sites Y (n x p):
- site slope b_j = [pinv(X) Y]_kj with HC3 standard error;
- spread contribution u_ij = e_ij^2 / (1 - h_i), the leverage-corrected squared residual, so E[u_ij] = var(Y_ij | X)
  under the per-site linear mean model; the slope of a group mean of u on time is the change in between-donor
  variance per unit time (it equals the mean of the per-site variance slopes, because both steps are linear);
- directional score s_i = mean_j w_j Y_ij over a site group, with fixed weights w (for example signs of slopes
  estimated in independent donors); its time slope equals the mean of w_j b_j.

Between-donor variance is not cell-to-cell variability, and cross-sectional slopes are not transition rates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def design_matrix(meta: pd.DataFrame, time: str, covariates=(), categorical=(), *, pool_below: int | None = None,
                  pooled_label: str = 'pooled'):
    """Intercept, time, numeric covariates and treatment-coded categoricals; returns (X, index of time).

    pool_below: categorical levels with fewer donors than this are merged into one pooled level first; if that pooled
    level is itself smaller than pool_below, its donors join the most common level instead.
    """
    bad_cat = set(categorical) - set(covariates)
    if bad_cat: raise ValueError(f'Categorical column(s) not in covariates: {sorted(bad_cat)}')
    x = meta[[time] + list(covariates)].copy()
    if x.isna().any().any(): raise ValueError('Missing time or covariate values')
    for column in x:
        if column in categorical:
            x[column] = x[column].astype(str)
            if pool_below:
                counts = x[column].value_counts()
                small = counts.index[counts < pool_below]
                if len(small):
                    target = pooled_label if counts[small].sum() >= pool_below else counts.index[0]
                    x.loc[x[column].isin(small), column] = target
        else:
            x[column] = pd.to_numeric(x[column], errors='raise').astype(float)
            if not np.isfinite(x[column]).all(): raise ValueError('Non-finite time or covariate values')
    x = pd.get_dummies(x, columns=list(categorical), drop_first=True, dtype=float).astype(float)
    x.insert(0, 'intercept', 1.0)
    if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1] or len(x) <= x.shape[1] + 2:
        raise ValueError('Rank-deficient or under-determined design')
    return x, list(x).index(time)


def _projection(X):
    inv = np.linalg.pinv(X)
    leverage = np.sum(X * inv.T, axis=1)
    if np.any(leverage >= 1 - 1e-10): raise ValueError('Unit leverage: a donor is fitted exactly (pool sparse levels)')
    return inv, leverage


def leverage(X):
    """Hat-matrix diagonal of design X; raises if any donor is fitted exactly."""
    return _projection(np.asarray(X, float))[1]


def _group_masks(groups, p: int) -> dict[str, tuple[np.ndarray, int]]:
    """Validate site groups (integer indices or boolean masks) and return {name: (bool mask, count)}."""
    masks = {}
    for name, idx in (groups or {}).items():
        arr = np.asarray(idx)
        if arr.dtype == bool:
            if arr.shape != (p,): raise ValueError(f'Boolean group mask {name!r} must have length {p}')
            mask = arr.copy()
        else:
            if arr.size == 0: raise ValueError(f'Empty site group: {name!r}')
            if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f'Group {name!r} must be 1-D integer indices or a boolean mask')
            if np.any((arr < 0) | (arr >= p)): raise ValueError(f'Site indices out of range in group {name!r}')
            mask = np.zeros(p, bool)
            mask[arr] = True
            if int(mask.sum()) != arr.size: raise ValueError(f'Duplicate site indices in group {name!r}')
        count = int(mask.sum())
        if count == 0: raise ValueError(f'Empty site group: {name!r}')
        masks[name] = (mask, count)
    return masks


def fit_sites(Y, X, k: int, groups=None, *, block_size: int = 20000):
    """Per-site time slopes (HC3) and, per site group, donor means of leverage-corrected squared residuals.

    Y: donors x sites. groups: mapping name -> integer site indices or boolean mask (optional).
    Returns dict(slope, se, u_mean) with u_mean a DataFrame donors x groups (empty without groups).
    """
    X = np.asarray(X, float); n, p = Y.shape[0], Y.shape[1]
    if X.shape[0] != n: raise ValueError('Design and data rows differ')
    inv, leverage = _projection(X)
    w = inv[k]
    slope = np.empty(p); se = np.empty(p)
    masks = _group_masks(groups, p)
    sums = {name: np.zeros(n) for name in masks}
    for start in range(0, p, block_size):
        stop = min(start + block_size, p)
        y = np.asarray(Y[:, start:stop], float)
        if not np.isfinite(y).all(): raise ValueError('Sites must be complete')
        coef = inv @ y
        resid = y - X @ coef
        slope[start:stop] = coef[k]
        se[start:stop] = np.sqrt(np.sum((w[:, None] * resid / (1 - leverage[:, None])) ** 2, axis=0))
        if masks:
            u = resid ** 2 / (1 - leverage[:, None])
            for name, (mask, _) in masks.items():
                m = mask[start:stop]
                if m.any(): sums[name] += u[:, m].sum(axis=1)
    u_mean = pd.DataFrame({name: sums[name] / count for name, (_, count) in masks.items()})
    return dict(slope=slope, se=se, u_mean=u_mean)


def directional_scores(Y, weights, groups, *, block_size: int = 20000):
    """Donor scores: mean over each site group of weights_j * Y_ij (donors x groups DataFrame)."""
    n, p = Y.shape[0], Y.shape[1]
    weights = np.asarray(weights, float)
    if weights.shape != (p,) or not np.isfinite(weights).all(): raise ValueError('One finite weight per site required')
    masks = _group_masks(groups, p)
    out = {name: np.zeros(n) for name in masks}
    for start in range(0, p, block_size):
        stop = min(start + block_size, p)
        raw = np.asarray(Y[:, start:stop], float)
        if not np.isfinite(raw).all(): raise ValueError('Sites must be complete')
        y = raw * weights[start:stop]
        for name, (mask, _) in masks.items():
            m = mask[start:stop]
            if m.any(): out[name] += y[:, m].sum(axis=1)
    return pd.DataFrame({name: out[name] / count for name, (_, count) in masks.items()})


def donor_slope(y, X, k: int):
    """Time slope of one donor-level outcome with HC3 standard error, 95% normal interval and P value."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    if X.shape[0] != len(y): raise ValueError('Design and outcome rows differ')
    if not np.isfinite(y).all(): raise ValueError('Outcome must be complete')
    inv, leverage = _projection(X)
    coef = inv @ y; resid = y - X @ coef
    se = float(np.sqrt(np.sum((inv[k] * resid / (1 - leverage)) ** 2)))
    est = float(coef[k]); z = est / se if se > 0 else np.nan
    return dict(estimate=est, se=se, ci_low=est - norm.ppf(.975) * se, ci_high=est + norm.ppf(.975) * se,
                p_value=float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan, n=len(y))


def contrast(a: dict, b: dict):
    """Difference a - b of two independent estimates (normal approximation)."""
    a_est, a_se = float(a['estimate']), float(a['se'])
    b_est, b_se = float(b['estimate']), float(b['se'])
    if not np.isfinite([a_est, a_se, b_est, b_se]).all() or a_se < 0 or b_se < 0:
        raise ValueError('Contrast requires finite estimates and nonnegative standard errors')
    est = a_est - b_est; se = float(np.hypot(a_se, b_se))
    z = est / se if se > 0 else np.nan
    return dict(estimate=est, se=se, ci_low=est - norm.ppf(.975) * se, ci_high=est + norm.ppf(.975) * se,
                p_value=float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan)
