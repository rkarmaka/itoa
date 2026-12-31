"""Count-aware ITOA framework quantities for groups of bisulfite-sequencing profiles (definitions only; no I/O).

Notation per CpG j: group animals i = 1..n_g with methylated reads k_ij of n_ij, fractions p_ij = k_ij / n_ij; young
reference animals r = 1..n_ref with fractions p_rj; reference q_j = mean_r p_rj (equal animal weights).

Quadratic (all float64):
* Exact identity (population divisor): D = mean_i (p_i - q)^2 = B + N, B = (mu - q)^2, N = Var_0(p).
* Read-sampling variance of one fraction (binomial reads, unbiased): v_ij = p_ij (1 - p_ij) / (n_ij - 1).
* Corrected dispersion: N_c = s^2 - mean_i v_ij  (s^2 with ddof 1; unbiased for between-animal variance of the true
  fractions under independent binomial reads; may be negative).
* Corrected drift: B_c = B - s^2 / n_g - s_ref^2 / n_ref  (unbiased for (E p - E q)^2; s^2 already contains read noise).
  B_c and N_c are separate estimands: B_c + N_c estimates the population-level departure but is not the raw D.

Information units (bits), plug-in on whatever counts are supplied (use equal-depth counts to compare groups):
* E_i KL(p_i || q) = KL(mu || q) + I(M; S),  I(M; S) = H(mu) - mean_i H(p_i)  (exact; requires 0 < q < 1 for
  finiteness; see itoa.statistics.framework).
* H(M) = H(M | S) + I(M; S) with H(M) = H(mu), H(M | S) = mean_i H(p_i).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .framework import direct_decomposition


def equal_depth(k: ArrayLike, n: ArrayLike, depth: ArrayLike, seed: int) -> NDArray[np.int64]:
    """Methylated counts after subsampling each profile, without replacement, to ``depth`` reads per site.

    k, n: (samples, sites) integer counts; depth: (sites,) integers with depth <= n everywhere. Hypergeometric draws
    preserve the read-level fraction in expectation and give every sample the same depth at each site."""
    k = np.asarray(k, dtype=np.int64); n = np.asarray(n, dtype=np.int64); depth = np.asarray(depth, dtype=np.int64)
    if k.shape != n.shape or k.ndim != 2 or depth.shape != (k.shape[1],):
        raise ValueError('Require (samples, sites) counts and a (sites,) depth')
    if np.any((k < 0) | (k > n)) or np.any(depth < 1) or np.any(depth > n):
        raise ValueError('Counts must satisfy 0 <= k <= n and 1 <= depth <= n')
    rng = np.random.default_rng(seed)
    return rng.hypergeometric(k, n - k, np.broadcast_to(depth, k.shape)).astype(np.int64)


def read_variance(k: ArrayLike, n: ArrayLike) -> NDArray[np.float64]:
    """Unbiased binomial sampling variance of p = k / n: p (1 - p) / (n - 1); requires n > 1."""
    k = np.asarray(k, dtype=np.float64); n = np.asarray(n, dtype=np.float64)
    if np.any(n <= 1):
        raise ValueError('Coverage > 1 required')
    p = k / n
    return p * (1 - p) / (n - 1)


def quadratic(k: ArrayLike, n: ArrayLike, k_ref: ArrayLike, n_ref: ArrayLike) -> dict[str, NDArray]:
    """Per-CpG exact and corrected quadratic terms for one group against the reference animals' mean."""
    k, n, k_ref, n_ref = (np.asarray(a, dtype=np.float64) for a in (k, n, k_ref, n_ref))
    p, pr = k / n, k_ref / n_ref
    ng, nr = p.shape[0], pr.shape[0]
    if ng < 2 or nr < 2:
        raise ValueError('Need >= 2 animals in the group and in the reference')
    q = pr.mean(0)
    mu = p.mean(0)
    D = ((p - q) ** 2).mean(0)
    B = (mu - q) ** 2
    N = p.var(0)
    s2 = p.var(0, ddof=1)
    s2_ref = pr.var(0, ddof=1)
    v = read_variance(k, n).mean(0)
    return dict(q=q, mu=mu, D=D, B=B, N=N, s2=s2, read_var=v, N_c=s2 - v, B_c=B - s2 / ng - s2_ref / nr,
                shift=mu - q)


def information(k: ArrayLike, n: ArrayLike, q: ArrayLike) -> dict[str, NDArray]:
    """Per-CpG plug-in information quantities for one group (rows = animals); q must lie strictly inside (0, 1)."""
    p = np.asarray(k, dtype=np.float64) / np.asarray(n, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if np.any((q <= 0) | (q >= 1)):
        raise ValueError('KL decomposition requires 0 < q < 1')
    d = direct_decomposition(p, q)
    H_mu = _h(p.mean(0))
    H_within = H_mu - d['I_exact']
    return dict(E_KL=d['KL_obs_ref'], KL_mean=d['KL_mu_ref'], I=d['I_exact'], H_pooled=H_mu, H_within=H_within,
                KL_residual=d['KL_obs_ref'] - d['KL_mu_ref'] - d['I_exact'])


def size_matched_information(k: ArrayLike, n: ArrayLike, q: ArrayLike, size: int) -> dict[str, float]:
    """Mean over CpGs of the information quantities, averaged over every subset of ``size`` animals, so groups of
    different sizes are compared at the same number of animals (plug-in I and KL(mu || q) depend on group size)."""
    k = np.asarray(k); n = np.asarray(n)
    if not 2 <= size <= k.shape[0]:
        raise ValueError('Subset size must be between 2 and the group size')
    rows = []
    for idx in combinations(range(k.shape[0]), size):
        d = information(k[list(idx)], n[list(idx)], q)
        rows.append({key: float(np.mean(val, dtype=np.float64)) for key, val in d.items()})
    keys = rows[0].keys()
    out = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    out.update({f'{key}_min': float(min(r[key] for r in rows)) for key in ('E_KL', 'KL_mean', 'I', 'H_pooled', 'H_within')})
    out.update({f'{key}_max': float(max(r[key] for r in rows)) for key in ('E_KL', 'KL_mean', 'I', 'H_pooled', 'H_within')})
    out['n_subsets'] = len(rows)
    return out


def _h(p: NDArray) -> NDArray:
    from scipy.special import xlogy
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / np.log(2.0)
