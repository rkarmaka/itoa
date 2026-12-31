"""Mathematics for the ITOA framework analyses: reference-relative decomposition from weighted moments, the
observed-to-reference KL decomposition, exact versus second-order mutual information, reference-anchored decay models
and read-level total correlation. Definitions only (no I/O); every reduction is float64.

Notation: donors (or samples) s with methylation fraction p_s at one CpG, sampling weights w_s >= 0 summing to 1,
reference fraction q. M is the binary methylation state of a molecule drawn from donor S.

* Quadratic decomposition (exact for any weights, population divisor):
      D = E_w[(p - q)^2] = (mu - q)^2 + Var_w(p) = B + N,    mu = E_w[p].
  Finite-sample corrected drift (independent evaluation and reference groups, sample variances):
      B_c = B - s^2 / n - s_ref^2 / n_ref   (unbiased for (E p - E q)^2; may be negative; not additive with N).
* Observed-to-reference KL decomposition (exact; KL(P_s || Q), the repository's ``reverse_kl``):
      E_w[KL(p_s || q)] = KL(mu || q) + I(M; S),    I(M; S) = h(mu) - E_w[h(p_s)].
  It follows from KL(p || q) = BCE(p, q) - h(p) with BCE linear in p. It does NOT hold for KL(Q || P_s): there
      E_w[KL(q || p_s)] = KL(q || mu) + G,   G = -q (E_w log2 p - log2 mu) - (1 - q)(E_w log2(1 - p) - log2(1 - mu)) >= 0,
  a Jensen gap of log-likelihood that is not I(M; S).
* Second-order approximation: I(M; S) ~= Var_w(p) / [2 ln 2 mu (1 - mu)] (Taylor expansion of h around mu).
* Reference-anchored decay models over tau (time from the reference age), p0 the reference fraction:
      symmetric   p(tau) = 1/2 + (p0 - 1/2) exp(-2 lambda tau),  lambda >= 0;
      asymmetric  p(tau) = p_inf + (p0 - p_inf) exp(-k tau),        k = lambda_+ + lambda_- >= 0, p_inf in [0, 1].
  For a fixed rate both are linear in their remaining coefficients, so they are fitted by a rate grid with closed-form
  coefficients per CpG (vectorized over CpGs; exact least squares on the grid).
* Total correlation of k binary sites: TC = sum_j H(M_j) - H(M_1..M_k) >= 0 (plug-in on the same reads).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import xlogy

LN2 = np.log(2.0)


def _h(p: NDArray) -> NDArray:
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / LN2


def _bce(q: NDArray, p: NDArray) -> NDArray:
    return -(xlogy(q, p) + xlogy(1 - q, 1 - p)) / LN2


def _check_unit(*arrays: NDArray) -> None:
    for a in arrays:
        if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
            raise ValueError("probabilities must be finite and in [0, 1]")


# --------------------------------------------------------------------------- decomposition from weighted moments
def decomposition_from_moments(m1: ArrayLike, m2: ArrayLike, mh: ArrayLike, q: ArrayLike,
                               mlog1: ArrayLike | None = None, mlog0: ArrayLike | None = None) -> dict[str, NDArray]:
    """Per-CpG reference-relative quantities from weighted moments of donor fractions.

    m1 = E_w[p], m2 = E_w[p^2], mh = E_w[h(p)] (bits), q = reference fraction; optional mlog1 = E_w[log2 p],
    mlog0 = E_w[log2(1 - p)] for KL(q || p_s). Shapes broadcast. Returns D, B, N, H_mu, H_within, I_exact,
    I_approx, KL_obs_ref (E_w KL(p_s || q)), KL_mu_ref (KL(mu || q)) and, when logs are given, KL_ref_obs
    (E_w KL(q || p_s)), KL_ref_mu (KL(q || mu)), G_ref (their gap).
    """
    m1, m2, mh, q = (np.asarray(a, dtype=np.float64) for a in (m1, m2, mh, q))
    N = np.maximum(m2 - m1 * m1, 0.0)
    B = (m1 - q) ** 2
    D = m2 - 2 * q * m1 + q * q
    H_mu = _h(np.clip(m1, 0, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        I_approx = N / (2 * LN2 * m1 * (1 - m1))
    bce_mu = -(xlogy(m1, q) + xlogy(1 - m1, 1 - q)) / LN2   # cross-entropy of q under mu: linear in mu
    out = dict(D=D, B=B, N=N, H_mu=H_mu, H_within=mh, I_exact=H_mu - mh, I_approx=I_approx,
               KL_obs_ref=bce_mu - mh, KL_mu_ref=bce_mu - H_mu)
    if mlog1 is not None and mlog0 is not None:
        mlog1 = np.asarray(mlog1, dtype=np.float64); mlog0 = np.asarray(mlog0, dtype=np.float64)
        Hq = _h(q)
        out["KL_ref_obs"] = -q * mlog1 - (1 - q) * mlog0 - Hq
        out["KL_ref_mu"] = _bce(q, np.clip(m1, 0, 1)) - Hq
        out["G_ref"] = out["KL_ref_obs"] - out["KL_ref_mu"]
    return out


def direct_decomposition(P: ArrayLike, q: ArrayLike) -> dict[str, NDArray]:
    """Same quantities computed directly from donors x CpGs fractions P (equal weights), for verification."""
    P = np.asarray(P, dtype=np.float64); q = np.asarray(q, dtype=np.float64)
    _check_unit(P, q)
    mu = P.mean(0)
    hp = _h(P)
    kl_obs = (-(xlogy(P, q) + xlogy(1 - P, 1 - q)) / LN2 - hp).mean(0)                          # KL(p_s||q)
    kl_ref = (_bce(np.broadcast_to(q, P.shape), P) - _h(q)).mean(0)                              # KL(q||p_s)
    return dict(D=((P - q) ** 2).mean(0), B=(mu - q) ** 2, N=((P - mu) ** 2).mean(0), I_exact=_h(mu) - hp.mean(0),
                KL_obs_ref=kl_obs, KL_mu_ref=-(xlogy(mu, q) + xlogy(1 - mu, 1 - q)) / LN2 - _h(mu),
                KL_ref_obs=kl_ref, KL_ref_mu=_bce(q, mu) - _h(q))


def corrected_drift(m1: ArrayLike, m2: ArrayLike, n: int, q: ArrayLike, q2: ArrayLike, n_ref: int) -> NDArray:
    """B_c = (mu - q)^2 - s^2/n - s_ref^2/n_ref with sample variances from moments (ddof = 1); may be negative.

    For bootstrap replicates with multiplicities, n and n_ref are the (fixed) numbers of draws."""
    m1, m2, q, q2 = (np.asarray(a, dtype=np.float64) for a in (m1, m2, q, q2))
    s2 = np.maximum(m2 - m1 * m1, 0) * n / (n - 1)
    s2r = np.maximum(q2 - q * q, 0) * n_ref / (n_ref - 1)
    return (m1 - q) ** 2 - s2 / n - s2r / n_ref


def regularized_kl_identity(P: ArrayLike, q: ArrayLike, eps: float) -> dict[str, float]:
    """Clip donor fractions and reference to [eps, 1 - eps] consistently, then return mean E KL(p_s||q),
    KL(mu||q), I(M;S) (mu = mean of the clipped fractions) and the identity residual."""
    if not 0 <= eps < 0.5:
        raise ValueError("eps must be in [0, 0.5)")
    P = np.clip(np.asarray(P, dtype=np.float64), eps, 1 - eps); q = np.clip(np.asarray(q, dtype=np.float64), eps, 1 - eps)
    d = direct_decomposition(P, q)
    return dict(KL_obs_ref=float(d["KL_obs_ref"].mean()), KL_mu_ref=float(d["KL_mu_ref"].mean()),
                I_exact=float(d["I_exact"].mean()),
                residual=float(np.max(np.abs(d["KL_obs_ref"] - d["KL_mu_ref"] - d["I_exact"]))))


# --------------------------------------------------------------------------- bootstrap weights
def stratified_bootstrap_counts(groups: ArrayLike, n_boot: int, seed: int) -> NDArray[np.int32]:
    """(n_boot + 1, n) multiplicities: row 0 all ones (point estimate); later rows resample within each group."""
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot + 1, g.size), dtype=np.int32)
    out[0] = 1
    for level in sorted(set(g.tolist()), key=str):
        idx = np.flatnonzero(g == level)
        draws = rng.integers(0, idx.size, size=(n_boot, idx.size))
        for b in range(n_boot):
            out[b + 1] += np.bincount(idx[draws[b]], minlength=g.size).astype(np.int32)
    return out


# --------------------------------------------------------------------------- reference-anchored decay models
def fit_linear(X: ArrayLike, Y: ArrayLike) -> NDArray[np.float64]:
    """OLS coefficients (k, m) for design X (n, k) and responses Y (n, m)."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def fit_symmetric(Y: ArrayLike, tau: ArrayLike, p0: ArrayLike | None, rates: ArrayLike) -> dict[str, NDArray]:
    """Least-squares symmetric decay toward 1/2 on a rate grid (rates >= 0, per unit of tau).

    p0 given (anchored, one parameter): p = 1/2 + (p0 - 1/2) e, e = exp(-2 lambda tau).
    p0 None (free start, two parameters): the start is fitted in closed form for each rate.
    Returns per-CpG best rate, start, SSE and the index of the rate on the grid."""
    Y = np.asarray(Y, dtype=np.float64); tau = np.asarray(tau, dtype=np.float64); rates = np.asarray(rates, dtype=np.float64)
    if np.any(rates < 0):
        raise ValueError("rates must be >= 0")
    Z = Y - 0.5
    E = np.exp(-2.0 * np.outer(tau, rates))          # (n, R)
    Szz = (Z * Z).sum(0)                              # (m,)
    Sze = Z.T @ E                                     # (m, R)
    See = (E * E).sum(0)                              # (R,)
    if p0 is not None:
        a = np.asarray(p0, dtype=np.float64) - 0.5
        sse = Szz[:, None] - 2 * a[:, None] * Sze + (a * a)[:, None] * See[None, :]
        k = np.argmin(sse, axis=1)
        start = np.asarray(p0, dtype=np.float64)
    else:
        a_all = Sze / See[None, :]
        sse = Szz[:, None] - a_all * Sze
        k = np.argmin(sse, axis=1)
        start = 0.5 + a_all[np.arange(len(k)), k]
    return dict(rate=rates[k], start=start, sse=sse[np.arange(len(k)), k], index=k)


def predict_symmetric(tau: ArrayLike, start: ArrayLike, rate: ArrayLike) -> NDArray[np.float64]:
    tau = np.asarray(tau, dtype=np.float64)
    return 0.5 + (np.asarray(start)[None, :] - 0.5) * np.exp(-2.0 * np.outer(tau, rate))


def fit_asymmetric(Y: ArrayLike, tau: ArrayLike, p0: ArrayLike | None, rates: ArrayLike,
                   bound_equilibrium: bool = True) -> dict[str, NDArray]:
    """Least-squares asymmetric decay p = p_inf + (p0 - p_inf) exp(-k tau) on a grid of k > 0.

    p0 given (anchored): p_inf in closed form (clipped to [0, 1] when ``bound_equilibrium``; the SSE is then evaluated
    at the clipped value, which is the constrained optimum of a one-dimensional quadratic).
    p0 None: (p0, p_inf) by two-parameter least squares (unconstrained) for each k.
    """
    Y = np.asarray(Y, dtype=np.float64); tau = np.asarray(tau, dtype=np.float64); rates = np.asarray(rates, dtype=np.float64)
    if np.any(rates <= 0):
        raise ValueError("rates must be > 0 (k = 0 is the constant model)")
    E = np.exp(-np.outer(tau, rates)); G = 1.0 - E    # (n, R)
    Syy = (Y * Y).sum(0); Sye = Y.T @ E; Syg = Y.T @ G
    See = (E * E).sum(0); Seg = (E * G).sum(0); Sgg = (G * G).sum(0)
    m = Y.shape[1]
    if p0 is not None:
        a = np.asarray(p0, dtype=np.float64)
        # residual r = y - a e - c g ;  c* = (Syg - a Seg) / Sgg
        c = (Syg - a[:, None] * Seg[None, :]) / Sgg[None, :]
        if bound_equilibrium:
            c = np.clip(c, 0.0, 1.0)
        sse = (Syy[:, None] - 2 * a[:, None] * Sye - 2 * c * Syg + (a * a)[:, None] * See[None, :]
               + 2 * a[:, None] * c * Seg[None, :] + c * c * Sgg[None, :])
        k = np.argmin(sse, axis=1); r = np.arange(m)
        return dict(rate=rates[k], start=a, equilibrium=c[r, k], sse=sse[r, k], index=k)
    det = See * Sgg - Seg * Seg                       # (R,)
    a_all = (Sye * Sgg[None, :] - Syg * Seg[None, :]) / det[None, :]
    c_all = (Syg * See[None, :] - Sye * Seg[None, :]) / det[None, :]
    sse = (Syy[:, None] - 2 * a_all * Sye - 2 * c_all * Syg + a_all ** 2 * See[None, :]
           + 2 * a_all * c_all * Seg[None, :] + c_all ** 2 * Sgg[None, :])
    k = np.argmin(sse, axis=1); r = np.arange(m)
    return dict(rate=rates[k], start=a_all[r, k], equilibrium=c_all[r, k], sse=sse[r, k], index=k)


def predict_asymmetric(tau: ArrayLike, start: ArrayLike, equilibrium: ArrayLike, rate: ArrayLike) -> NDArray[np.float64]:
    E = np.exp(-np.outer(np.asarray(tau, dtype=np.float64), rate))
    return np.asarray(equilibrium)[None, :] + (np.asarray(start) - np.asarray(equilibrium))[None, :] * E


# --------------------------------------------------------------------------- read-level total correlation
def pattern_counts(reads: ArrayLike) -> NDArray[np.int64]:
    """Counts of the 2^k binary patterns (first column = most significant bit) for reads (n, k) of 0/1."""
    R = np.asarray(reads)
    if R.ndim != 2 or not np.isin(R, (0, 1)).all():
        raise ValueError("reads must be an (n, k) array of 0/1")
    k = R.shape[1]
    codes = R.astype(np.int64) @ (1 << np.arange(k - 1, -1, -1))
    return np.bincount(codes, minlength=1 << k)


def plugin_entropy(counts: ArrayLike) -> float:
    c = np.asarray(counts, dtype=np.float64); n = c.sum()
    p = c[c > 0] / n
    return float(-(p * np.log2(p)).sum())


def miller_madow_entropy(counts: ArrayLike) -> float:
    c = np.asarray(counts, dtype=np.float64)
    return plugin_entropy(c) + (np.count_nonzero(c) - 1) / (2 * c.sum() * LN2)


_EULER_GAMMA = 0.5772156649015329


def _grassberger_g_table(max_n: int) -> NDArray[np.float64]:
    """Exact Grassberger (2003, Eq. 27) G_n sequence via recurrence (float64, G_0 = 0)."""
    nmax = max(int(max_n), 2)
    G = np.zeros(nmax + 1, dtype=np.float64)
    G[1] = -_EULER_GAMMA - LN2
    G[2] = 2.0 - _EULER_GAMMA - LN2
    for m in range(1, (nmax // 2) + 1):
        odd = 2 * m + 1
        even = 2 * m + 2
        if odd <= nmax:
            G[odd] = G[2 * m]
        if even <= nmax:
            G[even] = G[2 * m] + 2.0 / float(odd)
    return G


def grassberger_entropy(counts: ArrayLike) -> float:
    """Exact fixed-N Grassberger (2003, Eq. 27) low-bias entropy estimator in bits.

    Returns 0.0 identically for monomorphic observations (single nonzero count), avoiding
    O(1/N) odd/even oscillation on constant sites.
    """
    from scipy.special import digamma

    c = np.asarray(counts, dtype=np.int64)
    c = c[c > 0]
    n = int(c.sum())
    if n <= 0:
        return float("nan")
    if len(c) <= 1:
        return 0.0
    gt = _grassberger_g_table(int(c.max()))
    h_nats = float(digamma(float(n))) - float(np.sum(c.astype(np.float64) * gt[c], dtype=np.float64)) / float(n)
    return float(h_nats / LN2)


_ENTROPY_ESTIMATORS = {
    "plugin": plugin_entropy,
    "miller_madow": miller_madow_entropy,
    "grassberger": grassberger_entropy,
}


def total_correlation(reads: ArrayLike, estimator: str = "plugin") -> dict[str, float]:
    """H_joint, sum of marginal entropies and TC = sum H(M_j) - H_joint for reads (n, k).

    Supported estimators:
      - ``'plugin'``: exact plug-in Shannon entropy (TC >= 0 guaranteed by sub-additivity).
      - ``'miller_madow'``: Miller-Madow finite-sample bias-corrected entropy.
      - ``'grassberger'``: exact fixed-N Grassberger (2003, Eq. 27) low-bias entropy.
    Raises ``ValueError`` for any unsupported estimator name.
    """
    if estimator not in _ENTROPY_ESTIMATORS:
        valid = ", ".join(repr(k) for k in sorted(_ENTROPY_ESTIMATORS))
        raise ValueError(f"Unknown entropy estimator {estimator!r}; expected one of {valid}.")
    R = np.asarray(reads)
    f = _ENTROPY_ESTIMATORS[estimator]
    hj = f(pattern_counts(R))
    hm = [f(np.bincount(R[:, j].astype(int), minlength=2)) for j in range(R.shape[1])]
    return dict(H_joint=hj, H_marginal_sum=float(np.sum(hm)), TC=float(np.sum(hm) - hj), n_reads=int(R.shape[0]))


def independent_site_null(reads: ArrayLike, n_perm: int, seed: int, estimator: str = "plugin") -> NDArray[np.float64]:
    """TC of reads whose columns are permuted independently across reads: marginal counts are preserved exactly and
    joint dependence is removed. Returns the null TC values (n_perm,)."""
    if estimator not in _ENTROPY_ESTIMATORS:
        valid = ", ".join(repr(k) for k in sorted(_ENTROPY_ESTIMATORS))
        raise ValueError(f"Unknown entropy estimator {estimator!r}; expected one of {valid}.")
    R = np.asarray(reads).copy()
    rng = np.random.default_rng(seed)
    out = np.empty(n_perm)
    for b in range(n_perm):
        S = np.column_stack([rng.permutation(R[:, j]) for j in range(R.shape[1])])
        out[b] = total_correlation(S, estimator)["TC"]
    return out
