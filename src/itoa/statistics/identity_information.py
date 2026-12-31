"""Cellular-identity information on marginal methylation probabilities (bulk array data).

All information quantities are in bits (base-2 logs) and are computed in float64 on the exact
binary-entropy convention 0 log 0 = 0 (``itoa.core.metrics``). Beta values are treated as
estimates of marginal probabilities P(M_j = 1) of a binary molecular state; nothing here
binarizes beta values or fabricates joint molecular patterns.

Notation
  h(p)            binary entropy
  p_cj(a)         E[beta_icj | C = c, A = a], cell-type mean at age a (estimated by a linear model)
  I_j(a)          h(pbar_j) - [h(p_1j) + h(p_2j)] / 2, pbar_j = (p_1j + p_2j) / 2   (equal priors)
                  = equal-weight Jensen-Shannon divergence of Bernoulli(p_1j), Bernoulli(p_2j); 0 <= I_j <= 1
  I_id(a)         mean_j I_j(a)  (bits per CpG; a panel average, not total genomic information)
  D_ic            mean_j (beta_icj - q_cj)^2 ;  E_i[(beta - q)^2] = (E beta - q)^2 + Var_i(beta)  (ddof 0)
  CE(q, p)        -q log2 p - (1-q) log2 (1-p) = H(q) + KL(q || p)
  I(M; S)         h(mean_i beta_ij) - mean_i h(beta_ij): information about the sampled donor (within type/age)
  N_i             mean_j r_ij^2, r = leave-one-out residual of beta around a per-CpG age model
                  (between-donor residual dispersion; not cell-to-cell or intracellular noise)
  L_N             10 log10(N / N_ref)
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from itoa.core.metrics import bce, entropy, forward_kl, probability, reverse_kl

LN2 = np.log(2.0)


# --------------------------------------------------------------------------- identity information
def identity_mi(p1: ArrayLike, p2: ArrayLike) -> NDArray[np.float64]:
    """Per-site I(C; M_j) in bits for two identities with equal priors (= Bernoulli JSD)."""
    p1, p2 = probability(p1), probability(p2)
    if p1.shape != p2.shape:
        raise ValueError("p1 and p2 must have the same shape")
    return entropy((p1 + p2) / 2) - (entropy(p1) + entropy(p2)) / 2


def weighted_identity_mi(p: ArrayLike, weights: ArrayLike) -> NDArray[np.float64]:
    """Per-site I(C; M_j) for lineage priors ``weights``; p is (lineages, ...)."""
    p = probability(p); w = np.asarray(weights, dtype=np.float64)
    if w.shape != (p.shape[0],) or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must be a probability vector over lineages")
    return entropy(np.tensordot(w, p, axes=1)) - np.tensordot(w, entropy(p), axes=1)


def retention(i_age: ArrayLike, i_ref: float, min_ref: float = 1e-3) -> NDArray[np.float64]:
    """R(a) = I(a) / I(a_ref); NaN when the reference information is below ``min_ref`` bits (unstable ratio)."""
    i_age = np.asarray(i_age, dtype=np.float64)
    if not np.isfinite(i_ref) or i_ref < min_ref:
        return np.full_like(i_age, np.nan)
    return i_age / i_ref


# --------------------------------------------------------------------------- age models
def age_design(age: ArrayLike, center: float, degree: int = 1, covariates: ArrayLike | None = None,
               scale: float = 10.0) -> NDArray[np.float64]:
    """Design [1, x, x^2.., Z - mean(Z)] with x = (age - center) / scale (decades by default).

    Covariates are column-centred, so a prediction with Z = mean(Z) is the covariate-standardized
    conditional mean (for a linear model it equals the average prediction over the sample's Z).
    """
    x = (np.asarray(age, dtype=np.float64) - center) / scale
    cols = [np.ones_like(x)] + [x ** d for d in range(1, degree + 1)]
    if covariates is not None:
        Z = np.asarray(covariates, dtype=np.float64)
        Z = Z.reshape(len(x), -1)
        cols += list((Z - Z.mean(axis=0)).T)
    return np.column_stack(cols)


def ols(X: ArrayLike, Y: ArrayLike, weights: ArrayLike | None = None) -> NDArray[np.float64]:
    """Least-squares coefficients (k, sites) for every column of Y; optional non-negative row weights."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if weights is not None:
        w = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]
        X, Y = X * w, Y * w
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return coef


def predict_age(coef: ArrayLike, age_grid: ArrayLike, center: float, degree: int = 1, scale: float = 10.0
                ) -> NDArray[np.float64]:
    """Predicted means (grid, sites) at the given ages with centred covariates at their mean (0)."""
    coef = np.asarray(coef, dtype=np.float64)
    x = (np.asarray(age_grid, dtype=np.float64) - center) / scale
    G = np.column_stack([np.ones_like(x)] + [x ** d for d in range(1, degree + 1)])
    return G @ coef[: degree + 1]


def bounded(p: ArrayLike, lo: float = 0.0, hi: float = 1.0) -> tuple[NDArray[np.float64], int]:
    """Clip model predictions to the probability boundaries; returns the number of changed values."""
    p = np.asarray(p, dtype=np.float64)
    changed = int(np.sum((p < lo) | (p > hi)))
    return np.clip(p, lo, hi), changed


def loo_residuals(X: ArrayLike, Y: ArrayLike) -> NDArray[np.float64]:
    """Exact leave-one-out OLS residuals r_i / (1 - h_ii) for every column of Y (complete data)."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    Q, _ = np.linalg.qr(X)
    h = np.sum(Q ** 2, axis=1)
    if np.any(h >= 1 - 1e-12):
        raise ValueError("leverage of 1: leave-one-out residual undefined")
    R = Y - Q @ (Q.T @ Y)
    return R / (1 - h)[:, None]


def residual_power(resid: ArrayLike) -> NDArray[np.float64]:
    """N_i = mean over sites of squared residuals (rows are donors)."""
    r = np.asarray(resid, dtype=np.float64)
    return np.mean(r ** 2, axis=1)


def db(power: ArrayLike, reference: float) -> NDArray[np.float64]:
    """10 log10(power / reference) for positive powers (raises otherwise; no silent floors)."""
    p = np.asarray(power, dtype=np.float64)
    if not np.isfinite(reference) or reference <= 0 or np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("decibel ratio requires positive finite powers")
    return 10 * np.log10(p / reference)


def fitted_type_means(beta: ArrayLike, age: ArrayLike, grid: ArrayLike, center: float, degree: int = 1,
                      covariates: ArrayLike | None = None, weights: ArrayLike | None = None
                      ) -> tuple[NDArray[np.float64], int]:
    """Per-site age-conditional means of one cell type on ``grid`` (grid x sites), bounded to [0, 1].

    beta is donors x sites. OLS per site on [1, age polynomial, centred covariates]; returns the
    covariate-standardized prediction and the number of predictions clipped to the boundaries.
    """
    X = age_design(age, center, degree, covariates)
    coef = ols(X, probability(beta), weights)
    return bounded(predict_age(coef, grid, center, degree))


def fitted_identity_mi(beta1: ArrayLike, age1: ArrayLike, beta2: ArrayLike, age2: ArrayLike, grid: ArrayLike,
                       center: float, degree: int = 1, cov1=None, cov2=None, w1=None, w2=None) -> dict:
    """I_id(a) on ``grid`` from per-type fitted means; per-site values are (grid, sites)."""
    p1, c1 = fitted_type_means(beta1, age1, grid, center, degree, cov1, w1)
    p2, c2 = fitted_type_means(beta2, age2, grid, center, degree, cov2, w2)
    per_site = identity_mi(p1, p2)
    return dict(curve=per_site.mean(axis=1), per_site=per_site, p1=p1, p2=p2, clipped=c1 + c2)


def band_identity_mi(beta1: ArrayLike, beta2: ArrayLike) -> NDArray[np.float64]:
    """Per-site plug-in I from cell-type means of donors in one stratum (equal priors)."""
    return identity_mi(probability(beta1).mean(axis=0), probability(beta2).mean(axis=0))


# --------------------------------------------------------------------------- reference mismatch
def mismatch(beta: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Per-donor D_i = mean_j (beta_ij - q_j)^2; beta is donors x sites."""
    b = probability(beta); q = probability(q)
    return np.mean((b - q) ** 2, axis=1)


def mismatch_decomposition(beta: ArrayLike, q: ArrayLike) -> dict[str, NDArray[np.float64]]:
    """Per-site exact identity E_i[(beta - q)^2] = (E_i beta - q)^2 + Var_i(beta) (equal donor weights, ddof 0)."""
    b = probability(beta); q = probability(q)
    total = np.mean((b - q) ** 2, axis=0)
    mu = b.mean(axis=0)
    bias2 = (mu - q) ** 2
    var = b.var(axis=0, ddof=0)
    return dict(total=total, systematic=bias2, dispersion=var, max_abs_identity_error=float(np.max(np.abs(total - bias2 - var))))


# --------------------------------------------------------------------------- entropy and cross-entropy
def donor_entropy(beta: ArrayLike) -> NDArray[np.float64]:
    """H_i = mean_j h(beta_ij) (marginal methylation entropy per donor, bits/CpG)."""
    return entropy(beta).mean(axis=1)


def sample_information(beta: ArrayLike) -> dict[str, float]:
    """I(M; S | stratum) = H(M) - H(M | S) for equally weighted sampled donors (bits/CpG, panel mean)."""
    b = probability(beta)
    pooled = entropy(b.mean(axis=0))
    within = entropy(b).mean(axis=0)
    return dict(pooled_entropy=float(pooled.mean()), within_donor_entropy=float(within.mean()),
                sample_information=float((pooled - within).mean()))


def clip(p: ArrayLike, eps: float) -> tuple[NDArray[np.float64], int]:
    if not 0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    p = probability(p)
    n = int(np.sum((p < eps) | (p > 1 - eps)))
    return np.clip(p, eps, 1 - eps), n


def cross_entropy_terms(q: ArrayLike, beta: ArrayLike, eps: float | None = None) -> dict:
    """Forward-direction CE(q, beta) per donor with H(q) + KL(q || beta); reverse KL(beta || q) alongside.

    q is the reference (sites); beta is donors x sites. With eps, beta is clipped for the forward
    direction and q for the reverse direction (counts returned). Without eps, exact values are
    returned and may be infinite at incompatible boundaries.
    """
    q = probability(q); b = probability(beta)
    nb = nq = 0
    if eps is not None:
        b, nb = clip(b, eps)
        qr, nq = clip(q, eps)
    else:
        qr = q
    ce = bce(np.broadcast_to(q, b.shape), b)
    hq = entropy(q)
    kl_f = forward_kl(np.broadcast_to(q, b.shape), b)
    kl_r = reverse_kl(b, np.broadcast_to(qr, b.shape))
    return dict(ce=ce.mean(axis=1), reference_entropy=float(hq.mean()), kl_forward=kl_f.mean(axis=1),
                kl_reverse=kl_r.mean(axis=1), clipped_beta=nb, clipped_reference=nq,
                max_abs_identity_error=float(np.max(np.abs(ce.mean(axis=1) - hq.mean() - kl_f.mean(axis=1)))))


def binary_reference_ce(beta: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """For binary ideal states y: per-donor mean error e = |beta - y| and CE = mean -log2(1 - e)."""
    b = probability(beta); y = np.asarray(y, dtype=np.float64)
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("binary reference must be 0/1")
    e = np.abs(b - y)
    with np.errstate(divide="ignore"):
        ce = -np.log1p(-e) / LN2
    return e.mean(axis=1), ce.mean(axis=1)


# --------------------------------------------------------------------------- decoding bound
def decoder_information_bound(log2_q_true: ArrayLike, labels: ArrayLike, n_classes: int = 2) -> float:
    """Class-balanced lower bound I(C; X) >= H(C) + E[log2 q(C | X)] for equal class priors.

    ``log2_q_true`` holds held-out log2 probabilities of each sample's true class. With equal priors
    H(C) = log2(n_classes) and the expectation is the class-balanced mean.
    """
    v = np.asarray(log2_q_true, dtype=np.float64); y = np.asarray(labels)
    means = [v[y == c].mean() for c in range(n_classes)]
    return float(np.log2(n_classes) + np.mean(means))
