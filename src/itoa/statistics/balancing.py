"""Covariate balancing weights and weighted reference-relative decompositions (ITOA final robustness analysis).

Definitions only (no I/O); every reduction is float64.

Entropy balancing (Hainmueller 2012)
------------------------------------
For donors i with constraint functions c_i = c(x_i) in R^k, base weights b_i >= 0 (1 for an observed sample, bootstrap
multiplicities for a replicate) and a target vector t, the weights

    w_i = b_i exp(lambda' c_i) / sum_j b_j exp(lambda' c_j),     sum_i w_i c_i = t,

minimize KL(w || b / sum b) among all weights that balance c exactly. lambda minimizes the convex dual
f(lambda) = log sum_i b_i exp(lambda' (c_i - t)); its gradient is the weighted imbalance sum_i w_i (c_i - t) and its
Hessian the weighted covariance of c. Exact balance exists iff t lies in the relative interior of the convex hull of
{c_i : b_i > 0}. Otherwise lambda diverges, and the fit is reported as failed. It is never silently relaxed.

Weighted decomposition
----------------------
With normalized weights w for an evaluation group and w_ref for the reference group, q_w = sum w_ref p_ref and
mu_w = sum w p. The per-CpG quantities of ``itoa.statistics.framework.decomposition_from_moments`` hold unchanged with
weighted moments (exact for any weights):

    D_w = sum w (p - q_w)^2 = (mu_w - q_w)^2 + sum w (p - mu_w)^2 = B_w + N_w
    sum w KL(P_i || Q_w) = KL(Pbar_w || Q_w) + I_w(M;S),   I_w(M;S) = H(mu_w) - sum w H(p_i)
    H(mu_w) = sum w H(p_i) + I_w(M;S)

Finite-sample correction under fixed weights (sensitivity analysis only)
------------------------------------------------------------------------
Let omega_k be the normalized weight of draw k (a donor drawn c_i times contributes c_i draws of weight w_i / c_i) and
W2 = sum_k omega_k^2 (Kish effective size n_eff = 1 / W2). If the weights are fixed (functions of covariates only) and
the donors of a group are exchangeable (independent, E p = mu, Var p = sigma^2), then

    E[N_w] = sigma^2 (1 - W2)          =>  s2_w = N_w / (1 - W2)             is unbiased for sigma^2,
    Var(mu_w) = sigma^2 W2             =>  B_cw = B_w - s2_w W2 - s2_ref W2_ref  is unbiased for (mu - q)^2.

With equal weights 1/n these reduce exactly to s^2 = n N / (n - 1) and B_c = B - s^2/n - s_ref^2/n_ref (also for
bootstrap replicates, where W2 = sum_i c_i / n^2 = 1/n). If instead the donor means m_i depend on covariates (fixed
covariates, common noise variance), s2_w also absorbs the covariate-driven dispersion V_x = sum w (m_i - m_w)^2:
E[s2_w] = sigma^2 + V_x / (1 - W2), and B_cw is biased by -[W2 V_x / (1 - W2) + W2_ref V_x,ref / (1 - W2_ref)] (an
over-correction of the same order, 1/n_eff, as the small-sample bias being removed). The corrected components are
therefore a sensitivity analysis, not the primary estimate. ``tests/test_balancing.py`` checks both cases by simulation.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp, xlogy

LN2 = np.log(2.0)


# --------------------------------------------------------------------------- entropy balancing
def entropy_balance(C: ArrayLike, target: ArrayLike, base: ArrayLike | None = None, scale: ArrayLike | None = None,
                    tol: float = 1e-9, max_iter: int = 200, max_lambda: float = 1e4) -> dict:
    """Entropy-balancing weights for constraint matrix C (n, k), target (k,), base weights (n,) >= 0.

    Constraints are compared on the scale ``scale`` (k,) (default: unweighted SD of the columns, 1 where constant).
    Convergence means max_k |sum_i w_i (C_ik - t_k)| / scale_k <= tol. Returns dict(weights (n,) summing to 1 with zeros
    where base == 0, converged, n_iter, max_std_imbalance, lambda, reason).
    """
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError("C must be (n, k)")
    n, k = C.shape
    t = np.asarray(target, dtype=np.float64).reshape(k)
    b = np.ones(n) if base is None else np.asarray(base, dtype=np.float64)
    if b.shape != (n,) or np.any(b < 0) or not np.isfinite(b).all() or b.sum() <= 0:
        raise ValueError("base weights must be finite, >= 0 and not all zero")
    if scale is None:
        s = C.std(axis=0)
        scale = np.where(s > 0, s, 1.0)
    sc = np.asarray(scale, dtype=np.float64).reshape(k)
    keep = b > 0
    Z = (C[keep] - t) / sc                          # standardized constraints, centred at the target
    lb = np.log(b[keep])
    lam = np.zeros(k)
    reason = "max_iter"

    def evaluate(lam_):
        eta = lb + Z @ lam_
        f = logsumexp(eta)
        w_ = np.exp(eta - f)
        return f, w_

    f, w = evaluate(lam)
    it = 0
    for it in range(1, max_iter + 1):
        g = w @ Z
        if np.max(np.abs(g)) <= tol:
            reason = "converged"
            break
        Hm = (Z * w[:, None]).T @ Z - np.outer(g, g)
        try:
            step = np.linalg.solve(Hm + 1e-12 * np.eye(k), g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(Hm, g, rcond=None)[0]
        a = 1.0
        while True:                                  # backtracking (Armijo) on the convex dual
            f_new, w_new = evaluate(lam - a * step)
            if f_new <= f - 1e-4 * a * (g @ step) or a < 1e-10:
                break
            a *= 0.5
        lam = lam - a * step
        f, w = f_new, w_new
        if not np.isfinite(lam).all() or np.max(np.abs(lam)) > max_lambda:
            reason = "diverged (target outside the convex hull of the constraints)"
            break
    g = w @ Z
    imb = float(np.max(np.abs(g))) if k else 0.0
    conv = bool(imb <= tol and np.isfinite(w).all())
    if conv:
        reason = "converged"
    out = np.zeros(n)
    out[keep] = w
    return dict(weights=out, converged=conv, n_iter=it, max_std_imbalance=imb, lam=lam, reason=reason)


def kish_ess(w: ArrayLike) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2 of donor-level weights."""
    w = np.asarray(w, dtype=np.float64)
    return float(w.sum() ** 2 / np.sum(w * w))


def draw_level_w2(w: ArrayLike, counts: ArrayLike | None = None) -> NDArray[np.float64]:
    """W2 = sum over draws of the squared normalized draw weight; w (..., n) donor-level weights summing to 1, counts
    (..., n) multiplicities (None = every donor drawn once). A donor drawn c times carries c draws of weight w / c."""
    w = np.asarray(w, dtype=np.float64)
    if counts is None:
        return np.sum(w * w, axis=-1)
    c = np.asarray(counts, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(c > 0, w * w / np.where(c > 0, c, 1.0), 0.0)
    return np.sum(r, axis=-1)


def corrected_components(N: ArrayLike, B: ArrayLike, W2: ArrayLike, N_ref: ArrayLike, W2_ref: ArrayLike) -> dict:
    """s2_w = N_w / (1 - W2) and B_cw = B_w - s2_w W2 - s2_ref W2_ref (fixed-weight exchangeable model; see module).
    N_ref is the weighted reference dispersion sum w_ref (p_ref - q_w)^2."""
    N, B, W2, N_ref, W2_ref = (np.asarray(a, dtype=np.float64) for a in (N, B, W2, N_ref, W2_ref))
    s2 = N / (1.0 - W2)
    s2r = N_ref / (1.0 - W2_ref)
    return dict(s2=s2, Bc=B - s2 * W2 - s2r * W2_ref)


# --------------------------------------------------------------------------- balance diagnostics
def weighted_mean_var(x: ArrayLike, w: ArrayLike) -> tuple[float, float]:
    """Weighted mean and population-divisor variance of x under normalized weights w."""
    x = np.asarray(x, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    m = float(w @ x)
    return m, float(w @ (x - m) ** 2)


def standardized_difference(m1: float, m0: float, sd_ref: float) -> float:
    """(m1 - m0) / sd_ref; sd_ref is a fixed reference SD (here the target-population SD)."""
    return float((m1 - m0) / sd_ref) if sd_ref > 0 else np.nan


# --------------------------------------------------------------------------- independent direct implementation
def _h(p):
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / LN2


def weighted_direct_decomposition(P: ArrayLike, w: ArrayLike, P_ref: ArrayLike, w_ref: ArrayLike) -> dict[str, NDArray]:
    """Per-CpG weighted quantities computed term by term from donor fractions (verification only).

    P (n, m) evaluation donors x CpGs, w (n,) weights; P_ref (n_ref, m), w_ref (n_ref,). Weights are normalized here.
    Every term is computed from its definition (no moment shortcut): D_w, B_w, N_w, E_w KL(P_i||Q_w), KL(Pbar_w||Q_w),
    I_w(M;S) = H(mu_w) - E_w H(p_i), H(mu_w), E_w H(p_i), q_w, mu_w.
    """
    P = np.asarray(P, dtype=np.float64); Pr = np.asarray(P_ref, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()
    wr = np.asarray(w_ref, dtype=np.float64); wr = wr / wr.sum()
    if np.any((P < 0) | (P > 1)) or np.any((Pr < 0) | (Pr > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    q = np.einsum("i,ij->j", wr, Pr)
    mu = np.einsum("i,ij->j", w, P)
    D = np.einsum("i,ij->j", w, (P - q) ** 2)
    N = np.einsum("i,ij->j", w, (P - mu) ** 2)
    B = (mu - q) ** 2
    kl_i = (xlogy(P, P) - xlogy(P, q) + xlogy(1 - P, 1 - P) - xlogy(1 - P, 1 - q)) / LN2
    kl_mu = (xlogy(mu, mu) - xlogy(mu, q) + xlogy(1 - mu, 1 - mu) - xlogy(1 - mu, 1 - q)) / LN2
    Hw = np.einsum("i,ij->j", w, _h(P))
    Hmu = _h(mu)
    return dict(q=q, mu=mu, D=D, B=B, N=N, KL_obs_ref=np.einsum("i,ij->j", w, kl_i), KL_mu_ref=kl_mu,
                H_mu=Hmu, H_within=Hw, I_exact=Hmu - Hw)


# --------------------------------------------------------------------------- probability-preserving regression adjustment
def logit(p: ArrayLike, eps: float) -> NDArray[np.float64]:
    """Natural-log logit after clipping to [eps, 1 - eps] (boundary convention documented by the caller)."""
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def expit(x: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def covariate_standardizer(G: ArrayLike, Z: ArrayLike, z_star: ArrayLike) -> dict:
    """Linear map for logit-scale covariate standardization.

    Model per CpG: L_i = G_i' alpha + Z_i' theta + e_i (G group indicators, Z covariates). With (alpha, theta) by least
    squares, the standardized value is L_i - (Z_i - z_star)' theta_hat = G_i' alpha_hat + z_star' theta_hat + e_i: group
    effects and donor residuals are kept; covariates are set to the common value z_star. Returns dict(A) with
    A (n, n) such that L_std = A @ L, plus the leverage of the covariate part after partialling out groups (h_Z)."""
    G = np.asarray(G, dtype=np.float64); Z = np.asarray(Z, dtype=np.float64); zs = np.asarray(z_star, dtype=np.float64)
    X = np.column_stack([G, Z])
    pinv = np.linalg.pinv(X)                                    # (p, n): coefficients = pinv @ L
    Tz = pinv[G.shape[1]:]                                      # rows giving theta_hat
    A = np.eye(X.shape[0]) - (Z - zs) @ Tz
    # leverage of Z after partialling out G (expected share of a donor's noise removed under no covariate effect)
    Hg = G @ np.linalg.pinv(G)
    Zr = Z - Hg @ Z
    Hz = Zr @ np.linalg.pinv(Zr)
    return dict(A=A, h_Z=np.diag(Hz).copy(), rank=int(np.linalg.matrix_rank(X)), p=X.shape[1])
