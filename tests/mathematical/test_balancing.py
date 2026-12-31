"""Tests for itoa.statistics.balancing (entropy balancing, weighted decompositions, corrected estimators)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from itoa.statistics import balancing as bal
from itoa.statistics import framework as fw


def _design(rng, n):
    cat = rng.integers(0, 3, n)
    x = rng.gamma(2.0, 0.05, n)
    C = np.column_stack([(cat == 1), (cat == 2), x, x * x]).astype(float)
    return C, cat, x


def test_entropy_balance_exact_and_positive():
    rng = np.random.default_rng(1)
    C, _, _ = _design(rng, 300)
    pool = _design(np.random.default_rng(2), 2000)[0]
    t = pool.mean(0)
    r = bal.entropy_balance(C, t, tol=1e-11)
    w = r["weights"]
    assert r["converged"]
    assert np.all(w > 0) and abs(w.sum() - 1) < 1e-12
    assert np.max(np.abs(w @ C - t)) < 1e-9


def test_entropy_balance_matches_independent_solver():
    """Primal problem solved by SLSQP: min sum w log(w n) s.t. sum w = 1, C'w = t."""
    rng = np.random.default_rng(3)
    C, _, _ = _design(rng, 40)
    t = C.mean(0) + np.array([0.03, -0.02, 0.004, 0.0005])
    r = bal.entropy_balance(C, t, tol=1e-12)
    n = len(C)
    cons = [dict(type="eq", fun=lambda w: w.sum() - 1), dict(type="eq", fun=lambda w: C.T @ w - t)]
    res = minimize(lambda w: np.sum(w * np.log(np.maximum(w, 1e-300) * n)), np.full(n, 1 / n), constraints=cons,
                   bounds=[(1e-12, 1)] * n, method="SLSQP", options=dict(ftol=1e-15, maxiter=1000))
    assert res.success
    assert np.max(np.abs(res.x - r["weights"])) < 1e-6


def test_entropy_balance_uniform_when_target_is_sample_mean():
    rng = np.random.default_rng(4)
    C, _, _ = _design(rng, 120)
    r = bal.entropy_balance(C, C.mean(0))
    assert r["converged"] and np.allclose(r["weights"], 1 / 120, atol=1e-12)


def test_entropy_balance_infeasible_target_fails():
    rng = np.random.default_rng(5)
    C, _, _ = _design(rng, 100)
    t = C.mean(0); t[0] = 1.2                       # proportion above 1: outside the convex hull
    r = bal.entropy_balance(C, t, max_iter=100)
    assert not r["converged"]


def test_entropy_balance_base_multiplicities_equal_duplication():
    rng = np.random.default_rng(6)
    C, _, _ = _design(rng, 60)
    t = _design(np.random.default_rng(7), 1000)[0].mean(0)
    c = rng.integers(0, 3, 60).astype(float)
    r1 = bal.entropy_balance(C, t, base=c, scale=C.std(0), tol=1e-12)
    dup = np.repeat(np.arange(60), c.astype(int))
    r2 = bal.entropy_balance(C[dup], t, scale=C.std(0), tol=1e-12)
    agg = np.bincount(dup, weights=r2["weights"], minlength=60)
    assert np.allclose(r1["weights"], agg, atol=1e-10)
    assert np.all(r1["weights"][c == 0] == 0)
    # draw-level W2 equals the squared-weight sum over the duplicated rows
    assert abs(bal.draw_level_w2(r1["weights"], c) - np.sum(r2["weights"] ** 2)) < 1e-12


def test_weighted_identities_and_direct_agreement():
    rng = np.random.default_rng(8)
    P = rng.beta(2, 5, (50, 30)); Pr = rng.beta(2, 5, (20, 30))
    w = rng.dirichlet(np.ones(50)); wr = rng.dirichlet(np.ones(20))
    x = bal.weighted_direct_decomposition(P, w, Pr, wr)
    assert np.max(np.abs(x["D"] - x["B"] - x["N"])) < 1e-15
    assert np.max(np.abs(x["KL_obs_ref"] - x["KL_mu_ref"] - x["I_exact"])) < 1e-14
    assert np.max(np.abs(x["H_mu"] - x["H_within"] - x["I_exact"])) < 1e-15
    m = fw.decomposition_from_moments(w @ P, w @ P ** 2, w @ fw._h(P), wr @ Pr)
    for k in ("D", "B", "N", "KL_obs_ref", "KL_mu_ref", "I_exact", "H_mu", "H_within"):
        assert np.max(np.abs(m[k] - x[k])) < 1e-14, k
    # an explicit double loop for D and KL (no vectorization) as a second independent check
    q = x["q"]
    for j in (0, 7, 29):
        D = sum(w[i] * (P[i, j] - q[j]) ** 2 for i in range(50))
        K = sum(w[i] * (P[i, j] * np.log2(P[i, j] / q[j]) + (1 - P[i, j]) * np.log2((1 - P[i, j]) / (1 - q[j])))
                for i in range(50))
        assert abs(D - x["D"][j]) < 1e-15 and abs(K - x["KL_obs_ref"][j]) < 1e-14


def test_corrected_components_reduce_to_unweighted():
    rng = np.random.default_rng(9)
    P = rng.beta(3, 4, (40, 5)); Pr = rng.beta(3, 4, (25, 5))
    n, nr = 40, 25
    m1, m2 = P.mean(0), (P ** 2).mean(0); q, q2 = Pr.mean(0), (Pr ** 2).mean(0)
    N = m2 - m1 ** 2; Nr = q2 - q ** 2; B = (m1 - q) ** 2
    c = bal.corrected_components(N, B, 1 / n, Nr, 1 / nr)
    assert np.allclose(c["Bc"], fw.corrected_drift(m1, m2, n, q, q2, nr), atol=1e-16)
    assert np.allclose(c["s2"], P.var(0, ddof=1), atol=1e-16)
    # bootstrap replicate with multiplicities: W2 = 1/n exactly (the s01 convention)
    cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    assert abs(bal.draw_level_w2(cnt / n, cnt) - 1 / n) < 1e-15


@pytest.mark.parametrize("covariate_effect", [0.0, 0.08])
def test_corrected_drift_bias_by_simulation(covariate_effect):
    """Fixed non-uniform weights. Exchangeable donors (effect 0): B_cw unbiased; covariate-dependent means: small bias."""
    rng = np.random.default_rng(10)
    n, nr, reps = 80, 60, 40000
    x = rng.gamma(2.0, 0.5, n); xr = rng.gamma(2.0, 0.5, nr)
    w = np.exp(0.6 * x); w /= w.sum(); wr = np.exp(-0.4 * xr); wr /= wr.sum()
    mu0, q0, sd = 0.40, 0.38, 0.05
    m_i = mu0 + covariate_effect * (x - x.mean()); m_r = q0 + covariate_effect * (xr - xr.mean())
    true_b = (w @ m_i - wr @ m_r) ** 2
    P = m_i + sd * rng.standard_normal((reps, n)); Pr = m_r + sd * rng.standard_normal((reps, nr))
    mu = P @ w; q = Pr @ wr
    N = ((P - mu[:, None]) ** 2) @ w; Nr = ((Pr - q[:, None]) ** 2) @ wr
    B = (mu - q) ** 2
    c = bal.corrected_components(N, B, np.sum(w * w), Nr, np.sum(wr * wr))
    se = c["Bc"].std() / np.sqrt(reps)
    W2, W2r = np.sum(w * w), np.sum(wr * wr)
    Vx = w @ (m_i - w @ m_i) ** 2; Vxr = wr @ (m_r - wr @ m_r) ** 2
    predicted_bias = -(W2 * Vx / (1 - W2) + W2r * Vxr / (1 - W2r))     # 0 when donors are exchangeable
    assert abs(c["Bc"].mean() - true_b - predicted_bias) < 4 * se
    assert abs(c["s2"].mean() - (sd ** 2 + Vx / (1 - W2))) < 4 * c["s2"].std() / np.sqrt(reps)
    if covariate_effect == 0:
        assert abs(c["Bc"].mean() - true_b) < 4 * se


def test_covariate_standardizer_keeps_group_means_and_residuals():
    rng = np.random.default_rng(11)
    n = 90
    g = rng.integers(0, 3, n); G = np.eye(3)[g]
    Z = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n)])
    theta = np.array([0.5, -0.3]); alpha = np.array([0.1, 0.4, 0.9])
    L = (G @ alpha + Z @ theta)[:, None] + 0.2 * rng.normal(size=(n, 4))
    zs = Z.mean(0)
    s = bal.covariate_standardizer(G, Z, zs)
    Ls = s["A"] @ L
    X = np.column_stack([G, Z]); coef = np.linalg.lstsq(X, L, rcond=None)[0]
    resid = L - X @ coef
    expect = G @ coef[:3] + zs @ coef[3:] + resid
    assert np.max(np.abs(Ls - expect)) < 1e-12
    # adjusted values carry no linear covariate signal within groups
    Zr = Z - G @ np.linalg.lstsq(G, Z, rcond=None)[0]
    assert np.max(np.abs(Zr.T @ (Ls - G @ np.linalg.lstsq(G, Ls, rcond=None)[0]))) < 1e-10
    assert np.all((s["h_Z"] >= -1e-12) & (s["h_Z"] <= 1 + 1e-12))
    p = bal.expit(bal.logit(np.array([0.0, 0.3, 1.0]), 1e-6))
    assert np.all((p > 0) & (p < 1))
