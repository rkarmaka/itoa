import numpy as np
import pytest

from itoa.core.metrics import entropy, forward_kl, reverse_kl
from itoa.statistics import framework as fw


def _moments(P, w=None):
    w = np.full(P.shape[0], 1 / P.shape[0]) if w is None else w / w.sum()
    return (w @ P, w @ P ** 2, w @ entropy(P), w @ np.log2(P), w @ np.log2(1 - P))


def test_quadratic_and_kl_identities_from_moments_match_direct():
    rng = np.random.default_rng(0)
    P = rng.beta(2, 5, (40, 300)); q = rng.beta(2, 5, 300)
    m1, m2, mh, l1, l0 = _moments(P)
    d = fw.decomposition_from_moments(m1, m2, mh, q, l1, l0)
    x = fw.direct_decomposition(P, q)
    for k in ("D", "B", "N", "I_exact", "KL_obs_ref", "KL_mu_ref", "KL_ref_obs", "KL_ref_mu"):
        assert np.allclose(d[k], x[k], atol=1e-12), k
    assert np.allclose(d["D"], d["B"] + d["N"], atol=1e-14)
    # observed-to-reference KL decomposition is exact; it uses the repository's reverse_kl direction
    assert np.allclose(d["KL_obs_ref"], d["KL_mu_ref"] + d["I_exact"], atol=1e-12)
    assert np.allclose(x["KL_obs_ref"], reverse_kl(P, np.broadcast_to(q, P.shape)).mean(0), atol=1e-12)
    # the reference-to-observed direction has a different, nonnegative gap that is not I(M;S)
    assert np.all(d["G_ref"] >= -1e-12)
    assert not np.allclose(d["G_ref"], d["I_exact"], rtol=0.05)
    assert np.allclose(x["KL_ref_obs"], forward_kl(np.broadcast_to(q, P.shape), P).mean(0), atol=1e-12)


def test_weighted_moments_keep_identities():
    rng = np.random.default_rng(1)
    P = rng.uniform(0.01, 0.99, (25, 50)); q = rng.uniform(0.01, 0.99, 50)
    w = rng.integers(0, 4, 25).astype(float); w[0] += 1
    m1, m2, mh, l1, l0 = _moments(P, w)
    d = fw.decomposition_from_moments(m1, m2, mh, q, l1, l0)
    rep = np.repeat(P, w.astype(int), axis=0)       # bootstrap multiplicities = repeated rows
    x = fw.direct_decomposition(rep, q)
    for k in ("D", "B", "N", "I_exact", "KL_obs_ref"):
        assert np.allclose(d[k], x[k], atol=1e-12), k


def test_binary_boundaries_and_support():
    P = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 1.0]]); q = np.array([0.2, 0.7, 0.5])
    x = fw.direct_decomposition(P, q)
    assert np.isfinite(x["KL_obs_ref"]).all()                        # q interior -> finite
    assert x["I_exact"][0] == 0 and x["I_exact"][1] == 0             # identical boundary donors carry no information
    assert x["I_exact"][2] == pytest.approx(1.0)                     # two donors at 0 and 1: one bit
    assert np.allclose(x["KL_obs_ref"], x["KL_mu_ref"] + x["I_exact"])
    with np.errstate(divide="ignore"):
        y = fw.direct_decomposition(P, np.array([0.0, 0.7, 0.5]))
    assert y["KL_obs_ref"][0] == 0                                    # p = q = 0 -> 0 * log(0/0) := 0
    r = fw.regularized_kl_identity(P, np.array([0.0, 1.0, 0.5]), eps=1e-6)
    assert r["residual"] < 1e-12


def test_second_order_approximation_accuracy_interior_vs_boundary():
    rng = np.random.default_rng(2)
    mid = np.clip(0.5 + rng.normal(0, 0.02, (500, 1)), 0, 1)
    edge = np.clip(0.02 + np.abs(rng.normal(0, 0.02, (500, 1))), 0, 1)
    for P, tol in ((mid, 0.01), (edge, None)):
        m1, m2, mh, *_ = _moments(P)
        d = fw.decomposition_from_moments(m1, m2, mh, np.array([0.5]))
        rel = abs(d["I_approx"][0] / d["I_exact"][0] - 1)
        if tol is not None:
            assert rel < tol
        else:
            assert rel > 0.05                                        # boundary skew breaks the expansion


def test_corrected_drift_unbiased():
    rng = np.random.default_rng(3)
    n, nr, sd, delta = 30, 20, 0.05, 0.01
    vals = []
    for _ in range(4000):
        p = 0.3 + delta + rng.normal(0, sd, n); r = 0.3 + rng.normal(0, sd, nr)
        vals.append(fw.corrected_drift(p.mean(), (p ** 2).mean(), n, r.mean(), (r ** 2).mean(), nr))
    assert np.mean(vals) == pytest.approx(delta ** 2, abs=2e-5)


def test_stratified_bootstrap_counts_preserve_group_sizes():
    g = np.array(["a"] * 5 + ["b"] * 3)
    c = fw.stratified_bootstrap_counts(g, 50, 7)
    assert (c[0] == 1).all()
    assert (c[:, :5].sum(1) == 5).all() and (c[:, 5:].sum(1) == 3).all()


def test_symmetric_fit_recovers_rate_and_rejects_negative():
    rng = np.random.default_rng(4)
    tau = rng.uniform(0, 4, 2000)
    p0 = np.array([0.9, 0.1, 0.7]); lam = np.array([0.05, 0.02, 0.0])
    Y = fw.predict_symmetric(tau, p0, lam) + rng.normal(0, 0.01, (2000, 3))
    grid = np.concatenate([[0], np.geomspace(1e-4, 2, 200)])
    f = fw.fit_symmetric(Y, tau, p0, grid)
    assert f["rate"][0] == pytest.approx(0.05, rel=0.1)
    assert f["rate"][1] == pytest.approx(0.02, rel=0.15)
    assert f["rate"][2] < 0.002
    g = fw.fit_symmetric(Y, tau, None, grid)
    assert g["start"][0] == pytest.approx(0.9, abs=0.005)
    # a CpG moving away from 1/2 is fitted at rate 0 (the model cannot represent it)
    Yaway = (0.7 + 0.02 * tau)[:, None] + rng.normal(0, 0.005, (2000, 1))
    assert fw.fit_symmetric(Yaway, tau, np.array([0.7]), grid)["rate"][0] == 0


def test_asymmetric_fit_recovers_equilibrium_and_closed_form_is_optimal():
    rng = np.random.default_rng(5)
    tau = rng.uniform(0, 6, 3000)
    p0 = np.array([0.2]); pinf = np.array([0.8]); k = np.array([0.3])
    Y = fw.predict_asymmetric(tau, p0, pinf, k) + rng.normal(0, 0.01, (3000, 1))
    grid = np.geomspace(1e-3, 5, 400)
    f = fw.fit_asymmetric(Y, tau, p0, grid)
    assert f["rate"][0] == pytest.approx(0.3, rel=0.05)
    assert f["equilibrium"][0] == pytest.approx(0.8, abs=0.02)
    # brute-force check of the closed-form coefficient at the chosen rate
    e = np.exp(-f["rate"][0] * tau)
    cs = np.linspace(0, 1, 2001)
    sse = [np.sum((Y[:, 0] - (c + (p0[0] - c) * e)) ** 2) for c in cs]
    assert f["sse"][0] <= min(sse) + 1e-9
    h = fw.fit_asymmetric(Y, tau, None, grid)
    assert h["start"][0] == pytest.approx(0.2, abs=0.01)


def test_total_correlation_independent_vs_coupled_and_null():
    rng = np.random.default_rng(6)
    coupled = np.repeat(rng.integers(0, 2, (400, 1)), 5, axis=1)     # all-or-none reads
    indep = rng.integers(0, 2, (400, 5))
    tc_c = fw.total_correlation(coupled); tc_i = fw.total_correlation(indep)
    assert tc_c["TC"] == pytest.approx(4 * tc_c["H_joint"], rel=1e-9)  # 5 copies of one bit: TC = 4 H
    assert tc_i["TC"] < 0.1
    assert tc_c["TC"] >= 0 and tc_i["TC"] >= 0
    null = fw.independent_site_null(coupled, 50, 1)
    assert null.max() < 0.2 < tc_c["TC"]
    # plug-in TC of independent reads is biased upward at small n (finite-sample bias)
    small = [fw.total_correlation(rng.integers(0, 2, (32, 5)))["TC"] for _ in range(200)]
    assert np.mean(small) > 0.2
    mm = [fw.total_correlation(rng.integers(0, 2, (32, 5)), "miller_madow")["TC"] for _ in range(200)]
    assert abs(np.mean(mm)) < np.mean(small)
    assert fw.pattern_counts(np.array([[1, 0, 1]]))[5] == 1
