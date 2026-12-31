import numpy as np
import pytest

from itoa.core.metrics import bce
from itoa.statistics import panel_contrast as pc


def test_bootstrap_counts_reproduce_integer_draws():
    n, B, seed = 37, 25, 11
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, n, n) for _ in range(B)]
    W = pc.bootstrap_counts(n, B, seed)
    assert W.shape == (B, n) and np.all(W.sum(axis=1) == n)
    for b in range(B):
        assert np.array_equal(W[b], np.bincount(draws[b], minlength=n))


def test_replicate_coefficients_equal_ols_on_resampled_rows():
    rng = np.random.default_rng(0)
    n, s = 60, 9
    age = rng.uniform(45, 80, n); sex = (rng.random(n) < 0.5).astype(float)
    X = np.column_stack([np.ones(n), (age - 50) / 10, sex])
    Y = rng.random((n, s))
    W = pc.bootstrap_counts(n, 6, 3)
    coef = pc.replicate_coefficients(X, Y, W)
    r2 = np.random.default_rng(3)
    for b in range(6):
        i = r2.integers(0, n, n)
        ref = np.linalg.lstsq(X[i], Y[i], rcond=None)[0]
        assert np.allclose(coef[b], ref, atol=1e-10)


def test_hc3_columns_match_scalar_formula():
    rng = np.random.default_rng(1)
    n = 50
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.random(n)])
    Y = rng.normal(size=(n, 4))
    b, se = pc.hc3_columns(X, Y, 1)
    for j in range(4):
        XtXi = np.linalg.inv(X.T @ X); beta = XtXi @ X.T @ Y[:, j]; e = Y[:, j] - X @ beta
        h = np.einsum("ij,jk,ik->i", X, XtXi, X)
        cov = XtXi @ ((X * (e / (1 - h))[:, None] ** 2).T @ X) @ XtXi
        assert np.isclose(b[j], beta[1]) and np.isclose(se[j], np.sqrt(cov[1, 1]))


def test_knn_match_respects_strata_caliper_and_no_reuse():
    rng = np.random.default_rng(2)
    pool = rng.random((500, 2)); ps = rng.integers(0, 2, 500)
    treated = rng.random((10, 2)); ts = rng.integers(0, 2, 10)
    cal = np.array([0.2, 0.2])
    m = pc.knn_match(treated, pool, ts, ps, 5, cal, np.random.default_rng(4))
    used = m[m >= 0]
    assert len(used) == len(np.unique(used))
    for i in range(10):
        for j in m[i][m[i] >= 0]:
            assert ps[j] == ts[i]
            assert np.all(np.abs(pool[j] - treated[i]) <= cal + 1e-12)


def test_knn_match_returns_minus_one_when_no_candidate():
    pool = np.array([[0.0], [0.05]]); treated = np.array([[0.9]])
    m = pc.knn_match(treated, pool, [0], [0, 0], 2, [0.1], np.random.default_rng(0))
    assert np.all(m == -1)


def test_knn_match_takes_nearest_first():
    pool = np.array([[0.50], [0.52], [0.60], [0.10]]); treated = np.array([[0.51]])
    m = pc.knn_match(treated, pool, [0], [0, 0, 0, 0], 2, [0.2], np.random.default_rng(0))
    assert set(m[0]) == {0, 1}


def test_lineage_margin_identity_and_sign():
    rng = np.random.default_rng(5)
    b = rng.uniform(0.01, 0.99, (4, 30)); qs = rng.random(30); qo = rng.random(30)
    s = pc.lineage_margin_bits(b, qs, qo)
    direct = (bce(np.broadcast_to(qo, b.shape), b) - bce(np.broadcast_to(qs, b.shape), b)).mean(axis=1)
    assert np.allclose(s, direct)
    # a profile equal to its own reference is closer to it than to the other reference
    qs2 = np.full(10, 0.1); qo2 = np.full(10, 0.9)
    assert pc.lineage_margin_bits(np.full((1, 10), 0.1), qs2, qo2)[0] > 0
    with pytest.raises(ValueError):
        pc.lineage_margin_bits(np.zeros((1, 3)), np.ones(3) * .5, np.ones(3) * .5)


def test_balance_table_zero_for_identical_sets():
    x = np.random.default_rng(6).random((40, 2))
    rows = pc.balance_table(x, x, ["a", "b"])
    assert all(abs(r["smd"]) < 1e-12 and abs(r["ks"]) < 1e-12 for r in rows)


def test_replicate_coefficients_pseudo_handles_absent_indicator():
    rng = np.random.default_rng(7)
    n = 40
    rare = np.zeros(n); rare[0] = 1.0                         # indicator present in one row only
    X = np.column_stack([np.ones(n), rng.normal(size=n), rare])
    Y = rng.normal(size=(n, 3))
    W = np.ones((1, n)); W[0, 0] = 0                          # resample without the indicator row
    coef = pc.replicate_coefficients(X, Y, W, pseudo=True)
    ref = np.linalg.lstsq(X[1:, :2], Y[1:], rcond=None)[0]
    assert np.allclose(coef[0, 1], ref[1])
