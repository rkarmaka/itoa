import numpy as np
import pytest

from itoa.statistics.count_framework import equal_depth, quadratic, information, size_matched_information, read_variance


def _counts(rng, p_true, n, animals):
    """Binomial reads around animal-specific fractions."""
    n_arr = np.full((animals, p_true.size), n)
    return rng.binomial(n_arr, np.broadcast_to(p_true, n_arr.shape)), n_arr


def test_equal_depth_bounds_and_determinism():
    k = np.array([[5, 0, 12], [3, 7, 20]]); n = np.array([[10, 8, 20], [12, 9, 30]])
    depth = n.min(0)
    a, b = equal_depth(k, n, depth, seed=1), equal_depth(k, n, depth, seed=1)
    np.testing.assert_array_equal(a, b)
    assert np.all(a <= np.minimum(k, depth)) and np.all(a >= 0)
    np.testing.assert_array_equal(equal_depth(k, n, n.min(0) * 0 + np.array([10, 8, 20]), 3)[0], k[0])  # full depth
    with pytest.raises(ValueError):
        equal_depth(k, n, n.max(0) + 1, seed=1)


def test_equal_depth_preserves_fraction_in_expectation():
    k = np.full((1, 20000), 30); n = np.full((1, 20000), 100)
    x = equal_depth(k, n, np.full(20000, 10), seed=7)
    assert x.mean() / 10 == pytest.approx(.3, abs=.01)


def test_quadratic_exact_identity_and_unbiased_corrections():
    rng = np.random.default_rng(0)
    m = 60000
    base = rng.beta(.6, .9, m)
    sigma = .04
    def animals(count):
        return np.clip(base + rng.normal(0, sigma, (count, m)), 0, 1)
    kg, ng = rng.binomial(60, animals(4)), np.full((4, m), 60)
    kr, nr = rng.binomial(80, animals(2)), np.full((2, m), 80)
    d = quadratic(kg, ng, kr, nr)
    np.testing.assert_allclose(d['D'], d['B'] + d['N'], atol=1e-15)
    assert abs(d['B_c'].mean()) < 3e-5                      # same population: corrected drift ~ 0
    true_var = np.clip(base[None] + rng.normal(0, sigma, (300, m)), 0, 1).var(0).mean()
    assert d['N_c'].mean() == pytest.approx(true_var, rel=.03)   # read noise removed from dispersion
    assert d['N'].mean() > 1.2 * d['N_c'].mean()               # raw dispersion is inflated by reads


def test_read_variance_rejects_single_reads():
    with pytest.raises(ValueError):
        read_variance([1], [1])


def test_information_identity_and_size_matching():
    rng = np.random.default_rng(3)
    p = rng.uniform(.05, .95, 5000)
    k, n = _counts(rng, p, 40, 4)
    q = np.clip(p + rng.normal(0, .02, p.size), .01, .99)
    d = information(k, n, q)
    assert np.abs(d['KL_residual']).max() < 1e-12
    np.testing.assert_allclose(d['H_pooled'], d['H_within'] + d['I'], atol=1e-12)
    s = size_matched_information(k, n, q, 3)
    assert s['n_subsets'] == 4
    manual = np.mean([information(k[list(i)], n[list(i)], q)['I'].mean() for i in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]])
    assert s['I'] == pytest.approx(manual, rel=1e-12)
    assert s['I_min'] <= s['I'] <= s['I_max']
    with pytest.raises(ValueError):
        information(k, n, np.where(np.arange(p.size) == 0, 0., q))
