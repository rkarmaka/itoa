import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from itoa.core.metrics import entropy, forward_kl
from itoa.preprocessing import intervals as iv
from itoa.statistics import category_aging as ca
from itoa.statistics import panel_contrast as pc


def test_debiased_mean_square_is_unbiased_and_abs_is_not():
    rng = np.random.default_rng(0)
    p = 200_000
    b = rng.normal(0, 0.002, p)           # true slopes
    se = np.full(p, 0.004)                # noise larger than the signal
    bh = b + rng.normal(0, 1, p) * se
    s2 = ca.debiased_mean_square(bh, se ** 2)
    assert s2 == pytest.approx(np.mean(b ** 2), rel=0.05)
    assert np.mean(np.abs(bh)) > 1.5 * np.mean(np.abs(b))     # raw |b| is noise-inflated
    assert ca.rms_from_mean_square(-1.0) == 0.0


def test_weights_normalized_and_validated():
    with pytest.raises(ValueError):
        ca.debiased_mean_square([1.0], [-1.0])
    assert ca.debiased_mean_square([1.0, 3.0], [0.0, 0.0], [2, 2]) == pytest.approx(5.0)


def test_kl_decomposition_matches_direct_definition():
    rng = np.random.default_rng(1)
    Yr = rng.uniform(0.05, 0.95, (7, 30)); Yo = rng.uniform(0.05, 0.95, (5, 30))
    W = np.zeros((30, 2)); W[:10, 0] = 0.1; W[5:, 1] = 1 / 25
    t = ca.kl_decomposition_terms(Yr, Yo, W)
    counts = np.vstack([np.ones(7), rng.integers(0, 3, 7)]); counts[1, 0] += 1
    Hm = ca.replicate_reference_entropy(Yr, W, counts)
    for k in range(2):
        kl = ca.kl_from_terms(Hm[:, k], t["A"][k], t["Gsum"][:, k], counts)
        for b in range(2):
            m = counts[b] @ Yr / counts[b].sum()
            direct = forward_kl(np.broadcast_to(m, Yo.shape), Yo) @ W[:, k]
            np.testing.assert_allclose(kl[b], direct, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(ca.kl_point(m, Yo, W[:, k]), direct, rtol=1e-10)


def test_replicate_slopes_varying_matches_weighted_lstsq():
    rng = np.random.default_rng(2)
    n = 40; X = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
    counts = pc.bootstrap_counts(n, 5, 3)
    Yb = rng.normal(size=(5, n))
    inv = pc.replicate_inverse(X, counts)
    got = ca.replicate_slopes_varying(X, Yb, counts, inv)
    for b in range(5):
        w = np.sqrt(counts[b])
        ref = np.linalg.lstsq(X * w[:, None], Yb[b] * w, rcond=None)[0][1]
        assert got[b] == pytest.approx(ref, rel=1e-9, abs=1e-12)


def test_jensen_gap_nonnegative_and_zero_for_identical_donors():
    rng = np.random.default_rng(3)
    b = rng.uniform(0.01, 0.99, (20, 50))
    assert np.all(ca.jensen_gap(b) >= -1e-12)
    same = np.tile(b[:1], (20, 1))
    np.testing.assert_allclose(ca.jensen_gap(same), 0.0, atol=1e-12)
    # identity: H(mean) = mean H + I
    np.testing.assert_allclose(entropy(b.mean(0)), entropy(b).mean(0) + ca.jensen_gap(b))


def test_multiplicity_matches_statsmodels():
    p = np.array([0.001, 0.02, 0.04, 0.3, np.nan, 0.008])
    ok = np.isfinite(p)
    np.testing.assert_allclose(ca.holm(p)[ok], multipletests(p[ok], method="holm")[1])
    np.testing.assert_allclose(ca.bh(p)[ok], multipletests(p[ok], method="fdr_bh")[1])
    assert np.isnan(ca.holm(p)[4])


def test_bootstrap_summary_basic_interval_corrects_shift():
    rng = np.random.default_rng(4)
    reps = 1.0 + rng.normal(0, 0.1, 4000)            # bootstrap distribution shifted +1 relative to the estimate 0
    s = ca.bootstrap_summary(0.0, reps)
    assert s["bias"] == pytest.approx(1.0, abs=0.02)
    assert s["basic_lo"] < -1.0 and s["basic_hi"] < -0.7    # pivot interval reflects the shift
    assert ca.minimum_detectable_difference(1.0) == pytest.approx(2.8016, abs=1e-3)


def test_intervals_merge_contains_window():
    s, e = iv.merge([10, 5, 30, 12], [20, 11, 40, 15])
    np.testing.assert_array_equal(s, [5, 30]); np.testing.assert_array_equal(e, [20, 40])
    merged = {"chr1": (s, e)}
    got = iv.contains(merged, ["chr1"] * 6 + ["chr2"], [4, 5, 19, 20, 30, 39, 10])
    np.testing.assert_array_equal(got, [False, True, True, False, True, True, False])
    pos = np.array([100, 150, 200, 1000])
    np.testing.assert_array_equal(iv.window_count(pos, [150, 600], 60), [2, 0])
    np.testing.assert_array_equal(iv.window_count(pos, [150], 60, exclude_self=False), [3])


def test_blocks_and_subsets():
    ids = ca.genomic_blocks(["chr1", "chr1", "chr2", "chr1"], [10, 999_999, 10, 1_000_001], 1_000_000)
    assert ids[0] == ids[1] and ids[0] != ids[2] and ids[0] != ids[3]
    m = ca.stratified_subset(np.array(["a"] * 10 + ["b"] * 7), 0.5, 1)
    assert m[:10].sum() == 5 and m[10:].sum() == 4
    bc = ca.block_count_matrix(50, 3, 0)
    assert bc.shape == (3, 50) and np.all(bc.sum(axis=1) == 50)
    assert ca.matching_k(150, [(200, 10), (2000, 4), (10**9, 1)]) == 10
    assert ca.matching_k(5000, [(200, 10), (2000, 4), (10**9, 1)]) == 1


def test_hc3_contrast_matches_hc3_columns_and_quadratic_change():
    rng = np.random.default_rng(5)
    n = 60; x = rng.uniform(-0.5, 3, n); X = np.column_stack([np.ones(n), x, rng.integers(0, 2, n)])
    Y = rng.normal(size=(n, 7))
    b1, s1 = pc.hc3_columns(X, Y, 1)
    b2, s2 = ca.hc3_contrast(X, Y, [0, 1, 0])
    np.testing.assert_allclose(b1, b2, rtol=1e-10); np.testing.assert_allclose(s1, s2, rtol=1e-8)
    Xq = np.column_stack([np.ones(n), x, x ** 2])
    est, _ = ca.hc3_contrast(Xq, Y, [0, 1, 2.5])           # (f(75) - f(50)) / 2.5 with x in decades from 50
    coef = np.linalg.lstsq(Xq, Y, rcond=None)[0]
    np.testing.assert_allclose(est, coef[1] + 2.5 * coef[2], rtol=1e-9)
    Xc = np.column_stack([np.ones(n), x, np.ones(n)])       # collinear: intercept not estimable, slope is
    with pytest.raises(ValueError):
        ca.hc3_contrast(Xc, Y, [1, 0, 0])
    np.testing.assert_allclose(ca.hc3_contrast(Xc, Y, [0, 1, 0])[0], b1 * 0 + np.linalg.lstsq(Xc, Y, rcond=None)[0][1])


def test_natural_spline_is_linear_beyond_boundary():
    x = np.linspace(-2, 3, 200); knots = [0, 0.5, 1, 1.5, 2]
    B = ca.natural_spline_basis(x, knots)
    assert B.shape == (200, 4)
    out = x > 2
    for j in range(B.shape[1]):
        second = np.diff(B[out, j], 2)
        np.testing.assert_allclose(second, 0, atol=1e-9)
