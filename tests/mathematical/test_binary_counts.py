import math

import numpy as np
import pytest

from itoa.core import molecular
from itoa.statistics import binary_counts as bc


def test_classify_uses_mesa_thresholds_and_depth():
    k = np.array([0, 1, 1, 19, 20, 10, 0])
    n = np.array([20, 20, 10, 20, 20, 20, 5])
    np.testing.assert_array_equal(bc.classify(k, n, threshold=0.05, min_depth=10), [0, 0, -1, 1, 1, -1, -1])
    with pytest.raises(ValueError):
        bc.classify([3], [2], threshold=0.05, min_depth=1)


def test_holdout_and_downsample_conserve_reads():
    rng = np.random.default_rng(0)
    k = rng.integers(0, 31, 5000)
    n = np.full(5000, 30)
    kb, ka, na = bc.holdout(k, n, 10, rng)
    assert np.all(kb + ka == k) and np.all(na == 20) and np.all((kb >= 0) & (kb <= 10)) and np.all(ka <= na)
    ks = bc.downsample(k, n, 10, rng)
    assert abs(ks.mean() - k.mean() / 3) < 0.1
    with pytest.raises(ValueError):
        bc.downsample([1], [5], 10, rng)


def test_plugin_sums_match_core_molecular_definitions():
    rng = np.random.default_rng(1)
    n = rng.integers(10, 40, 3000)
    y = rng.integers(0, 2, 3000)
    e_true = rng.beta(1, 25, 3000)
    k = np.where(y == 1, n - rng.binomial(n, e_true), rng.binomial(n, e_true))
    m = bc.binary_from_sums(bc.merge_sums([bc.binary_sums(k[:1000], n[:1000], y[:1000]),
                                           bc.binary_sums(k[1000:], n[1000:], y[1000:])]))
    ref = molecular(k / n, y.astype(float))
    for ours, theirs in [("MeanError", "mean_mismatch"), ("IdealDistortion", "ideal_distortion"),
                         ("WithinSiteVariance", "within_site_variance"),
                         ("AcrossCpGErrorVariance", "across_cpg_error_variance"), ("IdealEntropy", "ideal_entropy"),
                         ("IdealSDR_dB", "ideal_sdr_db")]:
        assert m[ours] == pytest.approx(float(ref[theirs]), rel=1e-10)
    assert m["MeanError"] == pytest.approx(m["IdealDistortion"] + m["WithinSiteVariance"])
    assert m["MeanError"] == pytest.approx(m["IdealDistortion_unbiased"] + m["WithinSiteVariance_unbiased"])
    if m["IdealBCE_divergent_fraction"] == 0:
        assert m["IdealBCE_exact"] == pytest.approx(float(ref["ideal_bce"]))


def test_unbiased_terms_remove_binomial_sampling_bias():
    rng = np.random.default_rng(2)
    e_true = rng.beta(1, 20, 400000)
    n = np.full(e_true.size, 10)
    r = rng.binomial(n, e_true)
    m = bc.binary_from_sums(bc.binary_sums(r, n, np.zeros(r.size, int)))
    truth_d = float(np.mean(e_true ** 2))
    assert m["IdealDistortion"] > 1.5 * truth_d                       # plug-in inflated by p(1-p)/n
    assert m["IdealDistortion_unbiased"] == pytest.approx(truth_d, rel=0.02)
    assert m["AcrossCpGErrorVariance_unbiased"] == pytest.approx(float(np.var(e_true)), rel=0.05)


def test_boundaries_and_histogram():
    s = bc.binary_sums(np.array([0, 10, 10]), np.array([10, 10, 10]), np.array([1, 1, 0]))
    m = bc.binary_from_sums(s)
    assert math.isinf(m["IdealBCE_exact"]) and m["IdealBCE_divergent_fraction"] == pytest.approx(2 / 3)
    assert math.isfinite(m["IdealBCE_jeffreys"])
    np.testing.assert_array_equal(bc.mismatch_histogram([0, 10, 10, 3], 10, [1, 1, 0, 0]),
                                  [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2])
    zero = bc.binary_from_sums(bc.binary_sums(np.array([0, 0]), np.array([10, 10]), np.array([0, 0])))
    assert zero["IdealSDR_dB"] == math.inf and zero["MeanError"] == 0
