import math

import numpy as np
import pytest
from scipy import stats

from itoa.statistics import copula as cop
from itoa.statistics import regional_information as ri


def test_gaussian_mi_landmarks():
    assert cop.gaussian_mi(0) == 0
    assert cop.gaussian_mi(0.5) == pytest.approx(-0.5 * math.log2(0.75))
    assert cop.gaussian_mi(-0.5) == cop.gaussian_mi(0.5)
    assert cop.gaussian_mi(1) == math.inf
    with pytest.raises(ValueError):
        cop.gaussian_mi(1.2)


def test_normal_scores_handle_ties_exactly():
    x = np.array([0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    z = cop.normal_scores(x)
    assert z[0] == z[1] and z[3] == z[4] == z[5]
    assert z.sum() == pytest.approx(0, abs=1e-12)
    # top tied block occupies (1/2, 1]: conditional mean = phi(0) / 0.5
    assert z[3] == pytest.approx(stats.norm.pdf(0) / 0.5)
    assert np.all(np.diff(z[np.argsort(x)]) >= 0)
    # without ties scores are monotone and close to classical van der Waerden scores
    rng = np.random.default_rng(0)
    u = rng.uniform(size=2000)
    zu = cop.normal_scores(u)
    vdw = stats.norm.ppf((stats.rankdata(u) - 0.5) / u.size)
    assert np.corrcoef(zu, vdw)[0, 1] > 0.999


def test_gcmi_recovers_gaussian_mi_and_is_marginal_invariant():
    rng = np.random.default_rng(1)
    rho = 0.6
    u = rng.standard_normal(200000)
    v = rho * u + math.sqrt(1 - rho ** 2) * rng.standard_normal(u.size)
    g = cop.gcmi(u, v)
    assert g["gcmi"] == pytest.approx(cop.gaussian_mi(rho), rel=0.02)
    g2 = cop.gcmi(np.exp(u), v ** 3)           # monotone transforms leave the copula unchanged
    assert g2["gcmi"] == pytest.approx(g["gcmi"], rel=1e-9)


def test_surrogate_preserves_marginals_and_calibrates_rank_correlation():
    rng = np.random.default_rng(2)
    n = 100000
    x = np.round(rng.beta(5, 1, n), 1)          # heavy ties, like discrete methylation fractions
    y = np.clip(0.1 * x + rng.gamma(1, 0.03, n), 0, 1)
    y = np.round(y, 2)
    target = cop.spearman(x, y)
    cal = cop.calibrate_rho(x, y, target, rng, n_cal=50000)
    xs, ys = cop.surrogate(x, y, cal["rho"], rng)
    np.testing.assert_array_equal(np.sort(xs), np.sort(x))
    np.testing.assert_array_equal(np.sort(ys), np.sort(y))
    assert cop.spearman(xs, ys) == pytest.approx(target, abs=0.01)
    # identical marginals -> identical binned marginal entropies; only the joint entropy can differ
    e = np.linspace(0, 1, 11)
    h_obs = ri.information_decomposition(ri.joint_counts(ri.bin_index(x, e), ri.bin_index(y, e), 10, 10))
    h_sur = ri.information_decomposition(ri.joint_counts(ri.bin_index(xs, e), ri.bin_index(ys, e), 10, 10))
    assert h_obs["H_x"] == pytest.approx(h_sur["H_x"]) and h_obs["H_y"] == pytest.approx(h_sur["H_y"])


def test_surrogate_of_gaussian_copula_data_matches_observed_mi():
    rng = np.random.default_rng(3)
    n = 300000
    u = rng.standard_normal(n)
    v = 0.5 * u + math.sqrt(0.75) * rng.standard_normal(n)
    x, y = stats.norm.cdf(u), stats.beta.ppf(stats.norm.cdf(v), 2, 8)
    e = np.linspace(0, 1, 21)
    mi = lambda a, b: ri.information_decomposition(ri.joint_counts(ri.bin_index(a, e), ri.bin_index(b, e), 20, 20))["MI"]
    cal = cop.calibrate_rho(x, y, cop.spearman(x, y), rng, n_cal=100000)
    xs, ys = cop.surrogate(x, y, cal["rho"], rng)
    assert mi(xs, ys) == pytest.approx(mi(x, y), rel=0.02)   # no excess MI for a true Gaussian copula
