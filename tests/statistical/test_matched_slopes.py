"""Reference-free matched slopes: identities and recovery on synthetic data (validates the mathematics only)."""
import numpy as np
import pandas as pd
import pytest

from itoa.statistics.matched_slopes import contrast, design_matrix, directional_scores, donor_slope, fit_sites, leverage


def _synthetic(n=4000, p=60, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 3, n)                                    # decades
    batch = rng.choice(['a', 'b', 'c'], n)
    effect = pd.Series({'a': 0.0, 'b': 0.05, 'c': -0.03})[batch].to_numpy()
    slopes = rng.normal(0, 0.02, p)
    variance = 0.002 + 0.001 * t                                # between-donor variance grows 0.001 per decade
    y = 0.5 + np.outer(t, slopes) + effect[:, None] + rng.normal(size=(n, p)) * np.sqrt(variance)[:, None]
    meta = pd.DataFrame({'time': t, 'batch': batch})
    return meta, y, slopes


def test_site_slopes_and_spread_trend_are_recovered():
    meta, y, slopes = _synthetic()
    X, k = design_matrix(meta, 'time', ['batch'], ['batch'])
    fit = fit_sites(y, X.to_numpy(), k, {'all': np.arange(y.shape[1])})
    z = (fit['slope'] - slopes) / fit['se']
    assert abs(z.mean()) < 0.5 and 0.7 < z.std() < 1.3          # unbiased slopes, calibrated HC3 errors
    spread = donor_slope(fit['u_mean']['all'], X.to_numpy(), k)
    assert spread['ci_low'] < 0.001 < spread['ci_high']           # the variance slope is recovered
    assert abs(spread['estimate'] - 0.001) < 0.0003


def test_group_mean_spread_slope_equals_mean_of_site_variance_slopes():
    meta, y, _ = _synthetic(n=300, p=12, seed=1)
    X, k = design_matrix(meta, 'time', ['batch'], ['batch'])
    A = X.to_numpy(); fit = fit_sites(y, A, k, {'g': np.arange(12)}, block_size=5)
    inv = np.linalg.pinv(A); h = np.sum(A * inv.T, axis=1)
    resid = y - A @ (inv @ y); u = resid ** 2 / (1 - h[:, None])
    per_site = (inv @ u)[k]
    np.testing.assert_allclose(donor_slope(fit['u_mean']['g'], A, k)['estimate'], per_site.mean(), atol=1e-12)


def test_directional_score_slope_equals_mean_weighted_site_slope():
    meta, y, _ = _synthetic(n=200, p=30, seed=2)
    X, k = design_matrix(meta, 'time', ['batch'], ['batch'])
    w = np.sign(np.random.default_rng(3).normal(size=30))
    fit = fit_sites(y, X.to_numpy(), k)
    score = directional_scores(y, w, {'g': np.arange(30)}, block_size=7)['g']
    np.testing.assert_allclose(donor_slope(score, X.to_numpy(), k)['estimate'], np.mean(w * fit['slope']), atol=1e-12)


def test_sparse_levels_are_pooled_and_unit_leverage_is_refused():
    meta = pd.DataFrame({'time': np.arange(12.0), 'chip': list('aaaaabbbcccd')})
    X, _ = design_matrix(meta, 'time', ['chip'], ['chip'], pool_below=2)   # lone 'd' is too few to pool: joins 'a'
    assert list(X.columns) == ['intercept', 'time', 'chip_b', 'chip_c'] and X.iloc[-1][['chip_b', 'chip_c']].sum() == 0
    two = pd.DataFrame({'time': np.arange(12.0), 'chip': list('aaaabbbbccde')})
    Xp, _ = design_matrix(two, 'time', ['chip'], ['chip'], pool_below=2)   # 'd' + 'e' form a pooled level of two
    assert 'chip_pooled' in Xp.columns and 'chip_d' not in Xp.columns and Xp.chip_pooled.sum() == 2
    X2, k = design_matrix(meta, 'time', ['chip'], ['chip'])        # 'd' has one donor: fitted exactly
    with pytest.raises(ValueError, match='Unit leverage'):
        fit_sites(np.random.default_rng(0).normal(size=(12, 3)), X2.to_numpy(), k)
    with pytest.raises(ValueError, match='Unit leverage'):
        leverage(X2)
    h = leverage(X)
    assert np.isclose(h.sum(), X.shape[1]) and h.max() < 1                # trace of the hat matrix = parameters


def test_contrast_of_independent_estimates():
    c = contrast(dict(estimate=3.0, se=3.0), dict(estimate=-1.0, se=4.0))
    assert c['estimate'] == 4.0 and c['se'] == 5.0
    zero = contrast(dict(estimate=1.0, se=0.0), dict(estimate=1.0, se=0.0))
    assert zero['se'] == 0.0 and np.isnan(zero['p_value'])
    with pytest.raises(ValueError, match='nonnegative'):
        contrast(dict(estimate=1.0, se=-0.1), dict(estimate=0.0, se=1.0))


def test_group_validation_boolean_masks_and_missingness():
    meta, y, _ = _synthetic(n=40, p=10, seed=4)
    X, k = design_matrix(meta, 'time', ['batch'], ['batch'])
    A = X.to_numpy()
    idx = np.array([1, 3, 5, 7])
    mask = np.zeros(10, bool); mask[idx] = True
    w = np.ones(10)
    # Boolean masks must divide by selected count, matching integer indices.
    fit_idx = fit_sites(y, A, k, {'g': idx}, block_size=4)
    fit_mask = fit_sites(y, A, k, {'g': mask}, block_size=4)
    np.testing.assert_allclose(fit_mask['u_mean']['g'], fit_idx['u_mean']['g'], atol=1e-15)
    np.testing.assert_allclose(directional_scores(y, w, {'g': mask}, block_size=4)['g'],
                               directional_scores(y, w, {'g': idx}, block_size=4)['g'], atol=1e-15)
    # Empty groups, duplicate indices, and non-finite data must raise.
    with pytest.raises(ValueError, match='Empty site group'):
        fit_sites(y, A, k, {'empty': []})
    with pytest.raises(ValueError, match='Empty site group'):
        directional_scores(y, w, {'empty': np.zeros(10, bool)})
    with pytest.raises(ValueError, match='Duplicate site indices'):
        fit_sites(y, A, k, {'dup': [0, 0, 1]})
    with pytest.raises(ValueError, match='Duplicate site indices'):
        directional_scores(y, w, {'dup': [0, 0, 1]})
    y_nan = y.copy(); y_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match='Sites must be complete'):
        directional_scores(y_nan, np.zeros(10), {'g': idx})
    # Missing or non-finite covariates and unknown categoricals must raise before casting.
    bad_cat = meta.copy(); bad_cat.loc[0, 'batch'] = np.nan
    with pytest.raises(ValueError, match='Missing'):
        design_matrix(bad_cat, 'time', ['batch'], ['batch'])
    bad_inf = meta.copy(); bad_inf.loc[0, 'time'] = np.inf
    with pytest.raises(ValueError, match='Non-finite'):
        design_matrix(bad_inf, 'time', ['batch'], ['batch'])
    with pytest.raises(ValueError, match='not in covariates'):
        design_matrix(meta, 'time', ['batch'], ['other'])
