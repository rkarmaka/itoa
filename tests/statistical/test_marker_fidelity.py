import numpy as np
import pytest

from itoa.statistics import marker_fidelity as mf


def paired_atlas():
    # lineages: 0 target, 1-2 comparators; 3 donors; 5 sites
    base_t = np.array([.10, .90, .50, .10, .50])
    base_a = np.array([.80, .10, .55, .15, .50])
    base_b = np.array([.70, .20, .45, .90, .50])
    shifts = np.array([0., .02, -.02])
    P = np.stack([np.stack([b + s for s in shifts]) for b in (base_t, base_a, base_b)])
    P[0, 2, 4] = np.nan
    return np.clip(P, 0, 1)


def test_fractions_and_coverage():
    f = mf.fractions([3, 0, 1], [4, 9, 1], min_cov=2)
    assert f[0] == .75 and f[1] == 0 and np.isnan(f[2])
    with pytest.raises(ValueError):
        mf.fractions([5], [4], 1)


def test_classify_markers_direction_and_margin():
    P = paired_atlas()
    d, m = mf.classify_markers(P, 0, [1, 2], tau=.3)
    assert d.tolist() == [-1, 1, 0, 0, 0]
    # site 0: hypo margin = min over donors of min(.8-.1, .7-.1) = .6 (shifts cancel)
    assert np.isclose(m[0], .6) and np.isclose(m[1], .7)
    assert d[4] == 0  # missing value never a marker
    with pytest.raises(ValueError):
        mf.classify_markers(P, 0, [0, 1], tau=.3)


def test_atlas_contrast_and_range():
    P = paired_atlas()
    c = mf.atlas_contrast(P, 0, [1, 2])
    assert np.isclose(c[0], .10 - .75) and np.isclose(c[1], .90 - .15)
    r = mf.lineage_range(P[:, :, :4])
    assert np.isclose(r[2], .10)


def test_lodo_retention_counts():
    rows = mf.lodo_retention(paired_atlas(), 0, [1, 2], tau=.3)
    hypo = [r for r in rows if r["direction"] == "hypo"]
    assert len(hypo) == 3 and all(r["n_selected"] == 1 and r["n_retained"] == 1 for r in hypo)


def test_caliper_match_respects_strata_calipers_and_no_reuse():
    rng = np.random.default_rng(0)
    t = np.array([[.1], [.1], [.5]]); p = np.array([[.11], [.12], [.5], [.9]])
    ts = np.array(["a", "a", "b"]); ps = np.array(["a", "a", "a", "b"])
    m = mf.caliper_match(t, p, ts, ps, [.05], rng)
    assert sorted(m[:2].tolist()) == [0, 1] and m[2] == -1
    n = mf.caliper_match(t[:1], p, ts[:1], ps, [.05], rng, mode="nearest")
    assert n[0] == 0


def test_distance_and_band_decomposition_identity():
    rng = np.random.default_rng(1)
    b = rng.uniform(.05, .95, (20, 30)); q = rng.uniform(.05, .95, 30)
    d = mf.mean_squared_distance(b, q)
    assert np.isclose(d.mean(), ((b - q) ** 2).mean())
    dec = mf.band_decomposition(b, q)
    assert np.isclose(dec["total"], dec["mean_shift"] + dec["dispersion"])


def test_ols_hc3_and_bootstrap_recover_slope():
    rng = np.random.default_rng(2)
    age = rng.uniform(45, 85, 400); X = np.column_stack([np.ones(400), age / 10])
    y = .3 + .05 * age / 10 + rng.normal(0, .01, 400)
    est, se = mf.hc3(X, y, 1)
    assert abs(est - .05) < 4 * se and se > 0
    assert np.isclose(mf.ols(X, y)[1], est)
    boot = mf.bootstrap_term(X, np.column_stack([y, 2 * y]), 1, 200, rng)
    assert boot.shape == (200, 2) and np.allclose(boot[:, 1], 2 * boot[:, 0])
    assert abs(np.median(boot[:, 0]) - .05) < 4 * se


def test_signed_score_slope_equals_mean_signed_site_slope():
    rng = np.random.default_rng(3)
    age = rng.uniform(45, 85, 300); X = np.column_stack([np.ones(300), age])
    slopes = np.array([.002, -.001, .003]); signs = np.array([1, -1, 1])
    B = .5 + age[:, None] * slopes + rng.normal(0, .01, (300, 3))
    per_site = mf.ols(X, B)[1]
    assert np.isclose(mf.ols(X, mf.signed_score(B, signs))[1], (signs * per_site).mean())


def test_label_information_bounds():
    w = np.array([.5, .5])
    p = np.array([[0., .3, .5], [1., .3, .5]])
    i = mf.label_information(p, w)
    assert np.isclose(i[0], 1.) and np.isclose(i[1], 0.) and np.isclose(i[2], 0.)
    with pytest.raises(ValueError):
        mf.label_information(p, np.array([.6, .6]))


def test_contrast_contributions_recover_mixture_and_handle_missing():
    rng = np.random.default_rng(4)
    mu = rng.uniform(0, 1, (4, 200))          # target + 3 other lineages
    A = (mu[1:] - mu[0]).T                    # sites x lineages
    f = np.array([[.1, 0., .05], [0., .2, 0.]])
    mix = (1 - f.sum(1, keepdims=True)) * mu[0] + f @ mu[1:]
    est = mf.contrast_contributions(mix - mu[0], A)
    assert np.allclose(est, f)
    d = mix - mu[0]; d[1, :10] = np.nan
    assert np.allclose(mf.contrast_contributions(d, A), f)


def test_target_cross_entropy_values_and_clipping():
    b = np.array([[0.5, 0.25, 0.0], [0.1, 0.9, 1.0]])
    y = np.array([0, 1, 0])
    loss, n = mf.target_cross_entropy(b, y, 1e-6)
    eps = 1e-6
    want0 = np.mean([1.0, 2.0, -np.log2(1 - eps)])
    want1 = np.mean([-np.log2(0.9), -np.log2(0.9), -np.log2(eps)])
    assert np.allclose(loss, [want0, want1]) and n == 2
    assert mf.target_cross_entropy(b, y, 1e-3)[1] == 2
    assert mf.target_cross_entropy(b[:, :2], y[:2], 1e-3)[1] == 0
    with pytest.raises(ValueError):
        mf.target_cross_entropy(b, np.array([0, 2, 1]), 1e-6)


def test_weighted_lineage_means_and_label_information():
    b = np.array([[0.1, 0.2], [0.3, 0.4], [0.9, 0.8], [0.7, 0.6]])
    lab = np.array([0, 0, 1, 1])
    mu = mf.weighted_lineage_means(b, lab, 2)
    assert np.allclose(mu, [[0.2, 0.3], [0.8, 0.7]])
    mu_w = mf.weighted_lineage_means(b, lab, 2, np.array([2.0, 0.0, 1.0, 1.0]))
    assert np.allclose(mu_w, [[0.1, 0.2], [0.8, 0.7]])
    mi = mf.label_information(mu, np.array([0.5, 0.5]))
    assert np.all(mi > 0) and np.all(mi < 1)
    with pytest.raises(ValueError):
        mf.weighted_lineage_means(b, lab, 2, np.array([1.0, 1.0, 0.0, 0.0]))
