import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.stats import f_oneway

from itoa.statistics import decoding as dec


def test_ridge_objective_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5))
    y = rng.integers(0, 3, size=12)
    onehot = np.eye(3)[y]
    w = rng.uniform(0.5, 1.5, size=12)
    w /= w.sum()
    theta = rng.normal(scale=0.3, size=5 * 3 + 3)
    err = check_grad(lambda t: dec.ridge_objective(t, X, onehot, w, 0.7)[0],
                     lambda t: dec.ridge_objective(t, X, onehot, w, 0.7)[1], theta)
    assert err < 1e-6


def test_strong_penalty_gives_balanced_prior_and_probabilities_sum_to_one():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6))
    y = np.repeat([0, 1, 2, 3], [4, 8, 12, 16])
    model = dec.fit_multinomial_ridge(X, y, 4, 1e6, sample_weight=dec.class_balanced_weights(y, 4))
    proba = np.exp(dec.predict_log_proba(model, X))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba, 0.25, atol=1e-3)


def test_separable_classes_are_fitted():
    rng = np.random.default_rng(2)
    y = np.repeat(np.arange(4), 10)
    X = rng.normal(scale=0.1, size=(40, 4)) + np.eye(4)[y] * 3
    model = dec.fit_multinomial_ridge(X, y, 4, 1e-3)
    assert np.all(dec.predict_log_proba(model, X).argmax(axis=1) == y)


def test_anova_f_matches_scipy():
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1, 2], [5, 7, 4])
    X = rng.normal(size=(16, 3)) + y[:, None] * np.array([0.0, 1.0, 3.0])
    onehot = np.eye(3)[y]
    f = dec.anova_f(X.T @ onehot, (X.T ** 2) @ onehot, onehot.sum(axis=0))
    expected = [f_oneway(*(X[y == c, j] for c in range(3))).statistic for j in range(3)]
    assert np.allclose(f, expected)


def test_top_k_breaks_ties_by_index_and_respects_eligibility():
    scores = np.array([5.0, 7.0, 7.0, np.nan, 7.0, 1.0])
    eligible = np.array([True, True, True, True, False, True])
    assert dec.top_k(scores, eligible, 2).tolist() == [1, 2]
    assert dec.top_k(scores, eligible, 3).tolist() == [1, 2, 0]


def test_metrics_in_bits():
    y = np.array([0, 0, 1, 2, 3, 3])
    uniform = np.log(np.full((6, 4), 0.25))
    assert np.allclose(dec.log_loss_bits(uniform, y), 2.0)
    assert dec.class_balanced_mean([1, 3, 2, 2, 0, 4], y, 4) == pytest.approx(2.0)
    assert dec.balanced_accuracy(y, np.array([0, 1, 1, 2, 3, 0]), 4) == pytest.approx((0.5 + 1 + 1 + 0.5) / 4)
    assert dec.confusion_matrix(y, np.array([0, 1, 1, 2, 3, 0]), 4)[0].tolist() == [1, 1, 0, 0]


def test_class_moments_subtraction_matches_direct_sums():
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(7, 9))
    valid = rng.uniform(size=(7, 9)) > 0.1
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    m = dec.ClassMoments(X, valid, y, 3)
    keep = np.array([0, 2, 3, 5, 6])
    s1, s2, counts, invalid = m.without(np.setdiff1d(np.arange(9), keep))
    xz = np.where(valid, X, 0)[:, keep]
    oh = np.eye(3)[y[keep]]
    assert np.allclose(s1, xz @ oh, atol=1e-6) and np.allclose(s2, (xz ** 2) @ oh, atol=1e-6)
    assert counts.tolist() == oh.sum(axis=0).tolist()
    assert invalid.tolist() == (~valid[:, keep]).sum(axis=1).tolist()


def _synthetic(signal: float, seed: int):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(8), 4)
    y = np.tile(np.arange(4), 8)
    X = rng.normal(size=(200, 32))
    X[:8] += signal * np.eye(4)[y].T.repeat(2, axis=0)
    valid = np.ones_like(X, dtype=bool)
    valid[150, 3] = False
    splits = [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in range(8)]
    return X, valid, y, groups, splits


def _pooled(results, y):
    test = np.concatenate([r["test"] for r in results])
    log_p = np.vstack([r["log_proba"] for r in results])
    return dec.balanced_accuracy(y[test], log_p.argmax(axis=1), 4), dec.class_balanced_mean(dec.log_loss_bits(log_p, y[test]), y[test], 4)


def test_nested_decoding_recovers_signal_and_not_noise():
    for signal, check in ((3.0, lambda acc, bits: acc > 0.9 and bits < 1.0), (0.0, lambda acc, bits: acc < 0.6 and bits > 1.8)):
        X, valid, y, groups, splits = _synthetic(signal, seed=5)
        res = dec.nested_group_decode(X, valid, y, groups, splits, n_classes=4, feature_mask=np.ones(200, bool),
                                      n_features=10, lambdas=[0.01, 1.0])
        assert check(*_pooled(res, y))


def test_held_out_values_do_not_change_selection_or_penalty():
    X, valid, y, groups, splits = _synthetic(2.0, seed=6)
    args = dict(n_classes=4, feature_mask=np.ones(200, bool), n_features=10, lambdas=[0.01, 1.0])
    first = dec.nested_group_decode(X, valid, y, groups, splits[:1], **args)[0]
    changed = X.copy()
    changed[:, splits[0][1]] = 100.0
    second = dec.nested_group_decode(changed, valid, y, groups, splits[:1], **args)[0]
    assert np.array_equal(first["selected"], second["selected"]) and first["lambda"] == second["lambda"]


def test_group_overlap_is_refused():
    X, valid, y, groups, _ = _synthetic(1.0, seed=7)
    with pytest.raises(ValueError):
        dec.nested_group_decode(X, valid, y, groups, [(np.arange(0, 20), np.arange(18, 32))], n_classes=4,
                                feature_mask=np.ones(200, bool), n_features=5, lambdas=[1.0])
