import json
import math

import numpy as np
import pytest
from scipy import stats

from itoa.statistics import coupling as cp
from itoa.io import cx_compact


def test_tiles_match_methylkit_grid():
    np.testing.assert_array_equal(cp.tile_ids([1, 100, 101, 200, 201]), [0, 0, 1, 1, 2])
    with pytest.raises(ValueError):
        cp.tile_ids([0])
    t, m, u, n = cp.aggregate_tiles(cp.tile_ids([5, 50, 150, 151, 152]), [1, 2, 0, 3, 1], [0, 1, 4, 0, 0])
    np.testing.assert_array_equal(t, [0, 1])
    np.testing.assert_array_equal(m, [3, 4])
    np.testing.assert_array_equal(u, [1, 4])
    np.testing.assert_array_equal(n, [2, 3])
    with pytest.raises(ValueError):
        cp.aggregate_tiles([1, 0], [1, 1], [1, 1])
    # uint16 input must not overflow
    big = np.full(3, 60000, np.uint16)
    assert cp.aggregate_tiles([0, 0, 0], big, big)[1][0] == 180000


def test_probability_boundaries():
    b = cp.beta_values([0, 3, 0], [0, 0, 5])
    assert np.isnan(b[0]) and b[1] == 1 and b[2] == 0
    mv = cp.m_values([0, 3, 0], [0, 0, 5])
    assert mv[0] == 0
    assert mv[1] == pytest.approx(math.log2(3.1 / 0.1))
    assert mv[2] == pytest.approx(math.log2(0.1 / 5.1))
    assert np.isfinite(mv).all()
    for bad in (0, -1, np.inf):
        with pytest.raises(ValueError):
            cp.m_values([1], [1], bad)
    with pytest.raises(ValueError):
        cp.beta_values([-1], [2])


def test_ols_pearson_spearman_against_scipy():
    rng = np.random.default_rng(7)
    x = rng.normal(size=500)
    y = 0.3 * x + rng.normal(size=500)
    fit = cp.ols(x, y)
    ref = stats.linregress(x, y)
    assert fit["slope"] == pytest.approx(ref.slope, rel=1e-12)
    assert fit["intercept"] == pytest.approx(ref.intercept, rel=1e-12)
    assert fit["r2"] == pytest.approx(ref.rvalue ** 2, rel=1e-12)
    assert fit["slope_se"] == pytest.approx(ref.stderr, rel=1e-10)
    assert fit["p_value"] == pytest.approx(ref.pvalue, rel=1e-8)
    assert cp.pearson(x, y) == pytest.approx(ref.rvalue, rel=1e-12)
    xt, yt = np.round(x, 1), np.round(y, 1)        # ties
    assert cp.spearman(xt, yt) == pytest.approx(stats.spearmanr(xt, yt).statistic, rel=1e-12)
    with pytest.raises(ValueError):
        cp.ols([1, 1, 1], [1, 2, 3])


def test_streaming_moments_equal_batch():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 2, 10000)
    y = -0.2 * x + rng.normal(size=10000)
    acc = cp.Moments()
    for part in np.array_split(np.arange(x.size), 7):
        acc = acc.merge(cp.Moments.of(x[part], y[part]))
    assert acc.n == x.size
    assert acc.slope() == pytest.approx(cp.ols(x, y)["slope"], rel=1e-10)
    assert acc.pearson() == pytest.approx(cp.pearson(x, y), rel=1e-10)


def test_coupling_metrics_identities():
    rng = np.random.default_rng(3)
    cg_m = rng.integers(0, 30, 2000)
    cg_u = rng.integers(0, 30, 2000) + (cg_m == 0)
    ca_m = rng.binomial(40, cg_m / (cg_m + cg_u) * 0.2)
    ca_u = 40 - ca_m
    out = cp.coupling_metrics(cg_m, cg_u, ca_m, ca_u)
    assert out["n_windows"] == 2000
    assert out["pearson_m"] ** 2 == pytest.approx(out["r2"], rel=1e-10)
    assert np.sign(out["pearson_m"]) == np.sign(out["slope"])
    with pytest.raises(ValueError):
        cp.coupling_metrics([0], [0], [1], [1])


def test_association_exact_permutation_and_loo():
    age = np.array([35, 43, 55, 67, 78, 85, 103], float)
    res = cp.association(2 * age + 1, age, n_boot=200, seed=1)
    assert res["r2"] == pytest.approx(1.0)
    assert res["perm_exact"] and res["n_perm"] == 5040
    # Ages are unevenly spaced: only the identity reaches |r| = 1, but ranks reversed also give |rho| = 1.
    assert res["p_perm_pearson"] == pytest.approx(1 / 5040)
    assert res["p_perm_spearman"] == pytest.approx(2 / 5040)
    rng = np.random.default_rng(0)
    noisy = rng.normal(size=7)
    r = cp.association(noisy, age, n_boot=0)
    ref = stats.pearsonr(age, noisy)
    assert r["pearson_r"] == pytest.approx(ref.statistic, rel=1e-12)
    assert r["p_ols"] == pytest.approx(ref.pvalue, rel=1e-8)
    loo = cp.leave_one_out(noisy, age, [f"{int(a)}y" for a in age])
    assert len(loo) == 7 and all(row["n_donors"] == 6 for row in loo)


def test_figure1b_transform():
    x, rel, pos = cp.figure1b_relative_lines([0.10, 0.12, 0.15], [-3.0, -2.5, -2.0], 0)
    np.testing.assert_allclose(rel[0], 0)
    np.testing.assert_allclose(rel[2], (0.15 - 0.10) * (x + 15))
    assert not pos.any()
    _, _, pos = cp.figure1b_relative_lines([0.1], [5.0], 0)
    assert pos.all()


def test_binomial_thin():
    rng = np.random.default_rng(0)
    m, u = cp.binomial_thin(np.full(100000, 10), np.full(100000, 10), 0.5, rng)
    assert m.mean() == pytest.approx(5, abs=0.05) and (m <= 10).all()
    m1, u1 = cp.binomial_thin([3], [4], 1.0, rng)
    assert m1[0] == 3 and u1[0] == 4
    with pytest.raises(ValueError):
        cp.binomial_thin([1], [1], 0, rng)


def test_cx_compact_collapses_duplicates(tmp_path):
    d = tmp_path / "CA" / "GSM1_35y"
    d.mkdir(parents=True)
    key = np.array([10 * 2, 12 * 2 + 1, 12 * 2 + 1, 20 * 2], np.uint32)
    key.tofile(d / "1.key.u32")
    np.array([1, 2, 3, 0], np.uint16).tofile(d / "1.m.u16")
    np.array([4, 5, 6, 7], np.uint16).tofile(d / "1.u.u16")
    np.array([0, 1, 1, 3], np.uint8).tofile(d / "1.nb.u8")
    (d / "meta.json").write_text(json.dumps({}))
    s = cx_compact.load_sites(str(tmp_path), "CA", "GSM1_35y", "1")
    assert s.n_collapsed == 1
    np.testing.assert_array_equal(s.position, [10, 12, 20])
    np.testing.assert_array_equal(s.minus, [False, True, False])
    np.testing.assert_array_equal(s.meth, [1, 5, 0])
    np.testing.assert_array_equal(s.unmeth, [4, 11, 7])
    assert cx_compact.donors(str(tmp_path), "CA") == ["GSM1_35y"] and cx_compact.donor_age("GSM1_35y") == 35
    with pytest.raises(ValueError):
        cx_compact.load_sites(str(tmp_path), "CA", "GSM1_35y", "1", collapse_duplicates=False)
