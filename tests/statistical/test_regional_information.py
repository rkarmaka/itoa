import math

import numpy as np
import pytest

from itoa.core import bce, entropy, forward_kl, sdr
from itoa.statistics import regional_information as ri


def test_bin_index_boundaries():
    e = np.linspace(0, 1, 5)
    np.testing.assert_array_equal(ri.bin_index([0, 0.2499, 0.25, 0.5, 0.99, 1.0], e), [0, 0, 1, 2, 3, 3])
    irregular = np.r_[np.linspace(0, 0.3, 4), 1.0]
    np.testing.assert_array_equal(ri.bin_index([0.0, 0.29, 0.3, 0.97, 1.0], irregular), [0, 2, 3, 3, 3])
    for bad in ([-1e-12], [1 + 1e-12], [np.nan]):
        with pytest.raises(ValueError):
            ri.bin_index(bad, e)
    with pytest.raises(ValueError):
        ri.bin_index([0.5], [0, 0.5, 0.5, 1])


def test_independent_table_has_zero_mi_and_identities():
    px, py = np.array([1, 2, 3, 4]), np.array([5, 1, 2])
    c = np.outer(px, py).astype(np.int64)
    d = ri.information_decomposition(c)
    assert d["MI"] == pytest.approx(0, abs=1e-12)
    assert d["H_xy"] == pytest.approx(d["H_x"] + d["H_y"])
    assert d["H_y"] == pytest.approx(d["MI"] + d["H_y_given_x"])
    assert d["H_x"] == pytest.approx(d["MI"] + d["H_x_given_y"])
    assert d["H_x"] == pytest.approx(-sum(p * math.log2(p) for p in px / px.sum()))


def test_deterministic_table_mi_equals_marginal_entropy():
    c = np.diag([3, 1, 0, 4]).astype(np.int64)
    d = ri.information_decomposition(c)
    assert d["MI"] == pytest.approx(d["H_x"]) and d["MI"] == pytest.approx(d["H_y"])
    assert d["H_y_given_x"] == pytest.approx(0, abs=1e-12)
    assert d["occupied_x"] == 3


def test_mi_symmetric_nonnegative_and_coarsening_matches_rebinning():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 20000)
    y = np.clip(0.3 * x + rng.normal(0, 0.1, x.size), 0, 1)
    ex, ey = np.linspace(0, 1, 21), np.linspace(0, 1, 21)
    c = ri.joint_counts(ri.bin_index(x, ex), ri.bin_index(y, ey), 20, 20)
    d, dt = ri.information_decomposition(c), ri.information_decomposition(c.T.copy())
    assert d["MI"] > 0 and d["MI"] == pytest.approx(dt["MI"])
    coarse = ri.joint_counts(ri.bin_index(x, ex[::2]), ri.bin_index(y, ey[::2]), 10, 10)
    np.testing.assert_array_equal(ri.coarsen(c, 2, 2), coarse)
    assert ri.information_decomposition(coarse)["MI"] <= d["MI"] + 1e-12  # data-processing inequality
    with pytest.raises(ValueError):
        ri.information_decomposition(np.array([[1.5, 2.0]]))


def test_fidelity_sums_preserve_core_definitions_and_merge_exactly():
    rng = np.random.default_rng(1)
    q = rng.beta(2, 5, 5001)
    p = np.clip(q + rng.normal(0, 0.05, q.size), 0.001, 0.999)
    whole = ri.fidelity_sums(p, q, epsilon=1e-6)
    merged = ri.merge_sums([ri.fidelity_sums(p[:1700], q[:1700], epsilon=1e-6),
                            ri.fidelity_sums(p[1700:], q[1700:], epsilon=1e-6)])
    for k in ri.SUM_KEYS:
        assert merged[k] == pytest.approx(whole[k], rel=1e-12, abs=1e-12)
    m = ri.fidelity_from_sums(merged, baseline_distortion=0.5 * np.mean((p - q) ** 2))
    assert m["bce"] == pytest.approx(bce(q, p).mean())
    assert m["excess_bce"] == pytest.approx(forward_kl(q, p).mean())
    assert m["excess_bce"] == pytest.approx(m["bce"] - entropy(q).mean())
    assert m["sdr_db"] == pytest.approx(float(sdr(p, q)))
    assert m["signal_loss_db"] == pytest.approx(10 * math.log10(2))
    assert m["bce_divergent_fraction"] == 0 and m["clipped_fraction"] == 0


def test_fidelity_boundaries_are_exact_and_counted():
    q = np.array([0.0, 0.2, 0.9, 1.0])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    s = ri.fidelity_sums(p, q, epsilon=1e-6)
    assert s["n_bce_divergent"] == 2 and math.isinf(s["sum_bce"]) and math.isinf(s["sum_kl"])
    assert s["n_clipped"] == 4 and math.isfinite(s["sum_bce_clipped"])
    self_m = ri.fidelity_from_sums(ri.fidelity_sums(q, q, epsilon=1e-6))
    assert self_m["excess_bce"] == 0 and self_m["sdr_db"] == math.inf
    with pytest.raises(ValueError):
        ri.fidelity_sums([1.2], [0.5], epsilon=1e-6)
