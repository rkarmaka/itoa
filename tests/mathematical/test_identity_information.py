"""Tests for itoa.statistics.identity_information and itoa.simulation.identity (Scenarios A-G).

Tolerances: exact identities 1e-12 (float64 algebra); simulated expectations use explicit
Monte-Carlo tolerances stated per test.
"""
import numpy as np
import pytest

from itoa.core.metrics import entropy, forward_kl, jsd
from itoa.simulation import identity as sim
from itoa.statistics import identity_information as ii


# ------------------------------------------------------------------ Scenario G: exact limits
def test_identical_profiles_zero_mi():
    p = np.linspace(0, 1, 101)
    assert np.allclose(ii.identity_mi(p, p), 0.0, atol=1e-15)


def test_opposite_deterministic_states_one_bit():
    assert ii.identity_mi(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx([1.0, 1.0], abs=1e-15)


def test_mi_bounds_and_jsd_equivalence():
    rng = np.random.default_rng(0)
    p1, p2 = rng.uniform(0, 1, 10000), rng.uniform(0, 1, 10000)
    i = ii.identity_mi(p1, p2)
    assert np.all(i >= -1e-15) and np.all(i <= 1 + 1e-15)
    assert np.allclose(i, jsd(p1, p2), atol=1e-14)
    # weighted version with equal priors agrees
    assert np.allclose(ii.weighted_identity_mi(np.vstack([p1, p2]), [0.5, 0.5]), i, atol=1e-14)


def test_cross_entropy_decomposition():
    rng = np.random.default_rng(1)
    q = rng.uniform(0, 1, 500); b = rng.uniform(0.01, 0.99, (20, 500))
    t = ii.cross_entropy_terms(q, b)
    assert t["max_abs_identity_error"] < 1e-12
    assert np.allclose(t["ce"], entropy(q).mean() + forward_kl(np.broadcast_to(q, b.shape), b).mean(axis=1), atol=1e-12)


def test_binary_reference_ce_relation():
    e = np.array([[0.0, 0.1, 0.25, 0.5]]); y = np.array([0.0, 1.0, 0.0, 1.0])
    beta = np.where(y == 1, 1 - e, e)
    me, ce = ii.binary_reference_ce(beta, y)
    assert me[0] == pytest.approx(e.mean())
    assert ce[0] == pytest.approx(np.mean(-np.log2(1 - e)), abs=1e-12)
    # equals the general CE with q = y
    assert ce[0] == pytest.approx(ii.cross_entropy_terms(y, beta)["ce"][0], abs=1e-12)


def test_mismatch_decomposition_exact():
    rng = np.random.default_rng(2)
    b = rng.uniform(0, 1, (50, 300)); q = rng.uniform(0, 1, 300)
    d = ii.mismatch_decomposition(b, q)
    assert d["max_abs_identity_error"] < 1e-12
    assert ii.mismatch(b, q).mean() == pytest.approx(d["total"].mean(), abs=1e-12)


def test_retention_one_at_reference_and_unstable_baseline():
    curve = np.array([0.4, 0.38, 0.41])
    assert ii.retention(curve, curve[0])[0] == pytest.approx(1.0)
    assert np.isnan(ii.retention(curve, 1e-5)).all()
    assert ii.retention(curve, curve[0])[2] > 1          # not capped


def test_sample_information_identity():
    rng = np.random.default_rng(3)
    b = rng.uniform(0.05, 0.95, (30, 200))
    s = ii.sample_information(b)
    assert s["sample_information"] >= 0
    assert s["pooled_entropy"] - s["within_donor_entropy"] == pytest.approx(s["sample_information"], abs=1e-12)
    assert ii.sample_information(np.repeat(b[:1], 10, axis=0))["sample_information"] == pytest.approx(0, abs=1e-12)


def test_loo_residuals_match_refit():
    rng = np.random.default_rng(4)
    age = rng.uniform(45, 80, 40); Y = rng.normal(size=(40, 3))
    X = ii.age_design(age, 50.0)
    r = ii.loo_residuals(X, Y)
    i = 7; keep = np.arange(40) != i
    coef = ii.ols(X[keep], Y[keep])
    assert np.allclose(r[i], Y[i] - X[i] @ coef, atol=1e-10)


def test_fitted_means_exact_for_linear_truth():
    age = np.linspace(45, 80, 30); J = 4
    p = 0.2 + 0.004 * (age[:, None] - 45) * np.arange(1, J + 1)
    pred, clipped = ii.fitted_type_means(p, age, [50.0, 75.0], 50.0)
    assert clipped == 0
    assert np.allclose(pred[1] - pred[0], 0.004 * 25 * np.arange(1, J + 1), atol=1e-12)


def test_db_ratio_landmarks():
    assert ii.db(2.0, 1.0) == pytest.approx(10 * np.log10(2))
    with pytest.raises(ValueError):
        ii.db(0.0, 1.0)


def test_decoder_bound():
    # perfect decoder -> 1 bit; chance (q = 1/2) -> 0 bits
    y = np.array([0, 0, 1, 1])
    assert ii.decoder_information_bound(np.zeros(4), y) == pytest.approx(1.0)
    assert ii.decoder_information_bound(np.full(4, -1.0), y) == pytest.approx(0.0)


# ------------------------------------------------------------------ Scenarios A-F (Monte Carlo)
@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(2026)


def test_scenario_a_disorder_rises_mi_stable(rng):
    r = sim.scenario_a(rng)
    assert r["disorder_slope_residual_power"] > 0 and r["disorder_slope_background_entropy"] > 0
    assert abs(r["delta_mi"]) < 0.02                     # bits/CpG; truth 0


def test_scenario_b_c_direction(rng):
    b = sim.scenario_bc(rng, "converge"); c = sim.scenario_bc(rng, "diverge")
    assert b["truth_delta_mi"] < 0 < c["truth_delta_mi"]
    assert b["delta_mi"] < 0 < c["delta_mi"]
    assert abs(b["delta_mi"] - b["truth_delta_mi"]) < 0.02 and abs(c["delta_mi"] - c["truth_delta_mi"]) < 0.02


def test_scenario_d_abundance_invariance(rng):
    d = sim.scenario_d(rng)
    assert d["max_abs_dev"] < 0.01


def test_scenario_e_bias_decreases_with_n(rng):
    rows = sim.scenario_e(rng, sizes=(5, 20, 80), reps=20)
    bias = [r["bias"] for r in rows]
    assert bias[0] > bias[1] > bias[2] > 0               # identical distributions: positive bias, shrinking with n


def test_scenario_f_confounding_creates_apparent_effects(rng):
    f = sim.scenario_f(rng)
    assert f["apparent_mi_invariant"] > 0.005           # batch offset alone creates identity "information"
    assert f["f2_delta_mi"] < -0.02                      # age-associated technical pull creates apparent loss
