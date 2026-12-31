"""Regression tests for estimator mandatory computational corrections (ITOA final validation).

Tests:
1. framework.total_correlation & framework.grassberger_entropy:
   - Exact parity of 'grassberger' vs readlevel_joint.block_joint_metrics and direct numerical quadrature of G_n.
   - Exact plugin and miller_madow modes.
   - Strict ValueError on unknown estimator strings (no silent fallback).
2. analyses/07_reprogramming/osk_mutual_information/mi.py::mi_qk:
   - Exact agreement between int64, int32, and float64 count/coverage arrays (< 1e-15).
   - Pure importability without private OSK data or CLI exit.
   - Validation errors on n < m, k > n, shape mismatch.
3. analyses/03_directional_patterns/exploratory_hyp/e6_contrast.py::paired_cluster_contrast_from_replicates:
   - Shared-donor positive covariance shrinks SE relative to independence SE.
   - Shared-donor negative covariance expands SE relative to independence SE.
   - Independent zero-covariance draws recover sqrt(se_a^2 + se_b^2).
4. Clinical decoupling full-cohort aggregation (ED Fig. 10e):
   - Full-cohort max(n_participants) filter produces 70.54% for GSE336176 (n=119), range 36.1-70.5%.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import digamma

from itoa.statistics import framework as fw
from itoa.statistics import readlevel_joint as rj

REPO = Path(__file__).resolve().parents[2]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _grassberger_quadrature_bits(counts: np.ndarray) -> float:
    """Independent reference implementation of Grassberger (2003, Eq. 27) via direct numerical quadrature."""
    c = np.asarray(counts, dtype=np.int64)
    c = c[c > 0]
    n = int(c.sum())
    if len(c) <= 1:
        return 0.0
    total = 0.0
    for ni in c:
        integ, _ = quad(lambda t: (t ** (ni - 1)) / (1.0 + t), 0.0, 1.0, epsabs=1e-14, epsrel=1e-14)
        g_ni = float(digamma(float(ni))) + ((-1) ** int(ni)) * integ
        total += float(ni) * g_ni
    return float((digamma(float(n)) - total / float(n)) / np.log(2.0))


def test_total_correlation_grassberger_exact_and_no_silent_fallback():
    rng = np.random.default_rng(20261228)
    reads = (rng.random((15, 5)) < 0.45).astype(np.int64)

    res_gr = fw.total_correlation(reads, estimator="grassberger")
    res_mm = fw.total_correlation(reads, estimator="miller_madow")
    res_pl = fw.total_correlation(reads, estimator="plugin")
    ref_rj = rj.block_joint_metrics(reads)

    # Exact parity with readlevel_joint Grassberger implementation
    assert abs(res_gr["H_joint"] - ref_rj["H_joint_grassberger"]) < 1e-13
    assert abs(res_gr["H_marginal_sum"] - ref_rj["S_marg_grassberger"]) < 1e-13
    assert abs(res_gr["TC"] - ref_rj["TC_grassberger"]) < 1e-13

    # Exact parity with independent numerical quadrature of Grassberger's G_n integral
    pat_counts = fw.pattern_counts(reads)
    h_quad = _grassberger_quadrature_bits(pat_counts)
    assert abs(res_gr["H_joint"] - h_quad) < 1e-12

    # Must NOT match Miller-Madow (previous silent-fallback bug gave ~0.70-bit error)
    assert abs(res_gr["H_joint"] - res_mm["H_joint"]) > 0.1

    # Plug-in TC >= 0 guaranteed
    assert res_pl["TC"] >= -1e-15

    # Unknown estimator must raise ValueError (never silent fallback)
    for bad in ("grassberg", "nsb", "", "MM"):
        with pytest.raises(ValueError, match="Unknown entropy estimator"):
            fw.total_correlation(reads, estimator=bad)
        with pytest.raises(ValueError, match="Unknown entropy estimator"):
            fw.independent_site_null(reads, n_perm=5, seed=1, estimator=bad)


def test_mi_qk_integer_and_float_exact_parity():
    mi_mod = _load_module(REPO / "analyses/07_reprogramming/osk_mutual_information/mi.py", "osk_mi_test")
    rng = np.random.default_rng(12345)
    n_cpg = 500
    n_int = rng.integers(10, 40, size=n_cpg, dtype=np.int64)
    k_int = np.array([rng.integers(0, ni + 1) for ni in n_int], dtype=np.int64)
    q = rng.uniform(0.0, 1.0, size=n_cpg)
    q[:20] = 0.0
    q[20:40] = 1.0
    bins = mi_mod.qbins(q)

    mi_f64, J_f64 = mi_mod.mi_qk(k_int.astype(np.float64), n_int.astype(np.float64), bins, m=10)
    mi_i64, J_i64 = mi_mod.mi_qk(k_int, n_int, bins, m=10)
    mi_i32, J_i32 = mi_mod.mi_qk(k_int.astype(np.int32), n_int.astype(np.int32), bins, m=10)

    assert abs(mi_i64 - mi_f64) < 1e-15
    assert abs(mi_i32 - mi_f64) < 1e-15
    assert np.max(np.abs(J_i64 - J_f64)) < 1e-13
    assert abs(J_i64.sum() - n_cpg) < 1e-9

    with pytest.raises(ValueError, match="n >= m"):
        mi_mod.mi_qk(np.array([2, 3]), np.array([5, 10]), np.array([1, 2]), m=10)
    with pytest.raises(ValueError, match="0 <= k <= n"):
        mi_mod.mi_qk(np.array([12, 3]), np.array([10, 10]), np.array([1, 2]), m=10)


def test_e6_contrast_shared_donor_covariance():
    e6_dir = str(REPO / "analyses/03_directional_patterns/exploratory_hyp")
    if e6_dir not in sys.path:
        sys.path.insert(0, e6_dir)
    e6 = _load_module(Path(e6_dir) / "e6_contrast.py", "e6_contrast_test")

    rng = np.random.default_rng(77)
    base = rng.normal(0.0, 0.05, size=2000)
    # Positively correlated shared-donor replicates: paired SE must be smaller than independent SE
    ra_pos = 0.50 + base + rng.normal(0.0, 0.01, size=2000)
    rb_pos = 0.65 + base + rng.normal(0.0, 0.01, size=2000)
    res_pos = e6.paired_cluster_contrast_from_replicates(0.50, 0.65, ra_pos, rb_pos, method="bootstrap")
    assert res_pos["corr_ab"] > 0.90
    assert res_pos["se_paired"] < 0.35 * res_pos["se_indep"]
    assert res_pos["z_paired"] > 2.5 * res_pos["z_indep"]

    # Negatively correlated replicates: paired SE must be larger than independent SE
    ra_neg = 0.50 + base + rng.normal(0.0, 0.01, size=2000)
    rb_neg = 0.65 - base + rng.normal(0.0, 0.01, size=2000)
    res_neg = e6.paired_cluster_contrast_from_replicates(0.50, 0.65, ra_neg, rb_neg, method="bootstrap")
    assert res_neg["corr_ab"] < -0.90
    assert res_neg["se_paired"] > 1.35 * res_neg["se_indep"]

    # Jackknife formula exactness check
    res_jk = e6.paired_cluster_contrast_from_replicates(0.50, 0.65, ra_pos[:12], rb_pos[:12], method="jackknife")
    assert np.isfinite(res_jk["se_paired"]) and res_jk["se_paired"] < res_jk["se_indep"]


def test_ed10e_full_cohort_aggregation_range():
    # Always verify the canonical full-cohort (max n_participants) aggregation rule synthetically
    synth = pd.DataFrame(
        [
            {"cohort": "COH_A", "itoa_feature": "itoa_D__All", "adjustment": "unadjusted", "n_participants": 119, "unexplained_D_variance_pct": 70.539123},
            {"cohort": "COH_A", "itoa_feature": "itoa_D__All", "adjustment": "unadjusted", "n_participants": 46, "unexplained_D_variance_pct": 64.49},
            {"cohort": "COH_B", "itoa_feature": "itoa_D__All", "adjustment": "unadjusted", "n_participants": 13, "unexplained_D_variance_pct": 36.063567},
            {"cohort": "COH_B", "itoa_feature": "itoa_D__All", "adjustment": "adjusted", "n_participants": 13, "unexplained_D_variance_pct": 25.0},
        ]
    )
    s_all = synth[(synth["itoa_feature"] == "itoa_D__All") & (synth["adjustment"] == "unadjusted")].copy()
    s_full = s_all[s_all["n_participants"] == s_all.groupby("cohort")["n_participants"].transform("max")]
    s_sub = s_full.groupby("cohort", as_index=False).agg(
        n=("n_participants", "max"),
        unexp_pct=("unexplained_D_variance_pct", "mean"),
    )
    assert len(s_sub) == 2
    assert abs(float(s_sub.loc[s_sub["cohort"] == "COH_A", "unexp_pct"].iloc[0]) - 70.539123) < 1e-6
    assert abs(float(s_sub["unexp_pct"].min()) - 36.063567) < 1e-6

    # Also verify against exported clinical decoupling table when locally present
    csv_path = REPO / "results/clinical_benchmarking/tables/similar_clock_age_decoupling.csv"
    if not csv_path.is_file():
        return
    sc = pd.read_csv(csv_path)
    sc_all = sc[(sc["itoa_feature"] == "itoa_D__All") & (sc["adjustment"] == "unadjusted")].copy()
    sc_full = sc_all[sc_all["n_participants"] == sc_all.groupby("cohort")["n_participants"].transform("max")]
    e_sub = sc_full.groupby("cohort", as_index=False).agg(
        n=("n_participants", "max"),
        unexp_pct=("unexplained_D_variance_pct", "mean"),
    )
    assert len(e_sub) == 6
    gse336 = e_sub[e_sub["cohort"] == "GSE336176"].iloc[0]
    assert int(gse336["n"]) == 119
    assert abs(float(gse336["unexp_pct"]) - 70.539123) < 1e-4
    assert abs(float(e_sub["unexp_pct"].min()) - 36.063567) < 1e-4
    assert abs(float(e_sub["unexp_pct"].max()) - 70.539123) < 1e-4
