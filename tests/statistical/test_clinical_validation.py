"""Unit and synthetic validation tests for src/itoa/clinical/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itoa.clinical import clocks, deconvolution, itoa_metrics, modeling

ROOT = Path(__file__).resolve().parents[2]
BIOLEARN_DATA = ROOT / "data" / "annotations" / "clocks_clinical" / "biolearn" / "biolearn" / "data"


def test_cohort_decomposition_exact_identities_and_unbiased_drift():
    rng = np.random.default_rng(42)
    P_ref = rng.uniform(0.05, 0.95, size=(30, 500))
    P_eval = np.clip(P_ref.mean(0)[None, :] + 0.04 + rng.normal(0.0, 0.05, size=(40, 500)), 0.0, 1.0)
    res = itoa_metrics.cohort_decomposition(P_eval, P_ref, epsilon=1e-6)
    assert res["max_quad_residual"] < 1e-13
    assert res["max_kl_residual"] < 1e-13
    assert res["max_entropy_residual"] < 1e-13
    assert abs(res["D"] - (res["B"] + res["N"])) < 1e-13
    assert abs(res["KL_obs"] - (res["KL_mu"] + res["I_MS"])) < 1e-13
    assert abs(res["H_pooled"] - (res["H_within"] + res["I_MS"])) < 1e-13
    # Under pure null (identical distribution for ref and eval), E[Bc] ~ 0 (and negative values allowed!)
    bc_vals = []
    for s in range(60):
        r2 = np.random.default_rng(100 + s)
        base = r2.uniform(0.1, 0.9, size=(1, 200))
        a = np.clip(base + r2.normal(0.0, 0.06, size=(15, 200)), 0.0, 1.0)
        b = np.clip(base + r2.normal(0.0, 0.06, size=(15, 200)), 0.0, 1.0)
        bc_vals.append(itoa_metrics.cohort_decomposition(a, b)["Bc"])
    assert abs(float(np.mean(bc_vals))) < 5e-4
    assert any(v < 0.0 for v in bc_vals)


def test_paired_cohort_bootstrap_db_doubling_landmark():
    rng = np.random.default_rng(7)
    q = rng.uniform(0.2, 0.8, size=(1, 120))
    P_ref = np.repeat(q, 20, axis=0)
    # Exact doubling of squared departure: pre offset = 0.05, post offset = 0.05 * sqrt(2)
    P_pre = np.clip(q + 0.05 + rng.normal(0.0, 1e-4, size=(25, 120)), 0.0, 1.0)
    P_post = np.clip(q + 0.05 * np.sqrt(2.0) + rng.normal(0.0, 1e-4, size=(25, 120)), 0.0, 1.0)
    regions = {"All": np.arange(120, dtype=np.int64), "Sub": np.arange(60, dtype=np.int64)}
    df, residuals = itoa_metrics.paired_cohort_decomposition_bootstrap(
        P_pre, P_post, P_ref, regions, n_boot=40, seed=123
    )
    assert residuals["max_quad_residual"] < 1e-12
    assert residuals["max_kl_residual"] < 1e-12
    ld = df[(df["region"] == "All") & (df["metric"] == "L_D_db")]["estimate"].iloc[0]
    assert abs(ld - 10.0 * np.log10(2.0)) < 0.05


def test_sample_level_itoa_matches_direct_core():
    rng = np.random.default_rng(9)
    P = rng.uniform(0.01, 0.99, size=(10, 200))
    P[0, 0] = 0.0
    P[1, 1] = 1.0  # exact boundaries must work without error
    q = rng.uniform(0.05, 0.95, size=200)
    regions = {"All": np.arange(200), "Half": np.arange(100)}
    df = itoa_metrics.sample_level_itoa_metrics(
        P, q, regions, ref_q1=np.full(200, 0.2), ref_q3=np.full(200, 0.8), ref_sd=np.full(200, 0.05)
    )
    expected_D = np.mean((P - q[None, :]) ** 2, axis=1)
    assert np.allclose(df["D__All"].to_numpy(), expected_D, atol=1e-13)
    assert np.isfinite(df["H__All"]).all()
    assert np.isfinite(df["JSD__All"]).all()
    assert np.isfinite(df["KL_rev__All"]).all()


def test_simplex_qp_deconvolution_exact_recovery():
    rng = np.random.default_rng(11)
    R = rng.uniform(0.05, 0.95, size=(300, 6))
    w_true = np.array([0.55, 0.15, 0.10, 0.05, 0.05, 0.10], dtype=np.float64)
    y = R @ w_true
    w_hat = deconvolution.solve_simplex_qp(R, y)
    assert np.all(w_hat >= -1e-12)
    assert abs(w_hat.sum() - 1.0) < 1e-10
    assert np.max(np.abs(w_hat - w_true)) < 1e-6


def test_clock_anti_trafo_and_synthetic_linearity():
    assert abs(float(clocks.anti_trafo(0.0)) - 20.0) < 1e-12
    assert abs(float(clocks.anti_trafo(1.0)) - 41.0) < 1e-12
    assert float(clocks.anti_trafo(-1.0)) < 20.0
    if BIOLEARN_DATA.exists():
        cpg_sets = clocks.clock_cpg_sets(BIOLEARN_DATA)
        assert len(cpg_sets["Horvath1"]) == 353
        assert len(cpg_sets["Hannum"]) == 71
        assert len(cpg_sets["Horvath2"]) == 391
        assert len(cpg_sets["PhenoAge"]) == 513
        assert len(cpg_sets["DunedinPACE"]) == 173
        assert len(cpg_sets["Clock_Union"]) > 2000


def test_grouped_cv_zero_leakage_null_and_signal_recovery():
    rng = np.random.default_rng(2026)
    n_subj = 60
    # 2 visits per participant
    subj = np.repeat([f"P{i:03d}" for i in range(n_subj)], 2)
    age = np.repeat(rng.uniform(40, 75, size=n_subj), 2)
    clock_sig = age + rng.normal(0, 3.0, size=2 * n_subj)
    itoa_sig = np.repeat(rng.normal(0, 1.0, size=n_subj), 2) + rng.normal(0, 0.2, size=2 * n_subj)
    # 1. Verify group folds have zero participant leakage
    folds = modeling.make_group_folds(subj, 5, np.random.default_rng(1))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(subj)), te)
        assert set(subj[tr]).isdisjoint(set(subj[te]))
    # 2. Synthetic signal where ITOA adds true clinical variance beyond age + clock
    y_sig = 0.5 * age + 1.8 * itoa_sig + rng.normal(0, 0.8, size=2 * n_subj)
    df = pd.DataFrame({"pid": subj, "age": age, "clk": clock_sig, "itoa": itoa_sig, "y_sig": y_sig})
    res_sig = modeling.evaluate_nested_models_grouped_cv(
        df, "y_sig", "pid",
        {"M0": ["age"], "M1": ["age", "clk"], "M2": ["age", "itoa"], "M3": ["age", "clk", "itoa"]},
        task="regression", n_splits=5, n_repeats=5, n_boot=200, seed=42,
    )
    assert res_sig["contrasts"]["M3_minus_M1"]["delta_r2"] > 0.05
    assert res_sig["contrasts"]["M3_minus_M1"]["ci_low"] > 0.0
    # 3. Synthetic pure noise ITOA must NOT produce spurious positive gain
    df["itoa_noise"] = rng.normal(0, 1.0, size=2 * n_subj)
    df["y_null"] = 0.5 * age + 0.5 * clock_sig + rng.normal(0, 2.0, size=2 * n_subj)
    res_null = modeling.evaluate_nested_models_grouped_cv(
        df, "y_null", "pid",
        {"M0": ["age"], "M1": ["age", "clk"], "M2": ["age", "itoa_noise"], "M3": ["age", "clk", "itoa_noise"]},
        task="regression", n_splits=5, n_repeats=5, n_boot=200, seed=42,
    )
    assert res_null["contrasts"]["M3_minus_M1"]["delta_r2"] < 0.02
    assert res_null["contrasts"]["M3_minus_M1"]["ci_low"] <= 0.0


def test_discordance_classifier_all_five_states():
    assert modeling.classify_discordance(0.45, (0.15, 0.75), {"Horvath1": (-0.02, -0.2, 0.16), "DunedinPACE": (-0.05, -0.25, 0.15)}) == "1_Clinical_Improved_Clocks_Null"
    assert modeling.classify_discordance(0.05, (-0.15, 0.25), {"DunedinPACE": (-0.45, -0.7, -0.2)}) == "2_Clocks_Improved_Clinical_Null"
    assert modeling.classify_discordance(0.40, (0.10, 0.70), {"Horvath1": (0.02, -0.1, 0.15), "PhenoAge": (-0.45, -0.7, -0.2)}) == "3_Clinical_Improved_Conflicting_Clocks"
    assert modeling.classify_discordance(0.45, (0.15, 0.75), {"Horvath1": (-0.30, -0.5, -0.1), "DunedinPACE": (-0.35, -0.55, -0.15)}) == "4_Concordant_Improvement"
    assert modeling.classify_discordance(0.05, (-0.2, 0.3), {"Horvath1": (0.02, -0.2, 0.24)}) == "5_Neither_Improved"


def test_within_participant_movement_projection_identity():
    rng = np.random.default_rng(77)
    q = rng.uniform(0.1, 0.9, size=400)
    p_pre = rng.uniform(0.05, 0.95, size=(20, 400))
    p_post = rng.uniform(0.05, 0.95, size=(20, 400))
    d_pre = np.mean((p_pre - q[None, :]) ** 2, axis=1)
    d_post = np.mean((p_post - q[None, :]) ** 2, axis=1)
    dp = p_post - p_pre
    move_sq = np.mean(dp ** 2, axis=1)
    proj_to_ref = np.mean(dp * (q[None, :] - p_pre), axis=1)
    assert np.allclose(d_post - d_pre, move_sq - 2.0 * proj_to_ref, atol=1e-13)


def test_design_lock_and_clinical_results_integrity():
    import hashlib
    import json

    out_dir = ROOT / "results" / "clinical_benchmarking"
    lock_path = out_dir / "design_lock.json"
    res_path = out_dir / "results.json"
    if not lock_path.exists() or not res_path.exists():
        pytest.skip("clinical validation artifacts not present")
    lock = json.loads(lock_path.read_text())
    for rel, info in lock["files"].items():
        mapped = rel.replace("results/clinical_validation/", "results/clinical_benchmarking/")
        actual = hashlib.sha256((ROOT / mapped).read_bytes()).hexdigest()
        assert actual == info["sha256"], f"Frozen file modified: {rel}"
    res = json.loads(res_path.read_text())
    assert res["design_lock_sha256"] == lock["files"]["results/clinical_validation/DESIGN.md"]["sha256"]
    assert res["molecular_coverage_H1"]["max_quad_identity_residual"] < 1e-12
    assert res["molecular_coverage_H1"]["max_kl_identity_residual"] < 1e-12
    assert all(v < 0.02 for v in res["primary_clinical_validation_H3"]["permutation_null_means"])
