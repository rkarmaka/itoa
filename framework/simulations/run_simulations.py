#!/usr/bin/env python3
"""Lightweight deterministic verification of core ITOA mathematical identities & synthetic calibration.

Writes outputs ONLY to --out-dir (default: validation_outputs/simulations), never touching preserved results/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from itoa.core.metrics import cohort, entropy, heterogeneity_approximation, power_db
from itoa.core.stochastic import asymmetric, symmetric
from itoa.statistics.count_framework import information as count_information
from itoa.statistics.count_framework import quadratic as count_quadratic
from itoa.statistics.framework import direct_decomposition, total_correlation


def run_checks() -> dict:
    rng = np.random.default_rng(20261227)
    # 1. Exact quadratic, KL compensation, and entropy chain-rule identities
    P = rng.uniform(0.05, 0.95, size=(40, 2000))
    q = rng.uniform(0.05, 0.95, size=2000)
    c = cohort(P, q)
    d = direct_decomposition(P, q)
    quad_res = float(np.max(np.abs(c["total_distortion"] - (c["drift"] + c["individual_dispersion"]))))
    kl_res = float(np.max(np.abs(d["KL_obs_ref"] - (d["KL_mu_ref"] + d["I_exact"]))))
    ent_res = float(np.max(np.abs(c["pooled_entropy"] - (c["within_donor_entropy"] + c["information_heterogeneity"]))))

    # 2. Decibel doubling landmark
    db_double = float(power_db(2.0, 1.0))

    # 3. Bernoulli variance-to-MI second-order approximation
    # Check close agreement for concentrated distributions around interior mean
    P_conc = np.clip(0.5 + rng.normal(0.0, 0.03, size=(50, 1000)), 0.01, 0.99)
    d_conc = direct_decomposition(P_conc, np.full(1000, 0.5))
    approx_conc = heterogeneity_approximation(P_conc)
    rel_err_conc = float(np.median(np.abs(approx_conc - d_conc["I_exact"]) / np.maximum(d_conc["I_exact"], 1e-12)))

    # 4. Symmetric vs asymmetric channel equilibria (Eq. 7)
    p_sym = float(symmetric(0.1, rate=0.05, time=200.0))
    p_asym = float(asymmetric(0.9, k01=0.01, k10=0.04, time=200.0))

    # 5. Balanced BSC historical information retention (Eq. 9)
    bsc_e0 = float(1.0 - entropy(0.0))
    bsc_e05 = float(1.0 - entropy(0.5))
    bsc_e1 = float(1.0 - entropy(1.0))

    # 6. Total correlation on 5-CpG fragments (Eq. 8): identical vs independent molecules
    perfect_reads = np.vstack([np.zeros((20, 5), dtype=int), np.ones((20, 5), dtype=int)])
    tc_perfect = total_correlation(perfect_reads, estimator="plugin")

    # 7. Count-preserving binomial read-variance subtraction
    k_ref = rng.binomial(20, 0.3, size=(4, 500))
    n_ref = np.full_like(k_ref, 20)
    k_eval = rng.binomial(20, 0.45, size=(6, 500))
    n_eval = np.full_like(k_eval, 20)
    cq = count_quadratic(k_eval, n_eval, k_ref, n_ref)
    q_est = np.clip((k_ref / n_ref).mean(axis=0), 1e-6, 1.0 - 1e-6)
    ci = count_information(k_eval, n_eval, q_est)
    count_kl_res = float(np.max(np.abs(ci["KL_residual"])))

    summary = {
        "quad_identity_residual": quad_res,
        "kl_compensation_residual": kl_res,
        "entropy_chain_residual": ent_res,
        "db_doubling_value": db_double,
        "concentrated_mi_approx_median_rel_err": rel_err_conc,
        "symmetric_channel_long_time_limit": p_sym,
        "asymmetric_channel_long_time_limit": p_asym,
        "bsc_I_at_e0": bsc_e0,
        "bsc_I_at_e05": bsc_e05,
        "bsc_I_at_e1_inversion": bsc_e1,
        "perfect_5cpg_H_joint": float(tc_perfect["H_joint"]),
        "perfect_5cpg_TC": float(tc_perfect["TC"]),
        "count_quadratic_D_mean": float(np.mean(cq["D"])),
        "count_quadratic_B_c_mean": float(np.mean(cq["B_c"])),
        "count_quadratic_N_c_mean": float(np.mean(cq["N_c"])),
        "count_kl_residual": count_kl_res,
        "all_passed": (
            quad_res < 1e-14
            and kl_res < 1e-14
            and ent_res < 1e-14
            and abs(db_double - 3.010299956639812) < 1e-12
            and rel_err_conc < 0.02
            and abs(p_sym - 0.5) < 1e-3
            and abs(p_asym - 0.2) < 1e-3
            and bsc_e0 == 1.0
            and bsc_e05 == 0.0
            and bsc_e1 == 1.0
            and abs(tc_perfect["TC"] - 4.0) < 1e-12
            and count_kl_res < 1e-12
        ),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("validation_outputs/simulations"))
    args = ap.parse_args()
    res = run_checks()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "simulation_identity_check.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    if not res["all_passed"]:
        raise SystemExit("One or more mathematical simulation checks failed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
