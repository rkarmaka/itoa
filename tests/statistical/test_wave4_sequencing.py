"""Unit tests for Wave 4 pure float64 sequencing & single-cell joint-organization statistics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import digamma

from itoa.statistics.readlevel_joint import (
    _grassberger_g_table,
    block_joint_metrics,
    compare_chromatin_joint_organization,
    compare_genotype_joint_organization,
    grassberger_entropy_bits,
    select_r2_exemplar_pair,
    subsample_and_score_blocks,
)
from itoa.statistics.sequencing_claims import (
    count_continuous_itoa,
    count_group_itoa,
    evaluate_cg_ca_coupling_age,
    exact_signflip_p,
    longitudinal_within_person_itoa,
    regress_scalar_age_hc3,
    replicate_technical_variance_audit,
)


def test_grassberger_recurrence_and_joint_identities():
    """Grassberger G_n matches exact integral to <1e-12; H_joint = S_marg - TC holds identically."""
    G = _grassberger_g_table(32)
    for n in (1, 2, 3, 4, 5, 8, 15, 24, 32):
        exact = float(digamma(n) + ((-1) ** n) * quad(lambda t: (t ** (n - 1)) / (t + 1.0), 0.0, 1.0)[0])
        assert abs(G[n] - exact) < 1e-12

    # C2 regression: monomorphic 5-CpG blocks at odd d=15 and even d=10 must have exact 0.0 Grassberger H and TC
    for d_mono in (10, 15):
        m_zero = block_joint_metrics(np.zeros((d_mono, 5), dtype=np.int8))
        assert m_zero['H_joint_grassberger'] == 0.0
        assert m_zero['S_marg_grassberger'] == 0.0
        assert m_zero['TC_grassberger'] == 0.0
        assert grassberger_entropy_bits(np.array([d_mono])) == 0.0

    # All-or-none 5-CpG block: 16 all-0 and 16 all-1 -> H_joint = 1 bit, S_marg = 5 bits, TC = 4 bits (plug-in)
    M_aon = np.vstack([np.zeros((16, 5), dtype=np.int8), np.ones((16, 5), dtype=np.int8)])
    m_aon = block_joint_metrics(M_aon, n_perm=200, seed=7)
    assert abs(m_aon['H_joint_plugin'] - 1.0) < 1e-12
    assert abs(m_aon['S_marg_plugin'] - 5.0) < 1e-12
    assert abs(m_aon['TC_plugin'] - 4.0) < 1e-12
    assert abs(m_aon['S_marg_grassberger'] - m_aon['H_joint_grassberger'] - m_aon['TC_grassberger']) < 1e-12
    assert m_aon['TC_perm_p'] < 0.01

    # Independent 5-CpG block at p=0.5 -> TC_excess ~ 0 and perm p not extreme
    rng = np.random.default_rng(123)
    M_ind = rng.integers(0, 2, size=(64, 5), dtype=np.int8)
    m_ind = block_joint_metrics(M_ind, n_perm=200, seed=9)
    assert abs(m_ind['S_marg_plugin'] - m_ind['H_joint_plugin'] - m_ind['TC_plugin']) < 1e-12
    assert m_ind['TC_plugin'] < 1.0
    assert m_ind['TC_perm_p'] > 0.05


def test_r1_marginal_matched_chromatin_contrast_and_r2_exemplar():
    """Synthetic R1: Polycomb blocks (independent) vs TssA blocks (all-or-none) at identical mean_beta."""
    rng = np.random.default_rng(42)
    blocks = []
    meta_rows = []
    for i in range(60):
        p = rng.uniform(0.35, 0.65)
        # Active TSS: strongly coordinated (all-or-none)
        n1 = int(round(20 * p))
        M_act = np.vstack([np.ones((n1, 5), dtype=np.int8), np.zeros((20 - n1, 5), dtype=np.int8)])
        blocks.append(M_act)
        meta_rows.append({'block_id': f'act_{i}', 'state': '1_TssA'})
        # Polycomb: independent CpGs at the exact same marginal probability p
        M_pcg = (rng.random((20, 5)) < p).astype(np.int8)
        blocks.append(M_pcg)
        meta_rows.append({'block_id': f'pcg_{i}', 'state': '13_ReprPC'})

    scored = subsample_and_score_blocks(blocks, target_depth=15, seed=11)
    bdf = pd.concat([pd.DataFrame(meta_rows).reset_index(drop=True), scored.reset_index(drop=True)], axis=1)

    state_df, contrasts_df = compare_chromatin_joint_organization(bdf, n_boot=200, seed=13)
    assert set(state_df['state']) == {'1_TssA', '13_ReprPC'}

    c_tc = contrasts_df[
        (contrasts_df['contrast'] == 'ReprPC_minus_1_TssA')
        & (contrasts_df['design'] == 'marginal_matched')
        & (contrasts_df['quantity'] == 'TC')
        & (contrasts_df['estimator'] == 'grassberger')
    ].iloc[0]
    c_hj = contrasts_df[
        (contrasts_df['contrast'] == 'ReprPC_minus_1_TssA')
        & (contrasts_df['design'] == 'marginal_matched')
        & (contrasts_df['quantity'] == 'H_joint')
        & (contrasts_df['estimator'] == 'grassberger')
    ].iloc[0]
    assert c_tc['ci_high'] < -1.0  # Polycomb has much lower TC than active TSS at matched marginal beta
    assert c_hj['ci_low'] > 1.0    # Polycomb has much higher H_joint

    pair = select_r2_exemplar_pair(bdf)
    assert pair is not None and pair['tc_gap_plugin'] > 1.5

    # Genotype paired comparison detects hypomethylation shift cleanly
    bdf_mut = bdf.copy()
    bdf_mut['mean_beta'] = np.clip(bdf_mut['mean_beta'] - 0.10, 0.0, 1.0)
    gcomp = compare_genotype_joint_organization(bdf, bdf_mut, n_boot=100, seed=5)
    all_b = gcomp[(gcomp['state'] == 'All') & (gcomp['quantity'] == 'mean_beta')].iloc[0]
    assert all_b['ci_high'] < -0.05


def test_longitudinal_within_person_itoa_unbiased_binomial_subtraction():
    """Exact identity D_raw = B_raw + N_raw and unbiased binomial noise subtraction under null & drift."""
    rng = np.random.default_rng(2026)
    M, J = 10, 6000
    ages_y = np.linspace(25.0, 55.0, M)
    ages_o = ages_y + 15.0  # 1.5 decades follow-up

    # Case 1: Pure binomial read noise (zero true longitudinal change) -> D_long_corr ~ 0, B_c ~ 0, N_c ~ 0
    true_p = rng.uniform(0.15, 0.85, size=(M, J))
    n_y = rng.integers(10, 25, size=(M, J))
    n_o = rng.integers(10, 25, size=(M, J))
    k_y = rng.binomial(n_y, true_p)
    k_o = rng.binomial(n_o, true_p)
    res_null = longitudinal_within_person_itoa(k_y, n_y, k_o, n_o, ages_y, ages_o, n_boot=100, seed=1)
    s0 = res_null['summary']
    assert abs(s0['identity_residual']) < 1e-14
    assert s0['D_long_raw'] > 0.015       # Substantial raw read noise (~2 * p(1-p)/16)
    assert abs(s0['D_long_corr']) < 0.002  # Unbiasedly subtracted to ~0!
    assert abs(s0['B_c_long']) < 0.001
    assert abs(s0['N_c_long']) < 0.002

    # Case 2: True shared longitudinal drift (+0.05 per 1.5 dec on half of sites) + donor-specific divergence
    shared_shift = rng.normal(0.0, 0.04, size=(1, J))
    donor_shift = rng.normal(0.0, 0.03, size=(M, J))
    p_y = np.clip(rng.uniform(0.25, 0.75, size=(1, J)) + rng.normal(0.0, 0.02, size=(M, J)), 0.05, 0.95)
    p_o = np.clip(p_y + shared_shift + donor_shift, 0.02, 0.98)
    k_y2 = rng.binomial(n_y, p_y)
    k_o2 = rng.binomial(n_o, p_o)
    res_sig = longitudinal_within_person_itoa(k_y2, n_y, k_o2, n_o, ages_y, ages_o, n_boot=150, seed=2)
    s1 = res_sig['summary']
    assert abs(s1['identity_residual']) < 1e-14
    assert s1['D_long_corr'] > 0.0018
    assert s1['D_long_corr_signflip_p'] < 0.01
    assert s1['B_c_long_ci'][0] > 0.0
    assert s1['N_c_long_ci'][0] > 0.0
    # True systematic share ~ 0.04^2 / (0.04^2 + 0.03^2) = 16/25 = 0.64
    assert 0.45 < s1['systematic_share_long'] < 0.85


def test_count_group_and_continuous_and_replicate_audit():
    """Count-preserving group (GSE104405), continuous (GSE110728), and replicate-pair audit behave cleanly."""
    rng = np.random.default_rng(99)
    J = 1500
    base_q = rng.uniform(0.05, 0.95, J)
    prc2 = np.arange(J) < 300
    tssa = (np.arange(J) >= 300) & (np.arange(J) < 600)
    base_q[prc2] = rng.uniform(0.03, 0.15, int(prc2.sum()))
    base_q[tssa] = rng.uniform(0.03, 0.15, int(tssa.sum()))
    masks = {'All': np.ones(J, dtype=bool), 'PRC2_Strong': prc2, 'Active_TSS': tssa}

    # Two-group test (7 young vs 5 old): PRC2 gains +0.06 + extra dispersion in old
    n_y = rng.integers(30, 80, size=(7, J))
    n_o = rng.integers(30, 80, size=(5, J))
    p_y = np.clip(base_q[None, :] + rng.normal(0.0, 0.01, (7, J)), 0.01, 0.99)
    shift = np.where(prc2, 0.06, 0.0)
    sd_o = np.where(prc2, 0.04, 0.01)
    p_o = np.clip(base_q[None, :] + shift[None, :] + rng.normal(0.0, 1.0, (5, J)) * sd_o[None, :], 0.01, 0.99)
    k_y = rng.binomial(n_y, p_y)
    k_o = rng.binomial(n_o, p_o)

    g_res = count_group_itoa(k_o, n_o, k_y, n_y, masks, eq_depth=15, n_boot=150, seed=3)
    c3 = g_res['contrasts'][g_res['contrasts']['claim'] == 'C3_compartment'].iloc[0]
    c4 = g_res['contrasts'][g_res['contrasts']['claim'] == 'C4'].iloc[0]
    assert c3['ci_low'] > 0.0
    assert c4['ci_low'] > 0.03

    # Continuous test (30 donors ages 50..90, youngest 6 as ref)
    ages = np.linspace(50.0, 90.0, 30)
    dec = (ages - 50.0) / 10.0
    p_c = np.clip(base_q[None, :] + (dec[:, None] * np.where(prc2, 0.025, 0.0)[None, :]) + rng.normal(0.0, 0.01, (30, J)), 0.01, 0.99)
    n_c = rng.integers(20, 60, size=(30, J))
    k_c = rng.binomial(n_c, p_c)
    sdf = pd.DataFrame({'sample_id': [f'S{i}' for i in range(30)], 'time': ages, 'sex': ['M', 'F'] * 15})
    ref_m = np.arange(30) < 6
    c_res = count_continuous_itoa(k_c, n_c, sdf, masks, ref_mask=ref_m, covariates=['sex'], categorical=['sex'], eq_depth=15, seed=4)
    c3_sl = c_res['slopes'][(c_res['slopes']['region'] == 'PRC2_Strong_minus_Active_TSS') & (c_res['slopes']['model'] == 'adjusted')].iloc[0]
    assert c3_sl['ci_low'] > 0.0
    assert c_res['c4'].iloc[0]['ci_low'] > 0.015

    # Replicate audit: pure binomial pairs have ratio_emp_to_binom ~ 1.0
    ka = rng.binomial(40, base_q[None, :]).repeat(2, axis=0)
    kb = rng.binomial(40, np.broadcast_to(base_q, (2, J)))
    na = np.full((2, J), 40, dtype=np.int64)
    aud = replicate_technical_variance_audit(ka, na, kb, na, [{'pair_id': 'P1'}, {'pair_id': 'P2'}])
    assert len(aud) == 2
    assert 0.80 < aud['ratio_emp_to_binom'].mean() < 1.25
    assert exact_signflip_p(np.array([1.0, 1.2, 0.9, 1.1, 0.8, 1.3])) < 0.05


def test_longitudinal_midpoint_no_rtm_and_nan_ratio_ci_guard_and_coupling():
    """C10, A2, S3 regression: null longitudinal direction profile stays near 0 at high q; NaN ratio yields NaN CI; CG-CA coupling works."""
    rng = np.random.default_rng(515)
    M, J = 10, 4000
    ages_y = np.linspace(25.0, 55.0, M)
    ages_o = ages_y + 15.0
    true_p = rng.uniform(0.02, 0.98, size=(1, J))
    n_y = rng.integers(8, 16, size=(M, J))
    n_o = rng.integers(8, 16, size=(M, J))
    k_y = rng.binomial(n_y, np.broadcast_to(true_p, (M, J)))
    k_o = rng.binomial(n_o, np.broadcast_to(true_p, (M, J)))

    res = longitudinal_within_person_itoa(k_y, n_y, k_o, n_o, ages_y, ages_o, n_boot=80, seed=5)
    dp = res['direction_profile']
    # High-q bin must NOT suffer massive negative regression-to-the-mean plunge
    top = dp.iloc[-1]
    assert abs(float(top['long_slope_per_decade'])) < 0.01
    # If systematic_share_long is NaN (D_corr <= 0), CI must also be [NaN, NaN]
    s = res['summary']
    if not np.isfinite(s['systematic_share_long']):
        assert not np.isfinite(s['systematic_share_long_ci'][0])
        assert not np.isfinite(s['systematic_share_long_ci'][1])

    # A2: pure CG-CA coupling via itoa.statistics.coupling
    n_d = 20
    ages = np.linspace(55.0, 95.0, n_d)
    sdf = pd.DataFrame({'sample_id': [f'D{i}' for i in range(n_d)], 'time': ages, 'sex': ['M', 'F'] * 10})
    tile_map = {}
    for i in range(n_d):
        cg_p = rng.uniform(0.1, 0.9, 200)
        ca_p = np.clip(0.02 + (0.04 + 0.015 * (ages[i] - 55.0) / 10.0) * cg_p, 0.005, 0.5)
        cg_m = rng.binomial(40, cg_p)
        ca_m = rng.binomial(40, ca_p)
        tile_map[f'D{i}'] = (cg_m, 40 - cg_m, ca_m, 40 - ca_m)
    cp = evaluate_cg_ca_coupling_age(tile_map, sdf, covariates=['sex'], categorical=['sex'], n_boot=100, seed=7)
    assert cp['summary']['n_donors'] == n_d
    assert cp['summary']['mean_coupling_slope'] > 0.0
    assert cp['summary']['hc3_slope_adjusted']['slope_per_decade'] > 0.0

    # S3: unit-leverage covariate column causes regress_scalar_age_hc3 to skip cleanly rather than divide by zero
    sdf_lev = sdf.copy()
    sdf_lev['outcome'] = ages * 0.01 + rng.normal(0.0, 0.01, n_d)
    sdf_lev['singleton'] = ['rare'] + ['common'] * (n_d - 1)
    assert regress_scalar_age_hc3(sdf_lev, 'outcome', covariates=['singleton'], categorical=['singleton']) is None
