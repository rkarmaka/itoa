"""Unit tests for Phase 2 declarative Study Configs, contrast mathematics, and study runner."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from itoa.paths import load_paths
from itoa.provenance import sha256_file
from itoa.statistics.study_contrasts import (
    band_contrast_bootstrap,
    classify_c5_not_stable,
    classify_replication,
    covariate_standardize_band_betas,
    direct_regional_contrasts,
    paired_band_contrast_bootstrap,
    paired_population_contrast,
    scale_benchmark_for_span,
    scale_composite_dD_benchmark,
    span_scaling_factor,
)
from itoa.studies import (
    StudyConfigError,
    check_study_design,
    run_study,
    select_reference_ids,
    validate_study_config,
)


def test_classify_replication_four_states():
    assert classify_replication(4.0, 2.0, 6.0, 4.82) == 'replicated'
    assert classify_replication(-2.0, -3.5, -0.5, 4.82) == 'contradicted'
    assert classify_replication(0.5, -0.5, 1.5, 4.82) == 'attenuated_or_null'
    assert classify_replication(2.5, -1.0, 6.0, 4.82) == 'uninformative'
    assert classify_replication(np.nan, 0.0, 1.0, 4.82) == 'not_estimable'
    # Null benchmark (E4: 0.0)
    assert classify_replication(0.1, -0.5, 0.7, 0.0) == 'replicated'
    assert classify_replication(1.2, 0.4, 2.0, 0.0) == 'contradicted'


def test_reference_selection_all_four_rules():
    s = pd.DataFrame({
        'time': [20, 25, 30, 40, 46, 48, 52, 60, 70, 80],
        'disease': ['control', 'control', 'RA', 'control', 'control', 'control', 'RA', 'control', 'RA', 'control'],
    }, index=[f'S{i}' for i in range(10)])

    ids1, info1 = select_reference_ids(s, {'rule': 'age_below', 'max_age_exclusive': 45, 'filter': {'column': 'disease', 'equals': 'control'}})
    assert ids1 == ['S0', 'S1', 'S3'] and info1['max_age'] == 40.0

    ids2, info2 = select_reference_ids(s, {'rule': 'youngest_fraction', 'fraction': 0.25, 'min_n': 3, 'max_age_guard': 45})
    assert ids2 == ['S0', 'S1', 'S2'] and info2['max_age'] == 30.0
    with pytest.raises(StudyConfigError, match='max_age_guard'):
        select_reference_ids(s, {'rule': 'youngest_fraction', 'fraction': 0.8, 'min_n': 2, 'max_age_guard': 45})

    ids3, _ = select_reference_ids(s, {'rule': 'age_band_split', 'baseline': [45, 55], 'fraction': 0.7, 'seed': 42})
    assert len(ids3) == 2 and set(ids3) <= {'S4', 'S5', 'S6'}

    ids4, _ = select_reference_ids(s, {'rule': 'explicit_ids', 'sample_ids': ['S0', 'S3']})
    assert ids4 == ['S0', 'S3']


def test_band_contrast_bootstrap_exact_identities():
    rng = np.random.default_rng(7)
    # 30 donors (10 ref, 10 young, 10 old) x 40 probes across 2 compartments
    q_true = rng.uniform(0.05, 0.95, size=40)
    ref = np.clip(q_true + rng.normal(0, 0.02, size=(10, 40)), 0.001, 0.999)
    young = np.clip(q_true + rng.normal(0, 0.03, size=(10, 40)), 0.001, 0.999)
    old = np.clip(q_true + 0.03 + rng.normal(0, 0.09, size=(10, 40)), 0.001, 0.999)
    beta = np.vstack([ref, young, old])
    groups = {'All': np.arange(40), 'Active_TSS': np.arange(20), 'PRC2_Strong': np.arange(20, 40)}

    df, res = band_contrast_bootstrap(
        beta, np.arange(10), np.arange(10, 20), np.arange(20, 30), groups,
        contrast_name='mesa_band', epsilon=1e-6, n_boot=60, seed=11,
    )
    assert res['max_quadratic_residual'] < 1e-12
    assert res['max_kl_residual'] < 1e-12
    all_rows = df[df['region'] == 'All'].set_index('metric')
    # Exact D = B + N and KL_obs = KL_mu + I identities at point estimate
    assert np.isclose(all_rows.loc['D_old', 'estimate'], all_rows.loc['B_old', 'estimate'] + all_rows.loc['N_old', 'estimate'], atol=1e-12)
    assert np.isclose(all_rows.loc['KL_obs_old', 'estimate'], all_rows.loc['KL_mu_old', 'estimate'] + all_rows.loc['I_old', 'estimate'], atol=1e-12)
    # Dispersion grew dramatically in old band -> delta_D > 0 and delta_s2 > 0 with CI > 0
    assert all_rows.loc['delta_D', 'ci_low'] > 0
    assert all_rows.loc['delta_s2', 'ci_low'] > 0
    assert all_rows.loc['delta_I', 'ci_low'] > 0


def test_band_contrast_covariate_standardization_differs_across_models(tmp_path):
    """Two models with different covariates produce different band contrasts while preserving band means & exact identities."""
    rng = np.random.default_rng(42)
    n_ref, n_y, n_o, n_probes = 12, 12, 12, 60
    n_tot = n_ref + n_y + n_o
    q_true = rng.uniform(0.15, 0.85, size=n_probes)
    sex = np.array(['M' if i % 2 == 0 else 'F' for i in range(n_tot)])
    # Strong batch covariate confounded across young vs old bands + within-band batch variance
    batch = np.array(
        (['B1'] * 6 + ['B2'] * 6)
        + (['B1'] * 9 + ['B2'] * 3)
        + (['B1'] * 3 + ['B2'] * 9)
    )
    samples = pd.DataFrame({
        'time': np.concatenate([np.full(n_ref, 30.0), np.full(n_y, 50.0), np.full(n_o, 70.0)]),
        'sex': sex,
        'batch': batch,
    })

    # Generate on logit scale so batch introduces strong covariate-driven shift & variance
    from itoa.statistics.balancing import expit, logit
    L = np.tile(logit(q_true, 1e-6), (n_tot, 1))
    L[n_ref + n_y:] += 0.20  # true old-band mean shift
    L += np.where(sex == 'M', 0.15, -0.15)[:, None]
    L += np.where(batch == 'B2', 0.60, -0.60)[:, None]
    L += rng.normal(0.0, 0.08, size=(n_tot, n_probes))
    beta = expit(L)

    ref_idx = np.arange(0, n_ref, dtype=np.int64)
    y_idx = np.arange(n_ref, n_ref + n_y, dtype=np.int64)
    o_idx = np.arange(n_ref + n_y, n_tot, dtype=np.int64)
    groups = {'All': np.arange(n_probes, dtype=np.int64)}

    # Unadjusted matches no-covariates bit-for-bit
    df_raw, diag_raw = band_contrast_bootstrap(beta, ref_idx, y_idx, o_idx, groups, n_boot=40, seed=7)
    df_empty, _ = band_contrast_bootstrap(
        beta, ref_idx, y_idx, o_idx, groups, samples=samples, covariates=(), categorical=(), n_boot=40, seed=7,
    )
    assert np.array_equal(df_raw['estimate'].to_numpy(float), df_empty['estimate'].to_numpy(float))
    assert diag_raw['covariate_adjustment']['method'] == 'unadjusted'

    # Model A (sex only) vs Model B (sex + batch)
    df_sex, diag_sex = band_contrast_bootstrap(
        beta, ref_idx, y_idx, o_idx, groups,
        samples=samples, covariates=('sex',), categorical=('sex',), n_boot=40, seed=7,
    )
    df_both, diag_both = band_contrast_bootstrap(
        beta, ref_idx, y_idx, o_idx, groups,
        samples=samples, covariates=('sex', 'batch'), categorical=('sex', 'batch'), n_boot=40, seed=7,
    )

    assert diag_sex['max_quadratic_residual'] < 1e-12
    assert diag_sex['max_kl_residual'] < 1e-12
    assert diag_both['max_quadratic_residual'] < 1e-12
    assert diag_both['max_kl_residual'] < 1e-12
    assert diag_sex['covariate_adjustment']['covariates_used'] == ['sex']
    assert diag_both['covariate_adjustment']['covariates_used'] == ['sex', 'batch']
    assert df_sex['covariates_adjusted'].iloc[0] == 'sex'
    assert df_both['covariates_adjusted'].iloc[0] == 'sex,batch'

    # Models with different covariates MUST yield measurably different band contrast estimates
    m_sex = df_sex.set_index('metric')['estimate']
    m_both = df_both.set_index('metric')['estimate']
    assert abs(m_sex['delta_D'] - m_both['delta_D']) > 1e-3
    assert abs(m_sex['delta_Bc'] - m_both['delta_Bc']) > 1e-3
    # Adjusting out the strong confounded batch reduces spurious old-vs-young drift and dispersion
    assert m_both['D_old'] < m_sex['D_old']

    # Verify logit-scale band means (adjusted for z_star) are preserved identically by covariate_standardize_band_betas
    beta_adj, r_loc, y_loc, o_loc, _ = covariate_standardize_band_betas(
        beta, ref_idx, y_idx, o_idx, samples, covariates=('sex', 'batch'), categorical=('sex', 'batch'),
    )
    L_adj = logit(beta_adj, 1e-6)
    # True old-minus-young logit shift was 0.20 (without batch confounding)
    emp_shift = float((L_adj[o_loc].mean(axis=0) - L_adj[y_loc].mean(axis=0)).mean())
    assert abs(emp_shift - 0.20) < 0.08

    # End-to-end study runner check: two models with different covariates produce different band_contrasts.csv
    paths = _build_phase2_synthetic_repo(tmp_path)
    study = {
        'schema': 'itoa-study-config/1',
        'id': 'syn2_cov_diff',
        'title': 'Synthetic covariate band-contrast sensitivity test',
        'standing': 'prespecified_replication',
        'standing_notes': 'Verify primary vs sensitivity_sex_only differ on band_contrasts.csv.',
        'dataset': 'SYN2',
        'populations': ['PopA'],
        'reference': {'rule': 'age_below', 'max_age_exclusive': 45, 'binary_threshold': 0.05, 'sd_max': 0.05},
        'derived_covariates': {'array_pos': {'op': 'regex_extract', 'from': 'basename', 'pattern': r'_(R\d+C\d+)_'}},
        'probe_filter': 'none',
        'cohort_width': 10,
        'analysis': {'group_by': 'region', 'epsilon': 1e-6, 'export_per_cpg': False},
        'models': {
            'primary': {'role': 'primary', 'covariates': ['Sex', 'array_pos'], 'categorical': ['Sex', 'array_pos']},
            'sensitivity_sex_only': {'role': 'sensitivity', 'covariates': ['Sex'], 'categorical': ['Sex']},
        },
        'band_contrasts': {
            'min_band_n': 5, 'n_boot': 30, 'seed': 42,
            'pairs': {'mesa_band': {'young': [45, 54], 'old': [65, 74]}},
        },
        'replication_benchmarks': {'estimands_file': 'docs/replication_plan/estimands.csv'},
    }
    (tmp_path / 'config' / 'studies' / 'syn2_cov_diff.yaml').write_text(yaml.safe_dump(study))
    run_study('syn2_cov_diff', paths=paths)
    out = tmp_path / 'results' / 'studies' / 'syn2_cov_diff'
    bc_prim = pd.read_csv(out / 'primary' / 'band_contrasts.csv').set_index(['region', 'metric'])['estimate']
    bc_sens = pd.read_csv(out / 'sensitivity_sex_only' / 'band_contrasts.csv').set_index(['region', 'metric'])['estimate']
    assert not np.allclose(bc_prim.to_numpy(float), bc_sens.to_numpy(float), atol=1e-12)


def test_dispersion_shrinkage_correction_unequal_chip_leverage_null():
    """Null simulation with unequal chip leverage across bands fails without shrinkage correction and passes with it."""
    from itoa.statistics.balancing import expit, logit

    rng = np.random.default_rng(2026)
    n_cpg = 4000
    q0 = rng.uniform(0.15, 0.85, size=n_cpg)
    L0 = logit(q0, 1e-6)
    # ref (12) and young (12) on 2 chips (C0, C1); old (12) spread across 6 chips (C0..C5, 2 donors/chip).
    # Chips overlap across bands (C0, C1) so chip is NOT confounded with band, while old carries ~10x higher leverage.
    chips = (
        ['C0'] * 6 + ['C1'] * 6
        + ['C0'] * 6 + ['C1'] * 6
        + ['C0'] * 2 + ['C1'] * 2 + ['C2'] * 2 + ['C3'] * 2 + ['C4'] * 2 + ['C5'] * 2
    )
    chip_eff = {f'C{k}': rng.normal(0.0, 0.35, size=n_cpg) for k in range(6)}
    # Identical true within-band noise SD across ref, young, old -> true delta_s2 = 0 (uncorrected fake bias ~ -18e-4)
    L = np.vstack([L0 + chip_eff[c] + rng.normal(0.0, 0.35, size=n_cpg) for c in chips])
    beta = expit(L)
    samples = pd.DataFrame({'chip': chips})
    ref_idx = np.arange(0, 12, dtype=np.int64)
    young_idx = np.arange(12, 24, dtype=np.int64)
    old_idx = np.arange(24, 36, dtype=np.int64)
    groups = {'All': np.arange(n_cpg, dtype=np.int64)}

    # Without shrinkage correction (plug-in): unequal chip leverage creates large spurious negative delta_s2
    df_uncorr, diag_uncorr = band_contrast_bootstrap(
        beta, ref_idx, young_idx, old_idx, groups,
        samples=samples, covariates=['chip'], categorical=['chip'],
        correct_dispersion_shrinkage=False, inference_method='bootstrap',
        refit_covariates_in_bootstrap=False, n_boot=0,
    )
    ds2_uncorr = float(df_uncorr.loc[df_uncorr['metric'] == 'delta_s2', 'estimate'].iloc[0])
    assert ds2_uncorr < -12e-4, f'Expected strong negative shrinkage bias without correction, got {ds2_uncorr:.3e}'
    assert bool(diag_uncorr['covariate_adjustment']['dispersion_shrinkage_corrected']) is False

    # With shrinkage correction (default): bias disappears (|delta_s2| near 0, 95% CI covers 0) and exact identities hold
    df_corr_cond, _ = band_contrast_bootstrap(
        beta, ref_idx, young_idx, old_idx, groups,
        samples=samples, covariates=['chip'], categorical=['chip'],
        correct_dispersion_shrinkage=True, inference_method='bootstrap',
        refit_covariates_in_bootstrap=False, n_boot=0,
    )
    df_corr_refit, diag_corr = band_contrast_bootstrap(
        beta, ref_idx, young_idx, old_idx, groups,
        samples=samples, covariates=['chip'], categorical=['chip'],
        correct_dispersion_shrinkage=True, inference_method='jackknife',
    )
    r_ds2 = df_corr_refit.loc[df_corr_refit['metric'] == 'delta_s2'].iloc[0]
    ds2_corr = float(r_ds2['estimate'])
    ds2_plugin = float(r_ds2['estimate_plugin'])
    dD_corr = float(df_corr_refit.loc[df_corr_refit['metric'] == 'delta_D', 'estimate'].iloc[0])
    dBc_corr = float(df_corr_refit.loc[df_corr_refit['metric'] == 'delta_Bc', 'estimate'].iloc[0])
    assert abs(ds2_plugin) < 1.5e-4, f'Shrinkage-corrected plug-in |delta_s2| should be near 0, got {ds2_plugin:.3e}'
    assert abs(ds2_corr) < 2.0e-4, f'Shrinkage-corrected JBC |delta_s2| should be near 0, got {ds2_corr:.3e}'
    assert float(r_ds2['ci_low']) <= 0.0 <= float(r_ds2['ci_high'])
    assert bool(diag_corr['covariate_adjustment']['dispersion_shrinkage_corrected']) is True
    assert bool(diag_corr['covariate_adjustment']['covariate_confounded_with_band']) is False
    assert bool(diag_corr['covariate_adjustment']['band_adjusted']) is True
    assert diag_corr['covariate_adjustment']['residual_scale_kappa']['old'] > 1.2
    assert diag_corr['max_quadratic_residual'] < 1e-12
    assert diag_corr['max_kl_residual'] < 1e-12
    assert diag_corr['max_jbc_quadratic_residual'] < 1e-12
    assert diag_corr['max_jbc_kl_residual'] < 1e-12
    assert np.isclose(dD_corr, dBc_corr + ds2_corr, rtol=0.0, atol=1e-12)
    # Plug-in estimate preserved on jackknife matches covariate_standardize_band_betas to machine precision
    assert np.allclose(
        df_corr_cond['estimate'].to_numpy(float),
        df_corr_refit['estimate_plugin'].to_numpy(float),
        atol=1e-12, rtol=0.0, equal_nan=True,
    )


def test_refit_theta_bootstrap_widens_small_cohort_cis():
    """Refitting theta_hat inside every bootstrap replicate propagates covariate-estimation uncertainty and widens CIs."""
    from itoa.statistics.balancing import expit, logit

    rng = np.random.default_rng(123)
    n_r, n_y, n_o, n_p = 10, 10, 10, 400
    n_tot = n_r + n_y + n_o
    L0 = logit(rng.uniform(0.2, 0.8, size=n_p), 1e-6)
    z_cont = np.concatenate([rng.normal(-0.8, 1.0, n_r), rng.normal(-0.5, 1.0, n_y), rng.normal(+1.2, 1.0, n_o)])
    z_cat = np.array(['B0'] * 7 + ['B1'] * 3 + ['B0'] * 6 + ['B1'] * 4 + ['B0'] * 2 + ['B1'] * 8)
    theta_cont = rng.normal(0.35, 0.25, size=n_p)
    theta_cat = rng.normal(-0.40, 0.25, size=n_p)
    age_drift = rng.normal(0.0, 0.15, size=n_p)
    L = np.empty((n_tot, n_p), dtype=np.float64)
    for i in range(n_tot):
        shift = 0.0 if i < n_r else (0.1 * age_drift if i < n_r + n_y else age_drift)
        sd = 0.28 if i < n_r + n_y else 0.36
        L[i] = L0 + shift + z_cont[i] * theta_cont + (1.0 if z_cat[i] == 'B1' else 0.0) * theta_cat + rng.normal(0, sd, n_p)
    beta = expit(L)
    samples = pd.DataFrame({'z_cont': z_cont, 'batch': z_cat})
    groups = {'All': np.arange(n_p, dtype=np.int64)}
    ref_i, y_i, o_i = np.arange(0, n_r), np.arange(n_r, n_r + n_y), np.arange(n_r + n_y, n_tot)

    df_cond, diag_cond = band_contrast_bootstrap(
        beta, ref_i, y_i, o_i, groups, samples=samples, covariates=['z_cont', 'batch'], categorical=['batch'],
        inference_method='bootstrap', refit_covariates_in_bootstrap=False, n_boot=200, seed=42,
    )
    df_refit, diag_refit = band_contrast_bootstrap(
        beta, ref_i, y_i, o_i, groups, samples=samples, covariates=['z_cont', 'batch'], categorical=['batch'],
        inference_method='bootstrap', refit_covariates_in_bootstrap=True, n_boot=200, seed=42,
    )
    assert diag_cond['bootstrap_refit']['enabled'] is False
    assert diag_refit['bootstrap_refit']['enabled'] is True
    assert diag_refit['bootstrap_refit']['n_boot_valid'] == 200
    assert 'refit-theta_hat' in str(df_refit['uncertainty'].iloc[0])

    for metric in ('delta_D', 'delta_Bc', 'delta_s2', 'delta_I'):
        rc = df_cond[df_cond['metric'] == metric].iloc[0]
        rr = df_refit[df_refit['metric'] == metric].iloc[0]
        assert np.isclose(float(rc['estimate']), float(rr['estimate']), rtol=0.0, atol=1e-12)
        w_cond = float(rc['ci_high'] - rc['ci_low'])
        w_refit = float(rr['ci_high'] - rr['ci_low'])
        assert w_refit > w_cond * 1.25, f'Expected refit CI to widen on {metric}: {w_refit:.4e} vs {w_cond:.4e}'
        assert float(rr['boot_se']) > float(rc['boot_se']) * 1.25


def test_delete_one_donor_jackknife_exactness_and_category_excess():
    """Verify delete-one-donor jackknife matches exact leave-one-out refits and works on category excesses."""
    from itoa.statistics.balancing import covariate_standardizer, expit, logit
    from itoa.statistics.study_contrasts import (
        _band_leverage_and_kappa,
        _prepare_band_covariate_design,
        _select_covariate_columns,
        _weights_matrix_from_groups,
        accumulate_weighted_band_moments_refit_jackknife,
    )
    from itoa.statistics.tier2_claims import matched_category_contrasts

    rng = np.random.default_rng(99)
    n_r, n_y, n_o, n_p = 6, 7, 8, 160
    n_tot = n_r + n_y + n_o
    L0 = logit(rng.uniform(0.15, 0.85, n_p), 1e-6)
    zc = rng.normal(0.0, 1.0, n_tot)
    # Include a 2-donor chip C2 in old to exercise both Sherman-Morrison fast path and fallback QR column re-selection
    chip = ['C0'] * 4 + ['C1'] * 2 + ['C0'] * 5 + ['C1'] * 2 + ['C0'] * 4 + ['C1'] * 2 + ['C2'] * 2
    beta = expit(L0[None, :] + zc[:, None] * rng.normal(0.2, 0.1, n_p)[None, :] + rng.normal(0.0, 0.30, (n_tot, n_p)))
    samples = pd.DataFrame({'zc': zc, 'chip': chip})
    ref_i, y_i, o_i = np.arange(0, n_r), np.arange(n_r, n_r + n_y), np.arange(n_r + n_y, n_tot)
    groups = {'All': np.arange(n_p, dtype=np.int64)}

    df_jk, diag_jk = band_contrast_bootstrap(
        beta, ref_i, y_i, o_i, groups,
        samples=samples, covariates=['zc', 'chip'], categorical=['chip'],
        inference_method='jackknife', record_bootstrap_comparison=True, n_boot=40, seed=7,
    )
    assert diag_jk['inference_method'] == 'jackknife'
    assert diag_jk['jackknife_bias_corrected'] is True
    assert diag_jk['max_jbc_quadratic_residual'] < 1e-12
    assert diag_jk['max_jbc_kl_residual'] < 1e-12
    # 2-donor chip C2 stays on the exact full-rank Sherman-Morrison path (no O(1) column-drop discontinuity)
    assert diag_jk['jackknife']['n_fast_sherman_morrison'] == n_tot
    assert diag_jk['jackknife']['n_fallback_reselect'] == 0
    assert (df_jk['inference_method'] == 'jackknife').all()
    assert {'estimate_plugin', 'ci_low_bootstrap', 'ci_high_bootstrap', 'boot_se_bootstrap'} <= set(df_jk.columns)

    # Verify exact JBC formula, ratio/dB computation from corrected components, CI centering, and <1e-12 identities
    from itoa.statistics.study_contrasts import _derived_contrast_series
    jk_idx = df_jk[df_jk['region'] == 'All'].set_index('metric')
    for m_name, row in jk_idx.iterrows():
        if np.isfinite(row['estimate']) and np.isfinite(row['ci_low']) and np.isfinite(row['ci_high']):
            assert np.isclose(0.5 * (row['ci_low'] + row['ci_high']), row['estimate'], atol=1e-14, rtol=0.0)
    assert np.isclose(jk_idx.loc['D_old', 'estimate'], jk_idx.loc['B_old', 'estimate'] + jk_idx.loc['N_old', 'estimate'], atol=1e-12, rtol=0.0)
    assert np.isclose(jk_idx.loc['D_young', 'estimate'], jk_idx.loc['B_young', 'estimate'] + jk_idx.loc['N_young', 'estimate'], atol=1e-12, rtol=0.0)
    assert np.isclose(jk_idx.loc['delta_D', 'estimate'], jk_idx.loc['delta_Bc', 'estimate'] + jk_idx.loc['delta_s2', 'estimate'], atol=1e-12, rtol=0.0)
    assert np.isclose(jk_idx.loc['KL_obs_old', 'estimate'], jk_idx.loc['KL_mu_old', 'estimate'] + jk_idx.loc['I_old', 'estimate'], atol=1e-12, rtol=0.0)
    assert np.isclose(jk_idx.loc['delta_KL_obs', 'estimate'], jk_idx.loc['delta_KL_mu', 'estimate'] + jk_idx.loc['delta_I', 'estimate'], atol=1e-12, rtol=0.0)
    assert np.isclose(
        jk_idx.loc['L_D_db', 'estimate'],
        10.0 * np.log10(jk_idx.loc['D_old', 'estimate'] / jk_idx.loc['D_young', 'estimate']),
        atol=1e-12, rtol=0.0,
    )
    assert np.isclose(
        jk_idx.loc['L_N_db', 'estimate'],
        10.0 * np.log10(jk_idx.loc['N_old', 'estimate'] / jk_idx.loc['N_young', 'estimate']),
        atol=1e-12, rtol=0.0,
    )
    if jk_idx.loc['delta_D', 'estimate'] > 0:
        assert np.isclose(
            jk_idx.loc['dispersion_share_delta', 'estimate'],
            jk_idx.loc['delta_s2', 'estimate'] / (jk_idx.loc['delta_Bc', 'estimate'] + jk_idx.loc['delta_s2', 'estimate']),
            atol=1e-14, rtol=0.0,
        )
        assert np.isclose(
            jk_idx.loc['dispersion_share_delta', 'estimate'],
            jk_idx.loc['delta_s2', 'estimate'] / jk_idx.loc['delta_D', 'estimate'],
            atol=1e-10, rtol=0.0,
        )
        assert np.isclose(
            jk_idx.loc['dispersion_share_delta', 'estimate'] + jk_idx.loc['drift_share_delta', 'estimate'],
            1.0, atol=1e-14, rtol=0.0,
        )

    # Exact verification against brute-force leave-one-out refitting across all N deletions
    prep = _prepare_band_covariate_design(ref_i, y_i, o_i, samples, covariates=['zc', 'chip'], categorical=['chip'])
    rnames, W_mat = _weights_matrix_from_groups(n_p, groups)
    means_jk, _ = accumulate_weighted_band_moments_refit_jackknife(
        beta, prep['clean_idx'], n_r, n_y, n_o, prep['G'], prep['Z'], prep['z_star'], rnames, W_mat,
    )
    der_jk = _derived_contrast_series(means_jk['All'])
    for m_check in ('delta_D', 'delta_Bc', 'delta_s2', 'delta_I'):
        arr = der_jk[m_check]
        p0 = float(arr[0])
        bias_exp = (
            (n_r - 1) * (float(arr[1:1 + n_r].mean()) - p0)
            + (n_y - 1) * (float(arr[1 + n_r:1 + n_r + n_y].mean()) - p0)
            + (n_o - 1) * (float(arr[1 + n_r + n_y:].mean()) - p0)
        )
        assert np.isclose(jk_idx.loc[m_check, 'estimate'], p0 - bias_exp, atol=1e-14, rtol=0.0)
        assert np.isclose(jk_idx.loc[m_check, 'estimate_plugin'], p0, atol=1e-14, rtol=0.0)

    # Unadjusted quadratic U-statistics have zero jackknife bias (estimate == estimate_plugin), while delta_I gets Miller-Madow correction
    beta_unadj = beta.copy()
    beta_unadj[n_r + n_y:] = np.clip(beta_unadj[n_r + n_y:] + rng.normal(0.0, 0.08, (n_o, n_p)), 0.01, 0.99)
    df_u, _ = band_contrast_bootstrap(beta_unadj, ref_i, y_i, o_i, groups, inference_method='jackknife')
    u_idx = df_u[df_u['region'] == 'All'].set_index('metric')
    for m_u in ('delta_D', 'delta_Bc', 'delta_s2'):
        assert np.isclose(u_idx.loc[m_u, 'estimate'], u_idx.loc[m_u, 'estimate_plugin'], atol=1e-14, rtol=0.0)
    assert u_idx.loc['delta_I', 'estimate'] > u_idx.loc['delta_I', 'estimate_plugin'] + 1e-4
    Z, G, z_star = prep['Z'], prep['G'], prep['z_star']
    for i in range(n_tot):
        u = np.delete(np.arange(n_tot), i)
        nr_i = n_r - (1 if i < n_r else 0)
        ny_i = n_y - (1 if n_r <= i < n_r + n_y else 0)
        no_i = n_o - (1 if i >= n_r + n_y else 0)
        cands = [(str(j), str(j), Z[u, j]) for j in range(Z.shape[1])]
        _, kn, _, _, _, _ = _select_covariate_columns(
            G[u], cands, (nr_i, ny_i, no_i), min_band_df=1.0, allow_unit_leverage=True,
        )
        kidx = [int(x) for x in kn]
        Z_u, G_u = Z[np.ix_(u, kidx)], G[u]
        A = covariate_standardizer(G_u, Z_u, z_star[kidx])['A']
        lev = _band_leverage_and_kappa(G_u, Z_u, nr_i, ny_i, no_i, correct_dispersion_shrinkage=True)
        nb = np.array([float(nr_i), float(ny_i), float(no_i)])
        P_G_A = G_u @ ((G_u.T @ A) / nb[:, None])
        A_corr = P_G_A + lev['kappa_per_row'][:, None] * (A - P_G_A)
        P_u = expit(A_corr @ logit(beta[u], 1e-6))
        P_r, P_y, P_o = P_u[:nr_i], P_u[nr_i:nr_i + ny_i], P_u[nr_i + ny_i:]
        q = P_r.mean(0); s2r = P_r.var(0, ddof=1)
        mo = P_o.mean(0); s2o = P_o.var(0, ddof=1); Bco = (mo - q) ** 2 - s2o / no_i - s2r / nr_i
        assert np.isclose(means_jk['All']['s2_old'][i + 1], float(s2o.mean()), atol=1e-13, rtol=0.0)
        assert np.isclose(means_jk['All']['Bc_old'][i + 1], float(Bco.mean()), atol=1e-13, rtol=0.0)

    # Category excess jackknife (with and without covariates) + bootstrap comparison
    prc2_mask = np.zeros(n_p, dtype=bool)
    prc2_mask[:30] = True
    cats = {'PC_PRC2_ESC': {'mask': prc2_mask, 'family': 'polycomb', 'claim': 'C3'}}
    cat_jk, _, _, cat_diag = matched_category_contrasts(
        beta, ref_i, y_i, o_i, cats,
        samples=samples, covariates=['zc', 'chip'], categorical=['chip'],
        inference_method='jackknife', record_bootstrap_comparison=True, n_boot=40, seed=7,
    )
    assert cat_diag['inference_method'] == 'jackknife'
    assert cat_diag['jackknife_bias_corrected'] is True
    assert cat_diag['max_jbc_category_residual'] < 1e-12
    assert (cat_jk['inference_method'] == 'jackknife').all()
    assert {'estimate_plugin', 'ci_low_bootstrap', 'ci_high_bootstrap', 'boot_se_bootstrap'} <= set(cat_jk.columns)
    assert np.isfinite(cat_jk.loc[cat_jk['metric'] == 'delta_s2', 'boot_se'].iloc[0])
    c_idx = cat_jk.set_index('metric')
    assert np.isclose(
        c_idx.loc['delta_D', 'excess_estimate'],
        c_idx.loc['delta_Bc', 'excess_estimate'] + c_idx.loc['delta_s2', 'excess_estimate'],
        atol=1e-12, rtol=0.0,
    )
    for m_c in ('delta_D', 'delta_Bc', 'delta_s2', 'delta_I', 'L_D_db', 'L_N_db'):
        if np.isfinite(c_idx.loc[m_c, 'excess_estimate']):
            assert np.isclose(
                c_idx.loc[m_c, 'excess_estimate'],
                c_idx.loc[m_c, 'treated_estimate'] - c_idx.loc[m_c, 'control_estimate'],
                atol=1e-12, rtol=0.0,
            )
            assert np.isclose(
                0.5 * (c_idx.loc[m_c, 'ci_low'] + c_idx.loc[m_c, 'ci_high']),
                c_idx.loc[m_c, 'excess_estimate'],
                atol=1e-14, rtol=0.0,
            )


def test_covariate_confounded_with_band_flag_and_unadjusted_verdict(tmp_path):
    """Band-collinear covariates emit covariate_confounded_with_band in band_contrasts.csv & verdict note and band_adjusted=False."""
    rng = np.random.default_rng(77)
    n_cpg = 200
    beta = np.clip(rng.uniform(0.15, 0.85, (1, n_cpg)) + rng.normal(0.0, 0.05, (36, n_cpg)), 0.01, 0.99)
    ref_i, y_i, o_i = np.arange(0, 12), np.arange(12, 24), np.arange(24, 36)
    groups = {'All': np.arange(n_cpg, dtype=np.int64)}

    # 1. Binary chip perfectly tied to old band
    s_bin = pd.DataFrame({'chip': ['C0'] * 24 + ['C1'] * 12})
    df_bin, d_bin = band_contrast_bootstrap(beta, ref_i, y_i, o_i, groups, samples=s_bin, covariates=['chip'], categorical=['chip'], n_boot=0)
    assert bool(d_bin['covariate_adjustment']['covariate_confounded_with_band']) is True
    assert bool(d_bin['covariate_adjustment']['band_adjusted']) is False
    assert bool(df_bin['covariate_confounded_with_band'].all()) is True
    assert bool((~df_bin['band_adjusted']).all()) is True
    assert 'chip_C1:confounded_with_band' in d_bin['covariate_adjustment']['dropped_covariates']

    # 2. Disjoint multi-chip blocks per band + unconfounded sex -> still flagged confounded and NOT counted as adjusted
    s_blk = pd.DataFrame({
        'sex': ['F', 'M'] * 18,
        'chip': ['C0'] * 6 + ['C1'] * 6 + ['C0'] * 6 + ['C1'] * 6 + ['C2'] * 6 + ['C3'] * 6,
    })
    df_blk, d_blk = band_contrast_bootstrap(beta, ref_i, y_i, o_i, groups, samples=s_blk, covariates=['sex', 'chip'], categorical=['sex', 'chip'], n_boot=0)
    assert bool(d_blk['covariate_adjustment']['covariate_confounded_with_band']) is True
    assert bool(d_blk['covariate_adjustment']['band_adjusted']) is False
    assert bool(df_blk['covariate_confounded_with_band'].all()) is True
    assert bool((~df_blk['band_adjusted']).all()) is True

    # 3. Duplicate non-confounded covariate must NOT false-flag covariate_confounded_with_band
    s_dup = pd.DataFrame({'sex': ['F', 'M'] * 18, 'sex_copy': ['F', 'M'] * 18})
    df_dup, d_dup = band_contrast_bootstrap(beta, ref_i, y_i, o_i, groups, samples=s_dup, covariates=['sex', 'sex_copy'], categorical=['sex', 'sex_copy'], n_boot=0)
    assert bool(d_dup['covariate_adjustment']['covariate_confounded_with_band']) is False
    assert bool(d_dup['covariate_adjustment']['band_adjusted']) is True

    # 4. End-to-end study runner propagates covariate_confounded_with_band into replication_summary.csv & note
    paths = _build_phase2_synthetic_repo(tmp_path)
    # Derive chip_id from basename (CHIP00..CHIP29) and merge donors 23..29 (ages 66..74 = exact old band) into CHIP_OLD
    old_map = {f'CHIP{i:02d}': ('CHIP_OLD' if i >= 23 else 'CHIP_EARLY') for i in range(30)}
    study = {
        'schema': 'itoa-study-config/1',
        'id': 'syn2_confounded_chip',
        'title': 'Synthetic band-confounded chip test',
        'standing': 'prespecified_replication',
        'standing_notes': 'Verify confounded covariate flag propagates into verdict note.',
        'dataset': 'SYN2',
        'populations': ['PopA'],
        'reference': {'rule': 'age_below', 'max_age_exclusive': 45, 'binary_threshold': 0.05, 'sd_max': 0.05},
        'derived_covariates': {
            'chip_id': {'op': 'regex_extract', 'from': 'basename', 'pattern': r'^(CHIP\d+)_'},
            'old_chip': {'op': 'merge', 'from': 'chip_id', 'mapping': old_map},
        },
        'probe_filter': 'none',
        'cohort_width': 10,
        'analysis': {'group_by': 'region', 'epsilon': 1e-6, 'export_per_cpg': False},
        'models': {
            'primary': {'role': 'primary', 'covariates': ['Sex', 'old_chip'], 'categorical': ['Sex', 'old_chip']},
        },
        'band_contrasts': {
            'min_band_n': 5, 'n_boot': 20, 'seed': 42,
            'pairs': {'mesa_band': {'young': [45, 54], 'old': [65, 74]}},
        },
        'replication_benchmarks': {'estimands_file': 'docs/replication_plan/estimands.csv'},
    }
    (tmp_path / 'config' / 'studies' / 'syn2_confounded_chip.yaml').write_text(yaml.safe_dump(study))
    run_study('syn2_confounded_chip', paths=paths)
    out = tmp_path / 'results' / 'studies' / 'syn2_confounded_chip'
    bc = pd.read_csv(out / 'primary' / 'band_contrasts.csv')
    assert bool(bc['covariate_confounded_with_band'].all()) is True
    assert bool((~bc['band_adjusted']).all()) is True
    rep = pd.read_csv(out / 'replication_summary.csv')
    t1_band = rep[rep['estimand'].isin(['dD', 'dBc', 'ds2', 'dI'])]
    assert len(t1_band) == 4
    assert bool(t1_band['covariate_confounded_with_band'].astype(bool).all()) is True
    assert bool(t1_band['band_adjusted'].astype(bool).eq(False).all()) is True
    assert all('covariate_confounded_with_band' in str(n) for n in t1_band['note'])
    # Also verify delta_s2-type quadratic sensitivity and Round-3 inference columns exist on ds2, dI, dD
    sens_rows = rep[rep['estimand'].isin(['ds2', 'dI', 'dD'])]
    assert {'mesa_benchmark_quad', 'verdict_quad_scaling', 'scaling_verdict_changed'} <= set(rep.columns)
    assert {'inference_method', 'verdict_old_bootstrap', 'inference_verdict_changed'} <= set(rep.columns)
    assert (t1_band['inference_method'] == 'jackknife').all()
    assert sens_rows['mesa_benchmark_quad'].notna().all()
    assert sens_rows['verdict_quad_scaling'].astype(str).str.len().gt(0).all()

    # Verify scaling_verdict_changed flips True when a delta_s2 CI includes the linear benchmark but excludes quadratic
    from itoa.statistics.study_contrasts import classify_replication
    b_lin = scale_benchmark_for_span(4.46, 45.69, scaling='linear')
    b_quad = scale_benchmark_for_span(4.46, 45.69, scaling='quadratic')
    assert classify_replication(1.11, -9.41, 10.64, b_lin) == 'uninformative'
    assert classify_replication(1.11, -9.41, 10.64, b_quad) == 'attenuated_or_null'


def test_span_scaling_linear_quadratic_and_composite_dD():
    """Verify linear (Delta s^2, Delta I), quadratic (Delta B_c with/without ref offset), and composite Delta D scaling."""
    # Linear scaling (default): doubles when span doubles
    assert np.isclose(scale_benchmark_for_span(4.46, 38.4, scaling='linear'), 8.92)
    assert np.isclose(scale_benchmark_for_span(1.64, 9.6, scaling='linear'), 0.82)

    # Quadratic scaling without ref offset (young == ref): quadruples when span doubles, quarters when halved
    assert np.isclose(scale_benchmark_for_span(0.36, 38.4, scaling='quadratic'), 0.36 * 4.0)
    assert np.isclose(scale_benchmark_for_span(186.0, 9.6, scaling='quadratic'), 186.0 * 0.25)

    # Quadratic scaling WITH ref offset: t_ref=30, t_young=50 (a_y=20), t_old=70 (a_o=40) -> (40^2 - 20^2) / 19.2^2
    expected_quad_f = (40.0 ** 2 - 20.0 ** 2) / (19.2 ** 2)
    assert np.isclose(
        span_scaling_factor(20.0, scaling='quadratic', ref_age_mean=30.0, young_age_mean=50.0, old_age_mean=70.0),
        expected_quad_f,
    )
    # When young == ref (MESA layout: ref=49.5, young=49.5, old=68.7 -> span=19.2), factor is exactly 1.0
    assert np.isclose(
        span_scaling_factor(19.2, scaling='quadratic', ref_age_mean=49.5, young_age_mean=49.5, old_age_mean=68.7),
        1.0,
    )

    # Composite Delta D = scaled_quad(dBc) + scaled_lin(ds2) preserves exact additivity
    dBc_s = scale_benchmark_for_span(0.36, 38.4, scaling='quadratic')
    ds2_s = scale_benchmark_for_span(4.46, 38.4, scaling='linear')
    dD_s = scale_composite_dD_benchmark(0.36, 4.46, 38.4)
    assert np.isclose(dD_s, dBc_s + ds2_s)
    assert np.isclose(dD_s, 0.36 * 4.0 + 4.46 * 2.0)  # 10.36 != naive linear 9.64

    # At MESA exact span (19.2 y, young == ref), composite Delta D equals exact MESA 4.82
    assert np.isclose(
        scale_composite_dD_benchmark(0.36, 4.46, 19.2, ref_age_mean=49.5, young_age_mean=49.5, old_age_mean=68.7),
        4.82,
    )

    # Scaling 'none' leaves value untouched; unknown scaling raises ValueError
    assert np.isclose(scale_benchmark_for_span(0.386, 38.4, scaling='none'), 0.386)
    with pytest.raises(ValueError, match='Unsupported span scaling'):
        scale_benchmark_for_span(1.0, 20.0, scaling='cubic')


def test_classify_c5_not_stable_four_states():
    """C5_not_stable must fail/be uninformative for wide negative-leaning intervals and contradict when CI < 0."""
    # Wide interval spanning large negative stability (like GSE252045 CD8_Naive [-2429, +295]) -> uninformative!
    assert classify_c5_not_stable(-617.65, -2429.12, 295.46, non_inferiority_margin=10.0) == 'uninformative'
    # Wide positive-centered interval whose lower CI extends well below -margin -> uninformative!
    assert classify_c5_not_stable(86.5, -135.4, 322.2, non_inferiority_margin=10.0) == 'uninformative'
    # Strictly negative 95% CI -> contradicted (lineage identity IS systematically more stable)
    assert classify_c5_not_stable(-25.0, -45.0, -5.0, non_inferiority_margin=10.0) == 'contradicted'
    # Tightly bounded near zero (MESA ID_lineage [-8.37, +6.34] vs margin 10.0) -> replicated
    assert classify_c5_not_stable(-2.32, -8.37, 6.34, non_inferiority_margin=10.0) == 'replicated'
    # Strictly positive CI -> replicated
    assert classify_c5_not_stable(25.0, 5.0, 45.0, non_inferiority_margin=10.0) == 'replicated'
    # Non-finite or invalid margin -> not_estimable
    assert classify_c5_not_stable(np.nan, -5.0, 5.0, non_inferiority_margin=10.0) == 'not_estimable'
    assert classify_c5_not_stable(0.0, -5.0, 5.0, non_inferiority_margin=0.0) == 'not_estimable'


def _build_phase2_synthetic_repo(tmp_path: Path):
    """Build a synthetic two-population dataset (PopA & PopB, 30 shared donors, 60 probes) with verified recipe."""
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "itoa"\n')
    data = tmp_path / 'data'
    ds_dir = data / 'SYN2'
    ann_dir = data / 'annotations'
    ds_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    (tmp_path / 'config' / 'manifests').mkdir(parents=True)
    (tmp_path / 'config' / 'references').mkdir(parents=True)
    (tmp_path / 'config' / 'recipes').mkdir(parents=True)
    (tmp_path / 'config' / 'studies').mkdir(parents=True)

    # 60 probes across 5 compartments (12 each)
    n_probes = 60
    probe_ids = [f'cg{i:08d}' for i in range(n_probes)]
    man = ann_dir / 'syn.hg19.tsv.gz'
    with gzip.open(man, 'wt') as f:
        f.write('Probe_ID\tCpG_chrm\tCpG_beg\tCpG_end\ttype\n')
        for i, pid in enumerate(probe_ids):
            f.write(f'{pid}\tchr1\t{i * 100 + 10}\t{i * 100 + 12}\tII\n')
    mask = ann_dir / 'syn.mask.tsv.gz'
    with gzip.open(mask, 'wt') as f:
        f.write('Probe_ID\tmaskUniq\tM_general\n')
        for i in range(0, n_probes, 10):  # 6 masked probes (10%)
            f.write(f'{probe_ids[i]}\tM_SNPcommon_1pt\tTRUE\n')
    bed = ann_dir / 'E073.bed.gz'
    states = ['1_TssA', '3_Tx', '10_TssBiv', '13_ReprPC', '15_Quies']
    with gzip.open(bed, 'wt') as f:
        for i in range(n_probes):
            st = states[i // 12]
            f.write(f'chr1\t{i * 100}\t{(i + 1) * 100}\t{st}\n')

    catalog = {
        'schema': 'itoa-reference-assets/1',
        'compartment_presets': {
            'roadmap_15state_standard': {
                'regions': {'Active_TSS': [1, 2], 'Transcribed': [3, 4, 5], 'Bivalent': [10, 11, 12], 'PRC2_Strong': [13], 'Het_Quies': [9, 15]}
            }
        },
        'assets': {
            'syn_man_hg19': {
                'kind': 'probe_manifest', 'format': 'zhou_manifest_tsv', 'genome_build': 'hg19',
                'position_base': 0, 'root': 'data', 'path': 'annotations/syn.hg19.tsv.gz',
                'description': 'syn', 'bytes': man.stat().st_size, 'sha256': sha256_file(man), 'checksum_source': 'test',
            },
            'syn_mask': {
                'kind': 'probe_mask', 'format': 'zhou_mask_tsv', 'genome_build': 'hg38',
                'root': 'data', 'path': 'annotations/syn.mask.tsv.gz',
                'description': 'syn', 'bytes': mask.stat().st_size, 'sha256': sha256_file(mask), 'checksum_source': 'test',
            },
            'syn_bed_hg19': {
                'kind': 'chromatin_segmentation', 'format': 'chromhmm_bed15', 'genome_build': 'hg19',
                'root': 'data', 'path': 'annotations/E073.bed.gz',
                'description': 'syn', 'bytes': bed.stat().st_size, 'sha256': sha256_file(bed), 'checksum_source': 'test',
            },
        },
    }
    (tmp_path / 'config' / 'references' / 'assets.yaml').write_text(yaml.safe_dump(catalog))

    # 30 donors x 2 populations = 60 samples (ages: 8 in 25-40 ref, 8 in 46-54, 7 in 56-64, 7 in 66-74)
    rng = np.random.default_rng(123)
    ages = [25, 28, 30, 32, 35, 37, 39, 41, 46, 47, 48, 49, 50, 51, 52, 54, 56, 58, 59, 60, 62, 63, 64, 66, 67, 68, 70, 71, 73, 74]
    sexes = ['M' if i % 2 == 0 else 'F' for i in range(30)]
    q0 = np.concatenate([
        np.full(12, 0.05), np.full(12, 0.85), np.full(12, 0.10), np.full(12, 0.08), np.full(12, 0.75)
    ])

    gsms, titles, cts, rids, age_s, sex_s, bnames = [], [], [], [], [], [], []
    mat_cols = {}
    k = 0
    for pop_idx, pop in enumerate(('PopA', 'PopB')):
        # PRC2_Strong (probes 36..47) grows faster in PopA than PopB and faster than Active_TSS
        scale_pop = 1.6 if pop == 'PopA' else 0.7
        for i, age in enumerate(ages):
            k += 1
            gsms.append(f'GSM{k:04d}')
            titles.append(f'{pop} donor {i}')
            cts.append(pop)
            rids.append(f'D{i:02d}')
            age_s.append(str(age))
            sex_s.append(sexes[i])
            bn = f'CHIP{i:02d}_R{(i % 3) + 1}C01_{pop}'
            bnames.append(bn)
            tau = max(0.0, (age - 35.0) / 40.0)
            sd = np.full(n_probes, 0.015 + 0.02 * tau * scale_pop)
            sd[36:48] = 0.015 + 0.14 * tau * scale_pop  # strong PRC2 dispersion growth
            shift = np.zeros(n_probes)
            shift[36:48] = 0.05 * tau * scale_pop
            vals = np.clip(q0 + shift + rng.normal(0.0, sd), 0.002, 0.998)
            mat_cols[bn] = vals

    sm = ds_dir / 'SYN2_series_matrix.txt.gz'
    with gzip.open(sm, 'wt') as f:
        f.write('!Sample_geo_accession\t' + '\t'.join(f'"{x}"' for x in gsms) + '\n')
        f.write('!Sample_title\t' + '\t'.join(f'"{x}"' for x in titles) + '\n')
        f.write('!Sample_source_name_ch1\t' + '\t'.join(f'"{x}"' for x in cts) + '\n')
        f.write('!Sample_platform_id\t' + '\t'.join('"GPL21145"' for _ in gsms) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"cell type: {x}"' for x in cts) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"individual id: {x}"' for x in rids) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"age: {x}"' for x in age_s) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"Sex: {x}"' for x in sex_s) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"basename: {x}"' for x in bnames) + '\n')
        f.write('!series_matrix_table_begin\n!series_matrix_table_end\n')

    mat = ds_dir / 'SYN2_betas.csv.gz'
    df_mat = pd.DataFrame(mat_cols, index=probe_ids)
    df_mat.to_csv(mat, compression='gzip')

    manifest = {
        'schema': 'itoa-dataset-manifest/1', 'id': 'SYN2', 'title': 'Synthetic two-pop',
        'accessions': [], 'organism': {'name': 'Homo sapiens', 'taxon_id': 9606},
        'biosample': {'tissue': 'cortex', 'cell_type': 'PopA, PopB'},
        'modality': {'type': 'dna_methylation', 'assay': 'EPIC', 'platform': 'GPL21145',
                     'measurement': {'feature': 'CpG', 'values': 'beta', 'comparability': 'test'}},
        'design': {'type': 'cross-sectional', 'n_samples': 60, 'n_donors': 30},
        'source': {'provider': 'test'}, 'access': {'class': 'public'},
        'local': {'default_dir': 'SYN2'}, 'reference': {'genome_build': 'hg19', 'annotations': []},
        'files': [
            {'id': 'series_matrix', 'role': 'metadata', 'root': 'dataset', 'path': 'SYN2_series_matrix.txt.gz',
             'kind': 'file', 'bytes': sm.stat().st_size, 'sha256': sha256_file(sm), 'checksum_source': 'test'},
            {'id': 'betas', 'role': 'processed', 'root': 'dataset', 'path': 'SYN2_betas.csv.gz',
             'kind': 'file', 'bytes': mat.stat().st_size, 'sha256': sha256_file(mat), 'checksum_source': 'test'},
        ],
        'samples': {'metadata_file': 'series_matrix', 'key': 'basename'},
        'processing': {'steps': []}, 'studies': [], 'unknowns': [], 'provenance': [],
    }
    (tmp_path / 'config' / 'manifests' / 'SYN2.yaml').write_text(yaml.safe_dump(manifest))

    recipe = {
        'schema': 'itoa-dataset-recipe/1', 'dataset': 'SYN2',
        'review': {'status': 'verified', 'reviewed_by': 'tester', 'reviewed_at': '2026-12-15', 'notes': 'ok'},
        'unresolved': [],
        'metadata': {
            'source': 'series_matrix', 'format': 'geo_series_matrix',
            'sample_key': {'column': 'basename'},
            'time': {'column': 'age', 'type': 'numeric', 'drop_missing_time': False},
            'replicate': {'column': 'individual id', 'duplicate_policy': 'error', 'consistency_columns': ['time', 'Sex']},
        },
        'matrix': {
            'file': 'betas', 'delimiter': ',', 'quotechar': '"', 'probe_column': 0,
            'scale': 'beta', 'storage_dtype': 'float64', 'missingness': 'complete_case', 'autosomal_cg_only': True,
        },
        'annotations': {
            'probe_manifest': 'syn_man_hg19', 'probe_mask': 'syn_mask', 'compartment_preset': 'roadmap_15state_standard',
        },
        'populations': {
            'PopA': {'filter': {'column': 'cell type', 'equals': 'PopA'}, 'chromatin': 'syn_bed_hg19', 'chromatin_match': 'tissue_proxy'},
            'PopB': {'filter': {'column': 'cell type', 'equals': 'PopB'}, 'chromatin': 'syn_bed_hg19', 'chromatin_match': 'tissue_proxy'},
        },
    }
    (tmp_path / 'config' / 'recipes' / 'SYN2.yaml').write_text(yaml.safe_dump(recipe))

    # Copy minimal estimands.csv for replication benchmark check
    (tmp_path / 'docs' / 'replication_plan').mkdir(parents=True)
    (tmp_path / 'docs' / 'replication_plan' / 'estimands.csv').write_text(
        'estimand,claim,quantity,estimate,ci_low,ci_high,se,z_mesa,basis,basis_information,cell_scope,needs,source\n'
        'dD,G1,Delta D,4.82,3.66,5.74,0.53,9.08,mesa,464.7,any,,test\n'
        'dBc,G2/G3,Delta Bc,0.36,0.26,0.46,0.05,7.06,mesa,464.7,any,,test\n'
        'ds2,G2,Delta s2,4.46,3.36,5.36,0.51,8.74,mesa,464.7,any,,test\n'
        'dI,E1/E3,Delta I,1.64,1.21,1.97,0.19,8.46,mesa,464.7,any,,test\n'
    )
    return load_paths(repo_root=tmp_path, data_root=data, results_root=tmp_path / 'results')


def test_study_runner_end_to_end_sensitivities_paired_and_guards(tmp_path):
    paths = _build_phase2_synthetic_repo(tmp_path)
    study = {
        'schema': 'itoa-study-config/1',
        'id': 'syn2_replication',
        'title': 'Synthetic two-population study',
        'standing': 'prespecified_replication',
        'standing_notes': 'Synthetic end-to-end verification.',
        'dataset': 'SYN2',
        'populations': ['PopA', 'PopB'],
        'reference': {'rule': 'age_below', 'max_age_exclusive': 45, 'binary_threshold': 0.05, 'sd_max': 0.05},
        'reference_sensitivities': {'youngest_20pct': {'rule': 'youngest_fraction', 'fraction': 0.2, 'min_n': 5, 'max_age_guard': 45}},
        'derived_covariates': {'array_pos': {'op': 'regex_extract', 'from': 'basename', 'pattern': r'_(R\d+C\d+)_'}},
        'probe_filter': 'none',
        'probe_mask_sensitivity': 'exclude_mask_general_and_snp_common',
        'cohort_width': 10,
        'analysis': {'group_by': 'region', 'epsilon': 1e-6, 'export_per_cpg': False},
        'models': {
            'primary': {'role': 'primary', 'covariates': ['Sex', 'array_pos'], 'categorical': ['Sex', 'array_pos']},
        },
        'band_contrasts': {
            'min_band_n': 5, 'n_boot': 40, 'seed': 42,
            'pairs': {'mesa_band': {'young': [45, 54], 'old': [65, 74]}, 'oldest_band': {'young': [45, 54], 'old': [75, 120]}},
        },
        'paired_contrast': {'population_a': 'PopA', 'population_b': 'PopB', 'covariates': ['Sex'], 'categorical': ['Sex'], 'n_boot': 40, 'seed': 42},
        'replication_benchmarks': {'estimands_file': 'docs/replication_plan/estimands.csv'},
    }
    spath = tmp_path / 'config' / 'studies' / 'syn2_replication.yaml'
    spath.write_text(yaml.safe_dump(study))

    assert validate_study_config(study, paths=paths) == []
    design = check_study_design('syn2_replication', paths=paths)
    assert design['populations']['PopA']['reference']['n_reference'] == 8
    assert design['populations']['PopA']['models']['primary']['n_evaluation'] == 22

    summary = run_study('syn2_replication', paths=paths)
    out = tmp_path / 'results' / 'studies' / 'syn2_replication'
    assert (out / 'STUDY_REPORT.md').is_file()
    assert (out / 'replication_summary.csv').is_file()
    assert (out / 'PopA' / 'primary' / 'band_contrasts.csv').is_file()
    assert (out / 'PopA' / 'primary' / 'band_contrasts_skipped.csv').is_file()  # oldest_band skipped (n=0)
    assert (out / 'PopA' / 'primary' / 'regional_contrasts.csv').is_file()
    assert not (out / 'PopA' / 'primary' / 'per_cpg_slopes.csv').exists()  # export_per_cpg=False
    assert (out / 'PopA' / 'probe_mask_sensitivity_comparison.csv').is_file()
    assert (out / 'PopA' / 'primary__ref_youngest_20pct' / 'regression_results.csv').is_file()
    assert (out / 'paired_PopA_vs_PopB' / 'paired_level_contrasts.csv').is_file()
    assert (out / 'paired_PopA_vs_PopB' / 'paired_slope_contrasts.csv').is_file()
    assert (out / 'paired_PopA_vs_PopB' / 'paired_band_contrasts.csv').is_file()

    # Check direct regional contrast detects PRC2_Strong > Active_TSS in PopA
    rc = pd.read_csv(out / 'PopA' / 'primary' / 'regional_contrasts.csv')
    c3 = rc[(rc['contrast'] == 'PRC2_Strong_minus_Active_TSS') & (rc['outcome'] == 'distortion') & (rc['model'] == 'adjusted')]
    assert float(c3.iloc[0]['estimate']) > 0 and float(c3.iloc[0]['ci_low']) > 0

    # Check paired contrast detects PopA > PopB at PRC2_Strong
    pb = pd.read_csv(out / 'paired_PopA_vs_PopB' / 'paired_band_contrasts.csv')
    p_prc2 = pb[(pb['region'] == 'PRC2_Strong') & (pb['metric'] == 'delta_D')]
    assert float(p_prc2.iloc[0]['diff_a_minus_b']) > 0 and float(p_prc2.iloc[0]['ci_low']) > 0

    # Refuse overwrite guard
    with pytest.raises(FileExistsError):
        run_study('syn2_replication', paths=paths, overwrite=False)

    # Draft recipe is rejected by Study Config validation
    rpath = tmp_path / 'config' / 'recipes' / 'SYN2.yaml'
    rec = yaml.safe_load(rpath.read_text())
    rec['review'] = {'status': 'draft'}
    rpath.write_text(yaml.safe_dump(rec))
    errs = validate_study_config(study, paths=paths)
    assert any('not verified' in e for e in errs)


@pytest.mark.parametrize('study_id', ('gse131989_cd14', 'gse131989_leukocyte_replication', 'gse279509_cortex_replication'))
def test_repo_study_configs_are_valid(study_id):
    root = Path(__file__).resolve().parents[2]
    paths = load_paths(repo_root=root)
    from itoa.studies import load_study_config
    cfg, _ = load_study_config(study_id, paths=paths)
    assert validate_study_config(cfg, paths=paths) == []


@pytest.mark.integration
def test_gse131989_cd14_study_parity_with_saved_standalone_outputs(tmp_path):
    root = Path(__file__).resolve().parents[2]
    old_root = root / 'results' / 'aging' / 'GSE131989' / 'cd14_standalone'
    if not (old_root / 'primary_controls' / 'regression_results.csv').is_file():
        pytest.skip('Saved GSE131989 standalone outputs not present')
    paths = load_paths(repo_root=root)
    out = tmp_path / 'gse131989_cd14'
    run_study('gse131989_cd14', paths=paths, out_dir=out, overwrite=True)
    for model in ('primary_controls', 'sensitivity_all_ra_covariate', 'ra_only'):
        for tbl in ('sample_metrics', 'cohort_decomposition', 'regression_results'):
            a = pd.read_csv(old_root / model / f'{tbl}.csv')
            b = pd.read_csv(out / model / f'{tbl}.csv')
            assert a.shape == b.shape
            for c in a.columns:
                if pd.api.types.is_numeric_dtype(a[c]):
                    assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), atol=1e-12, rtol=0, equal_nan=True)
