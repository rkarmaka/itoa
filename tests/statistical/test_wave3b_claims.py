"""Unit tests for Wave 3B: GEO series_matrix streaming, Loyfer lineage Reference Assets,
and pure float64 claim mathematics for C5, I4, C8, I5, and XC (ADR-0008).
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from itoa.io.annotations import load_loyfer_lineage_panel
from itoa.paths import load_paths
from itoa.recipes import (
    _stream_tabular_matrix,
    evaluate_sample_integrity,
    locate_matrix_table_start,
    read_matrix_header,
)
from itoa.references import load_reference_catalog, resolve_asset
from itoa.statistics.matched_slopes import design_matrix
from itoa.statistics.paired_claims import (
    estimate_nnls_lineage_fractions,
    paired_departure_comparison,
    paired_purity_directional_shift,
)
from itoa.statistics.tier2_claims import residual_dispersion_trend
from itoa.statistics.xc_concordance import evaluate_cohort_xc, mesa_split_half_reference


def test_geo_series_matrix_table_streaming_and_exclude_sample_keys(tmp_path: Path):
    """Verify matrix.format=geo_series_matrix_table streams cleanly and stops at !series_matrix_table_end."""
    sm = tmp_path / 'mini_series_matrix.txt.gz'
    content = (
        '!Series_title\t"Mini"\n'
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\n'
        '!series_matrix_table_begin\n'
        '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\n'
        '"cg00000029"\t0.10\t0.20\t0.30\n'
        '"cg00000108"\t0.80\t0.85\t0.90\n'
        '"cg00000109"\t0.40\t0.45\t0.50\n'
        '!series_matrix_table_end\n'
    )
    with gzip.open(sm, 'wt', encoding='utf-8') as f:
        f.write(content)

    assert locate_matrix_table_start(sm, matrix_format='geo_series_matrix_table') == 3
    hdr = read_matrix_header(sm, delimiter='\t', quotechar='"', matrix_format='geo_series_matrix_table')
    assert hdr == ['ID_REF', 'GSM1', 'GSM2', 'GSM3']

    beta, kept_ids, stats = _stream_tabular_matrix(
        sm, hdr, 0, ['GSM1', 'GSM3'],
        delimiter='\t', quotechar='"', scale='beta', storage_dtype='float64',
        matrix_format='geo_series_matrix_table',
    )
    assert kept_ids == ['cg00000029', 'cg00000108', 'cg00000109']
    assert beta.shape == (2, 3)
    assert stats['matrix_probes'] == 3
    assert np.allclose(beta[0], [0.10, 0.80, 0.40])
    assert np.allclose(beta[1], [0.30, 0.90, 0.50])

    # Test per-array exclude_sample_keys
    samples = pd.DataFrame({
        'gsm': ['GSM1', 'GSM2', 'GSM3'],
        'patient': ['P1', 'P2', 'P3'],
        'age': ['30', '40', '50'],
    }, index=pd.Index(['GSM1', 'GSM2', 'GSM3'], name='sample_id'))
    recipe = {
        'metadata': {
            'time': {'column': 'age', 'type': 'numeric', 'drop_missing_time': False},
            'replicate': {
                'column': 'patient',
                'duplicate_policy': 'error',
                'exclude_sample_keys': [{'key': 'GSM2', 'reason': 'submitter QC mismatch'}],
            },
        }
    }
    integ = evaluate_sample_integrity(samples, recipe, {})
    assert list(integ['samples'].index) == ['GSM1', 'GSM3']
    assert len(integ['excluded_replicates']) == 1
    assert integ['excluded_replicates'][0]['sample_id'] == 'GSM2'


def test_loyfer_lineage_reference_assets_load_cleanly():
    """All three tracked Loyfer lineage Reference Assets resolve and return expected lineage counts."""
    paths = load_paths()
    cat = load_reference_catalog(paths=paths)
    for aid, sel, expected_min in (
        ('loyfer_monocyte_identity_320', 'Monocyte', 300),
        ('loyfer_blood_lineage_panel', 'B', 900),
        ('loyfer_blood_lineage_panel', 'CD4_T', 80),
        ('loyfer_blood_lineage_panel', 'CD8_T', 50),
        ('loyfer_published_blood_markers', 'primary_mono_t', 40),
    ):
        _, p = resolve_asset(cat, aid, paths)
        df = load_loyfer_lineage_panel(p, lineage=sel)
        assert len(df) >= expected_min
        assert all(idx.startswith('cg') for idx in df.index)


def test_i4_residual_dispersion_trend_synthetic():
    """I4 recovers positive overall dB/decade dispersion growth and negative excess on protected identity CpGs."""
    rng = np.random.default_rng(101)
    n_donors, n_probes = 60, 400
    ages = np.linspace(25.0, 85.0, n_donors)
    samples = pd.DataFrame({'time': ages, 'sex': ['F' if i % 2 == 0 else 'M' for i in range(n_donors)]})

    # Background CpGs (0..299): SD grows strongly with age; Identity CpGs (300..399): constant SD
    sd_bg = 0.015 * np.exp(0.18 * ((ages - 25.0) / 10.0))  # ~1.56 dB/decade
    sd_id = np.full(n_donors, 0.025)                        # ~0 dB/decade
    beta = np.empty((n_donors, n_probes), dtype=np.float64)
    beta[:, :300] = np.clip(0.5 + rng.normal(0.0, 1.0, (n_donors, 300)) * sd_bg[:, None], 0.02, 0.98)
    beta[:, 300:] = np.clip(0.5 + rng.normal(0.0, 1.0, (n_donors, 100)) * sd_id[:, None], 0.02, 0.98)

    w_t = np.zeros(n_probes); w_t[300:] = 1.0 / 100.0
    w_c = np.zeros(n_probes); w_c[:100] = 1.0 / 100.0
    res = residual_dispersion_trend(
        beta, np.arange(n_donors, dtype=np.int64), samples,
        covariates=['sex'], categorical=['sex'],
        matched_weights={'ID_lineage__treated': w_t, 'ID_lineage__control': w_c},
        category_names=['ID_lineage'],
        n_boot=80, seed=7,
    )
    r_all = res[res['category'] == 'All'].iloc[0]
    r_id = res[res['category'] == 'ID_lineage'].iloc[0]
    assert r_all['ci_low'] > 0.5
    assert r_id['ci_high'] < -0.5


def test_c8_and_i5_paired_claims_synthetic():
    """C8 resolves PopB < PopA departure, and I5 NNLS purity adjustment attenuates monocyte-spillover shift."""
    rng = np.random.default_rng(2026)
    n_donors, n_probes = 48, 1200
    ages = np.linspace(20.0, 75.0, n_donors)
    samples = pd.DataFrame({'time': ages, 'sex': ['F' if i % 2 == 0 else 'M' for i in range(n_donors)]})

    # Synthetic Loyfer-like 2-lineage profiles (col 0 = Monocyte, col 1 = CD4)
    # Probes 0..39 = marker panel; 40..139 = disjoint deconvolution panel; 140..1199 = shared background spanning [0.05, 0.95]
    bg_q = rng.uniform(0.05, 0.95, n_probes)
    atlas = np.column_stack([bg_q, bg_q])
    signs = np.where(np.arange(n_probes) % 2 == 0, 1.0, -1.0)
    atlas[:140, 0] = np.where(signs[:140] > 0, 0.90, 0.10)
    atlas[:140, 1] = np.where(signs[:140] > 0, 0.10, 0.90)

    # PopA (Monocyte): strong age-growing dispersion; PopB (CD4): weaker dispersion + realistic 1% -> 5% spillover
    sd_a = 0.015 + 0.010 * ((ages - 20.0) / 10.0)
    sd_b = 0.015 + 0.002 * ((ages - 20.0) / 10.0)
    spill = np.clip(0.005 + 0.008 * ((ages - 20.0) / 10.0) + rng.normal(0.0, 0.004, n_donors), 0.0, 0.10)

    beta_a = np.clip(atlas[:, 0][None, :] + rng.normal(0.0, 1.0, (n_donors, n_probes)) * sd_a[:, None], 0.01, 0.99)
    pure_b = atlas[:, 1][None, :] + rng.normal(0.0, 1.0, (n_donors, n_probes)) * sd_b[:, None]
    beta_b = np.clip((1.0 - spill[:, None]) * pure_b + spill[:, None] * atlas[:, 0][None, :], 0.01, 0.99)

    ref_pos = np.arange(0, 8, dtype=np.int64)
    eval_pos = np.arange(8, n_donors, dtype=np.int64)
    young_pos = np.arange(8, 24, dtype=np.int64)
    old_pos = np.arange(32, n_donors, dtype=np.int64)

    c8 = paired_departure_comparison(
        beta_a, beta_b, samples, ref_pos, eval_pos, young_pos, old_pos,
        pop_a='CD14', pop_b='CD4', covariates=['sex'], categorical=['sex'], n_boot=80, seed=11,
    )
    c8_band = c8[(c8['design'] == 'band_contrast') & (c8['metric'] == 'L_D_db')].iloc[0]
    assert c8_band['diff_ci_high'] < 0.0  # CD4 rises significantly less than CD14

    # NNLS recovery check
    deconv_idx = np.arange(40, 140, dtype=np.int64)
    fracs = estimate_nnls_lineage_fractions(beta_b[:, deconv_idx], atlas[deconv_idx])
    assert np.corrcoef(fracs[:, 0], spill)[0, 1] > 0.92

    # I5 directional shift and purity attenuation check
    i5_df, pur_df = paired_purity_directional_shift(
        beta_b, samples,
        {'synth_markers': (np.arange(0, 40, dtype=np.int64), signs[:40])},
        deconv_idx, atlas[deconv_idx], contaminant_col_idx=0,
        covariates=['sex'], categorical=['sex'], n_boot=80, n_perm=300, seed=13,
    )
    r0 = i5_df.iloc[0]
    assert r0['primary_inference'] == 'donor_bootstrap'
    assert r0['cpg_perm_role'] == 'descriptive_only_donors_fixed_anticonservative'
    assert r0['donor_boot_verdict'] in ('attenuated_to_null', 'persists_after_purity_adj')
    assert r0['unadj_ci_low'] > 0.0
    assert r0['cpg_perm_p_two_sided'] < 0.01
    assert r0['attenuation_pct'] > 55.0
    assert abs(r0['adj_slope_per_decade']) < 0.45 * abs(r0['unadj_slope_per_decade'])
    assert not pur_df.empty


def test_xc_matched_slope_concordance_synthetic():
    """XC split-half MESA signs yield positive directional_rate, spread_trend, and high site-slope r on concordant cohort."""
    rng = np.random.default_rng(777)
    n_mesa, n_coh, n_probes = 80, 60, 500
    age_m = np.linspace(55.0, 80.0, n_mesa)
    age_c = np.linspace(55.0, 80.0, n_coh)
    true_slope = rng.normal(0.0, 0.015, n_probes)  # per decade
    base_q = rng.uniform(0.25, 0.75, n_probes)

    def _sim(ages):
        dec = (ages - 55.0) / 10.0
        sd = 0.02 + 0.008 * dec
        return np.clip(base_q[None, :] + dec[:, None] * true_slope[None, :] + rng.normal(0.0, 1.0, (len(ages), n_probes)) * sd[:, None], 0.01, 0.99)

    B_m = _sim(age_m)
    B_c = _sim(age_c)
    df_m = pd.DataFrame({'decade': age_m / 10.0})
    df_c = pd.DataFrame({'decade': age_c / 10.0})
    X_m, k_m = design_matrix(df_m, 'decade')
    X_c, k_c = design_matrix(df_c, 'decade')
    idx0 = np.arange(0, n_mesa, 2)
    idx1 = np.arange(1, n_mesa, 2)
    X0, k0 = design_matrix(df_m.iloc[idx0], 'decade')
    X1, k1 = design_matrix(df_m.iloc[idx1], 'decade')
    groups = {'All': np.arange(n_probes, dtype=np.int64), 'PRC2_Strong': np.arange(0, 150, dtype=np.int64)}

    mref = mesa_split_half_reference(
        B_m, X_m.to_numpy(), k_m,
        X0.to_numpy(), k0, idx0,
        X1.to_numpy(), k1, idx1,
        groups,
    )
    out = evaluate_cohort_xc(
        B_c, X_c.to_numpy(), k_c, groups, mref,
        cohort_id='synth_xc', population='Pop', standing='prespecified_replication',
    )
    r_dir = out[(out['region'] == 'All') & (out['metric'] == 'directional_rate')].iloc[0]
    r_spr = out[(out['region'] == 'All') & (out['metric'] == 'spread_trend')].iloc[0]
    assert r_dir['verdict'] == 'replicated'
    assert r_spr['verdict'] == 'replicated'
    assert r_dir['site_slope_pearson_r'] > 0.75


def test_i5_qmatched_null_rejects_spurious_global_hypomethylation_signal():
    """C11 regression: unbalanced sign=-1 high-q panel under pure global high-q hypomethylation yields null perm p."""
    rng = np.random.default_rng(404)
    n_donors, n_probes = 40, 1500
    ages = np.linspace(25.0, 75.0, n_donors)
    samples = pd.DataFrame({'time': ages})
    dec = (ages - 25.0) / 10.0

    # All probes 0..599 have high q ~ 0.90 and identical genome-wide hypomethylation (-0.01/dec); NO monocyte signal
    q_base = np.concatenate([rng.uniform(0.85, 0.95, 600), rng.uniform(0.10, 0.70, 900)])
    slopes = np.concatenate([np.full(600, -0.010), np.zeros(900)])
    beta = np.clip(q_base[None, :] + dec[:, None] * slopes[None, :] + rng.normal(0.0, 0.015, (n_donors, n_probes)), 0.01, 0.99)

    # Panel of 80 high-q probes all with sign = -1 (mimicking loyfer_monocyte_320 polarity skew)
    m_idx = np.arange(0, 80, dtype=np.int64)
    m_sgn = np.full(80, -1.0, dtype=np.float64)
    deconv_idx = np.arange(600, 700, dtype=np.int64)
    atlas = np.column_stack([rng.uniform(0.1, 0.9, 100), rng.uniform(0.1, 0.9, 100)])

    i5_df, _ = paired_purity_directional_shift(
        beta, samples, {'skewed_highq': (m_idx, m_sgn)},
        deconv_idx, atlas, contaminant_col_idx=0, n_boot=60, n_perm=400, seed=19,
    )
    r = i5_df.iloc[0]
    # Unadjusted score is positive (+0.01/dec) purely from global high-q hypomethylation,
    # but the q-matched sign-preserving null matches it -> excess ~ 0 and perm p >> 0.05.
    assert r['unadj_slope_per_decade'] > 0.005
    assert abs(r['cpg_perm_excess_per_decade']) < 0.003
    assert r['cpg_perm_p_two_sided'] > 0.10


def test_centered_bootstrap_and_f8_shares_and_bounds():
    """C1 & H7 regression: small-n band_contrast keeps all point estimates inside 95% CI, F8 shares sum to 1, bounds enforced."""
    import pytest
    from itoa.statistics.study_contrasts import band_contrast_bootstrap, classify_replication, scale_benchmark_for_span

    rng = np.random.default_rng(1234)
    n_ref, n_y, n_o, n_p = 8, 8, 6, 400
    beta = np.clip(rng.uniform(0.1, 0.9, (1, n_p)) + rng.normal(0.0, 0.04, (n_ref + n_y + n_o, n_p)), 0.01, 0.99)
    # Add extra variance + small shift to old group
    beta[n_ref + n_y:] = np.clip(beta[n_ref + n_y:] + rng.normal(0.005, 0.03, (n_o, n_p)), 0.01, 0.99)
    ref_idx = np.arange(0, n_ref, dtype=np.int64)
    y_idx = np.arange(n_ref, n_ref + n_y, dtype=np.int64)
    o_idx = np.arange(n_ref + n_y, n_ref + n_y + n_o, dtype=np.int64)
    groups = {'All': np.arange(n_p, dtype=np.int64)}

    df, diag = band_contrast_bootstrap(beta, ref_idx, y_idx, o_idx, groups, inference_method='bootstrap', n_boot=200, seed=7)
    assert diag['max_quadratic_residual'] < 1e-12
    assert diag['max_kl_residual'] < 1e-12
    # Every finite point estimate must lie inside its own bias-centered 95% CI
    for r in df.itertuples(index=False):
        if np.isfinite(r.estimate) and np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
            assert r.ci_low <= r.estimate + 1e-12 and r.estimate <= r.ci_high + 1e-12
    # Claim F8: unbiased dispersion_share_delta + drift_share_delta == 1.0 exactly
    disp = float(df.loc[df['metric'] == 'dispersion_share_delta', 'estimate'].iloc[0])
    drift = float(df.loc[df['metric'] == 'drift_share_delta', 'estimate'].iloc[0])
    assert abs((disp + drift) - 1.0) < 1e-12

    # Out-of-unit-interval probabilities must raise ValueError (H7)
    bad = beta.copy()
    bad[0, 0] = 1.05
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        band_contrast_bootstrap(bad, ref_idx, y_idx, o_idx, groups, n_boot=10, seed=1)

    # C3/C7 classifier checks
    assert classify_replication(2.79, -4.81, 10.39, 16.72) == 'attenuated_or_null'
    assert abs(scale_benchmark_for_span(4.82, 38.4) - 9.64) < 1e-12


def test_build_design_matrix_coerces_string_numeric_covariates():
    """String-typed numeric covariates (e.g. GEO PMI with '?' sentinel) stay continuous 1-column predictors."""
    from itoa.statistics.tier2_claims import _build_design_matrix

    samples = pd.DataFrame({
        'time': [25.0, 35.0, 45.0, 55.0, 65.0, 75.0],
        'pmi': ['12.5', '18.0', '?', '22.3', '14.1', 'unknown'],
        'sex': ['M', 'F', 'M', 'F', 'M', 'F'],
    })
    X, keep = _build_design_matrix(samples, 'time', covariates=['sex', 'pmi'], categorical=['sex'])
    # Expect 4 valid rows (excluding '?' and 'unknown') and 4 columns: intercept, time, sex_M, pmi
    assert int(keep.sum()) == 4
    assert X.shape == (4, 4)
    assert np.allclose(X[:, -1], [12.5, 18.0, 22.3, 14.1])


def test_xc_skips_mesa_self_comparison(tmp_path: Path, monkeypatch):
    """XC runner explicitly skips GSE56046 study configs so MESA is never compared against itself."""
    import yaml
    from itoa import xc_study

    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "t"\n')
    sdir = tmp_path / 'config' / 'studies'
    sdir.mkdir(parents=True)
    (sdir / 'gse56046_cd14_benchmark.yaml').write_text(yaml.safe_dump({
        'schema': 'itoa-study-config/1',
        'id': 'gse56046_cd14_benchmark',
        'title': 'MESA anchor',
        'standing': 'exploratory',
        'dataset': 'GSE56046',
        'populations': ['CD14'],
        'models': {'primary': {'role': 'primary'}},
        'output': 'studies/gse56046_cd14_benchmark',
    }))

    monkeypatch.setattr(
        xc_study,
        '_prepare_mesa_reference_data',
        lambda *a, **kw: {
            'beta': np.zeros((10, 4), dtype=np.float64),
            'probe_ids': pd.Index(['cg1', 'cg2', 'cg3', 'cg4']),
            'regions': np.array(['All'] * 4),
            'n_donors': 509,
            'age_range': [55.0, 80.0],
            'X_all': np.ones((10, 2)), 'k_all': 1,
            'X0': np.ones((5, 2)), 'k0': 1, 'idx0': np.arange(5),
            'X1': np.ones((5, 2)), 'k1': 1, 'idx1': np.arange(5, 10),
        },
    )
    paths = load_paths(repo_root=tmp_path, data_root=tmp_path / 'data', results_root=tmp_path / 'results')
    manifest = xc_study.run_xc_concordance(paths=paths, overwrite=True)
    assert manifest['evaluated'] == []
    assert len(manifest['skipped']) == 1
    assert manifest['skipped'][0]['study_id'] == 'gse56046_cd14_benchmark'
    assert 'self' in manifest['skipped'][0]['reason'].lower()


def test_c1_requires_multiple_categories_and_families():
    """C1 must NOT call 'replicated' from 1 BH-significant category or from 1 family (clocks only)."""
    from itoa.statistics.tier2_claims import summarize_c1_c9_claims

    def _row(cat, fam, metric, est, se, lo, hi):
        return {
            'category': cat, 'family': fam, 'metric': metric,
            'excess_estimate': est, 'boot_se': se, 'ci_low': lo, 'ci_high': hi,
        }

    # Case 1: Only 1 BH-significant category (CLK_Hannum alone, as in GSE252045 CD8_CM) -> uninformative
    df_one = pd.DataFrame([
        _row('CLK_Hannum', 'clock', 'delta_Bc', 0.003, 0.0005, 0.002, 0.004),
        _row('CLK_Hannum', 'clock', 'delta_s2', 0.0001, 0.0005, -0.0009, 0.0011),
        _row('PC_PRC2_ESC', 'polycomb', 'delta_Bc', 0.0, 0.0002, -0.0004, 0.0004),
        _row('PC_PRC2_ESC', 'polycomb', 'delta_s2', 0.0001, 0.0002, -0.0003, 0.0005),
    ])
    out_one = summarize_c1_c9_claims(df_one)['c1']
    assert out_one['n_categories_bh_significant'] == 1
    assert out_one['verdict'] == 'uninformative'
    assert out_one['verdict_legacy'] == 'replicated'
    assert out_one['rule_status'] == 'amended after results were seen (post hoc)'

    # Case 2: 2 BH-significant categories, BOTH in 'clock' family -> still uninformative (requires >=2 families)
    df_one_fam = pd.DataFrame([
        _row('CLK_Hannum', 'clock', 'delta_Bc', 0.003, 0.0005, 0.002, 0.004),
        _row('CLK_Horvath1', 'clock', 'delta_Bc', 0.0005, 0.0001, 0.0003, 0.0007),
        _row('PC_PRC2_ESC', 'polycomb', 'delta_s2', 0.0001, 0.0002, -0.0003, 0.0005),
    ])
    out_one_fam = summarize_c1_c9_claims(df_one_fam)['c1']
    assert out_one_fam['n_categories_bh_significant'] == 2
    assert out_one_fam['n_families_bh_significant'] == 1
    assert out_one_fam['verdict'] == 'uninformative'
    assert out_one_fam['verdict_legacy'] == 'replicated'

    # Case 3: >= 2 BH-significant categories spanning >= 2 families (clock + polycomb) -> replicated
    df_two_fam = pd.DataFrame([
        _row('CLK_Hannum', 'clock', 'delta_Bc', 0.003, 0.0005, 0.002, 0.004),
        _row('PC_PRC2_ESC', 'polycomb', 'delta_s2', 0.0004, 0.00008, 0.00024, 0.00056),
        _row('REG_TssA_own', 'regulatory_active', 'delta_s2', -0.00005, 0.0001, -0.00025, 0.00015),
    ])
    out_two_fam = summarize_c1_c9_claims(df_two_fam)['c1']
    assert out_two_fam['n_categories_bh_significant'] == 2
    assert out_two_fam['n_families_bh_significant'] == 2
    assert out_two_fam['verdict'] == 'replicated'
    assert out_two_fam['verdict_legacy'] == 'replicated'


def test_i5_donor_bootstrap_is_primary_over_anticonservative_cpg_perm():
    """When cross-CpG donor noise makes fixed-donor CpG-perm p < 0.05 while donor CI spans 0, primary verdict is unadj_unresolved."""
    rng = np.random.default_rng(515)
    n_donors, n_probes = 24, 800
    ages = np.linspace(25.0, 75.0, n_donors)
    samples = pd.DataFrame({'time': ages})

    # Shared donor-level random latent factor acting cohesively across the 40 marker CpGs (cross-CpG correlation),
    # with zero true age trend, plus one outlier old donor shifting the fixed-donor mean slope while donor CI spans 0.
    q_base = rng.uniform(0.15, 0.85, n_probes)
    beta = np.clip(q_base[None, :] + rng.normal(0.0, 0.015, (n_donors, n_probes)), 0.01, 0.99)
    m_idx = np.arange(0, 40, dtype=np.int64)
    m_sgn = np.where(np.arange(40) % 2 == 0, 1.0, -1.0)
    donor_latent = rng.normal(0.0, 0.06, size=n_donors)
    donor_latent[-1] = 0.25  # single old donor drives sample slope, inflating fixed-donor CpG perm z
    beta[:, m_idx] = np.clip(q_base[m_idx][None, :] + donor_latent[:, None] * m_sgn[None, :], 0.01, 0.99)

    deconv_idx = np.arange(40, 140, dtype=np.int64)
    atlas = np.column_stack([rng.uniform(0.1, 0.9, 100), rng.uniform(0.1, 0.9, 100)])
    i5_df, _ = paired_purity_directional_shift(
        beta, samples, {'corr_panel': (m_idx, m_sgn)},
        deconv_idx, atlas, contaminant_col_idx=0, n_boot=120, n_perm=400, seed=7,
    )
    r = i5_df.iloc[0]
    assert r['primary_inference'] == 'donor_bootstrap'
    assert r['cpg_perm_role'] == 'descriptive_only_donors_fixed_anticonservative'
    # Fixed-donor CpG permutation is anti-conservative (p < 0.05) due to cross-CpG correlation across shared donors,
    # whereas the primary donor-bootstrap 95% CI spans zero -> unadj_unresolved.
    assert r['cpg_perm_p_two_sided'] < 0.05
    assert bool(r['donor_boot_excludes_zero_unadj']) is False
    assert r['donor_boot_verdict'] == 'unadj_unresolved'
