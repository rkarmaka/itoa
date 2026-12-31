"""Unit tests for Wave 3A Developmental Remodeling Benchmark (Claim V1; ADR-0007).

Covers:
1. GEO `!Sample_supplementary_file` extraction in `parse_geo_series_matrix`.
2. Exact quadratic (`D = B + N`) and KL/MI (`E[KL] = KL(mu||q) + I(M;S)`) identities (`< 1e-12`).
3. Leave-one-out anchor MSE (`D_loo`) and deterministic held-out `reference_split_mse`.
4. Synthetic systematic developmental trajectory: high systematic share (>90%) + exact
   reference-direction reversal (`spearman_rho_D == -1.0`, `spearman_rho_D_refsplit == -1.0`).
5. Synthetic pure-dispersion trajectory (zero systematic shift): verifies `systematic_dominance` fails.
6. Synthesis ledger epistemic isolation: developmental V1 studies never enter adult-aging tallies.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itoa.developmental import (
    load_developmental_study_config,
    validate_developmental_study_config,
)
from itoa.paths import load_paths
from itoa.recipes import parse_geo_series_matrix
from itoa.statistics.developmental_v1 import (
    evaluate_v1_verdict,
    reference_reversal_analysis,
    reference_split_mse,
    stage_decomposition_bootstrap,
)
from itoa.synthesis import synthesize_studies


def test_parse_geo_series_matrix_supplementary_files(tmp_path: Path):
    """Verify !Sample_supplementary_file lines populate supplementary_file and supplementary_file_1..k."""
    sm = tmp_path / 'sample_series_matrix.txt'
    sm.write_text(
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
        '!Sample_title\t"s1"\t"s2"\n'
        '!Sample_source_name_ch1\t"CD4Nv"\t"CD4Nv"\n'
        '!Sample_platform_id\t"GPL21145"\t"GPL21145"\n'
        '!Sample_characteristics_ch1\t"stage: Preterm"\t"stage: Adult"\n'
        '!Sample_supplementary_file\t"ftp://x/GSM1_206966330116_R01C01_Grn.idat.gz"\t"ftp://x/GSM2_206966330116_R02C01_Grn.idat.gz"\n'
        '!Sample_supplementary_file\t"ftp://x/GSM1_206966330116_R01C01_Red.idat.gz"\t"ftp://x/GSM2_206966330116_R02C01_Red.idat.gz"\n'
        '!series_matrix_table_begin\n'
        '"ID_REF"\t"GSM1"\t"GSM2"\n'
        '"cg00000029"\t0.5\t0.6\n',
        encoding='utf-8',
    )
    df = parse_geo_series_matrix(sm)
    assert list(df['gsm']) == ['GSM1', 'GSM2']
    assert 'supplementary_file' in df.columns
    assert 'supplementary_file_1' in df.columns
    assert 'supplementary_file_2' in df.columns
    extracted = df['supplementary_file'].str.extract(r'(\d+_R\d+C\d+)', expand=False).tolist()
    assert extracted == ['206966330116_R01C01', '206966330116_R02C01']
    assert df.loc[0, 'supplementary_file_2'].endswith('_Red.idat.gz')


def test_developmental_v1_exact_identities_and_reversal():
    """Synthetic systematic developmental trajectory yields exact identities, >90% systematic share, and exact reversal."""
    rng = np.random.default_rng(12345)
    n_probes = 600
    n_per_stage = 8
    stages = ['S0_early', 'S1_mid', 'S2_late', 'S3_mature']

    # Baseline probabilities in [0.15, 0.85] + strong systematic developmental trajectory
    q0 = rng.uniform(0.20, 0.80, size=n_probes)
    direction = rng.choice([-1.0, 1.0], size=n_probes)
    step_sizes = np.array([0.0, 0.06, 0.13, 0.22], dtype=np.float64)

    blocks = []
    stage_indices = {}
    cursor = 0
    for s, delta in zip(stages, step_sizes):
        mu_s = np.clip(q0 + delta * direction, 0.03, 0.97)
        noise = rng.normal(0.0, 0.012, size=(n_per_stage, n_probes))
        P_s = np.clip(mu_s[None, :] + noise, 0.01, 0.99)
        blocks.append(P_s)
        stage_indices[s] = np.arange(cursor, cursor + n_per_stage, dtype=np.int64)
        cursor += n_per_stage
    beta = np.vstack(blocks)

    groups = {
        'All': np.arange(n_probes, dtype=np.int64),
        'Active_TSS': np.arange(0, 300, dtype=np.int64),
        'PRC2_Strong': np.arange(300, 600, dtype=np.int64),
    }

    df, diag = stage_decomposition_bootstrap(
        beta, stage_indices, stages, 'S0_early', groups,
        epsilon=1e-6, n_boot=80, seed=7,
    )
    assert diag['max_quadratic_residual'] < 1e-12
    assert diag['max_kl_residual'] < 1e-12

    # Check exact analytical leave-one-out MSE at anchor stage
    p0 = beta[stage_indices['S0_early']]
    s2_direct = float(p0.var(axis=0, ddof=1).mean())
    d_loo_expected = s2_direct * n_per_stage / (n_per_stage - 1.0)
    r_ref = df[(df['stage'] == 'S0_early') & (df['region'] == 'All')].iloc[0]
    assert np.isclose(r_ref['D'], d_loo_expected, rtol=1e-12, atol=1e-15)

    # Check reference-direction reversal & V1 verdict
    rev = reference_reversal_analysis(
        beta, stage_indices, stages,
        epsilon=1e-6, n_boot=80, seed=11,
    )
    rs = rev['summary']
    assert rs['max_quadratic_residual'] < 1e-12
    assert rs['max_kl_residual'] < 1e-12
    assert np.isclose(rs['spearman_rho_D'], -1.0)
    assert np.isclose(rs['spearman_rho_D_refsplit'], -1.0)
    assert rs['forward_monotone_increasing_D'] is True
    assert rs['reversed_monotone_decreasing_D'] is True
    assert rs['forward_monotone_increasing_D_refsplit'] is True
    assert rs['reversed_monotone_decreasing_D_refsplit'] is True

    verdict = evaluate_v1_verdict(df, rs, endpoint_stage='S3_mature')
    assert verdict['status'] == 'replicated'
    assert verdict['criteria'] == {
        'large_departure': True,
        'systematic_dominance': True,
        'reference_reversal': True,
    }
    assert verdict['endpoint_metrics']['systematic_share_bc'] > 0.90
    assert verdict['endpoint_metrics']['systematic_share_kl'] > 0.90
    # Verify bias-centered CIs strictly enclose point estimates across all non-anchor rows
    for r in df[(~df['is_reference']) & (df['region'] == 'All')].itertuples(index=False):
        for col in ('D', 'Bc', 's2', 'systematic_share_bc', 'systematic_share_kl'):
            pt = float(getattr(r, col))
            lo = float(getattr(r, f'{col}_ci_low'))
            hi = float(getattr(r, f'{col}_ci_high'))
            assert lo <= pt <= hi, f'{r.stage} {col}: {pt} outside [{lo}, {hi}]'


def test_developmental_v1_pure_dispersion_fails_systematic_dominance():
    """Pure dispersion growth with zero systematic mean shift must NOT satisfy V1 systematic_dominance."""
    rng = np.random.default_rng(999)
    n_probes = 400
    n_per_stage = 12
    stages = ['S0', 'S1', 'S2', 'S3']
    q0 = rng.uniform(0.25, 0.75, size=n_probes)
    sds = [0.015, 0.035, 0.060, 0.090]

    blocks = []
    stage_indices = {}
    cursor = 0
    for s, sd in zip(stages, sds):
        P_s = np.clip(q0[None, :] + rng.normal(0.0, sd, size=(n_per_stage, n_probes)), 0.01, 0.99)
        blocks.append(P_s)
        stage_indices[s] = np.arange(cursor, cursor + n_per_stage, dtype=np.int64)
        cursor += n_per_stage
    beta = np.vstack(blocks)

    groups = {'All': np.arange(n_probes, dtype=np.int64)}
    df, diag = stage_decomposition_bootstrap(beta, stage_indices, stages, 'S0', groups, n_boot=60, seed=5)
    assert diag['max_quadratic_residual'] < 1e-12
    rev = reference_reversal_analysis(beta, stage_indices, stages, n_boot=60, seed=9)
    verdict = evaluate_v1_verdict(df, rev['summary'], endpoint_stage='S3')
    assert verdict['criteria']['systematic_dominance'] is False
    assert verdict['endpoint_metrics']['systematic_share_bc'] < 0.25
    assert verdict['status'] != 'replicated'


def test_reference_split_mse_out_of_sample_sanity():
    """Holdout split of identical-distribution anchor yields B_c close to 0 and non-zero out-of-sample D."""
    rng = np.random.default_rng(77)
    beta = np.clip(0.5 + rng.normal(0.0, 0.04, size=(16, 300)), 0.01, 0.99)
    stage_indices = {'A': np.arange(0, 8), 'B': np.arange(8, 16)}
    out = reference_split_mse(beta, stage_indices, ['A', 'B'], 'A')
    row_a = out[out['stage'] == 'A'].iloc[0]
    row_b = out[out['stage'] == 'B'].iloc[0]
    assert bool(row_a['is_reference_holdout']) is True
    assert int(row_a['n_ref_fit']) == 4 and int(row_a['n_eval']) == 4
    assert row_a['D_refsplit'] > 0.0
    # Both A_holdout and B are out-of-sample draws from the exact same distribution -> similar D_refsplit
    assert abs(row_a['D_refsplit'] - row_b['D_refsplit']) < 5e-4


def test_wave3a_developmental_configs_valid():
    """Both pre-specified Wave 3A developmental configs validate cleanly against verified recipes."""
    paths = load_paths()
    for sid in ('gse289184_satb2_v1', 'gse288076_cd4nv_v1'):
        cfg, _ = load_developmental_study_config(sid, paths=paths)
        errs = validate_developmental_study_config(cfg, paths=paths)
        assert errs == [], f'{sid} validation errors: {errs}'


def test_synthesis_isolates_developmental_v1_from_adult_tallies(tmp_path: Path):
    """Developmental V1 manifests appear in ledger['developmental_studies'] without altering adult tallies."""
    studies_dir = tmp_path / 'studies'
    dev_dir = tmp_path / 'developmental'
    s1 = studies_dir / 'dummy_adult'
    s1.mkdir(parents=True)
    (s1 / 'study_manifest.json').write_text(json.dumps({
        'schema': 'itoa-study-config/1',
        'id': 'dummy_adult',
        'title': 'Dummy adult cohort',
        'standing': 'prespecified_replication',
        'standing_notes': 'test',
        'dataset': 'GSE_DUMMY',
        'populations': ['PopA'],
        'executed_at': '2026-12-16T00:00:00+00:00',
        'population_runs': {'PopA': {}},
    }), encoding='utf-8')
    pd.DataFrame([{
        'tier': 'tier1', 'population': 'PopA', 'standing': 'prespecified_replication',
        'model': 'primary', 'claim': 'G1', 'estimand': 'dD', 'metric': 'delta_D',
        'unit': '1e-4 beta^2', 'estimate': 5.0, 'ci_low': 3.0, 'ci_high': 7.0,
        'mesa_benchmark': 4.82, 'verdict': 'replicated', 'note': 'ok',
    }]).to_csv(s1 / 'replication_summary.csv', index=False)

    d1 = dev_dir / 'dummy_dev_v1'
    d1.mkdir(parents=True)
    (d1 / 'developmental_manifest.json').write_text(json.dumps({
        'schema': 'itoa-developmental-study/1',
        'id': 'dummy_dev_v1',
        'title': 'Dummy dev benchmark',
        'standing': 'prespecified_replication',
        'dataset': 'GSE_DEV',
        'population': 'DevPop',
        'n_donors': 20,
        'n_probes': 1000,
        'stage_order': ['S0', 'S1', 'S2'],
        'stage_labels': {'S0': 'Early', 'S1': 'Mid', 'S2': 'Late'},
        'developmental_stages': ['S0', 'S1', 'S2'],
        'reversal_summary': {'spearman_rho_D': -1.0, 'spearman_rho_D_refsplit': -1.0},
        'v1_verdict': {
            'claim_id': 'V1', 'status': 'replicated', 'ref_stage': 'S0', 'endpoint_stage': 'S2',
            'endpoint_metrics': {
                'D': 0.05, 'fold_D_vs_mesa_adult': 103.7,
                'systematic_share_bc': 0.92, 'systematic_share_bc_ci_low': 0.89, 'systematic_share_bc_ci_high': 0.95,
                'systematic_share_kl': 0.91, 'systematic_share_kl_ci_low': 0.88, 'systematic_share_kl_ci_high': 0.94,
            },
        },
    }), encoding='utf-8')
    (d1 / 'DEVELOPMENTAL_REPORT.md').write_text('# Dummy dev report\n', encoding='utf-8')

    ledger = synthesize_studies(studies_dir=studies_dir, out_dir=studies_dir, overwrite=True)
    assert len(ledger['developmental_studies']) == 1
    assert ledger['developmental_studies'][0]['id'] == 'dummy_dev_v1'
    # Adult-aging tally must contain ONLY the 1 adult G1 test, NEVER the developmental V1 study
    assert ledger['verdict_totals']['prespecified_replication']['replicated'] == 1
    assert sum(ledger['verdict_totals']['prespecified_replication'].values()) == 1
    md = (studies_dir / 'REPLICATION_LEDGER.md').read_text(encoding='utf-8')
    assert 'Developmental Remodeling Benchmarks (`V1`' in md
    assert 'dummy_dev_v1' in md


def test_two_stage_developmental_contrast_and_reversal():
    """Two-stage categorical developmental cohorts (<3 stages) mark reference_reversal as 'not_testable'."""
    rng = np.random.default_rng(77)
    n_probes = 300
    q0 = rng.uniform(0.15, 0.85, size=n_probes)
    shift = rng.choice([-1.0, 1.0], size=n_probes) * 0.25
    s0 = np.clip(q0 + rng.normal(0.0, 0.02, size=(8, n_probes)), 0.01, 0.99)
    s1 = np.clip(q0 + shift + rng.normal(0.0, 0.02, size=(10, n_probes)), 0.01, 0.99)
    beta = np.vstack([s0, s1])
    stage_indices = {'First': np.arange(0, 8, dtype=np.int64), 'Third': np.arange(8, 18, dtype=np.int64)}
    groups = {'All': np.arange(n_probes, dtype=np.int64)}

    df, _ = stage_decomposition_bootstrap(beta, stage_indices, ['First', 'Third'], 'First', groups, n_boot=50, seed=4)
    rev = reference_reversal_analysis(beta, stage_indices, ['First', 'Third'], n_boot=50, seed=5)
    rs = rev['summary']
    assert rs['testable'] is False
    assert rs['status'] == 'not_testable'
    assert np.isnan(rs['spearman_rho_D'])
    assert np.isnan(rs['spearman_rho_D_refsplit'])

    verdict = evaluate_v1_verdict(df, rs, endpoint_stage='Third')
    assert verdict['criteria']['large_departure'] is True
    assert verdict['criteria']['systematic_dominance'] is True
    assert verdict['criteria']['reference_reversal'] == 'not_testable'
    assert verdict['status'] == 'partial'
