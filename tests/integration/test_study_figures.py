"""Unit tests for Layer 1 per-dataset figure generation (itoa.plotting.study_figures)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from itoa.paths import load_paths
from itoa.plotting.study_figures import (
    _fmt_cohort,
    build_adult_study_figures,
    build_developmental_study_figures,
    build_paired_study_figures,
    build_sequencing_study_figures,
)


def _strict_loads(path: Path) -> dict:
    def _reject(token: str) -> None:
        raise ValueError(f'Non-standard JSON token: {token}')
    return json.loads(path.read_text(encoding='utf-8'), parse_constant=_reject)


def test_fmt_cohort_handles_numeric_and_text_labels():
    assert _fmt_cohort(40.0) == '40s'
    assert _fmt_cohort('60') == '60s'
    assert _fmt_cohort('young') == 'young'
    assert _fmt_cohort(45.5) == '45.5'


def test_build_adult_study_figures_and_overwrite_guard(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'pyproject.toml').parent.mkdir(parents=True)
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    study_id = 'synthetic_adult'
    sdir = repo / 'results' / 'studies' / study_id
    mdir = sdir / 'primary'
    t2dir = sdir / 'tier2'
    mdir.mkdir(parents=True)
    t2dir.mkdir(parents=True)

    (sdir / 'study_manifest.json').write_text(json.dumps({
        'id': study_id,
        'dataset': 'SYNTH1',
        'standing': 'prespecified_replication',
        'populations': ['CD14'],
        'population_runs': {'CD14': {'models': {'primary': {'role': 'primary'}}}},
    }))

    pd.DataFrame([
        {'region': 'All', 'time': 30, 'distortion': 0.0008},
        {'region': 'All', 'time': 50, 'distortion': 0.0012},
        {'region': 'All', 'time': 70, 'distortion': 0.0016},
        {'region': 'PRC2_Strong', 'time': 30, 'distortion': 0.0010},
        {'region': 'PRC2_Strong', 'time': 50, 'distortion': 0.0015},
        {'region': 'PRC2_Strong', 'time': 70, 'distortion': 0.0021},
        {'region': 'Active_TSS', 'time': 30, 'distortion': 0.0005},
        {'region': 'Active_TSS', 'time': 50, 'distortion': 0.0006},
        {'region': 'Active_TSS', 'time': 70, 'distortion': 0.0008},
    ]).to_csv(mdir / 'sample_metrics.csv', index=False)

    pd.DataFrame([
        {'region': 'All', 'cohort': 40.0, 'n_donors': 10, 'corrected_drift': 0.0004, 'sample_dispersion': 0.0005, 'total_distortion': 0.0009},
        {'region': 'All', 'cohort': 60.0, 'n_donors': 12, 'corrected_drift': 0.0007, 'sample_dispersion': 0.0008, 'total_distortion': 0.0015},
    ]).to_csv(mdir / 'cohort_decomposition.csv', index=False)

    rr_rows = []
    for reg in ('All', 'PRC2_Strong', 'Active_TSS'):
        for outc in ('distortion', 'entropy', 'jsd'):
            for mod in ('adjusted', 'unadjusted'):
                rr_rows.append({
                    'region': reg, 'outcome': outc, 'term': 'time', 'model': mod,
                    'estimate': 2e-5, 'ci_low': 1e-5, 'ci_high': 3e-5,
                })
    pd.DataFrame(rr_rows).to_csv(mdir / 'regression_results.csv', index=False)

    pd.DataFrame([
        {'stratum': 'All', 'q_mean': 0.1, 'mean_slope_per_decade': 0.002, 'ci_low': 0.001, 'ci_high': 0.003},
        {'stratum': 'All', 'q_mean': 0.9, 'mean_slope_per_decade': -0.002, 'ci_low': -0.003, 'ci_high': -0.001},
    ]).to_csv(t2dir / 'direction_profile.csv', index=False)
    pd.DataFrame([
        {'metric': 'zero_crossing_q', 'estimate': 0.55, 'ci_low': 0.50, 'ci_high': 0.60},
        {'metric': 'typeII_over_typeI_abs_slope_ratio', 'estimate': 1.15, 'ci_low': 1.02, 'ci_high': 1.28},
    ]).to_csv(t2dir / 'direction_summary.csv', index=False)
    pd.DataFrame([
        {'stratum': 'All', 'metric': 'L_D_db', 'q_mean': 0.1, 'estimate': 0.4, 'ci_low': 0.1, 'ci_high': 0.7},
        {'stratum': 'All', 'metric': 'L_D_db', 'q_mean': 0.9, 'estimate': 0.6, 'ci_low': 0.2, 'ci_high': 1.0},
    ]).to_csv(t2dir / 'q_stratified_profile.csv', index=False)
    pd.DataFrame([
        {'category': 'PC_PRC2_ESC', 'family': 'polycomb', 'metric': 'delta_Bc', 'excess_estimate': 1e-5, 'ci_low': 0.0, 'ci_high': 2e-5},
        {'category': 'PC_PRC2_ESC', 'family': 'polycomb', 'metric': 'delta_s2', 'excess_estimate': 3e-5, 'ci_low': 1e-5, 'ci_high': 5e-5},
        {'category': 'CLK_Hannum', 'family': 'clock', 'metric': 'delta_Bc', 'excess_estimate': 8e-5, 'ci_low': 4e-5, 'ci_high': 12e-5},
        {'category': 'CLK_Hannum', 'family': 'clock', 'metric': 'delta_s2', 'excess_estimate': 1e-5, 'ci_low': 0.0, 'ci_high': 2e-5},
    ]).to_csv(t2dir / 'category_contrasts.csv', index=False)
    pd.DataFrame([
        {'category': 'PC_PRC2_ESC', 'n_matched_lowq': 500, 'excess_slope': 0.002, 'ci_low': 0.001, 'ci_high': 0.003},
    ]).to_csv(t2dir / 'c4_lowq_hypermethylation.csv', index=False)
    pd.DataFrame([
        {
            'pair_type': 'clock_vs_polycomb', 'category_a': 'CLK_Hannum', 'category_b': 'PC_PRC2_ESC',
            'diff_delta_Bc': 7e-5, 'diff_delta_Bc_ci_low': 3e-5, 'diff_delta_Bc_ci_high': 11e-5,
            'diff_delta_s2': -2e-5, 'diff_delta_s2_ci_low': -4e-5, 'diff_delta_s2_ci_high': 0.0,
        },
    ]).to_csv(t2dir / 's1_crossover_contrasts.csv', index=False)
    pd.DataFrame([
        {
            'region': 'All', 'outcome': 'distortion', 'term': 'time', 'model': 'adjusted',
            'estimate_unmasked': 2e-5, 'ci_low_unmasked': 1e-5, 'ci_high_unmasked': 3e-5,
            'estimate_masked': 2.1e-5, 'ci_low_masked': 1.1e-5, 'ci_high_masked': 3.1e-5,
        },
    ]).to_csv(sdir / 'probe_mask_sensitivity_comparison.csv', index=False)

    paths = load_paths(repo_root=repo, environ={})
    prov = build_adult_study_figures(study_id, paths=paths, overwrite=False)
    assert prov['schema'] == 'itoa-study-figures/1'
    assert prov['layer'] == 'layer1_dataset_study'
    assert len(prov['figures']) == 4

    fig_dir = sdir / 'figures'
    strict_prov = _strict_loads(fig_dir / 'FIGURE_PROVENANCE.json')
    assert len(strict_prov['figures']) == 4
    for rec in strict_prov['figures']:
        assert (fig_dir / f"{rec['id']}.png").is_file()
        assert (fig_dir / f"{rec['id']}.svg").is_file()
        assert (fig_dir / f"{rec['id']}_legend.md").is_file()

    with pytest.raises(FileExistsError):
        build_adult_study_figures(study_id, paths=paths, overwrite=False)
    prov2 = build_adult_study_figures(study_id, paths=paths, overwrite=True)
    assert len(prov2['figures']) == 4


def test_build_paired_developmental_and_padlock_figures(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'pyproject.toml').parent.mkdir(parents=True)
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    paths = load_paths(repo_root=repo, environ={})

    # 1. Paired study
    pdir = repo / 'results' / 'paired' / 'syn_paired'
    pdir.mkdir(parents=True)
    (pdir / 'paired_manifest.json').write_text(json.dumps({
        'id': 'syn_paired', 'dataset_a': 'D1', 'dataset_b': 'D1',
        'population_a': 'CD14', 'population_b': 'CD4', 'standing': 'prespecified_replication',
    }))
    c3b_rows = []
    for cat, fam in (('PC_PRC2_ESC', 'polycomb'), ('CLK_Hannum', 'clock')):
        for met in ('delta_D', 'delta_Bc', 'delta_s2', 'L_D_db'):
            c3b_rows.append({
                'category': cat, 'family': fam, 'metric': met,
                'diff_a_minus_b': 2e-5 if met != 'L_D_db' else 2.5,
                'diff_ci_low': 1e-5 if met != 'L_D_db' else 1.0,
                'diff_ci_high': 3e-5 if met != 'L_D_db' else 4.0,
            })
    pd.DataFrame(c3b_rows).to_csv(pdir / 'c3b_paired_category_contrasts.csv', index=False)
    pd.DataFrame([
        {'panel': 'All', 'n_cpg': 1000, 'pct_change': 5.0, 'pct_change_ci_low': 1.0, 'pct_change_ci_high': 9.0},
    ]).to_csv(pdir / 'i1_identity_information.csv', index=False)
    pd.DataFrame([
        {'metric': 'L_D_db', 'unit': 'dB', 'diff_b_minus_a': 0.3, 'diff_ci_low': -0.5, 'diff_ci_high': 1.1},
        {'metric': 'delta_D', 'unit': 'beta^2', 'diff_b_minus_a': 1e-4, 'diff_ci_low': -2e-4, 'diff_ci_high': 4e-4},
    ]).to_csv(pdir / 'c8_paired_departure.csv', index=False)
    pd.DataFrame([
        {'category': 'PC_PRC2_ESC', 'status': 'matched', 'smd_q_ref': 0.02},
    ]).to_csv(pdir / 'c3b_balance_a.csv', index=False)

    p_prov = build_paired_study_figures('syn_paired', paths=paths, overwrite=False)
    assert len(p_prov['figures']) == 1
    assert _strict_loads(pdir / 'figures' / 'FIGURE_PROVENANCE.json')['kind'] == 'paired_cross_lineage'

    # 2. Developmental study
    ddir = repo / 'results' / 'developmental' / 'syn_dev'
    ddir.mkdir(parents=True)
    (ddir / 'developmental_manifest.json').write_text(json.dumps({
        'id': 'syn_dev', 'dataset': 'DDEV', 'population': 'Cortex',
        'stage_order': ['Fetal', 'Adult'],
        'v1_verdict': {'status': 'confirmed', 'endpoint_stage': 'Adult', 'thresholds': {'adult_benchmark_D_mesa': 0.0014}},
    }))
    pd.DataFrame([
        {'direction': 'forward', 'stage': 'Fetal', 'D': 0.002, 'D_ci_low': 0.001, 'D_ci_high': 0.003, 'D_refsplit': 0.001},
        {'direction': 'forward', 'stage': 'Adult', 'D': 0.020, 'D_ci_low': 0.018, 'D_ci_high': 0.022, 'D_refsplit': 0.019},
        {'direction': 'reversed', 'stage': 'Fetal', 'D': 0.020, 'D_ci_low': 0.018, 'D_ci_high': 0.022, 'D_refsplit': 0.019},
        {'direction': 'reversed', 'stage': 'Adult', 'D': 0.002, 'D_ci_low': 0.001, 'D_ci_high': 0.003, 'D_refsplit': 0.001},
    ]).to_csv(ddir / 'reference_reversal.csv', index=False)
    pd.DataFrame([
        {'region': 'All', 'stage': 'Fetal', 'is_reference': True, 'Bc': 0.0, 's2': 0.002, 'systematic_share_bc': 0.0, 'KL_mu': 0.0, 'I_exact': 0.001},
        {'region': 'All', 'stage': 'Adult', 'is_reference': False, 'Bc': 0.018, 's2': 0.002, 'systematic_share_bc': 0.9, 'KL_mu': 0.05, 'I_exact': 0.005},
    ]).to_csv(ddir / 'stage_decomposition.csv', index=False)

    d_prov = build_developmental_study_figures('syn_dev', paths=paths, overwrite=False)
    assert len(d_prov['figures']) == 1
    assert _strict_loads(ddir / 'figures' / 'FIGURE_PROVENANCE.json')['kind'] == 'developmental_v1'

    # 3. Padlock sequencing study (verifies cg_ca_coupling_summary + n_bio_donors + model deduplication)
    sdir = repo / 'results' / 'sequencing' / 'syn_padlock'
    sdir.mkdir(parents=True)
    (sdir / 'sequencing_manifest.json').write_text(json.dumps({
        'id': 'syn_padlock', 'kind': 'count_continuous_padlock',
        'dataset': 'GSE110728', 'population': 'NeuNPos_PadlockSeq', 'assembly': 'hg19',
        'n_bio_donors': 106, 'n_cpg': 96249,
        'cg_ca_coupling_summary': {
            'n_donors': 106, 'median_n_windows': 56593.5,
            'mean_coupling_slope': 0.2115, 'mean_spearman_beta': 0.3051,
            'hc3_slope_adjusted': {'slope_per_decade': 0.0014, 'p_value': 0.64},
        },
    }))
    pd.DataFrame([
        {'region': 'All', 'time': 60.0, 'D_corr': 0.005},
        {'region': 'All', 'time': 80.0, 'D_corr': 0.006},
    ]).to_csv(sdir / 'donor_table.csv', index=False)
    pd.DataFrame([
        {'region': 'All', 'outcome': 'D_corr', 'model': 'adjusted', 'slope_per_decade': -0.005, 'ci_low': -0.014, 'ci_high': 0.003},
        {'region': 'All', 'outcome': 'D_corr', 'model': 'unadjusted', 'slope_per_decade': -0.006, 'ci_low': -0.013, 'ci_high': 0.002},
    ]).to_csv(sdir / 'slopes.csv', index=False)
    pd.DataFrame([
        {'replicate_type': 'Sequencing replicate', 'binomial_expected_msd': 0.002, 'empirical_msd': 0.0018, 'ratio_emp_to_binom': 0.9},
    ]).to_csv(sdir / 'replicate_audit.csv', index=False)
    pd.DataFrame([
        {'time': 60.0, 'slope': 0.21},
        {'time': 75.0, 'slope': 0.22},
        {'time': 90.0, 'slope': 0.21},
    ]).to_csv(sdir / 'cg_ca_coupling.csv', index=False)

    q_prov = build_sequencing_study_figures('syn_padlock', paths=paths, overwrite=False)
    assert len(q_prov['figures']) == 1
    leg_text = (sdir / 'figures' / 'seq_fig1_neun_padlock_legend.md').read_text(encoding='utf-8')
    assert '106 biological donors' in leg_text
    assert _strict_loads(sdir / 'figures' / 'FIGURE_PROVENANCE.json')['kind'] == 'count_continuous_padlock'
