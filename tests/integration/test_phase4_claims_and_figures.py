"""Unit tests for Phase 4 mathematics (C4, C3b, I1), Paired Cross-Lineage synthesis, and synthesis figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itoa.paths import load_paths
from itoa.plotting.synthesis_figures import build_synthesis_figures
from itoa.statistics.identity_information import fitted_identity_mi
from itoa.statistics.paired_claims import paired_identity_information, paired_polycomb_dispersion_contrast
from itoa.statistics.tier2_claims import polycomb_lowq_hypermethylation
from itoa.synthesis import synthesize_studies


def test_c4_polycomb_lowq_hypermethylation_exact():
    """C4 recovers positive low-q (<0.2) Polycomb signed-slope excess over 1:k matched controls."""
    rng = np.random.default_rng(701)
    n_ref, n_eval, n_p = 15, 45, 600
    ages_ref = np.linspace(22, 34, n_ref)
    ages_eval = np.linspace(45, 80, n_eval)
    ages = np.concatenate([ages_ref, ages_eval])
    q = rng.uniform(0.03, 0.95, size=n_p)
    pc_mask = np.zeros(n_p, dtype=bool)
    pc_mask[:120] = True
    # Ensure plenty of low-q Polycomb and low-q non-Polycomb probes
    q[:80] = rng.uniform(0.03, 0.18, size=80)
    q[120:320] = rng.uniform(0.03, 0.18, size=200)

    beta = np.empty((len(ages), n_p), dtype=np.float64)
    for i, a in enumerate(ages):
        dec = max(a - 45.0, 0.0) / 10.0
        # Base slope for all low-q sites: +0.001/decade; Polycomb low-q adds +0.005/decade
        slope = np.where(q < 0.20, 0.001, -0.001) + np.where(pc_mask & (q < 0.20), 0.005, 0.0)
        beta[i] = np.clip(q + slope * dec + rng.normal(0.0, 0.008, size=n_p), 1e-4, 1 - 1e-4)

    ref_idx = np.arange(n_ref, dtype=np.int64)
    eval_idx = np.arange(n_ref, len(ages), dtype=np.int64)
    samples_eval = pd.DataFrame({
        'time': ages_eval,
        'sex': ['F' if i % 2 == 0 else 'M' for i in range(n_eval)],
    })
    cats = {'PC_PRC2_ESC': {'mask': pc_mask, 'family': 'polycomb', 'claim': 'C3'}}
    cgi = np.where(np.arange(n_p) % 2 == 0, 'Island', 'OpenSea')
    ptype = np.where(np.arange(n_p) % 3 == 0, 'I', 'II')

    c4 = polycomb_lowq_hypermethylation(
        beta, ref_idx, eval_idx, samples_eval, cats,
        covariates=['sex'], categorical=['sex'], cgi_class=cgi, probe_type=ptype,
        young_idx=eval_idx[:15], old_idx=eval_idx[-15:],
        n_boot=120, seed=42,
    )
    assert len(c4) == 1
    r = c4.iloc[0]
    assert r['category'] == 'PC_PRC2_ESC'
    assert r['n_matched_lowq'] >= 50
    assert abs(r['q_mean_treated'] - r['q_mean_control']) < 0.015
    assert r['ci_low'] > 0.0025
    assert 0.0035 < r['excess_slope'] < 0.0065
    assert r['band_excess_shift'] > 0.005


def test_paired_c3b_detects_lineage_specific_polycomb_dispersion():
    """C3b detects paired Polycomb delta_s2 excess present in PopA but absent in PopB on shared donors."""
    rng = np.random.default_rng(702)
    n_ref, n_y, n_o, n_p = 15, 25, 25, 500
    n_tot = n_ref + n_y + n_o
    q_base = rng.uniform(0.05, 0.90, size=n_p)
    pc_mask = np.zeros(n_p, dtype=bool)
    pc_mask[:80] = True

    beta_a = np.empty((n_tot, n_p), dtype=np.float64)
    beta_b = np.empty((n_tot, n_p), dtype=np.float64)
    for i in range(n_tot):
        is_old = i >= (n_ref + n_y)
        shared_bg = rng.normal(0.0, 0.018 if is_old else 0.010, size=n_p)
        # PopA has strong extra between-donor dispersion specifically on Polycomb in old donors
        pc_extra_a = rng.normal(0.0, 0.035, size=n_p) * (pc_mask if is_old else 0.0)
        beta_a[i] = np.clip(q_base + shared_bg + pc_extra_a + rng.normal(0.0, 0.005, size=n_p), 1e-4, 1 - 1e-4)
        beta_b[i] = np.clip(q_base + shared_bg + rng.normal(0.0, 0.005, size=n_p), 1e-4, 1 - 1e-4)

    ref_pos = np.arange(n_ref, dtype=np.int64)
    y_pos = np.arange(n_ref, n_ref + n_y, dtype=np.int64)
    o_pos = np.arange(n_ref + n_y, n_tot, dtype=np.int64)
    cats = {'PC_PRC2_ESC': {'mask': pc_mask, 'family': 'polycomb', 'claim': 'C3b'}}

    c3b, bal_a, bal_b, diag = paired_polycomb_dispersion_contrast(
        beta_a, beta_b, ref_pos, y_pos, o_pos, cats,
        pop_a='Mono', pop_b='CD4', n_boot=120, seed=42,
    )
    assert diag['max_quadratic_residual'] < 1e-12
    assert diag['max_kl_residual'] < 1e-12
    row = c3b[(c3b['category'] == 'PC_PRC2_ESC') & (c3b['metric'] == 'delta_s2')].iloc[0]
    assert row['excess_a_ci_low'] > 0.0
    assert row['diff_ci_low'] > 0.0
    assert row['diff_a_minus_b'] > 5e-4


def test_paired_i1_matches_identity_information_algebraically():
    """Chunked BLAS WLS paired_identity_information matches fitted_identity_mi to <1e-12 and detects MI drop."""
    rng = np.random.default_rng(703)
    n_ref, n_eval, n_p = 12, 48, 300
    ages = np.concatenate([np.linspace(22, 35, n_ref), np.linspace(45, 80, n_eval)])
    sex = np.array([i % 2 for i in range(n_ref + n_eval)], dtype=np.float64)

    # First 80 CpGs are strong lineage markers (q_a=0.15, q_b=0.85) that converge modestly with age
    q_a = np.where(np.arange(n_p) < 80, 0.15, 0.50)
    q_b = np.where(np.arange(n_p) < 80, 0.85, 0.50)
    beta_a = np.empty((len(ages), n_p), dtype=np.float64)
    beta_b = np.empty((len(ages), n_p), dtype=np.float64)
    for i, (a, sx) in enumerate(zip(ages, sex)):
        dec = max(a - 45.0, 0.0) / 10.0
        conv = np.where(np.arange(n_p) < 80, 0.025 * dec, 0.0)
        beta_a[i] = np.clip(q_a + conv + 0.01 * sx + rng.normal(0.0, 0.015, size=n_p), 1e-4, 1 - 1e-4)
        beta_b[i] = np.clip(q_b - conv + 0.01 * sx + rng.normal(0.0, 0.015, size=n_p), 1e-4, 1 - 1e-4)

    samples = pd.DataFrame({'time': ages, 'sex': ['M' if s > 0.5 else 'F' for s in sex]})
    ref_pos = np.arange(n_ref, dtype=np.int64)
    eval_pos = np.arange(n_ref, len(ages), dtype=np.int64)

    i1 = paired_identity_information(
        beta_a, beta_b, samples, ref_pos, eval_pos,
        pop_a='NeuN', pop_b='Sox10',
        covariates=['sex'], categorical=['sex'],
        age_grid=(50.0, 75.0),
        young_pos=eval_pos[:16], old_pos=eval_pos[-16:],
        panel_thresholds=(0.20,), n_boot=100, seed=42, chunk_size=64,
    )
    row = i1[i1['panel'] == 'ref_gap_ge_20'].iloc[0]
    assert row['n_cpg'] == 80
    # Verify exact algebraic match with direct fitted_identity_mi on the same 80 CpGs
    idx = np.flatnonzero(np.abs(beta_a[ref_pos].mean(axis=0) - beta_b[ref_pos].mean(axis=0)) >= 0.20)
    ev_ages = ages[eval_pos]
    ev_sex = sex[eval_pos]
    direct = fitted_identity_mi(
        beta_a[eval_pos][:, idx], ev_ages,
        beta_b[eval_pos][:, idx], ev_ages,
        grid=np.array([50.0, 75.0]), center=float(ev_ages.mean()), degree=1,
        cov1=ev_sex, cov2=ev_sex,
    )
    assert abs(row['I_young_bits'] - float(direct['curve'][0])) < 1e-12
    assert abs(row['I_old_bits'] - float(direct['curve'][1])) < 1e-12
    assert abs(row['delta_I_bits'] - float(direct['curve'][1] - direct['curve'][0])) < 1e-12
    assert row['delta_I_ci_high'] < 0.0
    assert row['pct_change_ci_high'] < -5.0


def test_synthesis_d4_paired_and_figures_end_to_end(tmp_path):
    """End-to-end test of D4 + paired study synthesis and all 4 synthesis figures with portable paths."""
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "t"\n')
    sdir = tmp_path / 'results' / 'studies' / 's_pre'
    (sdir / 'tier2').mkdir(parents=True)
    (sdir / 'study_manifest.json').write_text(json.dumps({
        'schema': 'itoa-study-config/1', 'id': 's_pre', 'title': 'Syn Pre',
        'standing': 'prespecified_replication', 'standing_notes': 'fresh',
        'dataset': 'SYN', 'populations': ['CD8'], 'executed_at': '2026-12-15T00:00:00+00:00',
        'population_runs': {'CD8': {'tier2': {'status': 'ok'}}},
    }))
    (sdir / 'STUDY_REPORT.md').write_text('# Syn Pre\n')
    pd.DataFrame([
        {'tier': 'tier1', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary', 'claim': 'G1', 'estimand': 'dD', 'metric': 'm:delta_D', 'unit': '1e-4 beta^2', 'estimate': 5.0, 'ci_low': 3.0, 'ci_high': 7.0, 'mesa_benchmark': 4.82, 'verdict': 'replicated', 'note': 'ok'},
        {'tier': 'tier2', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary', 'claim': 'C2', 'estimand': 'hannum', 'metric': 'CLK_Hannum:delta_Bc_excess', 'unit': '1e-5 beta^2', 'estimate': 200.0, 'ci_low': 150.0, 'ci_high': 250.0, 'mesa_benchmark': 186.0, 'verdict': 'replicated', 'note': 'ok'},
        {'tier': 'tier2', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary', 'claim': 'C4', 'estimand': 'PC_PRC2_ESC_lowq_hypermethylation', 'metric': 'PC_PRC2_ESC:lowq_slope_excess', 'unit': '1e-3 beta / decade', 'estimate': 1.2, 'ci_low': 0.8, 'ci_high': 1.6, 'mesa_benchmark': np.nan, 'verdict': 'replicated', 'note': 'ok'},
    ]).to_csv(sdir / 'replication_summary.csv', index=False)
    pd.DataFrame([
        {'claim': 'D2', 'metric': 'zero_crossing_q', 'estimate': 0.45, 'ci_low': 0.40, 'ci_high': 0.50, 'note': 'ok'},
        {'claim': 'D4', 'metric': 'typeII_over_typeI_abs_slope_ratio', 'estimate': 0.95, 'ci_low': 0.85, 'ci_high': 1.05, 'note': 'median (IQR)'},
    ]).to_csv(sdir / 'tier2' / 'direction_summary.csv', index=False)
    pd.DataFrame([
        {'stratum': s, 'q_mean': q, 'mean_slope_per_decade': (0.002 * (0.45 - q)), 'ci_low': (0.002 * (0.45 - q) - 0.0005), 'ci_high': (0.002 * (0.45 - q) + 0.0005)}
        for s in ('All', 'Island', 'NonIsland') for q in np.linspace(0.05, 0.95, 10)
    ]).to_csv(sdir / 'tier2' / 'direction_profile.csv', index=False)

    pdir = tmp_path / 'results' / 'paired' / 'p_pair'
    pdir.mkdir(parents=True)
    (pdir / 'PAIRED_REPORT.md').write_text('# Paired\n')
    (pdir / 'paired_manifest.json').write_text(json.dumps({
        'schema': 'itoa-paired-study/1', 'id': 'p_pair', 'title': 'Syn Pair',
        'standing': 'prespecified_replication', 'dataset_a': 'SYN', 'population_a': 'A',
        'dataset_b': 'SYN', 'population_b': 'B', 'n_paired_donors': 50, 'n_ref_pairs': 10,
        'n_eval_pairs': 40, 'n_shared_probes': 1000,
        'c3b_summary': [{
            'category': 'PC_PRC2_ESC', 'family': 'polycomb', 'metric': 'delta_s2',
            'excess_a_1e5': 20.0, 'excess_a_ci_low_1e5': 12.0, 'excess_a_ci_high_1e5': 28.0,
            'excess_b_1e5': 2.0, 'excess_b_ci_low_1e5': -4.0, 'excess_b_ci_high_1e5': 8.0,
            'diff_1e5': 18.0, 'diff_ci_low_1e5': 5.0, 'diff_ci_high_1e5': 30.0,
        }],
        'i1_summary': [{'panel': 'ref_gap_ge_20', 'n_cpg': 100, 'I_young_bits': 0.35, 'I_old_bits': 0.34, 'delta_I_bits': -0.01, 'delta_I_ci_low': -0.02, 'delta_I_ci_high': 0.005, 'pct_change': -2.8, 'pct_change_ci_low': -5.7, 'pct_change_ci_high': 1.4}],
    }))

    paths = load_paths(repo_root=tmp_path, data_root=tmp_path / 'data', results_root=tmp_path / 'results')
    ledger = synthesize_studies(paths=paths, overwrite=True)
    assert len(ledger['paired_studies']) == 1
    assert len(ledger['studies'][0]['d4_probe_chemistry']) == 1
    ledger_md = (tmp_path / 'results' / 'studies' / 'REPLICATION_LEDGER.md').read_text()
    # Per-population excesses (with 95% CIs) appear alongside the paired difference in REPLICATION_LEDGER.md
    assert '`A` +20.00 [+12.00, +28.00]' in ledger_md
    assert '`B` +2.00 [-4.00, +8.00]' in ledger_md

    # Verify _render_paired_report prints per-population excesses with 95% CIs AND primary donor-boot I5 labels
    from itoa.paired_studies import _render_paired_report
    c3b_tbl = pd.DataFrame([{
        'category': 'PC_PRC2_ESC', 'family': 'polycomb', 'metric': 'delta_s2',
        'excess_a': 20e-5, 'excess_a_ci_low': 12e-5, 'excess_a_ci_high': 28e-5,
        'excess_b': 2e-5, 'excess_b_ci_low': -4e-5, 'excess_b_ci_high': 8e-5,
        'diff_a_minus_b': 18e-5, 'diff_ci_low': 5e-5, 'diff_ci_high': 30e-5,
    }])
    i5_tbl = pd.DataFrame([{
        'panel': 'loyfer_published_42', 'n_markers': 42,
        'donor_boot_verdict': 'unadj_unresolved',
        'unadj_slope_per_decade': -6.7e-3, 'unadj_ci_low': -14.5e-3, 'unadj_ci_high': 0.5e-3,
        'adj_slope_per_decade': -2.7e-3, 'adj_ci_low': -10.0e-3, 'adj_ci_high': 3.9e-3,
        'attenuation_pct': 60.2, 'corr_score_with_purity': 0.424,
        'cpg_perm_null_mean': 4.1e-3, 'cpg_perm_excess_per_decade': -10.8e-3, 'cpg_perm_p_two_sided': 0.0005,
    }])
    paired_md = _render_paired_report(
        {
            'id': 'p_pair', 'title': 'Syn Pair', 'standing': 'prespecified_replication', 'standing_notes': 'ok',
            'dataset_a': 'SYN', 'population_a': 'A', 'dataset_b': 'SYN', 'population_b': 'B',
            'n_paired_donors': 50, 'n_ref_pairs': 10, 'n_eval_pairs': 40, 'n_young_pairs': 20, 'n_old_pairs': 20,
            'n_shared_probes': 1000, 'executed_at': '2026-12-17T00:00:00+00:00',
        },
        c3b_tbl, pd.DataFrame(), i5_df=i5_tbl,
    )
    assert '+20.00 [+12.00, +28.00]' in paired_md
    assert '+2.00 [-4.00, +8.00]' in paired_md
    assert 'Primary Verdict (donor-boot)' in paired_md
    assert 'Descriptive CpG-Perm `p` (donors fixed)' in paired_md
    assert '**unadj_unresolved**' in paired_md

    prov = build_synthesis_figures(paths=paths)
    assert len(prov['figures']) == 4
    fdir = tmp_path / 'results' / 'studies' / 'figures'
    for fid in ('fig1_tier1_forest', 'fig2_direction_profiles', 'fig3_functional_crossover', 'fig4_paired_and_sensitivity'):
        assert (fdir / f'{fid}.png').is_file()
        assert (fdir / f'{fid}.svg').is_file()
    assert '/Users/' not in (fdir / 'FIGURE_PROVENANCE.json').read_text()
    assert '/Users/' not in (fdir / 'FIGURE_LEGENDS.md').read_text()
