"""Unit tests for Phase 3 Tier 2 annotation loaders, pure float64 claim mathematics, and end-to-end study execution."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from itoa.io.annotations import assign_cgi_class, biolearn_clock_csv, ucsc_cpg_islands
from itoa.paths import load_paths
from itoa.statistics.tier2_claims import direction_profile, matched_category_contrasts, q_stratified_profile
from itoa.studies import run_study, validate_study_config


def test_ucsc_cgi_and_clock_loaders(tmp_path):
    # Clock CSV with (Intercept) and cg probes
    clk = tmp_path / 'Hannum.csv'
    clk.write_text('CpGmarker,CoefficientTraining\n(Intercept),12.5\ncg00000001,-1.5\ncg00000002,2.25\n')
    cdf = biolearn_clock_csv(clk)
    assert list(cdf.index) == ['cg00000001', 'cg00000002']
    assert np.allclose(cdf['coefficient'].to_numpy(), [-1.5, 2.25])

    # UCSC cpgIslandExt with overlapping islands
    isl_p = tmp_path / 'cpgIslandExt.txt.gz'
    with gzip.open(isl_p, 'wt') as f:
        f.write('1\tchr1\t10000\t10500\tCpG: 50\t500\t50\t300\t20\t60\t0.8\n')
        f.write('2\tchr1\t10400\t10800\tCpG: 40\t400\t40\t250\t20\t60\t0.8\n')
    idf = ucsc_cpg_islands(isl_p)
    assert len(idf) == 2

    # Probes at 0-based positions: inside (10200), shore (12000 -> dist=1201), shelf (13500 -> dist=2701), open sea (20000)
    probes = pd.DataFrame(
        {'chrom': ['1', '1', '1', '1', '2'], 'position': [10200, 12000, 13500, 20000, 5000]},
        index=['cg1', 'cg2', 'cg3', 'cg4', 'cg5'],
    )
    cls = assign_cgi_class(probes, idf, position_base=0, probe_assembly='hg19', island_assembly='hg19')
    assert list(cls) == ['Island', 'Shore', 'Shelf', 'OpenSea', 'OpenSea']

    with pytest.raises(ValueError, match='assembly mismatch'):
        assign_cgi_class(probes, idf, position_base=0, probe_assembly='hg19', island_assembly='hg38')


def test_q_stratified_profile_detects_g4_intermediate_peak():
    rng = np.random.default_rng(101)
    n_ref, n_y, n_o = 15, 20, 20
    n_p = 700
    # 100 probes in each of 7 q strata
    q_targets = np.concatenate([
        np.full(100, 0.025),
        np.full(100, 0.12),
        np.full(100, 0.30),
        np.full(100, 0.50),
        np.full(100, 0.70),
        np.full(100, 0.85),
        np.full(100, 0.96),
    ])
    ref = np.clip(q_targets[None, :] + rng.normal(0.0, 0.01, size=(n_ref, n_p)), 1e-4, 1 - 1e-4)
    young = np.clip(q_targets[None, :] + rng.normal(0.0, 0.015, size=(n_y, n_p)), 1e-4, 1 - 1e-4)
    # Largest relative dispersion jump at q ~ 0.5 (4x SD -> +12 dB); tiny jump at extremes
    sd_old = np.where((q_targets >= 0.4) & (q_targets < 0.6), 0.06, 0.017)
    old = np.clip(q_targets[None, :] + rng.normal(0.0, sd_old[None, :], size=(n_o, n_p)), 1e-4, 1 - 1e-4)
    beta = np.vstack([ref, young, old])
    cgi = np.where(np.arange(n_p) % 2 == 0, 'Island', 'OpenSea')

    prof, g4, diag = q_stratified_profile(
        beta, np.arange(n_ref), np.arange(n_ref, n_ref + n_y), np.arange(n_ref + n_y, n_ref + n_y + n_o),
        cgi_class=cgi, min_bin_cpg=20, n_boot=60, seed=7,
    )
    assert diag['max_quadratic_residual'] < 1e-12
    assert diag['max_kl_residual'] < 1e-12
    assert not prof.empty
    for cname in ('mid_vs_low_L_D_db', 'mid_vs_high_L_D_db'):
        row = g4[g4['contrast'] == cname].iloc[0]
        assert float(row['estimate']) > 4.0 and float(row['ci_low']) > 0.0


def test_direction_profile_zero_crossing_d1_and_d4():
    rng = np.random.default_rng(202)
    n_eval, n_p = 60, 2000
    ages = np.linspace(45.0, 85.0, n_eval)
    sex = np.where(np.arange(n_eval) % 2 == 0, 'F', 'M')
    samples = pd.DataFrame({'time': ages, 'Sex': sex})
    q = np.linspace(0.02, 0.98, n_p)

    # Case A: exact symmetric drift toward 0.5 -> zero crossing at q* == 0.50
    slope_sym = -0.025 * (q - 0.50)  # per decade
    beta_sym = np.clip(
        q[None, :] + ((ages - 45.0) / 10.0)[:, None] * slope_sym[None, :] + rng.normal(0.0, 0.008, size=(n_eval, n_p)),
        1e-4, 1 - 1e-4,
    )
    _, sum_sym = direction_profile(beta_sym, samples, q, covariates=['Sex'], categorical=['Sex'], min_bin_cpg=50, n_boot=40, seed=11)
    q_star_sym = float(sum_sym[sum_sym['metric'] == 'zero_crossing_q'].iloc[0]['estimate'])
    assert abs(q_star_sym - 0.50) < 0.04

    # Case B: asymmetric crossing near q* = 0.18 + CGI gain at low q + Type II 1.7x Type I magnitude
    cgi = np.where(np.arange(n_p) % 2 == 0, 'Island', 'OpenSea')
    ptype = np.where((np.arange(n_p) // 2) % 2 == 0, 'I', 'II')
    scale_pt = np.where(ptype == 'II', 1.7, 1.0)
    slope_asym = -0.020 * (q - 0.18) * scale_pt
    # Boost CGI gain at 0.1 <= q < 0.25 so Island > NonIsland while All zero crossing stays ~0.22
    slope_asym += np.where((cgi == 'Island') & (q >= 0.10) & (q < 0.25), 0.008, 0.0)
    beta_asym = np.clip(
        q[None, :] + ((ages - 45.0) / 10.0)[:, None] * slope_asym[None, :] + rng.normal(0.0, 0.006, size=(n_eval, n_p)),
        1e-4, 1 - 1e-4,
    )
    _, sum_asym = direction_profile(
        beta_asym, samples, q, covariates=['Sex'], categorical=['Sex'],
        cgi_class=cgi, probe_type=ptype, min_bin_cpg=30, n_boot=50, seed=12,
    )
    row_bh = sum_asym[sum_asym['metric'] == 'zero_crossing_below_half'].iloc[0]
    assert float(row_bh['estimate']) > 0.20 and float(row_bh['ci_low']) > 0.10
    row_d1 = sum_asym[sum_asym['metric'] == 'island_minus_nonisland_slope_q10_30'].iloc[0]
    assert float(row_d1['estimate']) > 0.003 and float(row_d1['ci_low']) > 0.0
    row_d1b = sum_asym[sum_asym['metric'] == 'nonisland_mean_slope_q20_50'].iloc[0]
    assert float(row_d1b['estimate']) < 0.0 and float(row_d1b['ci_high']) < 0.0
    row_d4 = sum_asym[sum_asym['metric'] == 'typeII_over_typeI_abs_slope_ratio'].iloc[0]
    assert 1.3 < float(row_d4['estimate']) < 2.2


def test_matched_category_contrasts_and_s1_crossover():
    rng = np.random.default_rng(303)
    n_ref, n_y, n_o = 15, 22, 22
    n_p = 1200
    q = rng.uniform(0.15, 0.85, size=n_p)
    cgi = np.where(np.arange(n_p) % 2 == 0, 'Island', 'OpenSea')
    ptype = np.where((np.arange(n_p) // 2) % 2 == 0, 'I', 'II')

    m_clk = np.zeros(n_p, dtype=bool); m_clk[:60] = True
    m_prc2 = np.zeros(n_p, dtype=bool); m_prc2[60:220] = True
    m_tssa = np.zeros(n_p, dtype=bool); m_tssa[220:380] = True

    ref = np.clip(q[None, :] + rng.normal(0.0, 0.015, size=(n_ref, n_p)), 1e-4, 1 - 1e-4)
    young = np.clip(q[None, :] + rng.normal(0.0, 0.020, size=(n_y, n_p)), 1e-4, 1 - 1e-4)
    # Background old: moderate dispersion sd = 0.030
    sd_old = np.full(n_p, 0.030)
    # PRC2: higher dispersion growth (sd = 0.065), zero mean drift
    sd_old[m_prc2] = 0.065
    # TssA: damped dispersion growth (sd = 0.020)
    sd_old[m_tssa] = 0.020
    # Clock: pure systematic mean shift (+0.07), same baseline dispersion as young (0.020)
    sd_old[m_clk] = 0.020
    shift_old = np.where(m_clk, 0.07, 0.0)
    old = np.clip(q[None, :] + shift_old[None, :] + rng.normal(0.0, sd_old[None, :], size=(n_o, n_p)), 1e-4, 1 - 1e-4)
    beta = np.vstack([ref, young, old])

    cats = {
        'CLK_Hannum': {'mask': m_clk, 'family': 'clock', 'claim': 'C2'},
        'PC_PRC2_ESC': {'mask': m_prc2, 'family': 'polycomb', 'claim': 'C3'},
        'REG_TssA_own': {'mask': m_tssa, 'family': 'regulatory_active', 'claim': 'C6'},
    }
    cdf, bal, s1, diag = matched_category_contrasts(
        beta, np.arange(n_ref), np.arange(n_ref, n_ref + n_y), np.arange(n_ref + n_y, n_ref + n_y + n_o),
        cats, cgi_class=cgi, probe_type=ptype,
        s1_pairs=[('CLK_Hannum', 'PC_PRC2_ESC')], n_boot=60, seed=17,
    )
    assert diag['max_quadratic_residual'] < 1e-12
    assert (bal['status'] == 'matched').all()
    assert float(bal['smd_q_ref'].abs().max()) < 0.25

    c_clk = cdf[(cdf['category'] == 'CLK_Hannum') & (cdf['metric'] == 'delta_Bc')].iloc[0]
    assert float(c_clk['excess_estimate']) > 0 and float(c_clk['ci_low']) > 0

    c_prc2 = cdf[(cdf['category'] == 'PC_PRC2_ESC') & (cdf['metric'] == 'delta_s2')].iloc[0]
    assert float(c_prc2['excess_estimate']) > 0 and float(c_prc2['ci_low']) > 0

    c_tssa = cdf[(cdf['category'] == 'REG_TssA_own') & (cdf['metric'] == 'delta_s2')].iloc[0]
    assert float(c_tssa['excess_estimate']) < 0 and float(c_tssa['ci_high']) < 0

    assert len(s1) == 1 and bool(s1.iloc[0]['crossover_resolved']) is True
    assert float(s1.iloc[0]['diff_delta_Bc_ci_low']) > 0
    assert float(s1.iloc[0]['diff_delta_s2_ci_high']) < 0


def test_study_runner_with_tier2_end_to_end(tmp_path):
    """End-to-end synthetic Study Config with tier2 enabled, verifying outputs, verdicts, and portable paths."""
    rng = np.random.default_rng(404)
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "t"\n')
    for d in ('config/manifests', 'config/recipes', 'config/references', 'config/studies', 'data/SYN3', 'data/ann', 'docs/replication_plan'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)

    n_p = 2400
    pids = [f'cg{i:08d}' for i in range(n_p)]
    positions = [10000 + i * 125 for i in range(n_p)]
    man_p = tmp_path / 'data' / 'ann' / 'man.tsv.gz'
    with gzip.open(man_p, 'wt') as f:
        f.write('Probe_ID\tCpG_chrm\tCpG_beg\ttype\n')
        for i, (pid, pos) in enumerate(zip(pids, positions)):
            f.write(f'{pid}\tchr1\t{pos}\t{"I" if i % 2 == 0 else "II"}\n')

    mask_p = tmp_path / 'data' / 'ann' / 'mask.tsv.gz'
    with gzip.open(mask_p, 'wt') as f:
        f.write('Probe_ID\tM_general\tmaskUniq\n')
        for pid in pids:
            f.write(f'{pid}\tFALSE\tNA\n')

    bed_p = tmp_path / 'data' / 'ann' / 'own.bed.gz'
    esc_p = tmp_path / 'data' / 'ann' / 'esc.bed.gz'
    for bp in (bed_p, esc_p):
        with gzip.open(bp, 'wt') as f:
            f.write('chr1\t9000\t60000\t1_TssA\n')
            f.write('chr1\t60000\t110000\t4_Tx\n')
            f.write('chr1\t110000\t160000\t7_Enh\n')
            f.write('chr1\t160000\t210000\t9_Het\n')
            f.write('chr1\t210000\t260000\t10_TssBiv\n')
            f.write('chr1\t260000\t320000\t13_ReprPC\n')

    isl_p = tmp_path / 'data' / 'ann' / 'cgi.txt.gz'
    with gzip.open(isl_p, 'wt') as f:
        for start in range(10000, 300000, 10000):
            f.write(f'1\tchr1\t{start}\t{start + 5000}\tCpG: 30\t5000\t30\t150\t20\t60\t0.8\n')

    clk_p = tmp_path / 'data' / 'ann' / 'hannum.csv'
    clk_p.write_text('CpGmarker,CoefficientTraining\n' + '\n'.join(f'{pids[i]},1.0' for i in range(40)) + '\n')

    catalog = {
        'schema': 'itoa-reference-assets/1',
        'compartment_presets': {'roadmap_15state_standard': {'regions': {'Active_TSS': [1, 2], 'Transcribed': [3, 4, 5], 'Het_Quies': [9, 15], 'Bivalent': [10, 11, 12], 'PRC2_Strong': [13]}}},
        'assets': {
            'syn_man': {'kind': 'probe_manifest', 'format': 'zhou_manifest_tsv', 'genome_build': 'hg19', 'position_base': 0, 'root': 'data', 'path': 'ann/man.tsv.gz', 'description': 'm', 'checksum_status': 'not recorded'},
            'syn_mask': {'kind': 'probe_mask', 'format': 'zhou_mask_tsv', 'genome_build': 'hg38', 'root': 'data', 'path': 'ann/mask.tsv.gz', 'description': 'm', 'checksum_status': 'not recorded'},
            'syn_bed': {'kind': 'chromatin_segmentation', 'format': 'chromhmm_bed15', 'genome_build': 'hg19', 'root': 'data', 'path': 'ann/own.bed.gz', 'description': 'm', 'checksum_status': 'not recorded'},
            'syn_esc': {'kind': 'chromatin_segmentation', 'format': 'chromhmm_bed15', 'genome_build': 'hg19', 'root': 'data', 'path': 'ann/esc.bed.gz', 'description': 'm', 'checksum_status': 'not recorded'},
            'syn_cgi': {'kind': 'cpg_islands', 'format': 'ucsc_cpg_islands_tsv', 'genome_build': 'hg19', 'root': 'data', 'path': 'ann/cgi.txt.gz', 'description': 'm', 'checksum_status': 'not recorded'},
            'syn_clk': {'kind': 'clock_panel', 'format': 'biolearn_clock_csv', 'genome_build': 'probe_id', 'root': 'data', 'path': 'ann/hannum.csv', 'description': 'm', 'checksum_status': 'not recorded'},
        },
    }
    (tmp_path / 'config' / 'references' / 'assets.yaml').write_text(yaml.safe_dump(catalog))

    ages = [25 + i * 2 for i in range(10)] + [46 + i for i in range(8)] + [66 + i for i in range(8)]
    sids = [f'S{i:02d}' for i in range(len(ages))]
    q = rng.permutation(np.linspace(0.03, 0.97, n_p))
    mat = np.zeros((n_p, len(ages)), dtype=np.float64)
    for j, age in enumerate(ages):
        shift = np.where(np.arange(n_p) < 40, 0.002 * max(age - 45, 0), -0.0005 * (q - 0.15) * max(age - 45, 0))
        sd = 0.015 + (0.0008 * max(age - 45, 0) if age >= 45 else 0.0)
        mat[:, j] = np.clip(q + shift + rng.normal(0.0, sd, size=n_p), 1e-4, 1 - 1e-4)

    with gzip.open(tmp_path / 'data' / 'SYN3' / 'series.txt.gz', 'wt') as f:
        f.write('!Sample_geo_accession\t' + '\t'.join(f'"{s}"' for s in sids) + '\n')
        f.write('!Sample_title\t' + '\t'.join(f'"{s}"' for s in sids) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"age: {a}"' for a in ages) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"sex: {"F" if i % 2 == 0 else "M"}"' for i in range(len(ages))) + '\n')
        f.write('!Sample_characteristics_ch1\t' + '\t'.join(f'"donor: D{i:02d}"' for i in range(len(ages))) + '\n')
        f.write('!series_matrix_table_begin\n!series_matrix_table_end\n')

    df_m = pd.DataFrame(mat, columns=sids)
    df_m.insert(0, 'ID_REF', pids)
    df_m.to_csv(tmp_path / 'data' / 'SYN3' / 'beta.csv.gz', index=False, compression='gzip')

    manifest = {
        'schema': 'itoa-dataset-manifest/1', 'id': 'SYN3', 'title': 'Syn3',
        'accessions': [{'repository': 'GEO', 'id': 'GSE00003'}],
        'organism': {'name': 'Homo sapiens', 'taxon_id': 9606},
        'biosample': {'tissue': 'blood', 'cell_type': 'test'},
        'design': {'type': 'cross-sectional', 'n_samples': len(ages)},
        'source': {'provider': 'test'},
        'modality': {'type': 'dna_methylation', 'assay': 'EPIC', 'platform': 'GPL', 'measurement': {'feature': 'CpG', 'values': 'beta', 'comparability': 'test'}},
        'access': {'class': 'public'}, 'local': {'default_dir': 'SYN3'}, 'reference': {'genome_build': 'hg19'},
        'files': [
            {'id': 'beta', 'role': 'processed', 'root': 'dataset', 'path': 'beta.csv.gz', 'kind': 'file',
             'bytes': (tmp_path / 'data' / 'SYN3' / 'beta.csv.gz').stat().st_size, 'sha256': None, 'checksum_status': 'not recorded'},
            {'id': 'meta', 'role': 'metadata', 'root': 'dataset', 'path': 'series.txt.gz', 'kind': 'file',
             'bytes': (tmp_path / 'data' / 'SYN3' / 'series.txt.gz').stat().st_size, 'sha256': None, 'checksum_status': 'not recorded'},
        ],
        'samples': {}, 'processing': {}, 'studies': [], 'unknowns': [], 'provenance': [{'fact': 't', 'source': 't'}],
    }
    (tmp_path / 'config' / 'manifests' / 'SYN3.yaml').write_text(yaml.safe_dump(manifest))

    recipe = {
        'schema': 'itoa-dataset-recipe/1', 'dataset': 'SYN3',
        'review': {'status': 'verified', 'reviewed_by': 'tester', 'reviewed_at': '2026-12-15', 'notes': 'ok'},
        'unresolved': [],
        'metadata': {
            'source': 'meta', 'format': 'geo_series_matrix',
            'sample_key': {'column': 'title'},
            'time': {'column': 'age', 'type': 'numeric', 'drop_missing_time': False},
            'replicate': {'column': 'donor', 'duplicate_policy': 'error', 'consistency_columns': ['time', 'sex']},
        },
        'matrix': {
            'file': 'beta', 'delimiter': ',', 'quotechar': '"', 'probe_column': 0,
            'scale': 'beta', 'storage_dtype': 'float64', 'missingness': 'complete_case', 'autosomal_cg_only': True,
        },
        'annotations': {'probe_manifest': 'syn_man', 'probe_mask': 'syn_mask', 'compartment_preset': 'roadmap_15state_standard'},
        'populations': {'Main': {'chromatin': 'syn_bed', 'chromatin_match': 'exact'}},
    }
    (tmp_path / 'config' / 'recipes' / 'SYN3.yaml').write_text(yaml.safe_dump(recipe))

    (tmp_path / 'docs' / 'replication_plan' / 'estimands.csv').write_text(
        'estimand,claim,quantity,estimate,ci_low,ci_high,se,z_mesa,basis,basis_information,cell_scope,needs,source\n'
        'dD,G1,Delta D,4.82,3.66,5.74,0.53,9.08,mesa,464.7,any,,t\n'
        'hannum,C2,Hannum,186,164,214,12.7,14.5,mesa,464.7,any,,t\n'
        'prc2_esc,C3,PRC2,29.3,23.5,34.7,2.8,10.2,mesa,464.7,any,,t\n'
        'tssa,C6,TssA,-6.4,-8.3,-4.3,1.0,-6.2,mesa,464.7,any,,t\n'
        'zero_q,D2,zero_q,0.386,,,0.06,5.9,mesa,464.7,any,,t\n'
    )

    study = {
        'schema': 'itoa-study-config/1', 'id': 'syn3_t2', 'title': 'Syn3 Tier2',
        'standing': 'prespecified_replication', 'standing_notes': 'Synthetic tier2 test.',
        'dataset': 'SYN3', 'population': 'Main',
        'reference': {'rule': 'age_below', 'max_age_exclusive': 45, 'binary_threshold': 0.05, 'sd_max': 0.05},
        'probe_filter': 'none', 'cohort_width': 10,
        'analysis': {'group_by': 'region', 'epsilon': 1e-6, 'export_per_cpg': False},
        'models': {'primary': {'role': 'primary', 'covariates': ['sex'], 'categorical': ['sex']}},
        'band_contrasts': {'min_band_n': 5, 'n_boot': 30, 'seed': 42, 'pairs': {'mesa_band': {'young': [45, 54], 'old': [65, 74]}}},
        'replication_benchmarks': {'estimands_file': 'docs/replication_plan/estimands.csv'},
        'tier2': {
            'enabled': True, 'model': 'primary', 'band_contrast': 'mesa_band', 'n_boot': 30, 'seed': 42,
            'esc_chromatin': 'syn_esc', 'cpg_islands': 'syn_cgi', 'clocks': {'CLK_Hannum': 'syn_clk'},
        },
    }
    (tmp_path / 'config' / 'studies' / 'syn3_t2.yaml').write_text(yaml.safe_dump(study))

    paths = load_paths(repo_root=tmp_path, data_root=tmp_path / 'data', results_root=tmp_path / 'results')
    assert validate_study_config(study, paths=paths) == []

    summary = run_study('syn3_t2', paths=paths)
    out = tmp_path / 'results' / 'studies' / 'syn3_t2'
    t2_dir = out / 'tier2'
    for fname in (
        'direction_profile.csv', 'direction_summary.csv', 'q_stratified_profile.csv',
        'g4_contrasts.csv', 'category_contrasts.csv', 'category_matching_balance.csv', 's1_crossover_contrasts.csv',
    ):
        assert (t2_dir / fname).is_file(), fname

    rep = pd.read_csv(out / 'replication_summary.csv')
    assert set(rep['tier']) == {'tier1', 'tier2'}
    assert {'G4', 'D1', 'D2', 'C2', 'C3', 'C6', 'S1'} <= set(rep['claim'])
    assert 'Pre-Specified Tier 2 Claim Summary' in (out / 'STUDY_REPORT.md').read_text()
    assert summary['population_runs']['Main']['tier2']['modules']['direction_profile']['status'] == 'ok'
    assert str(tmp_path) not in (out / 'study_manifest.json').read_text()
