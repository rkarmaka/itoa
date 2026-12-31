"""Unit tests for Phase 3 cross-study Replication Ledger (itoa.synthesis) and site integration."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from itoa.paths import load_paths
from itoa.site import build_site
from itoa.synthesis import LEDGER_SCHEMA_ID, SynthesisError, synthesize_studies


def _write_fake_study(
    studies_dir: Path,
    *,
    sid: str,
    standing: str,
    dataset: str,
    populations: list[str],
    rep_rows: list[dict],
    with_mask: bool = False,
    with_paired: bool = False,
):
    sdir = studies_dir / sid
    sdir.mkdir(parents=True, exist_ok=True)
    pop_runs = {p: {'tier2': {'modules': {'direction_profile': {'status': 'ok'}}}} for p in populations}
    manifest = {
        'schema': 'itoa-study-config/1',
        'id': sid,
        'title': f'Title {sid}',
        'standing': standing,
        'standing_notes': f'Notes for {standing}',
        'dataset': dataset,
        'populations': populations,
        'executed_at': '2026-12-15T22:00:00+00:00',
        'population_runs': pop_runs,
        'paired_contrast': (
            {'population_a': populations[0], 'population_b': populations[1], 'n_paired_eval': 50,
             'output': f'results/studies/{sid}/paired_{populations[0]}_vs_{populations[1]}'}
            if with_paired and len(populations) >= 2 else None
        ),
        'output': f'results/studies/{sid}',
    }
    (sdir / 'study_manifest.json').write_text(json.dumps(manifest, indent=2))
    pd.DataFrame(rep_rows).to_csv(sdir / 'replication_summary.csv', index=False)
    (sdir / 'STUDY_REPORT.md').write_text(f'# Study Report: {sid}\n\n- **Study Standing**: `{standing}`\n')
    if with_mask:
        pdir = sdir / populations[0] if len(populations) > 1 else sdir
        pdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            {'region': 'All', 'outcome': 'distortion', 'model': 'adjusted', 'term': 'time',
             'estimate_unmasked': 2.0e-5, 'estimate_masked': 2.04e-5, 'delta_estimate': 4.0e-7},
            {'region': 'All', 'outcome': 'entropy', 'model': 'adjusted', 'term': 'time',
             'estimate_unmasked': 2.5e-4, 'estimate_masked': 2.55e-4, 'delta_estimate': 5.0e-6},
        ]).to_csv(pdir / 'probe_mask_sensitivity_comparison.csv', index=False)
    if with_paired and len(populations) >= 2:
        pdir = sdir / f'paired_{populations[0]}_vs_{populations[1]}'
        pdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            {'region': 'All', 'outcome': 'distortion', 'model': 'adjusted', 'estimate': 1.0e-5,
             'ci_low': 0.2e-5, 'ci_high': 1.8e-5, 'p_value': 0.02, 'q_value': 0.04},
        ]).to_csv(pdir / 'paired_slope_contrasts.csv', index=False)
        pd.DataFrame([
            {'region': 'All', 'outcome': 'distortion', 'diff_a_minus_b': -1.5e-4,
             'ci_low': -2.5e-4, 'ci_high': -0.5e-4, 'n_a_gt_b': 15, 'n_a_lt_b': 35},
        ]).to_csv(pdir / 'paired_level_contrasts.csv', index=False)


def test_synthesize_studies_separates_standing_and_reports_verbatim(tmp_path):
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "t"\n')
    studies_dir = tmp_path / 'results' / 'studies'

    _write_fake_study(
        studies_dir, sid='study_pre', standing='prespecified_replication', dataset='DS1',
        populations=['PopA', 'PopB'], with_mask=True, with_paired=True,
        rep_rows=[
            {'tier': 'tier1', 'population': 'PopA', 'standing': 'prespecified_replication', 'model': 'primary',
             'claim': 'G1', 'estimand': 'dD', 'metric': 'mesa_band:delta_D', 'unit': '1e-4 beta^2',
             'estimate': 3.5, 'ci_low': 1.0, 'ci_high': 6.0, 'mesa_benchmark': 4.82, 'verdict': 'replicated', 'note': 'ok'},
            {'tier': 'tier1', 'population': 'PopA', 'standing': 'prespecified_replication', 'model': 'primary:adjusted',
             'claim': 'E4', 'estimand': 'within_donor_entropy_slope', 'metric': 'All:entropy', 'unit': '1e-3 bits / decade',
             'estimate': 2.5, 'ci_low': 0.5, 'ci_high': 4.5, 'mesa_benchmark': 0.0, 'verdict': 'contradicted', 'note': 'rises'},
            {'tier': 'tier2', 'population': 'PopB', 'standing': 'prespecified_replication', 'model': 'primary',
             'claim': 'C2', 'estimand': 'hannum', 'metric': 'CLK_Hannum:delta_Bc_excess', 'unit': '1e-5 beta^2',
             'estimate': 15.0, 'ci_low': -5.0, 'ci_high': 35.0, 'mesa_benchmark': 186.0, 'verdict': 'attenuated_or_null', 'note': 'null'},
        ],
    )
    _write_fake_study(
        studies_dir, sid='study_exp', standing='exploratory', dataset='DS2',
        populations=['Mono'],
        rep_rows=[
            {'tier': 'tier1', 'population': 'Mono', 'standing': 'exploratory', 'model': 'primary',
             'claim': 'G1', 'estimand': 'dD', 'metric': 'mesa_band:delta_D', 'unit': '1e-4 beta^2',
             'estimate': 5.0, 'ci_low': 2.0, 'ci_high': 8.0, 'mesa_benchmark': 4.82, 'verdict': 'replicated', 'note': 'exp'},
        ],
    )

    paths = load_paths(repo_root=tmp_path, data_root=tmp_path / 'data', results_root=tmp_path / 'results')
    ledger = synthesize_studies(paths=paths)
    assert ledger['schema'] == LEDGER_SCHEMA_ID
    assert [s['id'] for s in ledger['studies']] == ['study_pre', 'study_exp']

    # Strict standing separation: exploratory G1 replicated MUST NOT enter prespecified_replication totals
    assert ledger['verdict_totals']['prespecified_replication']['replicated'] == 1
    assert ledger['verdict_totals']['prespecified_replication']['contradicted'] == 1
    assert ledger['verdict_totals']['prespecified_replication']['attenuated_or_null'] == 1
    assert ledger['verdict_totals']['exploratory']['replicated'] == 1

    md = (studies_dir / 'REPLICATION_LEDGER.md').read_text()
    assert 'Pre-Specified Replication Tallies (`prespecified_replication`)' in md
    assert 'Exploratory Studies (Isolated) (`exploratory`)' in md
    assert '**contradicted**' in md and '**attenuated_or_null**' in md
    assert 'Probe Mask Sensitivity' in md and 'Paired Population Contrasts' in md
    assert str(tmp_path) not in (studies_dir / 'replication_ledger.json').read_text()

    # Refuse overwrite guard
    with pytest.raises(FileExistsError):
        synthesize_studies(paths=paths, overwrite=False)
    # Overwrite succeeds
    synthesize_studies(paths=paths, overwrite=True)

    # Empty dir raises SynthesisError
    with pytest.raises(SynthesisError):
        synthesize_studies(paths=paths, studies_dir=tmp_path / 'empty_dir')


def test_site_renders_declarative_studies_and_replication_ledger(tmp_path):
    """Verify itoa.site displays declarative Study Config reports and REPLICATION_LEDGER.md read-only."""
    repo = tmp_path / 'repo'
    (repo / 'pyproject.toml').parent.mkdir(parents=True)
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    for d in ('config/manifests', 'config/studies', 'analyses', 'results/studies/my_rep', 'results/audits/DS1'):
        (repo / d).mkdir(parents=True, exist_ok=True)

    manifest = {
        'schema': 'itoa-dataset-manifest/1', 'id': 'DS1', 'title': 'Dataset One',
        'accessions': [{'repository': 'GEO', 'id': 'GSE1'}],
        'organism': {'name': 'Homo sapiens', 'taxon_id': 9606},
        'biosample': {'tissue': 'blood', 'cell_type': 'T'},
        'design': {'type': 'cross-sectional', 'n_samples': 20},
        'source': {'provider': 'lab'},
        'modality': {'type': 'dna_methylation', 'assay': 'EPIC', 'platform': 'GPL',
                     'measurement': {'feature': 'CpG', 'values': 'beta', 'comparability': 'not counts'}},
        'access': {'class': 'public'}, 'local': {'default_dir': 'DS1'}, 'reference': {'genome_build': 'hg19'},
        'files': [{'id': 'm', 'role': 'processed', 'root': 'dataset', 'path': 'm.txt', 'kind': 'file', 'bytes': 1024, 'sha256': None, 'checksum_status': 'not recorded'}],
        'samples': {}, 'processing': {}, 'studies': [], 'unknowns': [], 'provenance': [{'fact': 'f', 'source': 's'}],
    }
    (repo / 'config' / 'manifests' / 'DS1.yaml').write_text(yaml.safe_dump(manifest))
    (repo / 'analyses' / 'studies.yaml').write_text(yaml.safe_dump({'schema': 'itoa-study-registry/2', 'studies': {}, 'experiments': {}}))
    (repo / 'config' / 'studies' / 'my_rep.yaml').write_text(yaml.safe_dump({
        'schema': 'itoa-study-config/1', 'id': 'my_rep', 'title': 'My Pre-Specified Study',
        'standing': 'prespecified_replication', 'dataset': 'DS1', 'populations': ['PopA'], 'output': 'studies/my_rep',
    }))
    (repo / 'results' / 'studies' / 'my_rep' / 'STUDY_REPORT.md').write_text('# Study Report: my_rep\n\nAll good.\n')
    (repo / 'results' / 'audits' / 'DS1' / 'AUDIT.md').write_text('# Data Audit: DS1\n\nPASS\n')
    (repo / 'results' / 'studies' / 'REPLICATION_LEDGER.md').write_text('# Cross-Study ITOA Replication Ledger\n\nVerbatim.\n')

    summary = build_site(load_paths(repo_root=repo, environ={}))
    assert summary['declarative_studies'] == 1
    assert summary['replication_ledger'] == 'results/studies/REPLICATION_LEDGER.md'
    idx = (repo / 'site' / 'index.html').read_text()
    assert 'Declarative replication studies' in idx
    assert 'REPLICATION_LEDGER.md' in idx
    assert 'my_rep' in idx
    ds_page = (repo / 'site' / 'datasets' / 'DS1.html').read_text()
    assert 'Declarative Study Configs' in ds_page and 'STUDY_REPORT.md' in ds_page and 'AUDIT.md' in ds_page
    assert (repo / 'site' / 'docs' / 'results' / 'studies' / 'REPLICATION_LEDGER.md.html').is_file()
    assert (repo / 'site' / 'docs' / 'results' / 'studies' / 'my_rep' / 'STUDY_REPORT.md.html').is_file()


def test_ledger_posthoc_amendments_scaling_sensitivity_and_confounded_flag(tmp_path):
    """Ledger shows post-hoc labels, old vs. new verdicts side by side, scaling sensitivity, and confounded flags."""
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "t"\n')
    studies_dir = tmp_path / 'results' / 'studies'

    _write_fake_study(
        studies_dir, sid='study_amend', standing='prespecified_replication', dataset='DS1',
        populations=['CD8'],
        rep_rows=[
            # Tier 1 claim whose verdict changed under new composite span scaling + confounded chip
            {'tier': 'tier1', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary',
             'claim': 'G1', 'estimand': 'dD', 'metric': 'mesa_band:delta_D', 'unit': '1e-4 beta^2',
             'estimate': 2.8, 'ci_low': -6.2, 'ci_high': 12.0, 'mesa_benchmark': 12.65,
             'mesa_benchmark_quad': 27.3, 'verdict': 'attenuated_or_null', 'verdict_legacy': 'uninformative',
             'verdict_quad_scaling': 'attenuated_or_null', 'scaling_verdict_changed': False,
             'covariate_confounded_with_band': True, 'band_adjusted': False,
             'rule_status': 'span_scaling_amended', 'note': 'covariate_confounded_with_band (NOT counted as adjusted)'},
            # delta_s2 claim whose verdict changes between linear and quadratic scaling AND between old bootstrap and jackknife
            {'tier': 'tier1', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary',
             'claim': 'G2', 'estimand': 'ds2', 'metric': 'mesa_band:delta_s2', 'unit': '1e-4 beta^2',
             'estimate': 1.1, 'ci_low': -9.4, 'ci_high': 10.64, 'mesa_benchmark': 10.61,
             'mesa_benchmark_quad': 25.26, 'verdict': 'uninformative', 'verdict_legacy': 'uninformative',
             'verdict_quad_scaling': 'attenuated_or_null', 'scaling_verdict_changed': True,
             'inference_method': 'jackknife', 'verdict_old_bootstrap': 'attenuated_or_null',
             'inference_verdict_changed': True,
             'covariate_confounded_with_band': False, 'band_adjusted': True,
             'rule_status': 'prespecified', 'note': 'quad_scaling=attenuated_or_null; old_bootstrap=attenuated_or_null'},
            # C1 amended post hoc (old replicated -> new uninformative)
            {'tier': 'tier2', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary',
             'claim': 'C1', 'estimand': 'omnibus_functional_divergence', 'metric': 'categories:bh_sig_components',
             'unit': 'count', 'estimate': 1.0, 'ci_low': float('nan'), 'ci_high': float('nan'),
             'mesa_benchmark': float('nan'), 'verdict': 'uninformative', 'verdict_legacy': 'replicated',
             'scaling_verdict_changed': False, 'rule_status': 'amended after results were seen (post hoc)',
             'note': 'amended after results were seen (post hoc; ADR-0011)'},
            # C5_not_stable amended post hoc (old replicated -> new uninformative)
            {'tier': 'tier2', 'population': 'CD8', 'standing': 'prespecified_replication', 'model': 'primary',
             'claim': 'C5_not_stable', 'estimand': 'identity_delta_Bc_excess', 'metric': 'ID_lineage:delta_Bc_excess',
             'unit': '1e-5 beta^2', 'estimate': -17.5, 'ci_low': -117.6, 'ci_high': 65.0,
             'mesa_benchmark': -9.16, 'verdict': 'uninformative', 'verdict_legacy': 'replicated',
             'scaling_verdict_changed': False, 'rule_status': 'amended after results were seen (post hoc)',
             'note': 'amended after results were seen (post hoc; ADR-0011)'},
        ],
    )

    paths = load_paths(repo_root=tmp_path, data_root=tmp_path / 'data', results_root=tmp_path / 'results')
    ledger = synthesize_studies(paths=paths)
    md = (studies_dir / 'REPLICATION_LEDGER.md').read_text(encoding='utf-8')

    # post-hoc label present and side-by-side table includes C1, C5_not_stable, and changed Tier 1 G1
    assert 'amended after results were seen (post hoc)' in md
    assert 'Old Verdict (Legacy) | New Verdict (ADR-0011)' in md
    amends = {(a['claim'], a['estimand']): a for a in ledger['amendment_comparisons']}
    assert set(amends.keys()) == {('G1', 'dD'), ('C1', 'omnibus_functional_divergence'), ('C5_not_stable', 'identity_delta_Bc_excess')}
    assert amends[('G1', 'dD')]['verdict_old'] == 'uninformative' and amends[('G1', 'dD')]['verdict_new'] == 'attenuated_or_null'
    assert amends[('C1', 'omnibus_functional_divergence')]['verdict_old'] == 'replicated'
    assert amends[('C1', 'omnibus_functional_divergence')]['verdict_new'] == 'uninformative'
    assert amends[('C5_not_stable', 'identity_delta_Bc_excess')]['verdict_old'] == 'replicated'
    assert amends[('C5_not_stable', 'identity_delta_Bc_excess')]['verdict_new'] == 'uninformative'

    # Delta-s2 linear vs quadratic sensitivity table captures ds2 change
    assert 'Delta-s² Span-Scaling Sensitivity' in md
    assert len(ledger['scaling_sensitivity_changes']) == 1
    assert ledger['scaling_sensitivity_changes'][0]['estimand'] == 'ds2'
    assert ledger['scaling_sensitivity_changes'][0]['verdict_quad'] == 'attenuated_or_null'

    # Confounded band verdict is flagged and NOT counted as adjusted
    assert '[covariate_confounded_with_band; unadjusted]' in md
    g1_tally = next(t for t in ledger['tallies']['prespecified_replication'] if t['claim'] == 'G1')
    assert g1_tally['n_band_confounded'] == 1
    assert g1_tally['n_band_adjusted'] == 0
    g2_tally = next(t for t in ledger['tallies']['prespecified_replication'] if t['claim'] == 'G2')
    assert g2_tally['n_band_adjusted'] == 1
    assert g2_tally['n_scaling_verdict_changed'] == 1

    # Round-3 inference method recorded per population and old-bootstrap vs new-default changes displayed side by side
    assert ledger['studies'][0]['inference_methods_by_population']['CD8']['band'] == 'jackknife'
    assert 'Inference-Method Calibration' in md
    assert '`CD8`: jackknife' in md
    assert len(ledger['inference_method_changes']) == 1
    assert ledger['inference_method_changes'][0]['verdict_old_bootstrap'] == 'attenuated_or_null'
    assert ledger['inference_method_changes'][0]['verdict_new_default'] == 'uninformative'
