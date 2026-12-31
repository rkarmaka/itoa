"""Phase 1 target-dataset tests: GSE56046, GSE131989, and GSE279509 recipes, draft-audit gates, and legacy parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from itoa import Dataset
from itoa.audit import audit_dataset
from itoa.onboard import onboard_dataset
from itoa.paths import load_paths
from itoa.recipes import load_recipe, manifest_for_dataset, validate_recipe
from itoa.references import load_reference_catalog

ROOT = Path(__file__).resolve().parents[2]
TARGET_DATASETS = ('GSE56046', 'GSE131989', 'GSE279509')


@pytest.mark.parametrize('dataset_id', TARGET_DATASETS)
def test_phase1_verified_recipes_are_valid(dataset_id):
    paths = load_paths(repo_root=ROOT)
    recipe, _ = load_recipe(dataset_id, paths=paths)
    manifest = manifest_for_dataset(dataset_id, paths=paths)
    catalog = load_reference_catalog(paths=paths)
    assert validate_recipe(recipe, manifest=manifest, catalog=catalog) == []
    assert recipe['review']['status'] == 'verified'
    assert recipe['unresolved'] == []


def test_gse279509_raw_onboard_draft_fails_audit_on_known_anomalies(tmp_path):
    """Negative-path gate: fresh onboard draft of GSE279509 must FAIL Data Audit on Ind 6, Ind 236, and duplicates."""
    paths = load_paths(repo_root=ROOT)
    sm = paths.dataset_dir('GSE279509', 'GSE279509') / 'GSE279509_series_matrix.txt.gz'
    mat = paths.dataset_dir('GSE279509', 'GSE279509') / 'GSE279509_normalisedBetaMatrix.csv.gz'
    if not (sm.is_file() and mat.is_file()):
        pytest.skip('GSE279509 local data not present')

    draft_path = tmp_path / 'GSE279509.draft.yaml'
    res = onboard_dataset('GSE279509', paths=paths, out_path=draft_path, force=True, write=True)
    assert res['status'] == 'draft'
    assert res['inferred_scale'] == 'beta'
    assert res['inferred_delimiter'] == ','
    assert res['unresolved_count'] >= 5

    rep = audit_dataset(draft_path, population='NeuNPos', paths=paths, metadata_only=True)
    assert rep['status'] == 'FAIL'
    assert rep['exit_code'] == 1
    checks = {c['id']: c for c in rep['populations']['NeuNPos']['checks']}
    assert checks['missing_time']['status'] == 'FAIL'
    assert checks['replicate_contradictions']['status'] == 'FAIL'
    assert checks['duplicate_replicates']['status'] == 'FAIL'
    # Verify Individual 236 is specifically identified in replicate_contradictions
    contradicted_ids = [c['replicate_id'] for c in checks['replicate_contradictions']['metrics']['contradictions']]
    assert '236' in contradicted_ids
    missing_ids = [m['replicate_id'] for m in checks['missing_time']['metrics']['samples']]
    assert '6' in missing_ids


def test_gse131989_onboard_infers_all_four_populations_and_epigenomes(tmp_path):
    paths = load_paths(repo_root=ROOT)
    if not (paths.dataset_dir('GSE131989', 'GSE131989') / 'GSE131989_series_matrix.txt.gz').is_file():
        pytest.skip('GSE131989 local data not present')
    draft_path = tmp_path / 'GSE131989.draft.yaml'
    res = onboard_dataset('GSE131989', paths=paths, out_path=draft_path, force=True, write=True)
    pops = res['recipe']['populations']
    assert set(pops) == {'CD14', 'CD19', 'CD4Mem', 'CD4Nv'}
    assert pops['CD14']['chromatin'] == 'roadmap_e029_hg19'
    assert pops['CD19']['chromatin'] == 'roadmap_e032_hg19'
    assert pops['CD4Mem']['chromatin'] == 'roadmap_e037_hg19'
    assert pops['CD4Nv']['chromatin'] == 'roadmap_e038_hg19'


@pytest.mark.parametrize('dataset_id', TARGET_DATASETS)
def test_verified_metadata_only_audit_passes_with_partial_status(dataset_id):
    paths = load_paths(repo_root=ROOT)
    default_dir = 'mesa' if dataset_id == 'GSE56046' else dataset_id
    if not paths.dataset_dir(dataset_id, default_dir).is_dir():
        pytest.skip(f'{dataset_id} local data not present')
    rep = audit_dataset(dataset_id, paths=paths, metadata_only=True)
    assert rep['matrix_checked'] is False
    assert rep['status'] == 'PARTIAL'
    assert rep['exit_code'] == 0


@pytest.mark.integration
def test_gse131989_cd14_recipe_exact_parity_with_legacy_adapter():
    paths = load_paths(repo_root=ROOT)
    if not (paths.dataset_dir('GSE131989', 'GSE131989') / 'GSE131989_CD14.processed.txt.gz').is_file():
        pytest.skip('GSE131989 local data not present')
    legacy = Dataset.from_config(ROOT / 'config' / 'datasets' / 'gse131989' / 'config.yaml')
    modern = Dataset.from_recipe('GSE131989', 'CD14', paths=paths)
    assert list(legacy.samples.index) == list(modern.samples.index)
    assert list(legacy.samples['replicate_id']) == list(modern.samples['replicate_id'])
    assert list(legacy.samples['disease']) == list(modern.samples['disease'])
    assert np.array_equal(legacy.samples['time'].to_numpy(), modern.samples['time'].to_numpy())
    assert list(legacy.features.index) == list(modern.features.index)
    assert list(legacy.features['state']) == list(modern.features['state'])
    assert list(legacy.features['region']) == list(modern.features['region'])
    assert float(np.max(np.abs(legacy.beta - modern.beta))) == 0.0
    assert 'mask_general' in modern.features.columns
    assert 'mask_snp_common' in modern.features.columns


@pytest.mark.integration
def test_gse56046_recipe_exact_parity_with_legacy_mesa_adapter():
    paths = load_paths(repo_root=ROOT)
    if not (paths.dataset_dir('GSE56046', 'mesa') / 'GSE56046_methylome_normalized.txt.gz').is_file():
        pytest.skip('GSE56046 local data not present')
    legacy = Dataset.from_config(ROOT / 'config' / 'datasets' / 'mesa' / 'config.yaml')
    modern = Dataset.from_recipe('GSE56046', 'CD14', paths=paths, use_cache=True)
    # Dataset Recipe ingests all 1,202 verified donors (including age 44); study-level minimum_age: 45 reproduces mesa.py.
    assert len(modern.samples) == 1202
    keep = modern.samples['time'].to_numpy() >= 45
    mod_samples = modern.samples.loc[keep]
    mod_beta = modern.beta[keep]
    assert list(legacy.samples['replicate_id']) == list(mod_samples['replicate_id'])
    assert np.array_equal(legacy.samples['time'].to_numpy(), mod_samples['time'].to_numpy())
    assert list(legacy.features.index) == list(modern.features.index)
    assert list(legacy.features['state']) == list(modern.features['state'])
    assert list(legacy.features['region']) == list(modern.features['region'])
    assert modern.beta.dtype == np.float32
    assert float(np.max(np.abs(legacy.beta - mod_beta))) == 0.0
    assert 'mask_general' in modern.features.columns
