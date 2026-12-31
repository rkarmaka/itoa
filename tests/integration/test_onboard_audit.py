"""Unit tests for itoa onboard and itoa audit (draft failures, metadata-only PARTIAL, verified audit, overwrite guards)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
import yaml

from itoa.audit import audit_dataset, write_audit_outputs
from itoa.onboard import OnboardMissingError, OnboardUnsupportedError, onboard_dataset
from itoa.paths import load_paths
from itoa.provenance import sha256_file

import importlib.util

_spec = importlib.util.spec_from_file_location('_test_recipes_helper', Path(__file__).with_name('test_recipes.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_base_recipe = _mod._base_recipe
_build_synthetic_repo = _mod._build_synthetic_repo


def _add_real_asset_aliases(tmp_path: Path):
    """Map default onboard asset IDs (zhou_epic_hg19, zhou_epic_mask_hg38, roadmap_e073_hg19) in synthetic catalog."""
    cat_path = tmp_path / 'config' / 'references' / 'assets.yaml'
    cat = yaml.safe_load(cat_path.read_text())
    cat['assets']['zhou_epic_hg19'] = dict(cat['assets']['syn_epic_hg19'])
    cat['assets']['zhou_epic_mask_hg38'] = dict(cat['assets']['syn_mask'])
    cat['assets']['roadmap_e073_hg19'] = dict(cat['assets']['syn_e073_hg19'])
    cat_path.write_text(yaml.safe_dump(cat))


def test_onboard_emits_draft_and_draft_audit_catches_all_anomalies(tmp_path):
    paths = _build_synthetic_repo(tmp_path)
    _add_real_asset_aliases(tmp_path)

    res = onboard_dataset('SYN1', paths=paths)
    assert res['status'] == 'draft'
    assert res['inferred_scale'] == 'beta'
    assert res['inferred_delimiter'] == ','
    assert set(res['populations']) == {'NeuNPos', 'Total'}
    assert res['unresolved_count'] >= 3  # chromatin, replicate, missing time, duplicates, bulk Total
    rpath = Path(res['recipe_path'])
    assert rpath.is_file()

    # Refuses to overwrite without force
    with pytest.raises(OnboardMissingError, match='already exists'):
        onboard_dataset('SYN1', paths=paths, force=False)

    # Running Data Audit on the raw Draft Recipe MUST FAIL and catch D3 missing age, D4 age conflict, and D2 duplicate
    rep = audit_dataset('SYN1', population='NeuNPos', paths=paths)
    assert rep['status'] == 'FAIL'
    assert rep['exit_code'] == 1
    assert rep['matrix_checked'] is True
    checks = {c['id']: c for c in rep['populations']['NeuNPos']['checks']}
    assert checks['missing_time']['status'] == 'FAIL'
    assert checks['replicate_contradictions']['status'] == 'FAIL'
    assert checks['duplicate_replicates']['status'] == 'FAIL'
    gchecks = {c['id']: c for c in rep['global_checks']}
    assert gchecks['recipe_review']['status'] == 'WARN'


def test_onboard_rejects_missing_files_and_signal_intensities(tmp_path):
    paths = _build_synthetic_repo(tmp_path)
    _add_real_asset_aliases(tmp_path)
    # Missing dataset manifest -> exit-2 error
    with pytest.raises(OnboardMissingError):
        onboard_dataset('GSE_NO_SUCH', paths=paths)

    # Unsupported M/U signal-intensity matrix -> exit-1 error without writing recipe
    sig = tmp_path / 'data' / 'SYN1' / 'SYN1_betas.csv.gz'
    with gzip.open(sig, 'wt') as f:
        f.write('ID_REF,S1_Unmethylated_Signal,S1_Methylated_Signal,S2_Unmethylated_Signal,S2_Methylated_Signal\n')
        f.write('cg00000001,100,200,300,400\n')
    with pytest.raises(OnboardUnsupportedError, match='signal intensities'):
        onboard_dataset('SYN1', paths=paths)
    assert not (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').exists()


def test_verified_audit_outputs_partial_mode_and_overwrite_guard(tmp_path):
    paths = _build_synthetic_repo(tmp_path)
    (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').write_text(yaml.safe_dump(_base_recipe()))

    # Metadata-only audit stamps PARTIAL & matrix_checked=False
    partial = audit_dataset('SYN1', population='NeuNPos', paths=paths, metadata_only=True)
    assert partial['matrix_checked'] is False
    assert partial['status'] == 'PARTIAL'
    assert partial['exit_code'] == 0

    # Full verified audit passes with WARN (tissue_proxy + explicit exclusion/drop + small n) and exact replicate pair stats
    full = audit_dataset('SYN1', population='NeuNPos', paths=paths)
    assert full['matrix_checked'] is True
    assert full['status'] == 'WARN'
    assert full['exit_code'] == 0
    ms = full['populations']['NeuNPos']['matrix_summary']
    assert ms['stats']['retained_probes'] == 3
    assert ms['masks']['mask_general']['count'] == 1
    assert ms['compartments'] == {'Active_TSS': 1, 'PRC2_Strong': 1, 'Het_Quies': 1}
    assert len(ms['replicate_pairs']) == 1
    assert ms['replicate_pairs'][0]['replicate_id'] == 'D2'

    # Output writer refuses overwrite unless overwrite=True
    out_dir = tmp_path / 'results' / 'audits' / 'SYN1'
    jp, mp = write_audit_outputs(full, out_dir, overwrite=False)
    assert jp.is_file() and mp.is_file()
    assert json.loads(jp.read_text())['dataset'] == 'SYN1'
    assert '# Data Audit: SYN1' in mp.read_text()
    with pytest.raises(FileExistsError):
        write_audit_outputs(full, out_dir, overwrite=False)
    write_audit_outputs(full, out_dir, overwrite=True)
