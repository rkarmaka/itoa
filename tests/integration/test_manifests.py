import copy
import json
from pathlib import Path

import pytest

from itoa.manifests import file_entry, load_manifests, resolve_file, validate_manifest
from itoa.paths import load_paths

MANIFESTS = Path(__file__).resolve().parents[2] / 'config' / 'manifests'


@pytest.fixture(scope='module')
def manifests():
    return load_manifests(MANIFESTS)


def test_example_manifests_are_valid_and_free_of_local_paths(manifests):
    assert {'GSE56046', 'GSE186458', 'GSE309680', 'GSE56581', 'GSE184269'} <= set(manifests)
    for ds, m in manifests.items():
        assert validate_manifest(m) == [], ds
        text = (MANIFESTS / f'{ds}.yaml').read_text()
        assert '/'.join(['', 'Users', '']) not in text and '~/' not in text
        assert m['modality']['measurement']['comparability']


def test_modalities_stay_distinct(manifests):
    """Every manifest says what its numbers are and states a limit on what they may be compared with."""
    for ds, m in manifests.items():
        meas = m['modality']['measurement']
        assert meas['feature'] and meas['values'] and 'not' in meas['comparability'].lower(), ds
    arrays = {m['modality']['measurement']['feature'] for m in manifests.values() if 'probe' in m['modality']['measurement']['feature']}
    counts = {m['modality']['measurement']['feature'] for m in manifests.values() if 'probe' not in m['modality']['measurement']['feature']}
    assert arrays and counts and not arrays & counts


def _minimal():
    return dict(schema='itoa-dataset-manifest/1', id='TEST1', title='t', accessions=[], organism=dict(name='Mus musculus'),
                biosample=dict(cell_type='x'), design=dict(type='paired'), source=dict(provider='lab'),
                modality=dict(type='transcriptomics', assay='RNA-seq',
                              measurement=dict(feature='gene', values='read counts', comparability='not methylation')),
                access=dict(**{'class': 'public'}), local=dict(default_dir='test1'), reference=dict(genome_build='mm10'),
                files=[dict(id='counts', role='processed', root='dataset', path='counts.csv', kind='file', bytes=10,
                            sha256=None, checksum_status='not recorded')],
                samples=dict(), processing=dict(), studies=[], unknowns=[], provenance=[])


def test_minimal_transcriptomics_manifest_is_valid():
    assert validate_manifest(_minimal()) == []


@pytest.mark.parametrize('mutate, message', [
    (lambda m: m.pop('files'), 'missing required field: files'),
    (lambda m: m['modality'].update(type='methylation-ish'), 'modality.type'),
    (lambda m: m['modality']['measurement'].pop('comparability'), 'comparability'),
    (lambda m: m['access'].update({'class': 'unpublished'}), 'access.notes'),
    (lambda m: m['files'][0].update(path='/abs/counts.csv'), 'must be relative'),
    (lambda m: m['files'][0].update(path='../counts.csv'), 'must be relative'),
    (lambda m: m['files'][0].pop('checksum_status'), 'checksum_status'),
    (lambda m: m['files'][0].update(sha256='ABC'), '64 lowercase hex'),
    (lambda m: m['files'][0].update(sha256='a' * 64, checksum_status=None), 'checksum_source'),
    (lambda m: m['files'].append(dict(m['files'][0])), 'duplicate file id'),
    (lambda m: m['files'][0].update(derived_from=['nope']), 'unknown file id'),
    (lambda m: m['design'].update(n_donors='unknown'), 'not declared in unknowns'),
    (lambda m: m['local'].update(default_dir='~/data'), 'default_dir'),
    (lambda m: m['files'][0].update(bytes=True), 'bytes'),
])
def test_validation_rules(mutate, message):
    m = copy.deepcopy(_minimal())
    mutate(m)
    assert any(message in e for e in validate_manifest(m)), validate_manifest(m)


def test_declared_unknowns_are_accepted():
    m = _minimal()
    m['design']['n_donors'] = 'unknown'
    m['unknowns'] = [dict(field='design.n_donors', reason='not recorded')]
    assert validate_manifest(m) == []


def test_file_resolution_follows_the_path_configuration(tmp_path, manifests):
    m = manifests['GSE56046']
    (tmp_path / 'pyproject.toml').write_text('')
    p = load_paths(repo_root=tmp_path, environ={'ITOA_DATA_ROOT': str(tmp_path / 'd')})
    assert resolve_file(m, file_entry(m, 'series_matrix'), p) == tmp_path / 'd' / 'mesa' / 'GSE56046_series_matrix.txt.gz'
    assert resolve_file(m, file_entry(m, 'illumina_450k_manifest'), p).parent == tmp_path / 'd'
    p2 = load_paths(repo_root=tmp_path, environ={}, datasets={'GSE56046': tmp_path / 'mesa_here'})
    assert resolve_file(m, file_entry(m, 'normalized_matrix'), p2).parent == (tmp_path / 'mesa_here').resolve()
    with pytest.raises(KeyError):
        file_entry(m, 'no_such_file')


def test_manifest_ids_match_file_names_and_are_unique(tmp_path):
    from itoa.manifests import load_manifests
    (tmp_path / 'A.yaml').write_text('id: B\n')
    with pytest.raises(ValueError, match='does not match the file name'):
        load_manifests(tmp_path)
    (tmp_path / 'A.yaml').write_text('id: [unclosed\n')
    with pytest.raises(ValueError, match='cannot read manifest'):
        load_manifests(tmp_path)


def test_validator_and_json_schema_agree_on_fields():
    import itoa.manifests as M
    schema = json.loads((MANIFESTS / 'dataset-manifest.schema.json').read_text())
    assert set(schema['required']) == set(M.REQUIRED) and set(schema['properties']) == set(M.REQUIRED) | set(M.OPTIONAL_TOP)
    f = schema['$defs']['file']
    assert set(f['properties']) == M.FILE_KEYS and set(f['required']) == {'id', 'role', 'root', 'path', 'kind'}
    assert set(f['properties']['role']['enum']) == M.FILE_ROLES and set(f['properties']['root']['enum']) == M.FILE_ROOTS
    assert set(schema['properties']['modality']['properties']['type']['enum']) == M.MODALITIES
    assert set(schema['properties']['access']['properties']['class']['enum']) == M.ACCESS
    assert set(schema['properties']['design']['properties']['type']['enum']) == M.DESIGNS


def test_unknown_fields_are_rejected():
    from itoa.manifests import load_manifest, validate_manifest
    m = load_manifest(MANIFESTS / 'GSE309680.yaml')
    m['colour'] = 'blue'
    m['files'][0]['checksum'] = 'x'
    errs = validate_manifest(m)
    assert any('unknown top-level' in e for e in errs) and any('unknown field' in e for e in errs)
