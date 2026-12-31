import hashlib
import json
import os

import pytest
import yaml

from itoa import cli
from itoa.paths import load_paths
from itoa.preflight import check_python, run_preflight


def _setup(tmp_path, inputs, software=None, manifest_files=None, access='public'):
    repo = tmp_path / 'repo'
    (repo / 'data' / 'dsx').mkdir(parents=True)
    (repo / 'pyproject.toml').write_text('')
    payload = b'hello methylation'
    (repo / 'data' / 'dsx' / 'a.txt').write_bytes(payload)
    files = manifest_files or [dict(id='a', role='processed', root='dataset', path='a.txt', kind='file', bytes=len(payload),
                                    sha256=hashlib.sha256(payload).hexdigest(), checksum_source='test record')]
    manifest = dict(schema='itoa-dataset-manifest/1', id='DSX', title='t', accessions=[], organism=dict(name='Homo sapiens'),
                    biosample=dict(), design=dict(type='atlas'), source=dict(), access={'class': access, 'notes': 'n'},
                    modality=dict(type='dna_methylation', assay='x', measurement=dict(feature='f', values='v', comparability='c')),
                    local=dict(default_dir='dsx'), reference=dict(), files=files, samples=dict(), processing=dict(),
                    studies=[], unknowns=[], provenance=[])
    (repo / 'config' / 'manifests').mkdir(parents=True)
    (repo / 'config' / 'manifests' / 'DSX.yaml').write_text(yaml.safe_dump(manifest))
    (repo / 'analyses').mkdir()
    reg = dict(schema='itoa-study-registry/2', studies=dict(S=dict(title='s', kind='tooling', locations={}, software=software or {}, inputs=inputs)))
    (repo / 'analyses' / 'studies.yaml').write_text(yaml.safe_dump(reg))
    return repo


def _run(repo, **kw):
    return run_preflight('S', paths=load_paths(repo_root=repo, environ={}), **kw)


def test_ready_with_verified_checksum(tmp_path):
    rep = _run(_setup(tmp_path, [dict(dataset='DSX', file='a')], software=dict(python=['numpy>=1.0'])))
    assert rep.verdict == ('READY', 0)
    assert [c.status for c in rep.checks if c.category == 'input'] == ['verified']
    s = rep.summary()
    assert s['integrity'].startswith('VERIFIED') and s['environment'] == 'COMPATIBLE'
    assert s['scientific_reproduction'].startswith('NOT ASSESSED')


def test_ready_does_not_claim_unchecked_large_checksums(tmp_path, monkeypatch):
    import itoa.preflight as pf
    monkeypatch.setattr(pf, 'SMALL', 4)                                         # every test file now counts as large
    repo = _setup(tmp_path, [dict(dataset='DSX', file='a')])
    rep = _run(repo)
    inp = [c for c in rep.checks if c.category == 'input'][0]
    assert rep.verdict == ('READY', 0)
    assert inp.status == 'size-verified' and inp.checksum == 'not-checked' and 'NOT checked' in inp.detail
    assert rep.summary()['integrity'].startswith('PARTIAL (0 of 1')
    assert 'Integrity' in rep.text() and 'PARTIAL' in rep.text()
    full = _run(repo, checksums='all')                                          # explicit full verification
    assert full.summary()['integrity'].startswith('VERIFIED')


def test_inputs_without_records_are_present_but_unverifiable(tmp_path):
    repo = _setup(tmp_path, [dict(root='data', path='dsx/a.txt', label='unrecorded')])
    rep = _run(repo)
    inp = [c for c in rep.checks if c.category == 'input'][0]
    assert rep.verdict == ('READY', 0) and inp.status == 'present-unverifiable' and inp.checksum == 'not-recorded'
    assert rep.summary()['integrity'].startswith('NO CHECKSUMS RECORDED')


def test_missing_input_is_a_clear_diagnostic(tmp_path):
    repo = _setup(tmp_path, [dict(dataset='DSX', file='a'), dict(root='data', path='nothing/here.csv', label='absent table')])
    rep = _run(repo)
    assert rep.verdict == ('NOT READY', 1)
    miss = [c for c in rep.checks if c.status == 'missing']
    assert len(miss) == 1 and 'absent table' in miss[0].item and 'ITOA_DATA_ROOT' in miss[0].detail


def test_optional_missing_input_does_not_block(tmp_path):
    rep = _run(_setup(tmp_path, [dict(root='data', path='x.csv', optional=True)]))
    assert rep.verdict == ('READY', 0)


def test_checksum_and_size_mismatches_block(tmp_path):
    repo = _setup(tmp_path, [dict(dataset='DSX', file='a')])
    (repo / 'data' / 'dsx' / 'a.txt').write_bytes(b'HELLO methylation')        # same size, different content
    assert _run(repo).verdict == ('NOT READY', 1)
    rep = _run(repo, checksums='none')                                          # checksums disabled explicitly
    assert rep.verdict == ('READY', 0) and rep.summary()['integrity'].startswith('PARTIAL')
    (repo / 'data' / 'dsx' / 'a.txt').write_bytes(b'short')
    rep = _run(repo, checksums='none')
    assert rep.verdict == ('NOT READY', 1) and any('bytes' in c.detail for c in rep.checks if c.status == 'mismatch')


def test_required_restricted_inputs_are_never_ready(tmp_path):
    rep = _run(_setup(tmp_path, [dict(dataset='DSX', file='a'), dict(root='data', path='private/packet.zip', access='unpublished')]))
    verdict, code = rep.verdict
    assert code == 3 and not verdict.startswith('READY') and verdict.startswith('NOT READY')
    assert any(c.status == 'unavailable-restricted' for c in rep.checks)
    assert rep.summary()['inputs'].startswith('RESTRICTED INPUTS UNAVAILABLE')


def test_optional_restricted_inputs_do_not_block(tmp_path):
    rep = _run(_setup(tmp_path, [dict(dataset='DSX', file='a'),
                                 dict(root='data', path='private/packet.zip', access='unpublished', optional=True)]))
    assert rep.verdict == ('READY', 0)


def test_manifest_file_access_marks_restricted_and_kind_is_checked(tmp_path):
    files = [dict(id='a', role='processed', root='dataset', path='a.txt', kind='file', bytes=None, sha256=None,
                  checksum_status='not recorded'),
             dict(id='p', role='raw', root='dataset', path='private.bin', kind='file', bytes=None, sha256=None,
                  checksum_status='not recorded', access='restricted'),
             dict(id='d', role='derived', root='dataset', path='a.txt', kind='directory', checksum_status='directory')]
    repo = _setup(tmp_path, [dict(dataset='DSX', file='p')], manifest_files=files)
    assert _run(repo).verdict[1] == 3
    repo2 = _setup(tmp_path / 'two', [dict(dataset='DSX', file='d')], manifest_files=files)
    rep = _run(repo2)
    assert rep.verdict[1] == 1 and any('records a directory' in c.detail for c in rep.checks)


def test_lock_presence_is_not_reported_as_verified(tmp_path):
    repo = _setup(tmp_path, [])
    reg = yaml.safe_load((repo / 'analyses' / 'studies.yaml').read_text())
    reg['studies']['S']['lock'] = 'lock.json'
    (repo / 'analyses' / 'studies.yaml').write_text(yaml.safe_dump(reg))
    (repo / 'lock.json').write_text('{}')
    lock = [c for c in _run(repo).checks if c.category == 'lock'][0]
    assert lock.status == 'present-unverified' and 'NOT verified' in lock.detail


def test_broken_symlinks_and_missing_software(tmp_path):
    repo = _setup(tmp_path, [dict(root='data', path='link.csv')], software=dict(python=['surely_not_a_module_xyz'], cli=['surely-not-a-tool-xyz']))
    os.symlink('missing-target.csv', repo / 'data' / 'link.csv')
    rep = _run(repo)
    statuses = {c.category: c.status for c in rep.checks if c.status != 'ok'}
    assert statuses == {'input': 'broken-symlink', 'software': 'missing'} and rep.verdict[1] == 1


def test_configuration_errors_do_not_raise(tmp_path):
    repo = _setup(tmp_path, [dict(dataset='NOPE', file='a')])
    rep = _run(repo)
    assert rep.verdict == ('INVALID CONFIGURATION', 2)
    bad_root = load_paths(repo_root=repo, environ={'ITOA_DATA_ROOT': str(repo / 'pyproject.toml')})
    assert run_preflight('S', paths=bad_root).verdict[1] == 2
    assert run_preflight('UNKNOWN', paths=load_paths(repo_root=repo, environ={})).verdict[1] == 2


def test_invalid_manifest_is_reported(tmp_path):
    repo = _setup(tmp_path, [dict(dataset='DSX', file='a')],
                  manifest_files=[dict(id='a', role='processed', root='dataset', path='/abs.txt', kind='file')])
    assert _run(repo).verdict[1] == 2


def test_python_requirement_parsing():
    assert check_python('numpy>=1.0')[0] == 'ok'
    assert check_python('numpy>=999')[0] == 'mismatch'
    assert check_python('yaml[PyYAML]>=6')[0] == 'ok'
    assert check_python('not valid !!')[0] == 'invalid'


def test_cli_exit_codes_and_json(tmp_path, capsys, monkeypatch):
    for var in ('ITOA_DATA_ROOT', 'ITOA_RESULTS_ROOT', 'ITOA_REPO_ROOT', 'ITOA_EXTERNAL_ROOT'):
        monkeypatch.delenv(var, raising=False)
    repo = _setup(tmp_path, [dict(dataset='DSX', file='a')])
    with pytest.raises(SystemExit) as e:
        cli.main(['preflight', 'S', '--repo-root', str(repo), '--json'])
    assert e.value.code == 0 and json.loads(capsys.readouterr().out)['verdict'] == 'READY'
    with pytest.raises(SystemExit) as e:
        cli.main(['manifests', '--repo-root', str(repo)])
    assert e.value.code == 0
    (repo / 'itoa.local.yaml').write_text('bogus_key: 1\n')
    with pytest.raises(SystemExit) as e:
        cli.main(['paths', '--repo-root', str(repo)])
    assert e.value.code == 2 and 'unknown setting' in capsys.readouterr().err
