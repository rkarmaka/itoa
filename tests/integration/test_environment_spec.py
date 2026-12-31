"""The environment specification and the study registry stay consistent with the package metadata and manifests."""
import re
from pathlib import Path

import pytest
import yaml

from itoa.manifests import file_entry, load_manifests

ROOT = Path(__file__).resolve().parents[2]


def _pins():
    pins = {}
    for line in (ROOT / 'config' / 'environment' / 'constraints-py3.12-macos-arm64.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            name, version = line.split('==')
            pins[name.lower().replace('_', '-')] = version
    return pins


def _vt(v):
    return tuple(int(x) for x in re.findall(r'\d+', v)[:3])


def test_every_declared_dependency_is_pinned_within_its_bounds():
    tomllib = pytest.importorskip('tomllib')        # Python 3.11+; requires-python allows 3.10
    meta = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    reqs = meta['dependencies'] + [r for group in meta['optional-dependencies'].values() for r in group]
    pins = _pins()
    for req in reqs:
        name, minimum = re.match(r'([A-Za-z0-9_.-]+)\s*>=\s*([\d.]+)', req).groups()
        key = name.lower().replace('_', '-')
        assert key in pins, f'{name} is declared but not pinned'
        assert _vt(pins[key]) >= _vt(minimum), f'{name} pin {pins[key]} below {minimum}'


def test_constraints_contain_no_local_or_editable_entries():
    text = (ROOT / 'config' / 'environment' / 'constraints-py3.12-macos-arm64.txt').read_text()
    home_prefix = '/'.join(['', 'Users', ''])                 # built at run time: never a literal in tracked files
    assert home_prefix not in text and 'file://' not in text and '\n-e ' not in text


def test_study_registry_references_existing_manifest_entries():
    reg = yaml.safe_load((ROOT / 'analyses' / 'studies.yaml').read_text())
    manifests = load_manifests(ROOT / 'config' / 'manifests')
    assert reg['schema'] == 'itoa-study-registry/2'
    for sid, spec in reg['studies'].items():
        for inp in spec.get('inputs', []):
            assert ('dataset' in inp) or ('root' in inp and 'path' in inp), (sid, inp)
            if 'dataset' in inp:
                file_entry(manifests[inp['dataset']], inp['file'])
            if inp.get('root') in ('repo', 'data', 'results', 'external', 'home'):
                assert not inp['path'].startswith(('/', '~')) and '..' not in Path(inp['path']).parts, (sid, inp)
        if spec.get('lock'):
            assert spec['lock'].endswith('.json')


def test_tests_import_this_checkouts_itoa():
    """pytest must exercise this checkout's src/itoa, not a copy installed from another checkout (pyproject pythonpath)."""
    import itoa
    assert Path(itoa.__file__).resolve().is_relative_to(ROOT / 'src'), itoa.__file__
