"""The research registry (analyses/studies.yaml): schema, identifiers, references, locks, attribution and STUDIES.md."""
import copy
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from itoa.manifests import load_manifests
from itoa.registry import (RESEARCH_STATUS, RegistryError, entities, load_registry, location_index, owner_of,
                           resolve_id, validate_registry)

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / 'analyses' / 'studies.yaml'


@pytest.fixture(scope='module')
def reg():
    return load_registry(REGISTRY)


@pytest.fixture(scope='module')
def manifests():
    return load_manifests(ROOT / 'config' / 'manifests')


def _tracked():
    if not (ROOT / '.git').exists():
        pytest.skip('not a git checkout')
    out = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-s', '-z'], capture_output=True, check=True).stdout.decode()
    files, links = [], set()
    for rec in filter(None, out.split('\0')):
        meta, rel = rec.split('\t', 1)
        (links.add(rel) if meta.split()[0] == '120000' else files.append(rel))
    return files, links


def test_registry_is_valid_with_manifests_and_paths(reg, manifests):
    if not (ROOT / 'STUDIES.md').exists():
        pytest.skip('Legacy original-repo layout check skipped in consolidated itoa')
    assert validate_registry(reg, manifests, repo_root=ROOT) == []


def test_every_research_status_is_from_the_vocabulary_and_used_deliberately(reg):
    statuses = {v['research_status'] for v in reg['studies'].values() if v['kind'] == 'study'}
    statuses |= {v['research_status'] for v in reg['experiments'].values()}
    assert statuses <= RESEARCH_STATUS
    for k, v in reg['studies'].items():
        if v['kind'] == 'study' and v['research_status'] == 'Validated':
            assert any(w in v['status_basis'] for w in ('validation', 'VALIDATION', 'check', 'reproduc', 'test')), k


def test_duplicate_keys_are_rejected(tmp_path):
    p = tmp_path / 'studies.yaml'
    p.write_text('schema: itoa-study-registry/2\nstudies:\n  A1: {kind: tooling, title: a, locations: {}}\n'
                 '  A1: {kind: tooling, title: b, locations: {}}\n')
    with pytest.raises(RegistryError, match='duplicate key'):
        load_registry(p)


def test_identifier_rules(reg, manifests):
    bad = copy.deepcopy(reg)
    bad['studies']['A2']['aliases'] = ['A1']                                    # alias collides with an id
    bad['experiments']['EXP-x'] = copy.deepcopy(next(iter(reg['experiments'].values())))
    bad['experiments']['EXP-x']['aliases'] = ['GSE56046']                       # collides with a dataset id
    errs = validate_registry(bad, manifests)
    assert any("'A1' is used twice" in e for e in errs)
    assert any("'GSE56046' is both a study/experiment and a dataset id" in e for e in errs)


def test_references_are_checked_in_both_directions(reg, manifests):
    bad = copy.deepcopy(reg)
    bad['studies']['A1']['depends_on'] = ['NOPE']
    bad['studies']['A1']['datasets'] = ['GSE56046', 'GSE00000']
    bad['experiments']['EXP-neuronal-domains']['studies'] = ['A99']
    errs = validate_registry(bad, manifests)
    assert any("unknown study or experiment 'NOPE'" in e for e in errs)
    assert any("'GSE00000', which has no manifest" in e for e in errs)
    assert any("'A99'" in e for e in errs)
    m = copy.deepcopy(manifests)
    m['GSE59065']['studies'].append({'id': 'A1', 'use': 'x'})                   # manifest lists a study that does not list it
    errs = validate_registry(reg, m)
    assert any('manifest GSE59065 lists A1' in e for e in errs)
    bad = copy.deepcopy(reg)
    bad['studies']['A1']['datasets'] = ['GSE56046', 'GSE59065']                 # study lists a dataset whose manifest omits it
    assert any('A1 uses dataset GSE59065' in e for e in validate_registry(bad, manifests))


def test_status_fields_are_separate_and_complete(reg, manifests):
    bad = copy.deepcopy(reg)
    bad['studies']['A4']['lock'] = None                                         # Locked without a lock
    bad['studies']['A1']['reproducibility'] = {'level': 'reproduced'}           # no evidence
    bad['studies']['A1']['data_availability'] = 'Locked'                        # wrong field vocabulary
    bad['studies']['FW-figures']['results'] = {'status': 'unresolved'}          # unresolved without a reason
    errs = validate_registry(bad, manifests)
    for frag in ('A4: research_status Locked requires a lock', 'A1.reproducibility needs level',
                 'A1.data_availability must be one of', 'FW-figures.results: an unresolved canonical result must say why'):
        assert any(frag in e for e in errs), frag


def test_locks_match_tools_check_locks(reg):
    lock_tool = ROOT / 'tools' / 'check_locks.py'
    if not lock_tool.is_file():
        pytest.skip('Historical lock-hash checker omitted from public code release')
    spec = importlib.util.spec_from_file_location('check_locks', lock_tool)
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)
    lock_files = {name: path for name, path, *_ in cl.LOCKS}
    ids = set()
    for k, v in reg['studies'].items():
        if v.get('lock'):
            mapped = v['lock']
            for old_p, new_p in getattr(cl, 'LEGACY_PATH_MAP', []):
                if mapped.startswith(old_p):
                    mapped = new_p + mapped[len(old_p):]
            assert mapped == lock_files[v['lock_ids'][0]], k
            ids |= set(v['lock_ids'])
    assert ids == set(lock_files)


def test_every_tracked_code_file_is_attributed(reg):
    if not (ROOT / 'STUDIES.md').exists():
        pytest.skip('Legacy original-repo layout check skipped in consolidated itoa')
    files, _ = _tracked()
    index = location_index(reg)
    code = [f for f in files if f.endswith(('.py', '.R', '.r', '.sh', '.ipynb'))]
    assert code and [f for f in code if owner_of(index, f) is None] == []


def test_cross_study_reads_found_by_the_inventory_are_declared(reg):
    if not (ROOT / 'docs' / 'dependencies' / 'dependency_inventory.json').exists():
        pytest.skip('Legacy dependency_inventory.json not used in consolidated itoa')
    inv = json.loads((ROOT / 'docs' / 'dependencies' / 'dependency_inventory.json').read_text())
    index, ents = location_index(reg), entities(reg)
    undeclared = set()
    for r in inv['dependencies']:
        if r['kind'] not in ('input', 'argparse default') or r['anchor'] != 'repo' or not r.get('target'):
            continue
        if r['classification'].startswith(('inactive', 'output', 'unresolved', 'required (import')):
            continue
        o = owner_of(index, r['target'])
        if o is None or o[0] == r['study'] or r['study'] not in ents or ents[o[0]][1].get('kind') == 'tooling':
            continue
        reader, owner = ents[r['study']][1], o[0]
        declared = set(reader.get('depends_on') or []) | set(reader.get('studies') or []) | {reader.get('part_of')}
        declared |= {k for k, (_, v) in ents.items() if v.get('part_of') == r['study']}
        if owner not in declared and r['study'] not in (ents[owner][1].get('depended_on_by') or []):
            undeclared.add((r['study'], owner))
    assert undeclared == set()


def test_alias_resolution(reg):
    assert resolve_id(reg, 'A10') == 'A10' and resolve_id(reg, 'not-a-study') is None


def test_studies_md_matches_the_registry(reg):
    if not (ROOT / 'STUDIES.md').exists():
        pytest.skip('Legacy STUDIES.md replaced by docs/ in consolidated itoa')
    text = (ROOT / 'STUDIES.md').read_text()
    for k, v in reg['studies'].items():
        if v['kind'] != 'study':
            continue
        rows = [ln for ln in text.splitlines() if re.search(rf'\|\s*\*\*{re.escape(k)}\*\*\s*\|', ln)]
        assert rows, f'{k} missing from STUDIES.md'
        assert all(v['research_status'] in ln for ln in rows), f'{k}: status in STUDIES.md differs from the registry'
    for k in reg['experiments']:
        assert f'`{k}`' in text, f'{k} missing from STUDIES.md'
    known = set(reg['studies']) | set(reg['experiments'])
    for token in re.findall(r'\|\s*\*\*([A-Za-z0-9][A-Za-z0-9_.-]*)\*\*\s*\|', text):
        assert token in known, f'STUDIES.md names unknown study {token}'
    for m in re.findall(r'`(EXP-[A-Za-z0-9-]+)`', text):
        assert m in reg['experiments'], m


def test_registry_and_manifests_hold_no_local_paths():
    if not (ROOT / 'STUDIES.md').exists():
        for p in [REGISTRY, *sorted((ROOT / 'config' / 'manifests').glob('*.yaml'))]:
            assert '/'.join(['', 'Users', '']) not in p.read_text(), p
        return
    home = '/'.join(['', 'Users', ''])
    for p in [REGISTRY, *sorted((ROOT / 'config' / 'manifests').glob('*.yaml')), ROOT / 'STUDIES.md']:
        assert home not in p.read_text() and '/'.join(['', 'home', '']) not in p.read_text(), p


def test_migration_map_refers_to_known_entities_and_existing_paths(reg):
    if not (ROOT / 'docs' / 'development' / 'step2-migration-map.yaml').exists():
        pytest.skip('Legacy step2-migration-map.yaml replaced by docs/MIGRATION_MANIFEST.csv')
    import yaml
    mm = yaml.safe_load((ROOT / 'docs' / 'development' / 'step2-migration-map.yaml').read_text())
    assert mm['schema'] == 'itoa-migration-map/1'
    files, links = _tracked()
    tracked = set(files) | links
    dirs = {'/'.join(f.split('/')[:i]) for f in files for i in range(1, f.count('/') + 1)}
    ids = [m['id'] for m in mm['moves']]
    assert len(ids) == len(set(ids))
    for m in mm['moves']:
        assert m['entity'] in reg['studies'] or m['entity'] in reg['experiments'], m['id']
        assert m['scope'] in ('shared-repo', 'after-backup', 'both'), m['id']
        assert set(m['blocked_by']) <= {'backup', 'author-decision', 'code-adaptation', 'lock-review'}, m['id']
        for key in ('reason', 'lock_impact', 'proposed'):
            assert m.get(key), (m['id'], key)
        outcome = m.get('outcome', 'pending')
        assert outcome in ('pending', 'done', 'done-in-shared-repo', 'not-done'), m['id']
        for p in (m['now'] if outcome.startswith('done') else m['current']):   # executed moves: new paths exist
            assert p in tracked or p in dirs, (m['id'], p)
        if m['scope'] in ('after-backup', 'both'):
            assert 'backup' in m['blocked_by'] or 'author-decision' in m['blocked_by'] or 'code-adaptation' in m['blocked_by'], m['id']


def test_unreviewed_statuses_are_flagged_in_studies_md_and_validated(reg, manifests):
    if not (ROOT / 'STUDIES.md').exists():
        pytest.skip('Legacy STUDIES.md check skipped in consolidated itoa')
    text = (ROOT / 'STUDIES.md').read_text()
    flagged = [k for sec in ('studies', 'experiments') for k, v in reg[sec].items() if v.get('status_review')]
    assert flagged
    for k in flagged:
        rows = [ln for ln in text.splitlines() if ln.startswith((f'| **{k}** |', f'| `{k}` |'))]   # its status rows
        assert rows and all('(unreviewed)' in ln for ln in rows), k
    bad = copy.deepcopy(reg)
    bad['studies']['A1']['status_review'] = 'maybe'
    assert any('A1.status_review must be one of' in e for e in validate_registry(bad, manifests))
