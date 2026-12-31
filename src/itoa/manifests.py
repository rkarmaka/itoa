"""Dataset manifests: what a dataset is, where its files live, and what is known about them (I/O only).

A manifest (``config/manifests/<ID>.yaml``) describes one dataset, independently of any analysis. The formal schema is
``config/manifests/dataset-manifest.schema.json``; ``validate_manifest`` enforces its required fields, vocabularies and
allowed keys without extra dependencies (``tests/test_manifests.py`` keeps the two in step), plus these:
- every field whose value is the string ``unknown`` must appear in ``unknowns`` with a reason;
- every file without a SHA-256 states why (``checksum_status``);
- file paths are relative (no absolute paths, ``~`` or ``..``);
- restricted or unpublished datasets carry access notes.

Modalities are kept distinct. Each manifest states its own measurement (feature, values, scale) and a comparability
note; nothing here implies that methylation, transcript or protein measurements are interchangeable.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .paths import PathConfig

SCHEMA_ID = 'itoa-dataset-manifest/1'
MODALITIES = {'dna_methylation', 'transcriptomics', 'proteomics', 'chromatin_accessibility', 'genotype', 'other'}
ACCESS = {'public', 'controlled', 'restricted', 'unpublished'}
DESIGNS = {'cross-sectional', 'paired', 'longitudinal', 'case-control', 'atlas', 'time-course', 'other', 'unknown'}
FILE_ROLES = {'raw', 'processed', 'derived', 'metadata', 'annotation', 'documentation'}
FILE_ROOTS = {'dataset', 'data', 'external', 'results', 'repo'}
FILE_KINDS = {'file', 'directory'}
REQUIRED = ('schema', 'id', 'title', 'accessions', 'organism', 'biosample', 'modality', 'design', 'source', 'access',
            'local', 'reference', 'files', 'samples', 'processing', 'studies', 'unknowns', 'provenance')
OPTIONAL_TOP = ()
FILE_KEYS = {'id', 'role', 'root', 'path', 'kind', 'description', 'bytes', 'sha256', 'checksum_source', 'checksum_status',
             'source_url', 'derived_from', 'rebuild', 'access', 'members'}
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


def load_manifest(path: str | Path) -> dict:
    try:
        with open(path) as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as e:
        raise ValueError(f'{path}: cannot read manifest: {e}') from e
    if not isinstance(data, dict):
        raise ValueError(f'{path}: a manifest must be a mapping')
    return data


def load_manifests(directory: str | Path) -> dict[str, dict]:
    """All manifests of a directory, keyed by id. The file name must be ``<id>.yaml``, so ids are unique by construction."""
    out = {}
    for p in sorted(Path(directory).glob('*.yaml')):
        m = load_manifest(p)
        if m.get('id') != p.stem:
            raise ValueError(f'{p}: id {m.get("id")!r} does not match the file name (expected {p.stem!r})')
        out[p.stem] = m
    return out


def _unknown_fields(node, prefix=''):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ('unknowns', 'provenance'):
                continue
            yield from _unknown_fields(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _unknown_fields(v, f'{prefix}[{i}]')
    elif isinstance(node, str) and node.strip().lower() == 'unknown':
        yield prefix


def _relative_ok(p) -> bool:
    s = str(p)
    return bool(s) and not s.startswith(('/', '~')) and '..' not in Path(s).parts and '\\' not in s


def validate_manifest(m: dict) -> list[str]:
    """Return a list of problems; an empty list means the manifest is valid."""
    errs = []
    for k in REQUIRED:
        if k not in m:
            errs.append(f'missing required field: {k}')
    if errs:
        return errs
    extra = set(m) - set(REQUIRED) - set(OPTIONAL_TOP)
    if extra:
        errs.append(f'unknown top-level field(s) {sorted(extra)} (see dataset-manifest.schema.json)')
    if m['schema'] != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}')
    if not isinstance(m['id'], str) or not ID_RE.match(m['id']):
        errs.append('id must be a short identifier (letters, digits, . _ -)')
    if not isinstance(m['accessions'], list):
        errs.append('accessions must be a list (empty only for datasets without a public accession)')
    else:
        for i, a in enumerate(m['accessions']):
            if not isinstance(a, dict) or not {'repository', 'id'} <= set(a):
                errs.append(f'accessions[{i}] needs repository and id')
    mod = m['modality']
    if not isinstance(mod, dict) or mod.get('type') not in MODALITIES:
        errs.append(f'modality.type must be one of {sorted(MODALITIES)}')
    else:
        meas = mod.get('measurement')
        if not isinstance(meas, dict) or not {'feature', 'values', 'comparability'} <= set(meas):
            errs.append('modality.measurement needs feature, values and comparability (state what the numbers are)')
    design = m['design']
    if not isinstance(design, dict) or design.get('type') not in DESIGNS:
        errs.append(f'design.type must be one of {sorted(DESIGNS)}')
    access = m['access']
    if not isinstance(access, dict) or access.get('class') not in ACCESS:
        errs.append(f'access.class must be one of {sorted(ACCESS)}')
    elif access['class'] in ('restricted', 'unpublished', 'controlled') and not access.get('notes'):
        errs.append('restricted, unpublished or controlled datasets need access.notes')
    local = m['local']
    if not isinstance(local, dict) or not _relative_ok(local.get('default_dir', '')):
        errs.append('local.default_dir must be a relative directory name under the data root')
    ids = set()
    if not isinstance(m['files'], list) or not m['files']:
        errs.append('files must be a non-empty list')
    else:
        for i, f in enumerate(m['files']):
            where = f'files[{i}]'
            if not isinstance(f, dict):
                errs.append(f'{where} must be a mapping'); continue
            for k in ('id', 'role', 'root', 'path', 'kind'):
                if k not in f:
                    errs.append(f'{where} missing {k}')
            if set(f) - FILE_KEYS:
                errs.append(f'{where}: unknown field(s) {sorted(set(f) - FILE_KEYS)}')
            if f.get('access') is not None and f['access'] not in ACCESS:
                errs.append(f'{where}.access must be one of {sorted(ACCESS)}')
            if f.get('id') in ids:
                errs.append(f'{where}: duplicate file id {f.get("id")!r}')
            ids.add(f.get('id'))
            if f.get('role') not in FILE_ROLES:
                errs.append(f'{where}.role must be one of {sorted(FILE_ROLES)}')
            if f.get('root') not in FILE_ROOTS:
                errs.append(f'{where}.root must be one of {sorted(FILE_ROOTS)}')
            if f.get('kind') not in FILE_KINDS:
                errs.append(f'{where}.kind must be file or directory')
            if not _relative_ok(f.get('path', '')):
                errs.append(f'{where}.path must be relative (no "/" prefix, "~" or "..")')
            sha = f.get('sha256')
            if sha is not None and not (isinstance(sha, str) and SHA_RE.match(sha)):
                errs.append(f'{where}.sha256 must be 64 lowercase hex characters or null')
            if sha is None and not f.get('checksum_status'):
                errs.append(f'{where}: no sha256, so checksum_status must say why (for example "not recorded")')
            if sha is not None and not f.get('checksum_source'):
                errs.append(f'{where}: sha256 given without checksum_source (where it was recorded)')
            if f.get('bytes') is not None and not (isinstance(f['bytes'], int) and not isinstance(f['bytes'], bool) and f['bytes'] >= 0):
                errs.append(f'{where}.bytes must be a non-negative integer or null')
            for d in f.get('derived_from', []) or []:
                if d not in {x.get('id') for x in m['files'] if isinstance(x, dict)}:
                    errs.append(f'{where}.derived_from refers to unknown file id {d!r}')
    if not isinstance(m['studies'], list):
        errs.append('studies must be a list')
    if not isinstance(m['unknowns'], list) or any(not isinstance(u, dict) or not {'field', 'reason'} <= set(u) for u in m['unknowns']):
        errs.append('unknowns must be a list of {field, reason}')
    else:
        declared = [u['field'] for u in m['unknowns']]
        for fld in _unknown_fields(m):
            if not any(fld == d or fld.startswith(d + '.') or fld.startswith(d + '[') for d in declared):
                errs.append(f'value "unknown" at {fld} is not declared in unknowns')
    if not isinstance(m['provenance'], list) or any(not isinstance(p, dict) or not {'fact', 'source'} <= set(p) for p in m['provenance']):
        errs.append('provenance must be a list of {fact, source}')
    return errs


def resolve_file(m: dict, entry: dict, paths: PathConfig) -> Path:
    """Absolute location of a manifest file entry under the configured roots."""
    if entry['root'] == 'dataset':
        return paths.dataset_dir(m['id'], m['local']['default_dir']) / entry['path']
    return paths.resolve(entry['root'], entry['path'])


def file_entry(m: dict, file_id: str) -> dict:
    for f in m['files']:
        if f['id'] == file_id:
            return f
    raise KeyError(f'{m["id"]}: no file with id {file_id!r}')
