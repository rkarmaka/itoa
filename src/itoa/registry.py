"""Research registry: studies, experiments and their links to datasets (I/O and validation only; no science).

The registry is ``analyses/studies.yaml`` (schema ``itoa-study-registry/2``). It extends the Step 1 study registry; the
dataset manifests (``config/manifests/``) remain the record of each dataset. There is no other registry.

Entities
- ``studies``: a defined scientific question or analysis (``kind: study``), or package tooling (``kind: tooling``).
- ``experiments``: exploratory, one-off or abandoned work (sensitivity tests, mathematical investigations, temporary
  visualizations) that is not a study.
- Datasets are not entities here; studies refer to them by manifest id. A *run* is one execution; runs are recorded by
  each study's own run manifests and logs, not in the registry.

Status fields are kept apart and never imply one another:
- ``research_status``: the scientific standing (Locked, Validated, Active, Exploratory, Superseded, Deferred,
  Unresolved). A completed analysis is not Validated unless ``status_basis`` cites recorded validation evidence.
- ``data_availability``: whether the inputs can be obtained.
- ``reproducibility.level``: what has been shown about re-running it. A Locked study is not thereby reproducible.

``validate_registry`` checks structure, vocabularies, identifier uniqueness, references between studies, experiments and
dataset manifests, and (given a checkout) that code and documentation paths exist.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .manifests import _relative_ok as _relative
from .paths import ConfigError

SCHEMA = 'itoa-study-registry/2'
KINDS = {'study', 'tooling'}
RESEARCH_STATUS = {'Locked', 'Validated', 'Active', 'Exploratory', 'Superseded', 'Deferred', 'Unresolved'}
DATA_AVAILABILITY = {
    'public': 'every input comes from a public source and no derived input exists only locally',
    'public-with-local-derivatives': 'public sources, but some required inputs are derived files or outputs of other '
                                     'studies that exist only in the research checkout (regenerable in principle)',
    'requires-unpublished': 'at least one required input is unpublished or restricted',
    'incomplete': 'at least one required input is not available anywhere on record',
    'none-required': 'no data input (theory, mathematics, tooling)',
}
REPRODUCIBILITY = {
    'not-assessed': 'nothing recorded about re-running it',
    'blocked': 'cannot be re-run from what is on record (missing code or inputs)',
    'inputs-ready': 'preflight is READY in the research checkout; no re-run was attempted',
    'outputs-checked': 'stored outputs pass recorded checks (locks, output tests, reported-number checks); not a re-run',
    'reproduced': 'a recorded re-run or independent implementation reproduced the outputs within a stated tolerance',
}
SHARING = {'shareable', 'partly-shareable', 'not-shareable'}
RESULT_STATUS = {'established', 'unresolved', 'not-applicable'}
RESULT_LISTS = ('primary', 'sensitivity', 'replication', 'historical', 'staged', 'conflicts')
LOCATION_ROLES = ('code', 'outputs', 'historical', 'third_party')
EXP_FINDING = {'useful', 'none', 'unclear', 'not-applicable'}
EXP_RECOMMENDATION = {'promote-to-study', 'merge-into-study', 'keep-exploratory', 'archive', 'unresolved'}
PURPOSE_CERTAINTY = {'recorded', 'inferred', 'unknown'}
STATUS_REVIEW = {'unreviewed'}   # optional flag: the recorded status awaits the author's review

STUDY_FIELDS = ('title', 'kind', 'question', 'purpose', 'datasets', 'entrypoints', 'methods', 'input_summary',
                'locations', 'claims', 'depends_on', 'research_status', 'status_basis', 'data_availability',
                'reproducibility', 'sharing', 'documentation', 'limitations', 'results')
STUDY_OPTIONAL = ('aliases', 'part_of', 'lock', 'lock_ids', 'notes', 'working_directory', 'software', 'inputs',
                  'symlinks', 'status_review')
TOOLING_FIELDS = ('title', 'kind', 'locations')
TOOLING_OPTIONAL = ('aliases', 'notes', 'software', 'inputs', 'documentation', 'entrypoints', 'datasets', 'depends_on',
                    'symlinks', 'working_directory')
EXPERIMENT_FIELDS = ('title', 'locations', 'purpose', 'purpose_certainty', 'datasets', 'studies', 'inputs', 'outputs',
                     'depended_on_by', 'finding', 'recommendation', 'research_status')
EXPERIMENT_OPTIONAL = ('notes', 'finding_note', 'aliases', 'status_review')
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')


class RegistryError(ConfigError):
    """An unreadable or structurally invalid registry."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (PyYAML otherwise keeps the last one silently)."""


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f'duplicate key {key!r}', key_node.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_yaml_unique(path: str | Path):
    try:
        return yaml.load(Path(path).read_text(), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as e:
        raise RegistryError(f'cannot read {path}: {e}') from e


def load_registry(path: str | Path) -> dict:
    reg = load_yaml_unique(path)
    if not isinstance(reg, dict) or reg.get('schema') != SCHEMA or not isinstance(reg.get('studies'), dict):
        raise RegistryError(f'{path}: expected schema {SCHEMA!r} with a "studies" mapping')
    reg.setdefault('experiments', {})
    if not isinstance(reg['experiments'], dict):
        raise RegistryError(f'{path}: "experiments" must be a mapping')
    return reg


def entities(reg: dict) -> dict:
    """id -> (section, entry) for every study and experiment."""
    out = {k: ('studies', v) for k, v in reg['studies'].items()}
    out.update({k: ('experiments', v) for k, v in reg['experiments'].items()})
    return out


def resolve_id(reg: dict, ident: str) -> str | None:
    """Canonical id for an id or a recorded alias (for example a former id)."""
    if ident in reg['studies'] or ident in reg['experiments']:
        return ident
    for k, (_, v) in entities(reg).items():
        if ident in (v.get('aliases') or []):
            return k
    return None


def location_index(reg: dict) -> list[tuple[str, str, str]]:
    """(path prefix, entity id, role) sorted longest prefix first; the longest matching prefix owns a path."""
    rows = []
    for eid, (_, v) in entities(reg).items():
        for role, paths in (v.get('locations') or {}).items():
            for p in paths or []:
                rows.append((p.rstrip('/'), eid, role))
    return sorted(rows, key=lambda r: (-len(r[0]), r[0]))


def owner_of(index: list, path: str) -> tuple[str, str] | None:
    """(entity id, role) owning a repository-relative path, by longest matching prefix."""
    for prefix, eid, role in index:
        if path == prefix or path.startswith(prefix + '/'):
            return eid, role
    return None


def _check_list(errs, where, entry, key, allow_empty=True):
    v = entry.get(key)
    if not isinstance(v, list) or (not allow_empty and not v):
        errs.append(f'{where}.{key} must be a {"non-empty " if not allow_empty else ""}list')
        return []
    return v


def validate_registry(reg: dict, manifests: dict | None = None, repo_root: str | Path | None = None) -> list[str]:
    """Problems in the registry; an empty list means it is valid.

    ``manifests`` (id -> manifest) enables dataset cross-references; ``repo_root`` enables existence checks of code
    and documentation paths (outputs are not checked: most are not distributed).
    """
    errs = []
    extra = set(reg) - {'schema', 'studies', 'experiments'}
    if extra:
        errs.append(f'unknown top-level field(s) {sorted(extra)}')
    ents = entities(reg)
    seen = {}
    for section in ('studies', 'experiments'):
        for k, v in reg[section].items():
            for ident in [k] + list((v or {}).get('aliases') or []):
                if not isinstance(ident, str) or not ID_RE.match(ident):
                    errs.append(f'{section}.{k}: invalid identifier {ident!r}')
                if ident in seen:
                    errs.append(f'identifier {ident!r} is used twice ({seen[ident]} and {section}.{k})')
                seen[ident] = f'{section}.{k}'
    if manifests is not None:
        for ident in sorted(set(seen) & set(manifests)):
            errs.append(f'identifier {ident!r} is both a study/experiment and a dataset id')
    root = Path(repo_root) if repo_root is not None else None

    def check_paths(where, paths, must_exist):
        for p in paths:
            if not isinstance(p, str) or not _relative(p):
                errs.append(f'{where}: path {p!r} must be relative (no "/", "~" or "..")')
            elif must_exist and root is not None and not (root / p).exists() and not (root / p).is_symlink():
                errs.append(f'{where}: {p} does not exist in this checkout')

    for k, v in reg['studies'].items():
        where = f'studies.{k}'
        if not isinstance(v, dict):
            errs.append(f'{where} must be a mapping'); continue
        kind = v.get('kind')
        if kind not in KINDS:
            errs.append(f'{where}.kind must be one of {sorted(KINDS)}'); continue
        fields, optional = (STUDY_FIELDS, STUDY_OPTIONAL) if kind == 'study' else (TOOLING_FIELDS, TOOLING_OPTIONAL)
        for f in fields:
            if f not in v:
                errs.append(f'{where}: missing {f}')
        unknown = set(v) - set(fields) - set(optional)
        if unknown:
            errs.append(f'{where}: unknown field(s) {sorted(unknown)}')
        locs = v.get('locations') or {}
        if not isinstance(locs, dict) or set(locs) - set(LOCATION_ROLES):
            errs.append(f'{where}.locations must map {list(LOCATION_ROLES)} to path lists')
        else:
            for role, paths in locs.items():
                check_paths(f'{where}.locations.{role}', paths or [], must_exist=role in ('code', 'third_party'))
        check_paths(f'{where}.entrypoints', v.get('entrypoints') or [], must_exist=True)
        check_paths(f'{where}.documentation', v.get('documentation') or [], must_exist=True)
        for d in v.get('depends_on') or []:
            if d not in ents:
                errs.append(f'{where}.depends_on refers to unknown study or experiment {d!r}')
            elif d == k:
                errs.append(f'{where} depends on itself')
        if manifests is not None:
            for d in v.get('datasets') or []:
                if d not in manifests:
                    errs.append(f'{where}.datasets refers to {d!r}, which has no manifest')
        if kind != 'study':
            continue
        for f in ('datasets', 'entrypoints', 'methods', 'input_summary', 'claims', 'depends_on', 'documentation',
                  'limitations'):
            _check_list(errs, where, v, f)
        st = v.get('research_status')
        if 'status_review' in v and v['status_review'] not in STATUS_REVIEW:
            errs.append(f'{where}.status_review must be one of {sorted(STATUS_REVIEW)}')
        if st not in RESEARCH_STATUS:
            errs.append(f'{where}.research_status must be one of {sorted(RESEARCH_STATUS)}')
        if not v.get('status_basis'):
            errs.append(f'{where}.status_basis must cite the record that supports the status')
        if (st == 'Locked') != bool(v.get('lock')):
            errs.append(f'{where}: research_status Locked requires a lock, and a lock requires Locked')
        if v.get('part_of') is not None and v['part_of'] not in reg['studies']:
            errs.append(f'{where}.part_of refers to unknown study {v["part_of"]!r}')
        if v.get('data_availability') not in DATA_AVAILABILITY:
            errs.append(f'{where}.data_availability must be one of {sorted(DATA_AVAILABILITY)}')
        rp = v.get('reproducibility')
        if not isinstance(rp, dict) or rp.get('level') not in REPRODUCIBILITY or not rp.get('evidence'):
            errs.append(f'{where}.reproducibility needs level (one of {sorted(REPRODUCIBILITY)}) and evidence')
        sh = v.get('sharing')
        if not isinstance(sh, dict) or sh.get('suitable') not in SHARING or not sh.get('notes'):
            errs.append(f'{where}.sharing needs suitable (one of {sorted(SHARING)}) and notes')
        res = v.get('results')
        if not isinstance(res, dict) or res.get('status') not in RESULT_STATUS:
            errs.append(f'{where}.results.status must be one of {sorted(RESULT_STATUS)}')
        else:
            if set(res) - set(RESULT_LISTS) - {'status', 'notes'}:
                errs.append(f'{where}.results: unknown field(s) {sorted(set(res) - set(RESULT_LISTS) - {"status", "notes"})}')
            for key in RESULT_LISTS:
                if key in res and not isinstance(res[key], list):
                    errs.append(f'{where}.results.{key} must be a list')
            if res['status'] == 'established' and not res.get('primary'):
                errs.append(f'{where}.results: an established canonical result needs a primary entry')
            if res['status'] == 'unresolved' and not (res.get('conflicts') or res.get('notes')):
                errs.append(f'{where}.results: an unresolved canonical result must say why (conflicts or notes)')

    for k, v in reg['experiments'].items():
        where = f'experiments.{k}'
        if not isinstance(v, dict):
            errs.append(f'{where} must be a mapping'); continue
        for f in EXPERIMENT_FIELDS:
            if f not in v:
                errs.append(f'{where}: missing {f}')
        unknown = set(v) - set(EXPERIMENT_FIELDS) - set(EXPERIMENT_OPTIONAL)
        if unknown:
            errs.append(f'{where}: unknown field(s) {sorted(unknown)}')
        locs = v.get('locations') or {}
        if not isinstance(locs, dict) or set(locs) - set(LOCATION_ROLES):
            errs.append(f'{where}.locations must map {list(LOCATION_ROLES)} to path lists')
        else:
            for role, paths in locs.items():
                check_paths(f'{where}.locations.{role}', paths or [], must_exist=False)
        if v.get('purpose_certainty') not in PURPOSE_CERTAINTY:
            errs.append(f'{where}.purpose_certainty must be one of {sorted(PURPOSE_CERTAINTY)}')
        if v.get('finding') not in EXP_FINDING:
            errs.append(f'{where}.finding must be one of {sorted(EXP_FINDING)}')
        if v.get('recommendation') not in EXP_RECOMMENDATION:
            errs.append(f'{where}.recommendation must be one of {sorted(EXP_RECOMMENDATION)}')
        if v.get('research_status') not in RESEARCH_STATUS:
            errs.append(f'{where}.research_status must be one of {sorted(RESEARCH_STATUS)}')
        if 'status_review' in v and v['status_review'] not in STATUS_REVIEW:
            errs.append(f'{where}.status_review must be one of {sorted(STATUS_REVIEW)}')
        for f in ('studies', 'depended_on_by'):
            for d in _check_list(errs, where, v, f):
                if d not in ents:
                    errs.append(f'{where}.{f} refers to unknown study or experiment {d!r}')
        for f in ('inputs', 'outputs'):
            _check_list(errs, where, v, f)
        if manifests is not None:
            for d in _check_list(errs, where, v, 'datasets'):
                if d not in manifests:
                    errs.append(f'{where}.datasets refers to {d!r}, which has no manifest')

    index = location_index(reg)
    dup = {}
    for prefix, eid, _ in index:
        if prefix in dup and dup[prefix] != eid:
            errs.append(f'location {prefix!r} is declared by both {dup[prefix]} and {eid}')
        dup[prefix] = eid

    if manifests is not None:                                   # both directions of the dataset-study link
        for ds, m in manifests.items():
            listed = {s.get('id') for s in m.get('studies') or []}
            for s in sorted(x for x in listed if x is not None):
                if s not in ents:
                    errs.append(f'manifest {ds}: studies lists {s!r}, which is not in the registry')
                elif ds not in (ents[s][1].get('datasets') or []):
                    errs.append(f'manifest {ds} lists {s}, but {s}.datasets does not list {ds}')
            for k, (_, v) in ents.items():
                if ds in (v.get('datasets') or []) and k not in listed:
                    errs.append(f'{k} uses dataset {ds}, but manifest {ds} does not list {k} under studies')
    return errs
