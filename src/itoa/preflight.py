"""Preflight: is the environment and input data for a study available? (I/O only; reads, never writes.)

This is the *environment* tier. It is separate from the package tests (``pytest``) and from scientific reproduction
checks (``tools/check_locks.py`` and each study's own output tests), and it never replaces or weakens those.

A study's requirements live in the study registry (``analyses/studies.yaml``). Each input names where today's code
actually reads it:
- ``root: repo | data | results | external``, resolved through ``itoa.paths``;
- ``root: home``, a location fixed in frozen code (``Path.home()``), which configuration cannot move.

An input may link to a dataset manifest entry (``dataset`` + ``file``); its size and SHA-256 then come from the
manifest. Every problem becomes a diagnostic, never an unexplained traceback.

The report answers separate questions, and none implies another (``Report.summary``):
- environment: required software present and recent enough;
- inputs: required inputs present (or intentionally unavailable, for restricted inputs);
- integrity: which present inputs were compared with a recorded SHA-256. Files up to 64 MB are hashed by default;
  larger ones only with ``checksums='all'`` (``--checksums all``). READY never means "checksums verified";
- readiness: READY only when nothing required is missing, mismatched or intentionally unavailable;
- scientific reproduction: never assessed here.

Exit codes: 0 READY; 1 NOT READY (missing software or inputs, or a mismatch); 2 invalid configuration;
3 NOT READY because required restricted or unpublished inputs are intentionally unavailable.
"""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .manifests import file_entry, load_manifests, resolve_file, validate_manifest
from .paths import ConfigError, PathConfig, load_paths
from .provenance import sha256_file
from .registry import load_registry, resolve_id

REGISTRY_REL = Path('analyses/studies.yaml')
MANIFESTS_REL = Path('config/manifests')
SMALL = 64 * 1024 * 1024
RESTRICTED_ACCESS = {'restricted', 'unpublished', 'controlled'}
PACKAGE_CHECKOUT = Path(__file__).resolve().parents[2]


# Input statuses, from strongest to weakest evidence. Only "verified" means the content was compared with a recorded
# SHA-256; "size-verified" means the byte count matched and the SHA-256 was not checked (or none is recorded);
# "present-unverifiable" means the input exists and nothing recorded can be compared with it.
PRESENT = ('verified', 'size-verified', 'present-unverifiable')
BLOCKING = ('missing', 'invalid', 'mismatch', 'broken-symlink')
SCIENTIFIC = 'NOT ASSESSED (preflight never checks results; see tools/check_locks.py and the study output tests)'


@dataclass
class Check:
    category: str            # configuration | software | input | lock | repository
    item: str
    status: str              # ok | verified | size-verified | present-unverifiable | present-unverified (lock) | missing |
                             # invalid | mismatch | broken-symlink | unavailable-restricted | warning
    detail: str = ''
    required: bool = True
    checksum: str = 'n/a'    # inputs: verified | not-checked | not-recorded | mismatch | n/a

    def as_dict(self):
        return dict(category=self.category, item=self.item, status=self.status, detail=self.detail, required=self.required,
                    checksum=self.checksum)


@dataclass
class Report:
    study: str
    title: str = ''
    checks: list = field(default_factory=list)
    paths: dict = field(default_factory=dict)
    checksum_mode: str = 'small'

    def add(self, *a, **k):
        self.checks.append(Check(*a, **k))

    def summary(self) -> dict:
        """Separate answers: environment, inputs, input integrity, readiness and scientific reproduction."""
        sw = [c for c in self.checks if c.category == 'software']
        inp = [c for c in self.checks if c.category == 'input']
        env = 'INCOMPATIBLE' if any(c.status in BLOCKING for c in sw) else 'COMPATIBLE'
        absent = [c for c in inp if c.required and c.status in BLOCKING]
        restricted = [c for c in inp if c.required and c.status == 'unavailable-restricted']
        present = [c for c in inp if c.status in PRESENT]
        if absent:
            inputs = f'PROBLEMS ({len(absent)} required input(s) missing, invalid or mismatched)'
        elif restricted:
            inputs = f'RESTRICTED INPUTS UNAVAILABLE ({len(restricted)} required, intentionally not distributed)'
        else:
            inputs = f'ALL REQUIRED PRESENT ({len(present)} present)'
        n = {k: sum(c.checksum == k for c in present) for k in ('verified', 'not-checked', 'not-recorded')}
        recorded = n['verified'] + n['not-checked']
        if recorded == 0:
            integrity = 'NO CHECKSUMS RECORDED'
        elif n['not-checked'] == 0:
            integrity = f'VERIFIED (all {recorded} recorded SHA-256 checked)'
        else:
            integrity = (f"PARTIAL ({n['verified']} of {recorded} recorded SHA-256 checked; {n['not-checked']} not checked in "
                         f"mode '{self.checksum_mode}'; use --checksums all)")
        if n['not-recorded']:
            integrity += f"; {n['not-recorded']} present input(s) have no recorded SHA-256"
        verdict, _ = self.verdict
        return dict(environment=env, inputs=inputs, integrity=integrity, readiness=verdict, scientific_reproduction=SCIENTIFIC)

    @property
    def verdict(self):
        """Readiness to execute. READY never implies verified checksums or reproduced results (see summary())."""
        if any(c.category == 'configuration' and c.status == 'invalid' for c in self.checks):
            return 'INVALID CONFIGURATION', 2
        if any(c.required and c.status in BLOCKING for c in self.checks):
            return 'NOT READY', 1
        if any(c.required and c.status == 'unavailable-restricted' for c in self.checks):
            return 'NOT READY: required restricted inputs are intentionally unavailable', 3
        return 'READY', 0

    def as_dict(self):
        v, code = self.verdict
        return dict(study=self.study, title=self.title, verdict=v, exit_code=code, checksum_mode=self.checksum_mode,
                    summary=self.summary(), paths=self.paths, checks=[c.as_dict() for c in self.checks])

    def text(self):
        marks = {'ok': 'ok  ', 'verified': 'sha ', 'size-verified': 'size', 'present-unverifiable': 'here',
                 'present-unverified': 'here', 'warning': 'warn', 'unavailable-restricted': 'rstr'}
        out = [f'Preflight: {self.study}' + (f' — {self.title}' if self.title else '')]
        for key in ('repo_root', 'data_root', 'results_root', 'external_root'):
            if key in self.paths:
                out.append(f'  {key:13s} {self.paths[key]}  [{self.paths.get("sources", {}).get(key, "")}]')
        for c in self.checks:
            mark = marks.get(c.status, 'FAIL')
            if not c.required and c.status in BLOCKING + ('unavailable-restricted',):
                mark = 'opt '
            out.append(f'  [{mark}] {c.category:13s} {c.item}' + (f' — {c.detail}' if c.detail else ''))
        out.append('Legend: sha = SHA-256 verified; size = size matched, SHA-256 not checked or not recorded; here = present, '
                   'nothing recorded to compare; rstr = restricted, intentionally not distributed; opt = optional.')
        for k, v in self.summary().items():
            out.append(f'{k.replace("_", " ").capitalize():24s}{v}')
        return '\n'.join(out)


def _locate(repo_root: Path, rel: Path) -> Path:
    """Registry and manifests come from the checkout being checked, else from this package's own checkout."""
    for base in (repo_root, PACKAGE_CHECKOUT):
        if (base / rel).exists():
            return base / rel
    raise ConfigError(f'{rel} not found in {repo_root} or in the package checkout {PACKAGE_CHECKOUT}')


def _version_tuple(v: str):
    return tuple(int(x) for x in re.findall(r'\d+', v)[:3])


def check_python(spec: str):
    """'numpy>=1.24' or 'yaml' (import name, optional distribution in brackets: 'yaml[PyYAML]>=6')."""
    m = re.match(r'^([A-Za-z0-9_.]+)(?:\[([A-Za-z0-9_.-]+)\])?\s*(>=\s*([\d.]+))?$', spec.strip())
    if not m:
        return 'invalid', f'unreadable requirement {spec!r}'
    module, dist, minimum = m.group(1), m.group(2) or m.group(1), m.group(4)
    if importlib.util.find_spec(module) is None:
        return 'missing', f'Python module {module!r} is not importable' + (f' (need {dist}>={minimum})' if minimum else '')
    try:
        have = md.version(dist)
    except md.PackageNotFoundError:
        return 'ok', 'importable (version unknown)'
    if minimum and _version_tuple(have) < _version_tuple(minimum):
        return 'mismatch', f'{dist} {have} installed; need >= {minimum}'
    return 'ok', f'{dist} {have}'


sha256 = sha256_file


def _resolve_input(inp: dict, paths: PathConfig, manifests: dict):
    """(path, manifest entry or None, access, note)."""
    entry, manifest = None, None
    if 'dataset' in inp:
        manifest = manifests.get(inp['dataset'])
        if manifest is None:
            raise ConfigError(f'unknown dataset {inp["dataset"]!r} (no manifest in {MANIFESTS_REL})')
        entry = file_entry(manifest, inp['file'])
    root = inp.get('root')
    note = ''
    if root == 'home':
        rel = Path(inp['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ConfigError(f'home-relative path must be relative: {inp["path"]!r}')
        path = Path.home() / rel
        note = 'fixed location in frozen code (not configurable)'
    elif root:
        path = paths.resolve(root, inp['path'])
        if root == 'repo' and entry is not None:
            note = 'fixed repository-relative location in frozen code'
    elif entry is not None:
        path = resolve_file(manifest, entry, paths)
    else:
        raise ConfigError(f'input needs root+path or dataset+file: {inp}')
    access = inp.get('access') or (entry or {}).get('access') or (manifest or {}).get('access', {}).get('class', 'public')
    return path, entry, access, note


def check_input(inp: dict, paths: PathConfig, manifests: dict, checksums: str):
    label = inp.get('label') or (f"{inp['dataset']}:{inp['file']}" if 'dataset' in inp else inp.get('path', '?'))
    required = not inp.get('optional', False)
    try:
        path, entry, access, note = _resolve_input(inp, paths, manifests)
    except (ConfigError, KeyError) as e:
        return [Check('configuration', label, 'invalid', str(e))]
    shown = str(path)
    if os.path.islink(path) and not path.exists():
        return [Check('input', label, 'broken-symlink', f'{shown} -> {os.readlink(path)}', required)]
    if not path.exists():
        if access in RESTRICTED_ACCESS:
            return [Check('input', label, 'unavailable-restricted',
                          f'{access} input not present at {shown}; intentionally not distributed', required)]
        hint = {'data': 'set ITOA_DATA_ROOT or data_root', 'results': 'set ITOA_RESULTS_ROOT or results_root',
                'external': 'set ITOA_EXTERNAL_ROOT or external_root', 'repo': 'run against the research checkout (ITOA_REPO_ROOT)',
                'home': 'this frozen study reads a fixed home-directory location'}.get(inp.get('root') or 'data', '')
        if 'dataset' in inp and not inp.get('root'):
            hint = f'set datasets.{inp["dataset"]} in itoa.local.yaml or ITOA_DATA_ROOT'
        return [Check('input', label, 'missing', f'expected at {shown}' + (f'; {hint}' if hint else '') + (f'; {note}' if note else ''), required)]
    where = shown + (f' ({note})' if note else '')
    if entry is None:
        return [Check('input', label, 'present-unverifiable', f'{where}; no manifest record, so size and SHA-256 cannot be checked',
                      required, 'not-recorded')]
    if entry.get('kind', 'file') == 'directory':
        if not path.is_dir():
            return [Check('input', label, 'invalid', f'{shown}: the manifest records a directory; found a file', required)]
        return [Check('input', label, 'present-unverifiable', f'{where}; directory, contents not verified', required, 'not-recorded')]
    if not path.is_file():
        return [Check('input', label, 'invalid', f'{shown}: the manifest records a file; found a directory', required)]
    size = path.stat().st_size
    if entry.get('bytes') is not None and size != entry['bytes']:
        return [Check('input', label, 'mismatch', f'{shown}: {size} bytes, manifest records {entry["bytes"]}', required, 'mismatch')]
    sized = entry.get('bytes') is not None
    if not entry.get('sha256'):
        why = entry.get('checksum_status', 'no SHA-256 recorded')
        return [Check('input', label, 'size-verified' if sized else 'present-unverifiable',
                      f'{where}; ' + ('size matches; ' if sized else '') + f'no SHA-256 recorded ({why})', required, 'not-recorded')]
    if checksums == 'all' or (checksums == 'small' and size <= SMALL):
        if sha256(path) != entry['sha256']:
            return [Check('input', label, 'mismatch', f'{shown}: SHA-256 differs from {entry.get("checksum_source")}', required,
                          'mismatch')]
        return [Check('input', label, 'verified', f'{where}; SHA-256 verified', required, 'verified')]
    return [Check('input', label, 'size-verified' if sized else 'present-unverifiable',
                  f'{where}; ' + ('size matches; ' if sized else '') +
                  f'SHA-256 recorded but NOT checked ({size / 1e9:.1f} GB; mode {checksums!r}; use --checksums all)',
                  required, 'not-checked')]


def run_preflight(study: str, paths: PathConfig | None = None, checksums: str = 'small', registry: Path | None = None,
                  manifests_dir: Path | None = None, environ=None) -> Report:
    rep = Report(study, checksum_mode=checksums)
    try:
        paths = paths or load_paths(environ=environ)
    except ConfigError as e:
        rep.add('configuration', 'path configuration', 'invalid', str(e))
        return rep
    rep.paths = paths.as_dict()
    for problem in paths.validate():
        rep.add('configuration', 'roots', 'invalid', problem)
    try:
        reg = load_registry(registry or _locate(paths.repo_root, REGISTRY_REL))
        mdir = manifests_dir or _locate(paths.repo_root, MANIFESTS_REL)
        manifests = load_manifests(mdir)
    except ConfigError as e:
        rep.add('configuration', 'registry', 'invalid', str(e))
        return rep
    sid = resolve_id(reg, study)
    if sid is None or sid not in reg['studies']:
        rep.add('configuration', 'study', 'invalid', f'unknown study {study!r}; known: {", ".join(sorted(reg["studies"]))}')
        return rep
    if sid != study:
        rep.study = f'{sid} (alias {study})'
    spec = reg['studies'][sid]
    rep.title = spec.get('title', '')
    used = {i['dataset'] for i in spec.get('inputs', []) if 'dataset' in i}
    for ds in sorted(used):
        if ds in manifests:
            errs = validate_manifest(manifests[ds])
            rep.add('configuration', f'manifest {ds}', 'invalid' if errs else 'ok', '; '.join(errs[:3]))
    sw = spec.get('software', {}) or {}
    for req in sw.get('python', []):
        st, det = check_python(req)
        rep.add('software', f'python {req}', st, det)
    for tool in sw.get('cli', []):
        found = shutil.which(tool)
        rep.add('software', f'command {tool}', 'ok' if found else 'missing', found or f'{tool!r} not on PATH')
    r_pkgs = sw.get('r', [])
    if r_pkgs or sw.get('rscript'):
        rs = shutil.which('Rscript')
        rep.add('software', 'command Rscript', 'ok' if rs else 'missing', rs or 'Rscript not on PATH')
        for pkg in r_pkgs if rs else []:
            ok = subprocess.run([rs, '-e', f'quit(status=!requireNamespace("{pkg}", quietly=TRUE))'], capture_output=True).returncode == 0
            rep.add('software', f'R package {pkg}', 'ok' if ok else 'missing', '' if ok else 'not installed')
    for inp in spec.get('inputs', []):
        rep.checks.extend(check_input(inp, paths, manifests, checksums))
    lock = spec.get('lock')
    if lock:
        lp = paths.repo_root / lock
        rep.add('lock', lock, 'present-unverified' if lp.exists() else 'missing',
                'lock file present; NOT verified here (run tools/check_locks.py)' if lp.exists()
                else 'lock file absent in this checkout (frozen study outputs live in the research checkout)')
    for link in spec.get('symlinks', []):
        lp = paths.repo_root / link
        if os.path.islink(lp) and not lp.exists():
            rep.add('repository', f'symlink {link}', 'broken-symlink', f'-> {os.readlink(lp)}')
        elif not os.path.lexists(lp):
            rep.add('repository', f'symlink {link}', 'missing', 'link absent')
        else:
            rep.add('repository', f'symlink {link}', 'ok', f'-> {os.readlink(lp)}' if os.path.islink(lp) else 'present')
    if spec.get('working_directory') == 'repo_root':
        rep.add('repository', 'working directory', 'warning',
                f'this code reads paths relative to the working directory; run it from {paths.repo_root}', required=False)
    return rep


def list_studies(paths: PathConfig | None = None, registry: Path | None = None) -> dict:
    paths = paths or load_paths()
    reg = load_registry(registry or _locate(paths.repo_root, REGISTRY_REL))
    return {k: dict(title=v.get('title', ''), status=v.get('research_status') or v.get('kind', ''),
                    curated_inputs='inputs' in v) for k, v in reg['studies'].items()}


def report_json(rep: Report) -> str:
    return json.dumps(rep.as_dict(), indent=1)
