"""Reference Asset catalog: loading, validation, path resolution, integrity checks, and verified fetching (I/O only).

Shared genomic annotations live in ``config/references/assets.yaml`` (schema ``itoa-reference-assets/1``).
Every Reference Asset declares a canonical identifier, ``kind``, ``format``, mandatory ``genome_build``, relative
location under a configured root (``itoa.paths``), and SHA-256 provenance (or explicit ``checksum_status``).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from .manifests import ID_RE, SHA_RE, _relative_ok
from .paths import ConfigError, PathConfig, load_paths
from .provenance import sha256_file
from .registry import RegistryError, load_yaml_unique

SCHEMA_ID = 'itoa-reference-assets/1'
CATALOG_REL = Path('config/references/assets.yaml')
SMALL = 64 * 1024 * 1024

ASSET_KINDS = {'probe_manifest', 'probe_mask', 'chromatin_segmentation', 'lineage_panel', 'clock_panel', 'cpg_islands'}
ASSET_FORMATS = {
    'illumina_csv', 'zhou_manifest_tsv', 'zhou_mask_tsv', 'chromhmm_bed15',
    'biolearn_clock_csv', 'ucsc_cpg_islands_tsv', 'bed', 'tsv', 'csv',
}
ASSET_ROOTS = {'data', 'external', 'repo'}
REQUIRED_ASSET_KEYS = ('kind', 'format', 'genome_build', 'root', 'path', 'description')
ALLOWED_ASSET_KEYS = set(REQUIRED_ASSET_KEYS) | {
    'platform', 'epigenome', 'cell_type', 'position_base', 'optional',
    'source_url', 'bytes', 'sha256', 'checksum_source', 'checksum_status', 'notes',
}
BUILD_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


class ReferenceAssetError(ConfigError):
    """An unreadable, invalid, missing, or checksum-mismatched Reference Asset catalog or entry."""


def catalog_path(paths: PathConfig | None = None, path: str | os.PathLike | None = None) -> Path:
    if path is not None:
        return Path(path)
    p = paths or load_paths()
    candidate = p.repo_root / CATALOG_REL
    if candidate.exists():
        return candidate
    pkg = Path(__file__).resolve().parents[2] / CATALOG_REL
    if pkg.exists():
        return pkg
    raise ReferenceAssetError(f'Reference Asset catalog not found at {candidate}')


def load_reference_catalog(path: str | os.PathLike | None = None, *, paths: PathConfig | None = None) -> dict:
    p = catalog_path(paths=paths, path=path)
    try:
        data = load_yaml_unique(p)
    except RegistryError as e:
        raise ReferenceAssetError(str(e)) from e
    if not isinstance(data, dict):
        raise ReferenceAssetError(f'{p}: Reference Asset catalog must be a mapping')
    errs = validate_reference_catalog(data)
    if errs:
        raise ReferenceAssetError(f'{p}: invalid Reference Asset catalog: ' + '; '.join(errs[:5]))
    return data


def validate_reference_catalog(catalog: dict) -> list[str]:
    """Return a list of schema/integrity problems; empty list means valid."""
    errs: list[str] = []
    if not isinstance(catalog, dict):
        return ['catalog must be a mapping']
    if catalog.get('schema') != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}')
    extra_top = set(catalog) - {'schema', 'assets', 'compartment_presets'}
    if extra_top:
        errs.append(f'unknown top-level key(s): {sorted(extra_top)}')
    presets = catalog.get('compartment_presets', {})
    if not isinstance(presets, dict):
        errs.append('compartment_presets must be a mapping')
    else:
        for pname, spec in presets.items():
            if not isinstance(pname, str) or not ID_RE.match(pname):
                errs.append(f'compartment_presets: invalid preset id {pname!r}')
                continue
            if not isinstance(spec, dict) or not isinstance(spec.get('regions'), dict) or not spec['regions']:
                errs.append(f'compartment_presets.{pname}: requires a non-empty regions mapping')
                continue
            seen_states = set()
            for rname, states in spec['regions'].items():
                if not isinstance(states, list) or not states:
                    errs.append(f'compartment_presets.{pname}.regions.{rname}: must be a non-empty list of states')
                    continue
                for s in states:
                    key = str(s)
                    if key in seen_states:
                        errs.append(f'compartment_presets.{pname}: state {key!r} assigned to multiple compartments')
                    seen_states.add(key)
    assets = catalog.get('assets')
    if not isinstance(assets, dict) or not assets:
        errs.append('assets must be a non-empty mapping')
        return errs
    for aid, entry in assets.items():
        where = f'assets.{aid}'
        if not isinstance(aid, str) or not ID_RE.match(aid):
            errs.append(f'{where}: invalid asset id')
            continue
        if not isinstance(entry, dict):
            errs.append(f'{where}: must be a mapping')
            continue
        for k in REQUIRED_ASSET_KEYS:
            if k not in entry or entry[k] is None or (isinstance(entry[k], str) and not entry[k].strip()):
                errs.append(f'{where}: missing required field {k!r}')
        extra = set(entry) - ALLOWED_ASSET_KEYS
        if extra:
            errs.append(f'{where}: unknown field(s) {sorted(extra)}')
        if entry.get('kind') not in ASSET_KINDS:
            errs.append(f'{where}.kind must be one of {sorted(ASSET_KINDS)}')
        if entry.get('format') not in ASSET_FORMATS:
            errs.append(f'{where}.format must be one of {sorted(ASSET_FORMATS)}')
        build = entry.get('genome_build')
        if not isinstance(build, str) or not BUILD_RE.match(build):
            errs.append(f'{where}.genome_build must be an explicit build string (for example "hg19" or "hg38")')
        if entry.get('root') not in ASSET_ROOTS:
            errs.append(f'{where}.root must be one of {sorted(ASSET_ROOTS)}')
        if not _relative_ok(entry.get('path', '')):
            errs.append(f'{where}.path must be relative (no "/", "~", or "..")')
        if 'position_base' in entry and entry['position_base'] not in (0, 1):
            errs.append(f'{where}.position_base must be 0 or 1')
        if entry.get('kind') == 'probe_manifest' and entry.get('position_base') not in (0, 1):
            errs.append(f'{where}: probe_manifest requires position_base (0 or 1)')
        if 'optional' in entry and not isinstance(entry['optional'], bool):
            errs.append(f'{where}.optional must be boolean')
        b = entry.get('bytes')
        if b is not None and not (isinstance(b, int) and not isinstance(b, bool) and b >= 0):
            errs.append(f'{where}.bytes must be a non-negative integer or null')
        sha = entry.get('sha256')
        if sha is not None and not (isinstance(sha, str) and SHA_RE.match(sha)):
            errs.append(f'{where}.sha256 must be 64 lowercase hex characters or null')
        if sha is None and not entry.get('checksum_status'):
            errs.append(f'{where}: sha256 is null so checksum_status must say why')
        if sha is not None and not entry.get('checksum_source'):
            errs.append(f'{where}: sha256 given without checksum_source')
    return errs


def get_asset(catalog: dict, asset_id: str) -> dict:
    assets = catalog.get('assets', {})
    if asset_id not in assets:
        raise ReferenceAssetError(f'Unknown Reference Asset {asset_id!r}; known: {", ".join(sorted(assets))}')
    out = dict(assets[asset_id])
    out['id'] = asset_id
    return out


def resolve_asset(catalog: dict, asset_id: str, paths: PathConfig) -> tuple[dict, Path]:
    """Return (asset_entry_with_id, absolute Path) resolved via itoa.paths."""
    entry = get_asset(catalog, asset_id)
    return entry, paths.resolve(entry['root'], entry['path'])


def get_compartment_preset(catalog: dict, preset_name: str) -> dict[str, list]:
    presets = catalog.get('compartment_presets', {})
    if preset_name not in presets:
        raise ReferenceAssetError(f'Unknown compartment preset {preset_name!r}; known: {", ".join(sorted(presets))}')
    return {str(k): list(v) for k, v in presets[preset_name]['regions'].items()}


def check_asset(catalog: dict, asset_id: str, paths: PathConfig, *, checksums: str = 'all') -> dict:
    """Inspect one Reference Asset on disk; never modifies files."""
    entry, path = resolve_asset(catalog, asset_id, paths)
    optional = bool(entry.get('optional', False))
    rec = dict(
        id=asset_id,
        kind=entry['kind'],
        format=entry['format'],
        genome_build=entry['genome_build'],
        optional=optional,
        path=str(path),
        relative_path=f"{entry['root']}/{entry['path']}",
        expected_bytes=entry.get('bytes'),
        expected_sha256=entry.get('sha256'),
        status='missing',
        detail='',
    )
    if not path.exists():
        rec['status'] = 'optional-missing' if optional else 'missing'
        rec['detail'] = f'not present at {path}'
        return rec
    if not path.is_file():
        rec['status'] = 'invalid'
        rec['detail'] = f'expected file at {path}, found non-file'
        return rec
    size = path.stat().st_size
    rec['actual_bytes'] = size
    if entry.get('bytes') is not None and size != entry['bytes']:
        rec['status'] = 'mismatch'
        rec['detail'] = f'size {size} != catalog bytes {entry["bytes"]}'
        return rec
    sha = entry.get('sha256')
    if not sha:
        rec['status'] = 'size-verified' if entry.get('bytes') is not None else 'present-unverifiable'
        rec['detail'] = f'no SHA-256 recorded ({entry.get("checksum_status", "unrecorded")})'
        return rec
    if checksums == 'all' or (checksums == 'small' and size <= SMALL):
        actual = sha256_file(path)
        rec['actual_sha256'] = actual
        if actual != sha:
            rec['status'] = 'mismatch'
            rec['detail'] = f'SHA-256 {actual[:12]}... != expected {sha[:12]}...'
            return rec
        rec['status'] = 'verified'
        rec['detail'] = 'SHA-256 verified'
        return rec
    rec['status'] = 'size-verified' if entry.get('bytes') is not None else 'present-unverifiable'
    rec['detail'] = f'SHA-256 not checked in mode {checksums!r}'
    return rec


def check_assets(
    catalog: dict,
    paths: PathConfig,
    *,
    asset_ids: list[str] | None = None,
    checksums: str = 'all',
    include_optional: bool = False,
) -> list[dict]:
    ids = list(asset_ids) if asset_ids else [
        aid for aid, entry in catalog['assets'].items()
        if include_optional or not entry.get('optional', False)
    ]
    return [check_asset(catalog, aid, paths, checksums=checksums) for aid in ids]


def fetch_asset(
    catalog: dict,
    asset_id: str,
    paths: PathConfig,
    *,
    timeout: int = 120,
) -> dict:
    """Download one missing Reference Asset safely (temp file -> verify -> atomic rename). Never overwrites."""
    entry, target = resolve_asset(catalog, asset_id, paths)
    if target.exists():
        chk = check_asset(catalog, asset_id, paths, checksums='all')
        if chk['status'] == 'mismatch':
            raise ReferenceAssetError(
                f'{asset_id}: existing file at {target} failed integrity check ({chk["detail"]}); refusing to overwrite'
            )
        chk['action'] = 'skipped-existing'
        return chk
    url = entry.get('source_url')
    if not url:
        raise ReferenceAssetError(f'{asset_id}: no source_url recorded in Reference Asset catalog')
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    if part.exists():
        part.unlink()
    try:
        if url.startswith(('http://', 'https://')) and shutil.which('curl'):
            proc = subprocess.run(
                ['curl', '-fsSL', '--max-time', str(timeout), '-o', str(part), url],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout or f'exit code {proc.returncode}').strip()
                raise ReferenceAssetError(f'{asset_id}: download failed from {url}: {msg}')
        else:
            req = urllib.request.Request(url, headers={'User-Agent': 'itoa-reference-fetch/0.1'})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, 'wb') as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        size = part.stat().st_size
        actual_sha = sha256_file(part)
        if entry.get('bytes') is not None and size != entry['bytes']:
            raise ReferenceAssetError(f'{asset_id}: downloaded {size} bytes != expected {entry["bytes"]}')
        if entry.get('sha256') is not None and actual_sha != entry['sha256']:
            raise ReferenceAssetError(
                f'{asset_id}: downloaded SHA-256 {actual_sha} != expected {entry["sha256"]}'
            )
        os.replace(part, target)
    except urllib.error.URLError as e:
        if part.exists():
            part.unlink()
        raise ReferenceAssetError(f'{asset_id}: download failed from {url}: {e}') from e
    except Exception:
        if part.exists():
            part.unlink()
        raise
    return dict(
        id=asset_id,
        action='downloaded',
        status='verified' if entry.get('sha256') else 'downloaded-unpinned',
        path=str(target),
        relative_path=f"{entry['root']}/{entry['path']}",
        actual_bytes=size,
        actual_sha256=actual_sha,
        source_url=url,
    )


def fetch_assets(
    catalog: dict,
    paths: PathConfig,
    *,
    asset_ids: list[str] | None = None,
    include_optional: bool = False,
    timeout: int = 120,
) -> list[dict]:
    ids = list(asset_ids) if asset_ids else [
        aid for aid, entry in catalog['assets'].items()
        if include_optional or not entry.get('optional', False)
    ]
    return [fetch_asset(catalog, aid, paths, timeout=timeout) for aid in ids]
