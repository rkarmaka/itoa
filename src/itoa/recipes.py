"""Declarative Dataset Recipe schema, validation, metadata resolution, and streaming loader (I/O only).

A Dataset Recipe (``config/recipes/<ID>.yaml``, schema ``itoa-dataset-recipe/1``) declares how a dataset's
files, GEO/tabular sample metadata, and shared Reference Assets are parsed, joined, annotated, and validated
into an analysis-ready ``Dataset``. It contains zero statistical or biological-modeling parameters (ADR-0002),
zero embedded Python / ``eval``, and enforces explicit policies for missing time, duplicate Biological
Replicates, within-donor metadata contradictions, and Draft-vs-Verified human sign-off.
"""
from __future__ import annotations

import csv
import gzip
import importlib
import importlib.util
import io
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import Dataset
from .io.annotations import (
    attach_probe_mask,
    chromhmm_bed,
    load_probe_manifest,
    map_chromatin_compartments,
    zhou_mask,
)
from .io.idat import read_epic_manifest_stream, read_idat_bytes
from .manifests import file_entry, load_manifest, resolve_file
from .paths import ConfigError, PathConfig, load_paths
from .preprocessing.epic import (
    beta as epic_beta,
    detection_p as epic_detection_p,
    negative_control_stats as epic_negative_control_stats,
    predicted_sex as epic_predicted_sex,
    probe_signals as epic_probe_signals,
    sex_statistic as epic_sex_statistic,
)
from .provenance import portable_path
from .references import (
    ReferenceAssetError,
    get_compartment_preset,
    load_reference_catalog,
    resolve_asset,
)
from .registry import RegistryError, load_yaml_unique

SCHEMA_ID = 'itoa-dataset-recipe/1'
RECIPES_REL = Path('config/recipes')
MANIFESTS_REL = Path('config/manifests')

REVIEW_STATUSES = {'draft', 'verified'}
METADATA_FORMATS = {'geo_series_matrix', 'tabular_csv', 'tabular_tsv'}
MATRIX_FORMATS = {'tabular', 'geo_series_matrix_table', 'idat_tar'}
TIME_TYPES = {'numeric', 'categorical'}
DUPLICATE_POLICIES = {'error', 'aggregate_mean', 'keep_raw'}
SCALES = {'beta', 'm'}
STORAGE_DTYPES = {'float64', 'float32'}
MISSINGNESS_POLICIES = {'complete_case', 'allow_missing'}
CHROMATIN_MATCHES = {'exact', 'subtype', 'tissue_proxy', 'none'}
DERIVED_OPS = {'regex_extract', 'template', 'map'}
ASSERTION_KINDS = {'prefix_matches_map', 'values_in'}
NULL_TOKENS = ('', 'NA', 'NaN', 'nan', 'NULL', 'null', 'None')

ALLOWED_TOP_KEYS = {
    'schema', 'dataset', 'review', 'unresolved', 'adapter', 'metadata', 'matrix',
    'annotations', 'default_population', 'populations', 'excluded_populations', 'notes',
}


class RecipeError(ConfigError):
    """An unreadable, invalid, unverified, or inconsistent Dataset Recipe."""


def _open_text(path: Path):
    return gzip.open(path, 'rt', encoding='utf-8-sig', newline='') if str(path).lower().endswith('.gz') else open(path, 'rt', encoding='utf-8-sig', newline='')


def recipe_path(dataset_or_path: str | Path, *, paths: PathConfig | None = None) -> Path:
    p = Path(dataset_or_path)
    if p.suffix in ('.yaml', '.yml') or p.exists():
        return p.resolve()
    cfg = paths or load_paths()
    candidate = cfg.repo_root / RECIPES_REL / f'{dataset_or_path}.yaml'
    if candidate.exists():
        return candidate
    pkg = Path(__file__).resolve().parents[2] / RECIPES_REL / f'{dataset_or_path}.yaml'
    if pkg.exists():
        return pkg
    raise RecipeError(f'Dataset Recipe not found for {dataset_or_path!r} (checked {candidate})')


def manifest_for_dataset(dataset_id: str, *, paths: PathConfig) -> dict:
    for base in (paths.repo_root, Path(__file__).resolve().parents[2]):
        candidate = base / MANIFESTS_REL / f'{dataset_id}.yaml'
        if candidate.exists():
            return load_manifest(candidate)
    raise RecipeError(f'Dataset Manifest not found for {dataset_id!r} under {MANIFESTS_REL}')


def load_recipe(dataset_or_path: str | Path, *, paths: PathConfig | None = None) -> tuple[dict, Path]:
    path = recipe_path(dataset_or_path, paths=paths)
    try:
        data = load_yaml_unique(path)
    except RegistryError as e:
        raise RecipeError(str(e)) from e
    if not isinstance(data, dict):
        raise RecipeError(f'{path}: Dataset Recipe must be a mapping')
    return data, path


def validate_recipe(
    recipe: dict,
    *,
    manifest: dict | None = None,
    catalog: dict | None = None,
) -> list[str]:
    """Validate Dataset Recipe structure, declarative primitives, and optional manifest/catalog references."""
    errs: list[str] = []
    if not isinstance(recipe, dict):
        return ['recipe must be a mapping']
    if recipe.get('schema') != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}')
    extra = set(recipe) - ALLOWED_TOP_KEYS
    if extra:
        errs.append(f'unknown top-level key(s): {sorted(extra)}')
    ds = recipe.get('dataset')
    if not isinstance(ds, str) or not ds.strip():
        errs.append('dataset must be a non-empty dataset identifier')
    elif manifest is not None and manifest.get('id') != ds:
        errs.append(f'recipe dataset {ds!r} does not match manifest id {manifest.get("id")!r}')

    # Review block & unresolved list
    review = recipe.get('review')
    if not isinstance(review, dict) or review.get('status') not in REVIEW_STATUSES:
        errs.append(f'review.status must be one of {sorted(REVIEW_STATUSES)}')
    elif review['status'] == 'verified':
        for req in ('reviewed_by', 'reviewed_at', 'notes'):
            if not review.get(req):
                errs.append(f'review.{req} is required when review.status is "verified"')
    unresolved = recipe.get('unresolved')
    if not isinstance(unresolved, list):
        errs.append('unresolved must be a list (empty when all semantic choices are confirmed)')
    else:
        for i, item in enumerate(unresolved):
            if not isinstance(item, dict) or not {'field', 'reason'} <= set(item):
                errs.append(f'unresolved[{i}] must be a mapping with field and reason')
        if isinstance(review, dict) and review.get('status') == 'verified' and unresolved:
            errs.append('review.status cannot be "verified" while unresolved items remain')

    # Escape-hatch adapter recipe
    if recipe.get('adapter'):
        if not isinstance(recipe['adapter'], str) or ':' not in recipe['adapter']:
            errs.append('adapter must be formatted as "module:function" or "file.py:function"')
        return errs

    # Declarative metadata block
    meta = recipe.get('metadata')
    if not isinstance(meta, dict):
        errs.append('metadata must be a mapping')
    else:
        src = meta.get('source')
        if isinstance(src, str) and src.strip():
            src_list = [src]
        elif isinstance(src, list) and src and all(isinstance(s, str) and s.strip() for s in src):
            src_list = src
        else:
            src_list = []
            errs.append('metadata.source (manifest file id or non-empty list of ids) is required')
        if manifest is not None:
            for sid in src_list:
                try:
                    file_entry(manifest, sid)
                except KeyError:
                    errs.append(f'metadata.source {sid!r} not found in manifest {ds}')
        if meta.get('format', 'geo_series_matrix') not in METADATA_FORMATS:
            errs.append(f'metadata.format must be one of {sorted(METADATA_FORMATS)}')
        skey = meta.get('sample_key')
        if not isinstance(skey, dict) or not any(k in skey for k in ('column', 'template', 'regex')):
            errs.append('metadata.sample_key must declare column, template, or regex')
        time_cfg = meta.get('time')
        if not isinstance(time_cfg, dict) or not time_cfg.get('column'):
            errs.append('metadata.time.column is required')
        elif time_cfg.get('type', 'numeric') not in TIME_TYPES:
            errs.append(f'metadata.time.type must be one of {sorted(TIME_TYPES)}')
        rep_cfg = meta.get('replicate')
        if not isinstance(rep_cfg, dict) or not rep_cfg.get('column'):
            errs.append('metadata.replicate.column is required')
        else:
            if rep_cfg.get('duplicate_policy', 'error') not in DUPLICATE_POLICIES:
                errs.append(f'metadata.replicate.duplicate_policy must be one of {sorted(DUPLICATE_POLICIES)}')
            for i, ex in enumerate(rep_cfg.get('exclude_ids') or []):
                if not isinstance(ex, dict) or not ex.get('id') or not ex.get('reason'):
                    errs.append(f'metadata.replicate.exclude_ids[{i}] requires id and reason')
            for i, ex in enumerate(rep_cfg.get('exclude_sample_keys') or []):
                if not isinstance(ex, dict) or not ex.get('key') or not ex.get('reason'):
                    errs.append(f'metadata.replicate.exclude_sample_keys[{i}] requires key and reason')
        for fname, rule in (meta.get('derived_fields') or {}).items():
            if not isinstance(rule, dict) or rule.get('op') not in DERIVED_OPS:
                errs.append(f'metadata.derived_fields.{fname}: op must be one of {sorted(DERIVED_OPS)}')
        for i, assertion in enumerate(meta.get('assertions') or []):
            if not isinstance(assertion, dict) or assertion.get('kind') not in ASSERTION_KINDS:
                errs.append(f'metadata.assertions[{i}]: kind must be one of {sorted(ASSERTION_KINDS)}')

    # Matrix defaults
    mat = recipe.get('matrix')
    if not isinstance(mat, dict):
        errs.append('matrix must be a mapping')
    else:
        if mat.get('format', 'tabular') not in MATRIX_FORMATS:
            errs.append(f'matrix.format must be one of {sorted(MATRIX_FORMATS)}')
        if mat.get('scale') not in SCALES:
            errs.append(f'matrix.scale must be one of {sorted(SCALES)}')
        if mat.get('storage_dtype', 'float64') not in STORAGE_DTYPES:
            errs.append(f'matrix.storage_dtype must be one of {sorted(STORAGE_DTYPES)}')
        if mat.get('missingness', 'complete_case') not in MISSINGNESS_POLICIES:
            errs.append(f'matrix.missingness must be one of {sorted(MISSINGNESS_POLICIES)}')
        det_t = mat.get('detection_threshold')
        if det_t is not None and not (isinstance(det_t, (int, float)) and 0 <= float(det_t) <= 1):
            errs.append('matrix.detection_threshold must be in [0, 1] or null')
        if mat.get('allow_unmatched_matrix_columns') and not mat.get('unmatched_matrix_columns_reason'):
            errs.append('matrix.unmatched_matrix_columns_reason is required when allow_unmatched_matrix_columns is true')
        if manifest is not None and mat.get('file'):
            try:
                file_entry(manifest, mat['file'])
            except KeyError:
                errs.append(f'matrix.file {mat["file"]!r} not found in manifest {ds}')
        bcache = mat.get('beta_cache')
        if bcache is not None:
            if not isinstance(bcache, dict) or not {'beta', 'probe_ids', 'samples'} <= set(bcache):
                errs.append('matrix.beta_cache requires beta, probe_ids, and samples manifest file ids')
            elif manifest is not None:
                for ck in ('beta', 'probe_ids', 'samples', 'det_fail', 'det_max'):
                    if bcache.get(ck):
                        try:
                            file_entry(manifest, bcache[ck])
                        except KeyError:
                            errs.append(f'matrix.beta_cache.{ck} {bcache[ck]!r} not found in manifest {ds}')

    # Annotations
    ann = recipe.get('annotations')
    if not isinstance(ann, dict) or not ann.get('probe_manifest'):
        errs.append('annotations.probe_manifest (Reference Asset ID) is required')
    else:
        pm_id = ann['probe_manifest']
        if catalog is not None:
            if pm_id not in catalog['assets']:
                errs.append(f'annotations.probe_manifest {pm_id!r} not in Reference Asset catalog')
            else:
                pm_asset = catalog['assets'][pm_id]
                if pm_asset['kind'] != 'probe_manifest':
                    errs.append(f'annotations.probe_manifest {pm_id!r} has kind {pm_asset["kind"]!r}')
            mask_id = ann.get('probe_mask')
            if mask_id:
                if mask_id not in catalog['assets']:
                    errs.append(f'annotations.probe_mask {mask_id!r} not in Reference Asset catalog')
                elif catalog['assets'][mask_id]['kind'] != 'probe_mask':
                    errs.append(f'annotations.probe_mask {mask_id!r} has kind {catalog["assets"][mask_id]["kind"]!r}')
            preset = ann.get('compartment_preset')
            if preset and preset not in catalog.get('compartment_presets', {}):
                errs.append(f'annotations.compartment_preset {preset!r} not found in Reference Asset catalog')
        if not ann.get('compartment_preset') and not ann.get('regions'):
            errs.append('annotations requires compartment_preset or explicit regions mapping')

    # Populations
    pops = recipe.get('populations')
    if not isinstance(pops, dict) or not pops:
        errs.append('populations must be a non-empty mapping')
    else:
        default_pop = recipe.get('default_population')
        if default_pop is not None and default_pop not in pops:
            errs.append(f'default_population {default_pop!r} not in populations')
        for pname, pspec in pops.items():
            if not isinstance(pspec, dict):
                errs.append(f'populations.{pname} must be a mapping')
                continue
            mfile = pspec.get('matrix_file') or (mat.get('file') if isinstance(mat, dict) else None)
            if not mfile:
                errs.append(f'populations.{pname}: requires matrix_file (or matrix.file default)')
            elif manifest is not None:
                try:
                    file_entry(manifest, mfile)
                except KeyError:
                    errs.append(f'populations.{pname}.matrix_file {mfile!r} not found in manifest {ds}')
            eff_pm_id = pspec.get('probe_manifest') or (ann.get('probe_manifest') if isinstance(ann, dict) else None)
            if pspec.get('probe_manifest') and catalog is not None:
                if eff_pm_id not in catalog['assets']:
                    errs.append(f'populations.{pname}.probe_manifest {eff_pm_id!r} not in Reference Asset catalog')
                elif catalog['assets'][eff_pm_id]['kind'] != 'probe_manifest':
                    errs.append(f'populations.{pname}.probe_manifest {eff_pm_id!r} has kind {catalog["assets"][eff_pm_id]["kind"]!r}')
            if pspec.get('probe_mask') and catalog is not None:
                pmk = pspec['probe_mask']
                if pmk not in catalog['assets']:
                    errs.append(f'populations.{pname}.probe_mask {pmk!r} not in Reference Asset catalog')
                elif catalog['assets'][pmk]['kind'] != 'probe_mask':
                    errs.append(f'populations.{pname}.probe_mask {pmk!r} has kind {catalog["assets"][pmk]["kind"]!r}')
            chrom_id = pspec.get('chromatin')
            if not chrom_id:
                errs.append(f'populations.{pname}.chromatin (Reference Asset ID) is required')
            elif catalog is not None:
                if chrom_id not in catalog['assets']:
                    errs.append(f'populations.{pname}.chromatin {chrom_id!r} not in Reference Asset catalog')
                else:
                    ch_asset = catalog['assets'][chrom_id]
                    if ch_asset['kind'] != 'chromatin_segmentation':
                        errs.append(f'populations.{pname}.chromatin {chrom_id!r} has kind {ch_asset["kind"]!r}')
                    if eff_pm_id and eff_pm_id in catalog['assets']:
                        pm_b = catalog['assets'][eff_pm_id]['genome_build']
                        if ch_asset['genome_build'] != pm_b:
                            errs.append(
                                f'populations.{pname}: genome build mismatch between probe_manifest '
                                f'{eff_pm_id} ({pm_b}) and chromatin {chrom_id} ({ch_asset["genome_build"]})'
                            )
            cmatch = pspec.get('chromatin_match', 'exact')
            if cmatch not in CHROMATIN_MATCHES:
                errs.append(f'populations.{pname}.chromatin_match must be one of {sorted(CHROMATIN_MATCHES)}')
            if pspec.get('duplicate_policy') and pspec['duplicate_policy'] not in DUPLICATE_POLICIES:
                errs.append(f'populations.{pname}.duplicate_policy must be one of {sorted(DUPLICATE_POLICIES)}')

    excl = recipe.get('excluded_populations') or {}
    if not isinstance(excl, dict):
        errs.append('excluded_populations must be a mapping')
    else:
        for ename, espec in excl.items():
            if not isinstance(espec, dict) or not espec.get('reason'):
                errs.append(f'excluded_populations.{ename} requires a reason')
    return errs


# --------------------------------------------------------------------------- metadata parsing & transforms

def parse_geo_series_matrix(path: str | Path) -> pd.DataFrame:
    """Read GEO series_matrix.txt(.gz) sample header into a DataFrame (one row per GSM).

    Preserves exact characteristic key names (plus lower-case fallback access during lookup),
    ``gsm``, ``title``, ``source_name``, ``platform_id``, ``description`` (and ``description_1..k``),
    and ``supplementary_file`` (and ``supplementary_file_1..k``) columns when present.
    """
    path = Path(path)
    scalars: dict[str, list[str]] = {}
    characteristics: list[list[str]] = []
    descriptions: list[list[str]] = []
    supplementary_files: list[list[str]] = []
    saw_boundary = False
    with _open_text(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = next(csv.reader([line], delimiter='\t'))
            if not fields:
                continue
            tag = fields[0]
            if tag == '!series_matrix_table_begin':
                saw_boundary = True
                break
            if tag == '!Sample_characteristics_ch1':
                characteristics.append(fields[1:])
            elif tag == '!Sample_description':
                descriptions.append(fields[1:])
            elif tag == '!Sample_supplementary_file':
                supplementary_files.append(fields[1:])
            elif tag in ('!Sample_geo_accession', '!Sample_title', '!Sample_source_name_ch1', '!Sample_platform_id'):
                scalars[tag] = fields[1:]
    if not saw_boundary and '!Sample_geo_accession' not in scalars:
        raise RecipeError(f'{path}: missing GEO !Sample_geo_accession / !series_matrix_table_begin boundary')
    gsms = scalars.get('!Sample_geo_accession')
    if not gsms:
        raise RecipeError(f'{path}: no !Sample_geo_accession entries found')
    n = len(gsms)
    if len(set(gsms)) != n:
        raise RecipeError(f'{path}: duplicate GSM accessions in series matrix')
    titles = scalars.get('!Sample_title', [''] * n)
    sources = scalars.get('!Sample_source_name_ch1', [''] * n)
    platforms = scalars.get('!Sample_platform_id', [''] * n)
    for label, arr in [('!Sample_title', titles), ('!Sample_source_name_ch1', sources),
                       ('!Sample_platform_id', platforms), *[(f'char[{i}]', c) for i, c in enumerate(characteristics)]]:
        if len(arr) != n:
            raise RecipeError(f'{path}: metadata row {label} length {len(arr)} != {n} samples')
    records = []
    for i, gsm in enumerate(gsms):
        rec: dict[str, Any] = {
            'gsm': gsm,
            'title': titles[i],
            'source_name': sources[i],
            'platform_id': platforms[i],
        }
        for j, drow in enumerate(descriptions):
            if i < len(drow):
                rec[f'description_{j + 1}'] = drow[i]
                if j == 0:
                    rec['description'] = drow[i]
        for j, srow in enumerate(supplementary_files):
            if i < len(srow):
                rec[f'supplementary_file_{j + 1}'] = srow[i]
                if j == 0:
                    rec['supplementary_file'] = srow[i]
        for crow in characteristics:
            cell = crow[i]
            if ':' in cell:
                k, v = cell.split(':', 1)
                key = k.strip()
                val = v.strip()
                if key in rec and rec[key] != val:
                    # Preserve repeated keys with suffix rather than silently overwriting
                    suffix = 2
                    while f'{key}_{suffix}' in rec:
                        suffix += 1
                    rec[f'{key}_{suffix}'] = val
                else:
                    rec[key] = val
        records.append(rec)
    return pd.DataFrame(records)


def _lookup_col(df: pd.DataFrame, name: str) -> str:
    if name in df.columns:
        return name
    lower = {c.casefold(): c for c in df.columns}
    if name.casefold() in lower:
        return lower[name.casefold()]
    raise RecipeError(f'Metadata column {name!r} not found; available: {list(df.columns)}')


def _apply_derived_fields(df: pd.DataFrame, derived: dict[str, dict]) -> pd.DataFrame:
    out = df.copy()
    for target, rule in (derived or {}).items():
        op = rule['op']
        if op == 'regex_extract':
            src = _lookup_col(out, rule['from'])
            out[target] = out[src].astype(str).str.extract(rule['pattern'], expand=False)
        elif op == 'template':
            tpl = rule['template']
            fields = re.findall(r'\{([^}]+)\}', tpl)
            resolved = {f: _lookup_col(out, f) for f in fields}
            cols_needed = list(set(resolved.values()))
            sub = out[cols_needed].to_dict('records')
            out[target] = [
                tpl.format(**{f: ('' if pd.isna(r[resolved[f]]) else str(r[resolved[f]])) for f in fields})
                for r in sub
            ]
        elif op == 'map':
            src = _lookup_col(out, rule['from'])
            mapping = {str(k): v for k, v in rule['mapping'].items()}
            raw = out[src].astype(str)
            unmapped = sorted(set(raw) - set(mapping))
            if unmapped:
                raise RecipeError(f'derived_fields.{target}: unexpected value(s) {unmapped} in column {src!r}')
            out[target] = raw.map(mapping)
        else:
            raise RecipeError(f'Unsupported derived_fields op {op!r}')
    return out


def _run_metadata_assertions(df: pd.DataFrame, assertions: list[dict]) -> list[dict]:
    results = []
    for a in assertions or []:
        kind = a['kind']
        if kind == 'prefix_matches_map':
            col = _lookup_col(df, a['column'])
            kcol = _lookup_col(df, a['key_column'])
            mapping = {str(k): str(v) for k, v in a['mapping'].items()}
            mismatches = []
            for idx, (val, key) in enumerate(zip(df[col].astype(str), df[kcol].astype(str))):
                if key not in mapping:
                    mismatches.append(f'row {idx}: unexpected key {key!r}')
                elif not val.startswith(mapping[key]):
                    mismatches.append(f'row {idx}: {val!r} does not start with {mapping[key]!r} (key={key!r})')
            if mismatches:
                raise RecipeError(
                    f'Metadata assertion failed ({a.get("reason", kind)}): {len(mismatches)} mismatch(es), '
                    f'e.g. {mismatches[0]}'
                )
            results.append({'kind': kind, 'status': 'PASS', 'n_checked': len(df), 'reason': a.get('reason', '')})
        elif kind == 'values_in':
            col = _lookup_col(df, a['column'])
            allowed = {str(v) for v in a['allowed']}
            observed = set(df[col].dropna().astype(str))
            bad = sorted(observed - allowed)
            if bad:
                raise RecipeError(f'Metadata assertion failed ({a.get("reason", kind)}): unexpected {bad} in {col!r}')
            results.append({'kind': kind, 'status': 'PASS', 'n_checked': len(df), 'reason': a.get('reason', '')})
        else:
            raise RecipeError(f'Unknown metadata assertion kind {kind!r}')
    return results


def _compute_sample_key(df: pd.DataFrame, skey: dict) -> pd.Series:
    if 'column' in skey:
        col = _lookup_col(df, skey['column'])
        return df[col].astype(str)
    if 'template' in skey:
        tpl = skey['template']
        fields = re.findall(r'\{([^}]+)\}', tpl)
        resolved = {f: _lookup_col(df, f) for f in fields}
        cols_needed = list(set(resolved.values()))
        sub = df[cols_needed].to_dict('records')
        return pd.Series(
            [tpl.format(**{f: ('' if pd.isna(r[resolved[f]]) else str(r[resolved[f]])) for f in fields}) for r in sub],
            index=df.index,
            dtype=object,
        )
    if 'regex' in skey:
        rx = skey['regex']
        col = _lookup_col(df, rx['column'])
        return df[col].astype(str).str.extract(rx['pattern'], expand=False)
    raise RecipeError('metadata.sample_key must define column, template, or regex')


def _apply_filter(df: pd.DataFrame, flt: dict | None) -> pd.Series:
    if not flt:
        return pd.Series(True, index=df.index, dtype=bool)
    if 'all' in flt:
        mask = pd.Series(True, index=df.index, dtype=bool)
        for sub in flt['all']:
            mask &= _apply_filter(df, sub)
        return mask
    col = _lookup_col(df, flt['column'])
    if any(k in flt for k in ('ge', 'gt', 'le', 'lt')):
        num = pd.to_numeric(df[col], errors='coerce')
        mask = num.notna()
        if 'ge' in flt:
            mask &= num >= float(flt['ge'])
        if 'gt' in flt:
            mask &= num > float(flt['gt'])
        if 'le' in flt:
            mask &= num <= float(flt['le'])
        if 'lt' in flt:
            mask &= num < float(flt['lt'])
        return mask
    series = df[col].astype(str)
    if 'equals' in flt:
        return series.eq(str(flt['equals']))
    if 'in' in flt:
        return series.isin([str(v) for v in flt['in']])
    raise RecipeError(f'Unsupported population filter {flt!r}; expected equals, in, all, or numeric bounds (ge/gt/le/lt)')


def metadata_source_ids(recipe: dict) -> list[str]:
    """Return ordered list of manifest file IDs declared under metadata.source."""
    src = recipe['metadata']['source']
    return [src] if isinstance(src, str) else list(src)


def load_metadata_table(recipe: dict, manifest: dict, paths: PathConfig) -> pd.DataFrame:
    meta_cfg = recipe['metadata']
    fmt = meta_cfg.get('format', 'geo_series_matrix')
    frames: list[pd.DataFrame] = []
    for sid in metadata_source_ids(recipe):
        entry = file_entry(manifest, sid)
        mpath = resolve_file(manifest, entry, paths)
        if fmt == 'geo_series_matrix':
            part = parse_geo_series_matrix(mpath)
        elif fmt == 'tabular_csv':
            part = pd.read_csv(mpath, dtype=str)
        elif fmt == 'tabular_tsv':
            part = pd.read_csv(mpath, sep='\t', dtype=str)
        else:
            raise RecipeError(f'Unsupported metadata.format {fmt!r}')
        part['__metadata_source__'] = sid
        frames.append(part)
    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if len(frames) > 1 and 'gsm' in df.columns and df['gsm'].duplicated().any():
        dups = df.loc[df['gsm'].duplicated(keep=False), 'gsm'].unique().tolist()
        raise RecipeError(f'{recipe["dataset"]}: duplicate GSM(s) across metadata sources: {dups[:5]}')
    df = _apply_derived_fields(df, meta_cfg.get('derived_fields') or {})
    df['__sample_key__'] = _compute_sample_key(df, meta_cfg['sample_key'])
    return df


# --------------------------------------------------------------------------- matrix header & streaming reader

def _parse_delimiter(raw: str | None) -> str:
    if raw in (None, '\t', 'tab', '\\t'):
        return '\t'
    if raw in (',', 'comma'):
        return ','
    if raw in (' ', 'space', 'whitespace'):
        return ' '
    return str(raw)


def locate_matrix_table_start(path: Path, *, matrix_format: str = 'tabular') -> int:
    """Return 0-based line index of the matrix header row (0 for tabular; line after !series_matrix_table_begin for GEO)."""
    if matrix_format == 'tabular':
        return 0
    if matrix_format == 'geo_series_matrix_table':
        with _open_text(path) as handle:
            for idx, line in enumerate(handle):
                if line.startswith('!series_matrix_table_begin'):
                    return idx + 1
        raise RecipeError(f'{path}: missing !series_matrix_table_begin marker')
    raise RecipeError(f'Unsupported matrix.format {matrix_format!r}')


def read_matrix_header(
    path: Path,
    *,
    delimiter: str,
    quotechar: str = '"',
    matrix_format: str = 'tabular',
) -> list[str]:
    hdr_idx = locate_matrix_table_start(path, matrix_format=matrix_format)
    with _open_text(path) as handle:
        for _ in range(hdr_idx):
            handle.readline()
        line = handle.readline().rstrip('\r\n')
    if delimiter == ' ':
        # Handle quoted or unquoted space-delimited headers cleanly
        return next(csv.reader([line], delimiter=' ', quotechar=quotechar, skipinitialspace=True))
    return next(csv.reader([line], delimiter=delimiter, quotechar=quotechar))


def _match_matrix_columns(
    header: list[str],
    meta_pop: pd.DataFrame,
    *,
    probe_col_spec: int | str,
    value_suffix: str = '',
    detection_suffix: str = '',
    expected_absent_title_pattern: str | None = None,
) -> dict:
    """Match matrix header columns against population metadata keys.

    Returns exact matched ordering (in matrix column order), absent GEO samples, unexpected absent samples,
    unmatched matrix columns, and optional detection-P column mapping.
    """
    if isinstance(probe_col_spec, int):
        probe_idx = probe_col_spec
    else:
        if probe_col_spec not in header:
            raise RecipeError(f'probe_column {probe_col_spec!r} not found in matrix header {header[:10]}')
        probe_idx = header.index(probe_col_spec)
    col_counts = Counter(header)
    if col_counts[header[probe_idx]] > 1:
        raise RecipeError(f'Duplicate probe column name {header[probe_idx]!r} in matrix header')
    dup_headers = {h for h, cnt in col_counts.items() if cnt > 1}
    data_cols = [c for i, c in enumerate(header) if i != probe_idx]

    if value_suffix:
        value_cols = [c for c in data_cols if c.endswith(value_suffix)]
        det_cols = [c for c in data_cols if detection_suffix and c.endswith(detection_suffix)]
        col_to_key = {c: c[:-len(value_suffix)] for c in value_cols}
        det_by_key = {c[:-len(detection_suffix)]: c for c in det_cols} if detection_suffix else {}
    else:
        if detection_suffix:
            det_cols = [c for c in data_cols if c.endswith(detection_suffix)]
            value_cols = [c for c in data_cols if not c.endswith(detection_suffix)]
            det_by_key = {c[:-len(detection_suffix)]: c for c in det_cols}
        else:
            value_cols = data_cols
            det_by_key = {}
        col_to_key = {c: c for c in value_cols}

    if meta_pop['__sample_key__'].isna().any():
        raise RecipeError('Population metadata contains missing sample_key values')
    if meta_pop['__sample_key__'].duplicated().any():
        dups = meta_pop.loc[meta_pop['__sample_key__'].duplicated(keep=False), '__sample_key__'].unique().tolist()
        raise RecipeError(f'Duplicate sample_key values within population metadata: {dups[:5]}')

    key_to_meta_idx = dict(zip(meta_pop['__sample_key__'], meta_pop.index))
    dup_matched = sorted({c for c in value_cols if c in dup_headers and col_to_key[c] in key_to_meta_idx})
    if dup_matched:
        raise RecipeError(f'Duplicate matched sample column name(s) in matrix header: {dup_matched[:5]}')
    matched_cols: list[str] = []
    matched_keys: list[str] = []
    matched_meta_indices: list[Any] = []
    unmatched_cols: list[str] = []
    for col in value_cols:
        key = col_to_key[col]
        if key in key_to_meta_idx:
            matched_cols.append(col)
            matched_keys.append(key)
            matched_meta_indices.append(key_to_meta_idx[key])
        else:
            unmatched_cols.append(col)

    matched_key_set = set(matched_keys)
    absent_df = meta_pop[~meta_pop['__sample_key__'].isin(matched_key_set)]
    absent_records = [
        {'gsm': str(r.get('gsm', '')), 'sample_key': str(r['__sample_key__']), 'title': str(r.get('title', ''))}
        for r in absent_df.to_dict('records')
    ]
    unexpected_absent = []
    if expected_absent_title_pattern:
        rx = re.compile(expected_absent_title_pattern)
        unexpected_absent = [r for r in absent_records if not rx.search(r['title'])]
    else:
        unexpected_absent = list(absent_records)

    det_map = {}
    if detection_suffix:
        for col, key in zip(matched_cols, matched_keys):
            if key in det_by_key:
                if det_by_key[key] in dup_headers:
                    raise RecipeError(f'Duplicate matched detection-P column name {det_by_key[key]!r} in matrix header')
                det_map[col] = det_by_key[key]

    return dict(
        probe_idx=probe_idx,
        header=header,
        value_cols=value_cols,
        matched_cols=matched_cols,
        matched_keys=matched_keys,
        matched_meta_indices=matched_meta_indices,
        unmatched_cols=unmatched_cols,
        ignored_duplicate_columns=sorted(dup_headers),
        absent_geo_samples=absent_records,
        unexpected_absent_geo_samples=unexpected_absent,
        detection_columns=det_map,
    )


def _stream_tabular_matrix(
    path: Path,
    header: list[str],
    probe_idx: int,
    selected_cols: list[str],
    *,
    delimiter: str,
    quotechar: str = '"',
    scale: str,
    storage_dtype: str,
    detection_map: dict[str, str] | None = None,
    detection_threshold: float | None = None,
    valid_probe_index: pd.Index | None = None,
    missingness: str = 'complete_case',
    matrix_format: str = 'tabular',
) -> tuple[np.ndarray, list[str], dict]:
    """Stream selected columns from a text/gzipped matrix using pyarrow.csv (fallback: pandas chunks).

    Returns ``(beta_samples_x_probes, retained_probe_ids, scan_stats)``.
    Columns are always extracted strictly by name in ``selected_cols`` order.
    """
    dtype = np.float32 if storage_dtype == 'float32' else np.float64
    det_cols = [detection_map[c] for c in selected_cols] if (detection_threshold is not None and detection_map) else []
    if detection_threshold is not None and len(det_cols) != len(selected_cols):
        raise RecipeError('detection_threshold requested, but not every matched sample has a detection P column')

    # Safe unique column names so empty header "" at probe_idx or repeated unused GenomeStudio columns
    # (e.g. repeated "Detection Pval") never trip pyarrow; selected sample & detection columns must be unique.
    col_counts = Counter(header)
    for col in list(selected_cols) + list(det_cols):
        if col_counts[col] != 1:
            raise RecipeError(f'Selected matrix column {col!r} appears {col_counts[col]} times in header')
    seen_counts: dict[str, int] = {}
    safe_names: list[str] = []
    for i, h in enumerate(header):
        if i == probe_idx:
            safe_names.append('__probe_id__')
        else:
            c = seen_counts.get(h, 0)
            seen_counts[h] = c + 1
            safe_names.append(h if c == 0 else f'__dup_{i}__{h}')
    probe_col_name = '__probe_id__'
    include_cols = [probe_col_name] + list(selected_cols) + list(det_cols)

    stats = dict(
        matrix_probes=0,
        duplicate_probe_ids=0,
        non_cg_probes=0,
        out_of_bounds_values=0,
        inf_values=0,
        nan_values_raw=0,
        detection_masked_values=0,
        probes_with_missing=0,
        probes_unmapped_to_manifest=0,
        retained_probes=0,
        reader='pyarrow',
    )

    seen_probes: set[str] = set()
    kept_ids: list[str] = []
    blocks: list[np.ndarray] = []

    def process_chunk(names_arr: np.ndarray, val_mat: np.ndarray, det_mat: np.ndarray | None):
        nonlocal stats
        n_rows = len(names_arr)
        stats['matrix_probes'] += n_rows
        if len(set(names_arr)) != n_rows or seen_probes.intersection(names_arr):
            # Count exact duplicates before raising so audit can inspect cleanly
            dup_in_chunk = n_rows - len(set(names_arr)) + len(seen_probes.intersection(names_arr))
            stats['duplicate_probe_ids'] += dup_in_chunk
            raise RecipeError(f'Duplicate probe IDs detected in {path.name}')
        seen_probes.update(names_arr)

        is_cg = np.array([s.startswith('cg') for s in names_arr], dtype=bool)
        stats['non_cg_probes'] += int((~is_cg).sum())

        x = val_mat.astype(dtype, copy=False)
        n_inf = int(np.isinf(x).sum())
        stats['inf_values'] += n_inf
        finite = np.isfinite(x)
        stats['nan_values_raw'] += int(np.isnan(x).sum())
        if scale == 'm':
            if n_inf:
                raise RecipeError(f'Infinite M-values detected in {path.name}')
            if dtype == np.float32:
                x = expit(x * np.float32(np.log(2)))
            else:
                x = expit(x * np.float64(np.log(2)))
            x[~finite] = np.nan
        else:
            if n_inf:
                raise RecipeError(f'Infinite beta values detected in {path.name}')
            oob = finite & ((x < 0) | (x > 1))
            n_oob = int(oob.sum())
            stats['out_of_bounds_values'] += n_oob
            if n_oob:
                raise RecipeError(f'{n_oob} beta values outside [0, 1] in {path.name}')

        if det_mat is not None and detection_threshold is not None:
            pv = det_mat.astype(np.float64, copy=False)
            p_fin = np.isfinite(pv)
            if np.any(p_fin & ((pv < 0) | (pv > 1))):
                raise RecipeError(f'Detection P-values outside [0, 1] in {path.name}')
            fail = (~p_fin) | (pv > detection_threshold)
            stats['detection_masked_values'] += int(fail.sum())
            x = x.copy()
            x[fail] = np.nan

        row_complete = np.isfinite(x).all(axis=1)
        stats['probes_with_missing'] += int((~row_complete).sum())
        if valid_probe_index is not None:
            in_manifest = valid_probe_index.get_indexer(names_arr) >= 0
        else:
            in_manifest = np.ones(n_rows, dtype=bool)
        stats['probes_unmapped_to_manifest'] += int((~in_manifest).sum())

        keep = in_manifest & (row_complete if missingness == 'complete_case' else True)
        if keep.any():
            kept_ids.extend(names_arr[keep].tolist())
            blocks.append(x[keep])

    use_pyarrow = False
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv
        use_pyarrow = True
    except ImportError:
        use_pyarrow = False

    skip_rows = locate_matrix_table_start(path, matrix_format=matrix_format) + 1
    if use_pyarrow:
        col_types = {probe_col_name: 'string'}
        pa_float = 'float32' if dtype == np.float32 else 'float64'
        for c in selected_cols:
            col_types[c] = pa_float
        for c in det_cols:
            col_types[c] = 'float64'
        read_opts = pacsv.ReadOptions(
            column_names=safe_names,
            skip_rows=skip_rows,
            block_size=1 << 25,
        )
        invalid_handler = (
            (lambda row: 'skip' if row.text.strip().startswith('!series_matrix_table_end') else 'error')
            if matrix_format == 'geo_series_matrix_table' else None
        )
        parse_opts = pacsv.ParseOptions(
            delimiter=delimiter,
            quote_char=quotechar if quotechar else False,
            invalid_row_handler=invalid_handler,
        )
        conv_opts = pacsv.ConvertOptions(
            include_columns=include_cols,
            column_types=col_types,
            null_values=list(NULL_TOKENS),
            strings_can_be_null=True,
        )
        reader = pacsv.open_csv(
            pa.input_stream(str(path), compression='detect'),
            read_options=read_opts,
            parse_options=parse_opts,
            convert_options=conv_opts,
        )
        for batch in reader:
            names_arr = np.asarray(batch.column(probe_col_name).to_pylist(), dtype=object)
            if matrix_format == 'geo_series_matrix_table':
                keep_row = np.array([isinstance(s, str) and not s.startswith('!') for s in names_arr], dtype=bool)
                if not keep_row.any():
                    continue
                if not keep_row.all():
                    names_arr = names_arr[keep_row]
                    val_mat = np.column_stack([
                        batch.column(c).to_numpy(zero_copy_only=False)[keep_row] for c in selected_cols
                    ])
                    det_mat = (
                        np.column_stack([batch.column(c).to_numpy(zero_copy_only=False)[keep_row] for c in det_cols])
                        if det_cols else None
                    )
                    process_chunk(names_arr, val_mat, det_mat)
                    continue
            val_mat = np.column_stack([
                batch.column(c).to_numpy(zero_copy_only=False) for c in selected_cols
            ])
            det_mat = (
                np.column_stack([batch.column(c).to_numpy(zero_copy_only=False) for c in det_cols])
                if det_cols else None
            )
            process_chunk(names_arr, val_mat, det_mat)
    else:
        stats['reader'] = 'pandas'
        use_indices = sorted([probe_idx] + [header.index(c) for c in selected_cols] + [header.index(c) for c in det_cols])
        idx_names = [safe_names[i] for i in use_indices]
        dtypes = {probe_col_name: str, **{c: dtype for c in selected_cols}, **{c: np.float64 for c in det_cols}}
        for frame in pd.read_csv(
            path,
            sep=delimiter,
            header=None,
            skiprows=skip_rows,
            names=idx_names,
            usecols=use_indices,
            dtype=dtypes,
            na_values=list(NULL_TOKENS),
            chunksize=20000,
        ):
            if matrix_format == 'geo_series_matrix_table':
                frame = frame[~frame[probe_col_name].astype(str).str.startswith('!')]
                if frame.empty:
                    continue
            names_arr = frame[probe_col_name].astype(str).to_numpy()
            val_mat = frame[list(selected_cols)].to_numpy(dtype=dtype)
            det_mat = frame[list(det_cols)].to_numpy(dtype=np.float64) if det_cols else None
            process_chunk(names_arr, val_mat, det_mat)

    stats['retained_probes'] = len(kept_ids)
    if not kept_ids:
        return np.empty((len(selected_cols), 0), dtype=dtype), [], stats
    beta_s_by_p = np.concatenate(blocks, axis=0).T
    return beta_s_by_p, kept_ids, stats


def _load_from_beta_cache(
    manifest: dict,
    bcache_cfg: dict,
    paths: PathConfig,
    selected_keys: list[str],
    *,
    storage_dtype: str,
    valid_probe_index: pd.Index,
    missingness: str = 'complete_case',
) -> tuple[np.ndarray, list[str], dict] | None:
    """Read-only reuse of a declared derived/beta_v1 numpy memmap cache when present on disk."""
    beta_p = resolve_file(manifest, file_entry(manifest, bcache_cfg['beta']), paths)
    probes_p = resolve_file(manifest, file_entry(manifest, bcache_cfg['probe_ids']), paths)
    samples_p = resolve_file(manifest, file_entry(manifest, bcache_cfg['samples']), paths)
    if not (beta_p.is_file() and probes_p.is_file() and samples_p.is_file()):
        return None
    dtype = np.float32 if storage_dtype == 'float32' else np.float64
    beta_mm = np.load(beta_p, mmap_mode='r')
    probe_ids = np.load(probes_p).astype(str)
    cache_samples = np.load(samples_p).astype(str)
    s_lookup = {s: i for i, s in enumerate(cache_samples)}
    if any(k not in s_lookup for k in selected_keys):
        return None
    s_idx = np.array([s_lookup[k] for k in selected_keys], dtype=np.int64)
    in_manifest = valid_probe_index.get_indexer(probe_ids) >= 0
    cand_idx = np.flatnonzero(in_manifest)
    sub = np.asarray(beta_mm[cand_idx][:, s_idx], dtype=dtype)
    n_inf = int(np.isinf(sub).sum())
    if n_inf:
        raise RecipeError(f'Infinite beta values in cache {beta_p}')
    finite = np.isfinite(sub)
    oob = int((finite & ((sub < 0) | (sub > 1))).sum())
    if oob:
        raise RecipeError(f'{oob} beta values outside [0, 1] in cache {beta_p}')
    row_complete = finite.all(axis=1)
    keep_sub = row_complete if missingness == 'complete_case' else np.ones(len(cand_idx), dtype=bool)
    kept_ids = probe_ids[cand_idx[keep_sub]].tolist()
    stats = dict(
        matrix_probes=int(len(probe_ids)),
        duplicate_probe_ids=int(len(probe_ids) - len(set(probe_ids.tolist()))),
        non_cg_probes=int(sum(not s.startswith('cg') for s in probe_ids)),
        out_of_bounds_values=oob,
        inf_values=n_inf,
        nan_values_raw=int(np.isnan(sub).sum()),
        detection_masked_values=0,
        probes_with_missing=int((~row_complete).sum()),
        probes_unmapped_to_manifest=int((~in_manifest).sum()),
        retained_probes=len(kept_ids),
        reader='beta_cache',
        cache_path=portable_path(beta_p, [('', paths.repo_root), ('<data_root>', paths.data_root)]),
    )
    return sub[keep_sub].T, kept_ids, stats


# --------------------------------------------------------------------------- biological replicate & time integrity

def evaluate_sample_integrity(
    samples: pd.DataFrame,
    recipe: dict,
    pop_spec: dict,
) -> dict:
    """Apply explicit exclusions, check missing time, check within-replicate contradictions and clean duplicates.

    Never silently drops or averages. Returns structured diagnostics + prepared sample DataFrame.
    """
    meta_cfg = recipe['metadata']
    time_cfg = meta_cfg['time']
    rep_cfg = meta_cfg['replicate']
    time_col = _lookup_col(samples, time_cfg['column'])
    rep_col = _lookup_col(samples, rep_cfg['column'])
    time_type = time_cfg.get('type', 'numeric')
    drop_missing_time = bool(time_cfg.get('drop_missing_time', False))
    dup_policy = pop_spec.get('duplicate_policy') or rep_cfg.get('duplicate_policy', 'error')

    work = samples.copy()
    work['replicate_id'] = work[rep_col].astype(str)
    if time_type == 'numeric':
        work['time'] = pd.to_numeric(work[time_col], errors='coerce')
    else:
        raw_t = work[time_col].astype(str).str.strip()
        work['time'] = raw_t.where(~raw_t.isin(NULL_TOKENS), np.nan)

    # 1. Explicit replicate & per-array exclusions (with documented reason)
    excl_map = {str(e['id']): str(e['reason']) for e in (rep_cfg.get('exclude_ids') or [])}
    excluded_replicates = []
    if excl_map:
        hit = work['replicate_id'].isin(excl_map)
        for r in work[hit].itertuples():
            excluded_replicates.append({
                'sample_id': str(r.Index),
                'gsm': str(getattr(r, 'gsm', '')),
                'replicate_id': str(r.replicate_id),
                'reason': excl_map[str(r.replicate_id)],
            })
        work = work[~hit].copy()
    excl_key_map = {str(e['key']): str(e['reason']) for e in (rep_cfg.get('exclude_sample_keys') or [])}
    if excl_key_map:
        idx_str = work.index.astype(str)
        hit = idx_str.isin(excl_key_map)
        for r in work[hit].itertuples():
            excluded_replicates.append({
                'sample_id': str(r.Index),
                'gsm': str(getattr(r, 'gsm', '')),
                'replicate_id': str(r.replicate_id),
                'reason': excl_key_map[str(r.Index)],
            })
        work = work[~hit].copy()

    # 2. Missing time/age check
    missing_time_mask = work['time'].isna()
    missing_time_rows = [
        {'sample_id': str(idx), 'gsm': str(row.get('gsm', '')), 'replicate_id': str(row['replicate_id']),
         'raw_time': str(row.get(time_col, ''))}
        for idx, row in work[missing_time_mask].iterrows()
    ]
    dropped_missing_time = []
    if missing_time_rows and drop_missing_time:
        dropped_missing_time = missing_time_rows
        work = work[~missing_time_mask].copy()

    # 3. Within-replicate metadata contradictions (ALWAYS checked on remaining rows; always hard-fail!)
    consistency_specs = list(rep_cfg.get('consistency_columns') or [])
    consistency_cols = ['time']
    for c in consistency_specs:
        if c == 'time':
            continue
        consistency_cols.append(_lookup_col(work, c))
    contradictions = []
    clean_duplicate_groups = []
    dup_mask = work['replicate_id'].duplicated(keep=False)
    if dup_mask.any():
        for rid, grp in work[dup_mask].groupby('replicate_id', sort=True):
            conflicts = {}
            for col in consistency_cols:
                vals = grp[col].dropna().astype(str).unique().tolist()
                if len(vals) > 1 or (grp[col].isna().any() and len(vals) >= 1):
                    conflicts[col] = grp[col].astype(str).tolist()
            if conflicts:
                contradictions.append({
                    'replicate_id': str(rid),
                    'sample_ids': [str(x) for x in grp.index.tolist()],
                    'gsms': [str(x) for x in grp['gsm'].tolist()] if 'gsm' in grp else [],
                    'conflicts': conflicts,
                })
            else:
                clean_duplicate_groups.append({
                    'replicate_id': str(rid),
                    'sample_ids': [str(x) for x in grp.index.tolist()],
                    'gsms': [str(x) for x in grp['gsm'].tolist()] if 'gsm' in grp else [],
                    'n': int(len(grp)),
                })

    return dict(
        samples=work,
        time_col=time_col,
        rep_col=rep_col,
        drop_missing_time=drop_missing_time,
        duplicate_policy=dup_policy,
        excluded_replicates=excluded_replicates,
        unhandled_missing_time=[] if drop_missing_time else missing_time_rows,
        dropped_missing_time=dropped_missing_time,
        contradictions=contradictions,
        clean_duplicate_groups=clean_duplicate_groups,
    )


def _aggregate_duplicate_replicates(
    beta: np.ndarray,
    samples: pd.DataFrame,
    clean_groups: list[dict],
    *,
    storage_dtype: str,
) -> tuple[np.ndarray, pd.DataFrame, list[dict]]:
    """Average clean technical replicates in float64 per Biological Replicate, recording pair r and MAE."""
    dtype = np.float32 if storage_dtype == 'float32' else np.float64
    dup_rids = {g['replicate_id'] for g in clean_groups}
    row_pos = {idx: i for i, idx in enumerate(samples.index)}
    out_rows = []
    out_meta = []
    out_index = []
    pair_diagnostics = []
    seen_rids = set()

    for idx, row in samples.iterrows():
        rid = str(row['replicate_id'])
        if rid not in dup_rids:
            out_rows.append(beta[row_pos[idx]].astype(dtype, copy=False))
            out_meta.append(row.to_dict())
            out_index.append(idx)
            continue
        if rid in seen_rids:
            continue
        seen_rids.add(rid)
        grp = samples[samples['replicate_id'].astype(str) == rid]
        idxs = [row_pos[i] for i in grp.index]
        mat64 = beta[idxs].astype(np.float64, copy=False)
        # Strict mean (not nanmean) so incomplete probes stay NaN and are never silently reweighted
        mean_vec = mat64.mean(axis=0).astype(dtype, copy=False)
        out_rows.append(mean_vec)
        meta_row = grp.iloc[0].to_dict()
        meta_row['n_technical_replicates'] = int(len(idxs))
        meta_row['merged_sample_ids'] = ';'.join(str(x) for x in grp.index.tolist())
        out_meta.append(meta_row)
        out_index.append(str(grp.index[0]))

        # Record pairwise agreement diagnostics across finite probes
        pair_stats = []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                va, vb = mat64[a], mat64[b]
                fin = np.isfinite(va) & np.isfinite(vb)
                if fin.sum() >= 2:
                    r = float(np.corrcoef(va[fin], vb[fin])[0, 1])
                    mae = float(np.mean(np.abs(va[fin] - vb[fin])))
                else:
                    r, mae = float('nan'), float('nan')
                pair_stats.append({
                    'sample_a': str(grp.index[a]),
                    'sample_b': str(grp.index[b]),
                    'n_probes': int(fin.sum()),
                    'pearson_r': r,
                    'mae': mae,
                })
        pair_diagnostics.append({
            'replicate_id': rid,
            'n_arrays': int(len(idxs)),
            'sample_ids': [str(x) for x in grp.index.tolist()],
            'pairs': pair_stats,
        })

    new_beta = np.vstack(out_rows) if out_rows else np.empty((0, beta.shape[1]), dtype=dtype)
    new_samples = pd.DataFrame(out_meta, index=pd.Index(out_index, name=samples.index.name))
    return new_beta, new_samples, pair_diagnostics


# --------------------------------------------------------------------------- public loader

def _resolve_population_name(recipe: dict, population: str | None) -> str:
    pops = recipe['populations']
    if population is not None:
        if population not in pops:
            raise RecipeError(f'{recipe["dataset"]}: unknown population {population!r}; available: {sorted(pops)}')
        return population
    if recipe.get('default_population'):
        return recipe['default_population']
    if len(pops) == 1:
        return next(iter(pops))
    raise RecipeError(
        f'{recipe["dataset"]}: dataset defines multiple populations {sorted(pops)}; '
        f'pass population=... or set default_population in the recipe'
    )


def _match_idat_tar_members(
    tar_path: Path,
    meta_pop: pd.DataFrame,
    *,
    manifest_member: str | None = None,
    expected_absent_title_pattern: str | None = None,
) -> dict:
    """Inspect a GEO RAW .tar archive of paired _Grn/_Red .idat(.gz) files and match to population keys."""
    if meta_pop['__sample_key__'].isna().any():
        raise RecipeError('Population metadata contains missing sample_key values')
    if meta_pop['__sample_key__'].duplicated().any():
        dups = meta_pop.loc[meta_pop['__sample_key__'].duplicated(keep=False), '__sample_key__'].unique().tolist()
        raise RecipeError(f'Duplicate sample_key values within population metadata: {dups[:5]}')

    with tarfile.open(tar_path, 'r') as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]

    grn_by_key: dict[str, list[str]] = {}
    red_by_key: dict[str, list[str]] = {}
    csv_members: list[str] = []
    for name in names:
        base = Path(name).name
        if base.endswith('_Grn.idat.gz') or base.endswith('_Grn.idat'):
            stem = re.sub(r'_Grn\.idat(?:\.gz)?$', '', base)
            key = stem.split('_', 1)[0]
            grn_by_key.setdefault(key, []).append(name)
            grn_by_key.setdefault(stem, []).append(name)
        elif base.endswith('_Red.idat.gz') or base.endswith('_Red.idat'):
            stem = re.sub(r'_Red\.idat(?:\.gz)?$', '', base)
            key = stem.split('_', 1)[0]
            red_by_key.setdefault(key, []).append(name)
            red_by_key.setdefault(stem, []).append(name)
        elif base.endswith('.csv.gz') or base.endswith('.csv'):
            csv_members.append(name)

    if manifest_member:
        if manifest_member not in names:
            raise RecipeError(f'{tar_path.name}: configured idat_manifest_member {manifest_member!r} not found in archive')
        man_name = manifest_member
    elif len(csv_members) == 1:
        man_name = csv_members[0]
    else:
        raise RecipeError(
            f'{tar_path.name}: expected 1 Illumina manifest .csv(.gz) member in archive, found {len(csv_members)}: {csv_members[:5]}'
        )

    matched_cols: list[str] = []
    matched_keys: list[str] = []
    matched_meta_indices: list[Any] = []
    matched_pairs: dict[str, tuple[str, str]] = {}
    absent_records: list[dict] = []
    used_grn: set[str] = set()
    for idx, row in meta_pop.iterrows():
        key = str(row['__sample_key__'])
        g_list = grn_by_key.get(key) or []
        r_list = red_by_key.get(key) or []
        if len(g_list) == 1 and len(r_list) == 1:
            matched_cols.append(key)
            matched_keys.append(key)
            matched_meta_indices.append(idx)
            matched_pairs[key] = (g_list[0], r_list[0])
            used_grn.add(g_list[0])
        elif len(g_list) > 1 or len(r_list) > 1:
            raise RecipeError(f'{tar_path.name}: ambiguous IDAT files for sample_key {key!r}: grn={g_list}, red={r_list}')
        else:
            absent_records.append({'gsm': str(row.get('gsm', '')), 'sample_key': key, 'title': str(row.get('title', ''))})

    unmatched_cols = sorted(
        {re.sub(r'_Grn\.idat(?:\.gz)?$', '', Path(n).name).split('_', 1)[0]
         for n in names if (Path(n).name.endswith('_Grn.idat.gz') or Path(n).name.endswith('_Grn.idat')) and n not in used_grn}
    )
    if expected_absent_title_pattern:
        rx = re.compile(expected_absent_title_pattern)
        unexpected_absent = [r for r in absent_records if not rx.search(r['title'])]
    else:
        unexpected_absent = list(absent_records)

    return dict(
        manifest_member=man_name,
        matched_cols=matched_cols,
        matched_keys=matched_keys,
        matched_meta_indices=matched_meta_indices,
        matched_pairs=matched_pairs,
        unmatched_cols=unmatched_cols,
        absent_geo_samples=absent_records,
        unexpected_absent_geo_samples=unexpected_absent,
    )


def _load_idat_tar_matrix(
    tar_path: Path,
    manifest_member: str,
    selected_keys: list[str],
    matched_pairs: dict[str, tuple[str, str]],
    *,
    storage_dtype: str,
    valid_probe_index: pd.Index,
    missingness: str = 'complete_case',
    detection_threshold: float | None = 0.01,
    min_beads: int = 3,
    beta_offset: float = 100.0,
) -> tuple[np.ndarray, list[str], dict, pd.DataFrame]:
    """Read paired Illumina IDATs directly from a GEO *_RAW.tar archive via itoa.io.idat + itoa.preprocessing.epic."""
    dtype = np.float32 if storage_dtype == 'float32' else np.float64
    with tarfile.open(tar_path, 'r') as tf:
        mf_raw = tf.extractfile(manifest_member)
        if mf_raw is None:
            raise RecipeError(f'{tar_path.name}: could not read manifest member {manifest_member!r}')
        if manifest_member.lower().endswith('.gz'):
            with gzip.open(mf_raw, 'rt', encoding='utf-8', newline='') as stream:
                man = read_epic_manifest_stream(stream)
        else:
            with io.TextIOWrapper(mf_raw, encoding='utf-8', newline='') as stream:
                man = read_epic_manifest_stream(stream)

        probe_ids = man['probe_id'].astype(str)
        neg_addr = man['control_address'][man['control_type'] == 'NEGATIVE']
        in_manifest = valid_probe_index.get_indexer(probe_ids) >= 0
        keep_manifest_idx = np.flatnonzero(in_manifest)
        cand_ids = probe_ids[keep_manifest_idx]

        n_samples = len(selected_keys)
        n_cand = len(cand_ids)
        beta_mat = np.empty((n_samples, n_cand), dtype=dtype)

        det_masked_total = 0
        low_bead_total = 0
        nan_raw_total = 0
        oob_total = 0
        qc_rows: list[dict] = []

        for s_i, key in enumerate(selected_keys):
            grn_name, red_name = matched_pairs[key]
            gf = tf.extractfile(grn_name)
            rf = tf.extractfile(red_name)
            if gf is None or rf is None:
                raise RecipeError(f'{tar_path.name}: could not extract IDAT pair for {key!r}')
            g_bytes = gf.read()
            r_bytes = rf.read()
            if grn_name.lower().endswith('.gz'):
                g_bytes = gzip.decompress(g_bytes)
            if red_name.lower().endswith('.gz'):
                r_bytes = gzip.decompress(r_bytes)
            g_idat = read_idat_bytes(g_bytes, name=grn_name)
            r_idat = read_idat_bytes(r_bytes, name=red_name)

            sig = epic_probe_signals(g_idat, r_idat, man)
            b_all = epic_beta(sig['m'], sig['u'], offset=beta_offset)
            neg = epic_negative_control_stats(g_idat, r_idat, neg_addr)
            detp = epic_detection_p(sig, neg)
            s_stat = epic_sex_statistic(sig['m'], sig['u'], man['chrom'])
            pred_sex = epic_predicted_sex(s_stat['y_minus_x'])

            b_sub = b_all[keep_manifest_idx].copy()
            d_sub = detp[keep_manifest_idx]
            beads_sub = sig['beads'][keep_manifest_idx]

            nan_raw = ~np.isfinite(b_sub)
            nan_raw_total += int(nan_raw.sum())
            oob_mask = np.isfinite(b_sub) & ((b_sub < 0.0) | (b_sub > 1.0))
            oob_total += int(oob_mask.sum())

            det_fail = (~np.isfinite(d_sub)) | (d_sub > float(detection_threshold)) if detection_threshold is not None else np.zeros(n_cand, dtype=bool)
            bead_fail = (~np.isfinite(beads_sub)) | (beads_sub < int(min_beads)) if min_beads and min_beads > 0 else np.zeros(n_cand, dtype=bool)
            det_masked_total += int(det_fail.sum())
            low_bead_total += int(bead_fail.sum())

            b_sub[det_fail | bead_fail | oob_mask] = np.nan
            beta_mat[s_i] = b_sub.astype(dtype, copy=False)
            qc_rows.append({
                'sample_id': key,
                'inferred_sex': pred_sex,
                'sex_y_minus_x': round(float(s_stat['y_minus_x']), 4),
                'det_fail_frac': round(float(det_fail.mean()), 6),
                'low_bead_frac': round(float(bead_fail.mean()), 6),
                'median_beads': float(np.nanmedian(beads_sub)),
            })

    row_complete = np.isfinite(beta_mat).all(axis=0)
    keep_probe = row_complete if missingness == 'complete_case' else np.ones(n_cand, dtype=bool)
    kept_ids = cand_ids[keep_probe].tolist()
    beta_out = beta_mat[:, keep_probe]
    fin = np.isfinite(beta_out)

    stats = dict(
        reader='idat_tar',
        manifest_member=manifest_member,
        matrix_probes=int(len(probe_ids)),
        duplicate_probe_ids=int(len(probe_ids) - len(set(probe_ids.tolist()))),
        non_cg_probes=int(sum(not s.startswith('cg') for s in probe_ids)),
        inf_values=int(np.isinf(beta_mat).sum()),
        out_of_bounds_values=oob_total,
        detection_oob_values=0,
        nan_values_raw=nan_raw_total,
        detection_masked_values=det_masked_total,
        low_bead_masked_values=low_bead_total,
        probes_with_missing=int((~row_complete).sum()),
        probes_unmapped_to_manifest=int((~in_manifest).sum()),
        retained_probes=len(kept_ids),
        min_value=round(float(beta_out[fin].min()), 6) if fin.any() else None,
        max_value=round(float(beta_out[fin].max()), 6) if fin.any() else None,
        beta_offset=beta_offset,
        min_beads=min_beads,
        detection_threshold=detection_threshold,
    )
    qc_df = pd.DataFrame(qc_rows).set_index('sample_id')
    return beta_out, kept_ids, stats, qc_df


def _load_feature_annotations(
    recipe: dict,
    pop_spec: dict,
    catalog: dict,
    paths: PathConfig,
) -> tuple[pd.DataFrame, dict]:
    ann_cfg = recipe['annotations']
    mat_cfg = recipe['matrix']
    autosomal_cg = bool(mat_cfg.get('autosomal_cg_only', True))

    pm_id = pop_spec.get('probe_manifest') or ann_cfg['probe_manifest']
    pm_entry, pm_path = resolve_asset(catalog, pm_id, paths)
    if not pm_path.is_file():
        raise ReferenceAssetError(
            f'Probe manifest Reference Asset {pm_id!r} missing at {pm_path}; '
            f'run "itoa references fetch {pm_id}"'
        )
    probes, pos_base, probe_build = load_probe_manifest(pm_entry, pm_path, autosomal_cg_only=autosomal_cg)

    mask_id = pop_spec.get('probe_mask') if 'probe_mask' in pop_spec else ann_cfg.get('probe_mask')
    mask_summary = None
    if mask_id:
        mk_entry, mk_path = resolve_asset(catalog, mask_id, paths)
        if not mk_path.is_file():
            raise ReferenceAssetError(
                f'Probe Mask Reference Asset {mask_id!r} missing at {mk_path}; run "itoa references fetch {mask_id}"'
            )
        mask_df = zhou_mask(mk_path)
        probes = attach_probe_mask(probes, mask_df)
        mask_summary = {'asset_id': mask_id, 'genome_build': mk_entry['genome_build'], 'keyed_by': 'probe_id'}

    ch_id = pop_spec['chromatin']
    ch_entry, ch_path = resolve_asset(catalog, ch_id, paths)
    if not ch_path.is_file():
        raise ReferenceAssetError(
            f'Chromatin Reference Asset {ch_id!r} missing at {ch_path}; run "itoa references fetch {ch_id}"'
        )
    if ch_entry['genome_build'] != probe_build:
        raise RecipeError(
            f'Genome assembly mismatch: probe_manifest {pm_id} is {probe_build!r}, '
            f'chromatin {ch_id} is {ch_entry["genome_build"]!r}'
        )
    if ann_cfg.get('regions'):
        regions = {str(k): list(v) for k, v in ann_cfg['regions'].items()}
    else:
        regions = get_compartment_preset(catalog, ann_cfg['compartment_preset'])

    bed = chromhmm_bed(ch_path)
    probes = map_chromatin_compartments(
        probes,
        bed,
        position_base=pos_base,
        probe_assembly=probe_build,
        interval_assembly=ch_entry['genome_build'],
        regions=regions,
    )
    unmapped_chromatin = int(probes['state'].isna().sum())
    probes = probes[probes['state'].notna()].copy()
    probes.index.name = 'cpg_id'
    info = dict(
        probe_manifest=pm_id,
        probe_manifest_build=probe_build,
        probe_mask=mask_summary,
        chromatin=ch_id,
        chromatin_build=ch_entry['genome_build'],
        chromatin_match=pop_spec.get('chromatin_match', 'exact'),
        regions=regions,
        probes_unmapped_to_chromatin=unmapped_chromatin,
        annotated_probe_universe=int(len(probes)),
    )
    return probes, info


def load_from_recipe(
    dataset_or_path: str | Path,
    population: str | None = None,
    *,
    paths: PathConfig | None = None,
    allow_draft: bool = False,
    use_cache: bool | None = None,
) -> Dataset:
    """Load a validated ``Dataset`` for one Population from a declarative Dataset Recipe."""
    cfg_paths = paths or load_paths()
    recipe, rpath = load_recipe(dataset_or_path, paths=cfg_paths)
    manifest = manifest_for_dataset(recipe['dataset'], paths=cfg_paths)
    catalog = load_reference_catalog(paths=cfg_paths)

    errs = validate_recipe(recipe, manifest=manifest, catalog=catalog)
    if errs:
        raise RecipeError(f'{rpath}: invalid recipe: ' + '; '.join(errs[:5]))

    status = recipe['review']['status']
    if not allow_draft and (status != 'verified' or recipe.get('unresolved')):
        raise RecipeError(
            f'{recipe["dataset"]}: recipe {rpath.name} has status={status!r} '
            f'({len(recipe.get("unresolved") or [])} unresolved item(s)); '
            f'confirm semantic choices and mark review.status: verified before analysis loading '
            f'(or pass allow_draft=True for exploratory inspection)'
        )

    # Escape-hatch adapter support
    if recipe.get('adapter'):
        module, fn = recipe['adapter'].split(':', 1)
        if module.endswith('.py'):
            spec = importlib.util.spec_from_file_location(f'itoa_recipe_adapter_{rpath.stem}', rpath.parent / module)
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            return getattr(loaded, fn)(recipe, population=population, paths=cfg_paths)
        return getattr(importlib.import_module(module), fn)(recipe, population=population, paths=cfg_paths)

    pop_name = _resolve_population_name(recipe, population)
    pop_spec = recipe['populations'][pop_name]
    mat_cfg = recipe['matrix']
    meta_cfg = recipe['metadata']

    full_meta = load_metadata_table(recipe, manifest, cfg_paths)
    pop_mask = _apply_filter(full_meta, pop_spec.get('filter'))
    meta_pop = full_meta[pop_mask].copy()
    if meta_pop.empty:
        raise RecipeError(f'{recipe["dataset"]}/{pop_name}: population filter matched 0 metadata rows')
    assertion_results = _run_metadata_assertions(meta_pop, meta_cfg.get('assertions') or [])

    matrix_file_id = pop_spec.get('matrix_file') or mat_cfg['file']
    matrix_path = resolve_file(manifest, file_entry(manifest, matrix_file_id), cfg_paths)
    if not matrix_path.is_file():
        raise RecipeError(f'{recipe["dataset"]}/{pop_name}: matrix file missing at {matrix_path}')

    delimiter = _parse_delimiter(mat_cfg.get('delimiter', '\t'))
    quotechar = mat_cfg.get('quotechar', '"')
    probe_col_spec = mat_cfg.get('probe_column', 0)
    value_suffix = mat_cfg.get('value_suffix') or ''
    detection_suffix = mat_cfg.get('detection_suffix') or ''
    detection_threshold = mat_cfg.get('detection_threshold')
    expected_absent_pat = pop_spec.get('expected_absent_title_pattern', mat_cfg.get('expected_absent_title_pattern'))

    # Account for excluded populations when verifying shared-matrix column coverage
    excluded_keys: set[str] = set()
    for ename, espec in (recipe.get('excluded_populations') or {}).items():
        if espec.get('filter'):
            excluded_keys |= set(full_meta.loc[_apply_filter(full_meta, espec['filter']), '__sample_key__'].astype(str))
    other_pop_keys: set[str] = set()
    for oname, ospec in recipe['populations'].items():
        if oname != pop_name and (ospec.get('matrix_file') or mat_cfg.get('file')) == matrix_file_id:
            if ospec.get('filter'):
                other_pop_keys |= set(full_meta.loc[_apply_filter(full_meta, ospec['filter']), '__sample_key__'].astype(str))

    matrix_format = mat_cfg.get('format', 'tabular')
    header = None
    if matrix_format == 'idat_tar':
        match = _match_idat_tar_members(
            matrix_path,
            meta_pop,
            manifest_member=mat_cfg.get('idat_manifest_member'),
            expected_absent_title_pattern=expected_absent_pat,
        )
    else:
        header = read_matrix_header(matrix_path, delimiter=delimiter, quotechar=quotechar, matrix_format=matrix_format)
        match = _match_matrix_columns(
            header,
            meta_pop,
            probe_col_spec=probe_col_spec,
            value_suffix=value_suffix,
            detection_suffix=detection_suffix,
            expected_absent_title_pattern=expected_absent_pat,
        )
    if not match['matched_cols']:
        raise RecipeError(f'{recipe["dataset"]}/{pop_name}: 0 matrix columns matched metadata keys')
    unaccounted_cols = [
        c for c in match['unmatched_cols']
        if (c[:-len(value_suffix)] if (value_suffix and c.endswith(value_suffix)) else c)
        not in (excluded_keys | other_pop_keys)
    ]
    allow_unmatched = bool(mat_cfg.get('allow_unmatched_matrix_columns', False))
    if unaccounted_cols and not allow_unmatched:
        raise RecipeError(
            f'{recipe["dataset"]}/{pop_name}: {len(unaccounted_cols)} matrix column(s) have no matching metadata '
            f'record (e.g. {unaccounted_cols[:5]})'
        )
    if match['unexpected_absent_geo_samples']:
        raise RecipeError(
            f'{recipe["dataset"]}/{pop_name}: {len(match["unexpected_absent_geo_samples"])} GEO sample(s) absent '
            f'from matrix without matching expected_absent_title_pattern'
        )

    samples = meta_pop.loc[match['matched_meta_indices']].copy()
    samples.index = pd.Index(match['matched_keys'], name='sample_id')
    samples['matrix_column'] = match['matched_cols']

    integrity = evaluate_sample_integrity(samples, recipe, pop_spec)
    if integrity['unhandled_missing_time']:
        raise RecipeError(
            f'{recipe["dataset"]}/{pop_name}: {len(integrity["unhandled_missing_time"])} sample(s) have missing time '
            f'and drop_missing_time is false'
        )
    if integrity['contradictions']:
        c0 = integrity['contradictions'][0]
        raise RecipeError(
            f'{recipe["dataset"]}/{pop_name}: within-replicate metadata contradiction for replicate_id '
            f'{c0["replicate_id"]!r}: {c0["conflicts"]}. Explicitly exclude this replicate with a written reason.'
        )
    if integrity['clean_duplicate_groups'] and integrity['duplicate_policy'] == 'error':
        rids = [g['replicate_id'] for g in integrity['clean_duplicate_groups']]
        raise RecipeError(
            f'{recipe["dataset"]}/{pop_name}: {len(rids)} duplicate replicate_id(s) ({rids[:5]}) with '
            f'duplicate_policy="error"; set an explicit policy (aggregate_mean or exclude_ids)'
        )

    kept_samples = integrity['samples']
    selected_cols = kept_samples['matrix_column'].tolist()
    selected_keys = kept_samples.index.tolist()

    # Load Reference Assets (probe manifest, optional mask, chromatin BED)
    features_all, ann_info = _load_feature_annotations(recipe, pop_spec, catalog, cfg_paths)

    storage_dtype = mat_cfg.get('storage_dtype', 'float64')
    missingness = mat_cfg.get('missingness', 'complete_case')
    bcache_cfg = mat_cfg.get('beta_cache')
    prefer_cache = (bool(bcache_cfg.get('prefer', False)) if bcache_cfg else False) if use_cache is None else bool(use_cache)

    beta = None
    kept_ids = None
    scan_stats = None
    idat_sample_qc = None
    if prefer_cache and bcache_cfg and detection_threshold is None:
        cached = _load_from_beta_cache(
            manifest,
            bcache_cfg,
            cfg_paths,
            selected_keys,
            storage_dtype=storage_dtype,
            valid_probe_index=features_all.index,
            missingness=missingness,
        )
        if cached is not None:
            beta, kept_ids, scan_stats = cached

    if beta is None and matrix_format == 'idat_tar':
        beta, kept_ids, scan_stats, idat_qc_df = _load_idat_tar_matrix(
            matrix_path,
            match['manifest_member'],
            selected_keys,
            match['matched_pairs'],
            storage_dtype=storage_dtype,
            valid_probe_index=features_all.index,
            missingness=missingness,
            detection_threshold=detection_threshold,
            min_beads=int(mat_cfg.get('min_beads', 3)),
            beta_offset=float(mat_cfg.get('beta_offset', 100.0)),
        )
        kept_samples = kept_samples.copy()
        kept_samples['inferred_sex'] = idat_qc_df.loc[selected_keys, 'inferred_sex'].to_numpy()
        kept_samples['sex_y_minus_x'] = idat_qc_df.loc[selected_keys, 'sex_y_minus_x'].to_numpy()
        idat_sample_qc = idat_qc_df.reset_index().to_dict('records')
    elif beta is None:
        beta, kept_ids, scan_stats = _stream_tabular_matrix(
            matrix_path,
            header,
            match['probe_idx'],
            selected_cols,
            delimiter=delimiter,
            quotechar=quotechar,
            scale=mat_cfg['scale'],
            storage_dtype=storage_dtype,
            detection_map=match['detection_columns'],
            detection_threshold=detection_threshold,
            valid_probe_index=features_all.index,
            missingness=missingness,
            matrix_format=matrix_format,
        )

    if not kept_ids:
        raise RecipeError(f'{recipe["dataset"]}/{pop_name}: 0 probes retained after annotation and missingness filtering')

    # Aggregate clean technical replicates when configured
    aggregated_replicates = []
    if integrity['clean_duplicate_groups'] and integrity['duplicate_policy'] == 'aggregate_mean':
        beta, kept_samples, aggregated_replicates = _aggregate_duplicate_replicates(
            beta, kept_samples, integrity['clean_duplicate_groups'], storage_dtype=storage_dtype
        )

    # Finalize sample columns (drop internal key column)
    if '__sample_key__' in kept_samples.columns:
        kept_samples = kept_samples.drop(columns=['__sample_key__'])
    keep_cols = meta_cfg.get('keep_columns')
    if keep_cols:
        required_cols = ['replicate_id', 'time', 'matrix_column']
        extra_auto = [
            c for c in ('n_technical_replicates', 'merged_sample_ids', 'inferred_sex', 'sex_y_minus_x')
            if c in kept_samples.columns
        ]
        ordered = []
        for c in list(keep_cols) + required_cols + extra_auto:
            if c in kept_samples.columns and c not in ordered:
                ordered.append(c)
        kept_samples = kept_samples[ordered].copy()

    features = features_all.loc[kept_ids].copy()
    features.index.name = 'cpg_id'
    empty_compartments = sorted(set(ann_info['regions']) - set(features['region']))
    if empty_compartments:
        raise RecipeError(f'{recipe["dataset"]}/{pop_name}: empty configured Chromatin Compartments: {empty_compartments}')

    qc = dict(
        dataset=recipe['dataset'],
        population=pop_name,
        review_status=status,
        n_samples_raw_matched=len(match['matched_cols']),
        n_samples_retained=len(kept_samples),
        n_unique_replicates=int(kept_samples['replicate_id'].nunique()),
        absent_geo_samples=match['absent_geo_samples'],
        unmatched_matrix_columns_ignored=len(unaccounted_cols) if allow_unmatched else 0,
        excluded_replicates=integrity['excluded_replicates'],
        dropped_missing_time=integrity['dropped_missing_time'],
        aggregated_replicates=aggregated_replicates,
        duplicate_policy=integrity['duplicate_policy'],
        missingness=missingness,
        storage_dtype=storage_dtype,
        scale=mat_cfg['scale'],
        assertions=assertion_results,
        annotations=ann_info,
        matrix_scan=scan_stats,
        compartments=features['region'].value_counts().to_dict(),
    )
    if idat_sample_qc is not None:
        qc['idat_sample_qc'] = idat_sample_qc
    if 'mask_general' in features.columns:
        qc['mask_general_count'] = int(features['mask_general'].sum())
        qc['mask_snp_common_count'] = int(features['mask_snp_common'].sum())

    return Dataset(
        beta,
        kept_samples,
        features,
        time_variable='time',
        assembly=ann_info['probe_manifest_build'],
        allow_missing=(missingness == 'allow_missing'),
        provenance={'recipe': recipe, 'recipe_path': portable_path(rpath, [('', cfg_paths.repo_root)]), 'quality_control': qc},
    )
