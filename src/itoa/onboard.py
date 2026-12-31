"""Local, read-only onboarding: inspect a dataset's manifest and local files to emit a Draft Recipe (I/O only).

``itoa onboard <dataset>`` never downloads data and never modifies anything under ``data/``. It inspects the
Dataset Manifest, the GEO series matrix, and a bounded prefix (up to ~1,000 rows) of each local processed
tabular matrix so onboarding finishes in < 2 seconds even on multi-gigabyte archives. Mechanical layout fields
are inferred; biological and semantic choices are flagged under ``unresolved:`` with ``review.status: draft``.
"""
from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .manifests import resolve_file
from .paths import ConfigError, PathConfig, load_paths
from .recipes import (
    NULL_TOKENS,
    RECIPES_REL,
    SCHEMA_ID,
    manifest_for_dataset,
    parse_geo_series_matrix,
)
from .references import load_reference_catalog

SAMPLE_PROBE_ROWS = 1000
SAMPLE_VALUE_COLS = 24
TABULAR_EXTS = ('.txt', '.tsv', '.csv', '.txt.gz', '.tsv.gz', '.csv.gz')
SIGNAL_COL_RE = re.compile(r'(unmethylated|methylated)[_\s.-]*(signal|intensity)?|signal[_\s.-]?[ab]', re.I)
BULK_POP_RE = re.compile(r'\b(total|bulk|whole|unsorted|neg|negative|double.?neg|triple.?neg)\b', re.I)

PLATFORM_ASSETS = {
    'GPL13534': ('illumina_450k_hg19', 'zhou_hm450_mask_hg38'),
    'GPL16304': ('illumina_450k_hg19', 'zhou_hm450_mask_hg38'),
    'GPL21145': ('zhou_epic_hg19', 'zhou_epic_mask_hg38'),
    'GPL23976': ('zhou_epic_hg19', 'zhou_epic_mask_hg38'),
}


class OnboardMissingError(ConfigError):
    """Manifest or required local data files are missing, or target recipe already exists (exit code 2)."""


class OnboardUnsupportedError(ValueError):
    """Dataset modality or file format lies outside Phase 1's tabular declarative DSL (exit code 1)."""


def _open_text(path: Path):
    return gzip.open(path, 'rt', encoding='utf-8-sig', newline='') if str(path).lower().endswith('.gz') else open(path, 'rt', encoding='utf-8-sig', newline='')


def _is_tabular_file(entry: dict) -> bool:
    if entry.get('kind', 'file') != 'file':
        return False
    name = str(entry.get('path', '')).lower()
    return any(name.endswith(ext) for ext in TABULAR_EXTS)


def _detect_delimiter(lines: list[str]) -> tuple[str, str]:
    best_delim, best_score = '\t', -1
    for delim in ('\t', ',', ' '):
        counts = []
        for ln in lines:
            if not ln.strip():
                continue
            try:
                row = next(csv.reader([ln], delimiter=delim, quotechar='"', skipinitialspace=(delim == ' ')))
            except csv.Error:
                row = []
            counts.append(len(row))
        if not counts or counts[0] < 2:
            continue
        consistent = sum(1 for c in counts[1:] if c == counts[0])
        score = consistent * 10000 + counts[0]
        if score > best_score:
            best_score = score
            best_delim = delim
    if best_score < 0:
        raise OnboardUnsupportedError('Could not detect a consistent tabular delimiter (tab, comma, or space)')
    return best_delim, '"'


def _probe_matrix_file(path: Path) -> dict:
    raw_lines: list[str] = []
    with _open_text(path) as handle:
        for _ in range(SAMPLE_PROBE_ROWS + 1):
            ln = handle.readline()
            if not ln:
                break
            raw_lines.append(ln.rstrip('\r\n'))
    if len(raw_lines) < 2:
        raise OnboardUnsupportedError(f'{path.name}: matrix has fewer than 2 lines')
    delim, quotechar = _detect_delimiter(raw_lines[:6])
    header = next(csv.reader([raw_lines[0]], delimiter=delim, quotechar=quotechar, skipinitialspace=(delim == ' ')))
    if len(header) < 2:
        raise OnboardUnsupportedError(f'{path.name}: fewer than 2 columns after parsing header')

    data_cols = header[1:]
    # Reject raw M/U signal-intensity matrices (outside Phase 1 tabular beta/M-value DSL)
    n_signal = sum(1 for c in data_cols if SIGNAL_COL_RE.search(c))
    if n_signal >= max(2, len(data_cols) // 3):
        raise OnboardUnsupportedError(
            f'{path.name}: columns appear to hold Methylated/Unmethylated signal intensities ({n_signal}/{len(data_cols)}); '
            f'Phase 1 declarative recipes cover processed beta or M-value matrices. Use an explicit adapter: module:fn.'
        )

    # Detect paired value/detection suffixes
    value_suffix = ''
    detection_suffix = ''
    m_cols = [c for c in data_cols if c.endswith('.Mvalue')]
    p_cols = [c for c in data_cols if c.endswith('.detectionPval')]
    if m_cols and len(m_cols) + len(p_cols) == len(data_cols):
        value_suffix, detection_suffix = '.Mvalue', '.detectionPval'
        val_cols = m_cols
    else:
        det_candidates = [c for c in data_cols if re.search(r'(detection[._\s-]*p|pval)$', c, re.I)]
        if det_candidates and len(det_candidates) == len(data_cols) // 2:
            # Infer common suffix from first detection column
            m = re.search(r'([._\s-]*(?:detection[._\s-]*p\w*|pval))$', det_candidates[0], re.I)
            detection_suffix = m.group(1) if m else ''
            val_cols = [c for c in data_cols if not c.endswith(detection_suffix)]
        else:
            val_cols = data_cols

    # Sample up to SAMPLE_PROBE_ROWS x SAMPLE_VALUE_COLS numeric values
    sample_indices = [header.index(c) for c in val_cols[:SAMPLE_VALUE_COLS]]
    probe_samples: list[str] = []
    nums: list[float] = []
    nan_count = 0
    for ln in raw_lines[1:]:
        if not ln.strip():
            continue
        row = next(csv.reader([ln], delimiter=delim, quotechar=quotechar, skipinitialspace=(delim == ' ')))
        if len(row) != len(header):
            continue
        probe_samples.append(row[0])
        for idx in sample_indices:
            tok = row[idx].strip()
            if tok in NULL_TOKENS:
                nan_count += 1
                continue
            try:
                v = float(tok)
            except ValueError:
                continue
            if np.isfinite(v):
                nums.append(v)

    if not nums:
        raise OnboardUnsupportedError(f'{path.name}: no numeric values detected in sampled rows')
    arr = np.asarray(nums, dtype=np.float64)
    vmin, vmax = float(arr.min()), float(arr.max())
    if value_suffix == '.Mvalue' or vmin < -0.05 or vmax > 1.05:
        scale = 'm'
    else:
        scale = 'beta'

    cg_frac = sum(1 for p in probe_samples if p.startswith('cg')) / max(1, len(probe_samples))
    probe_col: int | str = 0 if not header[0].strip() else header[0]
    col_keys = [c[:-len(value_suffix)] if (value_suffix and c.endswith(value_suffix)) else c for c in val_cols]

    return dict(
        delimiter=delim,
        quotechar=quotechar,
        probe_column=probe_col,
        value_suffix=value_suffix,
        detection_suffix=detection_suffix,
        scale=scale,
        n_value_cols=len(val_cols),
        col_keys=col_keys,
        sampled_rows=len(probe_samples),
        sampled_min=vmin,
        sampled_max=vmax,
        sampled_nans=nan_count,
        cg_prefix_fraction=cg_frac,
    )


def _infer_sample_key(meta: pd.DataFrame, all_col_keys: set[str]) -> tuple[dict, dict, float, pd.Series]:
    """Try candidate key mappings against matrix column keys; return (sample_key_spec, derived_fields, match_frac, series)."""
    candidates: list[tuple[str, dict, dict, pd.Series]] = []
    # 1. Single existing columns (prefer basename/gsm/title/description)
    priority = ['basename', 'gsm', 'title', 'description', 'description_2', 'description_1']
    ordered_cols = [c for c in priority if c in meta.columns] + [c for c in meta.columns if c not in priority]
    for col in ordered_cols:
        s = meta[col].fillna('').astype(str).str.strip()
        candidates.append((col, {'column': col}, {}, s))
    # 2. Sentrix ID + position template
    lower = {c.casefold(): c for c in meta.columns}
    if 'sentrix_id' in lower and 'sentrix_position' in lower:
        c1, c2 = lower['sentrix_id'], lower['sentrix_position']
        s = meta[c1].fillna('').astype(str).str.strip() + '_' + meta[c2].fillna('').astype(str).str.strip()
        candidates.append((
            'array_id',
            {'column': 'array_id'},
            {'array_id': {'op': 'template', 'template': f'{{{c1}}}_{{{c2}}}'}},
            s,
        ))
    # 3. Leading integer donor ID in title (MESA pattern: 100001_peripheral_CD14)
    if 'title' in meta.columns:
        s = meta['title'].astype(str).str.extract(r'^(\d+)', expand=False).fillna('')
        if s.str.len().gt(0).all():
            candidates.append((
                'donor_id',
                {'column': 'donor_id'},
                {'donor_id': {'op': 'regex_extract', 'from': 'title', 'pattern': r'^(\d+)'}},
                s,
            ))

    best = None
    best_score = (-1.0, -1)
    for name, skey, derived, ser in candidates:
        matched = len(all_col_keys & set(ser))
        if matched == 0:
            continue
        frac = matched / max(1, len(all_col_keys))
        # Prefer unique keys and exact coverage
        unique_bonus = 1 if not ser[ser.isin(all_col_keys)].duplicated().any() else 0
        score = (frac, unique_bonus * 100000 + matched)
        if score > best_score:
            best_score = score
            best = (skey, derived, frac, ser)
    if best is None:
        raise OnboardUnsupportedError('Could not match matrix column headers to any GEO series_matrix metadata field')
    return best


def _infer_time_column(meta: pd.DataFrame) -> tuple[str, str, int]:
    """Return (column_name, time_type, n_missing)."""
    for col in meta.columns:
        if re.match(r'^age(?:$|[\s_(\[]|at)', col, re.I):
            num = pd.to_numeric(meta[col], errors='coerce')
            if num.notna().sum() >= max(1, len(meta) // 2):
                return col, 'numeric', int(num.isna().sum())
            return col, 'categorical', int(meta[col].astype(str).isin(NULL_TOKENS).sum())
    for col in meta.columns:
        if re.search(r'(stage|time|day|week|passage)', col, re.I):
            return col, 'categorical', int(meta[col].astype(str).isin(NULL_TOKENS).sum())
    return 'age', 'numeric', len(meta)


def _infer_replicate_column(meta: pd.DataFrame, derived: dict) -> tuple[str, bool]:
    """Return (column_name, is_explicit_donor_id)."""
    if 'donor_id' in derived:
        return 'donor_id', True
    for pat in (r'^individual[\s_-]*id$', r'^donor[\s_-]*id$', r'^subject[\s_-]*id$', r'^patient[\s_-]*id$'):
        for col in meta.columns:
            if re.match(pat, col, re.I):
                return col, True
    return 'gsm', False


def _suggest_chromatin(label: str, biosample_text: str, catalog: dict) -> tuple[str, str]:
    """Return (chromatin_asset_id, chromatin_match) heuristic for draft recipe (population label first, then biosample)."""
    assets = catalog['assets']
    rules = [
        (('cd14', 'monocyte'), 'roadmap_e029_hg19', 'exact'),
        (('cd19', 'b cell', 'b-cell', 'bcell'), 'roadmap_e032_hg19', 'exact'),
        (('cd4mem', 'memory cd4'), 'roadmap_e037_hg19', 'exact'),
        (('cd4nv', 'naive cd4'), 'roadmap_e038_hg19', 'exact'),
        (('cd4', 'cd8', 't cell', 't-cell'), 'roadmap_e034_hg19', 'subtype'),
        (('neun', 'sox10', 'irf8', 'cortex', 'neuron', 'glia', 'brain', 'oligodend'), 'roadmap_e073_hg19', 'tissue_proxy'),
        (('fibroblast',), 'roadmap_e055_hg19', 'tissue_proxy'),
        (('keratinocyte',), 'roadmap_e057_hg19', 'tissue_proxy'),
        (('muscle',), 'roadmap_e107_hg19', 'tissue_proxy'),
    ]
    for hay in (label.casefold(), f'{label} {biosample_text}'.casefold()):
        for tokens, aid, match_kind in rules:
            if aid in assets and any(t in hay for t in tokens):
                return aid, match_kind
    return ('roadmap_e062_hg19' if 'roadmap_e062_hg19' in assets else next(
        aid for aid, e in assets.items() if e['kind'] == 'chromatin_segmentation'
    )), 'tissue_proxy'


def _infer_platform_assets(manifest: dict, meta: pd.DataFrame) -> tuple[str, str]:
    plats = []
    p_man = str(manifest.get('modality', {}).get('platform', ''))
    plats.extend(re.findall(r'GPL\d+', p_man))
    if 'platform_id' in meta.columns:
        plats.extend(meta['platform_id'].dropna().unique().tolist())
    for p in plats:
        if p in PLATFORM_ASSETS:
            return PLATFORM_ASSETS[p]
    assay = str(manifest.get('modality', {}).get('assay', '')).casefold()
    if 'epic' in assay:
        return 'zhou_epic_hg19', 'zhou_epic_mask_hg38'
    if '450' in assay:
        return 'illumina_450k_hg19', 'zhou_hm450_mask_hg38'
    raise OnboardUnsupportedError(
        f'Unsupported array platform {plats or assay!r}; Phase 1 supports Infinium 450K and EPIC. Use an explicit adapter.'
    )


def _find_population_column(meta: pd.DataFrame) -> str | None:
    preferred = ('cell type', 'cell_type', 'sample_type', 'celltype', 'fraction', 'population', 'source_name')
    lower = {c.casefold(): c for c in meta.columns}
    for cand in preferred:
        if cand in lower:
            col = lower[cand]
            nunique = meta[col].dropna().nunique()
            if 2 <= nunique <= 20:
                return col
    return None


def onboard_dataset(
    dataset_id: str,
    *,
    paths: PathConfig | None = None,
    out_path: str | Path | None = None,
    force: bool = False,
    write: bool = True,
) -> dict:
    """Inspect local manifest + data files and emit a Draft Dataset Recipe.

    Strictly read-only on ``data/``. Refuses to overwrite an existing recipe without ``force=True``.
    """
    cfg_paths = paths or load_paths()
    try:
        manifest = manifest_for_dataset(dataset_id, paths=cfg_paths)
    except ConfigError as e:
        raise OnboardMissingError(str(e)) from e
    catalog = load_reference_catalog(paths=cfg_paths)

    target = Path(out_path).resolve() if out_path else (cfg_paths.repo_root / RECIPES_REL / f'{dataset_id}.yaml')
    if write and target.exists() and not force:
        raise OnboardMissingError(f'Recipe already exists at {target}; pass --force to overwrite')

    # Validate modality
    modality = manifest.get('modality', {}).get('type')
    if modality != 'dna_methylation':
        raise OnboardUnsupportedError(
            f'{dataset_id}: modality {modality!r} is outside Phase 1 tabular DNA methylation DSL; use an explicit adapter.'
        )

    # Locate metadata (series matrix)
    meta_file_id = manifest.get('samples', {}).get('metadata_file')
    if not meta_file_id:
        meta_entries = [f for f in manifest['files'] if f.get('role') == 'metadata']
        meta_file_id = meta_entries[0]['id'] if meta_entries else None
    if not meta_file_id:
        raise OnboardMissingError(f'{dataset_id}: manifest declares no metadata file')
    meta_entry = next((f for f in manifest['files'] if f['id'] == meta_file_id), None)
    if meta_entry is None:
        raise OnboardMissingError(f'{dataset_id}: metadata file id {meta_file_id!r} not in manifest files')
    meta_path = resolve_file(manifest, meta_entry, cfg_paths)
    if not meta_path.is_file():
        raise OnboardMissingError(f'{dataset_id}: local metadata file missing at {meta_path}')

    # Locate processed tabular matrix files
    proc_entries = [f for f in manifest['files'] if f.get('role') == 'processed' and _is_tabular_file(f)]
    if not proc_entries:
        raise OnboardUnsupportedError(
            f'{dataset_id}: no processed tabular matrix files (.txt/.tsv/.csv[.gz]) in manifest; '
            f'raw IDATs or sequencing formats require an explicit adapter: module:fn.'
        )
    probed: list[tuple[dict, Path, dict]] = []
    for entry in proc_entries:
        p = resolve_file(manifest, entry, cfg_paths)
        if not p.is_file():
            raise OnboardMissingError(f'{dataset_id}: local matrix file {entry["id"]!r} missing at {p}')
        probed.append((entry, p, _probe_matrix_file(p)))

    meta = parse_geo_series_matrix(meta_path)
    probe_manifest_id, probe_mask_id = _infer_platform_assets(manifest, meta)

    all_col_keys: set[str] = set()
    for _, _, info in probed:
        all_col_keys.update(info['col_keys'])
    sample_key_spec, derived_fields, match_frac, key_series = _infer_sample_key(meta, all_col_keys)
    meta = meta.copy()
    meta['__sample_key__'] = key_series

    time_col, time_type, n_missing_time = _infer_time_column(meta)
    rep_col, explicit_donor = _infer_replicate_column(meta, derived_fields)

    biosample_text = ' '.join(str(manifest.get('biosample', {}).get(k, '')) for k in ('tissue', 'cell_type'))
    pop_col = _find_population_column(meta)
    unresolved: list[dict[str, str]] = []
    populations: dict[str, dict[str, Any]] = {}

    if len(probed) > 1:
        # Multi-file dataset (e.g. GSE131989): pair each file with a population value when possible
        for entry, _, info in probed:
            fkeys = set(info['col_keys'])
            sub_meta = meta[meta['__sample_key__'].isin(fkeys)]
            pop_name = entry['id'].removeprefix('processed_')
            pop_filter = None
            if pop_col and not sub_meta.empty and sub_meta[pop_col].nunique() == 1:
                val = str(sub_meta[pop_col].iloc[0])
                pop_name = val
                pop_filter = {'column': pop_col, 'equals': val}
            chrom_id, cmatch = _suggest_chromatin(pop_name, biosample_text, catalog)
            spec: dict[str, Any] = {
                'description': f'Draft population inferred from {entry["path"]} (confirm cell-type identity).',
                'matrix_file': entry['id'],
                'chromatin': chrom_id,
                'chromatin_match': cmatch,
            }
            if pop_filter:
                spec['filter'] = pop_filter
            populations[pop_name] = spec
            unresolved.append({
                'field': f'populations.{pop_name}.chromatin',
                'reason': f'Draft assigned {chrom_id} ({cmatch}); confirm biological epigenome match before verifying.',
            })
    elif pop_col:
        # Single shared matrix with multiple populations (e.g. GSE279509)
        entry, _, _ = probed[0]
        for val, grp in meta.groupby(pop_col, sort=True):
            pname = str(val)
            chrom_id, cmatch = _suggest_chromatin(pname, biosample_text, catalog)
            populations[pname] = {
                'description': f'Draft population for {pop_col}={pname!r} (n={len(grp)} GEO samples; confirm inclusion vs excluded_populations).',
                'filter': {'column': pop_col, 'equals': pname},
                'chromatin': chrom_id,
                'chromatin_match': cmatch,
            }
            if BULK_POP_RE.search(pname):
                unresolved.append({
                    'field': f'populations.{pname}',
                    'reason': f'Name {pname!r} looks like an unsorted bulk or marker-negative fraction; confirm whether to move to excluded_populations.',
                })
        unresolved.append({
            'field': 'populations.*.chromatin',
            'reason': 'Confirm chromatin Reference Asset and chromatin_match (exact vs tissue_proxy) for each retained population.',
        })
    else:
        # Single file, single population (e.g. GSE56046)
        entry, _, _ = probed[0]
        cell_label = str(manifest.get('biosample', {}).get('cell_type', 'all'))
        pop_name = 'CD14' if 'cd14' in cell_label.casefold() else 'all'
        chrom_id, cmatch = _suggest_chromatin(pop_name, biosample_text, catalog)
        populations[pop_name] = {
            'description': f'Draft population inferred from biosample ({cell_label}).',
            'chromatin': chrom_id,
            'chromatin_match': cmatch,
        }
        unresolved.append({
            'field': f'populations.{pop_name}.chromatin',
            'reason': f'Draft assigned {chrom_id} ({cmatch}); confirm epigenome match before verifying.',
        })

    # Semantic unresolved checks
    unresolved.append({
        'field': 'metadata.replicate.column',
        'reason': (
            f'Draft inferred replicate_id={rep_col!r} from donor/title identifier; confirm biological-replicate independence.'
            if explicit_donor
            else 'No explicit donor ID detected; defaulted replicate_id to GSM. Confirm whether samples share donors across subsets.'
        ),
    })
    if n_missing_time > 0:
        unresolved.append({
            'field': 'metadata.time.drop_missing_time',
            'reason': f'{n_missing_time} GEO sample(s) have missing/non-numeric {time_col!r}; confirm drop_missing_time policy or explicit exclusions.',
        })
    # Check duplicate replicates (within population if pop_col exists, else overall)
    group_cols = [pop_col, rep_col] if (pop_col and rep_col in meta.columns) else ([rep_col] if rep_col in meta.columns else [])
    if group_cols and meta.duplicated(group_cols).any():
        n_dup_groups = int(meta[meta.duplicated(group_cols, keep=False)].groupby(group_cols).ngroups)
        unresolved.append({
            'field': 'metadata.replicate.duplicate_policy',
            'reason': f'Detected {n_dup_groups} repeated Biological Replicate group(s) (and possible metadata contradictions); inspect with "itoa audit {dataset_id}" and set explicit policy/exclusions.',
        })
    # Check disease/condition code columns
    code_cols = [c for c in meta.columns if re.search(r'(subjecttype|disease|diagnosis|status|group|condition)', c, re.I)]
    if code_cols:
        unresolved.append({
            'field': 'metadata.derived_fields',
            'reason': f'Condition/disease column(s) detected ({code_cols}); confirm coding and add declarative metadata assertions if coded numerically.',
        })
    # Check absent GEO samples
    absent_total = int((~meta['__sample_key__'].isin(all_col_keys)).sum())
    if absent_total > 0:
        unresolved.append({
            'field': 'matrix.expected_absent_title_pattern',
            'reason': f'{absent_total} GEO sample(s) are absent from local processed matrix files; inspect titles and confirm expected exclusion pattern.',
        })

    # Shared matrix block from first probed file
    first_entry, _, first_info = probed[0]
    matrix_block: dict[str, Any] = {
        'delimiter': first_info['delimiter'],
        'quotechar': first_info['quotechar'],
        'probe_column': first_info['probe_column'],
        'scale': first_info['scale'],
        'storage_dtype': 'float64',
        'missingness': 'complete_case',
        'autosomal_cg_only': True,
    }
    if len(probed) == 1:
        matrix_block['file'] = first_entry['id']
    if first_info['value_suffix']:
        matrix_block['value_suffix'] = first_info['value_suffix']
    if first_info['detection_suffix']:
        matrix_block['detection_suffix'] = first_info['detection_suffix']

    # Detect declared derived beta_v1 cache in manifest
    file_ids = {f['id'] for f in manifest['files']}
    if {'beta_cache_beta', 'beta_cache_probe_ids', 'beta_cache_samples'} <= file_ids:
        bcache = {
            'beta': 'beta_cache_beta',
            'probe_ids': 'beta_cache_probe_ids',
            'samples': 'beta_cache_samples',
            'prefer': False,
        }
        if 'beta_cache_det_fail' in file_ids:
            bcache['det_fail'] = 'beta_cache_det_fail'
        if 'beta_cache_det_max' in file_ids:
            bcache['det_max'] = 'beta_cache_det_max'
        matrix_block['beta_cache'] = bcache

    metadata_block: dict[str, Any] = {
        'source': meta_file_id,
        'format': 'geo_series_matrix',
        'sample_key': sample_key_spec,
        'time': {
            'column': time_col,
            'type': time_type,
            'drop_missing_time': False,
        },
        'replicate': {
            'column': rep_col,
            'duplicate_policy': 'error',
            'consistency_columns': ['time'] + ([c for c in meta.columns if c.casefold() in ('sex', 'gender')][:1]),
        },
    }
    if derived_fields:
        metadata_block['derived_fields'] = derived_fields

    recipe: dict[str, Any] = {
        'schema': SCHEMA_ID,
        'dataset': dataset_id,
        'review': {
            'status': 'draft',
            'notes': f'Auto-generated draft from local files by itoa onboard; run "itoa audit {dataset_id}" and confirm all unresolved items.',
        },
        'unresolved': unresolved,
        'metadata': metadata_block,
        'matrix': matrix_block,
        'annotations': {
            'probe_manifest': probe_manifest_id,
            'probe_mask': probe_mask_id,
            'compartment_preset': 'roadmap_15state_standard',
        },
        'default_population': next(iter(populations)),
        'populations': populations,
    }

    if write:
        target.parent.mkdir(parents=True, exist_ok=True)
        header_comment = (
            f'# Draft Dataset Recipe for {dataset_id} (generated locally by itoa onboard).\n'
            f'# Review every item under "unresolved:", verify with "python -m itoa.cli audit {dataset_id}",\n'
            f'# then set review.status: verified (with reviewed_by, reviewed_at, notes) and clear unresolved.\n'
        )
        target.write_text(header_comment + yaml.safe_dump(recipe, sort_keys=False, width=110))

    return dict(
        dataset=dataset_id,
        recipe_path=str(target),
        written=write,
        status='draft',
        populations=list(populations),
        n_geo_samples=int(len(meta)),
        n_matrix_files=len(probed),
        sample_key_match_fraction=round(match_frac, 4),
        inferred_scale=first_info['scale'],
        inferred_delimiter=first_info['delimiter'],
        unresolved_count=len(unresolved),
        recipe=recipe,
    )
