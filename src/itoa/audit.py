"""Data Audit: pre-analysis data and metadata integrity gate (I/O and QA only; zero ITOA scientific metrics).

``itoa audit <dataset>`` inspects a dataset's Dataset Manifest, Dataset Recipe (draft or verified), Reference
Assets, sample metadata, and matrix values. By default it performs a full column-pruned streaming scan over the
selected Population(s) so missingness, [0, 1] bounds, duplicate probes, manifest overlap, Probe Mask flags,
Chromatin Compartment counts, and technical-replicate pair agreement are exact. Passing ``--metadata-only``
skips the matrix pass and stamps ``matrix_checked: false`` and status ``PARTIAL``.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from .io.annotations import (
    attach_probe_mask,
    chromhmm_bed,
    load_probe_manifest,
    map_chromatin_compartments,
    zhou_mask,
)
from .manifests import file_entry, resolve_file
from .paths import ConfigError, PathConfig, load_paths
from .provenance import portable_path, write_json_strict
from .recipes import (
    NULL_TOKENS,
    RecipeError,
    _apply_filter,
    _load_idat_tar_matrix,
    _match_idat_tar_members,
    _match_matrix_columns,
    _parse_delimiter,
    _run_metadata_assertions,
    evaluate_sample_integrity,
    load_metadata_table,
    load_recipe,
    locate_matrix_table_start,
    manifest_for_dataset,
    metadata_source_ids,
    read_matrix_header,
    validate_recipe,
)
from .references import (
    ReferenceAssetError,
    check_asset,
    get_compartment_preset,
    load_reference_catalog,
    resolve_asset,
)

SMALL_POPULATION_WARN = 20
HIGH_MISSING_PROBE_WARN = 0.05
HIGH_MASK_GENERAL_WARN = 0.15


def _add(checks: list[dict], check_id: str, category: str, status: str, detail: str, **metrics) -> None:
    rec = {'id': check_id, 'category': category, 'status': status, 'detail': detail}
    if metrics:
        rec['metrics'] = metrics
    checks.append(rec)


def _scan_matrix_for_audit(
    path: Path,
    header: list[str],
    probe_idx: int,
    selected_cols: list[str],
    *,
    delimiter: str,
    quotechar: str,
    scale: str,
    storage_dtype: str,
    detection_map: dict[str, str],
    detection_threshold: float | None,
    features_all: pd.DataFrame,
    missingness: str,
    clean_duplicate_groups: list[dict],
    kept_samples: pd.DataFrame,
    matrix_format: str = 'tabular',
) -> dict:
    """Full column-pruned streaming audit pass; collects exact counts without aborting on first anomaly."""
    dtype = np.float32 if storage_dtype == 'float32' else np.float64
    det_cols = [detection_map[c] for c in selected_cols if c in detection_map] if detection_threshold is not None else []
    # Disambiguate repeated unused GenomeStudio header columns (matching recipes._stream_tabular_matrix)
    seen_hdr: dict[str, int] = {}
    safe_names: list[str] = []
    for i, h in enumerate(header):
        if i == probe_idx:
            safe_names.append('__probe_id__')
        else:
            cnt = seen_hdr.get(h, 0)
            seen_hdr[h] = cnt + 1
            safe_names.append(h if cnt == 0 else f'__dup_{i}__{h}')
    probe_col_name = '__probe_id__'
    include_cols = [probe_col_name] + list(selected_cols) + list(det_cols)

    # Track technical replicate pairs for within-donor correlation/MAE diagnostics
    col_pos = {c: i for i, c in enumerate(selected_cols)}
    dup_pair_accum: list[dict] = []
    for grp in clean_duplicate_groups:
        sids = grp['sample_ids']
        mcols = [str(kept_samples.loc[s, 'matrix_column']) for s in sids]
        for a in range(len(sids)):
            for b in range(a + 1, len(sids)):
                dup_pair_accum.append({
                    'replicate_id': grp['replicate_id'],
                    'sample_a': sids[a],
                    'sample_b': sids[b],
                    'idx_a': col_pos[mcols[a]],
                    'idx_b': col_pos[mcols[b]],
                    'n': 0,
                    'sum_a': 0.0,
                    'sum_b': 0.0,
                    'sum_aa': 0.0,
                    'sum_bb': 0.0,
                    'sum_ab': 0.0,
                    'sum_abs_diff': 0.0,
                })

    seen_probes: set[str] = set()
    kept_ids: list[str] = []
    stats = dict(
        reader='pyarrow',
        matrix_probes=0,
        duplicate_probe_ids=0,
        non_cg_probes=0,
        inf_values=0,
        out_of_bounds_values=0,
        detection_oob_values=0,
        nan_values_raw=0,
        detection_masked_values=0,
        probes_with_missing=0,
        probes_unmapped_to_manifest=0,
        retained_probes=0,
        min_value=None,
        max_value=None,
    )
    vmin = float('inf')
    vmax = float('-inf')

    def process_chunk(names_arr: np.ndarray, val_mat: np.ndarray, det_mat: np.ndarray | None):
        nonlocal vmin, vmax
        n_rows = len(names_arr)
        stats['matrix_probes'] += n_rows
        uniq = set(names_arr.tolist())
        dup_within = n_rows - len(uniq)
        dup_prev = len(seen_probes.intersection(uniq))
        stats['duplicate_probe_ids'] += dup_within + dup_prev
        seen_probes.update(uniq)

        stats['non_cg_probes'] += int(sum(not s.startswith('cg') for s in names_arr))
        x = val_mat.astype(dtype, copy=False)
        n_inf = int(np.isinf(x).sum())
        stats['inf_values'] += n_inf
        finite = np.isfinite(x)
        stats['nan_values_raw'] += int(np.isnan(x).sum())

        if scale == 'm':
            if dtype == np.float32:
                b = expit(x * np.float32(np.log(2)))
            else:
                b = expit(x * np.float64(np.log(2)))
            b[~finite] = np.nan
        else:
            b = x.copy()
            oob = finite & ((b < 0) | (b > 1))
            stats['out_of_bounds_values'] += int(oob.sum())

        fin_b = np.isfinite(b)
        if fin_b.any():
            cmin = float(b[fin_b].min())
            cmax = float(b[fin_b].max())
            if cmin < vmin:
                vmin = cmin
            if cmax > vmax:
                vmax = cmax

        if det_mat is not None and detection_threshold is not None:
            pv = det_mat.astype(np.float64, copy=False)
            pfin = np.isfinite(pv)
            stats['detection_oob_values'] += int((pfin & ((pv < 0) | (pv > 1))).sum())
            fail = (~pfin) | (pv > detection_threshold)
            stats['detection_masked_values'] += int(fail.sum())
            b = b.copy()
            b[fail] = np.nan

        row_complete = np.isfinite(b).all(axis=1)
        stats['probes_with_missing'] += int((~row_complete).sum())
        in_manifest = features_all.index.get_indexer(names_arr) >= 0
        stats['probes_unmapped_to_manifest'] += int((~in_manifest).sum())

        keep = in_manifest & (row_complete if missingness == 'complete_case' else True)
        if keep.any():
            kept_ids.extend(names_arr[keep].tolist())
            if dup_pair_accum:
                bk = b[keep].astype(np.float64, copy=False)
                for acc in dup_pair_accum:
                    va = bk[:, acc['idx_a']]
                    vb = bk[:, acc['idx_b']]
                    fin = np.isfinite(va) & np.isfinite(vb)
                    if fin.any():
                        aa, bb = va[fin], vb[fin]
                        acc['n'] += int(fin.sum())
                        acc['sum_a'] += float(aa.sum())
                        acc['sum_b'] += float(bb.sum())
                        acc['sum_aa'] += float((aa * aa).sum())
                        acc['sum_bb'] += float((bb * bb).sum())
                        acc['sum_ab'] += float((aa * bb).sum())
                        acc['sum_abs_diff'] += float(np.abs(aa - bb).sum())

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
        invalid_handler = (
            (lambda row: 'skip' if row.text.strip().startswith('!series_matrix_table_end') else 'error')
            if matrix_format == 'geo_series_matrix_table' else None
        )
        reader = pacsv.open_csv(
            pa.input_stream(str(path), compression='detect'),
            read_options=pacsv.ReadOptions(column_names=safe_names, skip_rows=skip_rows, block_size=1 << 25),
            parse_options=pacsv.ParseOptions(
                delimiter=delimiter,
                quote_char=quotechar if quotechar else False,
                invalid_row_handler=invalid_handler,
            ),
            convert_options=pacsv.ConvertOptions(
                include_columns=include_cols,
                column_types=col_types,
                null_values=list(NULL_TOKENS),
                strings_can_be_null=True,
            ),
        )
        for batch in reader:
            names_arr = np.asarray(batch.column(probe_col_name).to_pylist(), dtype=object)
            if matrix_format == 'geo_series_matrix_table':
                keep_row = np.array([isinstance(s, str) and not s.startswith('!') for s in names_arr], dtype=bool)
                if not keep_row.any():
                    continue
                if not keep_row.all():
                    names_arr = names_arr[keep_row]
                    val_mat = np.column_stack([batch.column(c).to_numpy(zero_copy_only=False)[keep_row] for c in selected_cols])
                    det_mat = (
                        np.column_stack([batch.column(c).to_numpy(zero_copy_only=False)[keep_row] for c in det_cols])
                        if det_cols else None
                    )
                    process_chunk(names_arr, val_mat, det_mat)
                    continue
            val_mat = np.column_stack([batch.column(c).to_numpy(zero_copy_only=False) for c in selected_cols])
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
            path, sep=delimiter, header=None, skiprows=skip_rows, names=idx_names, usecols=use_indices,
            dtype=dtypes, na_values=list(NULL_TOKENS), chunksize=20000,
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
    stats['min_value'] = None if vmin == float('inf') else round(vmin, 6)
    stats['max_value'] = None if vmax == float('-inf') else round(vmax, 6)

    # Finalize pairwise replicate statistics
    replicate_pairs = []
    for acc in dup_pair_accum:
        n = acc['n']
        if n >= 2:
            num = n * acc['sum_ab'] - acc['sum_a'] * acc['sum_b']
            den_a = n * acc['sum_aa'] - acc['sum_a'] ** 2
            den_b = n * acc['sum_bb'] - acc['sum_b'] ** 2
            r = float(num / np.sqrt(max(den_a * den_b, 1e-30))) if den_a > 0 and den_b > 0 else float('nan')
            mae = float(acc['sum_abs_diff'] / n)
        else:
            r, mae = float('nan'), float('nan')
        replicate_pairs.append({
            'replicate_id': acc['replicate_id'],
            'sample_a': acc['sample_a'],
            'sample_b': acc['sample_b'],
            'n_probes': n,
            'pearson_r': None if not np.isfinite(r) else round(r, 6),
            'mae': None if not np.isfinite(mae) else round(mae, 6),
        })

    # Compartment & mask breakdown on retained probes
    retained_features = features_all.loc[kept_ids] if kept_ids else features_all.iloc[0:0]
    compartments = {str(k): int(v) for k, v in retained_features['region'].value_counts().to_dict().items()}
    masks = {}
    for col in ('mask_general', 'mask_snp_common'):
        if col in retained_features.columns:
            cnt = int(retained_features[col].sum())
            masks[col] = {'count': cnt, 'fraction': round(cnt / max(1, len(retained_features)), 5)}

    return dict(
        stats=stats,
        compartments=compartments,
        masks=masks,
        replicate_pairs=replicate_pairs,
    )


def _scan_beta_cache_for_audit(
    manifest: dict,
    bcache_cfg: dict,
    paths: PathConfig,
    selected_keys: list[str],
    *,
    storage_dtype: str,
    features_all: pd.DataFrame,
    missingness: str,
) -> dict | None:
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
    in_manifest = features_all.index.get_indexer(probe_ids) >= 0
    cand_idx = np.flatnonzero(in_manifest)
    sub = np.asarray(beta_mm[cand_idx][:, s_idx], dtype=dtype)
    n_inf = int(np.isinf(sub).sum())
    finite = np.isfinite(sub)
    oob = int((finite & ((sub < 0) | (sub > 1))).sum())
    row_complete = finite.all(axis=1)
    keep_sub = row_complete if missingness == 'complete_case' else np.ones(len(cand_idx), dtype=bool)
    kept_ids = probe_ids[cand_idx[keep_sub]].tolist()
    retained_features = features_all.loc[kept_ids] if kept_ids else features_all.iloc[0:0]
    compartments = {str(k): int(v) for k, v in retained_features['region'].value_counts().to_dict().items()}
    masks = {}
    for col in ('mask_general', 'mask_snp_common'):
        if col in retained_features.columns:
            cnt = int(retained_features[col].sum())
            masks[col] = {'count': cnt, 'fraction': round(cnt / max(1, len(retained_features)), 5)}
    stats = dict(
        reader='beta_cache',
        cache_path=portable_path(beta_p, [('', paths.repo_root), ('<data_root>', paths.data_root)]),
        matrix_probes=int(len(probe_ids)),
        duplicate_probe_ids=int(len(probe_ids) - len(set(probe_ids.tolist()))),
        non_cg_probes=int(sum(not s.startswith('cg') for s in probe_ids)),
        inf_values=n_inf,
        out_of_bounds_values=oob,
        detection_oob_values=0,
        nan_values_raw=int(np.isnan(sub).sum()),
        detection_masked_values=0,
        probes_with_missing=int((~row_complete).sum()),
        probes_unmapped_to_manifest=int((~in_manifest).sum()),
        retained_probes=len(kept_ids),
        min_value=round(float(sub[finite].min()), 6) if finite.any() else None,
        max_value=round(float(sub[finite].max()), 6) if finite.any() else None,
    )
    return dict(stats=stats, compartments=compartments, masks=masks, replicate_pairs=[])


def _summarize_covariates(samples: pd.DataFrame) -> tuple[dict, list[str]]:
    summary: dict[str, Any] = {}
    warnings: list[str] = []
    if 'time' in samples.columns:
        t = pd.to_numeric(samples['time'], errors='coerce').dropna()
        if len(t):
            summary['time'] = {
                'n': int(len(t)),
                'min': round(float(t.min()), 3),
                'median': round(float(t.median()), 3),
                'max': round(float(t.max()), 3),
                'sd': round(float(t.std(ddof=1)), 3) if len(t) > 1 else 0.0,
            }
    skip = {'gsm', 'title', 'source_name', 'platform_id', 'replicate_id', 'time', 'matrix_column',
            '__sample_key__', 'basename', 'array_id', 'sentrix_id', 'sentrix_position', 'sample_well', 'well', 'donor_id'}
    for col in samples.columns:
        if col in skip or col.startswith('description'):
            continue
        vc = samples[col].dropna().astype(str).value_counts()
        if 1 < len(vc) <= 25:
            summary[col] = {str(k): int(v) for k, v in vc.to_dict().items()}
            singletons = [str(k) for k, v in vc.items() if v == 1]
            if singletons and any(tok in col.casefold() for tok in ('plate', 'batch', 'chip', 'slide')):
                warnings.append(f'batch column {col!r} has singleton level(s) {singletons[:5]} (unit-leverage risk for HC3)')
    return summary, warnings


def _overall_verdict(checks: list[dict], *, matrix_checked: bool) -> str:
    statuses = {c['status'] for c in checks}
    if 'FAIL' in statuses:
        return 'FAIL'
    if not matrix_checked:
        return 'PARTIAL'
    if 'WARN' in statuses:
        return 'WARN'
    return 'PASS'


def audit_dataset(
    dataset_or_path: str | Path,
    *,
    population: str | None = None,
    paths: PathConfig | None = None,
    metadata_only: bool = False,
    use_cache: bool | None = None,
) -> dict:
    """Run a Data Audit over one or all Populations of a dataset using its Manifest, Recipe, and Reference Assets."""
    cfg_paths = paths or load_paths()
    recipe, rpath = load_recipe(dataset_or_path, paths=cfg_paths)
    ds_id = recipe.get('dataset', Path(dataset_or_path).stem)
    manifest = manifest_for_dataset(ds_id, paths=cfg_paths)
    catalog = load_reference_catalog(paths=cfg_paths)

    roots = [('', cfg_paths.repo_root), ('<data_root>', cfg_paths.data_root)]
    if cfg_paths.external_root is not None:
        roots.append(('<external_root>', cfg_paths.external_root))
    recipe_rel = portable_path(rpath, roots)

    global_checks: list[dict] = []
    schema_errs = validate_recipe(recipe, manifest=manifest, catalog=catalog)
    if schema_errs:
        _add(global_checks, 'recipe_schema', 'configuration', 'FAIL', '; '.join(schema_errs), errors=schema_errs)
        return dict(
            dataset=ds_id,
            recipe_path=recipe_rel,
            review_status=recipe.get('review', {}).get('status', 'unknown'),
            audited_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
            matrix_checked=not metadata_only,
            status='FAIL',
            exit_code=1,
            global_checks=global_checks,
            populations={},
            excluded_populations=recipe.get('excluded_populations') or {},
            note='Data Audit inspects data and metadata integrity only; zero ITOA scientific metrics are computed.',
        )
    _add(global_checks, 'recipe_schema', 'configuration', 'PASS', 'Dataset Recipe schema and asset references valid')

    review_status = recipe['review']['status']
    unresolved = recipe.get('unresolved') or []
    if review_status != 'verified' or unresolved:
        _add(
            global_checks, 'recipe_review', 'configuration', 'WARN',
            f'Recipe status is {review_status!r} with {len(unresolved)} unresolved item(s); blocked from analysis until verified',
            review_status=review_status, unresolved_count=len(unresolved), unresolved=unresolved,
        )
    else:
        _add(
            global_checks, 'recipe_review', 'configuration', 'PASS',
            f'Verified by {recipe["review"].get("reviewed_by")} on {recipe["review"].get("reviewed_at")}',
        )

    # Check shared Reference Assets (probe manifest + optional probe mask)
    ann_cfg = recipe['annotations']
    mat_cfg = recipe['matrix']
    pm_id = ann_cfg['probe_manifest']
    pm_chk = check_asset(catalog, pm_id, cfg_paths, checksums='all')
    if pm_chk['status'] in ('missing', 'mismatch', 'invalid'):
        _add(global_checks, 'probe_manifest_asset', 'reference_asset', 'FAIL', f'{pm_id}: {pm_chk["detail"]}')
    else:
        _add(global_checks, 'probe_manifest_asset', 'reference_asset', 'PASS', f'{pm_id} ({pm_chk["genome_build"]}): {pm_chk["status"]}')

    mask_id = ann_cfg.get('probe_mask')
    mask_df = None
    if mask_id:
        mk_chk = check_asset(catalog, mask_id, cfg_paths, checksums='all')
        if mk_chk['status'] in ('missing', 'mismatch', 'invalid'):
            _add(global_checks, 'probe_mask_asset', 'reference_asset', 'FAIL', f'{mask_id}: {mk_chk["detail"]}')
        else:
            _add(global_checks, 'probe_mask_asset', 'reference_asset', 'PASS', f'{mask_id} (keyed by probe_id): {mk_chk["status"]}')

    # Metadata file check & parse (supports single source or list of sources)
    meta_missing = False
    meta_desc: list[str] = []
    for sid in metadata_source_ids(recipe):
        meta_entry = file_entry(manifest, sid)
        meta_path = resolve_file(manifest, meta_entry, cfg_paths)
        if not meta_path.is_file():
            _add(global_checks, f'metadata_file_{sid}', 'input', 'FAIL', f'Missing metadata file {meta_path}')
            meta_missing = True
        elif meta_entry.get('bytes') is not None and meta_path.stat().st_size != meta_entry['bytes']:
            _add(global_checks, f'metadata_file_{sid}', 'input', 'FAIL',
                 f'Metadata byte size {meta_path.stat().st_size} != manifest {meta_entry["bytes"]}')
        else:
            meta_desc.append(f'{meta_path.name} ({meta_path.stat().st_size:,} bytes)')
    if meta_missing:
        return dict(
            dataset=ds_id, recipe_path=recipe_rel, review_status=review_status,
            audited_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
            matrix_checked=not metadata_only, status='FAIL', exit_code=1,
            global_checks=global_checks, populations={}, excluded_populations=recipe.get('excluded_populations') or {},
            note='Data Audit inspects data and metadata integrity only; zero ITOA scientific metrics are computed.',
        )
    if meta_desc:
        _add(global_checks, 'metadata_file', 'input', 'PASS', '; '.join(meta_desc))

    full_meta = load_metadata_table(recipe, manifest, cfg_paths)

    # Cache loaded probe manifests/masks by (pm_id, mask_id) across populations
    probe_cache: dict[tuple[str, str | None], tuple[pd.DataFrame, int, str]] = {}

    def _get_base_probes(eff_pm_id: str, eff_mask_id: str | None) -> tuple[pd.DataFrame | None, int, str]:
        key = (eff_pm_id, eff_mask_id)
        if key in probe_cache:
            return probe_cache[key]
        chk = check_asset(catalog, eff_pm_id, cfg_paths, checksums='all')
        if chk['status'] in ('missing', 'mismatch', 'invalid'):
            return None, 0, ''
        pm_e, pm_p = resolve_asset(catalog, eff_pm_id, cfg_paths)
        bp, pb_base, pb_build = load_probe_manifest(
            pm_e, pm_p, autosomal_cg_only=bool(mat_cfg.get('autosomal_cg_only', True))
        )
        if eff_mask_id:
            _, mk_p = resolve_asset(catalog, eff_mask_id, cfg_paths)
            if mk_p.is_file():
                bp = attach_probe_mask(bp, zhou_mask(mk_p))
        probe_cache[key] = (bp, pb_base, pb_build)
        return bp, pb_base, pb_build

    if not metadata_only and pm_chk['status'] not in ('missing', 'mismatch', 'invalid'):
        _get_base_probes(pm_id, mask_id)

    regions = (
        {str(k): list(v) for k, v in ann_cfg['regions'].items()}
        if ann_cfg.get('regions')
        else get_compartment_preset(catalog, ann_cfg['compartment_preset'])
    )

    # Excluded populations accounting
    excluded_summary = {}
    excluded_keys: set[str] = set()
    for ename, espec in (recipe.get('excluded_populations') or {}).items():
        if espec.get('filter'):
            sub = full_meta[_apply_filter(full_meta, espec['filter'])]
            excluded_keys |= set(sub['__sample_key__'].astype(str))
            excluded_summary[ename] = {'n_geo_samples': int(len(sub)), 'reason': espec['reason']}
        else:
            excluded_summary[ename] = {'n_geo_samples': 0, 'reason': espec['reason']}

    target_pops = [population] if population is not None else list(recipe['populations'])
    for p in target_pops:
        if p not in recipe['populations']:
            raise RecipeError(f'{ds_id}: unknown population {p!r}; available: {sorted(recipe["populations"])}')

    pop_reports: dict[str, dict] = {}
    for pname in target_pops:
        pspec = recipe['populations'][pname]
        checks: list[dict] = []

        # Chromatin asset check
        ch_id = pspec['chromatin']
        ch_chk = check_asset(catalog, ch_id, cfg_paths, checksums='all')
        if ch_chk['status'] in ('missing', 'mismatch', 'invalid'):
            _add(checks, 'chromatin_asset', 'reference_asset', 'FAIL', f'{ch_id}: {ch_chk["detail"]}')
        else:
            _add(checks, 'chromatin_asset', 'reference_asset', 'PASS', f'{ch_id} ({ch_chk["genome_build"]}): {ch_chk["status"]}')

        cmatch = pspec.get('chromatin_match', 'exact')
        if cmatch == 'exact':
            _add(checks, 'chromatin_match', 'annotation', 'PASS', f'{ch_id} matches population cell type directly')
        else:
            note = pspec.get('chromatin_notes') or f'{ch_id} is a {cmatch} match for {pname}'
            _add(checks, 'chromatin_match', 'annotation', 'WARN', note, chromatin_match=cmatch, chromatin=ch_id)

        # Population metadata subset & assertions
        meta_pop = full_meta[_apply_filter(full_meta, pspec.get('filter'))].copy()
        if meta_pop.empty:
            _add(checks, 'population_metadata', 'metadata', 'FAIL', 'Population filter matched 0 GEO samples')
            pop_reports[pname] = {'status': 'FAIL', 'matrix_checked': not metadata_only, 'checks': checks}
            continue
        try:
            a_res = _run_metadata_assertions(meta_pop, recipe['metadata'].get('assertions') or [])
            _add(checks, 'metadata_assertions', 'metadata', 'PASS',
                 f'{len(a_res)} declarative assertion(s) passed' if a_res else 'No declarative metadata assertions configured')
        except RecipeError as e:
            _add(checks, 'metadata_assertions', 'metadata', 'FAIL', str(e))

        # Matrix file check & column matching
        mfile_id = pspec.get('matrix_file') or mat_cfg['file']
        mentry = file_entry(manifest, mfile_id)
        mpath = resolve_file(manifest, mentry, cfg_paths)
        if not mpath.is_file():
            _add(checks, 'matrix_file', 'input', 'FAIL', f'Missing matrix file {mpath}')
            pop_reports[pname] = {'status': 'FAIL', 'matrix_checked': not metadata_only, 'checks': checks}
            continue
        if mentry.get('bytes') is not None and mpath.stat().st_size != mentry['bytes']:
            _add(checks, 'matrix_file', 'input', 'FAIL',
                 f'Matrix byte size {mpath.stat().st_size} != manifest {mentry["bytes"]}')
        else:
            _add(checks, 'matrix_file', 'input', 'PASS', f'{mpath.name} ({mpath.stat().st_size:,} bytes)')

        delimiter = _parse_delimiter(mat_cfg.get('delimiter', '\t'))
        quotechar = mat_cfg.get('quotechar', '"')
        value_suffix = mat_cfg.get('value_suffix') or ''
        detection_suffix = mat_cfg.get('detection_suffix') or ''
        expected_absent_pat = pspec.get('expected_absent_title_pattern', mat_cfg.get('expected_absent_title_pattern'))

        other_pop_keys: set[str] = set()
        for oname, ospec in recipe['populations'].items():
            if oname != pname and (ospec.get('matrix_file') or mat_cfg.get('file')) == mfile_id and ospec.get('filter'):
                other_pop_keys |= set(full_meta.loc[_apply_filter(full_meta, ospec['filter']), '__sample_key__'].astype(str))

        matrix_format = mat_cfg.get('format', 'tabular')
        header = None
        if matrix_format == 'idat_tar':
            match = _match_idat_tar_members(
                mpath,
                meta_pop,
                manifest_member=mat_cfg.get('idat_manifest_member'),
                expected_absent_title_pattern=expected_absent_pat,
            )
        else:
            header = read_matrix_header(mpath, delimiter=delimiter, quotechar=quotechar, matrix_format=matrix_format)
            match = _match_matrix_columns(
                header, meta_pop,
                probe_col_spec=mat_cfg.get('probe_column', 0),
                value_suffix=value_suffix,
                detection_suffix=detection_suffix,
                expected_absent_title_pattern=expected_absent_pat,
            )
        unaccounted = [
            c for c in match['unmatched_cols']
            if (c[:-len(value_suffix)] if (value_suffix and c.endswith(value_suffix)) else c)
            not in (excluded_keys | other_pop_keys)
        ]
        allow_unmatched = bool(mat_cfg.get('allow_unmatched_matrix_columns', False))
        if not match['matched_cols']:
            _add(checks, 'column_matching', 'metadata', 'FAIL', '0 matrix columns matched population metadata')
        elif unaccounted and not allow_unmatched:
            _add(checks, 'column_matching', 'metadata', 'FAIL',
                 f'{len(unaccounted)} matrix column(s) have no metadata record (e.g. {unaccounted[:5]})',
                 matched=len(match['matched_cols']), unaccounted=unaccounted[:20])
        elif unaccounted and allow_unmatched:
            _add(checks, 'column_matching', 'metadata', 'WARN',
                 f'All {len(match["matched_cols"])} population samples matched; {len(unaccounted)} unmatched matrix column(s) '
                 f'ignored per documented allow_unmatched_matrix_columns ({mat_cfg.get("unmatched_matrix_columns_reason", "")})',
                 matched=len(match['matched_cols']), unaccounted_ignored=len(unaccounted))
        elif match['unexpected_absent_geo_samples']:
            _add(checks, 'column_matching', 'metadata', 'FAIL',
                 f'{len(match["unexpected_absent_geo_samples"])} GEO sample(s) absent from matrix without matching expected_absent_title_pattern',
                 matched=len(match['matched_cols']), unexpected_absent=match['unexpected_absent_geo_samples'])
        elif match['absent_geo_samples']:
            _add(checks, 'column_matching', 'metadata', 'WARN',
                 f'{len(match["matched_cols"])} matched; {len(match["absent_geo_samples"])} GEO sample(s) absent from matrix (all match documented exclusion pattern)',
                 matched=len(match['matched_cols']), absent=match['absent_geo_samples'])
        else:
            _add(checks, 'column_matching', 'metadata', 'PASS',
                 f'All {len(match["matched_cols"])} population samples matched 1-to-1 with matrix columns',
                 matched=len(match['matched_cols']))

        samples = meta_pop.loc[match['matched_meta_indices']].copy()
        samples.index = pd.Index(match['matched_keys'], name='sample_id')
        samples['matrix_column'] = match['matched_cols']

        # Missing time, explicit exclusions, contradictions, and clean duplicates
        integrity = evaluate_sample_integrity(samples, recipe, pspec)
        if integrity['excluded_replicates']:
            _add(checks, 'excluded_replicates', 'metadata', 'WARN',
                 f'{len(integrity["excluded_replicates"])} sample(s) excluded by explicit recipe rule',
                 excluded=integrity['excluded_replicates'])

        if integrity['unhandled_missing_time']:
            _add(checks, 'missing_time', 'metadata', 'FAIL',
                 f'{len(integrity["unhandled_missing_time"])} sample(s) have missing/non-numeric time and drop_missing_time is false',
                 samples=integrity['unhandled_missing_time'])
        elif integrity['dropped_missing_time']:
            _add(checks, 'missing_time', 'metadata', 'WARN',
                 f'{len(integrity["dropped_missing_time"])} sample(s) dropped for missing time per drop_missing_time=true',
                 samples=integrity['dropped_missing_time'])
        else:
            _add(checks, 'missing_time', 'metadata', 'PASS', 'All retained samples have valid time labels')

        if integrity['contradictions']:
            _add(checks, 'replicate_contradictions', 'metadata', 'FAIL',
                 f'{len(integrity["contradictions"])} Biological Replicate(s) have conflicting metadata within replicate_id',
                 contradictions=integrity['contradictions'])
        else:
            _add(checks, 'replicate_contradictions', 'metadata', 'PASS', 'No within-replicate metadata contradictions')

        dup_groups = integrity['clean_duplicate_groups']
        dup_policy = integrity['duplicate_policy']
        if dup_groups:
            if dup_policy == 'error':
                _add(checks, 'duplicate_replicates', 'metadata', 'FAIL',
                     f'{len(dup_groups)} repeated Biological Replicate(s) with duplicate_policy="error"',
                     groups=dup_groups)
            elif dup_policy == 'keep_raw':
                _add(checks, 'duplicate_replicates', 'metadata', 'WARN',
                     f'{len(dup_groups)} repeated Biological Replicate(s) kept unaggregated (duplicate_policy="keep_raw")',
                     groups=dup_groups)
            else:
                _add(checks, 'duplicate_replicates', 'metadata', 'PASS',
                     f'{len(dup_groups)} clean technical-replicate group(s) configured for float64 aggregate_mean',
                     groups=dup_groups)
        else:
            _add(checks, 'duplicate_replicates', 'metadata', 'PASS', 'All retained samples have unique replicate_id')

        kept_samples = integrity['samples']
        n_unique_rep = int(kept_samples['replicate_id'].nunique())
        cov_summary, cov_warns = _summarize_covariates(kept_samples)
        if n_unique_rep < SMALL_POPULATION_WARN:
            _add(checks, 'sample_size', 'metadata', 'WARN',
                 f'Small population: {n_unique_rep} unique Biological Replicates (< {SMALL_POPULATION_WARN})',
                 n_arrays=int(len(kept_samples)), n_replicates=n_unique_rep)
        else:
            _add(checks, 'sample_size', 'metadata', 'PASS',
                 f'{n_unique_rep} unique Biological Replicates ({len(kept_samples)} arrays before aggregation)',
                 n_arrays=int(len(kept_samples)), n_replicates=n_unique_rep)
        if cov_warns:
            _add(checks, 'covariate_balance', 'metadata', 'WARN', '; '.join(cov_warns), covariates=cov_summary)
        else:
            _add(checks, 'covariate_balance', 'metadata', 'PASS', 'No singleton batch levels detected', covariates=cov_summary)

        # Full matrix scan (unless --metadata-only)
        eff_pm_id = pspec.get('probe_manifest') or pm_id
        eff_mask_id = pspec.get('probe_mask') if 'probe_mask' in pspec else mask_id
        matrix_summary = None
        if not metadata_only and ch_chk['status'] not in ('missing', 'mismatch', 'invalid'):
            pop_base_probes, pop_pos_base, pop_probe_build = _get_base_probes(eff_pm_id, eff_mask_id)
        else:
            pop_base_probes, pop_pos_base, pop_probe_build = None, 0, ''
        if not metadata_only and pop_base_probes is not None and ch_chk['status'] not in ('missing', 'mismatch', 'invalid'):
            ch_entry, ch_path = resolve_asset(catalog, ch_id, cfg_paths)
            bed = chromhmm_bed(ch_path)
            features_pop = map_chromatin_compartments(
                pop_base_probes, bed,
                position_base=pop_pos_base, probe_assembly=pop_probe_build,
                interval_assembly=ch_entry['genome_build'], regions=regions,
            )
            unmapped_chrom = int(features_pop['state'].isna().sum())
            features_pop = features_pop[features_pop['state'].notna()].copy()

            bcache_cfg = mat_cfg.get('beta_cache')
            prefer_cache = (bool(bcache_cfg.get('prefer', False)) if bcache_cfg else False) if use_cache is None else bool(use_cache)
            scan = None
            if prefer_cache and bcache_cfg and mat_cfg.get('detection_threshold') is None and not dup_groups:
                scan = _scan_beta_cache_for_audit(
                    manifest, bcache_cfg, cfg_paths, kept_samples.index.tolist(),
                    storage_dtype=mat_cfg.get('storage_dtype', 'float64'),
                    features_all=features_pop, missingness=mat_cfg.get('missingness', 'complete_case'),
                )
            if scan is None and matrix_format == 'idat_tar':
                _, kept_ids_idat, st_idat, idat_qc_df = _load_idat_tar_matrix(
                    mpath,
                    match['manifest_member'],
                    kept_samples.index.tolist(),
                    match['matched_pairs'],
                    storage_dtype=mat_cfg.get('storage_dtype', 'float64'),
                    valid_probe_index=features_pop.index,
                    missingness=mat_cfg.get('missingness', 'complete_case'),
                    detection_threshold=mat_cfg.get('detection_threshold'),
                    min_beads=int(mat_cfg.get('min_beads', 3)),
                    beta_offset=float(mat_cfg.get('beta_offset', 100.0)),
                )
                ret_feat = features_pop.loc[kept_ids_idat] if kept_ids_idat else features_pop.iloc[0:0]
                comp_idat = {str(k): int(v) for k, v in ret_feat['region'].value_counts().to_dict().items()}
                masks_idat = {}
                for col in ('mask_general', 'mask_snp_common'):
                    if col in ret_feat.columns:
                        cnt = int(ret_feat[col].sum())
                        masks_idat[col] = {'count': cnt, 'fraction': round(cnt / max(1, len(ret_feat)), 5)}
                scan = dict(
                    stats=st_idat,
                    compartments=comp_idat,
                    masks=masks_idat,
                    replicate_pairs=[],
                    idat_inferred_sex=idat_qc_df['inferred_sex'].value_counts().to_dict(),
                )
            elif scan is None:
                scan = _scan_matrix_for_audit(
                    mpath, header, match['probe_idx'], kept_samples['matrix_column'].tolist(),
                    delimiter=delimiter, quotechar=quotechar,
                    scale=mat_cfg['scale'],
                    storage_dtype=mat_cfg.get('storage_dtype', 'float64'),
                    detection_map=match['detection_columns'],
                    detection_threshold=mat_cfg.get('detection_threshold'),
                    features_all=features_pop,
                    missingness=mat_cfg.get('missingness', 'complete_case'),
                    clean_duplicate_groups=dup_groups,
                    kept_samples=kept_samples,
                    matrix_format=matrix_format,
                )
            st = scan['stats']
            st['probes_unmapped_to_chromatin'] = unmapped_chrom
            matrix_summary = scan

            if st['duplicate_probe_ids'] > 0:
                _add(checks, 'matrix_probe_uniqueness', 'matrix', 'FAIL',
                     f'{st["duplicate_probe_ids"]} duplicate probe ID(s) in matrix')
            else:
                _add(checks, 'matrix_probe_uniqueness', 'matrix', 'PASS',
                     f'{st["matrix_probes"]:,} unique matrix probes scanned ({st["reader"]})')

            if st['inf_values'] > 0 or st['out_of_bounds_values'] > 0 or st['detection_oob_values'] > 0:
                _add(checks, 'matrix_scale_bounds', 'matrix', 'FAIL',
                     f'inf={st["inf_values"]}, out_of_bounds={st["out_of_bounds_values"]}, det_oob={st["detection_oob_values"]}',
                     min_value=st['min_value'], max_value=st['max_value'])
            else:
                _add(checks, 'matrix_scale_bounds', 'matrix', 'PASS',
                     f'All finite values within [0, 1] after {mat_cfg["scale"]} scaling (range {st["min_value"]}..{st["max_value"]})',
                     min_value=st['min_value'], max_value=st['max_value'])

            miss_frac = st['probes_with_missing'] / max(1, st['matrix_probes'])
            if st['probes_with_missing'] > 0:
                _add(checks, 'matrix_missingness', 'matrix', 'WARN',
                     f'{st["probes_with_missing"]:,} probe(s) ({miss_frac:.2%}) have >=1 missing value '
                     f'({st["nan_values_raw"]:,} raw NaNs; policy={mat_cfg.get("missingness", "complete_case")})',
                     probes_with_missing=st['probes_with_missing'], nan_values_raw=st['nan_values_raw'])
            else:
                _add(checks, 'matrix_missingness', 'matrix', 'PASS', '0 missing values across all matrix probes')

            ret_frac = st['retained_probes'] / max(1, st['matrix_probes'])
            if st['retained_probes'] == 0:
                _add(checks, 'probe_manifest_alignment', 'matrix', 'FAIL', '0 probes retained after manifest & chromatin alignment')
            elif ret_frac < 0.50:
                _add(checks, 'probe_manifest_alignment', 'matrix', 'WARN',
                     f'Only {st["retained_probes"]:,} / {st["matrix_probes"]:,} ({ret_frac:.1%}) probes retained',
                     retained=st['retained_probes'], total=st['matrix_probes'],
                     unmapped_to_manifest=st['probes_unmapped_to_manifest'], non_cg=st['non_cg_probes'])
            else:
                _add(checks, 'probe_manifest_alignment', 'matrix', 'PASS',
                     f'{st["retained_probes"]:,} / {st["matrix_probes"]:,} ({ret_frac:.1%}) autosomal cg probes mapped to {eff_pm_id} + {ch_id}',
                     retained=st['retained_probes'], total=st['matrix_probes'],
                     unmapped_to_manifest=st['probes_unmapped_to_manifest'], non_cg=st['non_cg_probes'])

            if scan['masks']:
                mg = scan['masks'].get('mask_general', {})
                ms = scan['masks'].get('mask_snp_common', {})
                m_status = 'WARN' if mg.get('fraction', 0) > HIGH_MASK_GENERAL_WARN else 'PASS'
                _add(checks, 'probe_masks', 'annotation', m_status,
                     f'Non-destructive flags attached: mask_general={mg.get("count", 0):,} ({mg.get("fraction", 0):.1%}), '
                     f'mask_snp_common={ms.get("count", 0):,} ({ms.get("fraction", 0):.1%})',
                     **scan['masks'])

            empty_comp = sorted(set(regions) - set(scan['compartments']))
            if empty_comp:
                _add(checks, 'chromatin_compartments', 'annotation', 'FAIL',
                     f'Empty configured Chromatin Compartment(s): {empty_comp}', compartments=scan['compartments'])
            else:
                _add(checks, 'chromatin_compartments', 'annotation', 'PASS',
                     f'All {len(regions)} configured Chromatin Compartments populated', compartments=scan['compartments'])

        pop_verdict = _overall_verdict(checks, matrix_checked=not metadata_only)
        pop_reports[pname] = dict(
            status=pop_verdict,
            matrix_checked=not metadata_only,
            chromatin=ch_id,
            chromatin_match=cmatch,
            n_geo_samples=int(len(meta_pop)),
            n_matched_arrays=int(len(match['matched_cols'])),
            n_retained_arrays=int(len(kept_samples)),
            n_unique_replicates=n_unique_rep,
            covariates=cov_summary,
            matrix_summary=matrix_summary,
            checks=checks,
        )

    all_checks = list(global_checks)
    for pr in pop_reports.values():
        all_checks.extend(pr['checks'])
    overall = _overall_verdict(all_checks, matrix_checked=not metadata_only)
    return dict(
        dataset=ds_id,
        recipe_path=recipe_rel,
        review_status=review_status,
        audited_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        matrix_checked=not metadata_only,
        status=overall,
        exit_code=1 if overall == 'FAIL' else 0,
        global_checks=global_checks,
        populations=pop_reports,
        excluded_populations=excluded_summary,
        note='Data Audit inspects data and metadata integrity only; zero ITOA scientific metrics are computed.',
    )


def render_audit_markdown(report: dict) -> str:
    """Render a concise, human-readable AUDIT.md from an audit report dictionary."""
    lines = [
        f"# Data Audit: {report['dataset']}",
        '',
        f"- **Overall verdict**: `{report['status']}`",
        f"- **Recipe review status**: `{report['review_status']}`",
        f"- **Matrix checked**: `{report['matrix_checked']}`" + (' _(PARTIAL: `--metadata-only`)_' if not report['matrix_checked'] else ''),
        f"- **Audited at**: `{report['audited_at']}`",
        '',
        f"> {report['note']}",
        '',
        '## Global Checks',
        '',
        '| Check | Category | Status | Detail |',
        '|---|---|---|---|',
    ]
    for c in report['global_checks']:
        lines.append(f"| `{c['id']}` | {c['category']} | **{c['status']}** | {c['detail']} |")

    if report.get('excluded_populations'):
        lines += ['', '## Excluded Populations', '', '| Population | GEO Samples | Reason |', '|---|---:|---|']
        for ename, info in report['excluded_populations'].items():
            lines.append(f"| `{ename}` | {info.get('n_geo_samples', 0)} | {info.get('reason', '')} |")

    for pname, pr in report['populations'].items():
        lines += [
            '',
            f"## Population: `{pname}` (`{pr['status']}`)",
            '',
            f"- **Samples**: {pr.get('n_geo_samples', 0)} GEO → {pr.get('n_matched_arrays', 0)} matched arrays → "
            f"{pr.get('n_retained_arrays', 0)} retained arrays → **{pr.get('n_unique_replicates', 0)} unique Biological Replicates**",
            f"- **Chromatin**: `{pr.get('chromatin', '')}` (`{pr.get('chromatin_match', '')}`)",
            '',
            '| Check | Category | Status | Detail |',
            '|---|---|---|---|',
        ]
        for c in pr['checks']:
            lines.append(f"| `{c['id']}` | {c['category']} | **{c['status']}** | {c['detail']} |")

        ms = pr.get('matrix_summary')
        if ms:
            lines += ['', '### Chromatin Compartments', '', '| Compartment | Probes |', '|---|---:|']
            for comp, cnt in sorted(ms['compartments'].items()):
                lines.append(f'| `{comp}` | {cnt:,} |')
            if ms.get('replicate_pairs'):
                lines += ['', '### Technical Replicate Pair Agreement', '', '| Replicate ID | Array A | Array B | Probes | Pearson r | MAE |', '|---|---|---|---:|---:|---:|']
                for pair in ms['replicate_pairs']:
                    lines.append(
                        f"| `{pair['replicate_id']}` | `{pair['sample_a']}` | `{pair['sample_b']}` | "
                        f"{pair['n_probes']:,} | {pair['pearson_r']} | {pair['mae']} |"
                    )
    lines.append('')
    return '\n'.join(lines)


def write_audit_outputs(report: dict, out_dir: str | Path, *, overwrite: bool = False) -> tuple[Path, Path]:
    out = Path(out_dir)
    json_path = out / 'audit.json'
    md_path = out / 'AUDIT.md'
    if not overwrite and (json_path.exists() or md_path.exists()):
        raise FileExistsError(f'Refusing to overwrite existing audit report in {out}; pass --overwrite or a fresh --out')
    out.mkdir(parents=True, exist_ok=True)
    write_json_strict(json_path, report)
    md_path.write_text(render_audit_markdown(report))
    return json_path, md_path
