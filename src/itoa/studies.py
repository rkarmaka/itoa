"""Declarative Study Config schema, validation, and Tier 1 replication runner (I/O and orchestration only).

A Study Config (``config/studies/<study_id>.yaml``, schema ``itoa-study-config/1``) declares scientific design
choices—Study Standing, Reference Profile rule, Analysis Models, covariate derivations, Probe Mask sensitivity,
Band Contrasts, direct Chromatin Compartment contrasts, and optional Paired Population Contrasts—kept strictly
separate from Dataset Manifests and Dataset Recipes (ADR-0002, ADR-0004). All mathematics delegate to ``src/itoa``.
"""
from __future__ import annotations

import copy
import datetime as dt
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .analysis import Analysis
from .audit import audit_dataset
from .data import Dataset
from .io.annotations import (
    assign_cgi_class,
    biolearn_clock_csv,
    chromhmm_bed,
    load_loyfer_lineage_panel,
    map_intervals,
    ucsc_cpg_islands,
)
from .paths import ConfigError, PathConfig, load_paths
from .provenance import manifest_environment, portable_path, write_json_strict
from .recipes import (
    RecipeError,
    _apply_filter,
    _lookup_col,
    evaluate_sample_integrity,
    load_from_recipe,
    load_metadata_table,
    load_recipe,
    manifest_for_dataset,
    validate_recipe,
)
from .reference import Reference
from .references import load_reference_catalog, resolve_asset
from .registry import RegistryError, load_yaml_unique
from .statistics.study_contrasts import (
    C5_NOT_STABLE_NI_MARGIN_MESA_1E5,
    C5_NOT_STABLE_RULE_STATUS,
    DELTA_S2_SCALING_SENSITIVITY_ESTIMANDS,
    ESTIMAND_SPAN_SCALING,
    MESA_BAND_SPAN_YEARS,
    band_contrast_bootstrap,
    classify_c5_not_stable,
    classify_replication,
    direct_regional_contrasts,
    paired_band_contrast_bootstrap,
    paired_population_contrast,
    scale_benchmark_for_span,
    scale_composite_dD_benchmark,
    span_scaling_factor,
)
from .statistics.tier2_claims import (
    direction_profile,
    evaluate_e5_divergence_entropy,
    evaluate_identity_abs_slope_contrast,
    match_category_controls,
    matched_category_contrasts,
    polycomb_lowq_hypermethylation,
    q_stratified_profile,
    residual_dispersion_trend,
    summarize_c1_c9_claims,
)

SCHEMA_ID = 'itoa-study-config/1'
STUDIES_REL = Path('config/studies')
ARRAY_POSITION_COVARIATES = frozenset({
    'array_position', 'array_pos_grouped', 'array_pos', 'array_id', 'array_row', 'sentrix_position', 'well',
})
G3_MIN_OLDEST_BAND_N = 30  # TABLES.md:13 minimum donors aged 75+ for G3_share

STANDINGS = {'exploratory', 'prespecified_replication'}
REFERENCE_RULES = {'age_below', 'youngest_fraction', 'age_band_split', 'explicit_ids'}
PROBE_FILTERS = {'none', 'exclude_mask_general', 'exclude_mask_general_and_snp_common'}
MODEL_ROLES = {'primary', 'sensitivity'}
DERIVED_COV_OPS = {'merge', 'regex_extract'}

DEFAULT_REGIONAL_CONTRASTS = [
    ['PRC2_Strong', 'Active_TSS'],
    ['Bivalent', 'Active_TSS'],
    ['PRC2_Strong', 'All'],
    ['Bivalent', 'All'],
    ['Het_Quies', 'Active_TSS'],
    ['Transcribed', 'Active_TSS'],
]
DEFAULT_BAND_PAIRS = {
    'mesa_band': {'young': [45, 54], 'old': [65, 74]},
    'oldest_band': {'young': [45, 54], 'old': [75, 120]},
}
ALLOWED_TOP_KEYS = {
    'schema', 'id', 'title', 'standing', 'standing_notes', 'dataset', 'population', 'populations',
    'output', 'reference', 'reference_sensitivities', 'derived_covariates', 'probe_filter',
    'probe_mask_sensitivity', 'cohort_width', 'analysis', 'models', 'band_contrasts',
    'regional_contrasts', 'paired_contrast', 'replication_benchmarks', 'tier2', 'notes',
}
TIER2_ALLOWED_KEYS = {
    'enabled', 'model', 'band_contrast', 'n_boot', 'seed',
    'esc_chromatin', 'cpg_islands', 'clocks', 'lineage_panel', 'lineage_panels_by_population', 'max_treated',
}


class StudyConfigError(ConfigError):
    """An unreadable, invalid, or blocked Study Config."""


def study_config_path(study_or_path: str | Path, *, paths: PathConfig | None = None) -> Path:
    p = Path(study_or_path)
    if p.suffix in ('.yaml', '.yml') or p.exists():
        return p.resolve()
    cfg = paths or load_paths()
    candidate = cfg.repo_root / STUDIES_REL / f'{study_or_path}.yaml'
    if candidate.exists():
        return candidate
    pkg = Path(__file__).resolve().parents[2] / STUDIES_REL / f'{study_or_path}.yaml'
    if pkg.exists():
        return pkg
    raise StudyConfigError(f'Study Config not found for {study_or_path!r} (checked {candidate})')


def load_study_config(study_or_path: str | Path, *, paths: PathConfig | None = None) -> tuple[dict, Path]:
    path = study_config_path(study_or_path, paths=paths)
    try:
        data = load_yaml_unique(path)
    except RegistryError as e:
        raise StudyConfigError(str(e)) from e
    if not isinstance(data, dict):
        raise StudyConfigError(f'{path}: Study Config must be a mapping')
    return data, path


def _target_populations(cfg: dict) -> list[str]:
    if cfg.get('populations'):
        return [str(p) for p in cfg['populations']]
    if cfg.get('population'):
        return [str(cfg['population'])]
    return []


def _validate_reference_block(ref: dict, where: str, errs: list[str]) -> None:
    if not isinstance(ref, dict):
        errs.append(f'{where} must be a mapping')
        return
    rule = ref.get('rule')
    if rule not in REFERENCE_RULES:
        errs.append(f'{where}.rule must be one of {sorted(REFERENCE_RULES)}')
        return
    if rule == 'age_below' and ref.get('max_age_exclusive') is None:
        errs.append(f'{where}: age_below requires max_age_exclusive')
    if rule == 'youngest_fraction':
        frac = ref.get('fraction')
        if not isinstance(frac, (int, float)) or not (0 < float(frac) < 1):
            errs.append(f'{where}: youngest_fraction requires fraction in (0, 1)')
    if rule == 'age_band_split':
        b = ref.get('baseline')
        if not isinstance(b, list) or len(b) != 2:
            errs.append(f'{where}: age_band_split requires baseline: [low, high]')
    if rule == 'explicit_ids':
        ids = ref.get('sample_ids')
        if not isinstance(ids, list) or len(ids) < 2:
            errs.append(f'{where}: explicit_ids requires at least 2 sample_ids')


def validate_study_config(cfg: dict, *, paths: PathConfig | None = None) -> list[str]:
    """Validate Study Config schema, semantic guardrails, and verified Dataset Recipe prerequisite."""
    errs: list[str] = []
    if not isinstance(cfg, dict):
        return ['Study Config must be a mapping']
    if cfg.get('schema') != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}')
    extra = set(cfg) - ALLOWED_TOP_KEYS
    if extra:
        errs.append(f'unknown top-level key(s): {sorted(extra)}')
    for req in ('id', 'title', 'standing', 'standing_notes', 'dataset', 'reference', 'models'):
        if not cfg.get(req):
            errs.append(f'missing required field: {req}')
    if cfg.get('standing') not in STANDINGS:
        errs.append(f'standing must be one of {sorted(STANDINGS)}')

    pops = _target_populations(cfg)
    if not pops:
        errs.append('population or populations is required')

    _validate_reference_block(cfg.get('reference'), 'reference', errs)
    for name, rspec in (cfg.get('reference_sensitivities') or {}).items():
        _validate_reference_block(rspec, f'reference_sensitivities.{name}', errs)

    if cfg.get('probe_filter', 'none') not in PROBE_FILTERS:
        errs.append(f'probe_filter must be one of {sorted(PROBE_FILTERS)}')
    if cfg.get('probe_mask_sensitivity') and cfg['probe_mask_sensitivity'] not in PROBE_FILTERS:
        errs.append(f'probe_mask_sensitivity must be one of {sorted(PROBE_FILTERS)}')

    for cname, rule in (cfg.get('derived_covariates') or {}).items():
        if not isinstance(rule, dict) or rule.get('op') not in DERIVED_COV_OPS:
            errs.append(f'derived_covariates.{cname}: op must be one of {sorted(DERIVED_COV_OPS)}')

    models = cfg.get('models')
    if not isinstance(models, dict) or not models:
        errs.append('models must be a non-empty mapping')
    else:
        n_primary = 0
        for mname, mspec in models.items():
            if not isinstance(mspec, dict):
                errs.append(f'models.{mname} must be a mapping')
                continue
            role = mspec.get('role', 'sensitivity')
            if role not in MODEL_ROLES:
                errs.append(f'models.{mname}.role must be one of {sorted(MODEL_ROLES)}')
            if role == 'primary':
                n_primary += 1
        if n_primary == 0:
            errs.append('models must designate at least one model with role: primary')

    paired = cfg.get('paired_contrast')
    if paired is not None:
        if not isinstance(paired, dict) or not {'population_a', 'population_b'} <= set(paired):
            errs.append('paired_contrast requires population_a and population_b')
        else:
            for k in ('population_a', 'population_b'):
                if paired[k] not in pops:
                    errs.append(f'paired_contrast.{k} ({paired[k]!r}) must be listed in populations')

    t2 = cfg.get('tier2')
    if t2 is not None:
        if not isinstance(t2, dict):
            errs.append('tier2 must be a mapping')
        else:
            extra_t2 = set(t2) - TIER2_ALLOWED_KEYS
            if extra_t2:
                errs.append(f'tier2: unknown key(s): {sorted(extra_t2)}')
            if t2.get('model') and isinstance(models, dict) and t2['model'] not in models:
                errs.append(f'tier2.model ({t2["model"]!r}) not listed in models')
            if t2.get('clocks') is not None and not isinstance(t2['clocks'], dict):
                errs.append('tier2.clocks must be a mapping of category_name -> reference_asset_id')

    # Verify Dataset Recipe exists, is valid, and has review.status == verified
    if cfg.get('dataset') and paths is not None:
        try:
            recipe, _ = load_recipe(cfg['dataset'], paths=paths)
            manifest = manifest_for_dataset(recipe['dataset'], paths=paths)
            catalog = load_reference_catalog(paths=paths)
            r_errs = validate_recipe(recipe, manifest=manifest, catalog=catalog)
            if r_errs:
                errs.append(f'dataset recipe invalid: {r_errs[0]}')
            elif recipe['review']['status'] != 'verified' or recipe.get('unresolved'):
                errs.append(
                    f'dataset recipe {cfg["dataset"]!r} is not verified (status={recipe["review"]["status"]!r}); '
                    f'confirm semantic choices before running a study'
                )
            else:
                for p in pops:
                    if p not in recipe['populations']:
                        errs.append(f'population {p!r} not declared in recipe {cfg["dataset"]!r}')
            if isinstance(t2, dict) and t2.get('enabled', True):
                assets = catalog.get('assets', {})
                for field, expected_kind in (
                    ('esc_chromatin', 'chromatin_segmentation'),
                    ('cpg_islands', 'cpg_islands'),
                ):
                    aid = t2.get(field)
                    if aid:
                        if aid not in assets:
                            errs.append(f'tier2.{field}: unknown Reference Asset {aid!r}')
                        elif assets[aid].get('kind') != expected_kind:
                            errs.append(f'tier2.{field}: asset {aid!r} has kind {assets[aid].get("kind")!r}, expected {expected_kind!r}')
                lp_entries = []
                if t2.get('lineage_panel'):
                    lp_entries.append(('tier2.lineage_panel', t2['lineage_panel']))
                if isinstance(t2.get('lineage_panels_by_population'), dict):
                    for pname_lp, spec_lp in t2['lineage_panels_by_population'].items():
                        lp_entries.append((f'tier2.lineage_panels_by_population.{pname_lp}', spec_lp))
                for label_lp, spec_lp in lp_entries:
                    aid_lp = spec_lp['asset'] if isinstance(spec_lp, dict) else spec_lp
                    if not aid_lp or aid_lp not in assets:
                        errs.append(f'{label_lp}: unknown Reference Asset {aid_lp!r}')
                    elif assets[aid_lp].get('kind') != 'lineage_panel':
                        errs.append(f'{label_lp}: asset {aid_lp!r} has kind {assets[aid_lp].get("kind")!r}, expected "lineage_panel"')
                if isinstance(t2.get('clocks'), dict):
                    for cname, aid in t2['clocks'].items():
                        if aid not in assets:
                            errs.append(f'tier2.clocks.{cname}: unknown Reference Asset {aid!r}')
                        elif assets[aid].get('kind') != 'clock_panel':
                            errs.append(f'tier2.clocks.{cname}: asset {aid!r} has kind {assets[aid].get("kind")!r}, expected clock_panel')
        except (ConfigError, RecipeError) as e:
            errs.append(str(e))
    return errs


# --------------------------------------------------------------------------- declarative rules

def apply_study_derived_covariates(samples: pd.DataFrame, derived_cfg: dict | None) -> pd.DataFrame:
    out = samples.copy()
    for target, rule in (derived_cfg or {}).items():
        op = rule['op']
        src = _lookup_col(out, rule['from'])
        if op == 'merge':
            mapping = {str(k): str(v) for k, v in rule['mapping'].items()}
            out[target] = out[src].astype(str).replace(mapping)
        elif op == 'regex_extract':
            extracted = out[src].astype(str).str.extract(rule['pattern'], expand=False)
            if extracted.isna().any():
                raise StudyConfigError(f'derived_covariates.{target}: regex {rule["pattern"]!r} missed {int(extracted.isna().sum())} row(s)')
            out[target] = extracted
        else:
            raise StudyConfigError(f'Unsupported derived_covariates op {op!r}')
    return out


def apply_probe_filter(data: Dataset, mode: str) -> tuple[Dataset, dict]:
    """Apply explicit non-silent Probe Mask filter to a Dataset; returns (filtered_dataset, info)."""
    n_before = len(data.features)
    if mode == 'none':
        return data, {'mode': 'none', 'n_before': n_before, 'n_after': n_before, 'n_excluded': 0}
    if mode == 'exclude_mask_general':
        if 'mask_general' not in data.features.columns:
            raise StudyConfigError('probe_filter exclude_mask_general requires mask_general column on features')
        keep = ~data.features['mask_general'].to_numpy(dtype=bool)
    elif mode == 'exclude_mask_general_and_snp_common':
        for col in ('mask_general', 'mask_snp_common'):
            if col not in data.features.columns:
                raise StudyConfigError(f'probe_filter {mode} requires {col} column on features')
        keep = ~(data.features['mask_general'].to_numpy(dtype=bool) | data.features['mask_snp_common'].to_numpy(dtype=bool))
    else:
        raise StudyConfigError(f'Unknown probe_filter {mode!r}')
    if not keep.any():
        raise StudyConfigError(f'probe_filter {mode!r} excluded every probe')
    filtered = Dataset(
        data.beta[:, keep],
        data.samples.copy(),
        data.features.loc[keep].copy(),
        time_variable=data.time_variable,
        assembly=data.assembly,
        allow_missing=data.allow_missing,
        provenance=copy.deepcopy(data.provenance),
    )
    return filtered, {'mode': mode, 'n_before': n_before, 'n_after': int(keep.sum()), 'n_excluded': int((~keep).sum())}


def _filter_samples_mask(samples: pd.DataFrame, flt: dict | None) -> np.ndarray:
    if not flt:
        return np.ones(len(samples), dtype=bool)
    return _apply_filter(samples, flt).to_numpy(dtype=bool)


def select_reference_ids(samples: pd.DataFrame, ref_cfg: dict) -> tuple[list[str], dict]:
    """Deterministically select held-out Reference Profile sample IDs from a declarative rule."""
    rule = ref_cfg['rule']
    elig_mask = _filter_samples_mask(samples, ref_cfg.get('filter'))
    elig = samples.loc[elig_mask]
    if elig.empty:
        raise StudyConfigError(f'Reference rule {rule!r}: 0 samples matched reference filter')

    if rule == 'age_below':
        cutoff = float(ref_cfg['max_age_exclusive'])
        sel = elig[pd.to_numeric(elig['time'], errors='raise') < cutoff]
        ref_ids = sel.index.astype(str).tolist()
    elif rule == 'youngest_fraction':
        frac = float(ref_cfg['fraction'])
        min_n = int(ref_cfg.get('min_n', 8))
        k = max(min_n, int(np.floor(frac * len(elig))))
        if k >= len(elig):
            raise StudyConfigError(f'youngest_fraction requested {k} of {len(elig)} eligible donors (no evaluation donors left)')
        order = pd.DataFrame({'time': pd.to_numeric(elig['time'], errors='raise'), 'sid': elig.index.astype(str)}, index=elig.index)
        order = order.sort_values(['time', 'sid'], kind='mergesort')
        chosen = order.iloc[:k]
        max_guard = ref_cfg.get('max_age_guard')
        if max_guard is not None and float(chosen['time'].max()) > float(max_guard):
            raise StudyConfigError(
                f'youngest_fraction max reference age {float(chosen["time"].max())} exceeds max_age_guard {max_guard}'
            )
        ref_ids = chosen.index.astype(str).tolist()
    elif rule == 'age_band_split':
        lo, hi = float(ref_cfg['baseline'][0]), float(ref_cfg['baseline'][1])
        frac = float(ref_cfg.get('fraction', 0.5))
        seed = int(ref_cfg.get('seed', 42))
        t = pd.to_numeric(elig['time'], errors='raise').to_numpy(float)
        cand = np.flatnonzero((t >= lo) & (t <= hi))
        n = int(np.floor(len(cand) * frac))
        if n < 2:
            raise StudyConfigError(f'age_band_split [{lo}, {hi}] yielded only {n} reference donors (< 2)')
        picked = np.sort(np.random.default_rng(seed).choice(cand, n, replace=False))
        ref_ids = elig.index[picked].astype(str).tolist()
    elif rule == 'explicit_ids':
        ref_ids = [str(x) for x in ref_cfg['sample_ids']]
        missing = [x for x in ref_ids if x not in set(samples.index.astype(str))]
        if missing:
            raise StudyConfigError(f'explicit_ids not found in samples: {missing[:5]}')
    else:
        raise StudyConfigError(f'Unknown reference rule {rule!r}')

    if len(ref_ids) < 2:
        raise StudyConfigError(f'Reference rule {rule!r} selected only {len(ref_ids)} donor(s); need >= 2')
    ref_t = pd.to_numeric(samples.loc[ref_ids, 'time'], errors='raise')
    info = {
        'rule': rule,
        'n_reference': len(ref_ids),
        'min_age': float(ref_t.min()),
        'max_age': float(ref_t.max()),
        'median_age': float(ref_t.median()),
        'binary_threshold': float(ref_cfg.get('binary_threshold', 0.05)),
        'sd_max': float(ref_cfg.get('sd_max', 0.05)),
        'assign_binary': bool(ref_cfg.get('assign_binary', True)),
    }
    return ref_ids, info


def _subset_dataset(data: Dataset, keep_mask: np.ndarray) -> Dataset:
    return Dataset(
        data.beta[keep_mask],
        data.samples.loc[keep_mask].copy(),
        data.features,
        time_variable=data.time_variable,
        assembly=data.assembly,
        allow_missing=data.allow_missing,
        provenance=data.provenance,
    )


def _feature_groups(features: pd.DataFrame, group_by: str | None) -> dict[str, np.ndarray]:
    groups: dict[str, np.ndarray] = {'All': np.arange(len(features), dtype=np.int64)}
    if group_by:
        for k in sorted(features[group_by].unique(), key=str):
            if str(k) != 'All':
                groups[str(k)] = np.flatnonzero(features[group_by].eq(k).to_numpy())
    return groups


# --------------------------------------------------------------------------- execution helpers

def _run_single_model(
    data: Dataset,
    reference_ids: list[str],
    ref_cfg: dict,
    model_name: str,
    model_spec: dict,
    study_cfg: dict,
    *,
    export_dir: Path,
    overwrite: bool,
    export_per_cpg: bool,
    paths: PathConfig,
    study_path: Path,
) -> dict:
    s = data.samples
    is_ref = np.asarray(s.index.astype(str).isin(set(reference_ids)), dtype=bool)
    eval_mask = _filter_samples_mask(s, model_spec.get('evaluate')) & (~is_ref)
    keep = is_ref | eval_mask
    if not eval_mask.any():
        raise StudyConfigError(f'Model {model_name!r}: 0 evaluation donors remained after excluding reference donors')

    d_sub = _subset_dataset(data, keep)
    ref = Reference.fit(
        d_sub,
        strategy='explicit',
        sample_ids=reference_ids,
        binary_threshold=float(ref_cfg.get('binary_threshold', 0.05)),
        sd_max=float(ref_cfg.get('sd_max', 0.05)),
        assign_binary=bool(ref_cfg.get('assign_binary', True)),
    )
    ann_cfg = study_cfg.get('analysis') or {}
    group_by = ann_cfg.get('group_by', 'region')
    epsilon = float(ann_cfg.get('epsilon', 1e-6))
    results = Analysis(d_sub, ref).run(
        group_by=group_by, cohort_by='age_group', epsilon=epsilon, compute_per_cpg=export_per_cpg
    )

    covariates = tuple(model_spec.get('covariates') or ())
    categorical = tuple(model_spec.get('categorical') or ())
    results.regression(covariates=covariates, categorical=categorical)

    # Direct Chromatin Compartment contrasts
    reg_pairs = [tuple(p) for p in (study_cfg.get('regional_contrasts') or DEFAULT_REGIONAL_CONTRASTS)]
    reg_contrasts, reg_skips = direct_regional_contrasts(
        results.tables['sample_metrics'],
        results.tables['molecular_metrics'],
        results.metadata,
        reg_pairs,
        covariates=covariates,
        categorical=categorical,
    )
    results.tables['regional_contrasts'] = reg_contrasts
    results.tables['regional_contrasts_skipped'] = reg_skips

    # Framework Band Contrasts with stratified reference-propagated donor bootstrap
    bc_cfg = study_cfg.get('band_contrasts')
    band_tables = []
    band_skips = []
    band_residuals = {}
    if bc_cfg is not False:
        bc_cfg = bc_cfg or {}
        min_band_n = int(bc_cfg.get('min_band_n', 5))
        n_boot = int(bc_cfg.get('n_boot', 500))
        seed = int(bc_cfg.get('seed', 42))
        inf_method = str(bc_cfg.get('inference_method', 'auto'))
        pairs = bc_cfg.get('pairs') or DEFAULT_BAND_PAIRS

        ref_idx = d_sub.samples.index.get_indexer(ref.sample_ids)
        ev_idx_all = d_sub.samples.index.get_indexer(ref.evaluation_ids)
        ev_times = pd.to_numeric(d_sub.samples.iloc[ev_idx_all]['time'], errors='raise').to_numpy(float)
        groups = _feature_groups(d_sub.features, group_by)

        for cname, cspec in pairs.items():
            ylo, yhi = float(cspec['young'][0]), float(cspec['young'][1])
            olo, ohi = float(cspec['old'][0]), float(cspec['old'][1])
            y_idx = ev_idx_all[(ev_times >= ylo) & (ev_times <= yhi)]
            o_idx = ev_idx_all[(ev_times >= olo) & (ev_times <= ohi)]
            if len(y_idx) < min_band_n or len(o_idx) < min_band_n:
                band_skips.append({
                    'contrast': cname,
                    'young_band': f'{ylo:g}-{yhi:g}',
                    'old_band': f'{olo:g}-{ohi:g}',
                    'n_young': int(len(y_idx)),
                    'n_old': int(len(o_idx)),
                    'min_band_n': min_band_n,
                    'reason': f'insufficient donors in band (young={len(y_idx)}, old={len(o_idx)}, min={min_band_n})',
                })
                continue
            try:
                bt, res = band_contrast_bootstrap(
                    d_sub.beta, ref_idx, y_idx, o_idx, groups,
                    contrast_name=cname,
                    samples=d_sub.samples,
                    covariates=covariates,
                    categorical=categorical,
                    min_band_n=min_band_n,
                    inference_method=inf_method,
                    record_bootstrap_comparison=(inf_method != 'bootstrap'),
                    epsilon=epsilon, n_boot=n_boot, seed=seed,
                )
            except ValueError as exc:
                if 'Insufficient complete-case donors' in str(exc):
                    band_skips.append({
                        'contrast': cname,
                        'young_band': f'{ylo:g}-{yhi:g}',
                        'old_band': f'{olo:g}-{ohi:g}',
                        'n_young': int(len(y_idx)),
                        'n_old': int(len(o_idx)),
                        'min_band_n': min_band_n,
                        'reason': str(exc),
                    })
                    continue
                raise
            band_tables.append(bt)
            band_residuals[cname] = res
    results.tables['band_contrasts'] = pd.concat(band_tables, ignore_index=True) if band_tables else pd.DataFrame()
    results.tables['band_contrasts_skipped'] = pd.DataFrame(band_skips)

    # Optionally omit massive per-CpG tables to keep EPIC multi-model disk footprint compact
    if not export_per_cpg:
        results.tables.pop('per_cpg_slopes', None)
        results.tables.pop('reference_probes', None)

    # Export with non-overwrite check and portable paths (clean subdirectories too on overwrite)
    if export_dir.exists() and any(export_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f'Refusing to overwrite results: {export_dir}; pass --overwrite or a fresh --out')
        for child in export_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    roots = [('', paths.repo_root), ('<results_root>', paths.results_root), ('<data_root>', paths.data_root)]
    results.manifest['study'] = {
        'id': study_cfg['id'],
        'standing': study_cfg['standing'],
        'standing_notes': study_cfg['standing_notes'],
        'study_config_path': portable_path(study_path, roots),
        'model': model_name,
        'role': model_spec.get('role', 'sensitivity'),
        'n_reference': int(len(ref.sample_ids)),
        'n_evaluation': int(len(ref.evaluation_ids)),
        'band_contrast_residuals': band_residuals,
        'export_per_cpg': export_per_cpg,
    }
    results.validate()
    results.manifest.update(manifest_environment({}))
    export_dir.mkdir(parents=True, exist_ok=True)
    for tname, tbl in results.tables.items():
        tbl.to_csv(export_dir / f'{tname}.csv', index=False)
    results.metadata.to_csv(export_dir / 'evaluation_metadata.csv')
    write_json_strict(export_dir / 'run_manifest.json', results.manifest)
    write_json_strict(export_dir / 'validation_report.json', results.manifest['validation'])
    (export_dir / 'summary.md').write_text(
        f"# ITOA Study Run: {study_cfg['id']} / {model_name}\n\n"
        f"- **Standing**: `{study_cfg['standing']}`\n"
        f"- **Reference donors**: {len(ref.sample_ids)}; **Evaluation donors**: {len(ref.evaluation_ids)}\n"
        f"- Reference mismatch is not automatically molecular damage; cross-sectional slopes are not transition rates.\n"
    )
    return dict(
        model=model_name,
        role=model_spec.get('role', 'sensitivity'),
        output=portable_path(export_dir, [('', paths.repo_root), ('<results_root>', paths.results_root)]),
        n_reference=int(len(ref.sample_ids)),
        n_evaluation=int(len(ref.evaluation_ids)),
        validation=results.manifest['validation'],
        results=results,
        d_sub=d_sub,
        ref=ref,
    )


def _band_age_summary(study_cfg: dict, band_run: dict, bc_name: str) -> dict[str, float | None]:
    """Return mean ages for ref, young, and old bands plus exact span ``mean_age_old - mean_age_young``."""
    out: dict[str, float | None] = {
        'span_years': None,
        'ref_age_mean': None,
        'young_age_mean': None,
        'old_age_mean': None,
    }
    pairs = (study_cfg.get('band_contrasts') or {}).get('pairs') or DEFAULT_BAND_PAIRS
    spec = pairs.get(bc_name)
    if not spec:
        return out
    d_sub: Dataset = band_run['d_sub']
    ref: Reference = band_run['ref']
    ref_time = pd.to_numeric(d_sub.samples.loc[ref.sample_ids, 'time'], errors='coerce').to_numpy(dtype=np.float64)
    ev_time = pd.to_numeric(d_sub.samples.loc[ref.evaluation_ids, 'time'], errors='coerce').to_numpy(dtype=np.float64)
    ylo, yhi = float(spec['young'][0]), float(spec['young'][1])
    olo, ohi = float(spec['old'][0]), float(spec['old'][1])
    ym = np.isfinite(ev_time) & (ev_time >= ylo) & (ev_time <= yhi)
    om = np.isfinite(ev_time) & (ev_time >= olo) & (ev_time <= ohi)
    if np.isfinite(ref_time).any():
        out['ref_age_mean'] = float(np.nanmean(ref_time))
    if not (ym.any() and om.any()):
        return out
    ty = float(ev_time[ym].mean())
    to = float(ev_time[om].mean())
    out['young_age_mean'] = ty
    out['old_age_mean'] = to
    out['span_years'] = (to - ty) if (to - ty) > 0.0 else None
    return out


def _band_mean_span_years(study_cfg: dict, band_run: dict, bc_name: str) -> float | None:
    """Compute exact (mean_age_old - mean_age_young) in years for the evaluated band contrast."""
    return _band_age_summary(study_cfg, band_run, bc_name)['span_years']


def _resolve_estimands_path(paths: PathConfig, est_rel: str) -> Path | None:
    """Resolve the MESA benchmark estimands table across consolidated and legacy layouts."""
    candidates = [
        paths.resolve('repo', est_rel),
        paths.resolve('repo', 'analyses/02_cross_population_replication/replication_plan/estimands.csv'),
        paths.resolve('repo', 'manuscript/supplementary/tables/handover/table_S2_replication_estimands.csv'),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _evaluate_replication_benchmarks(
    study_cfg: dict,
    pop_name: str,
    primary_run: dict,
    all_runs: dict[str, dict],
    paths: PathConfig,
) -> list[dict]:
    """Evaluate pre-specified Tier 1 replication claims against MESA estimands.csv verbatim.

    Applies TABLES.md eligibility gates (G3_share requires n_75+ >= 30; E4 requires array-position covariates)
    and scales MESA's 19.2-yr band benchmarks using estimand-appropriate physical scaling:
      - ``delta_Bc``: quadratic in age-offset difference ``[(t_old - t_ref)^2 - (t_young - t_ref)^2] / 19.2^2``
      - ``delta_s2``, ``delta_I``: linear in span ``(t_old - t_young) / 19.2``
      - ``delta_D``: composite ``scaled(dBc) + scaled(ds2)`` preserving exact additivity.
    """
    bench_cfg = study_cfg.get('replication_benchmarks') or {}
    est_rel = str(bench_cfg.get('estimands_file', 'analyses/02_cross_population_replication/replication_plan/estimands.csv'))
    est_path = _resolve_estimands_path(paths, est_rel)
    if est_path is None:
        return []
    est_df = pd.read_csv(est_path).set_index('estimand')

    band_model_name = bench_cfg.get('band_model') or primary_run['model']
    band_run = all_runs.get(band_model_name, primary_run)
    bc_name = bench_cfg.get('band_contrast', 'mesa_band')
    reg_model_name = bench_cfg.get('regression_model') or primary_run['model']
    reg_run = all_runs.get(reg_model_name, primary_run)
    reg_model_spec = (study_cfg.get('models') or {}).get(reg_run['model'], {})
    age_info = _band_age_summary(study_cfg, band_run, bc_name)
    cohort_span = age_info['span_years']

    bc = band_run['results'].tables.get('band_contrasts', pd.DataFrame())
    rr = reg_run['results'].tables.get('regression_results', pd.DataFrame())
    rc = reg_run['results'].tables.get('regional_contrasts', pd.DataFrame())

    rows: list[dict] = []

    def add_band_claim(claim_id: str, estimand_key: str, metric: str, scale: float, unit_label: str):
        bench_raw = float(est_df.loc[estimand_key, 'estimate']) if estimand_key in est_df.index else float('nan')
        sc_mode = ESTIMAND_SPAN_SCALING.get(estimand_key, 'linear')
        bench_legacy_lin = (
            scale_benchmark_for_span(bench_raw, cohort_span, scaling='linear')
            if np.isfinite(bench_raw) else float('nan')
        )
        if sc_mode == 'composite' and {'dBc', 'ds2'} <= set(est_df.index):
            bench_scaled = scale_composite_dD_benchmark(
                float(est_df.loc['dBc', 'estimate']),
                float(est_df.loc['ds2', 'estimate']),
                cohort_span,
                ref_age_mean=age_info['ref_age_mean'],
                young_age_mean=age_info['young_age_mean'],
                old_age_mean=age_info['old_age_mean'],
            )
            eff_factor = (bench_scaled / bench_raw) if (np.isfinite(bench_scaled) and np.isfinite(bench_raw) and bench_raw != 0.0) else float('nan')
            sc_desc = f'composite quad(Bc)+lin(s2) {eff_factor:.2f}x' if np.isfinite(eff_factor) else 'composite'
        elif np.isfinite(bench_raw):
            mode_use = 'linear' if sc_mode == 'composite' else sc_mode
            eff_factor = span_scaling_factor(
                cohort_span, scaling=mode_use,
                ref_age_mean=age_info['ref_age_mean'],
                young_age_mean=age_info['young_age_mean'],
                old_age_mean=age_info['old_age_mean'],
            )
            bench_scaled = bench_raw * eff_factor
            sc_desc = f'{mode_use} {eff_factor:.2f}x'
        else:
            bench_scaled = float('nan')
            sc_desc = ''

        has_quad_sens = (estimand_key in DELTA_S2_SCALING_SENSITIVITY_ESTIMANDS) and np.isfinite(bench_raw)
        bench_quad = (
            scale_benchmark_for_span(
                bench_raw, cohort_span, scaling='quadratic',
                ref_age_mean=age_info['ref_age_mean'],
                young_age_mean=age_info['young_age_mean'],
                old_age_mean=age_info['old_age_mean'],
            )
            if has_quad_sens else float('nan')
        )

        sub = bc[(bc['contrast'] == bc_name) & (bc['region'] == 'All') & (bc['metric'] == metric)] if not bc.empty else pd.DataFrame()
        if sub.empty:
            rows.append({
                'tier': 'tier1', 'population': pop_name, 'standing': study_cfg['standing'], 'model': band_run['model'],
                'claim': claim_id, 'estimand': estimand_key, 'metric': f'{bc_name}:{metric}',
                'unit': unit_label, 'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan,
                'mesa_benchmark': round(bench_scaled, 4) if np.isfinite(bench_scaled) else np.nan,
                'mesa_benchmark_raw_19_2yr': bench_raw,
                'mesa_benchmark_quad': round(bench_quad, 4) if np.isfinite(bench_quad) else np.nan,
                'cohort_span_years': round(cohort_span, 2) if cohort_span is not None else np.nan,
                'verdict': 'not_estimable',
                'verdict_legacy': 'not_estimable',
                'verdict_quad_scaling': 'not_estimable' if has_quad_sens else '',
                'scaling_verdict_changed': False,
                'inference_method': '',
                'verdict_old_bootstrap': 'not_estimable',
                'inference_verdict_changed': False,
                'covariate_confounded_with_band': False,
                'band_adjusted': False,
                'rule_status': 'prespecified',
                'note': f'band contrast {bc_name!r} skipped (insufficient band n)',
            })
            return
        r0 = sub.iloc[0]
        est, lo, hi = float(r0['estimate']) * scale, float(r0['ci_low']) * scale, float(r0['ci_high']) * scale
        verdict = classify_replication(est, lo, hi, bench_scaled)
        verdict_legacy = classify_replication(est, lo, hi, bench_legacy_lin) if np.isfinite(bench_legacy_lin) else verdict
        verdict_quad = classify_replication(est, lo, hi, bench_quad) if has_quad_sens else ''
        scaling_changed = bool(has_quad_sens and (verdict_quad != verdict))
        inf_m = str(r0['inference_method']) if ('inference_method' in r0.index and pd.notna(r0['inference_method'])) else 'bootstrap'
        if 'ci_low_bootstrap' in r0.index and pd.notna(r0['ci_low_bootstrap']) and pd.notna(r0['ci_high_bootstrap']):
            est_boot = float(r0['estimate_plugin']) * scale if ('estimate_plugin' in r0.index and pd.notna(r0['estimate_plugin'])) else est
            v_old_boot = classify_replication(est_boot, float(r0['ci_low_bootstrap']) * scale, float(r0['ci_high_bootstrap']) * scale, bench_scaled)
        else:
            v_old_boot = verdict
        inf_changed = bool(v_old_boot != verdict)
        is_confounded = bool(r0['covariate_confounded_with_band']) if 'covariate_confounded_with_band' in r0.index else False
        band_adj = (bool(r0['band_adjusted']) if 'band_adjusted' in r0.index else False) and (not is_confounded)

        span_note = f', span={cohort_span:.1f} yr (bench {sc_desc})' if (cohort_span is not None and sc_desc) else ''
        note_parts = [f'n_ref={int(r0["n_ref"])}, n_young={int(r0["n_young"])}, n_old={int(r0["n_old"])}{span_note}']
        if is_confounded:
            note_parts.append('covariate_confounded_with_band (NOT counted as adjusted)')
        if scaling_changed:
            note_parts.append(f'quad_scaling={verdict_quad} (bench_quad={bench_quad:.4g})')
        if inf_changed:
            note_parts.append(f'old_bootstrap={v_old_boot} (new {inf_m}={verdict})')
        rows.append({
            'tier': 'tier1', 'population': pop_name, 'standing': study_cfg['standing'], 'model': band_run['model'],
            'claim': claim_id, 'estimand': estimand_key, 'metric': f'{bc_name}:{metric}',
            'unit': unit_label, 'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
            'mesa_benchmark': round(bench_scaled, 4) if np.isfinite(bench_scaled) else np.nan,
            'mesa_benchmark_raw_19_2yr': bench_raw,
            'mesa_benchmark_quad': round(bench_quad, 4) if np.isfinite(bench_quad) else np.nan,
            'cohort_span_years': round(cohort_span, 2) if cohort_span is not None else np.nan,
            'verdict': verdict,
            'verdict_legacy': verdict_legacy,
            'verdict_quad_scaling': verdict_quad,
            'scaling_verdict_changed': scaling_changed,
            'inference_method': inf_m,
            'verdict_old_bootstrap': v_old_boot,
            'inference_verdict_changed': inf_changed,
            'covariate_confounded_with_band': is_confounded,
            'band_adjusted': band_adj,
            'rule_status': 'span_scaling_amended' if verdict_legacy != verdict else 'prespecified',
            'note': '; '.join(note_parts),
        })

    # Tier 1 framework claims (matching estimands.csv units exactly)
    add_band_claim('G1', 'dD', 'delta_D', 1e4, '1e-4 beta^2')
    add_band_claim('G2/G3', 'dBc', 'delta_Bc', 1e4, '1e-4 beta^2')
    add_band_claim('G2', 'ds2', 'delta_s2', 1e4, '1e-4 beta^2')
    add_band_claim('E1/E3', 'dI', 'delta_I', 1e3, '1e-3 bits/CpG')

    # G3 oldest-band systematic share change (gated by TABLES.md:13 n_75+ >= 30)
    if not bc.empty:
        sub_g3 = bc[(bc['contrast'] == 'oldest_band') & (bc['region'] == 'All') & (bc['metric'] == 'delta_systematic_share')]
        if not sub_g3.empty:
            r0 = sub_g3.iloc[0]
            est, lo, hi = float(r0['estimate']), float(r0['ci_low']), float(r0['ci_high'])
            n_old_75 = int(r0['n_old'])
            inf_m = str(r0['inference_method']) if ('inference_method' in r0.index and pd.notna(r0['inference_method'])) else 'bootstrap'
            is_confounded = bool(r0['covariate_confounded_with_band']) if 'covariate_confounded_with_band' in r0.index else False
            band_adj = (bool(r0['band_adjusted']) if 'band_adjusted' in r0.index else False) and (not is_confounded)
            ob = ((study_cfg.get('band_contrasts') or {}).get('pairs') or DEFAULT_BAND_PAIRS).get('oldest_band') or {}
            ob_note = (
                f'systematic share Bc/(Bc+s^2) in {ob["old"][0]:g}-{ob["old"][1]:g} (n={n_old_75}) vs {ob["young"][0]:g}-{ob["young"][1]:g}'
                if {'old', 'young'} <= set(ob) else f'systematic share Bc/(Bc+s^2) in oldest (n={n_old_75}) vs young band'
            )
            if n_old_75 < G3_MIN_OLDEST_BAND_N:
                verdict = 'blocked'
                v_old_boot = 'blocked'
                ob_note = f'blocked (TABLES.md: G3 requires n_75+ >= {G3_MIN_OLDEST_BAND_N}; observed n_old={n_old_75}); {ob_note}'
            else:
                verdict = classify_replication(est, lo, hi, 0.057) if (np.isfinite(lo) and lo > 0) else (
                    'not_estimable' if not np.isfinite(lo) else ('contradicted' if hi < 0 else 'uninformative')
                )
                if 'ci_low_bootstrap' in r0.index and pd.notna(r0['ci_low_bootstrap']) and pd.notna(r0['ci_high_bootstrap']):
                    blo, bhi = float(r0['ci_low_bootstrap']), float(r0['ci_high_bootstrap'])
                    est_boot = float(r0['estimate_plugin']) if ('estimate_plugin' in r0.index and pd.notna(r0['estimate_plugin'])) else est
                    v_old_boot = classify_replication(est_boot, blo, bhi, 0.057) if (np.isfinite(blo) and blo > 0) else (
                        'not_estimable' if not np.isfinite(blo) else ('contradicted' if bhi < 0 else 'uninformative')
                    )
                else:
                    v_old_boot = verdict
            inf_changed = bool(v_old_boot != verdict)
            if is_confounded:
                ob_note = f'{ob_note}; covariate_confounded_with_band (NOT counted as adjusted)'
            if inf_changed:
                ob_note = f'{ob_note}; old_bootstrap={v_old_boot} (new {inf_m}={verdict})'
            rows.append({
                'tier': 'tier1', 'population': pop_name, 'standing': study_cfg['standing'], 'model': band_run['model'],
                'claim': 'G3_share', 'estimand': 'delta_systematic_share', 'metric': 'oldest_band:delta_systematic_share',
                'unit': 'share', 'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': np.nan, 'verdict': verdict,
                'verdict_legacy': verdict,
                'scaling_verdict_changed': False,
                'inference_method': inf_m,
                'verdict_old_bootstrap': v_old_boot,
                'inference_verdict_changed': inf_changed,
                'covariate_confounded_with_band': is_confounded,
                'band_adjusted': band_adj,
                'rule_status': 'prespecified',
                'note': ob_note,
            })

    # Compartment-level direct slope contrast: PRC2_Strong - Active_TSS on distortion (directional C3/C6 check)
    if not rc.empty:
        pref_model = 'adjusted' if 'adjusted' in set(rc['model']) else 'unadjusted'
        sub_c3 = rc[(rc['contrast'] == 'PRC2_Strong_minus_Active_TSS') & (rc['outcome'] == 'distortion') & (rc['model'] == pref_model)]
        if not sub_c3.empty:
            r0 = sub_c3.iloc[0]
            est, lo, hi = float(r0['estimate']) * 1e4 * 10.0, float(r0['ci_low']) * 1e4 * 10.0, float(r0['ci_high']) * 1e4 * 10.0
            verdict = 'not_estimable' if not np.isfinite(lo) else ('replicated' if lo > 0 else ('contradicted' if hi < 0 else 'uninformative'))
            rows.append({
                'tier': 'tier1', 'population': pop_name, 'standing': study_cfg['standing'], 'model': f'{reg_run["model"]}:{pref_model}',
                'claim': 'C3_compartment', 'estimand': 'prc2_minus_tssa_distortion_slope',
                'metric': 'PRC2_Strong_minus_Active_TSS:distortion', 'unit': '1e-4 beta^2 / decade',
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': np.nan, 'verdict': verdict, 'inference_method': 'hc3_ols',
                'note': f'direct donor-paired HC3 slope contrast (p={float(r0["p_value"]):.3g}, q={float(r0["q_value"]):.3g})',
            })

    # E4: within-donor entropy slope (TABLES.md:30 requires array-position covariates; raw slope still reported if blocked)
    if not rr.empty:
        pref_model = 'adjusted' if 'adjusted' in set(rr['model']) else 'unadjusted'
        sub_e4 = rr[(rr['region'] == 'All') & (rr['outcome'] == 'entropy') & (rr['model'] == pref_model)]
        if not sub_e4.empty:
            r0 = sub_e4.iloc[0]
            est, lo, hi = float(r0['estimate']) * 1e3 * 10.0, float(r0['ci_low']) * 1e3 * 10.0, float(r0['ci_high']) * 1e3 * 10.0
            reg_covs = set(reg_model_spec.get('covariates') or [])
            has_array_pos = bool(ARRAY_POSITION_COVARIATES & reg_covs)
            if has_array_pos:
                verdict = classify_replication(est, lo, hi, 0.0)
                e4_note = f'null benchmark (0.0); array-position adjusted ({sorted(ARRAY_POSITION_COVARIATES & reg_covs)}); p={float(r0["p_value"]):.3g}, q={float(r0["q_value"]):.3g}'
            else:
                verdict = 'blocked'
                e4_note = f'blocked (TABLES.md: E4 requires array-position covariates; raw slope p={float(r0["p_value"]):.3g})'
            rows.append({
                'tier': 'tier1', 'population': pop_name, 'standing': study_cfg['standing'], 'model': f'{reg_run["model"]}:{pref_model}',
                'claim': 'E4', 'estimand': 'within_donor_entropy_slope', 'metric': 'All:entropy',
                'unit': '1e-3 bits / decade', 'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': 0.0, 'verdict': verdict, 'inference_method': 'hc3_ols',
                'note': e4_note,
            })
    return rows


def _run_tier2_modules(
    study_cfg: dict,
    pop_name: str,
    target_run: dict,
    model_spec: dict,
    *,
    export_dir: Path,
    paths: PathConfig,
) -> tuple[dict, list[dict]]:
    """Execute optional Phase 3 Tier 2 modules (G4, D1/D2/D4, C1/C2/C3/C6/S1) and return (summary, verdict_rows)."""
    t2 = study_cfg.get('tier2') or {}
    if not t2 or not t2.get('enabled', True):
        return {}, []

    d_sub: Dataset = target_run['d_sub']
    ref: Reference = target_run['ref']
    model_name = target_run['model']

    recipe, _ = load_recipe(study_cfg['dataset'], paths=paths)
    catalog = load_reference_catalog(paths=paths)
    pop_name = (d_sub.provenance.get('quality_control') or {}).get('population')
    pop_spec = (recipe.get('populations') or {}).get(pop_name, {}) if pop_name else {}
    man_id = pop_spec.get('probe_manifest') or recipe['annotations']['probe_manifest']
    man_asset = catalog['assets'][man_id]
    pos_base = int(man_asset.get('position_base', 1 if man_asset['format'] == 'illumina_csv' else 0))
    probe_build = str(man_asset['genome_build'])

    feats = d_sub.features.copy()
    probe_ids = feats.index.astype(str)
    n_probes = len(feats)

    # Attach optional UCSC hg19 CpG-island class
    cgi_arr = None
    if t2.get('cpg_islands'):
        cgi_asset, cgi_path = resolve_asset(catalog, t2['cpg_islands'], paths)
        islands = ucsc_cpg_islands(cgi_path)
        cgi_series = assign_cgi_class(
            feats, islands,
            position_base=pos_base,
            probe_assembly=probe_build,
            island_assembly=str(cgi_asset['genome_build']),
        )
        cgi_arr = cgi_series.to_numpy(dtype=object)

    # Attach optional Roadmap E003 hESC chromatin state
    esc_state = None
    if t2.get('esc_chromatin'):
        esc_asset, esc_path = resolve_asset(catalog, t2['esc_chromatin'], paths)
        esc_bed = chromhmm_bed(esc_path)
        esc_state = map_intervals(
            feats, esc_bed,
            position_base=pos_base,
            probe_assembly=probe_build,
            interval_assembly=str(esc_asset['genome_build']),
        )

    probe_type = feats['probe_type'].to_numpy(dtype=object) if 'probe_type' in feats.columns else None

    # Reference & evaluation indices
    ref_idx = d_sub.samples.index.get_indexer(ref.sample_ids)
    eval_idx = d_sub.samples.index.get_indexer(ref.evaluation_ids)
    q_ref = np.asarray(d_sub.beta[ref_idx], dtype=np.float64).mean(axis=0)
    samples_eval = d_sub.samples.iloc[eval_idx]

    bc_cfg = study_cfg.get('band_contrasts') or {}
    bc_pairs = bc_cfg.get('pairs') or DEFAULT_BAND_PAIRS
    bc_name = str(t2.get('band_contrast') or (study_cfg.get('replication_benchmarks') or {}).get('band_contrast') or 'mesa_band')
    min_band_n = int(bc_cfg.get('min_band_n', 5))
    n_boot = int(t2.get('n_boot', bc_cfg.get('n_boot', 500)))
    seed = int(t2.get('seed', bc_cfg.get('seed', 42)))
    epsilon = float((study_cfg.get('analysis') or {}).get('epsilon', 1e-6))

    export_dir.mkdir(parents=True, exist_ok=True)
    t2_meta: dict[str, Any] = {
        'model': model_name,
        'band_contrast': bc_name,
        'n_boot': n_boot,
        'seed': seed,
        'output': portable_path(export_dir, [('', paths.repo_root), ('<results_root>', paths.results_root)]),
        'modules': {},
    }

    # 1. Direction Profile (D1, D2, D4) on full evaluation cohort
    dir_profile_df, dir_summary_df = direction_profile(
        d_sub.beta[eval_idx],
        samples_eval,
        q_ref,
        time_col='time',
        covariates=list(model_spec.get('covariates') or []),
        categorical=list(model_spec.get('categorical') or []),
        cgi_class=cgi_arr,
        probe_type=probe_type,
        n_boot=n_boot,
        seed=seed,
    )
    dir_profile_df.to_csv(export_dir / 'direction_profile.csv', index=False)
    dir_summary_df.to_csv(export_dir / 'direction_summary.csv', index=False)
    t2_meta['modules']['direction_profile'] = {'status': 'ok', 'n_bins': int(len(dir_profile_df))}

    # Identify young/old evaluation donors for band-based Tier 2 modules (G4 and C1/C2/C3/C6/S1)
    pair_spec = bc_pairs.get(bc_name)
    young_idx = np.array([], dtype=np.int64)
    old_idx = np.array([], dtype=np.int64)
    if pair_spec is not None:
        ev_time = pd.to_numeric(samples_eval['time'], errors='raise').to_numpy(dtype=np.float64)
        ylo, yhi = float(pair_spec['young'][0]), float(pair_spec['young'][1])
        olo, ohi = float(pair_spec['old'][0]), float(pair_spec['old'][1])
        young_idx = eval_idx[(ev_time >= ylo) & (ev_time <= yhi)]
        old_idx = eval_idx[(ev_time >= olo) & (ev_time <= ohi)]

    g4_contrasts_df = pd.DataFrame()
    q_prof_df = pd.DataFrame()
    cat_contrasts_df = pd.DataFrame()
    s1_df = pd.DataFrame()
    c4_df = pd.DataFrame()
    i4_df = pd.DataFrame()
    e5_df = pd.DataFrame()
    i2_i3_df = pd.DataFrame()
    c1_c9_summary: dict[str, Any] = {'c1': None, 'c9': None}
    matched_obj: dict[str, Any] | None = None
    age_info = _band_age_summary(study_cfg, target_run, bc_name)
    cohort_span = age_info['span_years']

    # Resolve optional population-specific or study-level Loyfer lineage panel (C5, I4)
    lp_spec = None
    if isinstance(t2.get('lineage_panels_by_population'), dict) and pop_name in t2['lineage_panels_by_population']:
        lp_spec = t2['lineage_panels_by_population'][pop_name]
    elif t2.get('lineage_panel'):
        lp_spec = t2['lineage_panel']

    lineage_mask: np.ndarray | None = None
    lineage_label = ''
    if lp_spec:
        if isinstance(lp_spec, dict):
            lp_aid = str(lp_spec['asset'])
            lp_sel = lp_spec.get('lineage')
        else:
            lp_aid = str(lp_spec)
            lp_sel = None
        _, lpath = resolve_asset(catalog, lp_aid, paths)
        ldf = load_loyfer_lineage_panel(lpath, lineage=lp_sel)
        lineage_mask = np.asarray(probe_ids.isin(ldf.index), dtype=bool)
        lineage_label = f'{lp_aid}:{lp_sel}' if lp_sel else lp_aid

    if len(young_idx) >= min_band_n and len(old_idx) >= min_band_n:
        # 2. q-stratified profile (G4)
        q_prof_df, g4_contrasts_df, g4_diag = q_stratified_profile(
            d_sub.beta, ref_idx, young_idx, old_idx,
            cgi_class=cgi_arr, n_boot=n_boot, seed=seed, epsilon=epsilon,
        )
        q_prof_df.to_csv(export_dir / 'q_stratified_profile.csv', index=False)
        g4_contrasts_df.to_csv(export_dir / 'g4_contrasts.csv', index=False)
        t2_meta['modules']['q_stratified_profile'] = {'status': 'ok', 'n_young': int(len(young_idx)), 'n_old': int(len(old_idx)), **g4_diag}

        # 3. Matched-control Category Contrasts (C1, C2, C3, C4, C5, C6, S1)
        categories: dict[str, dict] = {}
        clock_names: list[str] = []
        for cname, aid in (t2.get('clocks') or {}).items():
            _, cpath = resolve_asset(catalog, aid, paths)
            clk_df = biolearn_clock_csv(cpath)
            categories[cname] = {
                'mask': np.asarray(probe_ids.isin(clk_df.index), dtype=bool),
                'family': 'clock',
                'claim': 'C2',
            }
            clock_names.append(cname)

        if esc_state is not None:
            esc_s = esc_state.fillna('').astype(str)
            categories['PC_PRC2_ESC'] = {'mask': (esc_s == '13_ReprPC').to_numpy(dtype=bool), 'family': 'polycomb', 'claim': 'C3'}
            categories['BIV_ESC'] = {'mask': esc_s.isin({'10_TssBiv', '11_BivFlnk'}).to_numpy(dtype=bool), 'family': 'polycomb', 'claim': 'C3'}

        if 'state' in feats.columns:
            own_s = feats['state'].fillna('').astype(str)
            categories['PC_ReprPC_own'] = {'mask': (own_s == '13_ReprPC').to_numpy(dtype=bool), 'family': 'polycomb', 'claim': 'C3'}
            categories['BIV_own'] = {'mask': own_s.isin({'10_TssBiv', '11_BivFlnk'}).to_numpy(dtype=bool), 'family': 'polycomb', 'claim': 'C3'}
            categories['REG_TssA_own'] = {'mask': (own_s == '1_TssA').to_numpy(dtype=bool), 'family': 'regulatory_active', 'claim': 'C6'}
            categories['REG_Enh_own'] = {'mask': own_s.isin({'6_EnhG', '7_Enh'}).to_numpy(dtype=bool), 'family': 'regulatory_active', 'claim': 'C6'}
            categories['REG_Tx_own'] = {'mask': own_s.isin({'4_Tx', '5_TxWk'}).to_numpy(dtype=bool), 'family': 'regulatory_active', 'claim': 'C6'}
            categories['REG_Het_own'] = {'mask': (own_s == '9_Het').to_numpy(dtype=bool), 'family': 'regulatory_het', 'claim': 'C7'}

        if lineage_mask is not None:
            categories['ID_lineage'] = {
                'mask': lineage_mask,
                'family': 'identity',
                'claim': 'C5',
            }

        # Monocyte-specific published 42 (I2) and 320 monocyte identity (I3) panels when available
        if pop_name.upper() in ('CD14', 'MONOCYTE', 'MONOCYTES'):
            for cat_key, aid, lin_arg, clm in (
                ('ID_published_42', 'loyfer_published_blood_markers', 'primary_mono_t', 'I2'),
                ('ID_monocyte_320', 'loyfer_monocyte_identity_320', 'Monocyte', 'I3'),
            ):
                if aid in catalog['assets']:
                    _, apath = resolve_asset(catalog, aid, paths)
                    adf = load_loyfer_lineage_panel(apath, lineage=lin_arg)
                    amask = np.asarray(probe_ids.isin(adf.index), dtype=bool)
                    if int(amask.sum()) >= 10:
                        categories[cat_key] = {'mask': amask, 'family': 'identity', 'claim': clm}

        max_tr = int(t2.get('max_treated', 20_000))
        matched_obj = match_category_controls(
            d_sub.beta, ref_idx, categories,
            cgi_class=cgi_arr, probe_type=probe_type,
            max_treated=max_tr,
        )
        # Full Part I S1 pair families: clock vs Polycomb/bivalent, Polycomb/bivalent vs identity, clock vs identity
        s1_pairs: list[tuple[str, str]] = [
            (cn, pc) for cn in clock_names for pc in ('PC_PRC2_ESC', 'BIV_ESC') if pc in categories
        ]
        if 'ID_lineage' in categories:
            s1_pairs.extend([(pc, 'ID_lineage') for pc in ('PC_PRC2_ESC', 'BIV_ESC') if pc in categories])
            s1_pairs.extend([(cn, 'ID_lineage') for cn in clock_names])

        t2_inf_method = str(t2.get('inference_method', bc_cfg.get('inference_method', 'auto')))
        t2_covs = list(model_spec.get('covariates') or [])
        t2_cats = list(model_spec.get('categorical') or [])
        try:
            cat_contrasts_df, cat_bal_df, s1_df, cat_diag = matched_category_contrasts(
                d_sub.beta, ref_idx, young_idx, old_idx, categories,
                cgi_class=cgi_arr, probe_type=probe_type,
                max_treated=max_tr,
                s1_pairs=s1_pairs,
                samples=d_sub.samples,
                covariates=t2_covs,
                categorical=t2_cats,
                min_band_n=min_band_n,
                inference_method=t2_inf_method,
                record_bootstrap_comparison=(t2_inf_method != 'bootstrap'),
                n_boot=n_boot, seed=seed, epsilon=epsilon,
                precomputed_match=matched_obj,
            )
        except ValueError as exc:
            if 'Insufficient complete-case donors' in str(exc):
                cat_contrasts_df, cat_bal_df, s1_df, cat_diag = matched_category_contrasts(
                    d_sub.beta, ref_idx, young_idx, old_idx, categories,
                    cgi_class=cgi_arr, probe_type=probe_type,
                    max_treated=max_tr,
                    s1_pairs=s1_pairs,
                    inference_method=t2_inf_method,
                    record_bootstrap_comparison=(t2_inf_method != 'bootstrap'),
                    n_boot=n_boot, seed=seed, epsilon=epsilon,
                    precomputed_match=matched_obj,
                )
            else:
                raise
        cat_contrasts_df.to_csv(export_dir / 'category_contrasts.csv', index=False)
        cat_bal_df.to_csv(export_dir / 'category_matching_balance.csv', index=False)
        s1_df.to_csv(export_dir / 's1_crossover_contrasts.csv', index=False)
        c1_c9_summary = summarize_c1_c9_claims(cat_contrasts_df)
        if not cat_contrasts_df.empty and {'boot_se_bootstrap', 'ci_low_bootstrap', 'ci_high_bootstrap'} <= set(cat_contrasts_df.columns):
            cat_boot_view = cat_contrasts_df.copy()
            if 'estimate_plugin' in cat_boot_view.columns:
                cat_boot_view['excess_estimate'] = cat_boot_view['estimate_plugin']
            cat_boot_view['boot_se'] = cat_boot_view['boot_se_bootstrap']
            cat_boot_view['ci_low'] = cat_boot_view['ci_low_bootstrap']
            cat_boot_view['ci_high'] = cat_boot_view['ci_high_bootstrap']
            c1_boot_d = summarize_c1_c9_claims(cat_boot_view).get('c1')
            if c1_c9_summary.get('c1') is not None and c1_boot_d is not None:
                c1_c9_summary['c1']['verdict_old_bootstrap'] = str(c1_boot_d['verdict'])
                c1_c9_summary['c1']['inference_method'] = str(cat_diag.get('inference_method', 'jackknife'))
        e5_df = evaluate_e5_divergence_entropy(cat_contrasts_df, q_prof_df)
        if not e5_df.empty:
            e5_df.to_csv(export_dir / 'e5_divergence_entropy.csv', index=False)

        # Claims I2 / I3: monocyte identity mean |slope| vs matched controls (when monocyte panels present)
        if any(k in categories for k in ('ID_published_42', 'ID_monocyte_320')):
            i2_i3_df = evaluate_identity_abs_slope_contrast(
                d_sub.beta, ref_idx, eval_idx, samples_eval, categories,
                time_col='time',
                covariates=list(model_spec.get('covariates') or []),
                categorical=list(model_spec.get('categorical') or []),
                cgi_class=cgi_arr, probe_type=probe_type,
                target_categories=('ID_published_42', 'ID_monocyte_320'),
                min_matched=10, n_boot=min(n_boot, 300), seed=seed,
                precomputed_match=matched_obj,
            )
            if not i2_i3_df.empty:
                i2_i3_df.to_csv(export_dir / 'i2_i3_identity_abs_slope.csv', index=False)

        t2_meta['modules']['matched_category_contrasts'] = {
            'status': 'ok',
            'n_categories': int(len(categories)),
            'n_matched_categories': int((cat_bal_df['status'] == 'matched').sum()) if not cat_bal_df.empty else 0,
            'n_s1_pairs': int(len(s1_df)),
            'lineage_panel': lineage_label or None,
            'c1_summary': c1_c9_summary.get('c1'),
            'c9_summary': c1_c9_summary.get('c9'),
            **cat_diag,
        }

        # 4. C4: Polycomb/bivalent low-q (q < 0.20) signed-slope relative hypermethylation
        c4_df = polycomb_lowq_hypermethylation(
            d_sub.beta, ref_idx, eval_idx, samples_eval, categories,
            time_col='time',
            covariates=list(model_spec.get('covariates') or []),
            categorical=list(model_spec.get('categorical') or []),
            cgi_class=cgi_arr, probe_type=probe_type,
            young_idx=young_idx, old_idx=old_idx,
            n_boot=n_boot, seed=seed,
            precomputed_match=matched_obj,
        )
        c4_df.to_csv(export_dir / 'c4_lowq_hypermethylation.csv', index=False)
        t2_meta['modules']['c4_lowq_hypermethylation'] = {
            'status': 'ok' if not c4_df.empty else 'skipped',
            'n_categories': int(len(c4_df)),
        }
    else:
        t2_meta['modules']['q_stratified_profile'] = {'status': 'skipped', 'reason': f'insufficient donors in {bc_name} (n_young={len(young_idx)}, n_old={len(old_idx)})'}
        t2_meta['modules']['matched_category_contrasts'] = {'status': 'skipped', 'reason': f'insufficient donors in {bc_name}'}
        t2_meta['modules']['c4_lowq_hypermethylation'] = {'status': 'skipped', 'reason': f'insufficient donors in {bc_name}'}
        # Even when band contrast is sparse, match ID_lineage on ref_idx so continuous I4 still evaluates
        if lineage_mask is not None:
            matched_obj = match_category_controls(
                d_sub.beta, ref_idx,
                {'ID_lineage': {'mask': lineage_mask, 'family': 'identity', 'claim': 'C5'}},
                cgi_class=cgi_arr, probe_type=probe_type,
                max_treated=int(t2.get('max_treated', 20_000)),
            )

    # 5. I4: Between-donor residual dispersion trend (dB/decade) on All CpGs + matched ID_lineage
    i4_weights = matched_obj['weights'] if matched_obj is not None else None
    i4_cats = ['ID_lineage'] if (i4_weights and 'ID_lineage__treated' in i4_weights) else []
    i4_df = residual_dispersion_trend(
        d_sub.beta, eval_idx, samples_eval,
        time_col='time',
        covariates=list(model_spec.get('covariates') or []),
        categorical=list(model_spec.get('categorical') or []),
        matched_weights=i4_weights,
        category_names=i4_cats,
        n_boot=n_boot, seed=seed,
    )
    i4_df.to_csv(export_dir / 'i4_residual_dispersion.csv', index=False)
    t2_meta['modules']['i4_residual_dispersion'] = {
        'status': 'ok' if not i4_df.empty else 'skipped',
        'n_rows': int(len(i4_df)),
        'lineage_panel': lineage_label or None,
    }

    rows = _evaluate_tier2_benchmarks(
        study_cfg, pop_name, model_name,
        dir_summary_df=dir_summary_df,
        g4_contrasts_df=g4_contrasts_df,
        cat_contrasts_df=cat_contrasts_df,
        s1_df=s1_df,
        c4_df=c4_df,
        i4_df=i4_df,
        e5_df=e5_df,
        i2_i3_df=i2_i3_df,
        c1_c9_summary=c1_c9_summary,
        cohort_span_years=cohort_span,
        age_info=age_info,
        paths=paths,
    )
    return t2_meta, rows


def _evaluate_tier2_benchmarks(
    study_cfg: dict,
    pop_name: str,
    model_name: str,
    *,
    dir_summary_df: pd.DataFrame,
    g4_contrasts_df: pd.DataFrame,
    cat_contrasts_df: pd.DataFrame,
    s1_df: pd.DataFrame,
    c4_df: pd.DataFrame | None = None,
    i4_df: pd.DataFrame | None = None,
    e5_df: pd.DataFrame | None = None,
    i2_i3_df: pd.DataFrame | None = None,
    c1_c9_summary: dict[str, Any] | None = None,
    cohort_span_years: float | None = None,
    age_info: dict[str, float | None] | None = None,
    paths: PathConfig,
) -> list[dict]:
    """Classify pre-specified Tier 2 claims (G4, D1, D2, C1-C6, C5_not_stable, C9, E5, I2-I4, S1) verbatim."""
    bench_cfg = study_cfg.get('replication_benchmarks') or {}
    est_rel = str(bench_cfg.get('estimands_file', 'analyses/02_cross_population_replication/replication_plan/estimands.csv'))
    est_path = _resolve_estimands_path(paths, est_rel)
    est_df = pd.read_csv(est_path).set_index('estimand') if est_path is not None else pd.DataFrame()
    standing = study_cfg['standing']
    ainfo = age_info or {}
    rows: list[dict] = []

    def _bench(key: str, *, scale_by_span: bool = False) -> float:
        if est_df.empty or key not in est_df.index:
            return float('nan')
        val = float(est_df.loc[key, 'estimate'])
        if not scale_by_span:
            return val
        sc_mode = ESTIMAND_SPAN_SCALING.get(key, 'linear')
        if sc_mode == 'composite':
            sc_mode = 'linear'
        return scale_benchmark_for_span(
            val, cohort_span_years, scaling=sc_mode,
            ref_age_mean=ainfo.get('ref_age_mean'),
            young_age_mean=ainfo.get('young_age_mean'),
            old_age_mean=ainfo.get('old_age_mean'),
        )

    # G4: mid-q [0.4, 0.6) relative departure L_D_db exceeds low (<0.05) and high (>=0.9)
    if not g4_contrasts_df.empty:
        for cname in ('mid_vs_low_L_D_db', 'mid_vs_high_L_D_db'):
            sub = g4_contrasts_df[g4_contrasts_df['contrast'] == cname]
            if not sub.empty:
                r0 = sub.iloc[0]
                est, lo, hi = float(r0['estimate']), float(r0['ci_low']), float(r0['ci_high'])
                verdict = 'not_estimable' if not np.isfinite(lo) else ('replicated' if lo > 0 else ('contradicted' if hi < 0 else 'uninformative'))
                rows.append({
                    'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                    'claim': 'G4', 'estimand': cname, 'metric': f'q_profile:{cname}', 'unit': 'dB',
                    'estimate': round(est, 4), 'ci_low': round(lo, 4) if np.isfinite(lo) else np.nan,
                    'ci_high': round(hi, 4) if np.isfinite(hi) else np.nan,
                    'mesa_benchmark': np.nan, 'verdict': verdict,
                    'note': f'{r0["bin_a"]} minus {r0["bin_b"]} on L_D_db',
                })

    # D1 & D2 from direction_summary_df
    if not dir_summary_df.empty:
        # D2 zero crossing below 0.5
        sub_d2 = dir_summary_df[dir_summary_df['metric'] == 'zero_crossing_below_half']
        if not sub_d2.empty:
            r0 = sub_d2.iloc[0]
            est, lo, hi = float(r0['estimate']), float(r0['ci_low']), float(r0['ci_high'])
            bval = _bench('zero_q')
            verdict = classify_replication(est, lo, hi, bval) if np.isfinite(bval) else (
                'not_estimable' if not np.isfinite(lo) else ('replicated' if lo > 0 else ('contradicted' if hi < 0 else 'uninformative'))
            )
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'D2', 'estimand': 'zero_q', 'metric': 'direction:0.5_minus_q_star', 'unit': 'beta',
                'estimate': round(est, 4) if np.isfinite(est) else np.nan,
                'ci_low': round(lo, 4) if np.isfinite(lo) else np.nan,
                'ci_high': round(hi, 4) if np.isfinite(hi) else np.nan,
                'mesa_benchmark': bval, 'verdict': verdict, 'note': str(r0['note']),
            })
        # D1 CGI vs NonIsland slope difference at 0.1<=q<0.3 (positive expected)
        sub_d1 = dir_summary_df[dir_summary_df['metric'] == 'island_minus_nonisland_slope_q10_30']
        if not sub_d1.empty:
            r0 = sub_d1.iloc[0]
            est, lo, hi = float(r0['estimate']) * 1e3, float(r0['ci_low']) * 1e3, float(r0['ci_high']) * 1e3
            verdict = 'not_estimable' if not np.isfinite(lo) else ('replicated' if lo > 0 else ('contradicted' if hi < 0 else 'uninformative'))
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'D1', 'estimand': 'cgi_vs_nonisland_q10_30', 'metric': 'direction:island_minus_nonisland_q10_30',
                'unit': '1e-3 beta / decade', 'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': np.nan, 'verdict': verdict, 'note': str(r0['note']),
            })
        # D1 Non-island slope at 0.2<=q<0.5 (negative expected = moving away from 0.5)
        sub_d1b = dir_summary_df[dir_summary_df['metric'] == 'nonisland_mean_slope_q20_50']
        if not sub_d1b.empty:
            r0 = sub_d1b.iloc[0]
            est, lo, hi = float(r0['estimate']) * 1e3, float(r0['ci_low']) * 1e3, float(r0['ci_high']) * 1e3
            verdict = 'not_estimable' if not np.isfinite(hi) else ('replicated' if hi < 0 else ('contradicted' if lo > 0 else 'uninformative'))
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'D1', 'estimand': 'nonisland_away_from_half_q20_50', 'metric': 'direction:nonisland_slope_q20_50',
                'unit': '1e-3 beta / decade', 'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': np.nan, 'verdict': verdict, 'note': str(r0['note']),
            })

    # C2, C3, C6 matched-control category excesses (units: 1e-5 beta^2 matching estimands.csv)
    if not cat_contrasts_df.empty:
        cat_specs = [
            ('C2', 'CLK_Hannum', 'delta_Bc', 'hannum', 1e5, '1e-5 beta^2'),
            ('C2', 'CLK_Horvath1', 'delta_Bc', 'horvath', 1e5, '1e-5 beta^2'),
            ('C2', 'CLK_PhenoAge', 'delta_Bc', None, 1e5, '1e-5 beta^2'),
            ('C3', 'PC_PRC2_ESC', 'delta_s2', 'prc2_esc', 1e5, '1e-5 beta^2'),
            ('C3', 'BIV_ESC', 'delta_s2', 'biv_esc', 1e5, '1e-5 beta^2'),
            ('C6', 'REG_TssA_own', 'delta_s2', 'tssa', 1e5, '1e-5 beta^2'),
            ('C6', 'REG_Enh_own', 'delta_s2', 'enh', 1e5, '1e-5 beta^2'),
            ('C6', 'REG_Tx_own', 'delta_s2', 'tx', 1e5, '1e-5 beta^2'),
            ('C5', 'ID_lineage', 'delta_s2', 'identity', 1e5, '1e-5 beta^2'),
        ]
        for claim_id, cat_name, metric, est_key, scale, unit_label in cat_specs:
            sub = cat_contrasts_df[(cat_contrasts_df['category'] == cat_name) & (cat_contrasts_df['metric'] == metric)]
            if sub.empty:
                continue
            r0 = sub.iloc[0]
            est = float(r0['excess_estimate']) * scale
            lo = float(r0['ci_low']) * scale
            hi = float(r0['ci_high']) * scale
            raw_val = float(est_df.loc[est_key, 'estimate']) if (est_key and not est_df.empty and est_key in est_df.index) else float('nan')
            bval = _bench(est_key, scale_by_span=True) if est_key else float('nan')
            bval_legacy_lin = (
                scale_benchmark_for_span(raw_val, cohort_span_years, scaling='linear')
                if np.isfinite(raw_val) else float('nan')
            )
            if np.isfinite(bval):
                verdict = classify_replication(est, lo, hi, bval)
                verdict_legacy = classify_replication(est, lo, hi, bval_legacy_lin) if np.isfinite(bval_legacy_lin) else verdict
            else:
                verdict = 'not_estimable' if not np.isfinite(lo) else ('replicated' if lo > 0 else ('contradicted' if hi < 0 else 'uninformative'))
                verdict_legacy = verdict

            has_quad_sens = bool(est_key and (est_key in DELTA_S2_SCALING_SENSITIVITY_ESTIMANDS) and np.isfinite(raw_val))
            bench_quad = (
                scale_benchmark_for_span(
                    raw_val, cohort_span_years, scaling='quadratic',
                    ref_age_mean=ainfo.get('ref_age_mean'),
                    young_age_mean=ainfo.get('young_age_mean'),
                    old_age_mean=ainfo.get('old_age_mean'),
                )
                if has_quad_sens else float('nan')
            )
            verdict_quad = classify_replication(est, lo, hi, bench_quad) if has_quad_sens else ''
            scaling_changed = bool(has_quad_sens and (verdict_quad != verdict))
            inf_m = str(r0['inference_method']) if ('inference_method' in r0.index and pd.notna(r0['inference_method'])) else 'bootstrap'
            if 'ci_low_bootstrap' in r0.index and pd.notna(r0['ci_low_bootstrap']) and pd.notna(r0['ci_high_bootstrap']):
                blo, bhi = float(r0['ci_low_bootstrap']) * scale, float(r0['ci_high_bootstrap']) * scale
                est_boot = float(r0['estimate_plugin']) * scale if ('estimate_plugin' in r0.index and pd.notna(r0['estimate_plugin'])) else est
                if np.isfinite(bval):
                    v_old_boot = classify_replication(est_boot, blo, bhi, bval)
                else:
                    v_old_boot = 'not_estimable' if not np.isfinite(blo) else ('replicated' if blo > 0 else ('contradicted' if bhi < 0 else 'uninformative'))
            else:
                v_old_boot = verdict
            inf_changed = bool(v_old_boot != verdict)
            note_txt = f'1:k matched controls (n_matched={int(r0["n_matched"])}, n_ctrl={int(r0["n_controls"])})'
            if scaling_changed:
                note_txt += f'; quad_scaling={verdict_quad} (bench_quad={bench_quad:.4g})'
            if inf_changed:
                note_txt += f'; old_bootstrap={v_old_boot} (new {inf_m}={verdict})'
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': claim_id, 'estimand': est_key or f'{cat_name}_{metric}',
                'metric': f'{cat_name}:{metric}_excess', 'unit': unit_label,
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': round(bval, 4) if np.isfinite(bval) else np.nan,
                'mesa_benchmark_quad': round(bench_quad, 4) if np.isfinite(bench_quad) else np.nan,
                'verdict': verdict,
                'verdict_legacy': verdict_legacy,
                'verdict_quad_scaling': verdict_quad,
                'scaling_verdict_changed': scaling_changed,
                'inference_method': inf_m,
                'verdict_old_bootstrap': v_old_boot,
                'inference_verdict_changed': inf_changed,
                'rule_status': 'span_scaling_amended' if verdict_legacy != verdict else 'prespecified',
                'note': note_txt,
            })

        # Secondary C5_not_stable (ADR-0008:34, ADR-0011): non-inferiority margin (10e-5 at MESA span)
        # amended after results were seen (post hoc; Guardrail #13), NOT pre-specified.
        sub_c5ns = cat_contrasts_df[(cat_contrasts_df['category'] == 'ID_lineage') & (cat_contrasts_df['metric'] == 'delta_Bc')]
        if not sub_c5ns.empty:
            r0 = sub_c5ns.iloc[0]
            est = float(r0['excess_estimate']) * 1e5
            lo = float(r0['ci_low']) * 1e5
            hi = float(r0['ci_high']) * 1e5
            ni_margin = scale_benchmark_for_span(
                C5_NOT_STABLE_NI_MARGIN_MESA_1E5, cohort_span_years, scaling='quadratic',
                ref_age_mean=ainfo.get('ref_age_mean'),
                young_age_mean=ainfo.get('young_age_mean'),
                old_age_mean=ainfo.get('old_age_mean'),
            )
            v_ns = classify_c5_not_stable(est, lo, hi, non_inferiority_margin=ni_margin)
            v_ns_legacy = 'not_estimable' if not np.isfinite(hi) else ('contradicted' if hi < 0.0 else 'replicated')
            inf_m = str(r0['inference_method']) if ('inference_method' in r0.index and pd.notna(r0['inference_method'])) else 'bootstrap'
            if 'ci_low_bootstrap' in r0.index and pd.notna(r0['ci_low_bootstrap']) and pd.notna(r0['ci_high_bootstrap']):
                est_boot = float(r0['estimate_plugin']) * 1e5 if ('estimate_plugin' in r0.index and pd.notna(r0['estimate_plugin'])) else est
                v_ns_old_boot = classify_c5_not_stable(
                    est_boot, float(r0['ci_low_bootstrap']) * 1e5, float(r0['ci_high_bootstrap']) * 1e5,
                    non_inferiority_margin=ni_margin,
                )
            else:
                v_ns_old_boot = v_ns
            inf_changed = bool(v_ns_old_boot != v_ns)
            c5_note = (
                f'amended after results were seen (post hoc; ADR-0011): non-inferiority margin=-{ni_margin:.2f} '
                f'1e-5 beta^2 (CI_low>-margin passes, CI_high<0 contradicts; legacy={v_ns_legacy}; '
                f'n_matched={int(r0["n_matched"])})'
            )
            if inf_changed:
                c5_note += f'; old_bootstrap={v_ns_old_boot} (new {inf_m}={v_ns})'
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'C5_not_stable', 'estimand': 'identity_delta_Bc_excess',
                'metric': 'ID_lineage:delta_Bc_excess', 'unit': '1e-5 beta^2',
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': round(-ni_margin, 4),
                'verdict': v_ns,
                'verdict_legacy': v_ns_legacy,
                'scaling_verdict_changed': False,
                'inference_method': inf_m,
                'verdict_old_bootstrap': v_ns_old_boot,
                'inference_verdict_changed': inf_changed,
                'rule_status': C5_NOT_STABLE_RULE_STATUS,
                'note': c5_note,
            })

    # C1 (omnibus functional divergence; rule amended after results were seen (post hoc)) & C9
    if c1_c9_summary:
        c1_d = c1_c9_summary.get('c1')
        if c1_d is not None:
            fams = ','.join(c1_d.get('significant_families') or [])
            cats = ','.join((c1_d.get('significant_categories') or [])[:6])
            c1_rule_note = c1_d.get('rule_note', '')
            c1_legacy = str(c1_d.get('verdict_legacy', c1_d['verdict']))
            c1_inf = str(c1_d.get('inference_method', 'jackknife' if not cat_contrasts_df.empty and 'inference_method' in cat_contrasts_df.columns and str(cat_contrasts_df['inference_method'].iloc[0]) == 'jackknife' else 'bootstrap'))
            c1_old_boot = str(c1_d.get('verdict_old_bootstrap', c1_d['verdict']))
            c1_inf_chg = bool(c1_old_boot != str(c1_d['verdict']))
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'C1', 'estimand': 'omnibus_functional_divergence',
                'metric': 'categories:bh_sig_components', 'unit': 'count',
                'estimate': float(c1_d['n_bh_significant']), 'ci_low': np.nan, 'ci_high': np.nan,
                'mesa_benchmark': np.nan,
                'verdict': str(c1_d['verdict']),
                'verdict_legacy': c1_legacy,
                'scaling_verdict_changed': False,
                'inference_method': c1_inf,
                'verdict_old_bootstrap': c1_old_boot,
                'inference_verdict_changed': c1_inf_chg,
                'rule_status': str(c1_d.get('rule_status', 'amended after results were seen (post hoc)')),
                'note': (
                    f"amended after results were seen (post hoc; ADR-0011): "
                    f"{c1_d['n_bh_significant']}/{c1_d['n_component_tests']} tests BH q<0.05 across "
                    f"{c1_d['n_categories_bh_significant']} cats / {c1_d.get('n_families_bh_significant', 0)} families "
                    f"(min q={c1_d['min_q_bh']:.3g}; cats={cats or 'none'}; fams={fams or 'none'}; legacy={c1_legacy}"
                    f"{'; old_bootstrap=' + c1_old_boot if c1_inf_chg else ''}"
                    f"{'; ' + c1_rule_note if c1_rule_note else ''})"
                ),
            })
        c9_d = c1_c9_summary.get('c9')
        if c9_d is not None:
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'C9', 'estimand': 'total_departure_masks_components',
                'metric': 'categories:masked_or_opposing_count', 'unit': 'count',
                'estimate': float(c9_d['n_masked_or_opposing']), 'ci_low': np.nan, 'ci_high': np.nan,
                'mesa_benchmark': np.nan, 'verdict': str(c9_d['verdict']),
                'note': f"{c9_d['n_masked_or_opposing']}/{c9_d['n_categories_checked']} categories with opposing or total-masked components ({','.join(c9_d['examples'][:6])})",
            })

    # E5: divergence rises while within-donor entropy falls (lineage markers & interior q)
    if e5_df is not None and not e5_df.empty:
        for r in e5_df.itertuples(index=False):
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'E5', 'estimand': f'e5_{r.regime}',
                'metric': f'E5:{r.regime}:delta_H_within', 'unit': '1e-3 bits',
                'estimate': round(float(r.delta_H_within) * 1e3, 4),
                'ci_low': round(float(r.delta_H_within_ci_low) * 1e3, 4),
                'ci_high': round(float(r.delta_H_within_ci_high) * 1e3, 4),
                'mesa_benchmark': np.nan, 'verdict': str(r.verdict),
                'note': f'delta_KL_obs={float(r.delta_KL_obs)*1e3:+.3f} [{float(r.delta_KL_obs_ci_low)*1e3:+.3f}, {float(r.delta_KL_obs_ci_high)*1e3:+.3f}] (1e-3 bits)',
            })

    # I2 / I3: monocyte lineage-identity markers mean |slope| excess vs matched controls (null benchmark 0.0)
    if i2_i3_df is not None and not i2_i3_df.empty:
        for r in i2_i3_df.itertuples(index=False):
            est = float(r.excess_abs_slope) * 1e3
            lo = float(r.ci_low) * 1e3
            hi = float(r.ci_high) * 1e3
            verdict = classify_replication(est, lo, hi, 0.0)
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': str(r.claim), 'estimand': f'{r.category}_mean_abs_slope_excess',
                'metric': f'{r.category}:mean_abs_slope_excess', 'unit': '1e-3 beta / decade',
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': 0.0, 'verdict': verdict,
                'note': f'null benchmark (0.0); treated={float(r.treated_mean_abs_slope)*1e3:.3f}, ctrl={float(r.control_mean_abs_slope)*1e3:.3f} (n_matched={int(r.n_matched)})',
            })

    # C4: Polycomb/bivalent low-q (q < 0.20) signed-slope relative hypermethylation
    if c4_df is not None and not c4_df.empty:
        for cat_name in ('PC_PRC2_ESC', 'BIV_ESC'):
            sub = c4_df[c4_df['category'] == cat_name]
            if sub.empty:
                continue
            r0 = sub.iloc[0]
            est = float(r0['excess_slope']) * 1e3
            lo = float(r0['ci_low']) * 1e3
            hi = float(r0['ci_high']) * 1e3
            verdict = 'not_estimable' if not np.isfinite(lo) else ('replicated' if lo > 0 else ('contradicted' if hi < 0 else 'uninformative'))
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'C4', 'estimand': f'{cat_name}_lowq_hypermethylation',
                'metric': f'{cat_name}:lowq_slope_excess', 'unit': '1e-3 beta / decade',
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': np.nan, 'verdict': verdict,
                'note': f'q<{float(r0["q_max"]):g} 1:k matched controls (n_lowq={int(r0["n_matched_lowq"])}, q_t={float(r0["q_mean_treated"]):.3f}, q_c={float(r0["q_mean_control"]):.3f})',
            })

    # I4: Between-donor residual dispersion trend (All CpGs, dB/decade) and lineage-identity excess (dB/decade)
    if i4_df is not None and not i4_df.empty:
        sub_all = i4_df[i4_df['category'] == 'All']
        if not sub_all.empty:
            r0 = sub_all.iloc[0]
            est, lo, hi = float(r0['estimate']), float(r0['ci_low']), float(r0['ci_high'])
            verdict = classify_replication(est, lo, hi, 0.70)
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'I4', 'estimand': 'residual_dispersion_db_slope',
                'metric': 'All:L_N_db_slope', 'unit': 'dB / decade',
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': 0.70, 'verdict': verdict,
                'note': f'LOO residual power slope (n_eval={int(r0["n_eval"])}, probes={int(r0["n_probes"]):,})',
            })
        sub_id = i4_df[i4_df['category'] == 'ID_lineage']
        if not sub_id.empty:
            r0 = sub_id.iloc[0]
            est, lo, hi = float(r0['estimate']), float(r0['ci_low']), float(r0['ci_high'])
            verdict = classify_replication(est, lo, hi, -0.82)
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'I4', 'estimand': 'identity_residual_dispersion_db_excess',
                'metric': 'ID_lineage:L_N_db_excess', 'unit': 'dB / decade',
                'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                'mesa_benchmark': -0.82, 'verdict': verdict,
                'note': f'1:k matched LOO residual dispersion excess (n_id={int(r0["n_probes"])}, treated={float(r0["treated_slope_db"]):+.3f}, ctrl={float(r0["control_slope_db"]):+.3f})',
            })

    # S1: direct component contrasts across ALL Part I pair families (clock vs PC_PRC2_ESC & BIV_ESC,
    # Polycomb/bivalent vs ID_lineage, clock vs ID_lineage)
    if not s1_df.empty:
        for r in s1_df.itertuples(index=False):
            ptype = getattr(r, 'pair_type', 'clock_vs_polycomb')
            bc_est, bc_lo, bc_hi = float(r.diff_delta_Bc) * 1e5, float(r.diff_delta_Bc_ci_low) * 1e5, float(r.diff_delta_Bc_ci_high) * 1e5
            s2_est, s2_lo, s2_hi = float(r.diff_delta_s2) * 1e5, float(r.diff_delta_s2_ci_low) * 1e5, float(r.diff_delta_s2_ci_high) * 1e5
            if ptype == 'clock_vs_polycomb':
                if not (np.isfinite(bc_lo) and np.isfinite(s2_hi)):
                    verdict = 'not_estimable'
                elif bc_lo > 0.0 and s2_hi < 0.0:
                    verdict = 'replicated'
                elif bc_hi < 0.0 or s2_lo > 0.0:
                    verdict = 'contradicted'
                else:
                    verdict = 'uninformative'
                note = f'clock_vs_polycomb crossover (Bc>0 & s2<0); diff_s2={s2_est:.2f} [{s2_lo:.2f}, {s2_hi:.2f}] (1e-5 beta^2)'
            elif ptype == 'polycomb_vs_identity':
                if not np.isfinite(s2_lo):
                    verdict = 'not_estimable'
                elif s2_lo > 0.0:
                    verdict = 'replicated'
                elif s2_hi < 0.0:
                    verdict = 'contradicted'
                else:
                    verdict = 'uninformative'
                note = f'polycomb_vs_identity dispersion contrast (s2>0); diff_s2={s2_est:.2f} [{s2_lo:.2f}, {s2_hi:.2f}] (1e-5 beta^2)'
            elif ptype == 'clock_vs_identity':
                if not (np.isfinite(bc_lo) and np.isfinite(s2_lo)):
                    verdict = 'not_estimable'
                elif bc_lo > 0.0 and s2_lo > 0.0:
                    verdict = 'replicated'
                elif bc_hi < 0.0 or s2_hi < 0.0:
                    verdict = 'contradicted'
                else:
                    verdict = 'uninformative'
                note = f'clock_vs_identity same-direction (Bc>0 & s2>0); diff_s2={s2_est:.2f} [{s2_lo:.2f}, {s2_hi:.2f}] (1e-5 beta^2)'
            else:
                verdict = 'uninformative'
                note = f'{ptype}; diff_s2={s2_est:.2f} [{s2_lo:.2f}, {s2_hi:.2f}]'
            rows.append({
                'tier': 'tier2', 'population': pop_name, 'standing': standing, 'model': model_name,
                'claim': 'S1', 'estimand': f'{r.category_a}_vs_{r.category_b}_{ptype}',
                'metric': f'S1:{r.category_a}_minus_{r.category_b}', 'unit': '1e-5 beta^2 (Bc)',
                'estimate': round(bc_est, 4), 'ci_low': round(bc_lo, 4), 'ci_high': round(bc_hi, 4),
                'mesa_benchmark': np.nan, 'verdict': verdict,
                'note': note,
            })
    return rows


def _render_study_report(summary: dict, rep_df: pd.DataFrame) -> str:
    lines = [
        f"# Study Report: {summary['id']}",
        '',
        f"- **Title**: {summary['title']}",
        f"- **Study Standing**: `{summary['standing']}` — {summary['standing_notes']}",
        f"- **Dataset**: `{summary['dataset']}` | **Populations**: {', '.join(f'`{p}`' for p in summary['populations'])}",
        f"- **Executed at**: `{summary['executed_at']}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation))**: Reference mismatch is not automatically '
        'molecular damage; between-individual dispersion is not cell-to-cell variability; cross-sectional age slopes are not '
        'measured molecular transition rates. Every pre-specified test—including null and contradictory outcomes—is reported verbatim.',
        '',
    ]
    for pop_name, pinfo in summary['population_runs'].items():
        ref = pinfo['reference']
        lines += [
            f"## Population: `{pop_name}`",
            '',
            f"- **Reference Profile**: rule=`{ref['rule']}`, n={ref['n_reference']}, ages `{ref['min_age']:g}`–`{ref['max_age']:g}` (median `{ref['median_age']:g}`)",
            f"- **Probe filter**: `{pinfo['probe_filter']['mode']}` ({pinfo['probe_filter']['n_after']:,} / {pinfo['probe_filter']['n_before']:,} probes)",
            '',
            '| Model | Role | n_ref | n_eval | Validation | Output |',
            '|---|---|---:|---:|---|---|',
        ]
        for mname, minfo in pinfo['models'].items():
            ok = 'PASS' if all(minfo['validation'].values()) else 'FAIL'
            lines.append(
                f"| `{mname}` | {minfo['role']} | {minfo['n_reference']} | {minfo['n_evaluation']} | **{ok}** | `{minfo['output']}` |"
            )
        if pinfo.get('tier2'):
            t2i = pinfo['tier2']
            mods = ', '.join(f"`{k}` ({v.get('status', '?')})" for k, v in (t2i.get('modules') or {}).items())
            lines += ['', f"- **Tier 2 Modules** (model=`{t2i['model']}`, output=`{t2i['output']}`): {mods}"]
        lines.append('')

    if not rep_df.empty:
        has_tier = 'tier' in rep_df.columns
        tiers = [('tier1', 'Pre-Specified Tier 1 Replication Summary'), ('tier2', 'Pre-Specified Tier 2 Claim Summary')] if has_tier else [(None, 'Pre-Specified Replication Summary')]
        for tkey, heading in tiers:
            sub_df = rep_df[rep_df['tier'] == tkey] if (has_tier and tkey is not None) else rep_df
            if sub_df.empty:
                continue
            lines += [
                f'## {heading}',
                '',
            ]
            if tkey == 'tier2' and set(sub_df['claim'].astype(str)) & {'C1', 'C5_not_stable'}:
                lines += [
                    '> **Guardrail #13**: The `C5_not_stable` non-inferiority margin (`10 × 10⁻⁵ β²` at 19.2-yr span) '
                    'and the `C1` multi-category/multi-family rule (`>= 2` categories across `>= 2` families) were '
                    '**amended after results were seen (post hoc)** (ADR-0011), not pre-specified.',
                    '',
                ]
            lines += [
                '| Population | Model | Claim | Metric | Unit | Estimate | 95% CI | MESA Benchmark | Verdict | Note |',
                '|---|---|---|---|---|---:|---|---:|---|---|',
            ]
            for r in sub_df.itertuples(index=False):
                ci = f'[{r.ci_low}, {r.ci_high}]' if pd.notna(r.ci_low) else 'n/a'
                est = f'{r.estimate}' if pd.notna(r.estimate) else 'n/a'
                bench = f'{r.mesa_benchmark}' if pd.notna(r.mesa_benchmark) else 'directional'
                lines.append(
                    f"| `{r.population}` | `{r.model}` | **{r.claim}** | `{r.metric}` | {r.unit} | {est} | {ci} | {bench} | **{r.verdict}** | {r.note} |"
                )
            lines.append('')

    if summary.get('paired_contrast'):
        pc = summary['paired_contrast']
        lines += [
            f"## Paired Population Contrast: `{pc['population_a']}` vs. `{pc['population_b']}`",
            '',
            f"- **Paired evaluation donors**: {pc['n_paired_eval']} | **Output**: `{pc['output']}`",
            '',
        ]
    return '\n'.join(lines) + '\n'


def check_study_design(
    study_or_path: str | Path,
    *,
    paths: PathConfig | None = None,
    populations: list[str] | None = None,
) -> dict:
    """Fast metadata-only dry-run: validates Study Config, checks Data Audit gate, and prints donor/band design."""
    cfg_paths = paths or load_paths()
    cfg, spath = load_study_config(study_or_path, paths=cfg_paths)
    errs = validate_study_config(cfg, paths=cfg_paths)
    if errs:
        raise StudyConfigError('; '.join(errs))

    ds_id = cfg['dataset']
    recipe, _ = load_recipe(ds_id, paths=cfg_paths)
    manifest = manifest_for_dataset(ds_id, paths=cfg_paths)
    full_meta = load_metadata_table(recipe, manifest, cfg_paths)
    target_pops = populations or _target_populations(cfg)

    out: dict[str, Any] = {'id': cfg['id'], 'standing': cfg['standing'], 'dataset': ds_id, 'populations': {}}
    for pname in target_pops:
        audit = audit_dataset(ds_id, population=pname, paths=cfg_paths, metadata_only=True)
        if audit['status'] == 'FAIL':
            raise StudyConfigError(f'Pre-run Data Audit FAILED for {ds_id}/{pname}; fix data/recipe issues before running')
        pspec = recipe['populations'][pname]
        sub = full_meta[_apply_filter(full_meta, pspec.get('filter'))].copy()
        pat = pspec.get('expected_absent_title_pattern', recipe['matrix'].get('expected_absent_title_pattern'))
        if pat:
            sub = sub[~sub['title'].str.contains(pat, regex=True)]
        sub.index = pd.Index(sub['__sample_key__'].astype(str), name='sample_id')
        integ = evaluate_sample_integrity(sub, recipe, pspec)
        s = integ['samples'].drop_duplicates('replicate_id').copy()
        s = apply_study_derived_covariates(s, cfg.get('derived_covariates'))
        ref_ids, ref_info = select_reference_ids(s, cfg['reference'])
        models_info = {}
        is_ref = s.index.astype(str).isin(set(ref_ids))
        for mname, mspec in cfg['models'].items():
            ev = s.loc[_filter_samples_mask(s, mspec.get('evaluate')) & (~is_ref)]
            models_info[mname] = {
                'role': mspec.get('role', 'sensitivity'),
                'n_evaluation': int(len(ev)),
                'age_range': [float(ev['time'].min()), float(ev['time'].max())] if len(ev) else [],
                'covariates': list(mspec.get('covariates') or []),
            }
        out['populations'][pname] = {'audit_metadata_status': audit['status'], 'reference': ref_info, 'models': models_info}
    return out


def run_study(
    study_or_path: str | Path,
    *,
    paths: PathConfig | None = None,
    models: list[str] | None = None,
    populations: list[str] | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Execute a verified declarative Study Config end-to-end and export tables + STUDY_REPORT.md."""
    cfg_paths = paths or load_paths()
    cfg, spath = load_study_config(study_or_path, paths=cfg_paths)
    errs = validate_study_config(cfg, paths=cfg_paths)
    if errs:
        raise StudyConfigError('; '.join(errs))

    ds_id = cfg['dataset']
    target_pops = populations or _target_populations(cfg)
    selected_models = models or list(cfg['models'].keys())
    unknown_m = sorted(set(selected_models) - set(cfg['models']))
    if unknown_m:
        raise StudyConfigError(f'Unknown model(s) {unknown_m}; study defines {sorted(cfg["models"])}')

    base_out = Path(out_dir).resolve() if out_dir else cfg_paths.resolve('results', cfg.get('output', f'studies/{cfg["id"]}'))
    if base_out.exists() and any(base_out.iterdir()) and not overwrite:
        raise FileExistsError(f'Refusing to overwrite study output folder: {base_out}; pass --overwrite or --out')

    export_per_cpg = bool((cfg.get('analysis') or {}).get('export_per_cpg', False))
    cohort_width = float(cfg.get('cohort_width', 10))
    primary_probe_filter = cfg.get('probe_filter', 'none')
    mask_sens_mode = cfg.get('probe_mask_sensitivity')

    pop_runs_summary: dict[str, Any] = {}
    pop_primary_objects: dict[str, dict] = {}
    replication_rows: list[dict] = []

    for pname in target_pops:
        # Mandatory pre-run Data Audit gate (metadata tier)
        audit = audit_dataset(ds_id, population=pname, paths=cfg_paths, metadata_only=True)
        if audit['status'] == 'FAIL':
            raise StudyConfigError(f'Pre-run Data Audit FAILED for {ds_id}/{pname}; cannot run study')

        raw_ds = load_from_recipe(ds_id, pname, paths=cfg_paths, allow_draft=False)
        raw_ds.samples = apply_study_derived_covariates(raw_ds.samples, cfg.get('derived_covariates'))
        raw_ds.samples['age_group'] = (pd.to_numeric(raw_ds.samples['time'], errors='raise') // cohort_width) * cohort_width

        ds, pf_info = apply_probe_filter(raw_ds, primary_probe_filter)
        ref_ids, ref_info = select_reference_ids(ds.samples, cfg['reference'])

        pop_root = base_out / pname if len(target_pops) > 1 else base_out
        model_objs: dict[str, dict] = {}
        model_summary: dict[str, Any] = {}
        primary_model_name = None

        for mname in selected_models:
            mspec = cfg['models'][mname]
            if mspec.get('role') == 'primary' and primary_model_name is None:
                primary_model_name = mname
            res_obj = _run_single_model(
                ds, ref_ids, cfg['reference'], mname, mspec, cfg,
                export_dir=pop_root / mname, overwrite=overwrite, export_per_cpg=export_per_cpg,
                paths=cfg_paths, study_path=spath,
            )
            model_objs[mname] = res_obj
            model_summary[mname] = {k: v for k, v in res_obj.items() if k not in ('results', 'd_sub', 'ref')}

        if primary_model_name is None:
            primary_model_name = selected_models[0]
        pop_primary_objects[pname] = model_objs[primary_model_name]

        # Probe Mask sensitivity pass on primary model (if requested and no subset filter overrides)
        if mask_sens_mode and mask_sens_mode != primary_probe_filter and primary_model_name in model_objs:
            ds_mask, mpf_info = apply_probe_filter(raw_ds, mask_sens_mode)
            ms_name = f'{primary_model_name}__mask_sensitivity'
            ms_obj = _run_single_model(
                ds_mask, ref_ids, cfg['reference'], ms_name, cfg['models'][primary_model_name], cfg,
                export_dir=pop_root / ms_name, overwrite=overwrite, export_per_cpg=False,
                paths=cfg_paths, study_path=spath,
            )
            model_summary[ms_name] = {k: v for k, v in ms_obj.items() if k not in ('results', 'd_sub', 'ref')}
            model_summary[ms_name]['probe_filter'] = mpf_info
            # Compact unmasked vs masked comparison on primary regression & band contrasts
            r_un = model_objs[primary_model_name]['results'].tables['regression_results']
            r_mk = ms_obj['results'].tables['regression_results']
            if not r_un.empty and not r_mk.empty:
                comp = r_un[['region', 'outcome', 'model', 'term', 'estimate', 'ci_low', 'ci_high', 'p_value']].merge(
                    r_mk[['region', 'outcome', 'model', 'term', 'estimate', 'ci_low', 'ci_high', 'p_value']],
                    on=['region', 'outcome', 'model', 'term'],
                    suffixes=('_unmasked', '_masked'),
                )
                comp['delta_estimate'] = comp['estimate_masked'] - comp['estimate_unmasked']
                comp.to_csv(pop_root / 'probe_mask_sensitivity_comparison.csv', index=False)

        # Reference Profile sensitivity passes (e.g. youngest_15pct)
        for rname, rspec in (cfg.get('reference_sensitivities') or {}).items():
            s_ref_ids, s_ref_info = select_reference_ids(ds.samples, rspec)
            rs_name = f'{primary_model_name}__ref_{rname}'
            rs_obj = _run_single_model(
                ds, s_ref_ids, rspec, rs_name, cfg['models'][primary_model_name], cfg,
                export_dir=pop_root / rs_name, overwrite=overwrite, export_per_cpg=False,
                paths=cfg_paths, study_path=spath,
            )
            model_summary[rs_name] = {k: v for k, v in rs_obj.items() if k not in ('results', 'd_sub', 'ref')}
            model_summary[rs_name]['reference'] = s_ref_info

        replication_rows.extend(
            _evaluate_replication_benchmarks(cfg, pname, model_objs[primary_model_name], model_objs, cfg_paths)
        )

        # Optional Phase 3 Tier 2 claim modules (G4, D1/D2/D4, C1/C2/C3/C6/S1)
        t2_meta = None
        t2_cfg = cfg.get('tier2') or {}
        if t2_cfg and t2_cfg.get('enabled', True):
            t2_model_name = (
                t2_cfg.get('model')
                or (cfg.get('replication_benchmarks') or {}).get('band_model')
                or primary_model_name
            )
            if t2_model_name in model_objs:
                t2_meta, t2_rows = _run_tier2_modules(
                    cfg, pname, model_objs[t2_model_name], cfg['models'][t2_model_name],
                    export_dir=pop_root / 'tier2', paths=cfg_paths,
                )
                replication_rows.extend(t2_rows)

        pop_runs_summary[pname] = {
            'reference': ref_info,
            'probe_filter': pf_info,
            'models': model_summary,
            'tier2': t2_meta,
        }

    # Optional Paired Population Contrast (e.g. GSE279509 NeuNPos vs Sox10Pos across 140 shared donors)
    paired_summary = None
    paired_cfg = cfg.get('paired_contrast')
    if paired_cfg and paired_cfg['population_a'] in pop_primary_objects and paired_cfg['population_b'] in pop_primary_objects:
        pa, pb = paired_cfg['population_a'], paired_cfg['population_b']
        oa, ob = pop_primary_objects[pa], pop_primary_objects[pb]
        p_out = base_out / f'paired_{pa}_vs_{pb}'
        p_out.mkdir(parents=True, exist_ok=True)
        level_df, slope_df, skip_df = paired_population_contrast(
            oa['results'].tables['sample_metrics'], oa['results'].metadata,
            ob['results'].tables['sample_metrics'], ob['results'].metadata,
            name_a=pa, name_b=pb,
            covariates=tuple(paired_cfg.get('covariates') or ()),
            categorical=tuple(paired_cfg.get('categorical') or ()),
        )
        level_df.to_csv(p_out / 'paired_level_contrasts.csv', index=False)
        slope_df.to_csv(p_out / 'paired_slope_contrasts.csv', index=False)
        skip_df.to_csv(p_out / 'paired_slope_skips.csv', index=False)

        # Paired-donor bootstrap Band Contrast difference on shared evaluation donors
        da, db = oa['d_sub'], ob['d_sub']
        ref_a_idx = da.samples.index.get_indexer(oa['ref'].sample_ids)
        ref_b_idx = db.samples.index.get_indexer(ob['ref'].sample_ids)
        ev_a = da.samples.loc[oa['ref'].evaluation_ids]
        ev_b = db.samples.loc[ob['ref'].evaluation_ids]
        rid_a = pd.Series(da.samples.index.get_indexer(ev_a.index), index=ev_a['replicate_id'].astype(str))
        rid_b = pd.Series(db.samples.index.get_indexer(ev_b.index), index=ev_b['replicate_id'].astype(str))
        shared_eval_rids = rid_a.index.intersection(rid_b.index)
        shared_times = pd.to_numeric(ev_a.set_index(ev_a['replicate_id'].astype(str)).loc[shared_eval_rids, 'time']).to_numpy(float)

        bc_pairs = (cfg.get('band_contrasts') or {}).get('pairs') or DEFAULT_BAND_PAIRS
        min_band_n = int((cfg.get('band_contrasts') or {}).get('min_band_n', 5))
        p_boot = int(paired_cfg.get('n_boot', 500))
        p_seed = int(paired_cfg.get('seed', 42))
        group_by = (cfg.get('analysis') or {}).get('group_by', 'region')
        ga = _feature_groups(da.features, group_by)
        gb = _feature_groups(db.features, group_by)
        # Check if reference sets are identical & aligned by replicate_id
        ref_rids_a = da.samples.iloc[ref_a_idx]['replicate_id'].astype(str).tolist()
        ref_rids_b = db.samples.iloc[ref_b_idx]['replicate_id'].astype(str).tolist()
        paired_ref_ok = (ref_rids_a == ref_rids_b)

        p_band_frames = []
        for cname, cspec in bc_pairs.items():
            ylo, yhi = float(cspec['young'][0]), float(cspec['young'][1])
            olo, ohi = float(cspec['old'][0]), float(cspec['old'][1])
            ym = (shared_times >= ylo) & (shared_times <= yhi)
            om = (shared_times >= olo) & (shared_times <= ohi)
            if ym.sum() >= min_band_n and om.sum() >= min_band_n:
                y_rids = shared_eval_rids[ym]
                o_rids = shared_eval_rids[om]
                p_band_frames.append(paired_band_contrast_bootstrap(
                    da.beta, db.beta,
                    ref_a_idx, ref_b_idx,
                    rid_a.loc[y_rids].to_numpy(np.int64), rid_b.loc[y_rids].to_numpy(np.int64),
                    rid_a.loc[o_rids].to_numpy(np.int64), rid_b.loc[o_rids].to_numpy(np.int64),
                    ga, gb, name_a=pa, name_b=pb, contrast_name=cname,
                    paired_reference=paired_ref_ok,
                    epsilon=float((cfg.get('analysis') or {}).get('epsilon', 1e-6)),
                    n_boot=p_boot, seed=p_seed,
                ))
        if p_band_frames:
            pd.concat(p_band_frames, ignore_index=True).to_csv(p_out / 'paired_band_contrasts.csv', index=False)
        paired_summary = {
            'population_a': pa,
            'population_b': pb,
            'n_paired_eval': int(len(shared_eval_rids)),
            'output': portable_path(p_out, [('', cfg_paths.repo_root), ('<results_root>', cfg_paths.results_root)]),
        }

    base_out.mkdir(parents=True, exist_ok=True)
    rep_df = pd.DataFrame(replication_rows)
    rep_df.to_csv(base_out / 'replication_summary.csv', index=False)
    summary = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'standing': cfg['standing'],
        'standing_notes': cfg['standing_notes'],
        'dataset': ds_id,
        'populations': target_pops,
        'executed_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'population_runs': pop_runs_summary,
        'paired_contrast': paired_summary,
        'output': portable_path(base_out, [('', cfg_paths.repo_root), ('<results_root>', cfg_paths.results_root)]),
    }
    write_json_strict(base_out / 'study_manifest.json', summary)
    (base_out / 'STUDY_REPORT.md').write_text(_render_study_report(summary, rep_df))
    return summary
