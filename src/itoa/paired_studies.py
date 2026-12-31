"""Declarative Paired Cross-Lineage Study runner (schema: ``itoa-paired-study/1``).

Pairs two sorted cell populations from the exact same Biological Replicates—either within one
Dataset Recipe (e.g., GSE279509 NeuNPos vs. Sox10Pos, GSE59065 CD8 vs. CD4) or across two
Dataset Recipes sharing donor IDs (e.g., GSE137594 CD19 vs. GSE137593 CD4)—to evaluate:
  - C3b: same-donor paired Polycomb/bivalent dispersion excess contrast (and clock positive controls)
  - I1:  same-donor paired marginal lineage-identity mutual information I(M; C) across age

I/O and orchestration only; all mathematics live in ``itoa.statistics.paired_claims``.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
from .recipes import RecipeError, _apply_filter, load_from_recipe, load_recipe, manifest_for_dataset, validate_recipe
from .references import load_reference_catalog, resolve_asset
from .registry import RegistryError, load_yaml_unique
from .statistics.paired_claims import (
    paired_departure_comparison,
    paired_identity_information,
    paired_polycomb_dispersion_contrast,
    paired_purity_directional_shift,
)
from .studies import REFERENCE_RULES, STANDINGS, select_reference_ids

SCHEMA_ID = 'itoa-paired-study/1'
PAIRED_REL = Path('config/paired')

ALLOWED_TOP_KEYS = {
    'schema', 'id', 'title', 'standing', 'standing_notes',
    'dataset_a', 'population_a', 'dataset_b', 'population_b',
    'output', 'sample_filter', 'reference', 'band_contrast', 'age_grid',
    'covariates', 'categorical', 'consistency_columns',
    'esc_chromatin', 'cpg_islands', 'clocks', 'purity_i5',
    'panel_thresholds', 'max_treated', 'n_boot', 'seed', 'epsilon', 'notes',
}


class PairedStudyError(ConfigError):
    """Invalid or unrunnable Paired Cross-Lineage Study Config."""


def paired_study_path(study_or_path: str | Path, *, paths: PathConfig | None = None) -> Path:
    p = Path(study_or_path)
    if p.suffix in ('.yaml', '.yml') or p.exists():
        return p
    paths = paths or load_paths()
    return paths.repo_root / PAIRED_REL / f'{study_or_path}.yaml'


def discover_paired_studies(*, paths: PathConfig | None = None) -> list[Path]:
    paths = paths or load_paths()
    root = paths.repo_root / PAIRED_REL
    return sorted(root.glob('*.yaml')) if root.is_dir() else []


def load_paired_study_config(study_or_path: str | Path, *, paths: PathConfig | None = None) -> tuple[dict, Path]:
    paths = paths or load_paths()
    p = paired_study_path(study_or_path, paths=paths)
    if not p.is_file():
        raise PairedStudyError(f'Paired Study Config not found: {p}')
    try:
        cfg = load_yaml_unique(p)
    except RegistryError as exc:
        raise PairedStudyError(str(exc)) from exc
    if not isinstance(cfg, dict):
        raise PairedStudyError(f'{p}: must be a YAML mapping')
    return cfg, p


def validate_paired_study_config(cfg: dict, *, paths: PathConfig | None = None) -> list[str]:
    paths = paths or load_paths()
    errs: list[str] = []
    if cfg.get('schema') != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}, got {cfg.get("schema")!r}')
    unknown = sorted(set(cfg) - ALLOWED_TOP_KEYS)
    if unknown:
        errs.append(f'unknown top-level keys: {unknown}')
    for req in ('id', 'title', 'standing', 'standing_notes', 'dataset_a', 'population_a', 'dataset_b', 'population_b', 'reference', 'band_contrast'):
        if not cfg.get(req):
            errs.append(f'{req} is required')
    if cfg.get('standing') and cfg['standing'] not in STANDINGS:
        errs.append(f'standing must be one of {sorted(STANDINGS)}')

    catalog = load_reference_catalog(paths=paths)
    for ds_key, pop_key in (('dataset_a', 'population_a'), ('dataset_b', 'population_b')):
        ds = cfg.get(ds_key)
        pop = cfg.get(pop_key)
        if ds:
            try:
                rec, _ = load_recipe(ds, paths=paths)
                man = manifest_for_dataset(ds, paths=paths)
                rec_errs = validate_recipe(rec, manifest=man, catalog=catalog)
                if rec_errs:
                    errs.extend(f'recipe {ds}: {e}' for e in rec_errs)
                if rec.get('review', {}).get('status') != 'verified':
                    errs.append(f'recipe {ds} must be verified')
                if pop and pop not in (rec.get('populations') or {}):
                    errs.append(f'{pop_key} {pop!r} not in recipe {ds}')
            except RecipeError as exc:
                errs.append(str(exc))

    ref = cfg.get('reference') or {}
    if isinstance(ref, dict):
        if ref.get('rule') not in REFERENCE_RULES:
            errs.append(f'reference.rule must be one of {sorted(REFERENCE_RULES)}')
    else:
        errs.append('reference must be a mapping')

    bc = cfg.get('band_contrast') or {}
    if not isinstance(bc, dict) or not {'young', 'old'} <= set(bc):
        errs.append('band_contrast must declare young: [lo, hi] and old: [lo, hi]')

    for key, kind in (('esc_chromatin', 'chromatin_segmentation'), ('cpg_islands', 'cpg_islands')):
        aid = cfg.get(key)
        if aid:
            if aid not in catalog['assets']:
                errs.append(f'{key}: unknown Reference Asset {aid!r}')
            elif catalog['assets'][aid]['kind'] != kind:
                errs.append(f'{key}: asset {aid!r} has kind {catalog["assets"][aid]["kind"]!r}, expected {kind!r}')
    for cname, aid in (cfg.get('clocks') or {}).items():
        if aid not in catalog['assets']:
            errs.append(f'clocks.{cname}: unknown Reference Asset {aid!r}')
        elif catalog['assets'][aid]['kind'] != 'clock_panel':
            errs.append(f'clocks.{cname}: asset {aid!r} is not a clock_panel')

    return errs


def _select_paired_reference_mask(samples: pd.DataFrame, ref_cfg: dict) -> np.ndarray:
    """Select held-out young reference donors on aligned paired donor table via canonical select_reference_ids."""
    ref_ids, _ = select_reference_ids(samples, ref_cfg)
    mask = samples.index.isin(ref_ids)
    if int(mask.sum()) < 3:
        raise PairedStudyError(f'Too few paired reference donors ({int(mask.sum())})')
    return np.asarray(mask, dtype=bool)


def _render_paired_report(
    manifest: dict,
    c3b_df: pd.DataFrame,
    i1_df: pd.DataFrame,
    c8_df: pd.DataFrame | None = None,
    i5_df: pd.DataFrame | None = None,
    purity_df: pd.DataFrame | None = None,
) -> str:
    pa, pb = manifest['population_a'], manifest['population_b']
    lines = [
        f"# Paired Cross-Lineage Study Report: {manifest['id']}",
        '',
        f"- **Title**: {manifest['title']}",
        f"- **Study Standing**: `{manifest['standing']}` — {manifest['standing_notes']}",
        f"- **Populations**: `{manifest['dataset_a']}:{pa}` vs. `{manifest['dataset_b']}:{pb}`",
        f"- **Shared Biological Replicates**: {manifest['n_paired_donors']} total ({manifest['n_ref_pairs']} held-out reference, {manifest['n_eval_pairs']} evaluation; young band={manifest['n_young_pairs']}, old band={manifest['n_old_pairs']})",
        f"- **Shared Autosomal CpGs**: {manifest['n_shared_probes']:,}",
        f"- **Executed at**: `{manifest['executed_at']}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation))**: Between-individual dispersion `s²` is not cell-to-cell variability; marginal lineage-identity mutual information `I(M; C)` in bits/CpG is not equivalent to biological cellular identity loss without independent evidence. All outcomes—including null and unresolved intervals—are reported verbatim.',
        '',
        f"## Claim C3b: Same-Donor Paired Functional Category Excess (`{pa}` minus `{pb}`)",
        '',
        f"| Category | Metric | Unit | `{pa}` Excess (95% CI) | `{pb}` Excess (95% CI) | Diff (`{pa} - {pb}`) (95% CI) | Verdict |",
        '|---|---|---|---|---|---|---|',
    ]
    if not c3b_df.empty:
        for r in c3b_df.itertuples(index=False):
            if r.metric not in ('delta_s2', 'delta_Bc'):
                continue
            if r.family == 'polycomb' and r.metric != 'delta_s2':
                continue
            if r.family == 'clock' and r.metric != 'delta_Bc':
                continue
            ea, eb, diff = float(r.excess_a) * 1e5, float(r.excess_b) * 1e5, float(r.diff_a_minus_b) * 1e5
            ea_lo = float(getattr(r, 'excess_a_ci_low', float('nan'))) * 1e5
            ea_hi = float(getattr(r, 'excess_a_ci_high', float('nan'))) * 1e5
            eb_lo = float(getattr(r, 'excess_b_ci_low', float('nan'))) * 1e5
            eb_hi = float(getattr(r, 'excess_b_ci_high', float('nan'))) * 1e5
            lo, hi = float(r.diff_ci_low) * 1e5, float(r.diff_ci_high) * 1e5
            ea_cell = f"{ea:+.2f} [{ea_lo:+.2f}, {ea_hi:+.2f}]" if (np.isfinite(ea_lo) and np.isfinite(ea_hi)) else f"{ea:+.2f}"
            eb_cell = f"{eb:+.2f} [{eb_lo:+.2f}, {eb_hi:+.2f}]" if (np.isfinite(eb_lo) and np.isfinite(eb_hi)) else f"{eb:+.2f}"
            verdict = 'not_estimable' if not np.isfinite(lo) else ('resolved_difference' if (lo > 0 or hi < 0) else 'uninformative')
            lines.append(
                f"| `{r.category}` | `{r.metric}` | 1e-5 beta^2 | {ea_cell} | {eb_cell} | **{diff:+.2f}** [{lo:+.2f}, {hi:+.2f}] | **{verdict}** |"
            )

    lines += [
        '',
        f"## Claim I1: Same-Donor Paired Lineage-Identity Mutual Information `I(M; C)` (`{pa}` vs. `{pb}`)",
        '',
        '| Panel | CpGs | Ages | `I(young)` (bits) | `I(old)` (bits) | `ΔI` (bits/CpG) | 95% CI (bits) | `% Change` (95% CI) | Status |',
        '|---|---:|---|---:|---:|---:|---|---|---|',
    ]
    if not i1_df.empty:
        for r in i1_df.itertuples(index=False):
            di, lo, hi = float(r.delta_I_bits), float(r.delta_I_ci_low), float(r.delta_I_ci_high)
            pct, plo, phi = float(r.pct_change), float(r.pct_change_ci_low), float(r.pct_change_ci_high)
            if not np.isfinite(lo):
                status = 'not_estimable'
            elif hi < 0:
                status = 'decreased_mi'
            elif lo > 0:
                status = 'increased_mi'
            else:
                status = 'unresolved_null'
            lines.append(
                f"| `{r.panel}` | {int(r.n_cpg):,} | {r.age_young:g}→{r.age_old:g} | {r.I_young_bits:.4f} | {r.I_old_bits:.4f} | "
                f"**{di:+.5f}** | [{lo:+.5f}, {hi:+.5f}] | {pct:+.2f}% [{plo:+.2f}%, {phi:+.2f}%] | **{status}** |"
            )

    if c8_df is not None and not c8_df.empty:
        lines += [
            '',
            f"## Claim C8: Same-Donor Paired Departure Contrast (`{pb}` minus `{pa}`)",
            '',
            f"| Design | Metric | Unit | `{pa}` (95% CI) | `{pb}` (95% CI) | Diff (`{pb} − {pa}`) (95% CI) |",
            '|---|---|---|---|---|---|',
        ]
        for r in c8_df.itertuples(index=False):
            scale = 1e4 if r.unit.startswith('beta^2') else 1.0
            ulab = f'1e-4 {r.unit}' if scale == 1e4 else r.unit
            lines.append(
                f"| `{r.design}` | `{r.metric}` | {ulab} | "
                f"{r.est_a * scale:+.3f} [{r.ci_low_a * scale:+.3f}, {r.ci_high_a * scale:+.3f}] | "
                f"{r.est_b * scale:+.3f} [{r.ci_low_b * scale:+.3f}, {r.ci_high_b * scale:+.3f}] | "
                f"**{r.diff_b_minus_a * scale:+.3f}** [{r.diff_ci_low * scale:+.3f}, {r.diff_ci_high * scale:+.3f}] |"
            )

    if i5_df is not None and not i5_df.empty:
        lines += [
            '',
            f"## Claim I5: Sort-Purity & Directional Shift Toward `{pa}` in `{pb}`",
            '',
            '> **Primary vs. descriptive inference (`I5`)**: **Donor-bootstrap 95% CIs and verdict** (unadjusted and NNLS purity-adjusted) are the **primary** inference. The q-matched CpG-permutation `p` holds donors fixed and is **descriptive only** (anti-conservative under cross-CpG correlation across shared donors).',
            '',
            '| Panel | Markers | Primary Unadj. Slope (10⁻³ β/dec, 95% donor-boot CI) | Primary Purity-Adj. Slope (10⁻³ β/dec, 95% donor-boot CI) | Primary Verdict (donor-boot) | Attenuation | `r(score, purity)` | Descriptive q-Matched Null (10⁻³) | Descriptive Excess vs. Null | Descriptive CpG-Perm `p` (donors fixed) |',
            '|---|---:|---|---|---|---:|---:|---:|---:|---:|',
        ]
        for r in i5_df.itertuples(index=False):
            att = f'{float(r.attenuation_pct):.1f}%' if np.isfinite(r.attenuation_pct) else 'n/a'
            cr = f'{float(r.corr_score_with_purity):+.3f}' if np.isfinite(r.corr_score_with_purity) else 'n/a'
            null_m = getattr(r, 'cpg_perm_null_mean', float('nan'))
            ex_m = getattr(r, 'cpg_perm_excess_per_decade', float('nan'))
            bv = getattr(r, 'donor_boot_verdict', None)
            if bv is None:
                ex_u = bool(np.isfinite(r.unadj_ci_low) and ((r.unadj_ci_low > 0) or (r.unadj_ci_high < 0)))
                ex_a = bool(np.isfinite(r.adj_ci_low) and ((r.adj_ci_low > 0) or (r.adj_ci_high < 0)))
                bv = 'unadj_unresolved' if not ex_u else ('attenuated_to_null' if not ex_a else 'persists_after_purity_adj')
            lines.append(
                f"| `{r.panel}` | {int(r.n_markers)} | "
                f"{r.unadj_slope_per_decade * 1e3:+.3f} [{r.unadj_ci_low * 1e3:+.3f}, {r.unadj_ci_high * 1e3:+.3f}] | "
                f"{r.adj_slope_per_decade * 1e3:+.3f} [{r.adj_ci_low * 1e3:+.3f}, {r.adj_ci_high * 1e3:+.3f}] | "
                f"**{bv}** | {att} | {cr} | "
                f"{null_m * 1e3:+.3f} | {ex_m * 1e3:+.3f} | {r.cpg_perm_p_two_sided:.4g} |"
            )
        if purity_df is not None and not purity_df.empty:
            p0 = purity_df.iloc[0]
            lines.append(
                f"\n- **Non-circular Loyfer NNLS `{pa}` spillover estimate in `{pb}`** (`{int(p0['n_deconv_cpgs'])}` disjoint CpGs): "
                f"mean `{100.0 * float(p0['mean_contaminant_frac']):.2f}%` (median `{100.0 * float(p0['median_contaminant_frac']):.2f}%`, "
                f"max `{100.0 * float(p0['max_contaminant_frac']):.2f}%`), age slope `{100.0 * float(p0['contaminant_frac_slope_per_decade']):+.2f}` pp/decade "
                f"`[{100.0 * float(p0['contaminant_frac_slope_ci_low']):+.2f}, {100.0 * float(p0['contaminant_frac_slope_ci_high']):+.2f}]`."
            )

    lines.append('')
    return '\n'.join(lines)


def run_paired_study(
    study_or_path: str | Path,
    *,
    paths: PathConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute a validated Paired Cross-Lineage Study (C3b + I1) and export portable results."""
    paths = paths or load_paths()
    cfg, cfg_path = load_paired_study_config(study_or_path, paths=paths)
    errs = validate_paired_study_config(cfg, paths=paths)
    if errs:
        raise PairedStudyError(f'Invalid Paired Study Config {cfg_path}:\n  - ' + '\n  - '.join(errs))

    out_rel = str(cfg.get('output') or f"paired/{cfg['id']}")
    out_dir = paths.resolve('results', out_rel)
    if out_dir.exists() and (out_dir / 'paired_manifest.json').exists() and not overwrite:
        raise PairedStudyError(f'Output already exists at {out_dir}; pass --overwrite to replace')
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_a = load_from_recipe(cfg['dataset_a'], population=cfg['population_a'], paths=paths)
    ds_b = load_from_recipe(cfg['dataset_b'], population=cfg['population_b'], paths=paths)

    # Align shared Biological Replicates strictly on replicate_id
    sa = ds_a.samples.copy()
    sb = ds_b.samples.copy()
    sa['__row_a__'] = np.arange(len(sa), dtype=np.int64)
    sb['__row_b__'] = np.arange(len(sb), dtype=np.int64)
    if cfg.get('sample_filter'):
        sa = sa.loc[_apply_filter(sa, cfg['sample_filter'])].copy()
        sb = sb.loc[_apply_filter(sb, cfg['sample_filter'])].copy()
    if sa['replicate_id'].duplicated().any() or sb['replicate_id'].duplicated().any():
        raise PairedStudyError('Duplicate replicate_id values within a paired population')

    shared_donors = sorted(set(sa['replicate_id'].astype(str)) & set(sb['replicate_id'].astype(str)))
    if len(shared_donors) < 10:
        raise PairedStudyError(f'Too few shared donors ({len(shared_donors)}) between {cfg["population_a"]} and {cfg["population_b"]}')

    sa_idx = sa.set_index(sa['replicate_id'].astype(str)).loc[shared_donors]
    sb_idx = sb.set_index(sb['replicate_id'].astype(str)).loc[shared_donors]

    # Hard check: shared donor ages and declared consistency columns must agree exactly
    ta = pd.to_numeric(sa_idx['time'], errors='raise').to_numpy(dtype=np.float64)
    tb = pd.to_numeric(sb_idx['time'], errors='raise').to_numpy(dtype=np.float64)
    if not np.allclose(ta, tb, atol=1e-6):
        raise PairedStudyError('Shared donor age mismatch between Population A and Population B')
    for col in (cfg.get('consistency_columns') or []):
        if col in sa_idx.columns and col in sb_idx.columns:
            if not sa_idx[col].astype(str).equals(sb_idx[col].astype(str)):
                raise PairedStudyError(f'Shared donor mismatch on consistency column {col!r}')

    # Align shared autosomal probes
    shared_probes = ds_a.features.index.intersection(ds_b.features.index)
    if len(shared_probes) < 1000:
        raise PairedStudyError(f'Too few shared probes ({len(shared_probes)}) between populations')
    pa_loc = ds_a.features.index.get_indexer(shared_probes)
    pb_loc = ds_b.features.index.get_indexer(shared_probes)
    ra_loc = sa_idx['__row_a__'].to_numpy(dtype=np.int64)
    rb_loc = sb_idx['__row_b__'].to_numpy(dtype=np.int64)

    beta_a = np.asarray(ds_a.beta[np.ix_(ra_loc, pa_loc)], dtype=np.float64)
    beta_b = np.asarray(ds_b.beta[np.ix_(rb_loc, pb_loc)], dtype=np.float64)
    feats = ds_a.features.iloc[pa_loc].copy()
    samples_paired = sa_idx.drop(columns=['__row_a__']).copy()

    # Reference vs evaluation paired donors + young/old evaluation bands
    ref_mask = _select_paired_reference_mask(samples_paired, cfg['reference'])
    ref_pos = np.flatnonzero(ref_mask)
    eval_pos = np.flatnonzero(~ref_mask)

    bc = cfg['band_contrast']
    ev_time = ta[eval_pos]
    ylo, yhi = float(bc['young'][0]), float(bc['young'][1])
    olo, ohi = float(bc['old'][0]), float(bc['old'][1])
    young_pos = eval_pos[(ev_time >= ylo) & (ev_time <= yhi)]
    old_pos = eval_pos[(ev_time >= olo) & (ev_time <= ohi)]
    if len(young_pos) < 5 or len(old_pos) < 5:
        raise PairedStudyError(f'Insufficient paired band donors: n_young={len(young_pos)}, n_old={len(old_pos)}')

    # Attach shared Reference Assets (ESC chromatin, UCSC CGI, clocks)
    catalog = load_reference_catalog(paths=paths)
    rec_a, _ = load_recipe(cfg['dataset_a'], paths=paths)
    pop_a_spec = (rec_a.get('populations') or {}).get(cfg['population_a'], {})
    man_id_a = pop_a_spec.get('probe_manifest') or rec_a['annotations']['probe_manifest']
    man_asset = catalog['assets'][man_id_a]
    pos_base = int(man_asset.get('position_base', 1 if man_asset['format'] == 'illumina_csv' else 0))
    probe_build = str(man_asset['genome_build'])
    probe_ids = feats.index.astype(str)

    cgi_arr = None
    if cfg.get('cpg_islands'):
        cgi_asset, cgi_path = resolve_asset(catalog, cfg['cpg_islands'], paths)
        cgi_arr = assign_cgi_class(
            feats, ucsc_cpg_islands(cgi_path),
            position_base=pos_base, probe_assembly=probe_build, island_assembly=str(cgi_asset['genome_build']),
        ).to_numpy(dtype=object)

    categories: dict[str, dict] = {}
    if cfg.get('esc_chromatin'):
        esc_asset, esc_path = resolve_asset(catalog, cfg['esc_chromatin'], paths)
        esc_s = map_intervals(
            feats, chromhmm_bed(esc_path),
            position_base=pos_base, probe_assembly=probe_build, interval_assembly=str(esc_asset['genome_build']),
        ).fillna('').astype(str)
        categories['PC_PRC2_ESC'] = {'mask': (esc_s == '13_ReprPC').to_numpy(dtype=bool), 'family': 'polycomb', 'claim': 'C3b'}
        categories['BIV_ESC'] = {'mask': esc_s.isin({'10_TssBiv', '11_BivFlnk'}).to_numpy(dtype=bool), 'family': 'polycomb', 'claim': 'C3b'}
    for cname, aid in (cfg.get('clocks') or {}).items():
        _, cpath = resolve_asset(catalog, aid, paths)
        clk_df = biolearn_clock_csv(cpath)
        categories[cname] = {'mask': np.asarray(probe_ids.isin(clk_df.index), dtype=bool), 'family': 'clock', 'claim': 'C2_paired'}

    probe_type = feats['probe_type'].to_numpy(dtype=object) if 'probe_type' in feats.columns else None
    n_boot = int(cfg.get('n_boot', 500))
    seed = int(cfg.get('seed', 42))
    epsilon = float(cfg.get('epsilon', 1e-6))

    # 1. C3b: same-donor paired Polycomb dispersion contrast
    c3b_df, bal_a_df, bal_b_df, c3b_diag = paired_polycomb_dispersion_contrast(
        beta_a, beta_b, ref_pos, young_pos, old_pos, categories,
        pop_a=cfg['population_a'], pop_b=cfg['population_b'],
        cgi_class=cgi_arr, probe_type=probe_type,
        max_treated=int(cfg.get('max_treated', 20_000)),
        n_boot=n_boot, seed=seed, epsilon=epsilon,
    )
    c3b_df.to_csv(out_dir / 'c3b_paired_category_contrasts.csv', index=False)
    bal_a_df.to_csv(out_dir / 'c3b_balance_a.csv', index=False)
    bal_b_df.to_csv(out_dir / 'c3b_balance_b.csv', index=False)

    # 2. I1: same-donor paired lineage-identity mutual information I(M; C)
    age_grid_raw = cfg.get('age_grid') or [50.0, 75.0]
    age_grid = (float(age_grid_raw[0]), float(age_grid_raw[1]))
    thresholds = tuple(float(t) for t in (cfg.get('panel_thresholds') or [0.20, 0.30]))
    i1_df = paired_identity_information(
        beta_a, beta_b, samples_paired, ref_pos, eval_pos,
        pop_a=cfg['population_a'], pop_b=cfg['population_b'],
        time_col='time',
        covariates=list(cfg.get('covariates') or []),
        categorical=list(cfg.get('categorical') or []),
        age_grid=age_grid, young_pos=young_pos, old_pos=old_pos,
        panel_thresholds=thresholds, n_boot=n_boot, seed=seed,
    )
    i1_df.to_csv(out_dir / 'i1_identity_information.csv', index=False)

    # 3. C8: same-donor paired total departure contrast (PopB minus PopA in dB and beta^2)
    c8_df = paired_departure_comparison(
        beta_a, beta_b, samples_paired, ref_pos, eval_pos, young_pos, old_pos,
        pop_a=cfg['population_a'], pop_b=cfg['population_b'],
        time_col='time',
        covariates=list(cfg.get('covariates') or []),
        categorical=list(cfg.get('categorical') or []),
        n_boot=n_boot, seed=seed, epsilon=epsilon,
    )
    c8_df.to_csv(out_dir / 'c8_paired_departure.csv', index=False)

    # 4. Optional I5: sort-purity & directional shift toward PopA (Monocyte) in PopB (CD4)
    i5_df = pd.DataFrame()
    purity_df = pd.DataFrame()
    p5_cfg = cfg.get('purity_i5')
    if isinstance(p5_cfg, dict) and p5_cfg.get('enabled', True):
        _, dec_path = resolve_asset(catalog, p5_cfg.get('deconvolution_asset', 'loyfer_blood_lineage_panel'), paths)
        dec_df = load_loyfer_lineage_panel(dec_path)
        atlas_cols = ['atlas_Monocyte', 'atlas_Granulocyte', 'atlas_B', 'atlas_NK', 'atlas_CD4_T', 'atlas_CD8_T']
        dec_shared = dec_df.index.intersection(probe_ids)
        dec_idx = probe_ids.get_indexer(dec_shared)
        dec_atlas = dec_df.loc[dec_shared, atlas_cols].to_numpy(dtype=np.float64)
        contam_col_name = str(p5_cfg.get('contaminant_atlas_col', 'atlas_Monocyte'))
        contam_col_idx = atlas_cols.index(contam_col_name)

        marker_panels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Panel 1: Published Loyfer Table S12 Mono/T primary markers (42 CpGs)
        if p5_cfg.get('published_asset'):
            _, pub_path = resolve_asset(catalog, p5_cfg['published_asset'], paths)
            pub_df = load_loyfer_lineage_panel(pub_path, lineage=p5_cfg.get('published_lineage', 'primary_mono_t'))
            psh = pub_df.index.intersection(probe_ids)
            if len(psh) >= 5:
                sub_p = pub_df.loc[psh]
                sgn = np.where(
                    pd.to_numeric(sub_p['loyfer_Monocyte_mean'], errors='coerce')
                    >= pd.to_numeric(sub_p['loyfer_CD4_mean'], errors='coerce'),
                    1.0, -1.0,
                )
                marker_panels['loyfer_published_42'] = (probe_ids.get_indexer(psh), sgn)
        # Panel 2: Locked 320 Monocyte identity CpGs
        if p5_cfg.get('monocyte_asset'):
            _, m_path = resolve_asset(catalog, p5_cfg['monocyte_asset'], paths)
            m_df = load_loyfer_lineage_panel(m_path, lineage='Monocyte')
            msh = m_df.index.intersection(probe_ids)
            if len(msh) >= 5:
                sub_m = m_df.loc[msh]
                sgn = np.where(
                    pd.to_numeric(sub_m['atlas_Monocyte'], errors='coerce')
                    >= pd.to_numeric(sub_m['atlas_CD4_T'], errors='coerce'),
                    1.0, -1.0,
                )
                marker_panels['loyfer_monocyte_320'] = (probe_ids.get_indexer(msh), sgn)

        if marker_panels and len(dec_idx) >= 20:
            i5_df, purity_df = paired_purity_directional_shift(
                beta_b, samples_paired, marker_panels,
                dec_idx, dec_atlas, contam_col_idx,
                target_pop=cfg['population_b'],
                contaminant_pop=cfg['population_a'],
                time_col='time',
                covariates=list(cfg.get('covariates') or []),
                categorical=list(cfg.get('categorical') or []),
                n_boot=n_boot,
                n_perm=int(p5_cfg.get('n_perm', 2000)),
                seed=seed,
            )
            i5_df.to_csv(out_dir / 'i5_purity_directional_shift.csv', index=False)
            purity_df.to_csv(out_dir / 'i5_nnls_purity_summary.csv', index=False)

    manifest = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'standing': cfg['standing'],
        'standing_notes': cfg['standing_notes'],
        'config_path': portable_path(cfg_path, [('', paths.repo_root)]),
        'dataset_a': cfg['dataset_a'],
        'population_a': cfg['population_a'],
        'dataset_b': cfg['dataset_b'],
        'population_b': cfg['population_b'],
        'output': portable_path(out_dir, [('', paths.repo_root), ('<results_root>', paths.results_root)]),
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'n_paired_donors': int(len(shared_donors)),
        'n_ref_pairs': int(len(ref_pos)),
        'n_eval_pairs': int(len(eval_pos)),
        'n_young_pairs': int(len(young_pos)),
        'n_old_pairs': int(len(old_pos)),
        'ref_age_range': [float(ta[ref_pos].min()), float(ta[ref_pos].max())],
        'eval_age_range': [float(ta[eval_pos].min()), float(ta[eval_pos].max())],
        'age_grid': [age_grid[0], age_grid[1]],
        'band_contrast': {'young': [ylo, yhi], 'old': [olo, ohi]},
        'n_shared_probes': int(len(shared_probes)),
        'c3b_diagnostics': c3b_diag,
        'c3b_summary': [
            {
                'category': str(r.category), 'family': str(r.family), 'metric': str(r.metric),
                'excess_a_1e5': round(float(r.excess_a) * 1e5, 4),
                'excess_a_ci_low_1e5': round(float(r.excess_a_ci_low) * 1e5, 4) if np.isfinite(getattr(r, 'excess_a_ci_low', float('nan'))) else None,
                'excess_a_ci_high_1e5': round(float(r.excess_a_ci_high) * 1e5, 4) if np.isfinite(getattr(r, 'excess_a_ci_high', float('nan'))) else None,
                'excess_b_1e5': round(float(r.excess_b) * 1e5, 4),
                'excess_b_ci_low_1e5': round(float(r.excess_b_ci_low) * 1e5, 4) if np.isfinite(getattr(r, 'excess_b_ci_low', float('nan'))) else None,
                'excess_b_ci_high_1e5': round(float(r.excess_b_ci_high) * 1e5, 4) if np.isfinite(getattr(r, 'excess_b_ci_high', float('nan'))) else None,
                'diff_1e5': round(float(r.diff_a_minus_b) * 1e5, 4),
                'diff_ci_low_1e5': round(float(r.diff_ci_low) * 1e5, 4),
                'diff_ci_high_1e5': round(float(r.diff_ci_high) * 1e5, 4),
            }
            for r in c3b_df.itertuples(index=False)
            if (r.family == 'polycomb' and r.metric == 'delta_s2') or (r.family == 'clock' and r.metric == 'delta_Bc')
        ] if not c3b_df.empty else [],
        'i1_summary': [
            {
                'panel': str(r.panel), 'n_cpg': int(r.n_cpg),
                'I_young_bits': round(float(r.I_young_bits), 5),
                'I_old_bits': round(float(r.I_old_bits), 5),
                'delta_I_bits': round(float(r.delta_I_bits), 5),
                'delta_I_ci_low': round(float(r.delta_I_ci_low), 5),
                'delta_I_ci_high': round(float(r.delta_I_ci_high), 5),
                'pct_change': round(float(r.pct_change), 3) if np.isfinite(r.pct_change) else None,
                'pct_change_ci_low': round(float(r.pct_change_ci_low), 3) if np.isfinite(r.pct_change_ci_low) else None,
                'pct_change_ci_high': round(float(r.pct_change_ci_high), 3) if np.isfinite(r.pct_change_ci_high) else None,
            }
            for r in i1_df.itertuples(index=False)
        ] if not i1_df.empty else [],
        'c8_summary': [
            {
                'design': str(r.design), 'metric': str(r.metric), 'unit': str(r.unit),
                'est_a': round(float(r.est_a), 6),
                'ci_low_a': round(float(r.ci_low_a), 6) if np.isfinite(getattr(r, 'ci_low_a', float('nan'))) else None,
                'ci_high_a': round(float(r.ci_high_a), 6) if np.isfinite(getattr(r, 'ci_high_a', float('nan'))) else None,
                'est_b': round(float(r.est_b), 6),
                'ci_low_b': round(float(r.ci_low_b), 6) if np.isfinite(getattr(r, 'ci_low_b', float('nan'))) else None,
                'ci_high_b': round(float(r.ci_high_b), 6) if np.isfinite(getattr(r, 'ci_high_b', float('nan'))) else None,
                'diff_b_minus_a': round(float(r.diff_b_minus_a), 6),
                'diff_ci_low': round(float(r.diff_ci_low), 6) if np.isfinite(r.diff_ci_low) else None,
                'diff_ci_high': round(float(r.diff_ci_high), 6) if np.isfinite(r.diff_ci_high) else None,
            }
            for r in c8_df.itertuples(index=False)
        ] if not c8_df.empty else [],
        'i5_summary': [
            {
                'panel': str(r.panel), 'n_markers': int(r.n_markers),
                'primary_inference': str(getattr(r, 'primary_inference', 'donor_bootstrap')),
                'donor_boot_verdict': str(getattr(r, 'donor_boot_verdict', 'unadj_unresolved')),
                'donor_boot_excludes_zero_unadj': bool(getattr(r, 'donor_boot_excludes_zero_unadj', False)),
                'donor_boot_excludes_zero_adj': bool(getattr(r, 'donor_boot_excludes_zero_adj', False)),
                'unadj_slope_1e3': round(float(r.unadj_slope_per_decade) * 1e3, 4),
                'unadj_ci_low_1e3': round(float(r.unadj_ci_low) * 1e3, 4),
                'unadj_ci_high_1e3': round(float(r.unadj_ci_high) * 1e3, 4),
                'adj_slope_1e3': round(float(r.adj_slope_per_decade) * 1e3, 4),
                'adj_ci_low_1e3': round(float(r.adj_ci_low) * 1e3, 4),
                'adj_ci_high_1e3': round(float(r.adj_ci_high) * 1e3, 4),
                'attenuation_pct': round(float(r.attenuation_pct), 2) if np.isfinite(r.attenuation_pct) else None,
                'corr_score_with_purity': round(float(r.corr_score_with_purity), 4) if np.isfinite(r.corr_score_with_purity) else None,
                'cpg_perm_role': str(getattr(r, 'cpg_perm_role', 'descriptive_only_donors_fixed_anticonservative')),
                'cpg_perm_null_mean_1e3': round(float(r.cpg_perm_null_mean) * 1e3, 4),
                'cpg_perm_excess_1e3': round(float(r.cpg_perm_excess_per_decade) * 1e3, 4),
                'cpg_perm_p': float(r.cpg_perm_p_two_sided),
            }
            for r in i5_df.itertuples(index=False)
        ] if not i5_df.empty else [],
        'environment': manifest_environment({}),
    }
    write_json_strict(out_dir / 'paired_manifest.json', manifest)
    (out_dir / 'PAIRED_REPORT.md').write_text(
        _render_paired_report(manifest, c3b_df, i1_df, c8_df=c8_df, i5_df=i5_df, purity_df=purity_df),
        encoding='utf-8',
    )
    return manifest
