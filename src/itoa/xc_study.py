"""Declarative Claim XC runner: reference-free matched-slope concordance against MESA (ages 55+).

Reuses ``itoa.statistics.matched_slopes`` and ``itoa.statistics.xc_concordance`` (pure float64).
Evaluates every completed Study Config whose population has >= ``min_donors`` donors aged >= ``min_age``
with age span >= ``min_age_span`` years against MESA (GSE56046) blood-draw ages [55, 80], reporting:
  - directional_rate (1e-3 beta/decade along out-of-sample split-half MESA signs)
  - spread_trend (1e-5 beta^2/decade of leverage-corrected squared residuals, All + PRC2_Strong + compartments)
  - descriptive per-CpG site_slope_pearson_r vs. MESA
  - direct statistical contrast (cohort - MESA) with BH q-values (Guardrail #10).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .paths import ConfigError, PathConfig, load_paths
from .provenance import manifest_environment, portable_path, write_json_strict
from .recipes import load_from_recipe
from .statistics.matched_slopes import design_matrix
from .statistics.xc_concordance import evaluate_cohort_xc, mesa_split_half_reference
from .studies import (
    STUDIES_REL,
    _filter_samples_mask,
    apply_study_derived_covariates,
    load_study_config,
)

SCHEMA_ID = 'itoa-xc-concordance/1'


class XCStudyError(ConfigError):
    """Raised when XC concordance cannot run or outputs already exist without --overwrite."""


# Locked MESA female race/gender/site codes (matching experiments/gse131989_mesa_cd14_comparison/settings.yaml)
MESA_FEMALE_CODES = frozenset({1, 2, 3, 4, 9, 10, 11, 15, 16})


def _prepare_mesa_reference_data(
    paths: PathConfig,
    *,
    age_window: tuple[float, float] = (55.0, 80.0),
    age_offset_years: float = 10.0,
    female_only: bool = True,
    pool_chips_below: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Load MESA GSE56046 CD14 monocytes (509 women aged 55–80 by default) with split-half designs."""
    ds_mesa = load_from_recipe('GSE56046', population='CD14', paths=paths, use_cache=True)
    meta = ds_mesa.samples.copy()
    meta['age_draw'] = pd.to_numeric(meta['time'], errors='raise') + float(age_offset_years)
    meta['decade'] = meta['age_draw'] / 10.0
    meta['array_row'] = meta['well'].astype(str).str[:3]
    for col in ('bcell', 'tcell', 'nkcell', 'neutro'):
        meta[col] = pd.to_numeric(meta[col], errors='coerce')

    lo, hi = float(age_window[0]), float(age_window[1])
    keep = (
        meta['age_draw'].between(lo, hi)
        & meta[['racegendersite', 'ChIP', 'array_row', 'bcell', 'tcell', 'nkcell', 'neutro']].notna().all(axis=1)
    )
    if female_only:
        rgs_num = pd.to_numeric(meta['racegendersite'], errors='coerce')
        keep &= rgs_num.isin(MESA_FEMALE_CODES)
    sel = np.flatnonzero(keep.to_numpy(dtype=bool))
    mm = meta.iloc[sel].copy()

    covs = ['racegendersite', 'ChIP', 'array_row', 'bcell', 'tcell', 'nkcell', 'neutro']
    cats = ['racegendersite', 'ChIP', 'array_row']
    X_all_df, k_all = design_matrix(mm, 'decade', covs, cats, pool_below=pool_chips_below)

    rng = np.random.default_rng(seed)
    half = rng.permutation(len(mm)) % 2
    idx0 = np.flatnonzero(half == 0)
    idx1 = np.flatnonzero(half == 1)
    X0_df, k0 = design_matrix(mm.iloc[idx0], 'decade', covs, cats, pool_below=pool_chips_below)
    X1_df, k1 = design_matrix(mm.iloc[idx1], 'decade', covs, cats, pool_below=pool_chips_below)

    return {
        'beta': np.asarray(ds_mesa.beta[sel], dtype=np.float64),
        'probe_ids': ds_mesa.features.index.astype(str),
        'regions': ds_mesa.features['region'].astype(str).to_numpy(),
        'n_donors': int(len(mm)),
        'age_range': [float(mm['age_draw'].min()), float(mm['age_draw'].max())],
        'X_all': X_all_df.to_numpy(dtype=np.float64),
        'k_all': int(k_all),
        'X0': X0_df.to_numpy(dtype=np.float64),
        'k0': int(k0),
        'idx0': idx0,
        'X1': X1_df.to_numpy(dtype=np.float64),
        'k1': int(k1),
        'idx1': idx1,
    }


def _safe_cohort_design(
    sub_df: pd.DataFrame,
    covariates: list[str],
    categorical: list[str],
    *,
    pool_below: int = 3,
) -> tuple[np.ndarray, int, np.ndarray, list[str]]:
    """Build a rank-safe HC3 design matrix on age>=55 donors, dropping degenerate/missing covariates gracefully."""
    work = sub_df.copy()
    work['decade'] = pd.to_numeric(work['time'], errors='coerce') / 10.0
    cat_set = set(categorical)
    usable_covs: list[str] = []
    usable_cats: list[str] = []
    keep = work['decade'].notna().to_numpy(dtype=bool, copy=True)

    for c in covariates:
        if c not in work.columns or c == 'time':
            continue
        if c not in cat_set:
            v = pd.to_numeric(work[c], errors='coerce')
            if v.notna().any():
                valid = np.isfinite(v.to_numpy(dtype=np.float64))
                if int(valid.sum()) < max(15, int(0.8 * len(work))) or float(v[valid].std()) <= 1e-12:
                    continue
                work[c] = v
                usable_covs.append(c)
                keep &= valid
                continue
        s = work[c].astype(str).str.strip()
        valid = work[c].notna().to_numpy(dtype=bool) & (s != '').to_numpy(dtype=bool) & (s != 'nan').to_numpy(dtype=bool)
        if int(valid.sum()) < max(15, int(0.8 * len(work))):
            continue
        vc = s[valid].value_counts()
        # Keep categorical covariate only if >= 2 levels have >= pool_below donors
        if int((vc >= pool_below).sum()) < 2:
            continue
        usable_covs.append(c)
        usable_cats.append(c)
        keep &= valid

    sub_k = work.loc[keep].copy()
    try:
        X_df, k = design_matrix(sub_k, 'decade', usable_covs, usable_cats, pool_below=pool_below)
        return X_df.to_numpy(dtype=np.float64), int(k), keep, usable_covs
    except ValueError:
        # Fallback to unadjusted age-only design if sparse categorical combination creates unit leverage
        X_df, k = design_matrix(sub_k, 'decade', [], [])
        return X_df.to_numpy(dtype=np.float64), int(k), keep, []


def _render_xc_report(manifest: dict, df: pd.DataFrame) -> str:
    lines = [
        '# Cross-Cohort Matched-Slope Concordance Report (`XC`)',
        '',
        f"- **MESA Reference**: `GSE56046:CD14` (blood-draw ages `{manifest['mesa']['age_window'][0]:g}–{manifest['mesa']['age_window'][1]:g}`, `n = {manifest['mesa']['n_donors']}` donors, split-half out-of-sample signs, `seed = {manifest['seed']}`)",
        f"- **Cohort Window**: `age >= {manifest['min_age']:g}` (min `n = {manifest['min_donors']}`, min age span `{manifest['min_age_span']:g}` yr)",
        f"- **Eligible Populations Evaluated**: {len(manifest['evaluated'])} (skipped: {len(manifest['skipped'])})",
        f"- **Executed at**: `{manifest['executed_at']}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation) #4, #6, #10, #15)**: Cross-sectional age slopes are not measured molecular transition rates, between-donor variance is not cell-to-cell variability, and cohort differences require direct statistical contrasts (`cohort − MESA`). `prespecified_replication` and `exploratory` cohorts are strictly separated.',
        '',
        '## 1. Genome-Wide (`All`) & Polycomb (`PRC2_Strong`) Matched-Slope Concordance vs. MESA (55+)',
        '',
        '| Study | Standing | Population | n (55+) | Shared CpGs | `directional_rate` All (10⁻³ β/dec) | `spread_trend` All (10⁻⁵ β²/dec) | `spread_trend` PRC2 (10⁻⁵ β²/dec) | Site-Slope `r` (All) | Verdicts (`dir` / `spr_All` / `spr_PRC2`) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    if not df.empty:
        # Order prespecified first, then exploratory
        keys = (
            df[['standing', 'study_id', 'population']]
            .drop_duplicates()
            .assign(_r=lambda d: d['standing'].map({'prespecified_replication': 0, 'exploratory': 1}).fillna(2))
            .sort_values(['_r', 'study_id', 'population'])
        )
        for st, sid, pop in keys[['standing', 'study_id', 'population']].itertuples(index=False, name=None):
            sub = df[(df['study_id'] == sid) & (df['population'] == pop)]
            r_dir = sub[(sub['region'] == 'All') & (sub['metric'] == 'directional_rate')].iloc[0]
            r_spr = sub[(sub['region'] == 'All') & (sub['metric'] == 'spread_trend')].iloc[0]
            r_prc_df = sub[(sub['region'] == 'PRC2_Strong') & (sub['metric'] == 'spread_trend')]
            prc_str = (
                f"{r_prc_df.iloc[0]['estimate']:+.2f} [{r_prc_df.iloc[0]['ci_low']:+.2f}, {r_prc_df.iloc[0]['ci_high']:+.2f}]"
                if not r_prc_df.empty else 'n/a'
            )
            prc_v = str(r_prc_df.iloc[0]['verdict']) if not r_prc_df.empty else 'n/a'
            lines.append(
                f"| `{sid}` | `{st}` | `{pop}` | {int(r_dir['n_donors'])} | {int(r_dir['n_cpg']):,} | "
                f"{r_dir['estimate']:+.3f} [{r_dir['ci_low']:+.3f}, {r_dir['ci_high']:+.3f}] | "
                f"{r_spr['estimate']:+.2f} [{r_spr['ci_low']:+.2f}, {r_spr['ci_high']:+.2f}] | "
                f"{prc_str} | {r_dir['site_slope_pearson_r']:+.3f} | "
                f"**{r_dir['verdict']}** / **{r_spr['verdict']}** / **{prc_v}** |"
            )

    if manifest['skipped']:
        lines += ['', '## 2. Skipped Populations (Insufficient 55+ Coverage)', '', '| Study | Population | Reason |', '|---|---|---|']
        for sk in manifest['skipped']:
            lines.append(f"| `{sk['study_id']}` | `{sk['population']}` | {sk['reason']} |")
    lines.append('')
    return '\n'.join(lines)


def run_xc_concordance(
    *,
    paths: PathConfig | None = None,
    out_dir: str | Path | None = None,
    min_age: float = 55.0,
    max_age: float = 80.0,
    min_donors: int = 20,
    min_age_span: float = 12.0,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run Claim XC matched-slope concordance across all eligible Study Configs vs. MESA women (55-80)."""
    paths = paths or load_paths()
    target = Path(out_dir).resolve() if out_dir else paths.resolve('results', 'xc')
    if target.exists() and (target / 'xc_manifest.json').exists() and not overwrite:
        raise XCStudyError(f'XC outputs already exist at {target}; pass --overwrite to replace')
    target.mkdir(parents=True, exist_ok=True)

    mesa = _prepare_mesa_reference_data(paths, age_window=(float(min_age), float(max_age)), female_only=True, seed=seed)
    mesa_probe_pos = pd.Series(np.arange(len(mesa['probe_ids']), dtype=np.int64), index=mesa['probe_ids'])

    study_cfgs = sorted((paths.repo_root / STUDIES_REL).glob('*.yaml'))
    frames: list[pd.DataFrame] = []
    evaluated: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for sp in study_cfgs:
        cfg, _ = load_study_config(sp, paths=paths)
        sid = cfg['id']
        standing = cfg['standing']
        pops = list(cfg.get('populations') or ([cfg['population']] if cfg.get('population') else []))
        if str(cfg.get('dataset', '')).upper() == 'GSE56046':
            for pop in pops:
                skipped.append({
                    'study_id': sid,
                    'population': pop,
                    'standing': standing,
                    'model': '',
                    'n_55plus': 0,
                    'age_span_55plus': 0.0,
                    'reason': 'MESA reference cohort itself (cannot compare against self)',
                })
            continue
        models = cfg.get('models') or {}
        # Prefer primary model; if multiple models exist and primary is controls-only with <min_donors 55+,
        # prefer the study's Tier 2 model (which has the full evaluation cohort + disease covariate)
        t2_model = (cfg.get('tier2') or {}).get('model')
        prim_models = [m for m, ms in models.items() if ms.get('role') == 'primary']
        chosen_model = t2_model if (t2_model and t2_model in models) else (prim_models[0] if prim_models else next(iter(models)))
        mspec = models[chosen_model]

        for pop in pops:
            ds = load_from_recipe(cfg['dataset'], population=pop, paths=paths)
            samples = apply_study_derived_covariates(ds.samples, cfg.get('derived_covariates') or {})
            sub_mask = _filter_samples_mask(samples, mspec.get('evaluate'))
            sub_idx = np.flatnonzero(sub_mask)
            ages = pd.to_numeric(samples.iloc[sub_idx]['time'], errors='coerce').to_numpy(dtype=np.float64)
            age_ok = np.isfinite(ages) & (ages >= float(min_age)) & (ages <= float(max_age))
            sel_idx = sub_idx[age_ok]
            n_55 = int(sel_idx.size)
            span = float(ages[age_ok].max() - ages[age_ok].min()) if n_55 >= 2 else 0.0
            if n_55 < min_donors or span < min_age_span:
                skipped.append({
                    'study_id': sid,
                    'population': pop,
                    'standing': standing,
                    'model': chosen_model,
                    'n_55plus': n_55,
                    'age_span_55plus': round(span, 2),
                    'reason': f'n_55+={n_55} (<{min_donors}) or span={span:.1f} yr (<{min_age_span:g} yr)',
                })
                continue

            sub_df = samples.iloc[sel_idx].copy()
            covs = list(mspec.get('covariates') or [])
            cats = list(mspec.get('categorical') or [])
            X_c, k_c, keep_c, used_covs = _safe_cohort_design(sub_df, covs, cats)
            sel_kept = sel_idx[keep_c]
            if int(sel_kept.size) < min_donors:
                skipped.append({
                    'study_id': sid, 'population': pop, 'standing': standing, 'model': chosen_model,
                    'n_55plus': int(sel_kept.size), 'age_span_55plus': round(span, 2),
                    'reason': f'complete-case n_55+={int(sel_kept.size)} (<{min_donors})',
                })
                continue

            # Align shared complete-case autosomal probes between cohort and MESA
            c_probes = ds.features.index.astype(str)
            shared = c_probes[c_probes.isin(mesa_probe_pos.index)]
            if len(shared) < 10_000:
                skipped.append({
                    'study_id': sid, 'population': pop, 'standing': standing, 'model': chosen_model,
                    'n_55plus': int(sel_kept.size), 'age_span_55plus': round(span, 2),
                    'reason': f'too few shared probes with MESA ({len(shared)})',
                })
                continue

            c_col = ds.features.index.get_indexer(shared)
            m_col = mesa_probe_pos.loc[shared].to_numpy(dtype=np.int64)
            B_c = np.asarray(ds.beta[np.ix_(sel_kept, c_col)], dtype=np.float64)
            B_m = mesa['beta'][:, m_col]

            # Build target site groups using the cohort's own Chromatin Compartments,
            # and MESA site groups strictly using MESA's own E029 Chromatin Compartments (C3).
            regs = ds.features['region'].iloc[c_col].astype(str).to_numpy()
            site_groups: dict[str, np.ndarray] = {'All': np.arange(len(shared), dtype=np.int64)}
            for rname in sorted(set(regs.tolist())):
                rix = np.flatnonzero(regs == rname)
                if len(rix) >= 100:
                    site_groups[rname] = rix

            mesa_regs = mesa['regions'][m_col]
            mesa_site_groups: dict[str, np.ndarray] = {'All': np.arange(len(shared), dtype=np.int64)}
            for rname in sorted(set(mesa_regs.tolist())):
                rix = np.flatnonzero(mesa_regs == rname)
                if len(rix) >= 100:
                    mesa_site_groups[rname] = rix

            mesa_ref = mesa_split_half_reference(
                B_m, mesa['X_all'], mesa['k_all'],
                mesa['X0'], mesa['k0'], mesa['idx0'],
                mesa['X1'], mesa['k1'], mesa['idx1'],
                mesa_site_groups,
            )
            res_df = evaluate_cohort_xc(
                B_c, X_c, k_c, site_groups, mesa_ref,
                cohort_id=sid, population=pop, standing=standing,
            )
            res_df['model'] = chosen_model
            res_df['used_covariates'] = ';'.join(used_covs)
            frames.append(res_df)
            evaluated.append({
                'study_id': sid,
                'population': pop,
                'standing': standing,
                'model': chosen_model,
                'n_donors_55plus': int(sel_kept.size),
                'age_min': float(pd.to_numeric(samples.iloc[sel_kept]['time']).min()),
                'age_max': float(pd.to_numeric(samples.iloc[sel_kept]['time']).max()),
                'n_shared_cpgs': int(len(shared)),
                'used_covariates': used_covs,
            })

    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        # BH FDR over all direct cohort - MESA contrasts
        pvals = all_df['diff_p_value'].to_numpy(dtype=np.float64)
        fin = np.isfinite(pvals)
        qvals = np.full_like(pvals, np.nan)
        if fin.any():
            qvals[fin] = multipletests(pvals[fin], method='fdr_bh')[1]
        all_df['diff_q_value'] = qvals
    else:
        all_df = pd.DataFrame()

    all_df.to_csv(target / 'xc_concordance.csv', index=False)

    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    summary_rows = []
    if not all_df.empty:
        for (sid, pop, st), grp in all_df.groupby(['study_id', 'population', 'standing'], sort=False):
            r_d = grp[(grp['region'] == 'All') & (grp['metric'] == 'directional_rate')].iloc[0]
            r_s = grp[(grp['region'] == 'All') & (grp['metric'] == 'spread_trend')].iloc[0]
            r_p_df = grp[(grp['region'] == 'PRC2_Strong') & (grp['metric'] == 'spread_trend')]
            summary_rows.append({
                'study_id': str(sid),
                'population': str(pop),
                'standing': str(st),
                'n_donors': int(r_d['n_donors']),
                'n_cpg': int(r_d['n_cpg']),
                'directional_rate_all': round(float(r_d['estimate']), 4),
                'directional_rate_ci_low': round(float(r_d['ci_low']), 4),
                'directional_rate_ci_high': round(float(r_d['ci_high']), 4),
                'directional_verdict': str(r_d['verdict']),
                'mesa_directional_rate_all': round(float(r_d['mesa_estimate']), 4),
                'spread_trend_all': round(float(r_s['estimate']), 4),
                'spread_trend_ci_low': round(float(r_s['ci_low']), 4),
                'spread_trend_ci_high': round(float(r_s['ci_high']), 4),
                'spread_verdict': str(r_s['verdict']),
                'mesa_spread_trend_all': round(float(r_s['mesa_estimate']), 4),
                'spread_trend_prc2': round(float(r_p_df.iloc[0]['estimate']), 4) if not r_p_df.empty else None,
                'spread_trend_prc2_ci_low': round(float(r_p_df.iloc[0]['ci_low']), 4) if not r_p_df.empty else None,
                'spread_trend_prc2_ci_high': round(float(r_p_df.iloc[0]['ci_high']), 4) if not r_p_df.empty else None,
                'spread_prc2_verdict': str(r_p_df.iloc[0]['verdict']) if not r_p_df.empty else None,
                'site_slope_pearson_r': round(float(r_d['site_slope_pearson_r']), 4),
            })
        summary_rows.sort(key=lambda r: (r['standing'] != 'prespecified_replication', r['study_id'], r['population']))

    manifest = {
        'schema': SCHEMA_ID,
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output': portable_path(target, roots),
        'report': portable_path(target / 'XC_REPORT.md', roots),
        'min_age': float(min_age),
        'max_age': float(max_age),
        'min_donors': int(min_donors),
        'min_age_span': float(min_age_span),
        'seed': int(seed),
        'mesa': {
            'dataset': 'GSE56046',
            'population': 'CD14',
            'sex_filter': 'women_only',
            'age_window': [float(min_age), float(max_age)],
            'n_donors': mesa['n_donors'],
            'age_range': mesa['age_range'],
        },
        'evaluated': evaluated,
        'skipped': skipped,
        'summary': summary_rows,
        'environment': manifest_environment({}),
    }
    (target / 'XC_REPORT.md').write_text(_render_xc_report(manifest, all_df), encoding='utf-8')
    write_json_strict(target / 'xc_manifest.json', manifest)
    return manifest
