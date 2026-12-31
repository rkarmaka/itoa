"""Cross-study Replication Ledger & Synthesis (I/O and deterministic aggregation only).

Aggregates completed Study Config outputs under ``results/studies/<study_id>/`` into a unified
Replication Ledger (``REPLICATION_LEDGER.md``, ``replication_ledger.json``, ``replication_ledger.csv``).
Strictly separates ``prespecified_replication`` studies from ``exploratory`` studies (ADR-0004, ADR-0005)
and reports every pre-specified test—including nulls and contradictions—verbatim.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .paths import ConfigError, PathConfig, load_paths
from .provenance import portable_path, write_json_strict
from .studies import SCHEMA_ID as STUDY_SCHEMA_ID
from .studies import STANDINGS

LEDGER_SCHEMA_ID = 'itoa-replication-ledger/1'
VERDICT_ORDER = ('replicated', 'attenuated_or_null', 'contradicted', 'uninformative', 'blocked', 'not_estimable')


class SynthesisError(ConfigError):
    """Raised when study outputs are missing, malformed, or refuse-to-overwrite triggers."""


def discover_completed_studies(
    studies_dir: Path,
    *,
    study_ids: list[str] | None = None,
) -> list[Path]:
    """Return sorted study output directories containing study_manifest.json and replication_summary.csv."""
    if not studies_dir.is_dir():
        return []
    if study_ids:
        dirs = []
        for sid in study_ids:
            d = studies_dir / sid
            if not (d / 'study_manifest.json').is_file() or not (d / 'replication_summary.csv').is_file():
                raise SynthesisError(f'Completed study artifacts not found under {d}')
            dirs.append(d)
        return dirs
    found = []
    for child in sorted(studies_dir.iterdir()):
        if child.is_dir() and (child / 'study_manifest.json').is_file() and (child / 'replication_summary.csv').is_file():
            found.append(child)
    return found


def _summarize_d4_chemistry(study_dir: Path, populations: list[str]) -> list[dict]:
    """Extract D4 probe-chemistry technical diagnostic (Type II / Type I |slope| ratio) from tier2/direction_summary.csv."""
    rows: list[dict] = []
    for pop in populations:
        pop_dir = study_dir / pop if len(populations) > 1 else study_dir
        ds_path = pop_dir / 'tier2' / 'direction_summary.csv'
        if not ds_path.is_file():
            continue
        df = pd.read_csv(ds_path)
        sub = df[df['claim'] == 'D4'] if 'claim' in df.columns else pd.DataFrame()
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append({
            'population': pop,
            'metric': str(r['metric']),
            'ratio_median': round(float(r['estimate']), 4) if pd.notna(r['estimate']) else None,
            'iqr_low': round(float(r['ci_low']), 4) if pd.notna(r['ci_low']) else None,
            'iqr_high': round(float(r['ci_high']), 4) if pd.notna(r['ci_high']) else None,
            'note': str(r.get('note', '')),
        })
    return rows


def discover_completed_paired_studies(paired_dir: Path) -> list[Path]:
    """Return sorted paired study output directories containing paired_manifest.json."""
    if not paired_dir.is_dir():
        return []
    return [
        child for child in sorted(paired_dir.iterdir())
        if child.is_dir() and (child / 'paired_manifest.json').is_file()
    ]


def discover_completed_developmental_studies(dev_dir: Path) -> list[Path]:
    """Return sorted developmental remodeling (V1) output directories containing developmental_manifest.json."""
    if not dev_dir.is_dir():
        return []
    return [
        child for child in sorted(dev_dir.iterdir())
        if child.is_dir() and (child / 'developmental_manifest.json').is_file()
    ]


def discover_completed_sequencing_studies(seq_dir: Path) -> list[Path]:
    """Return sorted Wave 4 sequencing output directories containing sequencing_manifest.json."""
    if not seq_dir.is_dir():
        return []
    return [
        child for child in sorted(seq_dir.iterdir())
        if child.is_dir() and (child / 'sequencing_manifest.json').is_file()
    ]


def _summarize_mask_sensitivity(study_dir: Path, populations: list[str]) -> list[dict]:
    """Extract compact Probe Mask sensitivity summary on All distortion & entropy slopes if present."""
    rows: list[dict] = []
    for pop in populations:
        pop_dir = study_dir / pop if len(populations) > 1 else study_dir
        comp_path = pop_dir / 'probe_mask_sensitivity_comparison.csv'
        if not comp_path.is_file():
            continue
        df = pd.read_csv(comp_path)
        if df.empty:
            continue
        pref = 'adjusted' if 'adjusted' in set(df['model']) else 'unadjusted'
        sub = df[(df['region'] == 'All') & (df['model'] == pref) & (df['outcome'].isin(['distortion', 'entropy']))]
        for r in sub.itertuples(index=False):
            u = float(r.estimate_unmasked)
            m = float(r.estimate_masked)
            rel = abs(m - u) / abs(u) if abs(u) > 1e-15 else np.nan
            sign_flip = bool((u * m) < 0)
            rows.append({
                'population': pop,
                'model': pref,
                'outcome': str(r.outcome),
                'estimate_unmasked': u,
                'estimate_masked': m,
                'rel_shift': round(float(rel), 4) if np.isfinite(rel) else None,
                'sign_flipped': sign_flip,
            })
    return rows


def _summarize_paired(study_dir: Path, paired_meta: dict | None) -> dict | None:
    if not paired_meta:
        return None
    pa, pb = paired_meta['population_a'], paired_meta['population_b']
    pdir = study_dir / f'paired_{pa}_vs_{pb}'
    slope_path = pdir / 'paired_slope_contrasts.csv'
    level_path = pdir / 'paired_level_contrasts.csv'
    out: dict[str, Any] = {
        'population_a': pa,
        'population_b': pb,
        'n_paired_eval': int(paired_meta.get('n_paired_eval', 0)),
        'output': paired_meta.get('output', ''),
        'all_distortion_slope_diff': None,
        'all_distortion_db_slope_diff': None,
        'all_distortion_level_diff': None,
    }
    if slope_path.is_file():
        sdf = pd.read_csv(slope_path)
        pref = 'adjusted' if 'adjusted' in set(sdf['model']) else 'unadjusted'
        for outcome, key, scale in (
            ('distortion', 'all_distortion_slope_diff', 1e4 * 10.0),
            ('distortion_db', 'all_distortion_db_slope_diff', 10.0),
        ):
            sub = sdf[(sdf['region'] == 'All') & (sdf['outcome'] == outcome) & (sdf['model'] == pref)]
            if not sub.empty:
                r0 = sub.iloc[0]
                out[key] = {
                    'model': pref,
                    'estimate_per_decade': round(float(r0['estimate']) * scale, 4),
                    'ci_low': round(float(r0['ci_low']) * scale, 4),
                    'ci_high': round(float(r0['ci_high']) * scale, 4),
                    'p_value': float(r0['p_value']),
                    'q_value': float(r0['q_value']),
                }
    if level_path.is_file():
        ldf = pd.read_csv(level_path)
        sub = ldf[(ldf['region'] == 'All') & (ldf['outcome'] == 'distortion')]
        if not sub.empty:
            r0 = sub.iloc[0]
            out['all_distortion_level_diff'] = {
                'estimate_1e4': round(float(r0['diff_a_minus_b']) * 1e4, 4),
                'ci_low': round(float(r0['ci_low']) * 1e4, 4),
                'ci_high': round(float(r0['ci_high']) * 1e4, 4),
                'n_a_gt_b': int(r0['n_a_gt_b']),
                'n_a_lt_b': int(r0['n_a_lt_b']),
            }
    return out


def _is_truthy(val: Any) -> bool:
    if pd.isna(val):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return str(val).strip().lower() in ('true', '1', 'yes')


def _tally_by_standing(ledger_df: pd.DataFrame, standing: str) -> list[dict]:
    """Compute per-(tier, claim, estimand) verdict tallies strictly within one Study Standing."""
    sub = ledger_df[ledger_df['standing'] == standing]
    if sub.empty:
        return []
    has_conf = 'covariate_confounded_with_band' in sub.columns
    has_adj = 'band_adjusted' in sub.columns
    has_sc_chg = 'scaling_verdict_changed' in sub.columns
    rows: list[dict] = []
    grouped = sub.groupby(['tier', 'claim', 'estimand'], sort=False)
    for (tier, claim, estimand), grp in grouped:
        counts = {v: int((grp['verdict'] == v).sum()) for v in VERDICT_ORDER}
        by_v = {}
        for v in VERDICT_ORDER:
            pops = []
            for r in grp[grp['verdict'] == v].itertuples(index=False):
                label = f"{r.study_id}:{r.population}"
                if has_conf and _is_truthy(getattr(r, 'covariate_confounded_with_band', False)):
                    label = f"{label} [covariate_confounded_with_band; unadjusted]"
                pops.append(label)
            if pops:
                by_v[v] = pops
        bench_vals = grp['mesa_benchmark'].dropna().unique()
        bench = float(bench_vals[0]) if len(bench_vals) else None
        n_conf = int(grp['covariate_confounded_with_band'].map(_is_truthy).sum()) if has_conf else 0
        # Never count a covariate_confounded_with_band verdict as adjusted (ADR-0011)
        if has_adj:
            adj_mask = grp['band_adjusted'].map(_is_truthy)
            if has_conf:
                adj_mask = adj_mask & (~grp['covariate_confounded_with_band'].map(_is_truthy))
            n_adj = int(adj_mask.sum())
        else:
            n_adj = 0
        n_sc_chg = int(grp['scaling_verdict_changed'].map(_is_truthy).sum()) if has_sc_chg else 0
        rows.append({
            'standing': standing,
            'tier': str(tier),
            'claim': str(claim),
            'estimand': str(estimand),
            'unit': str(grp['unit'].iloc[0]),
            'mesa_benchmark': bench,
            'n_tests': int(len(grp)),
            'n_band_adjusted': n_adj,
            'n_band_confounded': n_conf,
            'n_scaling_verdict_changed': n_sc_chg,
            **counts,
            'populations_by_verdict': by_v,
        })
    return rows


def _build_amendment_comparisons(ledger_df: pd.DataFrame) -> list[dict]:
    """Collect side-by-side Old (legacy) vs. New (ADR-0011) verdicts for post-hoc rules and changed Tier 1 claims.

    Includes:
      - Every ``C1`` row (rule amended after results were seen (post hoc))
      - Every ``C5_not_stable`` row (10e-5 NI margin amended after results were seen (post hoc))
      - Every ``tier1`` row whose verdict changed due to physical span scaling (``verdict_legacy != verdict``).
    """
    if ledger_df.empty:
        return []
    has_legacy = 'verdict_legacy' in ledger_df.columns
    has_status = 'rule_status' in ledger_df.columns
    rows: list[dict] = []
    for r in ledger_df.itertuples(index=False):
        claim = str(r.claim)
        tier = str(r.tier)
        v_new = str(r.verdict)
        raw_old = getattr(r, 'verdict_legacy', '') if has_legacy else ''
        v_old = '' if pd.isna(raw_old) else str(raw_old).strip()
        is_posthoc_claim = claim in ('C1', 'C5_not_stable')
        tier1_changed = (tier == 'tier1') and bool(v_old) and (v_old != v_new)
        if not (is_posthoc_claim or tier1_changed):
            continue
        raw_status = getattr(r, 'rule_status', '') if has_status else ''
        if is_posthoc_claim:
            rule_status = 'amended after results were seen (post hoc)'
        elif not pd.isna(raw_status) and str(raw_status).strip():
            rule_status = str(raw_status).strip()
        else:
            rule_status = 'span_scaling_amended'
        v_old_disp = v_old if v_old else 'n/a (pre-ADR-0011)'
        rows.append({
            'study_id': str(r.study_id),
            'standing': str(r.standing),
            'tier': tier,
            'population': str(r.population),
            'model': str(r.model),
            'claim': claim,
            'estimand': str(r.estimand),
            'rule_status': rule_status,
            'verdict_old': v_old_disp,
            'verdict_new': v_new,
            'changed': bool(v_old) and (v_old != v_new),
            'estimate': float(r.estimate) if pd.notna(r.estimate) else None,
            'ci_low': float(r.ci_low) if pd.notna(r.ci_low) else None,
            'ci_high': float(r.ci_high) if pd.notna(r.ci_high) else None,
            'note': '' if pd.isna(r.note) else str(r.note),
        })
    return rows


def _build_scaling_sensitivity_changes(ledger_df: pd.DataFrame) -> list[dict]:
    """Collect all ``delta_s2``-type rows whose verdict changes between linear and quadratic span scaling."""
    if ledger_df.empty or 'scaling_verdict_changed' not in ledger_df.columns:
        return []
    sub = ledger_df[ledger_df['scaling_verdict_changed'].map(_is_truthy)]
    rows: list[dict] = []
    for r in sub.itertuples(index=False):
        vq = getattr(r, 'verdict_quad_scaling', '')
        bq = getattr(r, 'mesa_benchmark_quad', np.nan)
        rows.append({
            'study_id': str(r.study_id),
            'standing': str(r.standing),
            'tier': str(r.tier),
            'population': str(r.population),
            'claim': str(r.claim),
            'estimand': str(r.estimand),
            'estimate': float(r.estimate) if pd.notna(r.estimate) else None,
            'ci_low': float(r.ci_low) if pd.notna(r.ci_low) else None,
            'ci_high': float(r.ci_high) if pd.notna(r.ci_high) else None,
            'mesa_benchmark_linear': float(r.mesa_benchmark) if pd.notna(r.mesa_benchmark) else None,
            'verdict_linear': str(r.verdict),
            'mesa_benchmark_quad': float(bq) if pd.notna(bq) else None,
            'verdict_quad': '' if pd.isna(vq) else str(vq),
        })
    return rows


def _build_inference_method_changes(ledger_df: pd.DataFrame) -> list[dict]:
    """Collect every row whose verdict changes between the old bootstrap and the new default inference method (Guardrail #13)."""
    if ledger_df.empty or 'inference_verdict_changed' not in ledger_df.columns:
        return []
    sub = ledger_df[ledger_df['inference_verdict_changed'].map(_is_truthy)]
    rows: list[dict] = []
    for r in sub.itertuples(index=False):
        inf_m = getattr(r, 'inference_method', '')
        v_old = getattr(r, 'verdict_old_bootstrap', '')
        rows.append({
            'study_id': str(r.study_id),
            'standing': str(r.standing),
            'tier': str(r.tier),
            'population': str(r.population),
            'claim': str(r.claim),
            'estimand': str(r.estimand),
            'inference_method': '' if pd.isna(inf_m) else str(inf_m),
            'verdict_old_bootstrap': '' if pd.isna(v_old) else str(v_old),
            'verdict_new_default': str(r.verdict),
            'estimate': float(r.estimate) if pd.notna(r.estimate) else None,
            'ci_low': float(r.ci_low) if pd.notna(r.ci_low) else None,
            'ci_high': float(r.ci_high) if pd.notna(r.ci_high) else None,
            'note': '' if pd.isna(r.note) else str(r.note),
        })
    return rows


def _summarize_population_inference_methods(rep_df: pd.DataFrame, populations: list[str]) -> dict[str, dict[str, str]]:
    """Record per-population CI inference method for Tier 1 band contrasts and Tier 2 category excesses."""
    out: dict[str, dict[str, str]] = {}
    has_col = (not rep_df.empty) and ('inference_method' in rep_df.columns)
    for pop in populations:
        if not has_col:
            out[pop] = {'band': 'bootstrap (legacy)', 'category': 'bootstrap (legacy)'}
            continue
        sub = rep_df[rep_df['population'].astype(str) == str(pop)]
        t1_band = sub[(sub['tier'] == 'tier1') & (sub['estimand'].isin(['dD', 'dBc', 'ds2', 'dI']))]
        t2_cat = sub[(sub['tier'] == 'tier2') & (sub['claim'].isin(['C1', 'C2', 'C3', 'C5', 'C5_not_stable', 'C6']))]

        def _pick(frame: pd.DataFrame) -> str:
            if frame.empty:
                return 'n/a'
            vals = [str(v).strip() for v in frame['inference_method'].dropna().unique() if str(v).strip()]
            return ','.join(vals) if vals else 'bootstrap (legacy)'

        out[pop] = {'band': _pick(t1_band), 'category': _pick(t2_cat)}
    return out


def _render_ledger_md(ledger: dict, ledger_df: pd.DataFrame) -> str:
    lines = [
        '# Cross-Study ITOA Replication Ledger',
        '',
        f"- **Schema**: `{ledger['schema']}`",
        f"- **Generated at**: `{ledger['generated_at']}`",
        f"- **Studies included**: {len(ledger['studies'])} "
        f"(`prespecified_replication`: {sum(1 for s in ledger['studies'] if s['standing'] == 'prespecified_replication')}, "
        f"`exploratory`: {sum(1 for s in ledger['studies'] if s['standing'] == 'exploratory')})",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation))**: Pre-specified replication '
        '(`prespecified_replication`) and previously inspected studies (`exploratory`) are tallied strictly separately '
        'and never pooled into one headline rate. Reference mismatch is not automatically molecular damage; '
        'between-individual dispersion is not cell-to-cell variability; cross-sectional age slopes are not measured '
        'molecular transition rates. Every pre-specified test—including null, uninformative, and contradictory outcomes—is reported verbatim.',
        '',
        '## 1. Studies Included',
        '',
        '| Study ID | Study Standing | Dataset | Populations | CI Inference Method (per Population: Band / Category) | Tier 2 | Report |',
        '|---|---|---|---|---|---|---|',
    ]
    for s in ledger['studies']:
        pops = ', '.join(f'`{p}`' for p in s['populations'])
        inf_map = s.get('inference_methods_by_population') or {}
        inf_parts = []
        for p in s['populations']:
            im = inf_map.get(p) or {}
            b_m = im.get('band', 'bootstrap (legacy)')
            c_m = im.get('category', 'n/a')
            inf_parts.append(f"`{p}`: {b_m}" if (c_m in ('n/a', b_m)) else f"`{p}`: {b_m} / {c_m}")
        inf_str = '; '.join(inf_parts) if inf_parts else 'bootstrap (legacy)'
        t2_flag = 'yes' if s['has_tier2'] else 'no'
        rep_link = f"[{s['id']}/STUDY_REPORT.md]({s['id']}/STUDY_REPORT.md)"
        lines.append(
            f"| `{s['id']}` | `{s['standing']}` | `{s['dataset']}` | {pops} | {inf_str} | {t2_flag} | {rep_link} |"
        )
    lines.append('')

    def _emit_tally_section(section_num: str, title: str, standing: str, tallies: list[dict]):
        lines.append(f'## {section_num}. {title} (`{standing}`)')
        lines.append('')
        if not tallies:
            lines.append(f'_No studies with standing `{standing}` recorded._')
            lines.append('')
            return
        for tkey, label in (('tier1', 'Tier 1 Framework & Compartment Claims'), ('tier2', 'Tier 2 Functional Architecture, Direction & Crossover Claims')):
            sub = [t for t in tallies if t['tier'] == tkey]
            if not sub:
                continue
            lines.extend([
                f'### {label}',
                '',
            ])
            if tkey == 'tier2' and any(t['claim'] in ('C1', 'C5_not_stable') for t in sub):
                lines.extend([
                    '> **Guardrail #13 (Post-hoc rule amendments)**: The `C5_not_stable` non-inferiority margin '
                    '(`10 × 10⁻⁵ β²` at MESA 19.2-yr span) and the `C1` multi-category/multi-family rule '
                    '(`>= 2` categories across `>= 2` families) were **amended after results were seen (post hoc)** '
                    '(ADR-0011), not pre-specified. Side-by-side old vs. new verdicts appear in the Amendments '
                    'Comparison table below.',
                    '',
                ])
            lines.extend([
                '| Claim | Estimand | Unit | MESA Benchmark | Replicated | Attenuated/Null | Contradicted | Uninformative | Blocked | Not Est. | Populations (by verdict) |',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|',
            ])
            for t in sub:
                bench = f"{t['mesa_benchmark']}" if t['mesa_benchmark'] is not None else 'directional'
                detail = '; '.join(f"**{v}**: {', '.join(ps)}" for v, ps in t['populations_by_verdict'].items())
                claim_disp = f"**{t['claim']}** _(post hoc)_" if t['claim'] in ('C1', 'C5_not_stable') else f"**{t['claim']}**"
                lines.append(
                    f"| {claim_disp} | `{t['estimand']}` | {t['unit']} | {bench} | "
                    f"{t['replicated']} | {t['attenuated_or_null']} | {t['contradicted']} | "
                    f"{t['uninformative']} | {t['blocked']} | {t['not_estimable']} | {detail} |"
                )
            lines.append('')

    _emit_tally_section('2', 'Pre-Specified Replication Tallies', 'prespecified_replication', ledger['tallies']['prespecified_replication'])
    _emit_tally_section('3', 'Exploratory Studies (Isolated)', 'exploratory', ledger['tallies']['exploratory'])

    # Post-hoc rule & span-scaling amendments side-by-side comparison (Guardrail #13; ADR-0011)
    amendments = ledger.get('amendment_comparisons') or []
    if amendments:
        lines += [
            '### Post-Hoc Rule & Span-Scaling Amendments — Old vs. New Verdicts (Guardrail #13)',
            '',
            '> **Guardrail #13**: Rules for `C1` (`>= 2` categories across `>= 2` families) and `C5_not_stable` '
            '(`10 × 10⁻⁵ β²` non-inferiority margin at MESA 19.2-yr span) were **amended after results were seen '
            '(post hoc)** (ADR-0011), not pre-specified. All `C1`, `C5_not_stable`, and Tier 1 span-scaling verdict '
            'changes are shown side by side below.',
            '',
            '| Study | Standing | Tier | Population | Claim | Estimand | Rule Status | Old Verdict (Legacy) | New Verdict (ADR-0011) | Changed | Estimate [95% CI] |',
            '|---|---|---|---|---|---|---|---|---|---|---|',
        ]
        for a in amendments:
            ci_str = f"{a['estimate']} [{a['ci_low']}, {a['ci_high']}]" if a['ci_low'] is not None else (
                f"{a['estimate']}" if a['estimate'] is not None else 'n/a'
            )
            chg_str = '**YES**' if a['changed'] else 'no'
            lines.append(
                f"| `{a['study_id']}` | `{a['standing']}` | `{a['tier']}` | `{a['population']}` | "
                f"**{a['claim']}** | `{a['estimand']}` | {a['rule_status']} | `{a['verdict_old']}` | "
                f"**{a['verdict_new']}** | {chg_str} | {ci_str} |"
            )
        lines.append('')

    # Delta-s^2 linear vs. quadratic span-scaling sensitivity (ADR-0011 Round-2)
    sc_changes = ledger.get('scaling_sensitivity_changes') or []
    if sc_changes:
        lines += [
            '### Delta-s² Span-Scaling Sensitivity — Verdicts Changing Between Linear and Quadratic Scaling',
            '',
            '| Study | Standing | Tier | Population | Claim | Estimand | Estimate [95% CI] | Linear Bench / Verdict | Quadratic Bench / Verdict |',
            '|---|---|---|---|---|---|---|---|---|',
        ]
        for sc in sc_changes:
            ci_str = f"{sc['estimate']} [{sc['ci_low']}, {sc['ci_high']}]" if sc['ci_low'] is not None else 'n/a'
            bl = f"{sc['mesa_benchmark_linear']}" if sc['mesa_benchmark_linear'] is not None else 'n/a'
            bq = f"{sc['mesa_benchmark_quad']}" if sc['mesa_benchmark_quad'] is not None else 'n/a'
            lines.append(
                f"| `{sc['study_id']}` | `{sc['standing']}` | `{sc['tier']}` | `{sc['population']}` | "
                f"**{sc['claim']}** | `{sc['estimand']}` | {ci_str} | {bl} (`{sc['verdict_linear']}`) | "
                f"{bq} (**{sc['verdict_quad']}**) |"
            )
        lines.append('')

    # Inference-method calibration changes: old bootstrap vs. new default (ADR-0011 Round 3; Guardrail #13)
    inf_changes = ledger.get('inference_method_changes') or []
    if inf_changes:
        lines += [
            '### Inference-Method Calibration — Verdicts Changing Between Old Bootstrap and New Default (Guardrail #13)',
            '',
            '> **Guardrail #13**: Both the old stratified donor bootstrap verdict and the calibrated default '
            'inference verdict (delete-one-donor jackknife, ADR-0011 Round 3) are shown side by side for every '
            'claim whose verdict changed.',
            '',
            '| Study | Standing | Tier | Population | Claim | Estimand | New Method | Old Bootstrap Verdict | New Default Verdict | Estimate [95% CI] |',
            '|---|---|---|---|---|---|---|---|---|---|',
        ]
        for ic in inf_changes:
            ci_str = f"{ic['estimate']} [{ic['ci_low']}, {ic['ci_high']}]" if ic['ci_low'] is not None else (
                f"{ic['estimate']}" if ic['estimate'] is not None else 'n/a'
            )
            lines.append(
                f"| `{ic['study_id']}` | `{ic['standing']}` | `{ic['tier']}` | `{ic['population']}` | "
                f"**{ic['claim']}** | `{ic['estimand']}` | `{ic['inference_method']}` | "
                f"`{ic['verdict_old_bootstrap']}` | **{ic['verdict_new_default']}** | {ci_str} |"
            )
        lines.append('')

    # Section 4: Technical Diagnostics & Paired Cross-Lineage Contrasts
    lines += ['## 4. Technical Diagnostics & Paired Population Contrasts', '']
    mask_rows = [(s['id'], s['standing'], r) for s in ledger['studies'] for r in s.get('probe_mask_sensitivity', [])]
    if mask_rows:
        lines += [
            '### Probe Mask Sensitivity (`All` compartment, unmasked vs. Zhou mask removed)',
            '',
            '| Study | Standing | Population | Model | Outcome | Unmasked Slope | Masked Slope | Rel. Shift | Sign Flipped |',
            '|---|---|---|---|---|---:|---:|---:|---|',
        ]
        for sid, st, r in mask_rows:
            rs = f"{r['rel_shift'] * 100:.2f}%" if r['rel_shift'] is not None else 'n/a'
            lines.append(
                f"| `{sid}` | `{st}` | `{r['population']}` | `{r['model']}` | `{r['outcome']}` | "
                f"{r['estimate_unmasked']:.3e} | {r['estimate_masked']:.3e} | {rs} | {'YES' if r['sign_flipped'] else 'no'} |"
            )
        lines.append('')

    d4_rows = [(s['id'], s['standing'], r) for s in ledger['studies'] for r in s.get('d4_probe_chemistry', [])]
    if d4_rows:
        lines += [
            '### Probe Chemistry Diagnostic (`D4`, METHOD — Type II / Type I `|slope|` ratio across matched `(cgi, q)` strata)',
            '',
            '| Study | Standing | Population | Median Ratio (II / I) | IQR | Detail |',
            '|---|---|---|---:|---|---|',
        ]
        for sid, st, r in d4_rows:
            med = f"{r['ratio_median']:.3f}" if r['ratio_median'] is not None else 'n/a'
            iqr = f"[{r['iqr_low']:.3f}, {r['iqr_high']:.3f}]" if r['iqr_low'] is not None else 'n/a'
            lines.append(f"| `{sid}` | `{st}` | `{r['population']}` | {med} | {iqr} | {r['note']} |")
        lines.append('')

    paired_studies = [(s['id'], s['standing'], s['paired_contrast']) for s in ledger['studies'] if s.get('paired_contrast')]
    if paired_studies:
        lines += ['### Within-Study Paired Population Contrasts (Same-Donor)', '']
        for sid, st, pc in paired_studies:
            lines.append(f"- **`{sid}` (`{st}`) — `{pc['population_a']}` vs. `{pc['population_b']}`** (`n = {pc['n_paired_eval']}` evaluation pairs):")
            if pc.get('all_distortion_level_diff'):
                lv = pc['all_distortion_level_diff']
                lines.append(
                    f"  - Level diff (`All` distortion, 1e-4 β²): `{lv['estimate_1e4']}` (`[{lv['ci_low']}, {lv['ci_high']}]`; "
                    f"`{lv['n_a_gt_b']}` > / `{lv['n_a_lt_b']}` <)"
                )
            if pc.get('all_distortion_slope_diff'):
                sl = pc['all_distortion_slope_diff']
                lines.append(
                    f"  - Slope diff (`All` distortion, 1e-4 β²/decade, {sl['model']}): `{sl['estimate_per_decade']}` "
                    f"(`[{sl['ci_low']}, {sl['ci_high']}]`, p={sl['p_value']:.3g}, q={sl['q_value']:.3g})"
                )
            if pc.get('all_distortion_db_slope_diff'):
                db = pc['all_distortion_db_slope_diff']
                lines.append(
                    f"  - Slope diff (`All` distortion_db, dB/decade, {db['model']}): `{db['estimate_per_decade']}` "
                    f"(`[{db['ci_low']}, {db['ci_high']}]`, p={db['p_value']:.3g}, q={db['q_value']:.3g})"
                )
        lines.append('')

    xpaired = ledger.get('paired_studies') or []
    if xpaired:
        lines += [
            '### Paired Cross-Lineage Studies (`C3b` Polycomb Dispersion, `I1` Identity MI, `C8` Departure Contrast & `I5` Purity)',
            '',
            '| Paired Study | Standing | Contrast | Shared Pairs (ref / eval) | `C3b` `PC_PRC2_ESC` Per-Pop Excesses (`PopA` / `PopB`, 1e-5 β²) | `C3b` `PC_PRC2_ESC` Diff (`A − B`, 1e-5 β²) | `I1` Primary Panel `ΔI` (bits/CpG, % change) | `C8` `PopA` / `PopB` / `PopB − PopA` (`L_D` dB; slope dB/dec) | Report |',
            '|---|---|---|---:|---|---|---|---|---|',
        ]
        for ps in xpaired:
            c3b_pops_str = 'n/a'
            c3b_diff_str = 'n/a'
            for c in ps.get('c3b_summary') or []:
                if c['category'] == 'PC_PRC2_ESC' and c['metric'] == 'delta_s2':
                    ea = c.get('excess_a_1e5')
                    eb = c.get('excess_b_1e5')
                    if ea is not None and eb is not None:
                        ea_ci = (
                            f" [{c['excess_a_ci_low_1e5']:+.2f}, {c['excess_a_ci_high_1e5']:+.2f}]"
                            if (c.get('excess_a_ci_low_1e5') is not None and c.get('excess_a_ci_high_1e5') is not None)
                            else ''
                        )
                        eb_ci = (
                            f" [{c['excess_b_ci_low_1e5']:+.2f}, {c['excess_b_ci_high_1e5']:+.2f}]"
                            if (c.get('excess_b_ci_low_1e5') is not None and c.get('excess_b_ci_high_1e5') is not None)
                            else ''
                        )
                        c3b_pops_str = f"`{ps['population_a']}` {ea:+.2f}{ea_ci} / `{ps['population_b']}` {eb:+.2f}{eb_ci}"
                    c3b_diff_str = f"{c['diff_1e5']:+.2f} [{c['diff_ci_low_1e5']:+.2f}, {c['diff_ci_high_1e5']:+.2f}]"
                    break
            i1_str = 'n/a'
            for item in ps.get('i1_summary') or []:
                if item['panel'] == 'ref_gap_ge_20':
                    pct = f"{item['pct_change']:+.2f}%" if item.get('pct_change') is not None else 'n/a'
                    i1_str = f"{item['delta_I_bits']:+.5f} [{item['delta_I_ci_low']:+.5f}, {item['delta_I_ci_high']:+.5f}] ({pct})"
                    break
            c8_parts = []
            for item in ps.get('c8_summary') or []:
                if item['design'] == 'band_contrast' and item['metric'] == 'L_D_db' and item.get('diff_ci_low') is not None:
                    a_s = f"{item['est_a']:+.2f}" if item.get('est_a') is not None else 'n/a'
                    b_s = f"{item['est_b']:+.2f}" if item.get('est_b') is not None else 'n/a'
                    c8_parts.append(
                        f"band {a_s} / {b_s} / Δ={item['diff_b_minus_a']:+.2f} [{item['diff_ci_low']:+.2f}, {item['diff_ci_high']:+.2f}] dB"
                    )
                elif item['design'] == 'continuous_slope' and item['metric'] == 'distortion_db_slope' and item.get('diff_ci_low') is not None:
                    a_s = f"{item['est_a']:+.2f}" if item.get('est_a') is not None else 'n/a'
                    b_s = f"{item['est_b']:+.2f}" if item.get('est_b') is not None else 'n/a'
                    c8_parts.append(
                        f"slope {a_s} / {b_s} / Δ={item['diff_b_minus_a']:+.2f} [{item['diff_ci_low']:+.2f}, {item['diff_ci_high']:+.2f}] dB/dec"
                    )
            c8_str = '; '.join(c8_parts) if c8_parts else 'n/a'
            rep_rel = f"../paired/{ps['id']}/PAIRED_REPORT.md"
            lines.append(
                f"| `{ps['id']}` | `{ps['standing']}` | `{ps['dataset_a']}:{ps['population_a']}` vs. `{ps['dataset_b']}:{ps['population_b']}` | "
                f"{ps['n_ref_pairs']} / {ps['n_eval_pairs']} | {c3b_pops_str} | {c3b_diff_str} | {i1_str} | {c8_str} | [{ps['id']}/PAIRED_REPORT.md]({rep_rel}) |"
            )
        lines.append('')
        for ps in xpaired:
            i5_list = ps.get('i5_summary') or []
            if i5_list:
                lines.append(
                    f"- **Claim `I5` sort-purity directional shift (`{ps['id']}` — `{ps['population_b']}` toward `{ps['population_a']}`; "
                    f"primary: donor-bootstrap 95% CI, CpG-perm `p` descriptive only with donors fixed)**:"
                )
                for item in i5_list:
                    att = f"{item['attenuation_pct']:.1f}%" if item.get('attenuation_pct') is not None else 'n/a'
                    cr = f"{item['corr_score_with_purity']:+.3f}" if item.get('corr_score_with_purity') is not None else 'n/a'
                    bv = item.get('donor_boot_verdict')
                    if not bv:
                        ex_u = (item['unadj_ci_low_1e3'] > 0) or (item['unadj_ci_high_1e3'] < 0)
                        ex_a = (item['adj_ci_low_1e3'] > 0) or (item['adj_ci_high_1e3'] < 0)
                        bv = 'unadj_unresolved' if not ex_u else ('attenuated_to_null' if not ex_a else 'persists_after_purity_adj')
                    lines.append(
                        f"  - `{item['panel']}` (`n={item['n_markers']}`): primary donor-boot **`{bv}`** — "
                        f"unadj `{item['unadj_slope_1e3']:+.3f}` `[{item['unadj_ci_low_1e3']:+.3f}, {item['unadj_ci_high_1e3']:+.3f}]` ×10⁻³ β/dec, "
                        f"purity-adj `{item['adj_slope_1e3']:+.3f}` `[{item['adj_ci_low_1e3']:+.3f}, {item['adj_ci_high_1e3']:+.3f}]` "
                        f"(attenuation `{att}`, `r(score, purity) = {cr}`; descriptive fixed-donor CpG-perm `p={item['cpg_perm_p']:.4g}`)"
                    )
        lines.append('')

    xc_data = ledger.get('xc_concordance')
    if xc_data and xc_data.get('summary'):
        lines += [
            '### Cross-Cohort Matched-Slope Concordance (`XC` — Reference-Free vs. MESA Ages 55–80)',
            '',
            f"Full report: [XC_REPORT.md](../xc/XC_REPORT.md) (MESA `GSE56046:CD14` blood-draw ages 55–80, `n = {xc_data['mesa']['n_donors']}` donors, split-half out-of-sample signs).",
            '',
            '| Study | Standing | Population | n (55+) | `directional_rate` All (10⁻³ β/dec) | `spread_trend` All (10⁻⁵ β²/dec) | `spread_trend` PRC2 (10⁻⁵ β²/dec) | Site-Slope `r` | Verdicts (`dir` / `spr` / `PRC2`) |',
            '|---|---|---|---:|---:|---:|---:|---:|---|',
        ]
        for r in xc_data['summary']:
            prc = (
                f"{r['spread_trend_prc2']:+.2f} [{r['spread_trend_prc2_ci_low']:+.2f}, {r['spread_trend_prc2_ci_high']:+.2f}]"
                if r.get('spread_trend_prc2') is not None else 'n/a'
            )
            lines.append(
                f"| `{r['study_id']}` | `{r['standing']}` | `{r['population']}` | {r['n_donors']} | "
                f"{r['directional_rate_all']:+.3f} [{r['directional_rate_ci_low']:+.3f}, {r['directional_rate_ci_high']:+.3f}] | "
                f"{r['spread_trend_all']:+.2f} [{r['spread_trend_ci_low']:+.2f}, {r['spread_trend_ci_high']:+.2f}] | "
                f"{prc} | {r['site_slope_pearson_r']:+.3f} | "
                f"**{r['directional_verdict']}** / **{r['spread_verdict']}** / **{r.get('spread_prc2_verdict') or 'n/a'}** |"
            )
        lines.append('')

    dev_studies = ledger.get('developmental_studies') or []
    if dev_studies:
        lines += [
            '### Developmental Remodeling Benchmarks (`V1` — Guardrail #8 Counterexample, Isolated from Adult-Aging Tallies)',
            '',
            '> **Guardrail #8**: Normal prenatal/postnatal/immune development is remodeling, NOT molecular deterioration. '
            'These benchmarks are kept strictly separate from adult-aging tallies in Sections 2–3.',
            '',
            '| Study | Standing | Population | Transition | Endpoint `D` (vs. MESA) | `B_c/(B_c+s²)` (95% CI) | `KL(μ‖q)/E[KL]` (95% CI) | Reversal `ρ(D)` / `ρ(split)` | `V1` Status | Report |',
            '|---|---|---|---|---:|---|---|---|---|---|',
        ]
        for ds in dev_studies:
            v1 = ds['v1_verdict']
            ep = v1['endpoint_metrics']
            rev = ds['reversal_summary']
            labels = ds.get('stage_labels') or {}
            trans = f"{labels.get(v1['ref_stage'], v1['ref_stage'])} → {labels.get(v1['endpoint_stage'], v1['endpoint_stage'])}"
            rep_rel = f"../developmental/{ds['id']}/DEVELOPMENTAL_REPORT.md"
            rho_d = rev.get('spearman_rho_D')
            rho_s = rev.get('spearman_rho_D_refsplit')
            if rev.get('status') == 'not_testable' or rho_d is None or not np.isfinite(float(rho_d)):
                rev_cell = '`not_testable` (<3 stages)'
            else:
                rev_cell = f"`{float(rho_d):+.3f}` / `{float(rho_s):+.3f}`"
            lines.append(
                f"| `{ds['id']}` | `{ds['standing']}` | `{ds['dataset']}:{ds['population']}` | {trans} | "
                f"{ep['D']:.5f} ({ep['fold_D_vs_mesa_adult']:.1f}×) | "
                f"{100.0 * ep['systematic_share_bc']:.1f}% [{100.0 * ep['systematic_share_bc_ci_low']:.1f}%, {100.0 * ep['systematic_share_bc_ci_high']:.1f}%] | "
                f"{100.0 * ep['systematic_share_kl']:.1f}% [{100.0 * ep['systematic_share_kl_ci_low']:.1f}%, {100.0 * ep['systematic_share_kl_ci_high']:.1f}%] | "
                f"{rev_cell} | "
                f"**{v1['status']}** | [{ds['id']}/DEVELOPMENTAL_REPORT.md]({rep_rel}) |"
            )
        lines.append('')
        for ds in dev_studies:
            ac = ds['v1_verdict'].get('embedded_adult_contrast')
            if ac:
                ep = ds['v1_verdict']['endpoint_metrics']
                lines.append(
                    f"- **Embedded same-cohort adult contrast (`{ds['id']}` — `{ac['ref_stage']}` → `{ac['target_stage']}`)**: "
                    f"adult `D = {ac['D']:.5f}` (`[{ac['D_ci_low']:.5f}, {ac['D_ci_high']:.5f}]`; developmental `D` is **{ac['dev_to_adult_D_ratio']:.1f}×** larger), "
                    f"adult `B_c/(B_c+s²) = {100.0 * ac['systematic_share_bc']:.1f}%` (`[{100.0 * ac['systematic_share_bc_ci_low']:.1f}%, {100.0 * ac['systematic_share_bc_ci_high']:.1f}%]`) "
                    f"vs. developmental **{100.0 * ep['systematic_share_bc']:.1f}%**, "
                    f"adult `KL(μ‖q)/E[KL] = {100.0 * ac['systematic_share_kl']:.1f}%` vs. developmental **{100.0 * ep['systematic_share_kl']:.1f}%**."
                )
        lines.append('')

    seq_studies = ledger.get('sequencing_studies') or []
    if seq_studies:
        lines += [
            '### Wave 4 Sequencing, Single-Cell Joint Organization (`R1`/`R2`) & Longitudinal WGBS (Guardrails #5 & #6, Isolated from Array Tallies)',
            '',
            '> **Honest `R3` disposition (Guardrails #5, #13, #15)**: Byte-level audit of `GSE222340`, `GSE104405`, and `GSE110728` confirmed all three GEO archives hold per-CpG summary counts rather than single-read haplotypes. Claim **`R3`** (age slope of `H_joint = ΣH − TC` on single DNA molecules) is therefore recorded as **`not_estimable` (blocked)** across all local datasets, while `GSE158067` (563 single human `CD34+` HSPCs) directly tests single-cell `R1`/`R2` and `GSE222340`/`GSE104405`/`GSE110728` evaluate longitudinal and count-preserving sequencing ITOA.',
            '',
            '| Study | Kind | Dataset / Population | Assembly | Headline Finding | Report |',
            '|---|---|---|---|---|---|',
        ]
        for ss in seq_studies:
            rep_rel = f"../sequencing/{ss['id']}/SEQUENCING_REPORT.md"
            kind = ss.get('kind', '')
            if kind == 'single_cell_joint_r1':
                hl_list = ss.get('r1_headlines') or []
                mm = next(
                    (h for h in hl_list if h.get('design') == 'marginal_matched' and h.get('contrast') == 'ReprPC_plus_Biv_minus_1_TssA'),
                    None,
                )
                if mm is None:
                    mm = next((h for h in hl_list if h.get('design') == 'marginal_matched'), hl_list[0] if hl_list else None)
                hl = (
                    f"{ss.get('n_blocks_all', 0):,} consecutive 5-CpG blocks (`d={ss.get('target_depth_all')}`); "
                    f"`{mm['design']}` `{mm['contrast']}` `ΔH_joint={mm['H_joint_diff']:+.3f}`, `ΔTC={mm['TC_diff']:+.3f}` "
                    f"(`p={mm['TC_p_value']:.3g}`, **{mm['verdict']}**)"
                    if mm else f"{ss.get('n_blocks_all', 0):,} consecutive 5-CpG blocks"
                )
            elif kind == 'longitudinal_wgbs':
                s = ss.get('summary') or {}
                bc_ci = s.get('B_c_long_ci') or [np.nan, np.nan]
                hl = (
                    f"`n={s.get('n_donors')}` men (`10–18` yr), `{s.get('n_cpg', 0):,}` CpGs; "
                    f"`B_c_long={s.get('B_c_long', 0)*1e4:+.2f} [{bc_ci[0]*1e4:+.2f}, {bc_ci[1]*1e4:+.2f}]×10⁻⁴`, "
                    f"`D_corr={s.get('D_long_corr', 0)*1e4:+.2f}` (read noise `{s.get('read_var_delta_mean', 0)*1e4:.1f}`), "
                    f"`r(β_long, β_xsec)={s.get('site_slope_r_long_vs_xsec', 0):+.3f}`"
                )
            elif kind == 'count_group_errbs':
                a = ss.get('all_summary') or {}
                hl = (
                    f"`{ss.get('n_young')}Y vs {ss.get('n_old')}O`, `{ss.get('n_cpg', 0):,}` CpGs; "
                    f"`D_corr={a.get('D_corr', 0)*1e4:.2f}`, `B_c={a.get('B_c', 0)*1e4:.2f}`, `ΔN_c={a.get('delta_N_c', 0)*1e4:+.2f}` (10⁻⁴ β²)"
                )
            elif kind == 'count_continuous_padlock':
                ra = ss.get('replicate_audit_summary') or {}
                c4 = (ss.get('c4') or [{}])[0]
                cp = ss.get('cg_ca_coupling_summary') or {}
                c4_txt = f"`C4={c4['slope_per_decade']*1e3:+.2f}` (p={c4['p_value']:.3g})" if c4 else 'C4 n/a'
                cp_txt = f"; `CG–CA` slope `{cp['mean_coupling_slope']:+.4f}`" if cp.get('n_donors', 0) > 0 else ''
                hl = (
                    f"`n={ss.get('n_bio_donors')}` unique bio (`{ss.get('n_cpg', 0):,}` CGs); "
                    f"`{ra.get('n_pairs', 0)}` rep pairs (`r={ra.get('median_pearson_r', 0):.3f}`, {ra.get('median_ratio_emp_to_binom', 0):.2f}× binom); {c4_txt}{cp_txt}"
                )
            else:
                hl = ss.get('title', '')
            lines.append(
                f"| `{ss['id']}` | `{kind}` | `{ss['dataset']}:{ss['population']}` | `{ss['assembly']}` | {hl} | "
                f"[{ss['id']}/SEQUENCING_REPORT.md]({rep_rel}) |"
            )
        lines.append('')

    lines += [
        '### Blocked & Deferred Claim / Cohort Dispositions (Complete `TABLES.md` Inventory)',
        '',
        '| Item | Status | Disposition & Reason (ADR-0009, ADR-0010) |',
        '|---|---|---|',
        '| **`G5`** (Non-linearity at 75+) | **blocked** | Blocked across all 32 tier-A designs in `docs/replication_plan/TABLES.md` (insufficient 75+ donors / longitudinal resolution to separate curvature from linear age slopes; Guardrail #6). |',
        '| **`R3`** (Age slope of single-molecule `H_joint = ΣH − TC`) | **blocked** | Byte-level archive audits confirmed `GSE222340`, `GSE104405`, and `GSE110728` hold per-CpG summary counts rather than single-read `.pat`/BAM haplotypes. |',
        '| **`roadmap_e046_hg19`** (NK cells) | **deferred** | No open sorted human NK-cell aging cohort with donor ages is present on disk (`GSE201752` CD14+ monocytes from raw EPIC IDATs were completed via pure-Python `idat_tar` ingestion in `gse201752_cd14_replication`). |',
        '',
    ]

    # Section 5: Complete Verbatim Verdict Table
    if not ledger_df.empty:
        has_inf = 'inference_method' in ledger_df.columns
        lines += [
            '## 5. Complete Verbatim Verdict Table',
            '',
            '| Study | Standing | Tier | Population | Model | Claim | Metric | Unit | Estimate | 95% CI | MESA Bench | Inference | Verdict | Note |',
            '|---|---|---|---|---|---|---|---|---:|---|---:|---|---|---|',
        ]
        for r in ledger_df.itertuples(index=False):
            ci = f'[{r.ci_low}, {r.ci_high}]' if pd.notna(r.ci_low) else 'n/a'
            est = f'{r.estimate}' if pd.notna(r.estimate) else 'n/a'
            bench = f'{r.mesa_benchmark}' if pd.notna(r.mesa_benchmark) else 'directional'
            raw_inf = getattr(r, 'inference_method', '') if has_inf else ''
            inf_cell = str(raw_inf) if (raw_inf is not None and pd.notna(raw_inf) and str(raw_inf).strip()) else 'bootstrap (legacy)'
            lines.append(
                f"| `{r.study_id}` | `{r.standing}` | `{r.tier}` | `{r.population}` | `{r.model}` | "
                f"**{r.claim}** | `{r.metric}` | {r.unit} | {est} | {ci} | {bench} | `{inf_cell}` | **{r.verdict}** | {r.note} |"
            )
        lines.append('')

    return '\n'.join(lines) + '\n'


def synthesize_studies(
    study_ids: list[str] | None = None,
    *,
    paths: PathConfig | None = None,
    studies_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Aggregate completed declarative Study Config runs into a cross-study Replication Ledger."""
    cfg_paths = paths or load_paths()
    sdir = Path(studies_dir).resolve() if studies_dir else cfg_paths.resolve('results', 'studies')
    target_out = Path(out_dir).resolve() if out_dir else sdir

    study_dirs = discover_completed_studies(sdir, study_ids=study_ids)
    if not study_dirs:
        raise SynthesisError(f'No completed declarative studies found under {sdir}')

    md_path = target_out / 'REPLICATION_LEDGER.md'
    json_path = target_out / 'replication_ledger.json'
    csv_path = target_out / 'replication_ledger.csv'
    if not overwrite and any(p.exists() for p in (md_path, json_path, csv_path)):
        raise FileExistsError(f'Refusing to overwrite existing Replication Ledger in {target_out}; pass --overwrite')

    roots = [('', cfg_paths.repo_root), ('<results_root>', cfg_paths.results_root)]
    study_records: list[dict] = []
    frames: list[pd.DataFrame] = []

    for d in study_dirs:
        manifest = json.loads((d / 'study_manifest.json').read_text(encoding='utf-8'))
        if manifest.get('schema') != STUDY_SCHEMA_ID:
            raise SynthesisError(f'{d / "study_manifest.json"}: expected schema {STUDY_SCHEMA_ID!r}')
        standing = manifest.get('standing')
        if standing not in STANDINGS:
            raise SynthesisError(f'{d / "study_manifest.json"}: invalid standing {standing!r}')

        rep = pd.read_csv(d / 'replication_summary.csv')
        if not rep.empty:
            if 'tier' not in rep.columns:
                rep.insert(0, 'tier', 'tier1')
            rep.insert(0, 'executed_at', manifest.get('executed_at', ''))
            rep.insert(0, 'dataset', manifest.get('dataset', ''))
            rep.insert(0, 'study_id', manifest['id'])
            # Ensure standing column comes from verified study_manifest.json
            rep['standing'] = standing
            frames.append(rep)

        pops = list(manifest.get('populations') or [])
        has_tier2 = any(
            bool((manifest.get('population_runs') or {}).get(p, {}).get('tier2'))
            for p in pops
        )
        study_records.append({
            'id': manifest['id'],
            'title': manifest.get('title', ''),
            'standing': standing,
            'standing_notes': manifest.get('standing_notes', ''),
            'dataset': manifest.get('dataset', ''),
            'populations': pops,
            'executed_at': manifest.get('executed_at', ''),
            'has_tier2': has_tier2,
            'inference_methods_by_population': _summarize_population_inference_methods(rep, pops),
            'report': portable_path(d / 'STUDY_REPORT.md', roots),
            'output': portable_path(d, roots),
            'probe_mask_sensitivity': _summarize_mask_sensitivity(d, pops),
            'd4_probe_chemistry': _summarize_d4_chemistry(d, pops),
            'paired_contrast': _summarize_paired(d, manifest.get('paired_contrast')),
        })

    # Order prespecified_replication studies first, then exploratory, sorted by id within each standing
    study_records.sort(key=lambda s: (s['standing'] != 'prespecified_replication', s['id']))

    # Discover completed Paired Cross-Lineage Studies (results/paired/<id>/paired_manifest.json)
    paired_dir = sdir.parent / 'paired'
    paired_records: list[dict] = []
    for pd_dir in discover_completed_paired_studies(paired_dir):
        pm = json.loads((pd_dir / 'paired_manifest.json').read_text(encoding='utf-8'))
        paired_records.append({
            'id': pm['id'],
            'title': pm.get('title', ''),
            'standing': pm.get('standing', 'exploratory'),
            'dataset_a': pm['dataset_a'],
            'population_a': pm['population_a'],
            'dataset_b': pm['dataset_b'],
            'population_b': pm['population_b'],
            'n_paired_donors': int(pm.get('n_paired_donors', 0)),
            'n_ref_pairs': int(pm.get('n_ref_pairs', 0)),
            'n_eval_pairs': int(pm.get('n_eval_pairs', 0)),
            'n_shared_probes': int(pm.get('n_shared_probes', 0)),
            'report': portable_path(pd_dir / 'PAIRED_REPORT.md', roots),
            'c3b_summary': pm.get('c3b_summary') or [],
            'i1_summary': pm.get('i1_summary') or [],
            'c8_summary': pm.get('c8_summary') or [],
            'i5_summary': pm.get('i5_summary') or [],
        })
    paired_records.sort(key=lambda x: (x['standing'] != 'prespecified_replication', x['id']))

    # Discover optional Claim XC cross-cohort matched-slope concordance manifest
    xc_manifest_path = sdir.parent / 'xc' / 'xc_manifest.json'
    xc_record: dict | None = None
    if xc_manifest_path.is_file():
        xm = json.loads(xc_manifest_path.read_text(encoding='utf-8'))
        xc_record = {
            'executed_at': xm.get('executed_at', ''),
            'report': portable_path(xc_manifest_path.parent / 'XC_REPORT.md', roots),
            'mesa': xm.get('mesa') or {},
            'n_evaluated': len(xm.get('evaluated') or []),
            'n_skipped': len(xm.get('skipped') or []),
            'summary': xm.get('summary') or [],
        }

    # Discover completed Developmental Remodeling Studies (V1; strictly isolated from adult-aging tallies)
    dev_dir = sdir.parent / 'developmental'
    dev_records: list[dict] = []
    for dd in discover_completed_developmental_studies(dev_dir):
        dm = json.loads((dd / 'developmental_manifest.json').read_text(encoding='utf-8'))
        dev_records.append({
            'id': dm['id'],
            'title': dm.get('title', ''),
            'standing': dm.get('standing', 'prespecified_replication'),
            'dataset': dm['dataset'],
            'population': dm['population'],
            'n_donors': int(dm.get('n_donors', 0)),
            'n_probes': int(dm.get('n_probes', 0)),
            'stage_order': dm.get('stage_order') or [],
            'stage_labels': dm.get('stage_labels') or {},
            'developmental_stages': dm.get('developmental_stages') or [],
            'report': portable_path(dd / 'DEVELOPMENTAL_REPORT.md', roots),
            'output': portable_path(dd, roots),
            'reversal_summary': dm.get('reversal_summary') or {},
            'v1_verdict': dm.get('v1_verdict') or {},
        })
    dev_records.sort(key=lambda x: (x['standing'] != 'prespecified_replication', x['id']))

    # Discover completed Wave 4 Sequencing / Single-Cell Studies (isolated from array-based adult-aging tallies)
    seq_dir = sdir.parent / 'sequencing'
    seq_records: list[dict] = []
    for sd in discover_completed_sequencing_studies(seq_dir):
        sm = json.loads((sd / 'sequencing_manifest.json').read_text(encoding='utf-8'))
        sm['report'] = portable_path(sd / 'SEQUENCING_REPORT.md', roots)
        sm['output'] = portable_path(sd, roots)
        seq_records.append(sm)
    seq_records.sort(key=lambda x: x['id'])

    if frames:
        ledger_df = pd.concat(frames, ignore_index=True)
        # Keep deterministic standing ordering
        ledger_df['_rank'] = ledger_df['standing'].map({'prespecified_replication': 0, 'exploratory': 1}).fillna(2)
        ledger_df = ledger_df.sort_values(['_rank', 'study_id', 'tier', 'population'], kind='stable').drop(columns=['_rank']).reset_index(drop=True)
    else:
        ledger_df = pd.DataFrame(columns=[
            'study_id', 'dataset', 'executed_at', 'tier', 'population', 'standing', 'model',
            'claim', 'estimand', 'metric', 'unit', 'estimate', 'ci_low', 'ci_high',
            'mesa_benchmark', 'verdict', 'note',
        ])

    tallies = {
        'prespecified_replication': _tally_by_standing(ledger_df, 'prespecified_replication'),
        'exploratory': _tally_by_standing(ledger_df, 'exploratory'),
    }
    verdict_totals = {
        st: {v: int(((ledger_df['standing'] == st) & (ledger_df['verdict'] == v)).sum()) for v in VERDICT_ORDER}
        for st in ('prespecified_replication', 'exploratory')
    }
    amendment_comparisons = _build_amendment_comparisons(ledger_df)
    scaling_sensitivity_changes = _build_scaling_sensitivity_changes(ledger_df)
    inference_method_changes = _build_inference_method_changes(ledger_df)

    ledger = {
        'schema': LEDGER_SCHEMA_ID,
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'studies': study_records,
        'paired_studies': paired_records,
        'developmental_studies': dev_records,
        'sequencing_studies': seq_records,
        'xc_concordance': xc_record,
        'verdict_totals': verdict_totals,
        'tallies': tallies,
        'amendment_comparisons': amendment_comparisons,
        'scaling_sensitivity_changes': scaling_sensitivity_changes,
        'inference_method_changes': inference_method_changes,
        'outputs': {
            'markdown': portable_path(md_path, roots),
            'json': portable_path(json_path, roots),
            'csv': portable_path(csv_path, roots),
        },
    }

    target_out.mkdir(parents=True, exist_ok=True)
    ledger_df.to_csv(csv_path, index=False)
    write_json_strict(json_path, ledger)
    md_path.write_text(_render_ledger_md(ledger, ledger_df), encoding='utf-8')
    return ledger
