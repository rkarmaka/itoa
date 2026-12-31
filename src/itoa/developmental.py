"""Declarative Developmental Remodeling Study runner (Claim V1; schema ``itoa-developmental-study/1``).

Evaluates exact ITOA quadratic and KL/MI decompositions across ordered developmental stages,
reference-direction reversal (earliest vs. mature reference anchor, including held-out
reference-split MSE), and optional embedded same-cohort adult-aging contrasts.

I/O and orchestration only; all mathematics live in ``itoa.statistics.developmental_v1``.
Strictly isolated from adult-aging replication tallies by design.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .paths import ConfigError, PathConfig, load_paths
from .provenance import manifest_environment, portable_path, write_json_strict
from .recipes import RecipeError, load_from_recipe, load_recipe, manifest_for_dataset, validate_recipe
from .references import load_reference_catalog
from .registry import RegistryError, load_yaml_unique
from .statistics.developmental_v1 import (
    MESA_ADULT_AGING_D_BENCHMARK,
    evaluate_v1_verdict,
    reference_reversal_analysis,
    stage_decomposition_bootstrap,
)
from .studies import STANDINGS

SCHEMA_ID = 'itoa-developmental-study/1'
DEV_REL = Path('config/developmental')
STAGE_SOURCES = {'numeric_bins', 'categorical'}

ALLOWED_TOP_KEYS = {
    'schema', 'id', 'title', 'standing', 'standing_notes',
    'dataset', 'population', 'output',
    'stage_source', 'stage_bins', 'stage_order', 'stage_labels',
    'developmental_stages', 'forward_ref', 'reversed_ref',
    'adult_contrast', 'v1_thresholds',
    'n_boot', 'seed', 'epsilon', 'notes',
}


class DevelopmentalStudyError(ConfigError):
    """Invalid or unrunnable Developmental Remodeling Study Config."""


def developmental_study_path(study_or_path: str | Path, *, paths: PathConfig | None = None) -> Path:
    p = Path(study_or_path)
    if p.suffix in ('.yaml', '.yml') or p.exists():
        return p
    paths = paths or load_paths()
    return paths.repo_root / DEV_REL / f'{study_or_path}.yaml'


def discover_developmental_studies(*, paths: PathConfig | None = None) -> list[Path]:
    paths = paths or load_paths()
    root = paths.repo_root / DEV_REL
    return sorted(root.glob('*.yaml')) if root.is_dir() else []


def load_developmental_study_config(study_or_path: str | Path, *, paths: PathConfig | None = None) -> tuple[dict, Path]:
    paths = paths or load_paths()
    p = developmental_study_path(study_or_path, paths=paths)
    if not p.is_file():
        raise DevelopmentalStudyError(f'Developmental Study Config not found: {p}')
    try:
        cfg = load_yaml_unique(p)
    except RegistryError as exc:
        raise DevelopmentalStudyError(str(exc)) from exc
    if not isinstance(cfg, dict):
        raise DevelopmentalStudyError(f'{p}: must be a YAML mapping')
    return cfg, p


def validate_developmental_study_config(cfg: dict, *, paths: PathConfig | None = None) -> list[str]:
    paths = paths or load_paths()
    errs: list[str] = []
    if cfg.get('schema') != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}, got {cfg.get("schema")!r}')
    unknown = sorted(set(cfg) - ALLOWED_TOP_KEYS)
    if unknown:
        errs.append(f'unknown top-level keys: {unknown}')
    for req in ('id', 'title', 'standing', 'standing_notes', 'dataset', 'population', 'stage_source'):
        if not cfg.get(req):
            errs.append(f'{req} is required')
    if cfg.get('standing') and cfg['standing'] not in STANDINGS:
        errs.append(f'standing must be one of {sorted(STANDINGS)}')

    src = cfg.get('stage_source')
    if src not in STAGE_SOURCES:
        errs.append(f'stage_source must be one of {sorted(STAGE_SOURCES)}')

    stage_names: list[str] = []
    if src == 'numeric_bins':
        bins = cfg.get('stage_bins')
        if not isinstance(bins, list) or len(bins) < 3:
            errs.append('stage_bins must list >= 3 ordered bins for stage_source=numeric_bins')
        else:
            for i, b in enumerate(bins):
                if not isinstance(b, dict) or not {'name', 'min_inclusive', 'max_exclusive'} <= set(b):
                    errs.append(f'stage_bins[{i}] requires name, min_inclusive, max_exclusive')
                else:
                    if float(b['max_exclusive']) <= float(b['min_inclusive']):
                        errs.append(f'stage_bins[{i}] ({b["name"]}): max_exclusive must exceed min_inclusive')
                    stage_names.append(str(b['name']))
    elif src == 'categorical':
        order = cfg.get('stage_order')
        if not isinstance(order, list) or len(order) < 2:
            errs.append('stage_order must list >= 2 ordered stages for stage_source=categorical')
        else:
            stage_names = [str(s) for s in order]

    dev_stages = [str(s) for s in (cfg.get('developmental_stages') or stage_names)]
    if stage_names:
        missing_dev = [s for s in dev_stages if s not in stage_names]
        if missing_dev:
            errs.append(f'developmental_stages not found in stage list: {missing_dev}')
        min_dev = 2 if src == 'categorical' else 3
        if len(dev_stages) < min_dev:
            errs.append(f'developmental_stages must contain >= {min_dev} ordered stages')
        fwd = cfg.get('forward_ref') or (dev_stages[0] if dev_stages else None)
        rev = cfg.get('reversed_ref') or (dev_stages[-1] if dev_stages else None)
        if fwd and fwd not in dev_stages:
            errs.append(f'forward_ref {fwd!r} not in developmental_stages')
        if rev and rev not in dev_stages:
            errs.append(f'reversed_ref {rev!r} not in developmental_stages')
        if fwd and rev and fwd == rev:
            errs.append('forward_ref and reversed_ref must be distinct')

        ac = cfg.get('adult_contrast')
        if ac is not None:
            if not isinstance(ac, dict) or not {'reference_stage', 'target_stage'} <= set(ac):
                errs.append('adult_contrast must specify reference_stage and target_stage')
            else:
                for k in ('reference_stage', 'target_stage'):
                    if str(ac[k]) not in stage_names:
                        errs.append(f'adult_contrast.{k} {ac[k]!r} not in stage list')

    ds = cfg.get('dataset')
    pop = cfg.get('population')
    if ds:
        try:
            catalog = load_reference_catalog(paths=paths)
            rec, _ = load_recipe(ds, paths=paths)
            man = manifest_for_dataset(ds, paths=paths)
            rec_errs = validate_recipe(rec, manifest=man, catalog=catalog)
            if rec_errs:
                errs.extend(f'recipe {ds}: {e}' for e in rec_errs)
            if rec.get('review', {}).get('status') != 'verified':
                errs.append(f'recipe {ds} must be verified')
            if pop and pop not in (rec.get('populations') or {}):
                errs.append(f'population {pop!r} not in recipe {ds}')
        except RecipeError as exc:
            errs.append(str(exc))

    return errs


def _assign_stage_indices(
    samples: pd.DataFrame,
    cfg: dict,
) -> tuple[list[str], dict[str, str], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Map donors deterministically to ordered stages, sorting donors within each stage for balanced splits."""
    src = cfg['stage_source']
    stage_indices: dict[str, np.ndarray] = {}
    stage_labels: dict[str, str] = {}
    stage_meta: list[dict[str, Any]] = []

    if src == 'numeric_bins':
        times = pd.to_numeric(samples['time'], errors='raise').to_numpy(dtype=np.float64)
        sample_ids = samples.index.astype(str).to_numpy()
        assigned = np.zeros(len(samples), dtype=bool)
        stage_order: list[str] = []
        for b in cfg['stage_bins']:
            name = str(b['name'])
            label = str(b.get('label', name))
            lo = float(b['min_inclusive'])
            hi = float(b['max_exclusive'])
            mask = (times >= lo) & (times < hi)
            if np.any(assigned & mask):
                raise DevelopmentalStudyError(f'Overlapping numeric bin for stage {name!r}')
            assigned |= mask
            idx = np.flatnonzero(mask)
            # Deterministic sort by (time, sample_id) so alternating even/odd reference split is age-balanced
            order = sorted(idx.tolist(), key=lambda i: (float(times[i]), str(sample_ids[i])))
            idx_sorted = np.asarray(order, dtype=np.int64)
            stage_order.append(name)
            stage_labels[name] = label
            stage_indices[name] = idx_sorted
            stage_meta.append({
                'stage': name,
                'label': label,
                'n_donors': int(idx_sorted.size),
                'time_min': float(times[idx_sorted].min()) if idx_sorted.size else None,
                'time_max': float(times[idx_sorted].max()) if idx_sorted.size else None,
                'time_median': float(np.median(times[idx_sorted])) if idx_sorted.size else None,
            })
        n_unassigned = int((~assigned).sum())
        if n_unassigned > 0:
            raise DevelopmentalStudyError(f'{n_unassigned} donor(s) fell outside configured stage_bins')
    else:
        raw_t = samples['time'].astype(str).str.strip().to_numpy()
        sample_ids = samples.index.astype(str).to_numpy()
        stage_order = [str(s) for s in cfg['stage_order']]
        label_map = {str(k): str(v) for k, v in (cfg.get('stage_labels') or {}).items()}
        assigned = np.zeros(len(samples), dtype=bool)
        for name in stage_order:
            mask = (raw_t == name)
            assigned |= mask
            idx = np.flatnonzero(mask)
            order = sorted(idx.tolist(), key=lambda i: str(sample_ids[i]))
            idx_sorted = np.asarray(order, dtype=np.int64)
            stage_labels[name] = label_map.get(name, name)
            stage_indices[name] = idx_sorted
            stage_meta.append({
                'stage': name,
                'label': stage_labels[name],
                'n_donors': int(idx_sorted.size),
                'time_min': None,
                'time_max': None,
                'time_median': None,
            })
        n_unassigned = int((~assigned).sum())
        if n_unassigned > 0:
            unmatched = sorted(set(raw_t[~assigned].tolist()))
            raise DevelopmentalStudyError(f'{n_unassigned} donor(s) had stage(s) outside stage_order: {unmatched}')

    return stage_order, stage_labels, stage_indices, stage_meta


def _render_developmental_report(
    manifest: dict,
    stage_df: pd.DataFrame,
    reversal_df: pd.DataFrame,
    adult_df: pd.DataFrame | None,
) -> str:
    v1 = manifest['v1_verdict']
    ep = v1['endpoint_metrics']
    rev = manifest['reversal_summary']
    labels = manifest['stage_labels']

    lines = [
        f"# Developmental Remodeling Benchmark Report (`V1`): {manifest['id']}",
        '',
        f"- **Title**: {manifest['title']}",
        f"- **Study Standing**: `{manifest['standing']}` — {manifest['standing_notes']}",
        f"- **Dataset / Population**: `{manifest['dataset']}:{manifest['population']}` ({manifest['n_donors']} Biological Replicates, {manifest['n_probes']:,} autosomal CpGs)",
        f"- **Developmental Transition**: `{labels.get(v1['ref_stage'], v1['ref_stage'])}` → `{labels.get(v1['endpoint_stage'], v1['endpoint_stage'])}`",
        f"- **Claim `V1` Status**: **`{v1['status']}`** (large_departure=`{v1['criteria']['large_departure']}`, systematic_dominance=`{v1['criteria']['systematic_dominance']}`, reference_reversal=`{v1['criteria']['reference_reversal']}`)",
        f"- **Exact Identity Residuals**: `max |D - (B + N)| = {manifest['identity_residuals']['max_quadratic_residual']:.3e}`, `max |E KL - (KL_mu + I)| = {manifest['identity_residuals']['max_kl_residual']:.3e}`",
        f"- **Executed at**: `{manifest['executed_at']}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation) #1, #2, #8, #11, #15)**: Developmental methylation remodeling is normal biological differentiation and maturation—**never molecular damage or deterioration**. This benchmark is isolated from adult-aging replication tallies and tests Claim `V1`: large, predominantly systematic reference-relative departures whose trajectory reverses under reference-endpoint reversal occur during normal human development.',
        '',
        '## 1. Stage-Wise Decomposition (`All` CpGs, Forward Reference)',
        '',
        f"Reference anchor: `{labels.get(v1['ref_stage'], v1['ref_stage'])}` (anchor row reports exact out-of-sample leave-one-out `D_loo`).",
        '',
        '| Stage | n | `D` (95% CI) | `B_c` (95% CI) | `s²` | `B_c/(B_c+s²)` (95% CI) | `E[KL]` (bits) | `KL(μ‖q)/E[KL]` (95% CI) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    sub_all = stage_df[stage_df['region'] == 'All'].sort_values('stage_rank')
    for r in sub_all.itertuples(index=False):
        lbl = labels.get(r.stage, r.stage)
        tag = ' *(ref; LOO)*' if r.is_reference else ''
        lines.append(
            f"| {lbl}{tag} | {int(r.n_stage)} | "
            f"{float(r.D):.5f} [{float(r.D_ci_low):.5f}, {float(r.D_ci_high):.5f}] | "
            f"{float(r.Bc):.5f} [{float(r.Bc_ci_low):.5f}, {float(r.Bc_ci_high):.5f}] | "
            f"{float(r.s2):.5f} | "
            f"{100.0 * float(r.systematic_share_bc):.1f}% [{100.0 * float(r.systematic_share_bc_ci_low):.1f}%, {100.0 * float(r.systematic_share_bc_ci_high):.1f}%] | "
            f"{float(r.KL_obs):.5f} | "
            f"{100.0 * float(r.systematic_share_kl):.1f}% [{100.0 * float(r.systematic_share_kl_ci_low):.1f}%, {100.0 * float(r.systematic_share_kl_ci_high):.1f}%] |"
        )

    rev_is_testable = (
        bool(rev.get('testable', rev.get('n_developmental_stages', 3) >= 3))
        and rev.get('status') != 'not_testable'
        and rev.get('spearman_rho_D') is not None
        and np.isfinite(float(rev['spearman_rho_D']))
    )
    if rev_is_testable:
        rev_lines = [
            f"- **Spearman `ρ(D_forward, D_reversed)` across developmental stages**: **`{float(rev['spearman_rho_D']):+.3f}`** (reference-split MSE: **`{float(rev['spearman_rho_D_refsplit']):+.3f}`**; `E[KL]`: **`{float(rev['spearman_rho_KL']):+.3f}`**)",
            f"- **Monotonicity vs. developmental stage rank**: forward `ρ = {float(rev['spearman_rank_forward_D']):+.3f}` (strictly increasing: `{rev['forward_monotone_increasing_D']}`), reversed `ρ = {float(rev['spearman_rank_reversed_D']):+.3f}` (strictly decreasing: `{rev['reversed_monotone_decreasing_D']}`)",
        ]
    else:
        reason = rev.get('not_testable_reason') or 'fewer than 3 ordered developmental stages'
        rev_lines = [
            f"- **Reference-direction reversal**: **`not_testable`** ({reason})",
        ]

    lines += [
        '',
        '## 2. Reference-Direction Reversal Test (`V1`)',
        '',
        f"- **Forward anchor**: `{labels.get(rev['forward_ref'], rev['forward_ref'])}` → **Reversed anchor**: `{labels.get(rev['reversed_ref'], rev['reversed_ref'])}`",
        *rev_lines,
        f"- **Endpoint departure vs. MESA adult old-band total `D` (`{v1['thresholds']['adult_benchmark_D_mesa'] * 1e4:.2f}e-4`)**: **{ep['fold_D_vs_mesa_adult']:.2f}×** (`D = {ep['D']:.5f}`, 95% CI `[{ep['D_ci_low']:.5f}, {ep['D_ci_high']:.5f}]`; vs. MESA `ΔD = {v1['thresholds']['adult_benchmark_delta_D_mesa'] * 1e4:.2f}e-4`: `{ep['fold_D_vs_mesa_adult_delta_D']:.2f}×`)",
        '',
        '| Stage | `D` (Forward Ref) | `D_refsplit` (Forward) | `D` (Reversed Ref) | `D_refsplit` (Reversed) | `E[KL]` (Fwd) | `E[KL]` (Rev) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    fwd_tbl = reversal_df[reversal_df['direction'] == 'forward'].set_index('stage')
    rev_tbl = reversal_df[reversal_df['direction'] == 'reversed'].set_index('stage')
    for st in manifest['stage_order']:
        fr, rr = fwd_tbl.loc[st], rev_tbl.loc[st]
        lbl = labels.get(st, st)
        lines.append(
            f"| {lbl} | {float(fr['D']):.5f} | {float(fr['D_refsplit']):.5f} | "
            f"{float(rr['D']):.5f} | {float(rr['D_refsplit']):.5f} | "
            f"{float(fr['KL_obs']):.5f} | {float(rr['KL_obs']):.5f} |"
        )

    lines += [
        '',
        f"## 3. Chromatin Compartment Breakdown at Endpoint (`{labels.get(v1['endpoint_stage'], v1['endpoint_stage'])}` vs. `{labels.get(v1['ref_stage'], v1['ref_stage'])}`)",
        '',
        '| Compartment | CpGs | `D` | `B_c` | `s²` | `B_c/(B_c+s²)` | `E[KL]` (bits) | `KL(μ‖q)/E[KL]` |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    ep_comp = stage_df[stage_df['stage'] == v1['endpoint_stage']].copy()
    for r in ep_comp.itertuples(index=False):
        lines.append(
            f"| `{r.region}` | {int(r.n_probes):,} | {float(r.D):.5f} | {float(r.Bc):.5f} | {float(r.s2):.5f} | "
            f"{100.0 * float(r.systematic_share_bc):.1f}% | {float(r.KL_obs):.5f} | {100.0 * float(r.systematic_share_kl):.1f}% |"
        )

    if 'embedded_adult_contrast' in v1 and adult_df is not None:
        ac = v1['embedded_adult_contrast']
        lines += [
            '',
            f"## 4. Embedded Same-Cohort Adult-Aging Contrast (`{labels.get(ac['ref_stage'], ac['ref_stage'])}` → `{labels.get(ac['target_stage'], ac['target_stage'])}`)",
            '',
            'Same dataset, sorted cell type, platform, and laboratory batch as the developmental trajectory above:',
            '',
            f"- **Adult-aging departure `D`**: `{ac['D']:.5f}` (95% CI `[{ac['D_ci_low']:.5f}, {ac['D_ci_high']:.5f}]`) — developmental remodeling `D` is **{ac['dev_to_adult_D_ratio']:.1f}×** larger",
            f"- **Adult-aging systematic share `B_c/(B_c+s²)`**: `{100.0 * ac['systematic_share_bc']:.1f}%` (95% CI `[{100.0 * ac['systematic_share_bc_ci_low']:.1f}%, {100.0 * ac['systematic_share_bc_ci_high']:.1f}%]`) vs. developmental **{100.0 * ep['systematic_share_bc']:.1f}%**",
            f"- **Adult-aging KL systematic share `KL(μ‖q)/E[KL]`**: `{100.0 * ac['systematic_share_kl']:.1f}%` vs. developmental **{100.0 * ep['systematic_share_kl']:.1f}%**",
            '',
            '| Compartment | CpGs | Adult `D` | Adult `B_c` | Adult `s²` | Adult `B_c/(B_c+s²)` | Adult `E[KL]` | Adult `KL(μ‖q)/E[KL]` |',
            '|---|---:|---:|---:|---:|---:|---:|---:|',
        ]
        ac_tgt = adult_df[adult_df['stage'] == ac['target_stage']]
        for r in ac_tgt.itertuples(index=False):
            lines.append(
                f"| `{r.region}` | {int(r.n_probes):,} | {float(r.D):.5f} | {float(r.Bc):.5f} | {float(r.s2):.5f} | "
                f"{100.0 * float(r.systematic_share_bc):.1f}% | {float(r.KL_obs):.5f} | {100.0 * float(r.systematic_share_kl):.1f}% |"
            )

    lines.append('')
    return '\n'.join(lines)


def run_developmental_study(
    study_or_path: str | Path,
    *,
    paths: PathConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute a declarative Developmental Remodeling Study (Claim V1) and export portable outputs."""
    paths = paths or load_paths()
    cfg, cfg_path = load_developmental_study_config(study_or_path, paths=paths)
    errs = validate_developmental_study_config(cfg, paths=paths)
    if errs:
        raise DevelopmentalStudyError(f'{cfg_path}: invalid developmental study config: ' + '; '.join(errs))

    out_rel = str(cfg.get('output') or f'developmental/{cfg["id"]}')
    if out_rel.startswith('results/'):
        out_rel = out_rel[len('results/'):]
    out_dir = paths.resolve('results', out_rel)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise DevelopmentalStudyError(f'Output directory {out_dir} exists; pass overwrite=True to replace')
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_from_recipe(cfg['dataset'], population=cfg['population'], paths=paths)
    stage_order, stage_labels, stage_indices, stage_meta = _assign_stage_indices(ds.samples, cfg)
    dev_stages = [str(s) for s in (cfg.get('developmental_stages') or stage_order)]
    fwd_ref = str(cfg.get('forward_ref') or dev_stages[0])
    rev_ref = str(cfg.get('reversed_ref') or dev_stages[-1])

    n_boot = int(cfg.get('n_boot', 500))
    seed = int(cfg.get('seed', 42))
    epsilon = float(cfg.get('epsilon', 1e-6))

    # Build Chromatin Compartment probe groups
    n_probes = ds.beta.shape[1]
    groups: dict[str, np.ndarray] = {'All': np.arange(n_probes, dtype=np.int64)}
    if 'region' in ds.features.columns:
        regions_arr = ds.features['region'].astype(str).to_numpy()
        for reg in sorted(set(regions_arr.tolist())):
            groups[reg] = np.flatnonzero(regions_arr == reg)

    stage_df, stage_diag = stage_decomposition_bootstrap(
        ds.beta, stage_indices, stage_order, fwd_ref, groups,
        epsilon=epsilon, n_boot=n_boot, seed=seed,
    )
    rev_res = reference_reversal_analysis(
        ds.beta, stage_indices, dev_stages,
        forward_ref=fwd_ref, reversed_ref=rev_ref, all_stage_order=stage_order,
        epsilon=epsilon, n_boot=n_boot, seed=seed + 17,
    )
    reversal_df = rev_res['table']
    reversal_summary = rev_res['summary']

    max_q_res = max(stage_diag['max_quadratic_residual'], reversal_summary['max_quadratic_residual'])
    max_k_res = max(stage_diag['max_kl_residual'], reversal_summary['max_kl_residual'])
    if max_q_res >= 1e-10 or max_k_res >= 1e-10:
        raise DevelopmentalStudyError(
            f'Exact decomposition identity violation: quad={max_q_res:.3e}, kl={max_k_res:.3e}'
        )

    adult_df: pd.DataFrame | None = None
    adult_row: dict[str, Any] | None = None
    ac_cfg = cfg.get('adult_contrast')
    if ac_cfg is not None:
        ac_ref = str(ac_cfg['reference_stage'])
        ac_tgt = str(ac_cfg['target_stage'])
        adult_df, ac_diag = stage_decomposition_bootstrap(
            ds.beta,
            {ac_ref: stage_indices[ac_ref], ac_tgt: stage_indices[ac_tgt]},
            [ac_ref, ac_tgt],
            ac_ref,
            groups,
            epsilon=epsilon,
            n_boot=n_boot,
            seed=seed + 2027,
        )
        max_q_res = max(max_q_res, ac_diag['max_quadratic_residual'])
        max_k_res = max(max_k_res, ac_diag['max_kl_residual'])
        if max_q_res >= 1e-10 or max_k_res >= 1e-10:
            raise DevelopmentalStudyError(
                f'Adult contrast exact identity violation: quad={max_q_res:.3e}, kl={max_k_res:.3e}'
            )
        adult_row = adult_df[(adult_df['region'] == 'All') & (adult_df['stage'] == ac_tgt)].iloc[0].to_dict()

    thresh = cfg.get('v1_thresholds') or {}
    v1_verdict = evaluate_v1_verdict(
        stage_df,
        reversal_summary,
        endpoint_stage=rev_ref,
        adult_benchmark_D=float(thresh.get('adult_benchmark_D', MESA_ADULT_AGING_D_BENCHMARK)),
        min_fold_over_adult=float(thresh.get('min_fold_over_adult', 5.0)),
        min_systematic_share=float(thresh.get('min_systematic_share', 0.50)),
        adult_contrast_row=adult_row,
    )

    stage_df.to_csv(out_dir / 'stage_decomposition.csv', index=False)
    reversal_df.to_csv(out_dir / 'reference_reversal.csv', index=False)
    if adult_df is not None:
        adult_df.to_csv(out_dir / 'adult_contrast.csv', index=False)

    manifest: dict[str, Any] = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'standing': cfg['standing'],
        'standing_notes': cfg['standing_notes'],
        'benchmark_role': 'developmental_counterexample_v1',
        'isolated_from_adult_aging_tallies': True,
        'config_path': portable_path(cfg_path, [('', paths.repo_root)]),
        'output': portable_path(out_dir, [('', paths.repo_root), ('<results_root>', paths.results_root)]),
        'dataset': cfg['dataset'],
        'population': cfg['population'],
        'chromatin': ds.provenance['quality_control']['annotations']['chromatin'],
        'chromatin_match': ds.provenance['quality_control']['annotations']['chromatin_match'],
        'n_donors': int(ds.beta.shape[0]),
        'n_probes': int(ds.beta.shape[1]),
        'stage_source': cfg['stage_source'],
        'stage_order': stage_order,
        'stage_labels': stage_labels,
        'developmental_stages': dev_stages,
        'stages': stage_meta,
        'n_boot': n_boot,
        'seed': seed,
        'epsilon': epsilon,
        'identity_residuals': {
            'max_quadratic_residual': max_q_res,
            'max_kl_residual': max_k_res,
        },
        'reversal_summary': reversal_summary,
        'v1_verdict': v1_verdict,
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'environment': manifest_environment({}),
        'notes': cfg.get('notes', ''),
    }

    report_md = _render_developmental_report(manifest, stage_df, reversal_df, adult_df)
    (out_dir / 'DEVELOPMENTAL_REPORT.md').write_text(report_md, encoding='utf-8')
    write_json_strict(out_dir / 'developmental_manifest.json', manifest)
    return manifest
