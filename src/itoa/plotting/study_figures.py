"""Layer 1 per-dataset / per-study standard figures (table-driven; zero recomputation).

Generates uniform, dataset-specific diagnostic and analytical figures inside each
completed study's own ``figures/`` directory:

- Adult declarative studies (``results/studies/<id>/figures/``):
  1. ``<prefix>fig1_donor_and_compartments``: donor-level D vs. age, cohort D = B_c + s^2
     decomposition, and covariate-adjusted compartment slopes (distortion & entropy/KL).
  2. ``<prefix>fig2_direction_and_q_profile``: 20-bin baseline-q direction profile (D1/D2)
     and q-stratified departure L_D (dB) / Delta H_within (G4).
  3. ``<prefix>fig3_functional_categories``: 1:k matched-control category contrasts
     (Delta Bc, Delta s^2), low-q Polycomb hypermethylation (C4), and S1 crossovers.
  4. ``<prefix>fig4_sensitivity_and_qc``: model-specification sensitivity across all saved
     models, Zhou Probe Mask sensitivity across compartments, and D4 ratio diagnostic.
- Paired cross-lineage studies (``results/paired/<id>/figures/``):
  - ``paired_fig1_cross_lineage_summary``: C3b, I1, C8, and I5 purity / C3b balance.
- Developmental remodeling studies (``results/developmental/<id>/figures/``):
  - ``dev_fig1_stage_trajectory_and_reversal``: forward/reversed D & ref-split MSE,
    stage Bc/s^2 shares, endpoint compartment profile, and embedded adult contrast or KL.
- Wave 4 sequencing studies (``results/sequencing/<id>/figures/``):
  - ``seq_fig1_*`` tailored to each sequencing kind (scRRBS R1/R2, longitudinal sperm WGBS,
    HSC ERRBS, NeuN+ padlock sequencing + replicate audit + CG-CA coupling).

Every figure writes PNG (300 DPI), vector SVG, an attached ``<stem>_legend.md`` picked up
automatically by ``itoa site``, and ``FIGURE_PROVENANCE.json`` via ``write_json_strict``.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..paths import PathConfig, load_paths
from ..provenance import portable_path, write_json_strict

GUARDRAIL_FOOTER = (
    'Interpretation notes: Reference mismatch != damage; between-individual s^2 != cell-to-cell noise; '
    'cross-sectional slope != transition rate.'
)
DEV_GUARDRAIL_FOOTER = (
    'Interpretation notes: Developmental remodeling is normal biological maturation, NOT deterioration; '
    'isolated from adult-aging tallies.'
)
SEQ_GUARDRAIL_FOOTER = (
    'Interpretation notes: Exact binomial read-noise subtraction where applicable; '
    'R3 is blocked (no aged single-molecule haplotypes on disk).'
)

REGION_ORDER = ['All', 'PRC2_Strong', 'Bivalent', 'Het_Quies', 'Other', 'Transcribed', 'Active_TSS']
REGION_COLORS = {
    'All': '#222222',
    'PRC2_Strong': '#b2182b',
    'Bivalent': '#d95f02',
    'Het_Quies': '#7570b3',
    'Other': '#8c510a',
    'Transcribed': '#1b7837',
    'Active_TSS': '#2166ac',
}
FAMILY_COLORS = {
    'clock': '#2166ac',
    'polycomb': '#b2182b',
    'identity': '#762a83',
    'regulatory_active': '#1b7837',
    'regulatory_het': '#8c510a',
}


def _apply_style() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 8.5,
        'axes.titlesize': 9.5,
        'axes.labelsize': 8.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.2,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 150,
        'savefig.dpi': 300,
    })


def _save_fig_with_legend(
    fig: plt.Figure,
    out_stem: Path,
    *,
    title: str,
    caption: str,
    roots: list[tuple[str, Path]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png = out_stem.with_suffix('.png')
    svg = out_stem.with_suffix('.svg')
    leg = out_stem.with_name(f'{out_stem.name}_legend.md')
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(svg, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    leg.write_text(f'**{title}.** {caption}\n', encoding='utf-8')
    return {
        'id': out_stem.name,
        'title': title,
        'caption': caption,
        'png': portable_path(png, roots),
        'svg': portable_path(svg, roots),
        'legend': portable_path(leg, roots),
        'metadata': metadata or {},
    }


def _check_overwrite(fig_dir: Path, overwrite: bool) -> None:
    if not overwrite and fig_dir.exists() and any(fig_dir.iterdir()):
        raise FileExistsError(
            f'Study figure directory {fig_dir} is not empty; pass overwrite=True (--overwrite) to regenerate.'
        )


def _primary_model_name(pop_run: dict[str, Any]) -> str | None:
    models = pop_run.get('models') or {}
    for mname, minfo in models.items():
        if minfo.get('role') == 'primary' and '__' not in mname:
            return mname
    for mname in models:
        if '__' not in mname:
            return mname
    return next(iter(models), None)


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return df if not df.empty else None


def _fmt_cohort(val: Any) -> str:
    try:
        f = float(val)
        if np.isfinite(f) and f.is_integer():
            return f'{int(f)}s'
    except (TypeError, ValueError):
        pass
    return str(val)


# --------------------------------------------------------------------------- Adult study figures (REP-*)
def _plot_adult_fig1(
    study_id: str,
    dataset: str,
    standing: str,
    pop: str,
    primary_model: str,
    model_dir: Path,
    out_stem: Path,
    roots: list[tuple[str, Path]],
) -> dict[str, Any] | None:
    sm = _read_csv_safe(model_dir / 'sample_metrics.csv')
    cd = _read_csv_safe(model_dir / 'cohort_decomposition.csv')
    rr = _read_csv_safe(model_dir / 'regression_results.csv')
    if sm is None and cd is None and rr is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    tag = ' [exploratory]' if standing == 'exploratory' else ''

    # Panel A: Donor-level total departure D vs age (All, PRC2_Strong, Active_TSS)
    ax = axes[0, 0]
    n_donors = 0
    if sm is not None:
        for reg, col, mkr in (('PRC2_Strong', '#b2182b', '^'), ('All', '#222222', 'o'), ('Active_TSS', '#2166ac', 's')):
            sub = sm[sm['region'] == reg].dropna(subset=['time', 'distortion'])
            if sub.empty:
                continue
            if reg == 'All':
                n_donors = int(len(sub))
            t = sub['time'].to_numpy(dtype=np.float64)
            y = sub['distortion'].to_numpy(dtype=np.float64) * 1e4
            ax.scatter(t, y, color=col, marker=mkr, s=18, alpha=0.55, edgecolor='none', label=reg, zorder=2)
            if len(t) >= 3 and np.std(t) > 0:
                coef = np.polyfit(t, y, 1)
                tx = np.linspace(t.min(), t.max(), 60)
                ax.plot(tx, coef[0] * tx + coef[1], color=col, lw=1.7, zorder=3)
        ax.legend(loc='upper left', frameon=True, framealpha=0.88)
    ax.set_title(f'A. Donor Total Departure D vs. Age (n={n_donors})', pad=6, fontweight='bold')
    ax.set_xlabel('Donor age (years)')
    ax.set_ylabel('Total departure D (10⁻⁴ β²)')
    ax.grid(color='#f0f0f0', lw=0.6)

    # Panel B: Cohort D = Bc + s^2 decomposition (All CpGs)
    ax = axes[0, 1]
    if cd is not None:
        sub = cd[cd['region'] == 'All'].copy()
        if not sub.empty:
            x = np.arange(len(sub))
            bc = np.clip(sub['corrected_drift'].to_numpy(dtype=np.float64) * 1e4, 0.0, None)
            s2 = np.clip(sub['sample_dispersion'].to_numpy(dtype=np.float64) * 1e4, 0.0, None)
            tot = sub['total_distortion'].to_numpy(dtype=np.float64) * 1e4
            ax.bar(x, bc, width=0.58, color='#2166ac', alpha=0.88, label='Corrected drift B_c')
            ax.bar(x, s2, width=0.58, bottom=bc, color='#d95f02', alpha=0.82, label='Between-donor dispersion s²')
            ax.plot(x, tot, color='#222222', marker='o', lw=1.3, markersize=4.5, label='Total D (raw)')
            clabs = [f"{_fmt_cohort(r.cohort)}\n(n={int(r.n_donors)})" for r in sub.itertuples(index=False)]
            ax.set_xticks(x)
            ax.set_xticklabels(clabs, fontsize=7.0)
            ax.legend(loc='upper left', frameon=True, framealpha=0.88)
    ax.set_title('B. Age-Cohort Decomposition D = B_c + s² (All CpGs)', pad=6, fontweight='bold')
    ax.set_ylabel('Departure component (10⁻⁴ β²)')
    ax.grid(axis='y', color='#f0f0f0', lw=0.6)

    # Panel C: Compartment distortion age slopes (adjusted vs unadjusted)
    ax = axes[1, 0]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if rr is not None:
        sub = rr[(rr['outcome'] == 'distortion') & (rr['term'] == 'time')]
        regs = [r for r in REGION_ORDER if r in set(sub['region'])]
        ys = np.arange(len(regs))[::-1]
        for mod, off, col, mkr, lab in (
            ('adjusted', 0.14, '#2166ac', 'o', 'Covariate-adjusted (HC3)'),
            ('unadjusted', -0.14, '#888888', 's', 'Unadjusted (HC3)'),
        ):
            ms = sub[sub['model'] == mod].set_index('region')
            for idx, reg in enumerate(regs):
                if reg not in ms.index:
                    continue
                row = ms.loc[reg]
                est = float(row['estimate']) * 1e5  # per year -> 1e-4 / decade
                lo = float(row['ci_low']) * 1e5
                hi = float(row['ci_high']) * 1e5
                if not np.isfinite(est):
                    continue
                y = ys[idx] + off
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [y, y], color=col, lw=1.6)
                ax.scatter([est], [y], color=col, marker=mkr, s=34, edgecolor='white', lw=0.4,
                           label=lab if idx == 0 else None, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(regs)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='lower right', frameon=True, framealpha=0.88)
    ax.set_title('C. Compartment Departure Age Slopes (Distortion)', pad=6, fontweight='bold')
    ax.set_xlabel('Distortion slope (10⁻⁴ β² / decade, 95% HC3 CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel D: Within-donor entropy & JSD age slopes across compartments (adjusted)
    ax = axes[1, 1]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if rr is not None:
        sub_adj = rr[(rr['model'] == 'adjusted') & (rr['term'] == 'time')]
        if sub_adj.empty:
            sub_adj = rr[rr['term'] == 'time']
        regs = [r for r in REGION_ORDER if r in set(sub_adj['region'])]
        ys = np.arange(len(regs))[::-1]
        for outc, off, col, mkr, lab in (
            ('entropy', 0.14, '#1b7837', 'o', 'Within-donor entropy H (10⁻³ bits/dec)'),
            ('jsd', -0.14, '#762a83', 'D', 'Jensen-Shannon div. JSD (10⁻³ bits/dec)'),
        ):
            ms = sub_adj[sub_adj['outcome'] == outc].set_index('region')
            for idx, reg in enumerate(regs):
                if reg not in ms.index:
                    continue
                row = ms.loc[reg]
                est = float(row['estimate']) * 1e4  # per year -> 1e-3 / decade
                lo = float(row['ci_low']) * 1e4
                hi = float(row['ci_high']) * 1e4
                if not np.isfinite(est):
                    continue
                y = ys[idx] + off
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [y, y], color=col, lw=1.6)
                ax.scatter([est], [y], color=col, marker=mkr, s=32, edgecolor='white', lw=0.4,
                           label=lab if idx == 0 else None, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(regs)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', frameon=True, framealpha=0.88)
    ax.set_title('D. Compartment Entropy & JSD Age Slopes (Adjusted)', pad=6, fontweight='bold')
    ax.set_xlabel('Slope (10⁻³ bits / decade, 95% HC3 CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    fig.suptitle(f'{dataset} ({pop}){tag} — Donor Departure, Cohort Decomposition & Compartment Slopes\n(model: {primary_model})',
                 y=1.01, fontsize=11.0, fontweight='bold')
    fig.text(0.5, -0.02, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout()
    return _save_fig_with_legend(
        fig, out_stem,
        title=f'{dataset}:{pop} — Donor Departure & Compartment Slopes',
        caption=(f'Layer 1 analysis of {dataset} {pop} ({study_id}, primary model `{primary_model}`, n={n_donors} evaluation donors): '
                 '(A) per-donor total departure D vs. age for All, PRC2_Strong, and Active_TSS; '
                 '(B) age-cohort decomposition D = B_c + s^2 across All CpGs; '
                 '(C) HC3 adjusted and unadjusted distortion slopes by ChromHMM compartment; '
                 '(D) adjusted within-donor entropy H and JSD slopes across compartments.'),
        roots=roots,
        metadata={'study_id': study_id, 'dataset': dataset, 'population': pop, 'model': primary_model, 'n_donors': n_donors},
    )


def _plot_adult_fig2(
    study_id: str,
    dataset: str,
    standing: str,
    pop: str,
    tier2_dir: Path,
    out_stem: Path,
    roots: list[tuple[str, Path]],
) -> dict[str, Any] | None:
    dp = _read_csv_safe(tier2_dir / 'direction_profile.csv')
    ds = _read_csv_safe(tier2_dir / 'direction_summary.csv')
    qp = _read_csv_safe(tier2_dir / 'q_stratified_profile.csv')
    if dp is None and qp is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    tag = ' [exploratory]' if standing == 'exploratory' else ''

    # Panel A: 20-bin baseline-q direction profile
    ax = axes[0]
    q_star = np.nan
    if ds is not None:
        sub_q = ds[ds['metric'] == 'zero_crossing_q']
        if not sub_q.empty:
            q_star = float(sub_q.iloc[0]['estimate'])
    ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
    ax.axvline(0.5, color='#555555', lw=0.9, ls='--', label='Symmetric null (q=0.5)')
    if np.isfinite(q_star):
        ax.axvline(q_star, color='#762a83', lw=1.0, ls=':', label=f'Cohort q* ({q_star:.2f})')
    if dp is not None:
        for st_name, col, ls, lw in (('All', '#222222', '-', 2.0), ('Island', '#1b7837', '--', 1.5), ('NonIsland', '#d95f02', '-.', 1.5)):
            sub = dp[dp['stratum'] == st_name].sort_values('q_mean')
            if sub.empty:
                continue
            qm = sub['q_mean'].to_numpy(dtype=np.float64)
            y = sub['mean_slope_per_decade'].to_numpy(dtype=np.float64) * 1e3
            if st_name == 'All' and {'ci_low', 'ci_high'} <= set(sub.columns):
                ax.fill_between(qm, sub['ci_low'].to_numpy() * 1e3, sub['ci_high'].to_numpy() * 1e3,
                                color='#222222', alpha=0.14, lw=0)
            ax.plot(qm, y, color=col, ls=ls, lw=lw, label=st_name)
    ax.set_xlim(0.0, 1.0)
    ax.set_title('A. Baseline-Stratified Direction Profile (D1 / D2)', pad=6, fontweight='bold')
    ax.set_xlabel('Baseline youthful methylation q_ref')
    ax.set_ylabel('Mean age slope (10⁻³ β / decade)')
    ax.grid(color='#f0f0f0', lw=0.6)
    ax.legend(loc='best', frameon=True, framealpha=0.9)

    # Panel B: q-stratified L_D (dB) across All / Island / NonIsland (G4)
    ax = axes[1]
    ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
    if qp is not None:
        sub_ld = qp[qp['metric'] == 'L_D_db'].copy()
        for st_name, col, mkr, ls in (('All', '#222222', 'o', '-'), ('Island', '#1b7837', 's', '--'), ('NonIsland', '#d95f02', '^', '-.')):
            sub = sub_ld[sub_ld['stratum'] == st_name].sort_values('q_mean')
            if sub.empty:
                continue
            qm = sub['q_mean'].to_numpy(dtype=np.float64)
            est = sub['estimate'].to_numpy(dtype=np.float64)
            if st_name == 'All' and {'ci_low', 'ci_high'} <= set(sub.columns):
                ax.fill_between(qm, sub['ci_low'].to_numpy(), sub['ci_high'].to_numpy(), color='#222222', alpha=0.14, lw=0)
            ax.plot(qm, est, color=col, marker=mkr, ls=ls, lw=1.7, markersize=4.5, label=st_name)
    ax.set_xlim(0.0, 1.0)
    ax.set_title('B. Baseline-Stratified Relative Departure L_D (dB; Claim G4)', pad=6, fontweight='bold')
    ax.set_xlabel('Baseline youthful methylation q_ref')
    ax.set_ylabel('Band departure gain L_D (dB, 95% CI)')
    ax.grid(color='#f0f0f0', lw=0.6)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='best', frameon=True, framealpha=0.9)

    fig.suptitle(f'{dataset} ({pop}){tag} — Baseline Methylation Direction (D1/D2) & q-Stratified Departure (G4)',
                 y=1.02, fontsize=11.0, fontweight='bold')
    fig.text(0.5, -0.03, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout()
    return _save_fig_with_legend(
        fig, out_stem,
        title=f'{dataset}:{pop} — Baseline Direction & q-Stratified Departure',
        caption=(f'Layer 1 baseline-methylation profiles for {dataset} {pop} ({study_id}): '
                 '(A) 20-bin covariate-adjusted mean age slope across All (95% donor-bootstrap CI), CpG Island, and Non-Island probes; '
                 '(B) band-contrast relative departure L_D (dB) across baseline q_ref bins (Claim G4).'),
        roots=roots,
        metadata={'study_id': study_id, 'dataset': dataset, 'population': pop, 'q_star': None if not np.isfinite(q_star) else round(q_star, 4)},
    )


def _plot_adult_fig3(
    study_id: str,
    dataset: str,
    standing: str,
    pop: str,
    tier2_dir: Path,
    out_stem: Path,
    roots: list[tuple[str, Path]],
) -> dict[str, Any] | None:
    cc = _read_csv_safe(tier2_dir / 'category_contrasts.csv')
    c4 = _read_csv_safe(tier2_dir / 'c4_lowq_hypermethylation.csv')
    s1 = _read_csv_safe(tier2_dir / 's1_crossover_contrasts.csv')
    if cc is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
    tag = ' [exploratory]' if standing == 'exploratory' else ''

    # Consistent category order across Panels A & B
    cats = list(dict.fromkeys(cc['category'].astype(str).tolist()))
    cat_fam = dict(zip(cc['category'].astype(str), cc['family'].astype(str)))
    ys = np.arange(len(cats))[::-1]

    for ax_i, (met, title, xlabel) in enumerate((
        ('delta_Bc', 'A. Matched-Control Systematic Drift Excess (ΔB_c)', 'Excess ΔB_c (10⁻⁵ β², 95% CI)'),
        ('delta_s2', 'B. Matched-Control Dispersion Excess (Δs²)', 'Excess Δs² (10⁻⁵ β², 95% CI)'),
    )):
        ax = axes[0, ax_i]
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        sub = cc[cc['metric'] == met].set_index('category')
        for idx, cname in enumerate(cats):
            if cname not in sub.index:
                continue
            r = sub.loc[cname]
            est = float(r['excess_estimate']) * 1e5
            lo = float(r['ci_low']) * 1e5
            hi = float(r['ci_high']) * 1e5
            col = FAMILY_COLORS.get(cat_fam.get(cname, ''), '#555555')
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [ys[idx], ys[idx]], color=col, lw=1.7)
            if np.isfinite(est):
                ax.scatter([est], [ys[idx]], color=col, s=36, edgecolor='white', lw=0.4, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(cats if ax_i == 0 else ['' for _ in cats], fontsize=7.5)
        ax.set_title(title, pad=6, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel C: C4 low-q Polycomb/bivalent hypermethylation
    ax = axes[1, 0]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if c4 is not None:
        ys_c4 = np.arange(len(c4))[::-1]
        for idx, r in enumerate(c4.itertuples(index=False)):
            est = float(r.excess_slope) * 1e3
            lo = float(r.ci_low) * 1e3
            hi = float(r.ci_high) * 1e3
            col = '#b2182b' if 'PRC2' in str(r.category) or 'ReprPC' in str(r.category) else '#d95f02'
            ax.plot([lo, hi], [ys_c4[idx], ys_c4[idx]], color=col, lw=1.8)
            ax.scatter([est], [ys_c4[idx]], color=col, s=42, edgecolor='white', lw=0.4, zorder=3)
        ax.set_yticks(ys_c4)
        ax.set_yticklabels([f'{r.category}\n(n={int(r.n_matched_lowq):,})' for r in c4.itertuples(index=False)], fontsize=7.3)
    else:
        ax.text(0.5, 0.5, 'No C4 low-q table', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('C. Claim C4: Low-q (<0.20) Polycomb Slope Excess', pad=6, fontweight='bold')
    ax.set_xlabel('Signed slope excess vs. matched controls (10⁻³ β / decade)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel D: S1 direct component crossover contrasts (top clock vs Polycomb/bivalent pairs)
    ax = axes[1, 1]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if s1 is not None:
        sub_s1 = s1[s1['pair_type'] == 'clock_vs_polycomb'] if 'pair_type' in s1.columns else s1
        if sub_s1.empty:
            sub_s1 = s1.head(6)
        ys_s1 = np.arange(len(sub_s1))[::-1]
        for idx, r in enumerate(sub_s1.itertuples(index=False)):
            y = ys_s1[idx]
            ax.plot([float(r.diff_delta_Bc_ci_low) * 1e5, float(r.diff_delta_Bc_ci_high) * 1e5], [y + 0.14, y + 0.14], color='#2166ac', lw=1.6)
            ax.scatter([float(r.diff_delta_Bc) * 1e5], [y + 0.14], color='#2166ac', marker='o', s=32,
                       label='Diff ΔB_c (clock − PcG)' if idx == 0 else None, zorder=3)
            ax.plot([float(r.diff_delta_s2_ci_low) * 1e5, float(r.diff_delta_s2_ci_high) * 1e5], [y - 0.14, y - 0.14], color='#b2182b', lw=1.6)
            ax.scatter([float(r.diff_delta_s2) * 1e5], [y - 0.14], color='#b2182b', marker='s', s=30,
                       label='Diff Δs² (clock − PcG)' if idx == 0 else None, zorder=3)
        ax.set_yticks(ys_s1)
        ax.set_yticklabels([f"{r.category_a.replace('CLK_', '')} − {r.category_b}" for r in sub_s1.itertuples(index=False)], fontsize=7.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', frameon=True, framealpha=0.88)
    else:
        ax.text(0.5, 0.5, 'No S1 crossover table', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('D. Claim S1: Clock vs. Polycomb Component Crossover', pad=6, fontweight='bold')
    ax.set_xlabel('Paired component difference (10⁻⁵ β², 95% CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    fig.suptitle(f'{dataset} ({pop}){tag} — Functional Architecture Contrasts (C2, C3, C4, C5, C6 & S1)',
                 y=1.01, fontsize=11.0, fontweight='bold')
    fig.text(0.5, -0.02, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout()
    return _save_fig_with_legend(
        fig, out_stem,
        title=f'{dataset}:{pop} — Functional Architecture Contrasts & S1 Crossover',
        caption=(f'Layer 1 age-blind 1:k matched-control category contrasts for {dataset} {pop} ({study_id}): '
                 '(A) systematic drift excess ΔB_c; (B) dispersion excess Δs²; '
                 '(C) low-q (<0.20) Polycomb/bivalent hypermethylation (C4); '
                 '(D) direct clock-minus-Polycomb/bivalent component contrasts (S1).'),
        roots=roots,
        metadata={'study_id': study_id, 'dataset': dataset, 'population': pop, 'n_categories': len(cats)},
    )


def _plot_adult_fig4(
    study_id: str,
    dataset: str,
    standing: str,
    pop: str,
    pop_dir: Path,
    pop_run: dict[str, Any],
    out_stem: Path,
    roots: list[tuple[str, Path]],
) -> dict[str, Any] | None:
    models = list((pop_run.get('models') or {}).keys())
    pm = _read_csv_safe(pop_dir / 'probe_mask_sensitivity_comparison.csv')
    ds = _read_csv_safe(pop_dir / 'tier2' / 'direction_summary.csv')
    if not models and pm is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    tag = ' [exploratory]' if standing == 'exploratory' else ''

    # Panel A: Model sensitivity comparison (All & PRC2_Strong adjusted distortion slope)
    ax = axes[0]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    model_rows = []
    for mname in models:
        rr = _read_csv_safe(pop_dir / mname / 'regression_results.csv')
        if rr is None:
            continue
        sub = rr[(rr['outcome'] == 'distortion') & (rr['term'] == 'time')]
        adj = sub[sub['model'] == 'adjusted']
        use = adj if not adj.empty else sub[sub['model'] == 'unadjusted']
        if use.empty:
            continue
        by_reg = use.set_index('region')
        model_rows.append((mname, by_reg))
    if model_rows:
        ys = np.arange(len(model_rows))[::-1]
        for idx, (mname, by_reg) in enumerate(model_rows):
            for reg, off, col, mkr in (('All', 0.14, '#222222', 'o'), ('PRC2_Strong', -0.14, '#b2182b', '^')):
                if reg not in by_reg.index:
                    continue
                r = by_reg.loc[reg]
                est, lo, hi = float(r['estimate']) * 1e5, float(r['ci_low']) * 1e5, float(r['ci_high']) * 1e5
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [ys[idx] + off, ys[idx] + off], color=col, lw=1.6)
                if np.isfinite(est):
                    ax.scatter([est], [ys[idx] + off], color=col, marker=mkr, s=34, edgecolor='white', lw=0.4,
                               label=reg if idx == 0 else None, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([m[0] for m in model_rows], fontsize=7.2)
        ax.set_ylim(-0.55, len(model_rows) + 0.15)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.92)
    ax.set_title('A. Sensitivity Across Analysis Models (Distortion Slope)', pad=6, fontweight='bold')
    ax.set_xlabel('Distortion slope (10⁻⁴ β² / decade, 95% HC3 CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel B: Zhou Probe Mask sensitivity across compartments + D4 diagnostic box
    ax = axes[1]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if pm is not None:
        sub = pm[(pm['outcome'] == 'distortion') & (pm['term'] == 'time')]
        adj = sub[sub['model'] == 'adjusted']
        use = adj if not adj.empty else sub
        regs = [r for r in REGION_ORDER if r in set(use['region'])]
        by_reg = use.set_index('region')
        ys_p = np.arange(len(regs))[::-1]
        for idx, reg in enumerate(regs):
            r = by_reg.loc[reg]
            for pref, off, col, mkr, lab in (
                ('unmasked', 0.14, '#2166ac', 'o', 'Unmasked (all probes)'),
                ('masked', -0.14, '#1b7837', 's', 'Zhou mask removed'),
            ):
                est = float(r[f'estimate_{pref}']) * 1e5
                lo = float(r[f'ci_low_{pref}']) * 1e5
                hi = float(r[f'ci_high_{pref}']) * 1e5
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [ys_p[idx] + off, ys_p[idx] + off], color=col, lw=1.6)
                if np.isfinite(est):
                    ax.scatter([est], [ys_p[idx] + off], color=col, marker=mkr, s=32, edgecolor='white', lw=0.4,
                               label=lab if idx == 0 else None, zorder=3)
        ax.set_yticks(ys_p)
        ax.set_yticklabels(regs, fontsize=7.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='lower right', frameon=True, framealpha=0.88)
    else:
        ax.text(0.5, 0.5, 'No probe-mask comparison saved', ha='center', va='center', transform=ax.transAxes)
    if ds is not None:
        d4_r = ds[ds['metric'] == 'typeII_over_typeI_abs_slope_ratio']
        if not d4_r.empty:
            r0 = d4_r.iloc[0]
            ax.text(0.98, 0.96, f"D4 II/I ratio: {float(r0['estimate']):.2f}×\nIQR [{float(r0['ci_low']):.2f}, {float(r0['ci_high']):.2f}]",
                    transform=ax.transAxes, ha='right', va='top', fontsize=7.2,
                    bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.92})
    ax.set_title('B. Zhou Probe-Mask Sensitivity & D4 Probe Chemistry', pad=6, fontweight='bold')
    ax.set_xlabel('Distortion slope (10⁻⁴ β² / decade, 95% HC3 CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    fig.suptitle(f'{dataset} ({pop}){tag} — Model Sensitivity, Zhou Probe-Mask Check & D4 Diagnostic',
                 y=1.02, fontsize=11.0, fontweight='bold')
    fig.text(0.5, -0.03, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout()
    return _save_fig_with_legend(
        fig, out_stem,
        title=f'{dataset}:{pop} — Sensitivity Specifications & Technical QC',
        caption=(f'Layer 1 technical sensitivity checks for {dataset} {pop} ({study_id}): '
                 '(A) adjusted distortion age slopes across all executed model specifications (primary, subgroup, mask, reference); '
                 '(B) unmasked vs. Zhou-masked distortion slopes across ChromHMM compartments with the D4 Type II/I |slope| ratio diagnostic.'),
        roots=roots,
        metadata={'study_id': study_id, 'dataset': dataset, 'population': pop, 'n_models': len(model_rows)},
    )


def build_adult_study_figures(
    study_id: str,
    *,
    paths: PathConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate the standard Layer 1 figure set for one completed adult declarative study."""
    _apply_style()
    paths = paths or load_paths()
    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    study_dir = paths.results_root / 'studies' / study_id
    man_p = study_dir / 'study_manifest.json'
    if not man_p.is_file():
        raise FileNotFoundError(f'Missing study manifest: {man_p}')
    man = json.loads(man_p.read_text(encoding='utf-8'))
    fig_dir = study_dir / 'figures'
    _check_overwrite(fig_dir, overwrite)

    dataset = str(man.get('dataset') or '')
    standing = str(man.get('standing') or '')
    pops = list(man.get('populations') or [])
    pop_runs = man.get('population_runs') or {}
    multi = len(pops) > 1
    figs: list[dict[str, Any]] = []

    for pop in pops:
        pop_dir = (study_dir / pop) if multi else study_dir
        pop_run = pop_runs.get(pop) or {}
        prim = _primary_model_name(pop_run)
        prefix = f'{pop}_' if multi else ''
        if prim:
            rec = _plot_adult_fig1(study_id, dataset, standing, pop, prim, pop_dir / prim, fig_dir / f'{prefix}fig1_donor_and_compartments', roots)
            if rec:
                figs.append(rec)
        rec = _plot_adult_fig2(study_id, dataset, standing, pop, pop_dir / 'tier2', fig_dir / f'{prefix}fig2_direction_and_q_profile', roots)
        if rec:
            figs.append(rec)
        rec = _plot_adult_fig3(study_id, dataset, standing, pop, pop_dir / 'tier2', fig_dir / f'{prefix}fig3_functional_categories', roots)
        if rec:
            figs.append(rec)
        rec = _plot_adult_fig4(study_id, dataset, standing, pop, pop_dir, pop_run, fig_dir / f'{prefix}fig4_sensitivity_and_qc', roots)
        if rec:
            figs.append(rec)

    prov = {
        'schema': 'itoa-study-figures/1',
        'layer': 'layer1_dataset_study',
        'kind': 'adult_declarative',
        'study_id': study_id,
        'dataset': dataset,
        'populations': pops,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output_dir': portable_path(fig_dir, roots),
        'figures': figs,
    }
    write_json_strict(fig_dir / 'FIGURE_PROVENANCE.json', prov)
    return prov


# --------------------------------------------------------------------------- Paired study figures (PAIRED-*)
def build_paired_study_figures(
    paired_id: str,
    *,
    paths: PathConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate the Layer 1 figure for one completed Paired Cross-Lineage Study."""
    _apply_style()
    paths = paths or load_paths()
    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    pdir = paths.results_root / 'paired' / paired_id
    man_p = pdir / 'paired_manifest.json'
    if not man_p.is_file():
        raise FileNotFoundError(f'Missing paired manifest: {man_p}')
    man = json.loads(man_p.read_text(encoding='utf-8'))
    fig_dir = pdir / 'figures'
    _check_overwrite(fig_dir, overwrite)

    pop_a = str(man.get('population_a') or 'PopA')
    pop_b = str(man.get('population_b') or 'PopB')
    ds_a = str(man.get('dataset_a') or '')
    ds_b = str(man.get('dataset_b') or '')
    ds_lbl = ds_a if ds_a == ds_b else f'{ds_a} vs {ds_b}'
    standing = str(man.get('standing') or '')
    tag = ' [exploratory]' if standing == 'exploratory' else ''

    c3b = _read_csv_safe(pdir / 'c3b_paired_category_contrasts.csv')
    i1 = _read_csv_safe(pdir / 'i1_identity_information.csv')
    c8 = _read_csv_safe(pdir / 'c8_paired_departure.csv')
    i5 = _read_csv_safe(pdir / 'i5_purity_directional_shift.csv')
    bal_a = _read_csv_safe(pdir / 'c3b_balance_a.csv')

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))

    # Panel A: C3b paired category excess (headline 5 claim rows: Polycomb delta_s2 & Clock delta_Bc)
    ax = axes[0, 0]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if c3b is not None:
        if {'family', 'metric'} <= set(c3b.columns):
            c3b_head = c3b[
                ((c3b['family'] == 'polycomb') & (c3b['metric'] == 'delta_s2'))
                | ((c3b['family'] == 'clock') & (c3b['metric'] == 'delta_Bc'))
            ].copy()
            if c3b_head.empty:
                c3b_head = c3b[c3b['metric'] == 'delta_s2'].copy()
        else:
            c3b_head = c3b.copy()
        ys = np.arange(len(c3b_head))[::-1]
        seen_leg: set[str] = set()
        yt_labs: list[str] = []
        for idx, r in enumerate(c3b_head.itertuples(index=False)):
            y = ys[idx]
            is_pcg = str(getattr(r, 'metric', '')) == 'delta_s2'
            col = '#b2182b' if is_pcg else '#2166ac'
            mkr = 'o' if is_pcg else 's'
            leg_k = 'Polycomb (Δs²)' if is_pcg else 'Clock (ΔB_c)'
            lab = leg_k if leg_k not in seen_leg else None
            seen_leg.add(leg_k)
            ax.plot([float(r.diff_ci_low) * 1e5, float(r.diff_ci_high) * 1e5], [y, y], color=col, lw=1.9)
            ax.scatter([float(r.diff_a_minus_b) * 1e5], [y], color=col, marker=mkr, s=44, edgecolor='white', lw=0.4, label=lab, zorder=3)
            yt_labs.append(f'{r.category}\n({"Δs²" if is_pcg else "ΔB_c"})')
        ax.set_yticks(ys)
        ax.set_yticklabels(yt_labs, fontsize=7.5)
        ax.set_ylim(-0.6, len(c3b_head) + 0.35)
        if seen_leg:
            ax.legend(loc='upper center', ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)
    ax.set_title(f'A. Claim C3b: Paired Category Excess ({pop_a} − {pop_b})', pad=6, fontweight='bold')
    ax.set_xlabel('Paired excess difference (10⁻⁵ β², 95% CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel B: I1 lineage-identity mutual information I(young) vs I(old) & % change
    ax = axes[0, 1]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if i1 is not None:
        ys_i = np.arange(len(i1))[::-1]
        for idx, r in enumerate(i1.itertuples(index=False)):
            y = ys_i[idx]
            col = '#1b7837' if float(r.pct_change_ci_low) > 0 else ('#c51b7d' if float(r.pct_change_ci_high) < 0 else '#555555')
            ax.plot([float(r.pct_change_ci_low), float(r.pct_change_ci_high)], [y, y], color=col, lw=1.9)
            ax.scatter([float(r.pct_change)], [y], color=col, s=42, edgecolor='white', lw=0.4, zorder=3)
        ax.set_yticks(ys_i)
        ax.set_yticklabels([f'{r.panel}\n(n={int(r.n_cpg):,} CpGs)' for r in i1.itertuples(index=False)], fontsize=7.4)
    ax.set_title(f'B. Claim I1: Lineage-Identity MI I(M; C) % Change', pad=6, fontweight='bold')
    ax.set_xlabel('ΔI / I(young) (%, 95% paired donor-bootstrap CI)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel C: C8 paired total departure (dB metrics native; beta^2 metrics scaled to 10^-4 beta^2)
    ax = axes[1, 0]
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if c8 is not None:
        c8_spec = [
            ('L_D_db', 1.0, 'L_D (dB)', '#2166ac', 'o', 'Relative dB scale'),
            ('distortion_db_slope', 1.0, 'D slope (dB/dec)', '#2166ac', 'o', 'Relative dB scale'),
            ('delta_D', 1e4, 'ΔD (10⁻⁴ β²)', '#762a83', 'D', 'Absolute 10⁻⁴ β² scale'),
            ('delta_s2', 1e4, 'Δs² (10⁻⁴ β²)', '#762a83', 'D', 'Absolute 10⁻⁴ β² scale'),
            ('distortion_slope', 1e4, 'D slope (10⁻⁴ β²/dec)', '#762a83', 'D', 'Absolute 10⁻⁴ β² scale'),
        ]
        by_m = c8.set_index('metric')
        present = [s for s in c8_spec if s[0] in by_m.index]
        ys_8 = np.arange(len(present))[::-1]
        seen_c8: set[str] = set()
        for idx, (mkey, scale, mlabel, col, mkr, leg_k) in enumerate(present):
            r = by_m.loc[mkey]
            y = ys_8[idx]
            lab = leg_k if leg_k not in seen_c8 else None
            seen_c8.add(leg_k)
            ax.plot([float(r['diff_ci_low']) * scale, float(r['diff_ci_high']) * scale], [y, y], color=col, lw=1.9)
            ax.scatter([float(r['diff_b_minus_a']) * scale], [y], color=col, marker=mkr, s=40, edgecolor='white', lw=0.4, label=lab, zorder=3)
        ax.set_yticks(ys_8)
        ax.set_yticklabels([s[2] for s in present], fontsize=7.4)
        ax.set_ylim(-0.6, len(present) - 0.15)
        if seen_c8:
            ax.legend(loc='lower right', frameon=True, framealpha=0.92)
    ax.set_title(f'C. Claim C8: Paired Departure Contrast ({pop_b} − {pop_a})', pad=6, fontweight='bold')
    ax.set_xlabel(f'Paired difference ({pop_b} − {pop_a}, 95% CI; units per row)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel D: I5 purity shift when present, otherwise C3b matching balance (SMD)
    ax = axes[1, 1]
    if i5 is not None:
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        ys_5 = np.arange(len(i5))[::-1]
        for idx, r in enumerate(i5.itertuples(index=False)):
            y = ys_5[idx]
            ax.plot([float(r.unadj_ci_low) * 1e3, float(r.unadj_ci_high) * 1e3], [y + 0.14, y + 0.14], color='#b2182b', lw=1.8)
            ax.scatter([float(r.unadj_slope_per_decade) * 1e3], [y + 0.14], color='#b2182b', s=40,
                       label='Unadjusted slope' if idx == 0 else None, zorder=3)
            if hasattr(r, 'cpg_perm_null_mean') and np.isfinite(float(r.cpg_perm_null_mean)):
                ax.scatter([float(r.cpg_perm_null_mean) * 1e3], [y + 0.14], facecolor='white', edgecolor='#444444',
                           marker='^', s=42, lw=1.1, label='q-matched CpG null' if idx == 0 else None, zorder=4)
            ax.plot([float(r.adj_ci_low) * 1e3, float(r.adj_ci_high) * 1e3], [y - 0.14, y - 0.14], color='#1b7837', lw=1.8)
            ax.scatter([float(r.adj_slope_per_decade) * 1e3], [y - 0.14], color='#1b7837', marker='D', s=38,
                       label='NNLS purity-adjusted' if idx == 0 else None, zorder=3)
        ax.set_yticks(ys_5)
        ax.set_yticklabels([
            f"{r.panel} [{getattr(r, 'donor_boot_verdict', 'donor_boot')}]\n(desc. CpG-perm p={float(r.cpg_perm_p_two_sided):.3g})"
            for r in i5.itertuples(index=False)
        ], fontsize=7.0)
        ax.set_title(f'D. Claim I5: Donor-Boot Shift & NNLS Purity ({pop_b} → {pop_a})', pad=6, fontweight='bold')
        ax.set_xlabel('Signed shift slope (10⁻³ β / decade, primary 95% donor-boot CI)')
        ax.legend(loc='best', frameon=True, framealpha=0.9)
    elif bal_a is not None:
        sub_b = bal_a[bal_a['status'] == 'matched'].copy()
        ys_b = np.arange(len(sub_b))[::-1]
        ax.barh(ys_b, sub_b['smd_q_ref'].abs().to_numpy(dtype=np.float64), height=0.55, color='#2166ac', alpha=0.82)
        ax.axvline(0.1, color='#d95f02', lw=0.9, ls='--', label='SMD = 0.10 threshold')
        ax.set_yticks(ys_b)
        ax.set_yticklabels(sub_b['category'].astype(str).tolist(), fontsize=7.4)
        ax.set_title(f'D. C3b Control Matching Balance ({pop_a} |SMD q_ref|)', pad=6, fontweight='bold')
        ax.set_xlabel('Absolute standardized mean difference |SMD|')
        ax.legend(loc='lower right', frameon=True, framealpha=0.9)
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    fig.suptitle(f'{ds_lbl}: Same-Donor Paired {pop_a} vs. {pop_b}{tag}', y=1.01, fontsize=11.0, fontweight='bold')
    fig.text(0.5, -0.02, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout()
    rec = _save_fig_with_legend(
        fig, fig_dir / 'paired_fig1_cross_lineage_summary',
        title=f'{ds_lbl} ({pop_a} vs. {pop_b}) — Paired Cross-Lineage Summary',
        caption=(f'Layer 1 same-donor paired contrasts for {paired_id} ({ds_lbl}: {pop_a} vs. {pop_b}): '
                 '(A) C3b paired functional category excess difference; (B) I1 marginal lineage-identity MI I(M; C) percent change; '
                 '(C) C8 paired total departure contrasts; (D) I5 directional shift with q-matched null and NNLS purity adjustment (or C3b matching balance).'),
        roots=roots,
        metadata={'paired_id': paired_id, 'dataset_a': ds_a, 'dataset_b': ds_b, 'population_a': pop_a, 'population_b': pop_b},
    )
    prov = {
        'schema': 'itoa-study-figures/1',
        'layer': 'layer1_dataset_study',
        'kind': 'paired_cross_lineage',
        'study_id': paired_id,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output_dir': portable_path(fig_dir, roots),
        'figures': [rec],
    }
    write_json_strict(fig_dir / 'FIGURE_PROVENANCE.json', prov)
    return prov


# --------------------------------------------------------------------------- Developmental study figures (DEV-*)
def build_developmental_study_figures(
    dev_id: str,
    *,
    paths: PathConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate the Layer 1 figure for one completed Developmental Remodeling Study (V1)."""
    _apply_style()
    paths = paths or load_paths()
    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    ddir = paths.results_root / 'developmental' / dev_id
    man_p = ddir / 'developmental_manifest.json'
    if not man_p.is_file():
        raise FileNotFoundError(f'Missing developmental manifest: {man_p}')
    man = json.loads(man_p.read_text(encoding='utf-8'))
    fig_dir = ddir / 'figures'
    _check_overwrite(fig_dir, overwrite)

    dataset = str(man.get('dataset') or '')
    pop = str(man.get('population') or '')
    order = list(man.get('stage_order') or [])
    rev = _read_csv_safe(ddir / 'reference_reversal.csv')
    sd = _read_csv_safe(ddir / 'stage_decomposition.csv')
    ac = _read_csv_safe(ddir / 'adult_contrast.csv')

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    x = np.arange(len(order), dtype=np.float64)
    short_x = [s.replace(' (', '\n(') for s in order]

    # Panel A: Forward vs Reversed reference-direction D and D_refsplit
    ax = axes[0, 0]
    if rev is not None and order:
        fwd = rev[rev['direction'] == 'forward'].set_index('stage').loc[order]
        rv = rev[rev['direction'] == 'reversed'].set_index('stage').loc[order]
        ax.fill_between(x, fwd['D_ci_low'].to_numpy() * 1e3, fwd['D_ci_high'].to_numpy() * 1e3, color='#2166ac', alpha=0.14, lw=0)
        ax.plot(x, fwd['D'].to_numpy() * 1e3, color='#2166ac', marker='o', lw=2.0, label='Forward ref D (95% CI)')
        ax.plot(x, fwd['D_refsplit'].to_numpy() * 1e3, color='#2166ac', marker='o', mfc='white', ls='--', lw=1.1, label='Forward ref-split MSE')
        ax.fill_between(x, rv['D_ci_low'].to_numpy() * 1e3, rv['D_ci_high'].to_numpy() * 1e3, color='#b2182b', alpha=0.14, lw=0)
        ax.plot(x, rv['D'].to_numpy() * 1e3, color='#b2182b', marker='s', lw=2.0, label='Reversed ref D (95% CI)')
        ax.plot(x, rv['D_refsplit'].to_numpy() * 1e3, color='#b2182b', marker='s', mfc='white', ls='--', lw=1.1, label='Reversed ref-split MSE')
        mesa_d = float(man['v1_verdict']['thresholds'].get('adult_benchmark_D_mesa', 14.36e-4)) * 1e3
        ax.axhline(mesa_d, color='#555555', ls=':', lw=1.0, label=f'MESA adult old-band D ({mesa_d:.2f})')
        ax.set_xticks(x)
        ax.set_xticklabels(short_x, fontsize=7.0)
        ax.legend(loc='best', frameon=True, framealpha=0.88, fontsize=6.6)
    ax.set_title('A. Reference-Direction Reversal Trajectory (All CpGs)', pad=6, fontweight='bold')
    ax.set_ylabel('Total departure D (10⁻³ β²)')
    ax.grid(axis='y', color='#f0f0f0', lw=0.6)

    # Panel B: Stage-wise Bc vs s^2 and systematic share (%)
    ax = axes[0, 1]
    if sd is not None and order:
        sub_all = sd[sd['region'] == 'All'].set_index('stage').loc[order]
        bc = np.clip(sub_all['Bc'].to_numpy(dtype=np.float64) * 1e3, 0.0, None)
        s2 = np.clip(sub_all['s2'].to_numpy(dtype=np.float64) * 1e3, 0.0, None)
        ax.bar(x, bc, width=0.55, color='#1b7837', alpha=0.86, label='Systematic drift B_c')
        ax.bar(x, s2, width=0.55, bottom=bc, color='#d95f02', alpha=0.82, label='Dispersion s²')
        ax.set_xticks(x)
        ax.set_xticklabels(short_x, fontsize=7.0)
        ax.legend(loc='upper left', frameon=True, framealpha=0.88)
        for i, row in enumerate(sub_all.itertuples(index=False)):
            if not row.is_reference and np.isfinite(row.systematic_share_bc):
                ax.text(x[i], bc[i] + s2[i] + 0.03 * max(bc + s2), f'{row.systematic_share_bc*100:.0f}%',
                        ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#1b7837')
    ax.set_title('B. Stage-Wise D = B_c + s² & Systematic Share (%)', pad=6, fontweight='bold')
    ax.set_ylabel('Departure component (10⁻³ β²)')
    ax.grid(axis='y', color='#f0f0f0', lw=0.6)

    # Panel C: Chromatin compartment breakdown at developmental endpoint
    ax = axes[1, 0]
    ep_stage = str(man['v1_verdict'].get('endpoint_stage') or (order[-1] if order else ''))
    if sd is not None and ep_stage:
        sub_ep = sd[sd['stage'] == ep_stage]
        regs = [r for r in REGION_ORDER if r in set(sub_ep['region'])]
        by_r = sub_ep.set_index('region').loc[regs]
        yr = np.arange(len(regs))[::-1]
        bc_r = np.clip(by_r['Bc'].to_numpy(dtype=np.float64) * 1e3, 0.0, None)
        s2_r = np.clip(by_r['s2'].to_numpy(dtype=np.float64) * 1e3, 0.0, None)
        ax.barh(yr, bc_r, height=0.58, color='#1b7837', alpha=0.86, label='Systematic B_c')
        ax.barh(yr, s2_r, height=0.58, left=bc_r, color='#d95f02', alpha=0.82, label='Dispersion s²')
        ax.set_yticks(yr)
        ax.set_yticklabels(regs)
        ax.legend(loc='lower right', frameon=True, framealpha=0.88)
    ax.set_title(f'C. Chromatin Compartments at Endpoint ({ep_stage})', pad=6, fontweight='bold')
    ax.set_xlabel('Endpoint departure (10⁻³ β²)')
    ax.grid(axis='x', color='#f0f0f0', lw=0.6)

    # Panel D: Embedded adult contrast (if present) or E[KL] = KL_mu + I decomposition
    ax = axes[1, 1]
    if ac is not None and not ac.empty:
        sub_ac = ac[~ac['is_reference'].astype(bool)]
        regs = [r for r in REGION_ORDER if r in set(sub_ac['region'])]
        by_r = sub_ac.set_index('region').loc[regs]
        yr = np.arange(len(regs))[::-1]
        bc_r = np.clip(by_r['Bc'].to_numpy(dtype=np.float64) * 1e3, 0.0, None)
        s2_r = np.clip(by_r['s2'].to_numpy(dtype=np.float64) * 1e3, 0.0, None)
        ax.barh(yr, bc_r, height=0.58, color='#8c510a', alpha=0.86, label='Adult systematic B_c')
        ax.barh(yr, s2_r, height=0.58, left=bc_r, color='#7570b3', alpha=0.82, label='Adult dispersion s²')
        ax.set_yticks(yr)
        ax.set_yticklabels(regs)
        ax.legend(loc='lower right', frameon=True, framealpha=0.88)
        ax.set_title('D. Embedded Same-Cohort Adult-Aging Contrast', pad=6, fontweight='bold')
        ax.set_xlabel('Adult departure (10⁻³ β²)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)
    elif sd is not None and order:
        sub_all = sd[sd['region'] == 'All'].set_index('stage').loc[order]
        kl_m = sub_all['KL_mu'].to_numpy(dtype=np.float64) * 1e3
        mi = sub_all['I_exact'].to_numpy(dtype=np.float64) * 1e3
        ax.bar(x, kl_m, width=0.55, color='#2166ac', alpha=0.86, label='Systematic KL(μ‖q)')
        ax.bar(x, mi, width=0.55, bottom=kl_m, color='#c51b7d', alpha=0.80, label='Heterogeneity I(M;S)')
        ax.set_xticks(x)
        ax.set_xticklabels(short_x, fontsize=7.0)
        ax.legend(loc='upper left', frameon=True, framealpha=0.88)
        ax.set_title('D. Exact KL Decomposition E[KL] = KL(μ‖q) + I(M;S)', pad=6, fontweight='bold')
        ax.set_ylabel('Information departure (10⁻³ bits)')
        ax.grid(axis='y', color='#f0f0f0', lw=0.6)

    v1_status = str(man['v1_verdict'].get('status') or '')
    fig.suptitle(f'{dataset} ({pop}) — Developmental Remodeling Benchmark (Claim V1: {v1_status})',
                 y=1.01, fontsize=11.0, fontweight='bold')
    fig.text(0.5, -0.02, DEV_GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout()
    rec = _save_fig_with_legend(
        fig, fig_dir / 'dev_fig1_stage_trajectory_and_reversal',
        title=f'{dataset}:{pop} — Developmental Remodeling & Reference Reversal (V1)',
        caption=(f'Layer 1 developmental remodeling benchmark for {dataset} {pop} ({dev_id}; V1 status `{v1_status}`): '
                 '(A) forward vs. reversed reference-direction total departure D and ref-split MSE; '
                 '(B) stage-wise D = B_c + s^2 with systematic share labels; '
                 f'(C) chromatin compartment breakdown at endpoint `{ep_stage}`; '
                 '(D) embedded same-cohort adult contrast (or exact KL decomposition).'),
        roots=roots,
        metadata={'dev_id': dev_id, 'dataset': dataset, 'population': pop, 'v1_status': v1_status},
    )
    prov = {
        'schema': 'itoa-study-figures/1',
        'layer': 'layer1_dataset_study',
        'kind': 'developmental_v1',
        'study_id': dev_id,
        'dataset': dataset,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output_dir': portable_path(fig_dir, roots),
        'figures': [rec],
    }
    write_json_strict(fig_dir / 'FIGURE_PROVENANCE.json', prov)
    return prov


# --------------------------------------------------------------------------- Wave 4 Sequencing figures (SEQ-*)
def build_sequencing_study_figures(
    seq_id: str,
    *,
    paths: PathConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate the Layer 1 figure for one completed Wave 4 Sequencing Study."""
    _apply_style()
    paths = paths or load_paths()
    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    sdir = paths.results_root / 'sequencing' / seq_id
    man_p = sdir / 'sequencing_manifest.json'
    if not man_p.is_file():
        raise FileNotFoundError(f'Missing sequencing manifest: {man_p}')
    man = json.loads(man_p.read_text(encoding='utf-8'))
    fig_dir = sdir / 'figures'
    _check_overwrite(fig_dir, overwrite)

    kind = str(man.get('kind') or '')
    dataset = str(man.get('dataset') or '')
    pop = str(man.get('population') or '')
    assembly = str(man.get('assembly') or '')

    if kind == 'single_cell_joint_r1':
        st_df = _read_csv_safe(sdir / 'state_summary_own.csv')
        blk_df = _read_csv_safe(sdir / 'blocks_all_cells.csv')
        ct_df = _read_csv_safe(sdir / 'r1_contrasts_own.csv')
        gn_df = _read_csv_safe(sdir / 'genotype_mut_vs_wt.csv')
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))

        # A: Per-chromatin-state H_joint and TC (Grassberger)
        ax = axes[0, 0]
        if st_df is not None:
            sub = st_df.sort_values('TC_grassberger_mean', ascending=True)
            ys = np.arange(len(sub))
            ax.barh(ys + 0.16, sub['H_joint_grassberger_mean'], height=0.30, xerr=1.96 * sub['H_joint_grassberger_se'],
                    color='#2166ac', alpha=0.82, label='H_joint (Grassberger)')
            ax.barh(ys - 0.16, sub['TC_grassberger_mean'], height=0.30, xerr=1.96 * sub['TC_grassberger_se'],
                    color='#1b7837', alpha=0.85, label='Total correlation TC')
            ax.set_yticks(ys)
            ax.set_yticklabels([f'{r.state} (n={int(r.n_blocks)})' for r in sub.itertuples(index=False)], fontsize=7.2)
            ax.legend(loc='lower right', frameon=True, framealpha=0.9)
        ax.set_title('A. Chromatin-State Joint Entropy & TC (d=15)', pad=6, fontweight='bold')
        ax.set_xlabel('Grassberger bits / 5-CpG block (±1.96 SE)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

        # B: Block-level TC vs mean_beta scatter
        ax = axes[0, 1]
        if blk_df is not None:
            is_pcg = blk_df['state_own'].isin(['13_ReprPC', '14_ReprPCWk', '10_TssBiv', '11_BivFlnk', '12_EnhBiv'])
            is_act = blk_df['state_own'] == '1_TssA'
            other = ~(is_pcg | is_act)
            ax.scatter(blk_df.loc[other, 'mean_beta'], blk_df.loc[other, 'TC_grassberger'], s=12, alpha=0.35, color='#999999', label=f'Other ({int(other.sum())})')
            ax.scatter(blk_df.loc[is_pcg, 'mean_beta'], blk_df.loc[is_pcg, 'TC_grassberger'], s=22, alpha=0.78, color='#b2182b', label=f'Polycomb/Biv ({int(is_pcg.sum())})')
            ax.scatter(blk_df.loc[is_act, 'mean_beta'], blk_df.loc[is_act, 'TC_grassberger'], s=34, alpha=0.92, color='#2166ac', marker='D', label=f'1_TssA ({int(is_act.sum())})')
            ax.legend(loc='upper right', frameon=True, framealpha=0.9)
        ax.set_xlim(0.0, 1.0)
        ax.set_title('B. Block-Level TC vs. Marginal Methylation β', pad=6, fontweight='bold')
        ax.set_xlabel('Block mean methylation β')
        ax.set_ylabel('Total correlation TC (Grassberger bits)')
        ax.grid(color='#f0f0f0', lw=0.6)

        # C: R1 chromatin contrasts (unadjusted & marginal_matched)
        ax = axes[1, 0]
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        if ct_df is not None:
            g = ct_df[ct_df['estimator'] == 'grassberger']
            pairs = list(dict.fromkeys(zip(g['contrast'], g['design'])))
            ys_c = np.arange(len(pairs))[::-1]
            for idx, (cn, dsgn) in enumerate(pairs):
                sub = g[(g['contrast'] == cn) & (g['design'] == dsgn)].set_index('quantity')
                for qk, off, col, mkr, qlab in (('H_joint', 0.16, '#2166ac', 'o', 'ΔH_joint'), ('TC', -0.16, '#1b7837', '^', 'ΔTC')):
                    if qk not in sub.index:
                        continue
                    r = sub.loc[qk]
                    ax.plot([float(r['ci_low']), float(r['ci_high'])], [ys_c[idx] + off, ys_c[idx] + off], color=col, lw=1.7)
                    ax.scatter([float(r['diff'])], [ys_c[idx] + off], color=col, marker=mkr, s=36, label=qlab if idx == 0 else None, zorder=3)
            ax.set_yticks(ys_c)
            ax.set_yticklabels([f'{cn}\n({dsgn})' for cn, dsgn in pairs], fontsize=7.0)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc='best', frameon=True, framealpha=0.9)
        ax.set_title('C. Claim R1 Contrasts (Polycomb − 1_TssA)', pad=6, fontweight='bold')
        ax.set_xlabel('Difference in Grassberger bits (95% CI)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

        # D: DNMT3A Mut vs WT paired contrasts
        ax = axes[1, 1]
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        if gn_df is not None:
            states = list(dict.fromkeys(gn_df['state'].astype(str).tolist()))
            ys_g = np.arange(len(states))[::-1]
            for idx, st in enumerate(states):
                sub = gn_df[gn_df['state'] == st].set_index('quantity')
                for qk, off, col, mkr, qlab in (
                    ('H_joint_grassberger', 0.16, '#2166ac', 'o', 'ΔH_joint'),
                    ('TC_grassberger', -0.16, '#1b7837', '^', 'ΔTC'),
                ):
                    if qk not in sub.index:
                        continue
                    r = sub.loc[qk]
                    ax.plot([float(r['ci_low']), float(r['ci_high'])], [ys_g[idx] + off, ys_g[idx] + off], color=col, lw=1.7)
                    ax.scatter([float(r['diff_mut_minus_wt'])], [ys_g[idx] + off], color=col, marker=mkr, s=36,
                               label=qlab if idx == 0 else None, zorder=3)
            ax.set_yticks(ys_g)
            ax.set_yticklabels(states, fontsize=7.5)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc='best', frameon=True, framealpha=0.9)
        ax.set_title('D. DNMT3A R882 Mutant vs. WT Paired Blocks (d=10)', pad=6, fontweight='bold')
        ax.set_xlabel('Mut − WT (Grassberger bits, 95% CI)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

        fig.suptitle(f'{dataset} ({pop}, {assembly}) — Single-Cell RRBS Joint Molecular Organization (R1/R2)',
                     y=1.01, fontsize=11.0, fontweight='bold')
        fig.text(0.5, -0.02, SEQ_GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
        fig.tight_layout()
        stem_name = 'seq_fig1_scrrbs_joint_organization'
        caption = (f'Layer 1 single-cell RRBS joint-organization analysis for {dataset} ({man.get("n_cells", 0)} cells, '
                   f'{man.get("n_blocks_all", 0):,} consecutive 5-CpG blocks at d={man.get("target_depth_all")}): '
                   '(A) chromatin-state H_joint and TC; (B) block-level TC vs. marginal β; '
                   '(C) Claim R1 contrasts; (D) DNMT3A R882 Mut vs. WT paired block contrasts.')

    elif kind == 'longitudinal_wgbs':
        dn = _read_csv_safe(sdir / 'donor_longitudinal.csv')
        dp = _read_csv_safe(sdir / 'direction_profile.csv')
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5))

        # A: Per-donor D_raw vs read_var_delta and D_corr
        ax = axes[0]
        if dn is not None:
            x = np.arange(len(dn))
            ax.bar(x - 0.18, dn['D_long_raw'].to_numpy() * 1e4, width=0.35, color='#2166ac', alpha=0.85, label='Raw D_long')
            ax.bar(x + 0.18, dn['read_var_delta'].to_numpy() * 1e4, width=0.35, color='#d95f02', alpha=0.82, label='Expected binomial noise v_Δ')
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r.donor_id}\n({int(r.age_young)}→{int(r.age_old)})" for r in dn.itertuples(index=False)], fontsize=6.0, rotation=38, ha='right')
            ax.legend(loc='lower right', frameon=True, framealpha=0.9)
        ax.set_title('A. Within-Person Raw D vs. Binomial Read Noise', pad=6, fontweight='bold')
        ax.set_ylabel('Mean squared shift (10⁻⁴ β²)')
        ax.grid(axis='y', color='#f0f0f0', lw=0.6)

        # B: Per-donor noise-corrected D_corr and equal-depth Delta H_within
        ax = axes[1]
        ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
        if dn is not None:
            x = np.arange(len(dn))
            dc = dn['D_long_corr'].to_numpy() * 1e4
            cols = ['#b2182b' if v > 0 else '#2166ac' for v in dc]
            ax.bar(x, dc, width=0.55, color=cols, alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels([str(r.donor_id) for r in dn.itertuples(index=False)], fontsize=6.8, rotation=30, ha='right')
        ax.set_title('B. Noise-Corrected Within-Person D_corr', pad=6, fontweight='bold')
        ax.set_ylabel('D_long_corr (10⁻⁴ β²)')
        ax.grid(axis='y', color='#f0f0f0', lw=0.6)

        # C: Midpoint-q longitudinal vs cross-sectional direction profile
        ax = axes[2]
        ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
        ax.axvline(0.5, color='#555555', lw=0.9, ls='--')
        if dp is not None:
            dp = dp.sort_values('q_mean')
            qm = dp['q_mean'].to_numpy(dtype=np.float64)
            ax.fill_between(qm, dp['long_ci_low'].to_numpy() * 1e3, dp['long_ci_high'].to_numpy() * 1e3, color='#2166ac', alpha=0.16, lw=0)
            ax.plot(qm, dp['long_slope_per_decade'].to_numpy() * 1e3, color='#2166ac', lw=2.0, marker='o', markersize=3.8, label='Longitudinal (95% CI)')
            ax.plot(qm, dp['xsec_young_slope_per_decade'].to_numpy() * 1e3, color='#b2182b', lw=1.5, ls='--', marker='s', markersize=3.4, label='Cross-sectional baseline')
            ax.legend(loc='best', frameon=True, framealpha=0.9)
        ax.set_xlim(0.0, 1.0)
        ax.set_title('C. Longitudinal vs. Cross-Sectional Direction', pad=6, fontweight='bold')
        ax.set_xlabel('Midpoint methylation q')
        ax.set_ylabel('Mean age slope (10⁻³ β / decade)')
        ax.grid(color='#f0f0f0', lw=0.6)

        fig.suptitle(f'{dataset} ({pop}, {assembly}) — Longitudinal Within-Person Sperm WGBS (Guardrail #6)',
                     y=1.03, fontsize=11.0, fontweight='bold')
        fig.text(0.5, -0.04, SEQ_GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
        fig.tight_layout()
        stem_name = 'seq_fig1_longitudinal_sperm'
        s = man.get('summary') or {}
        caption = (f'Layer 1 within-person longitudinal WGBS analysis for {dataset} ({s.get("n_donors")} men, {s.get("n_cpg", 0):,} CpGs): '
                   '(A) per-donor raw departure vs. binomial read variance; (B) noise-corrected D_long_corr per donor; '
                   '(C) 20-bin midpoint-q longitudinal vs. cross-sectional baseline direction profiles.')

    elif kind == 'count_group_errbs':
        rg = _read_csv_safe(sdir / 'regions.csv')
        dp = _read_csv_safe(sdir / 'direction_profile.csv')
        ct = _read_csv_safe(sdir / 'contrasts.csv')
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))

        # A: D_corr and B_c across chromatin regions
        ax = axes[0]
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        if rg is not None:
            sub = rg.sort_values('D_corr', ascending=True)
            ys = np.arange(len(sub))
            ax.plot([sub['D_corr_ci_low'].to_numpy() * 1e4, sub['D_corr_ci_high'].to_numpy() * 1e4], [ys + 0.14, ys + 0.14], color='#2166ac', lw=1.6)
            ax.scatter(sub['D_corr'].to_numpy() * 1e4, ys + 0.14, color='#2166ac', s=32, label='D_corr', zorder=3)
            ax.plot([sub['B_c_ci_low'].to_numpy() * 1e4, sub['B_c_ci_high'].to_numpy() * 1e4], [ys - 0.14, ys - 0.14], color='#762a83', lw=1.5)
            ax.scatter(sub['B_c'].to_numpy() * 1e4, ys - 0.14, color='#762a83', marker='D', s=28, label='Systematic B_c', zorder=3)
            ax.set_yticks(ys)
            ax.set_yticklabels([f'{r.region} ({int(r.n_cpg)//1000}k)' for r in sub.itertuples(index=False)], fontsize=7.2)
            ax.legend(loc='lower right', frameon=True, framealpha=0.9)
        ax.set_title('A. Noise-Corrected Departure D_corr & Drift B_c', pad=6, fontweight='bold')
        ax.set_xlabel('10⁻⁴ β² (95% U-stat CI)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

        # B: Equal-depth Delta H_within across regions
        ax = axes[1]
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        if rg is not None:
            sub = rg.sort_values('D_corr', ascending=True)
            ys = np.arange(len(sub))
            ax.plot([sub['delta_H_within_eq_ci_low'].to_numpy() * 1e3, sub['delta_H_within_eq_ci_high'].to_numpy() * 1e3], [ys, ys], color='#1b7837', lw=1.7)
            ax.scatter(sub['delta_H_within_eq'].to_numpy() * 1e3, ys, color='#1b7837', s=34, zorder=3)
            ax.set_yticks(ys)
            ax.set_yticklabels(['' for _ in ys])
        ax.set_title('B. Equal-Depth Within-Donor ΔH (d=10)', pad=6, fontweight='bold')
        ax.set_xlabel('ΔH_within (10⁻³ bits, 95% CI)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

        # C: 20-bin direction profile + C4 note
        ax = axes[2]
        ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
        ax.axvline(0.5, color='#555555', lw=0.9, ls='--')
        if dp is not None:
            for st_name, col, ls in (('All', '#222222', '-'), ('Island', '#1b7837', '--'), ('NonIsland', '#d95f02', '-.')):
                sub = dp[dp['stratum'] == st_name].sort_values('q_mean')
                if sub.empty:
                    continue
                qm = sub['q_mean'].to_numpy(dtype=np.float64)
                if st_name == 'All':
                    ax.fill_between(qm, sub['ci_low'].to_numpy() * 1e3, sub['ci_high'].to_numpy() * 1e3, color='#222222', alpha=0.14, lw=0)
                ax.plot(qm, sub['mean_shift'].to_numpy() * 1e3, color=col, ls=ls, lw=1.7, label=st_name)
            ax.legend(loc='best', frameon=True, framealpha=0.9)
        if ct is not None:
            c4_r = ct[ct['claim'] == 'C4']
            if not c4_r.empty:
                r = c4_r.iloc[0]
                ax.text(0.02, 0.97, f"C4 (4-bin q<0.2):\n{float(r['estimate'])*1e3:+.2f} [{float(r['ci_low'])*1e3:+.2f}, {float(r['ci_high'])*1e3:+.2f}]×10⁻³\n(p={float(r['p_value']):.3f})",
                        transform=ax.transAxes, ha='left', va='top', fontsize=6.8,
                        bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.92})
        ax.set_xlim(0.0, 1.0)
        ax.set_title('C. Midpoint-q Aged − Young Shift Profile', pad=6, fontweight='bold')
        ax.set_xlabel('Midpoint methylation q')
        ax.set_ylabel('Mean Aged − Young shift (10⁻³ β)')
        ax.grid(color='#f0f0f0', lw=0.6)

        fig.suptitle(f'{dataset} ({pop}, {assembly}) — Count-Preserving Human HSC ERRBS ({man.get("n_young")}Y vs. {man.get("n_old")}O)',
                     y=1.03, fontsize=11.0, fontweight='bold')
        fig.text(0.5, -0.04, SEQ_GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
        fig.tight_layout()
        stem_name = 'seq_fig1_hsc_errbs'
        caption = (f'Layer 1 count-preserving ERRBS analysis for {dataset} ({man.get("n_young")} Young vs. {man.get("n_old")} Aged HSCs, '
                   f'{man.get("n_cpg", 0):,} common CpGs): (A) noise-corrected compartment departure D_corr and drift B_c; '
                   '(B) equal-depth within-donor entropy change; (C) 20-bin midpoint-q shift profile and 4-bin q-stratified C4 contrast.')

    elif kind == 'count_continuous_padlock':
        dn = _read_csv_safe(sdir / 'donor_table.csv')
        sl = _read_csv_safe(sdir / 'slopes.csv')
        ra = _read_csv_safe(sdir / 'replicate_audit.csv')
        cp = _read_csv_safe(sdir / 'cg_ca_coupling.csv')
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))

        # A: Donor D_corr vs age (All CGs)
        ax = axes[0, 0]
        if dn is not None:
            sub = dn[dn['region'] == 'All'].copy()
            d_val = sub['D_corr'].to_numpy(dtype=np.float64) * 1e4
            t_val = sub['time'].to_numpy(dtype=np.float64)
            med = float(np.nanmedian(d_val))
            hi = d_val > 4.0 * max(med, 1.0)
            ax.scatter(t_val[~hi], d_val[~hi], color='#2166ac', s=26, alpha=0.8, label=f'Bulk donors (n={int((~hi).sum())}, med={med:.0f})')
            if hi.any():
                ax.scatter(t_val[hi], d_val[hi], color='#c51b7d', marker='^', s=36, label=f'Heavy-tail >4× med (n={int(hi.sum())})')
            ax.axhline(med, color='#2166ac', ls='--', lw=0.9, alpha=0.65)
            ax.legend(loc='upper right', frameon=True, framealpha=0.9)
        ax.set_title('A. Donor-Level Noise-Corrected Departure D_corr', pad=6, fontweight='bold')
        ax.set_xlabel('Donor age (years)')
        ax.set_ylabel('D_corr (10⁻⁴ β²)')
        ax.grid(color='#f0f0f0', lw=0.6)

        # B: Compartment D_corr slopes (adjusted & unadjusted, one tick per region)
        ax = axes[0, 1]
        ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
        if sl is not None:
            sub = sl[(sl['outcome'] == 'D_corr') & (sl['region'] != 'PRC2_Strong_minus_Active_TSS')].copy()
            regs = list(dict.fromkeys(sub['region'].astype(str).tolist()))
            ys_s = np.arange(len(regs))[::-1]
            has_model = 'model' in sub.columns
            if has_model:
                for mod, off, col, mkr, lab in (
                    ('adjusted', 0.15, '#2166ac', 'o', 'Adjusted (HC3)'),
                    ('unadjusted', -0.15, '#888888', 's', 'Unadjusted (HC3)'),
                ):
                    ms = sub[sub['model'] == mod].set_index('region')
                    for idx, reg in enumerate(regs):
                        if reg not in ms.index:
                            continue
                        r = ms.loc[reg]
                        ax.plot([float(r['ci_low']) * 1e4, float(r['ci_high']) * 1e4], [ys_s[idx] + off, ys_s[idx] + off], color=col, lw=1.6)
                        ax.scatter([float(r['slope_per_decade']) * 1e4], [ys_s[idx] + off], color=col, marker=mkr, s=32,
                                   edgecolor='white', lw=0.4, label=lab if idx == 0 else None, zorder=3)
            else:
                for idx, r in enumerate(sub.itertuples(index=False)):
                    ax.plot([float(r.ci_low) * 1e4, float(r.ci_high) * 1e4], [ys_s[idx], ys_s[idx]], color='#2166ac', lw=1.6)
                    ax.scatter([float(r.slope_per_decade) * 1e4], [ys_s[idx]], color='#2166ac', s=32, zorder=3)
            ax.set_yticks(ys_s)
            ax.set_yticklabels(regs, fontsize=7.4)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc='lower left', frameon=True, framealpha=0.92)
        ax.set_title('B. Compartment D_corr Age Slopes (HC3)', pad=6, fontweight='bold')
        ax.set_xlabel('D_corr slope (10⁻⁴ β² / decade, 95% CI)')
        ax.grid(axis='x', color='#f0f0f0', lw=0.6)

        # C: Replicate technical variance audit by stratum (30 pairs)
        ax = axes[1, 0]
        if ra is not None:
            type_cols = {'Sequencing replicate': '#1b7837', 'Sample replicate': '#d95f02', 'Technical replicate': '#b2182b'}
            for rtype, col in type_cols.items():
                sub = ra[ra['replicate_type'] == rtype]
                if sub.empty:
                    continue
                ax.scatter(sub['binomial_expected_msd'] * 1e4, sub['empirical_msd'] * 1e4,
                           color=col, s=38, alpha=0.85, edgecolor='white', lw=0.4,
                           label=f"{rtype} (n={len(sub)}, med {sub['ratio_emp_to_binom'].median():.1f}×)")
            lim_max = max(float(ra['binomial_expected_msd'].max()) * 1e4 * 1.2, 25.0)
            ax.plot([0, lim_max], [0, lim_max], color='#555555', ls='--', lw=0.9, label='1:1 pure binomial')
            ax.legend(loc='upper left', frameon=True, framealpha=0.9, fontsize=6.8)
        ax.set_title('C. Replicate Variance Audit (Empirical vs. Binomial MSD)', pad=6, fontweight='bold')
        ax.set_xlabel('Binomial expected MSD (10⁻⁴ β²)')
        ax.set_ylabel('Empirical replicate MSD (10⁻⁴ β²)')
        ax.grid(color='#f0f0f0', lw=0.6)

        # D: Autosomal 100-bp CG-CA coupling slope vs age across 106 donors
        ax = axes[1, 1]
        if cp is not None:
            t_c = cp['time'].to_numpy(dtype=np.float64)
            s_c = cp['slope'].to_numpy(dtype=np.float64)
            ok = np.isfinite(t_c) & np.isfinite(s_c)
            ax.scatter(t_c[ok], s_c[ok], color='#762a83', s=24, alpha=0.75, edgecolor='white', lw=0.3)
            if ok.sum() >= 3:
                coef = np.polyfit(t_c[ok], s_c[ok], 1)
                tx = np.linspace(t_c[ok].min(), t_c[ok].max(), 50)
                ax.plot(tx, coef[0] * tx + coef[1], color='#762a83', lw=1.7)
            cc_m = man.get('cg_ca_coupling_summary') or man.get('cg_ca_coupling') or {}
            hc3 = cc_m.get('hc3_slope_adjusted') or cc_m.get('hc3_slope_unadjusted') or {}
            n_don = int(cc_m.get('n_donors', ok.sum()))
            med_win = cc_m.get('median_n_windows', cc_m.get('median_windows_per_donor', 0))
            mean_sl = float(cc_m.get('mean_coupling_slope', float(np.nanmean(s_c[ok])) if ok.any() else np.nan))
            mean_rho = float(cc_m.get('mean_spearman_beta', np.nan))
            hc3_sl = float(hc3.get('slope_per_decade', cc_m.get('hc3_age_slope_per_decade', np.nan)))
            hc3_p = float(hc3.get('p_value', cc_m.get('hc3_age_p_value', np.nan)))
            ax.text(0.03, 0.96, f"n={n_don} donors, med {int(round(float(med_win))):,} tiles\n"
                                f"mean slope={mean_sl:+.3f} (ρ_β={mean_rho:+.3f})\n"
                                f"HC3 adj age slope={hc3_sl:+.4f}/dec (p={hc3_p:.2f})",
                    transform=ax.transAxes, ha='left', va='top', fontsize=6.9,
                    bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.92})
        ax.set_title('D. Autosomal 100-bp CG–CA Coupling vs. Age', pad=6, fontweight='bold')
        ax.set_xlabel('Donor age (years)')
        ax.set_ylabel('Donor CG–CA M-value coupling slope')
        ax.grid(color='#f0f0f0', lw=0.6)

        fig.suptitle(f'{dataset} ({pop}, {assembly}) — NeuN+ Padlock Sequencing, Replicate Audit & CG–CA Coupling',
                     y=1.01, fontsize=11.0, fontweight='bold')
        fig.text(0.5, -0.02, SEQ_GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
        fig.tight_layout()
        stem_name = 'seq_fig1_neun_padlock'
        n_bio = int(man.get('n_bio_donors', man.get('n_unique_biological_donors', 0)))
        caption = (f'Layer 1 targeted NeuN+ padlock sequencing analysis for {dataset} ({n_bio} biological donors, '
                   f'{man.get("n_cpg", 0):,} common autosomal CGs): (A) donor-level D_corr vs. age; '
                   '(B) adjusted & unadjusted compartment D_corr slopes; (C) 30-pair stratified replicate variance audit; '
                   '(D) donor-level 100-bp autosomal CG–CA coupling slope vs. age.')
    else:
        raise ValueError(f'Unsupported sequencing study kind {kind!r} in {seq_id}')

    rec = _save_fig_with_legend(
        fig, fig_dir / stem_name,
        title=f'{dataset}:{pop} — {kind}',
        caption=caption,
        roots=roots,
        metadata={'seq_id': seq_id, 'kind': kind, 'dataset': dataset, 'assembly': assembly},
    )
    prov = {
        'schema': 'itoa-study-figures/1',
        'layer': 'layer1_dataset_study',
        'kind': kind,
        'study_id': seq_id,
        'dataset': dataset,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output_dir': portable_path(fig_dir, roots),
        'figures': [rec],
    }
    write_json_strict(fig_dir / 'FIGURE_PROVENANCE.json', prov)
    return prov


# --------------------------------------------------------------------------- Master batch driver
def build_all_study_figures(
    *,
    paths: PathConfig | None = None,
    study_ids: list[str] | None = None,
    kinds: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build Layer 1 per-dataset figures across all completed adult, paired, developmental, and sequencing studies."""
    paths = paths or load_paths()
    wanted_kinds = set(kinds) if kinds else {'adult', 'paired', 'developmental', 'sequencing'}
    wanted_ids = set(study_ids) if study_ids else None
    built: list[dict[str, Any]] = []

    if 'adult' in wanted_kinds:
        sroot = paths.results_root / 'studies'
        if sroot.is_dir():
            for p in sorted(sroot.glob('*/study_manifest.json')):
                sid = p.parent.name
                if wanted_ids is None or sid in wanted_ids:
                    built.append(build_adult_study_figures(sid, paths=paths, overwrite=overwrite))
    if 'paired' in wanted_kinds:
        proot = paths.results_root / 'paired'
        if proot.is_dir():
            for p in sorted(proot.glob('*/paired_manifest.json')):
                pid = p.parent.name
                if wanted_ids is None or pid in wanted_ids:
                    built.append(build_paired_study_figures(pid, paths=paths, overwrite=overwrite))
    if 'developmental' in wanted_kinds:
        droot = paths.results_root / 'developmental'
        if droot.is_dir():
            for p in sorted(droot.glob('*/developmental_manifest.json')):
                did = p.parent.name
                if wanted_ids is None or did in wanted_ids:
                    built.append(build_developmental_study_figures(did, paths=paths, overwrite=overwrite))
    if 'sequencing' in wanted_kinds:
        qroot = paths.results_root / 'sequencing'
        if qroot.is_dir():
            for p in sorted(qroot.glob('*/sequencing_manifest.json')):
                qid = p.parent.name
                if wanted_ids is None or qid in wanted_ids:
                    built.append(build_sequencing_study_figures(qid, paths=paths, overwrite=overwrite))

    total_figs = sum(len(b['figures']) for b in built)
    return {
        'n_studies': len(built),
        'n_figures': total_figs,
        'studies': built,
    }
