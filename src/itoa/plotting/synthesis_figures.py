"""Reproducible cross-study ITOA synthesis figure builder (I/O and plotting only).

Reads strictly aggregate outputs under ``results/studies/``, ``results/paired/``, ``results/developmental/``,
``results/xc/``, and ``results/sequencing/`` (never raw beta matrices or participant-level rows) and writes
publication-grade synthesis figures (300 DPI PNG + vector SVG) plus tracked ``FIGURE_LEGENDS.md`` and
``FIGURE_PROVENANCE.json`` into ``results/studies/figures/``.

Every figure visibly separates ``prespecified_replication`` from ``exploratory`` studies and embeds
the framework interpretation boundaries.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..paths import PathConfig, load_paths
from ..provenance import portable_path, write_json_strict

VERDICT_COLORS = {
    'replicated': '#1b7837',
    'attenuated_or_null': '#d95f02',
    'contradicted': '#c51b7d',
    'uninformative': '#636363',
    'blocked': '#969696',
    'not_estimable': '#bdbdbd',
}

GUARDRAIL_FOOTER = (
    'Interpretation notes: Reference mismatch != damage; between-individual s^2 != cell-to-cell noise; '
    'cross-sectional slope != transition rate; prespecified_replication strictly separated from exploratory.'
)


def _short_label(study_id: str, pop: str, standing: str) -> str:
    prefix = study_id.split('_')[0].upper()
    tag = ' [exp]' if standing == 'exploratory' else ''
    return f'{prefix} {pop}{tag}'


def _setup_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.titlesize': 9.5,
        'axes.labelsize': 8.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })


def _save_fig(fig: plt.Figure, stem: Path) -> tuple[Path, Path]:
    png = stem.with_suffix('.png')
    svg = stem.with_suffix('.svg')
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(svg, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return png, svg


def _plot_tier1_forest(ledger_df: pd.DataFrame, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 1: Cross-study Tier 1 forest plot across all completed populations."""
    panels = [
        ('G1', 'dD', 'G1: Total Departure ΔD\n(10⁻⁴ β²)', 4.82),
        ('G2/G3', 'dBc', 'G2/G3: Systematic Drift ΔBc\n(10⁻⁴ β²)', 0.36),
        ('G2', 'ds2', 'G2: Dispersion Δs²\n(10⁻⁴ β²)', 4.46),
        ('E1/E3', 'dI', 'E1/E3: Sample Info ΔI(M;S)\n(10⁻³ bits/CpG)', 1.64),
        ('C3_compartment', 'prc2_minus_tssa_distortion_slope', 'C3_comp: PRC2 − TssA\n(10⁻⁴ β²/decade)', None),
        ('E4', 'within_donor_entropy_slope', 'E4: Within-Donor Entropy\n(10⁻³ bits/decade)', 0.0),
    ]
    t1 = ledger_df[ledger_df['tier'] == 'tier1'].copy()
    # Canonical row ordering: prespecified_replication first, then exploratory
    pop_keys = (
        t1[['standing', 'study_id', 'population']]
        .drop_duplicates()
        .assign(_r=lambda d: d['standing'].map({'prespecified_replication': 0, 'exploratory': 1}).fillna(2))
        .sort_values(['_r', 'study_id', 'population'])
    )
    rows = list(pop_keys[['standing', 'study_id', 'population']].itertuples(index=False, name=None))
    n_rows = len(rows)
    n_pre = sum(1 for st, _, _ in rows if st == 'prespecified_replication')
    labels = [_short_label(sid, pop, st) for st, sid, pop in rows]
    y_pos = np.arange(n_rows)[::-1]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, max(5.8, 0.34 * n_rows + 2.4)), sharey=True)
    axes_flat = axes.ravel()

    for ax, (claim, estimand, title, bench) in zip(axes_flat, panels):
        sub = t1[(t1['claim'] == claim) & (t1['estimand'] == estimand)]
        lookup = {(r.study_id, r.population): r for r in sub.itertuples(index=False)}
        ax.axvline(0.0, color='#999999', lw=0.8, ls=':', zorder=1)
        if bench is not None and bench != 0.0:
            ax.axvline(bench, color='#2166ac', lw=1.1, ls='--', alpha=0.8, zorder=1, label=f'MESA ({bench:g})')
        if 0 < n_pre < n_rows:
            ax.axhline(y_pos[n_pre - 1] - 0.5, color='#222222', lw=0.9, ls='-', alpha=0.5)

        for idx, (st, sid, pop) in enumerate(rows):
            r = lookup.get((sid, pop))
            if r is None or not np.isfinite(r.estimate):
                continue
            y = y_pos[idx]
            col = VERDICT_COLORS.get(str(r.verdict), '#636363')
            mkr = 'o' if st == 'prespecified_replication' else 's'
            if np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
                ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=1.5, zorder=2)
            ax.scatter([r.estimate], [y], color=col, marker=mkr, s=30, edgecolor='white', linewidth=0.45, zorder=3)

        ax.set_title(title, pad=6)
        ax.set_ylim(-0.75, n_rows - 0.25)
        ax.grid(axis='x', color='#eeeeee', lw=0.6)
        if bench is not None and bench != 0.0:
            ax.legend(loc='lower right', frameon=True, framealpha=0.85, borderpad=0.3)

    for r_i in range(2):
        axes[r_i, 0].set_yticks(y_pos)
        axes[r_i, 0].set_yticklabels(labels, fontsize=7.0 if n_rows > 20 else 7.5)

    # Legend for verdicts
    handles = [
        plt.Line2D([0], [0], marker='o', color=VERDICT_COLORS[v], ls='-', lw=1.5, markersize=6,
                   label='blocked (TABLES.md)' if v == 'blocked' else v.replace('_', ' '))
        for v in ('replicated', 'attenuated_or_null', 'contradicted', 'uninformative', 'blocked')
    ]
    handles += [
        plt.Line2D([0], [0], marker='o', color='#333333', ls='none', markersize=6, label='prespecified_replication'),
        plt.Line2D([0], [0], marker='s', color='#333333', ls='none', markersize=6, label='exploratory [exp]'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle('Figure 1. Cross-Study Tier 1 Framework & Compartment Claims (All Completed Studies)', y=0.998, fontsize=11.5, fontweight='bold')
    fig.text(0.5, 0.004, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout(rect=(0.0, 0.018, 1.0, 0.962))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_populations': n_rows, 'n_prespecified': n_pre, 'n_exploratory': n_rows - n_pre}


def _plot_direction_profiles(ledger: dict, studies_dir: Path, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 2: Lineage-stratified 20-bin Direction Profile (D1/D2) across all completed populations."""
    entries = []
    for s in ledger['studies']:
        sid, st, pops = s['id'], s['standing'], s['populations']
        for pop in pops:
            pdir = (studies_dir / sid / pop) if len(pops) > 1 else (studies_dir / sid)
            dp_path = pdir / 'tier2' / 'direction_profile.csv'
            ds_path = pdir / 'tier2' / 'direction_summary.csv'
            if dp_path.is_file():
                dp = pd.read_csv(dp_path)
                q_star = np.nan
                if ds_path.is_file():
                    ds = pd.read_csv(ds_path)
                    sub = ds[ds['metric'] == 'zero_crossing_q']
                    if not sub.empty:
                        q_star = float(sub.iloc[0]['estimate'])
                entries.append((st, sid, pop, dp, q_star))

    n = len(entries)
    ncols = 5 if n > 20 else 4
    nrows = max(1, int(np.ceil(n / ncols)))
    fig_w = 15.8 if ncols == 5 else 13.6
    fig_h = (2.45 if ncols == 5 else 2.75) * nrows + 1.3
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharex=True)
    axes_flat = np.atleast_1d(axes).ravel()

    stratum_styles = {
        'All': ('#222222', '-', 1.7),
        'Island': ('#1b7837', '--', 1.3),
        'NonIsland': ('#d95f02', '-.', 1.3),
    }

    for idx, (st, sid, pop, dp, q_star) in enumerate(entries):
        ax = axes_flat[idx]
        ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
        ax.axvline(0.5, color='#555555', lw=0.9, ls='--', alpha=0.7)
        ax.axvline(0.114, color='#2166ac', lw=0.9, ls=':', alpha=0.85)
        slope_col = 'mean_slope_per_decade' if 'mean_slope_per_decade' in dp.columns else 'mean_slope'
        for sname, (col, ls, lw) in stratum_styles.items():
            sub = dp[dp['stratum'] == sname].sort_values('q_mean')
            if sub.empty:
                continue
            y_val = sub[slope_col].to_numpy(dtype=np.float64) * 1e3
            ax.plot(sub['q_mean'], y_val, color=col, ls=ls, lw=lw, label=sname)
            if sname == 'All' and 'ci_low' in sub.columns and 'ci_high' in sub.columns:
                ax.fill_between(
                    sub['q_mean'],
                    sub['ci_low'].to_numpy(dtype=np.float64) * 1e3,
                    sub['ci_high'].to_numpy(dtype=np.float64) * 1e3,
                    color=col, alpha=0.14, linewidth=0,
                )
        q_txt = f'q*={q_star:.2f}' if np.isfinite(q_star) else 'q*=n/a'
        ax.set_title(f'{_short_label(sid, pop, st)} ({q_txt})', fontsize=8.5, pad=4)
        ax.set_xlim(0.0, 1.0)
        ax.grid(color='#f0f0f0', lw=0.5)
        if idx % ncols == 0:
            ax.set_ylabel('Mean slope\n(10⁻³ β / decade)')
        if idx >= n - ncols:
            ax.set_xlabel('Baseline youthful q_ref')

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis('off')

    handles = [
        plt.Line2D([0], [0], color='#222222', ls='-', lw=1.7, label='All CpGs (95% CI)'),
        plt.Line2D([0], [0], color='#1b7837', ls='--', lw=1.4, label='CpG Island'),
        plt.Line2D([0], [0], color='#d95f02', ls='-.', lw=1.4, label='Non-Island'),
        plt.Line2D([0], [0], color='#555555', ls='--', lw=0.9, label='Symmetric drift null (q=0.5)'),
        plt.Line2D([0], [0], color='#2166ac', ls=':', lw=1.1, label='MESA monocyte q* (0.114)'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle('Figure 2. Baseline-Stratified Direction Profiles (D1 / D2) Across Cell Lineages', y=0.998, fontsize=11.5, fontweight='bold')
    fig.text(0.5, 0.004, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout(rect=(0.0, 0.015, 1.0, 0.968))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_panels': n}


def _plot_functional_crossover(ledger_df: pd.DataFrame, studies_dir: Path, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 3: Matched-control Category Contrasts (C2, C3, C4, C6) and S1 Component Crossover."""
    t2 = ledger_df[ledger_df['tier'] == 'tier2'].copy()
    pop_keys = (
        t2[['standing', 'study_id', 'population']]
        .drop_duplicates()
        .assign(_r=lambda d: d['standing'].map({'prespecified_replication': 0, 'exploratory': 1}).fillna(2))
        .sort_values(['_r', 'study_id', 'population'])
    )
    rows = list(pop_keys[['standing', 'study_id', 'population']].itertuples(index=False, name=None))
    n_rows = len(rows)
    n_pre = sum(1 for st, _, _ in rows if st == 'prespecified_replication')
    labels = [_short_label(sid, pop, st) for st, sid, pop in rows]
    y_pos = np.arange(n_rows)[::-1]

    fig, axes = plt.subplots(2, 3, figsize=(17.4, max(7.2, 0.38 * n_rows + 3.2)))

    def _draw_multi_forest(ax, specs, title, xlabel, bench_lines=(), show_ylabels=True):
        ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
        for bval, blab, bcol in bench_lines:
            ax.axvline(bval, color=bcol, lw=1.0, ls='--', alpha=0.75, label=blab)
        if 0 < n_pre < n_rows:
            ax.axhline(y_pos[n_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
        offsets = np.linspace(-0.22, 0.22, len(specs)) if len(specs) > 1 else [0.0]
        for off, (claim, est_key, lab, col) in zip(offsets, specs):
            sub = t2[(t2['claim'] == claim) & (t2['estimand'] == est_key)]
            lk = {(r.study_id, r.population): r for r in sub.itertuples(index=False)}
            first = True
            for idx, (st, sid, pop) in enumerate(rows):
                r = lk.get((sid, pop))
                if r is None or not np.isfinite(r.estimate):
                    continue
                y = y_pos[idx] + off
                mkr = 'o' if st == 'prespecified_replication' else 's'
                if np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
                    ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=1.35, alpha=0.9)
                ax.scatter([r.estimate], [y], color=col, marker=mkr, s=24, edgecolor='white', lw=0.4,
                           label=lab if first else None, zorder=3)
                first = False
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if show_ylabels else ['' for _ in labels], fontsize=6.9 if n_rows > 20 else 7.5)
        ax.set_ylim(-0.75, n_rows - 0.25)
        ax.set_title(title, pad=6)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', color='#eeeeee', lw=0.6)
        ax.legend(loc='best', frameon=True, framealpha=0.85, fontsize=6.8)

    # Panel A: C2 Clock systematic drift excess
    _draw_multi_forest(
        axes[0, 0],
        [
            ('C2', 'hannum', 'CLK_Hannum', '#2166ac'),
            ('C2', 'horvath', 'CLK_Horvath1', '#1b7837'),
            ('C2', 'CLK_PhenoAge_delta_Bc', 'CLK_PhenoAge', '#762a83'),
        ],
        'A. C2: Clock Systematic Drift Excess (ΔBc)',
        'Matched-control ΔBc excess (10⁻⁵ β²)',
        bench_lines=[(186.0, 'MESA Hannum (186)', '#2166ac')],
        show_ylabels=True,
    )

    # Panel B: C3 ESC Polycomb dispersion excess
    _draw_multi_forest(
        axes[0, 1],
        [
            ('C3', 'prc2_esc', 'PC_PRC2_ESC', '#b2182b'),
            ('C3', 'biv_esc', 'BIV_ESC', '#ef8a62'),
        ],
        'B. C3: ESC Polycomb/Bivalent Dispersion Excess (Δs²)',
        'Matched-control Δs² excess (10⁻⁵ β²)',
        bench_lines=[(29.3, 'MESA PRC2 (29.3)', '#b2182b'), (23.0, 'MESA Biv (23.0)', '#ef8a62')],
        show_ylabels=False,
    )

    # Panel C: C4 Low-q Polycomb relative hypermethylation
    _draw_multi_forest(
        axes[0, 2],
        [
            ('C4', 'PC_PRC2_ESC_lowq_hypermethylation', 'PC_PRC2_ESC (q<0.2)', '#b2182b'),
            ('C4', 'BIV_ESC_lowq_hypermethylation', 'BIV_ESC (q<0.2)', '#ef8a62'),
        ],
        'C. C4: Polycomb Relative Hypermethylation at q < 0.2',
        'Matched-control signed-slope excess (10⁻³ β / decade)',
        show_ylabels=False,
    )

    # Panel D: C6 Active regulatory protection (TssA, Enh, Tx)
    _draw_multi_forest(
        axes[1, 0],
        [
            ('C6', 'tssa', 'REG_TssA_own', '#1b7837'),
            ('C6', 'enh', 'REG_Enh_own', '#2166ac'),
            ('C6', 'tx', 'REG_Tx_own', '#762a83'),
        ],
        'D. C6: Active Regulatory Dispersion Excess (Δs²)',
        'Matched-control Δs² excess (10⁻⁵ β²)',
        bench_lines=[(-6.4, 'MESA TssA (-6.4)', '#1b7837'), (-20.1, 'MESA Enh (-20.1)', '#2166ac')],
        show_ylabels=True,
    )

    # Load direct S1 crossover contrasts (diff_delta_Bc > 0 vs diff_delta_s2 < 0) per population
    s1_by_pop: dict[tuple[str, str], pd.DataFrame] = {}
    for _, sid, pop in rows:
        man_p = studies_dir / sid / 'study_manifest.json'
        if not man_p.is_file():
            continue
        man = json.loads(man_p.read_text(encoding='utf-8'))
        pops_all = man.get('populations') or [pop]
        pdir = (studies_dir / sid / pop) if len(pops_all) > 1 else (studies_dir / sid)
        s1_p = pdir / 'tier2' / 's1_crossover_contrasts.csv'
        if s1_p.is_file() and s1_p.stat().st_size > 10:
            s1_by_pop[(sid, pop)] = pd.read_csv(s1_p)

    # Panels E & F: S1 Component Crossover (Clock - Polycomb/Bivalent: diff ΔBc > 0 vs diff Δs² < 0)
    s1_specs = [
        ('CLK_Hannum', 'PC_PRC2_ESC', 'Hannum − PRC2', '#2166ac'),
        ('CLK_Horvath1', 'PC_PRC2_ESC', 'Horvath − PRC2', '#1b7837'),
        ('CLK_Hannum', 'BIV_ESC', 'Hannum − Biv', '#762a83'),
    ]
    for ax, col_est, col_lo, col_hi, title, xlabel in (
        (axes[1, 1], 'diff_delta_Bc', 'diff_delta_Bc_ci_low', 'diff_delta_Bc_ci_high',
         'E. S1 Crossover: Clock − Polycomb ΔBc (> 0)', 'Component diff ΔBc (10⁻⁵ β²)'),
        (axes[1, 2], 'diff_delta_s2', 'diff_delta_s2_ci_low', 'diff_delta_s2_ci_high',
         'F. S1 Crossover: Clock − Polycomb Δs² (< 0)', 'Component diff Δs² (10⁻⁵ β²)'),
    ):
        ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
        if 0 < n_pre < n_rows:
            ax.axhline(y_pos[n_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
        offs = np.linspace(-0.20, 0.20, len(s1_specs))
        for off, (ca, cb, lab, col) in zip(offs, s1_specs):
            first = True
            for idx, (st, sid, pop) in enumerate(rows):
                df_s1 = s1_by_pop.get((sid, pop))
                if df_s1 is None or df_s1.empty:
                    continue
                sub = df_s1[(df_s1['category_a'] == ca) & (df_s1['category_b'] == cb)]
                if sub.empty:
                    continue
                r0 = sub.iloc[0]
                est = float(r0[col_est]) * 1e5
                lo = float(r0[col_lo]) * 1e5
                hi = float(r0[col_hi]) * 1e5
                if not np.isfinite(est):
                    continue
                y = y_pos[idx] + off
                mkr = 'o' if st == 'prespecified_replication' else 's'
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [y, y], color=col, lw=1.4, alpha=0.9)
                ax.scatter([est], [y], color=col, marker=mkr, s=28, edgecolor='white', lw=0.4,
                           label=lab if first else None, zorder=3)
                first = False
        ax.set_yticks(y_pos)
        ax.set_yticklabels(['' for _ in labels])
        ax.set_ylim(-0.75, n_rows - 0.25)
        ax.set_title(title, pad=6)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', color='#eeeeee', lw=0.6)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', frameon=True, framealpha=0.85, fontsize=6.6)

    fig.suptitle('Figure 3. Functional Architecture Contrasts (C2, C3, C4, C6) & S1 Component Crossover', y=0.996, fontsize=11.5, fontweight='bold')
    fig.text(0.5, 0.004, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout(rect=(0.0, 0.016, 1.0, 0.98))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_populations': n_rows, 'n_s1_populations': len(s1_by_pop)}


def _plot_paired_and_sensitivity(ledger: dict, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 4: Same-donor paired contrasts (C3b, I1) plus D4 & Probe Mask technical diagnostics."""
    paired = ledger.get('paired_studies') or []
    d4_entries = [
        (s['standing'], s['id'], r)
        for s in ledger['studies']
        for r in s.get('d4_probe_chemistry', [])
        if r.get('ratio_median') is not None
    ]
    mask_entries = [
        (s['standing'], s['id'], r)
        for s in ledger['studies']
        for r in s.get('probe_mask_sensitivity', [])
        if r.get('outcome') == 'distortion' and r.get('rel_shift') is not None
    ]
    top_h = max(3.8, 0.62 * max(len(paired), 1) + 1.5)
    bot_h = max(4.6, 0.27 * max(len(d4_entries), len(mask_entries), 1) + 1.5)
    fig, axes_grid = plt.subplots(
        2, 2, figsize=(14.2, top_h + bot_h),
        gridspec_kw={'height_ratios': [top_h, bot_h]},
    )
    axes = [axes_grid[0, 0], axes_grid[0, 1], axes_grid[1, 0], axes_grid[1, 1]]

    # Panel A: C3b paired Polycomb dispersion differences
    ax = axes[0]
    ax.axvline(0.0, color='#888888', lw=0.9, ls=':')
    y_labels_a = []
    y_vals_a = []
    for i, ps in enumerate(paired):
        tag = ' [exp]' if ps['standing'] == 'exploratory' else ''
        lab = f"{ps['population_a']} − {ps['population_b']}\n({ps['dataset_a'].upper()}){tag}"
        y_labels_a.append(lab)
        y_vals_a.append(len(paired) - 1 - i)
        for off, cname, col in ((0.14, 'PC_PRC2_ESC', '#b2182b'), (-0.14, 'BIV_ESC', '#ef8a62')):
            for c in ps.get('c3b_summary') or []:
                if c['category'] == cname and c['metric'] == 'delta_s2':
                    y = len(paired) - 1 - i + off
                    mkr = 'o' if ps['standing'] == 'prespecified_replication' else 's'
                    ax.plot([c['diff_ci_low_1e5'], c['diff_ci_high_1e5']], [y, y], color=col, lw=1.7)
                    ax.scatter([c['diff_1e5']], [y], color=col, marker=mkr, s=42, edgecolor='white', lw=0.5,
                               label=cname if i == 0 else None, zorder=3)
    if y_labels_a:
        ax.set_yticks(y_vals_a)
        ax.set_yticklabels(y_labels_a, fontsize=7.4)
        ax.set_ylim(-0.65, len(paired) - 0.35)
        ax.legend(loc='best', frameon=True, framealpha=0.85)
    else:
        ax.text(0.5, 0.5, 'No paired studies recorded', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('A. C3b: Same-Donor Paired Polycomb\nΔs² Excess Difference', pad=6)
    ax.set_xlabel('Paired diff (10⁻⁵ β²)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)

    # Panel B: I1 paired lineage-identity MI % change
    ax = axes[1]
    ax.axvline(0.0, color='#888888', lw=0.9, ls=':')
    ax.axvspan(-9.7, 4.5, color='#2166ac', alpha=0.09, label='MESA I1 95% CI [-9.7%, +4.5%]')
    ax.axvline(-2.2, color='#2166ac', lw=1.0, ls='--', alpha=0.8)
    for i, ps in enumerate(paired):
        for off, pname, col in ((0.14, 'ref_gap_ge_20', '#1b7837'), (-0.14, 'ref_gap_ge_30', '#762a83')):
            for item in ps.get('i1_summary') or []:
                if item['panel'] == pname and item.get('pct_change') is not None:
                    y = len(paired) - 1 - i + off
                    mkr = 'o' if ps['standing'] == 'prespecified_replication' else 's'
                    ax.plot([item['pct_change_ci_low'], item['pct_change_ci_high']], [y, y], color=col, lw=1.7)
                    ax.scatter([item['pct_change']], [y], color=col, marker=mkr, s=42, edgecolor='white', lw=0.5,
                               label=pname if i == 0 else None, zorder=3)
    if y_labels_a:
        ax.set_yticks(y_vals_a)
        ax.set_yticklabels(y_labels_a, fontsize=7.4)
        ax.set_ylim(-0.65, len(paired) - 0.35)
        ax.legend(loc='best', frameon=True, framealpha=0.85, fontsize=7.0)
    ax.set_title('B. I1: Paired Lineage-Identity MI\nI(M; C) % Change Across Age', pad=6)
    ax.set_xlabel('ΔI / I(young) (%)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)

    # Panel C: D4 probe-chemistry technical diagnostic across all populations
    ax = axes[2]
    ax.axvline(1.0, color='#555555', lw=0.9, ls=':', label='Equal II/I (1.0)')
    ax.axvspan(1.5, 2.0, color='#d95f02', alpha=0.12, label='MESA D4 range (1.5–2.0×)')
    if d4_entries:
        ys = np.arange(len(d4_entries))[::-1]
        n_d4_pre = sum(1 for st, _, _ in d4_entries if st == 'prespecified_replication')
        if 0 < n_d4_pre < len(d4_entries):
            ax.axhline(ys[n_d4_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
        ylabs = [_short_label(sid, r['population'], st) for st, sid, r in d4_entries]
        for idx, (st, sid, r) in enumerate(d4_entries):
            y = ys[idx]
            col = '#2166ac' if st == 'prespecified_replication' else '#762a83'
            mkr = 'o' if st == 'prespecified_replication' else 's'
            if r.get('iqr_low') is not None and r.get('iqr_high') is not None:
                ax.plot([r['iqr_low'], r['iqr_high']], [y, y], color=col, lw=1.4)
            ax.scatter([r['ratio_median']], [y], color=col, marker=mkr, s=26, edgecolor='white', lw=0.4, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(ylabs, fontsize=6.9)
        ax.set_ylim(-0.75, len(d4_entries) - 0.25)
    ax.set_title('C. D4 (METHOD): Type II / Type I\n|Slope| Ratio (Median & IQR)', pad=6)
    ax.set_xlabel('Type II / Type I |slope| ratio')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(loc='lower right', frameon=True, framealpha=0.85, fontsize=6.8)

    # Panel D: Probe Mask Sensitivity (Zhou general + common SNP mask removed vs. unmasked)
    ax = axes[3]
    ax.axvline(0.0, color='#555555', lw=0.9, ls=':')
    ax.axvspan(0.0, 10.0, color='#1b7837', alpha=0.08, label='<= 10% sensitivity band')
    if mask_entries:
        ys_m = np.arange(len(mask_entries))[::-1]
        n_m_pre = sum(1 for st, _, _ in mask_entries if st == 'prespecified_replication')
        if 0 < n_m_pre < len(mask_entries):
            ax.axhline(ys_m[n_m_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
        ylabs_m = [_short_label(sid, r['population'], st) for st, sid, r in mask_entries]
        max_pct = 10.0
        for idx, (st, sid, r) in enumerate(mask_entries):
            y = ys_m[idx]
            pct = float(r['rel_shift']) * 100.0
            max_pct = max(max_pct, abs(pct) * 1.15)
            col = '#c51b7d' if r.get('sign_flipped') else ('#1b7837' if abs(pct) <= 10.0 else '#d95f02')
            mkr = 'o' if st == 'prespecified_replication' else 's'
            ax.plot([0.0, pct], [y, y], color=col, lw=1.5, alpha=0.85)
            ax.scatter([pct], [y], color=col, marker=mkr, s=28, edgecolor='white', lw=0.4, zorder=3)
        ax.set_xlim(-0.4, max(10.5, max_pct))
        ax.set_yticks(ys_m)
        ax.set_yticklabels(ylabs_m, fontsize=6.9)
        ax.set_ylim(-0.75, len(mask_entries) - 0.25)
        n_flip = sum(1 for _, _, r in mask_entries if r.get('sign_flipped'))
        ax.text(0.98, 0.03, f'{len(mask_entries)} populations; {n_flip} sign flips',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7.0,
                bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.9})
    else:
        ax.text(0.5, 0.5, 'No probe mask comparisons recorded', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('D. Probe Mask Sensitivity (All Distortion Slope)\nMasked vs. Unmasked |Relative Shift| (%)', pad=6)
    ax.set_xlabel('Absolute relative slope shift after Zhou mask removal (%)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(loc='upper right', frameon=True, framealpha=0.85, fontsize=6.8)

    fig.suptitle('Figure 4. Same-Donor Paired Contrasts (C3b, I1) & Technical Diagnostics (D4, Probe Mask)', y=0.996, fontsize=11.5, fontweight='bold')
    fig.text(0.5, 0.004, GUARDRAIL_FOOTER, ha='center', fontsize=7.2, color='#555555')
    fig.tight_layout(rect=(0.0, 0.016, 1.0, 0.982))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_paired_studies': len(paired), 'n_d4_populations': len(d4_entries), 'n_mask_populations': len(mask_entries)}


def _collect_adult_systematic_shares(ledger: dict, studies_dir: Path) -> list[dict]:
    """Read adult old-band systematic shares (Bc/(Bc+s2) and KL_mu/KL_obs) using each study's ledger band model."""
    rows: list[dict] = []
    for s in ledger.get('studies') or []:
        sid, st, pops = s['id'], s['standing'], s['populations']
        man_p = studies_dir / sid / 'study_manifest.json'
        rep_p = studies_dir / sid / 'replication_summary.csv'
        if not man_p.is_file():
            continue
        man = json.loads(man_p.read_text(encoding='utf-8'))
        rep_df = pd.read_csv(rep_p) if rep_p.is_file() else pd.DataFrame()
        for pop in pops:
            prun = (man.get('population_runs') or {}).get(pop) or {}
            models = prun.get('models') or {}
            # Prefer the exact model used for G1/G2 band contrasts in replication_summary.csv, then tier2, then primary
            cand_models: list[str] = []
            if not rep_df.empty and 'claim' in rep_df.columns:
                g1_m = rep_df[(rep_df['population'] == pop) & (rep_df['claim'] == 'G1')]['model'].dropna().tolist()
                cand_models.extend(g1_m)
            t2_m = (prun.get('tier2') or {}).get('model')
            if t2_m:
                cand_models.append(str(t2_m))
            cand_models.extend(m for m, info in models.items() if info.get('role') == 'primary')
            cand_models.extend(models.keys())

            pdir = (studies_dir / sid / pop) if len(pops) > 1 else (studies_dir / sid)
            df = pd.DataFrame()
            for mname in dict.fromkeys(cand_models):
                bc_p = pdir / mname / 'band_contrasts.csv'
                if bc_p.is_file() and bc_p.stat().st_size >= 10:
                    tmp = pd.read_csv(bc_p)
                    if not tmp.empty:
                        df = tmp
                        break
            if df.empty:
                continue
            sub = df[(df['region'] == 'All') & (df['metric'].isin(['systematic_share_old', 'KL_mu_old', 'KL_obs_old']))]
            if sub.empty:
                continue
            c0 = sub['contrast'].iloc[0]
            sub = sub[sub['contrast'] == c0]
            vals = dict(zip(sub['metric'], sub['estimate']))
            s_row = sub[sub['metric'] == 'systematic_share_old']
            if s_row.empty:
                continue
            r0 = s_row.iloc[0]
            kl_sh = (vals['KL_mu_old'] / vals['KL_obs_old']) if vals.get('KL_obs_old', 0.0) > 0 else np.nan
            rows.append({
                'label': _short_label(sid, pop, st),
                'standing': st,
                'share_bc': float(r0['estimate']),
                'share_bc_lo': float(r0['ci_low']),
                'share_bc_hi': float(r0['ci_high']),
                'share_kl': float(kl_sh),
            })
    return rows


def _plot_developmental_v1(ledger: dict, studies_dir: Path, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 5: Developmental Remodeling Benchmark (Claim V1 — Guardrail #8 Counterexample)."""
    dev_studies = ledger.get('developmental_studies') or []
    dev_dir = studies_dir.parent / 'developmental'

    # Collect systematic-share rows first so figure height scales cleanly with cohort count
    dev_rows = []
    embedded_adult_rows = []
    for ds in dev_studies:
        ep = ds['v1_verdict']['endpoint_metrics']
        dev_rows.append({
            'label': f"{ds['dataset']} {ds['population']} [Dev V1]",
            'kind': 'development',
            'share_bc': float(ep['systematic_share_bc']),
            'share_bc_lo': float(ep['systematic_share_bc_ci_low']),
            'share_bc_hi': float(ep['systematic_share_bc_ci_high']),
            'share_kl': float(ep['systematic_share_kl']),
        })
        ac = ds['v1_verdict'].get('embedded_adult_contrast')
        if ac:
            embedded_adult_rows.append({
                'label': f"{ds['dataset']} {ds['population']} [Adult]",
                'kind': 'adult_same',
                'share_bc': float(ac['systematic_share_bc']),
                'share_bc_lo': float(ac['systematic_share_bc_ci_low']),
                'share_bc_hi': float(ac['systematic_share_bc_ci_high']),
                'share_kl': float(ac['systematic_share_kl']),
            })

    adult_rows = _collect_adult_systematic_shares(ledger, studies_dir)
    adult_prespec = [
        {'label': r['label'], 'kind': 'adult', **{k: r[k] for k in ('share_bc', 'share_bc_lo', 'share_bc_hi', 'share_kl')}}
        for r in adult_rows if r['standing'] == 'prespecified_replication'
    ]
    adult_prespec.sort(key=lambda r: -r['share_bc'])
    combined = dev_rows + embedded_adult_rows + adult_prespec

    placental_studies = [d for d in dev_studies if d.get('dataset') == 'GSE159526']
    has_placental = bool(placental_studies)

    if has_placental:
        fig_h = max(10.2, 0.33 * len(combined) + 2.2)
        fig = plt.figure(figsize=(15.6, fig_h))
        gs = fig.add_gridspec(3, 2, width_ratios=[1.12, 1.0], hspace=0.46, wspace=0.42)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[2, 0])
        ax_share = fig.add_subplot(gs[:, 1])
    else:
        fig_h = max(5.4, 0.32 * len(combined) + 2.0)
        fig, axes = plt.subplots(1, 3, figsize=(15.4, fig_h))
        ax_a, ax_b, ax_share = axes[0], axes[1], axes[2]
        ax_c = None

    short_stage_map = {
        'early_prenatal': 'Early\nprenatal\n(8-12 pcw)',
        'mid_fetal': 'Mid-fetal\n(13-28 pcw)',
        'infant': 'Infant\n(0-1 yr)',
        'child': 'Child\n(2-8 yr)',
        'Preterm neonates': 'Preterm',
        'Term neonates': 'Term',
        'Infants': 'Infants',
        'Children': 'Children',
        'Younger adults': 'Younger\nadults',
        'Older adults': 'Older\nadults',
    }

    def _draw_reversal_panel(ax, ds: dict, panel_letter: str, subtitle: str):
        rev_p = dev_dir / ds['id'] / 'reference_reversal.csv'
        if not rev_p.is_file():
            ax.text(0.5, 0.5, f'Missing {rev_p.name}', ha='center', va='center', transform=ax.transAxes)
            return
        rdf = pd.read_csv(rev_p)
        order = ds.get('stage_order') or []
        dev_stages = set(ds.get('developmental_stages') or order)
        x = np.arange(len(order), dtype=np.float64)
        fwd = rdf[rdf['direction'] == 'forward'].set_index('stage').loc[order]
        rev = rdf[rdf['direction'] == 'reversed'].set_index('stage').loc[order]

        # Highlight optional adult-aging stage region (e.g. Older adults in GSE288076)
        non_dev_idx = [i for i, st in enumerate(order) if st not in dev_stages]
        if non_dev_idx:
            ax.axvspan(min(non_dev_idx) - 0.5, max(non_dev_idx) + 0.45, color='#f4e8d1', alpha=0.55, zorder=0)
            ax.axvline(min(non_dev_idx) - 0.5, color='#8c510a', lw=0.9, ls=':', zorder=1)
            ax.text(
                float(np.mean(non_dev_idx)), 0.97, 'Adult\naging',
                ha='center', va='top', fontsize=7.0, color='#8c510a', fontweight='bold',
                transform=ax.get_xaxis_transform(),
            )

        # Forward curve (earliest reference)
        ax.fill_between(
            x, fwd['D_ci_low'].to_numpy() * 1e3, fwd['D_ci_high'].to_numpy() * 1e3,
            color='#2166ac', alpha=0.14, lw=0, zorder=1,
        )
        ax.plot(
            x, fwd['D'].to_numpy() * 1e3, color='#2166ac', marker='o', lw=2.0, markersize=5.5, zorder=3,
        )
        ax.plot(
            x, fwd['D_refsplit'].to_numpy() * 1e3, color='#2166ac', marker='o', mfc='white',
            lw=1.1, ls='--', markersize=4.2, alpha=0.85, zorder=2,
        )

        # Reversed curve (mature developmental reference)
        ax.fill_between(
            x, rev['D_ci_low'].to_numpy() * 1e3, rev['D_ci_high'].to_numpy() * 1e3,
            color='#b2182b', alpha=0.14, lw=0, zorder=1,
        )
        ax.plot(
            x, rev['D'].to_numpy() * 1e3, color='#b2182b', marker='s', lw=2.0, markersize=5.2, zorder=3,
        )
        ax.plot(
            x, rev['D_refsplit'].to_numpy() * 1e3, color='#b2182b', marker='s', mfc='white',
            lw=1.1, ls='--', markersize=4.0, alpha=0.85, zorder=2,
        )

        # MESA adult old-band total D reference line (read dynamically from manifest thresholds: 14.36e-4 = 1.436e-3)
        mesa_d_e3 = float(ds['v1_verdict']['thresholds'].get('adult_benchmark_D_mesa', 14.36e-4)) * 1e3
        ax.axhline(mesa_d_e3, color='#555555', lw=1.0, ls=':', zorder=1)
        ax.annotate(
            f'MESA adult old-band D ({mesa_d_e3:.2f})',
            xy=(0.02, mesa_d_e3), xycoords=('axes fraction', 'data'),
            xytext=(0, 3 if ds.get('dataset') == 'GSE289184' else -3), textcoords='offset points',
            va='bottom' if ds.get('dataset') == 'GSE289184' else 'top', ha='left', fontsize=6.8, color='#555555',
        )

        rs = ds['reversal_summary']
        ep = ds['v1_verdict']['endpoint_metrics']
        rho_d = rs.get('spearman_rho_D')
        rho_s = rs.get('spearman_rho_D_refsplit')
        if rs.get('status') == 'not_testable' or rho_d is None or not np.isfinite(float(rho_d)):
            note = (
                "Reversal: not_testable (<3 stages)\n"
                f"Endpoint = {ep['fold_D_vs_mesa_adult']:.1f}× MESA D"
            )
        else:
            note = (
                f"Dev ρ(Fwd, Rev) = {float(rho_d):+.2f}\n"
                f"Ref-split ρ = {float(rho_s):+.2f}\n"
                f"Endpoint = {ep['fold_D_vs_mesa_adult']:.1f}× MESA D"
            )
        ax.text(
            0.03, 0.96, note, transform=ax.transAxes, va='top', ha='left', fontsize=7.0,
            bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.92},
        )
        ax.set_xticks(x)
        ax.set_xticklabels([short_stage_map.get(st, st) for st in order], fontsize=7.2)
        ax.set_ylabel('Total departure D (10⁻³ β²)')
        ax.set_title(f'{panel_letter}. {subtitle}', pad=8, fontweight='bold')
        ax.grid(axis='y', color='#eeeeee', lw=0.6)
        ymax = max(
            float(np.nanmax(fwd['D_ci_high'].to_numpy() * 1e3)),
            float(np.nanmax(rev['D_ci_high'].to_numpy() * 1e3)),
            float(np.nanmax(fwd['D_refsplit'].to_numpy() * 1e3)),
            float(np.nanmax(rev['D_refsplit'].to_numpy() * 1e3)),
        )
        ax.set_ylim(0.0, ymax * 1.18)

    by_ds = {d['dataset']: d for d in dev_studies if d.get('dataset') != 'GSE159526'}
    if 'GSE289184' in by_ds:
        _draw_reversal_panel(ax_a, by_ds['GSE289184'], 'A', 'GSE289184 SATB2+ Neurons (Fwd: Early prenatal | Rev: Child)')
    elif len(dev_studies) >= 1:
        _draw_reversal_panel(ax_a, dev_studies[0], 'A', f"{dev_studies[0]['dataset']} Reference-Direction Reversal")
    else:
        ax_a.axis('off')

    if 'GSE288076' in by_ds:
        _draw_reversal_panel(ax_b, by_ds['GSE288076'], 'B', 'GSE288076 Naive CD4+ T Cells (Fwd: Preterm | Rev: Younger adults)')
    elif len(dev_studies) >= 2:
        _draw_reversal_panel(ax_b, dev_studies[1], 'B', f"{dev_studies[1]['dataset']} Reference-Direction Reversal")
    else:
        ax_b.axis('off')

    if ax_c is not None and placental_studies:
        xp = np.arange(len(placental_studies), dtype=np.float64)
        pl_labels = []
        ymax_p = 2.0
        mesa_d_p = float(placental_studies[0]['v1_verdict']['thresholds'].get('adult_benchmark_D_mesa', 14.36e-4)) * 1e3
        ax_c.axhline(mesa_d_p, color='#555555', lw=1.0, ls=':', zorder=1)
        ax_c.annotate(
            f'MESA adult old-band D ({mesa_d_p:.2f})',
            xy=(0.02, mesa_d_p), xycoords=('axes fraction', 'data'),
            xytext=(0, 3), textcoords='offset points',
            va='bottom', ha='left', fontsize=6.8, color='#555555',
        )
        for i, ds in enumerate(placental_studies):
            pl_labels.append(f"{ds['population']}\n(n={ds['n_donors']})")
            rev_p = dev_dir / ds['id'] / 'reference_reversal.csv'
            if not rev_p.is_file():
                continue
            rdf = pd.read_csv(rev_p)
            order = ds.get('stage_order') or []
            if len(order) < 2:
                continue
            fwd_ep = rdf[(rdf['direction'] == 'forward') & (rdf['stage'] == order[-1])].iloc[0]
            rev_ep = rdf[(rdf['direction'] == 'reversed') & (rdf['stage'] == order[0])].iloc[0]
            for off, row_ep, col, mkr in (
                (-0.14, fwd_ep, '#2166ac', 'o'),
                (0.14, rev_ep, '#b2182b', 's'),
            ):
                d_val = float(row_ep['D']) * 1e3
                d_lo = float(row_ep['D_ci_low']) * 1e3
                d_hi = float(row_ep['D_ci_high']) * 1e3
                d_rs = float(row_ep['D_refsplit']) * 1e3
                ax_c.plot([i + off, i + off], [d_lo, d_hi], color=col, lw=1.8, zorder=2)
                ax_c.scatter([i + off], [d_val], color=col, marker=mkr, s=46, edgecolor='white', lw=0.5, zorder=3)
                if np.isfinite(d_rs):
                    ax_c.scatter([i + off], [d_rs], facecolor='white', edgecolor=col, marker=mkr, s=30, lw=1.1, zorder=4)
                ymax_p = max(ymax_p, d_hi, d_rs if np.isfinite(d_rs) else 0.0)
        ax_c.set_xticks(xp)
        ax_c.set_xticklabels(pl_labels, fontsize=7.6)
        ax_c.set_xlim(-0.55, len(placental_studies) - 0.45)
        ax_c.set_ylim(0.0, ymax_p * 1.18)
        ax_c.set_ylabel('Endpoint D (10⁻³ β²)')
        ax_c.set_title('C. GSE159526 Placental Cells (First ↔ Third Trimester, All V1 Replicated)', pad=8, fontweight='bold')
        ax_c.grid(axis='y', color='#eeeeee', lw=0.6)
        ax_c.text(
            0.03, 0.94, 'Fwd (blue): First→Third | Rev (red): Third→First\nAll 3 lineages: 10.0×–16.4× MESA D, ρ = -1.00',
            transform=ax_c.transAxes, va='top', ha='left', fontsize=6.9,
            bbox={'boxstyle': 'round,pad=0.28', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.92},
        )

    # Systematic share comparison panel (Panel D when placental present, Panel C otherwise)
    ax = ax_share
    n_dev = len(dev_rows)
    ys = np.arange(len(combined))[::-1]
    ax.axvline(50.0, color='#888888', lw=0.9, ls='--', label='50% systematic threshold')
    ax.axvline(7.5, color='#2166ac', lw=1.0, ls=':', label='MESA monocyte adult (7.5%)')
    if 0 < n_dev < len(combined):
        ax.axhline(ys[n_dev - 1] - 0.5, color='#222222', lw=1.0, ls='-', alpha=0.6)

    for idx, row in enumerate(combined):
        y = ys[idx]
        if row['kind'] == 'development':
            col, mkr = '#1b7837', 'o'
        elif row['kind'] == 'adult_same':
            col, mkr = '#8c510a', 's'
        else:
            col, mkr = '#d95f02', 'o'
        lo = max(0.0, row['share_bc_lo'] * 100.0)
        hi = min(100.0, row['share_bc_hi'] * 100.0)
        ax.plot([lo, hi], [y, y], color=col, lw=1.7, zorder=2)
        ax.scatter(
            [row['share_bc'] * 100.0], [y], color=col, marker=mkr, s=38, edgecolor='white', lw=0.5, zorder=3,
            label='Bc/(Bc+s²) [Dev V1]' if (idx == 0) else ('Bc/(Bc+s²) [Same-cohort adult]' if row['kind'] == 'adult_same' else ('Bc/(Bc+s²) [Adult aging]' if idx == n_dev + len(embedded_adult_rows) else None)),
        )
        if np.isfinite(row['share_kl']):
            ax.scatter(
                [row['share_kl'] * 100.0], [y], color='white', edgecolor=col, marker='D', s=24, lw=1.1, zorder=4,
                label='KL(μ‖q)/E[KL]' if idx == 0 else None,
            )

    share_letter = 'D' if has_placental else 'C'
    ax.set_yticks(ys)
    ax.set_yticklabels([r['label'] for r in combined], fontsize=7.0 if len(combined) > 20 else 7.2)
    ax.set_ylim(-0.75, len(combined) - 0.25)
    ax.set_xlim(0.0, 102.0)
    ax.set_xlabel('Systematic share of departure (%)')
    ax.set_title(f'{share_letter}. Systematic Share: Human Development (V1)\nvs. Adult Aging Across Sorted Lineages', pad=7, fontweight='bold')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(loc='lower right', frameon=True, framealpha=0.9, fontsize=6.6)

    ab_handles = [
        plt.Line2D([0], [0], color='#2166ac', marker='o', lw=2.0, markersize=5.5, label='Forward ref (earliest stage, 95% CI)'),
        plt.Line2D([0], [0], color='#2166ac', marker='o', mfc='white', lw=1.1, ls='--', markersize=4.5, label='Forward ref-split MSE'),
        plt.Line2D([0], [0], color='#b2182b', marker='s', lw=2.0, markersize=5.2, label='Reversed ref (mature dev. endpoint, 95% CI)'),
        plt.Line2D([0], [0], color='#b2182b', marker='s', mfc='white', lw=1.1, ls='--', markersize=4.2, label='Reversed ref-split MSE'),
    ]
    fig.legend(handles=ab_handles, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.962 if has_placental else 0.985), fontsize=7.4)
    fig.suptitle(
        'Figure 5. Developmental Remodeling Benchmark (Claim V1) — Guardrail #8 Counterexample (Isolated from Adult-Aging Tallies)',
        y=0.990 if has_placental else 1.03, fontsize=11.2, fontweight='bold',
    )
    fig.text(
        0.5, 0.006 if has_placental else -0.02,
        'Interpretation notes: Developmental remodeling is normal maturation, NOT molecular deterioration; reference mismatch reverses when the reference endpoint flips.',
        ha='center', fontsize=7.3, color='#444444',
    )
    if has_placental:
        fig.subplots_adjust(left=0.06, right=0.98, top=0.900, bottom=0.055)
    else:
        fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.955))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_developmental_studies': len(dev_studies), 'n_adult_comparators': len(adult_prespec) + len(embedded_adult_rows)}


def _plot_wave3b_claims(ledger: dict, ledger_df: pd.DataFrame, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 6: Wave 3B Remaining Array Claims — I4, C5, C8, I5 & XC Matched-Slope Concordance."""
    t2 = ledger_df[ledger_df['tier'] == 'tier2'].copy()

    def _ordered_rows(df_sub: pd.DataFrame) -> list[tuple[str, str, str]]:
        if df_sub.empty:
            return []
        keys = (
            df_sub[['standing', 'study_id', 'population']]
            .drop_duplicates()
            .assign(_r=lambda d: d['standing'].map({'prespecified_replication': 0, 'exploratory': 1}).fillna(2))
            .sort_values(['_r', 'study_id', 'population'])
        )
        return list(keys[['standing', 'study_id', 'population']].itertuples(index=False, name=None))

    i4_sub = t2[t2['claim'] == 'I4']
    i4_rows = _ordered_rows(i4_sub)
    c5_sub = t2[(t2['claim'] == 'C5') & (t2['estimand'] == 'identity')]
    c5_rows = _ordered_rows(c5_sub)
    paired = ledger.get('paired_studies') or []
    i5_rows = [(ps, item) for ps in paired for item in (ps.get('i5_summary') or [])]
    xc_data = ledger.get('xc_concordance') or {}
    xc_rows = xc_data.get('summary') or []

    top_h = max(4.8, 0.34 * max(len(i4_rows), len(c5_rows), len(paired), 1) + 1.8)
    bot_h = max(4.8, 0.35 * max(len(xc_rows), len(i5_rows) * 2, 1) + 1.8)
    fig, axes = plt.subplots(
        2, 3, figsize=(16.8, top_h + bot_h),
        gridspec_kw={'height_ratios': [top_h, bot_h]},
    )

    # --- Panel A: I4 LOO Residual Dispersion Slope (All & Loyfer ID_lineage Excess, dB/decade) ---
    ax = axes[0, 0]
    n_i4 = len(i4_rows)
    n_i4_pre = sum(1 for st, _, _ in i4_rows if st == 'prespecified_replication')
    y_i4 = np.arange(n_i4)[::-1]
    ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
    ax.axvline(0.70, color='#2166ac', lw=1.0, ls='--', alpha=0.8, label='MESA All (+0.70)')
    ax.axvline(-0.82, color='#1b7837', lw=1.0, ls='--', alpha=0.8, label='MESA ID (-0.82)')
    if 0 < n_i4_pre < n_i4:
        ax.axhline(y_i4[n_i4_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
    for off, est_key, lab, col in (
        (0.16, 'residual_dispersion_db_slope', 'All L_N slope', '#2166ac'),
        (-0.16, 'identity_residual_dispersion_db_excess', 'ID_lineage excess', '#1b7837'),
    ):
        sub = i4_sub[i4_sub['estimand'] == est_key]
        lk = {(r.study_id, r.population): r for r in sub.itertuples(index=False)}
        first = True
        for idx, (st, sid, pop) in enumerate(i4_rows):
            r = lk.get((sid, pop))
            if r is None or not np.isfinite(r.estimate):
                continue
            y = y_i4[idx] + off
            mkr = 'o' if st == 'prespecified_replication' else 's'
            if np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
                ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=1.4, alpha=0.9)
            ax.scatter([r.estimate], [y], color=col, marker=mkr, s=30, edgecolor='white', lw=0.4,
                       label=lab if first else None, zorder=3)
            first = False
    ax.set_yticks(y_i4)
    ax.set_yticklabels([_short_label(sid, pop, st) for st, sid, pop in i4_rows], fontsize=7.0)
    ax.set_title('A. I4: LOO Residual Dispersion\n(All & Loyfer Lineage-Identity Excess)', pad=6, fontweight='bold')
    ax.set_xlabel('dB / decade (95% donor-bootstrap CI)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(loc='upper left', frameon=True, framealpha=0.88, fontsize=6.6)

    # --- Panel B: C5 Loyfer Lineage-Identity Dispersion Excess (ID_lineage delta_s2, 1e-5 beta^2) ---
    ax = axes[0, 1]
    n_c5 = len(c5_rows)
    n_c5_pre = sum(1 for st, _, _ in c5_rows if st == 'prespecified_replication')
    y_c5 = np.arange(n_c5)[::-1]
    ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
    ax.axvline(-78.7, color='#2166ac', lw=1.0, ls='--', alpha=0.8, label='MESA CD14 (-78.7)')
    if 0 < n_c5_pre < n_c5:
        ax.axhline(y_c5[n_c5_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
    lk_c5 = {(r.study_id, r.population): r for r in c5_sub.itertuples(index=False)}
    for idx, (st, sid, pop) in enumerate(c5_rows):
        r = lk_c5.get((sid, pop))
        if r is None or not np.isfinite(r.estimate):
            continue
        y = y_c5[idx]
        col = VERDICT_COLORS.get(str(r.verdict), '#636363')
        mkr = 'o' if st == 'prespecified_replication' else 's'
        if np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
            ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=1.6, zorder=2)
        ax.scatter([r.estimate], [y], color=col, marker=mkr, s=36, edgecolor='white', lw=0.5, zorder=3)
    ax.set_yticks(y_c5)
    ax.set_yticklabels([_short_label(sid, pop, st) for st, sid, pop in c5_rows], fontsize=7.2)
    ax.set_title('B. C5: Loyfer Lineage-Identity\nMatched-Control Δs² Excess', pad=6, fontweight='bold')
    ax.set_xlabel('Matched-control Δs² excess (10⁻⁵ β²)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(loc='lower right', frameon=True, framealpha=0.88, fontsize=7.0)

    # --- Panel C: C8 Same-Donor Paired Departure Contrast (PopB - PopA) ---
    ax = axes[0, 2]
    ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
    y_c8_labs = []
    y_c8_vals = []
    for i, ps in enumerate(paired):
        tag = ' [exp]' if ps['standing'] == 'exploratory' else ''
        y_c8_labs.append(f"{ps['population_b']} − {ps['population_a']}\n({ps['dataset_a'].upper()}){tag}")
        y_c8_vals.append(len(paired) - 1 - i)
        for off, des, met, lab, col in (
            (0.14, 'band_contrast', 'L_D_db', 'Band L_D diff (dB)', '#2166ac'),
            (-0.14, 'continuous_slope', 'distortion_db_slope', 'Slope diff (dB/dec)', '#d95f02'),
        ):
            for item in ps.get('c8_summary') or []:
                if item['design'] == des and item['metric'] == met and item.get('diff_b_minus_a') is not None:
                    y = len(paired) - 1 - i + off
                    mkr = 'o' if ps['standing'] == 'prespecified_replication' else 's'
                    if item.get('diff_ci_low') is not None and item.get('diff_ci_high') is not None:
                        ax.plot([item['diff_ci_low'], item['diff_ci_high']], [y, y], color=col, lw=1.7)
                    ax.scatter([item['diff_b_minus_a']], [y], color=col, marker=mkr, s=40, edgecolor='white', lw=0.5,
                               label=lab if i == 0 else None, zorder=3)
    if y_c8_labs:
        ax.set_yticks(y_c8_vals)
        ax.set_yticklabels(y_c8_labs, fontsize=7.2)
        ax.legend(loc='best', frameon=True, framealpha=0.88, fontsize=6.8)
    ax.set_title('C. C8: Paired Total Departure\nContrast (PopB − PopA)', pad=6, fontweight='bold')
    ax.set_xlabel('PopB − PopA (dB or dB / decade)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)

    # --- Panel D: I5 Sort-Purity Directional Shift (Unadjusted vs NNLS Purity-Adjusted) ---
    ax = axes[1, 0]
    ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
    if i5_rows:
        y_i5 = np.arange(len(i5_rows))[::-1]
        y_i5_labs = []
        for idx, (ps, item) in enumerate(i5_rows):
            y = y_i5[idx]
            att = f"{item['attenuation_pct']:.1f}%" if item.get('attenuation_pct') is not None else 'n/a'
            bv = item.get('donor_boot_verdict') or (
                'unadj_unresolved'
                if not ((item['unadj_ci_low_1e3'] > 0) or (item['unadj_ci_high_1e3'] < 0))
                else ('attenuated_to_null' if not ((item['adj_ci_low_1e3'] > 0) or (item['adj_ci_high_1e3'] < 0)) else 'persists')
            )
            p_str = f"desc. perm p={item['cpg_perm_p']:.3g}" if item.get('cpg_perm_p') is not None else ''
            r_str = f"r={item['corr_score_with_purity']:+.2f}" if item.get('corr_score_with_purity') is not None else ''
            y_i5_labs.append(f"{item['panel']} [{bv}]\n(n={item['n_markers']}; {r_str}; {p_str})")
            # Unadjusted
            ax.plot([item['unadj_ci_low_1e3'], item['unadj_ci_high_1e3']], [y + 0.14, y + 0.14], color='#b2182b', lw=1.8)
            ax.scatter([item['unadj_slope_1e3']], [y + 0.14], color='#b2182b', marker='o', s=44, edgecolor='white', lw=0.5,
                       label='Unadjusted slope' if idx == 0 else None, zorder=3)
            # q-matched sign-preserving CpG permutation null mean (C11)
            null_m = item.get('cpg_perm_null_mean_1e3')
            if null_m is not None and np.isfinite(null_m):
                ax.scatter([null_m], [y + 0.14], facecolor='white', edgecolor='#555555', marker='^', s=44, lw=1.1,
                           label='q-matched CpG null' if idx == 0 else None, zorder=4)
            # Purity-adjusted
            ax.plot([item['adj_ci_low_1e3'], item['adj_ci_high_1e3']], [y - 0.14, y - 0.14], color='#1b7837', lw=1.8)
            ax.scatter([item['adj_slope_1e3']], [y - 0.14], color='#1b7837', marker='D', s=40, edgecolor='white', lw=0.5,
                       label='NNLS purity-adjusted' if idx == 0 else None, zorder=3)
            # Attenuation annotation
            x_txt = max(item['unadj_ci_high_1e3'], item['adj_ci_high_1e3'], null_m if (null_m is not None and np.isfinite(null_m)) else -1e9) + 0.4
            ax.text(x_txt, y, f'atten:\n{att}', va='center', ha='left', fontsize=7.0, color='#333333', fontweight='bold')
        ax.set_yticks(y_i5)
        ax.set_yticklabels(y_i5_labs, fontsize=7.2)
        ax.set_ylim(-0.65, len(i5_rows) - 0.35)
        lo_x, hi_x = ax.get_xlim()
        ax.set_xlim(lo_x, hi_x + 3.2)
        ax.legend(loc='lower left', frameon=True, framealpha=0.88, fontsize=7.0)
    else:
        ax.text(0.5, 0.5, 'No I5 purity analysis recorded', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('D. I5: GSE87640 CD4 → CD14 Shift\n(Unadjusted vs. NNLS Purity-Adjusted)', pad=6, fontweight='bold')
    ax.set_xlabel('Signed shift slope (10⁻³ β / decade)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)

    # --- Panel E & F: XC Matched-Slope Concordance vs MESA 55-80 ---
    n_xc = len(xc_rows)
    n_xc_pre = sum(1 for r in xc_rows if r['standing'] == 'prespecified_replication')
    y_xc = np.arange(n_xc)[::-1]
    xc_labs = [_short_label(r['study_id'], r['population'], r['standing']) + f" (n={r['n_donors']})" for r in xc_rows]

    # Panel E: XC directional_rate (All) + site-slope r annotation
    ax = axes[1, 1]
    ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
    if xc_rows:
        mesa_dir = xc_rows[0].get('mesa_directional_rate_all')
        if mesa_dir is not None and np.isfinite(mesa_dir):
            ax.axvline(mesa_dir, color='#2166ac', lw=1.0, ls='--', alpha=0.8, label=f'MESA OOS ({mesa_dir:.2f})')
        if 0 < n_xc_pre < n_xc:
            ax.axhline(y_xc[n_xc_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
        max_hi = 0.0
        for idx, r in enumerate(xc_rows):
            y = y_xc[idx]
            col = VERDICT_COLORS.get(str(r.get('directional_verdict', '')), '#636363')
            mkr = 'o' if r['standing'] == 'prespecified_replication' else 's'
            ax.plot([r['directional_rate_ci_low'], r['directional_rate_ci_high']], [y, y], color=col, lw=1.6)
            ax.scatter([r['directional_rate_all']], [y], color=col, marker=mkr, s=36, edgecolor='white', lw=0.5, zorder=3)
            max_hi = max(max_hi, float(r['directional_rate_ci_high']))
        for idx, r in enumerate(xc_rows):
            ax.text(max_hi + 0.12, y_xc[idx], f"r={r['site_slope_pearson_r']:+.2f}", va='center', ha='left', fontsize=6.8, color='#333333')
        ax.set_yticks(y_xc)
        ax.set_yticklabels(xc_labs, fontsize=7.0)
        lo_x, hi_x = ax.get_xlim()
        ax.set_xlim(lo_x, max_hi + max(1.1, 0.28 * (max_hi - lo_x)))
        ax.legend(loc='lower left', frameon=True, framealpha=0.88, fontsize=6.8)
    else:
        ax.text(0.5, 0.5, 'No XC concordance recorded', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('E. XC: MESA-Signed Directional Rate\n(Ages 55+, Out-of-Sample Split-Half Signs)', pad=6, fontweight='bold')
    ax.set_xlabel('Mean MESA-signed slope (10⁻³ β / decade)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)

    # Panel F: XC spread_trend (All & PRC2_Strong)
    ax = axes[1, 2]
    ax.axvline(0.0, color='#999999', lw=0.8, ls=':')
    if xc_rows:
        mesa_spr_all = xc_rows[0].get('mesa_spread_trend_all')
        if mesa_spr_all is not None and np.isfinite(mesa_spr_all):
            ax.axvline(mesa_spr_all, color='#2166ac', lw=1.0, ls='--', alpha=0.8, label=f'MESA All ({mesa_spr_all:.1f})')
        if 0 < n_xc_pre < n_xc:
            ax.axhline(y_xc[n_xc_pre - 1] - 0.5, color='#222222', lw=0.9, alpha=0.5)
        for idx, r in enumerate(xc_rows):
            y = y_xc[idx]
            mkr = 'o' if r['standing'] == 'prespecified_replication' else 's'
            # All
            ax.plot([r['spread_trend_ci_low'], r['spread_trend_ci_high']], [y + 0.15, y + 0.15], color='#2166ac', lw=1.5)
            ax.scatter([r['spread_trend_all']], [y + 0.15], color='#2166ac', marker=mkr, s=30, edgecolor='white', lw=0.4,
                       label='All CpGs' if idx == 0 else None, zorder=3)
            # PRC2_Strong
            if r.get('spread_trend_prc2') is not None:
                ax.plot([r['spread_trend_prc2_ci_low'], r['spread_trend_prc2_ci_high']], [y - 0.15, y - 0.15], color='#b2182b', lw=1.5)
                ax.scatter([r['spread_trend_prc2']], [y - 0.15], color='#b2182b', marker=mkr, s=30, edgecolor='white', lw=0.4,
                           label='PRC2_Strong' if idx == 0 else None, zorder=3)
        ax.set_yticks(y_xc)
        ax.set_yticklabels(['' for _ in xc_labs])
        ax.legend(loc='lower right', frameon=True, framealpha=0.88, fontsize=6.8)
    ax.set_title('F. XC: Reference-Free Spread Trend\n(All vs. PRC2_Strong, Ages 55+)', pad=6, fontweight='bold')
    ax.set_xlabel('Spread trend (10⁻⁵ β² / decade)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)

    # Top verdict & standing legend
    handles = [
        plt.Line2D([0], [0], marker='o', color=VERDICT_COLORS[v], ls='-', lw=1.5, markersize=5.5, label=v.replace('_', ' '))
        for v in ('replicated', 'attenuated_or_null', 'contradicted', 'uninformative')
    ] + [
        plt.Line2D([0], [0], marker='o', color='#333333', ls='none', markersize=5.5, label='prespecified_replication'),
        plt.Line2D([0], [0], marker='s', color='#333333', ls='none', markersize=5.5, label='exploratory [exp]'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.976), fontsize=7.6)
    fig.suptitle(
        'Figure 6. Wave 3B Lineage-Identity Dispersion (I4, C5), Paired Contrasts & Purity (C8, I5), and MESA 55+ Concordance (XC)',
        y=0.996, fontsize=11.4, fontweight='bold',
    )
    fig.text(0.5, 0.004, GUARDRAIL_FOOTER, ha='center', fontsize=7.3, color='#555555')
    fig.tight_layout(rect=(0.0, 0.016, 1.0, 0.958))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_i4': n_i4, 'n_c5': n_c5, 'n_paired': len(paired), 'n_i5_panels': len(i5_rows), 'n_xc': n_xc}


def _plot_wave4_sequencing(ledger: dict, studies_dir: Path, out_stem: Path) -> tuple[Path, Path, dict]:
    """Figure 7: Wave 4 Sequencing — Single-Cell R1/R2, Longitudinal Sperm WGBS, HSC ERRBS & NeuN+ Padlock Seq."""
    seq_dir = studies_dir.parent / 'sequencing'
    seq_by_id = {s['id']: s for s in (ledger.get('sequencing_studies') or [])}
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2))

    # --- Panel A: GSE158067 Single-Cell Joint Organization (R1 & DNMT3A R882) ---
    ax = axes[0, 0]
    s_r1 = seq_by_id.get('gse158067_scrrbs_r1')
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    ax.axvline(0.41, color='#2166ac', lw=0.9, ls='--', alpha=0.65, label='Loyfer WGBS ΔH_joint (+0.41)')
    ax.axvline(-0.31, color='#1b7837', lw=0.9, ls='--', alpha=0.65, label='Loyfer WGBS ΔTC (-0.31)')
    ct_p = seq_dir / 'gse158067_scrrbs_r1' / 'r1_contrasts_own.csv'
    gn_p = seq_dir / 'gse158067_scrrbs_r1' / 'genotype_mut_vs_wt.csv'
    row_specs = []
    n_r1_rows = 0
    if ct_p.is_file():
        ct = pd.read_csv(ct_p)
        for cname, des, lbl in (
            ('ReprPC_minus_1_TssA', 'unadjusted', 'R1: ReprPC − TssA\n(unadjusted, d=15)'),
            ('ReprPC_minus_1_TssA', 'marginal_matched', 'R1: ReprPC − TssA\n(β-matched, d=15)'),
            ('ReprPC_plus_Biv_minus_1_TssA', 'unadjusted', 'R1: ReprPC+Biv − TssA\n(unadjusted, d=15)'),
            ('ReprPC_plus_Biv_minus_1_TssA', 'marginal_matched', 'R1: ReprPC+Biv − TssA\n(β-matched, d=15)'),
            ('Polycomb_All_minus_1_TssA', 'marginal_matched', 'R1: Polycomb_All − TssA\n(β-matched, d=15)'),
        ):
            sub = ct[(ct['contrast'] == cname) & (ct['design'] == des) & (ct['estimator'] == 'grassberger')]
            if not sub.empty:
                by_q = {r['quantity']: r for r in sub.to_dict(orient='records')}
                row_specs.append((lbl, by_q))
                n_r1_rows += 1
    if gn_p.is_file():
        gn = pd.read_csv(gn_p)
        for st, short_st in (('All', 'All'), ('14_ReprPCWk', 'ReprPCWk')):
            sub = gn[gn['state'] == st]
            if not sub.empty:
                n_blk = int(sub['n_shared_blocks'].iloc[0]) if 'n_shared_blocks' in sub.columns else 0
                lbl = f'DNMT3A Mut − WT\n({short_st}, {n_blk:,} blk, d=10)'
                by_q = {}
                for r in sub.to_dict(orient='records'):
                    qmap = {'H_joint_grassberger': 'H_joint', 'S_marg_grassberger': 'S_marg', 'TC_grassberger': 'TC'}
                    if r['quantity'] in qmap:
                        by_q[qmap[r['quantity']]] = {'diff': r['diff_mut_minus_wt'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high']}
                if by_q:
                    row_specs.append((lbl, by_q))
    if row_specs:
        ys = np.arange(len(row_specs))[::-1]
        if 0 < n_r1_rows < len(row_specs):
            ax.axhline(ys[n_r1_rows - 1] - 0.5, color='#333333', lw=0.9, alpha=0.55)
        x_lo_a, x_hi_a = -0.36, 0.55
        for idx, (lbl, by_q) in enumerate(row_specs):
            for off, qk, col, mkr, qlab in (
                (0.20, 'H_joint', '#2166ac', 'o', 'ΔH_joint'),
                (0.00, 'S_marg', '#d95f02', 's', 'ΔΣH(M_j)'),
                (-0.20, 'TC', '#1b7837', '^', 'ΔTC'),
            ):
                if qk not in by_q:
                    continue
                r = by_q[qk]
                y = ys[idx] + off
                ax.plot([r['ci_low'], r['ci_high']], [y, y], color=col, lw=1.6)
                ax.scatter([r['diff']], [y], color=col, marker=mkr, s=34, edgecolor='white', lw=0.4,
                           label=qlab if idx == 0 else None, zorder=3)
                if np.isfinite(r['ci_low']):
                    x_lo_a = min(x_lo_a, float(r['ci_low']))
                if np.isfinite(r['ci_high']):
                    x_hi_a = max(x_hi_a, float(r['ci_high']))
        pad_a = 0.08 * max(x_hi_a - x_lo_a, 1.0)
        ax.set_xlim(x_lo_a - pad_a, x_hi_a + pad_a)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in row_specs], fontsize=7.2)
    r2 = (s_r1 or {}).get('r2_exemplar_summary')
    if r2:
        note_a = (
            f"R2 matched β≈{r2['active_beta']:.2f}:\n"
            f"TssA TC={r2['active_tc_plugin']:.2f} (p={r2['active_perm_p']:.4f})\n"
            f"PcG TC={r2['polycomb_tc_plugin']:.2f} (p={r2['polycomb_perm_p']:.2f})"
        )
        ax.text(0.98, 0.05, note_a, transform=ax.transAxes, ha='right', va='bottom', fontsize=6.8,
                bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.94})
    n_cells_r1 = int((s_r1 or {}).get('n_cells', 0))
    ax.set_title(f'A. GSE158067 Single-Cell RRBS ({n_cells_r1:,} CD34+ HSPCs)\nClaim R1 (5-CpG Blocks) & DNMT3A R882 Contrast', pad=6, fontweight='bold')
    ax.set_xlabel('Difference in Grassberger bits / 5-CpG block (95% CI)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(loc='lower right', bbox_to_anchor=(0.99, 0.24 if r2 else 0.03), frameon=True, framealpha=0.92, fontsize=6.6)

    # --- Panel B: GSE222340 Longitudinal Within-Person Sperm WGBS (Guardrail #6) ---
    ax = axes[0, 1]
    s_long = seq_by_id.get('gse222340_sperm_longitudinal') or {}
    dp_p = seq_dir / 'gse222340_sperm_longitudinal' / 'direction_profile.csv'
    ax.axhline(0.0, color='#888888', lw=0.8, ls=':')
    ax.axvline(0.5, color='#555555', lw=0.9, ls='--', alpha=0.65)
    if dp_p.is_file():
        dp = pd.read_csv(dp_p).sort_values('q_mean')
        qm = dp['q_mean'].to_numpy(dtype=np.float64)
        ax.fill_between(qm, dp['long_ci_low'].to_numpy() * 1e3, dp['long_ci_high'].to_numpy() * 1e3,
                        color='#2166ac', alpha=0.16, lw=0)
        ax.plot(qm, dp['long_slope_per_decade'].to_numpy() * 1e3, color='#2166ac', lw=2.0, marker='o', markersize=4.2,
                label='Longitudinal within-person (95% CI)')
        ax.plot(qm, dp['xsec_young_slope_per_decade'].to_numpy() * 1e3, color='#b2182b', lw=1.6, ls='--', marker='s', markersize=3.6,
                label='Cross-sectional baseline')
    ls = s_long.get('summary') or {}
    if ls:
        bc_ci = ls.get('B_c_long_ci') or [np.nan, np.nan]
        note_b = (
            f"n={int(ls.get('n_donors', 0))} men ({ls.get('min_delta_years', 0):.0f}–{ls.get('max_delta_years', 0):.0f} yr), {int(ls.get('n_cpg', 0)):,} CpGs\n"
            f"D_raw={ls.get('D_long_raw', 0)*1e4:.1f} vs read noise v={ls.get('read_var_delta_mean', 0)*1e4:.1f} (10⁻⁴)\n"
            f"Shared drift B_c={ls.get('B_c_long', 0)*1e4:+.2f} [{bc_ci[0]*1e4:+.2f}, {bc_ci[1]*1e4:+.2f}]\n"
            f"r(β_long, β_xsec)={ls.get('site_slope_r_long_vs_xsec', 0):+.3f} (20-bin r={ls.get('q_profile_r_long_vs_xsec', 0):+.2f})"
        )
        ax.text(0.03, 0.23, note_b, transform=ax.transAxes, ha='left', va='bottom', fontsize=6.9,
                bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.94})
    ax.set_xlim(0.0, 1.0)
    ax.set_title('B. GSE222340 Longitudinal Sperm WGBS (T2T-CHM13v2.0)\nWithin-Person vs. Cross-Sectional Direction (Guardrail #6)', pad=6, fontweight='bold')
    ax.set_xlabel('Midpoint methylation level (q)')
    ax.set_ylabel('Mean age slope (10⁻³ β / decade)')
    ax.grid(color='#f0f0f0', lw=0.6)
    ax.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=7.0)

    # --- Panel C: GSE104405 Deep-Coverage HSC ERRBS ---
    ax = axes[1, 0]
    reg_p = seq_dir / 'gse104405_hsc_errbs' / 'regions.csv'
    s_hsc = seq_by_id.get('gse104405_hsc_errbs') or {}
    ax.axvline(0.0, color='#888888', lw=0.8, ls=':')
    if reg_p.is_file():
        rdf = pd.read_csv(reg_p).sort_values('D_corr', ascending=True).reset_index(drop=True)
        ys = np.arange(len(rdf))
        for idx, r in enumerate(rdf.itertuples(index=False)):
            col_d = '#b2182b' if r.region == 'PRC2_Strong' else ('#1b7837' if r.region == 'Active_TSS' else '#2166ac')
            ax.plot([r.D_corr_ci_low * 1e4, r.D_corr_ci_high * 1e4], [idx + 0.14, idx + 0.14], color=col_d, lw=1.7)
            ax.scatter([r.D_corr * 1e4], [idx + 0.14], color=col_d, marker='o', s=38, edgecolor='white', lw=0.4, zorder=3)
            ax.plot([r.B_c_ci_low * 1e4, r.B_c_ci_high * 1e4], [idx - 0.14, idx - 0.14], color='#762a83', lw=1.4)
            ax.scatter([r.B_c * 1e4], [idx - 0.14], color='#762a83', marker='D', s=28, edgecolor='white', lw=0.4, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([f'{r.region} ({int(r.n_cpg)//1000}k)' for r in rdf.itertuples(index=False)], fontsize=7.2)
    cts = {c['claim']: c for c in (s_hsc.get('contrasts') or [])}
    c3 = cts.get('C3_compartment'); c4 = cts.get('C4')
    if c3 and c4:
        note_c = (
            f"{int(s_hsc.get('n_young', 0))} Young vs. {int(s_hsc.get('n_old', 0))} Aged ({int(s_hsc.get('n_cpg', 0)):,} CpGs)\n"
            f"PRC2 − TssA D_corr: {c3['estimate']*1e4:+.1f} [{c3['ci_low']*1e4:+.1f}, {c3['ci_high']*1e4:+.1f}]\n"
            f"C4 (PRC2 q<0.2, 4-bin): {c4['estimate']*1e3:+.2f} [{c4['ci_low']*1e3:+.2f}, {c4['ci_high']*1e3:+.2f}]×10⁻³ β\n"
            f"(MWU p={c4['p_value']:.4f}; zero array chemistry)"
        )
        ax.text(0.98, 0.04, note_c, transform=ax.transAxes, ha='right', va='bottom', fontsize=6.9,
                bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.94})
    c_handles = [
        plt.Line2D([0], [0], marker='o', color='#b2182b', lw=1.7, markersize=5.5, label='D_corr: PRC2_Strong'),
        plt.Line2D([0], [0], marker='o', color='#1b7837', lw=1.7, markersize=5.5, label='D_corr: Active_TSS'),
        plt.Line2D([0], [0], marker='o', color='#2166ac', lw=1.7, markersize=5.5, label='D_corr: Other regions'),
        plt.Line2D([0], [0], marker='D', color='#762a83', lw=1.4, markersize=4.8, label='B_c: Systematic drift'),
    ]
    ax.set_title('C. GSE104405 Human HSC ERRBS (Lin-CD34+CD38-, hg19)\nNoise-Corrected Compartment Departure (D_corr & B_c)', pad=6, fontweight='bold')
    ax.set_xlabel('Noise-corrected departure (10⁻⁴ β², 95% U-stat bootstrap CI)')
    ax.grid(axis='x', color='#eeeeee', lw=0.6)
    ax.legend(handles=c_handles, loc='lower right', bbox_to_anchor=(0.98, 0.25), frameon=True, framealpha=0.92, fontsize=6.7)

    # --- Panel D: GSE110728 Targeted NeuN+ Cortical Neuron Padlock Seq ---
    ax = axes[1, 1]
    dt_p = seq_dir / 'gse110728_neun_padlock' / 'donor_table.csv'
    s_pad = seq_by_id.get('gse110728_neun_padlock') or {}
    if dt_p.is_file():
        dt_df = pd.read_csv(dt_p)
        sub_all = dt_df[dt_df['region'] == 'All'].copy()
        d_vals = sub_all['D_corr'].to_numpy(dtype=np.float64) * 1e4
        t_vals = sub_all['time'].to_numpy(dtype=np.float64)
        med = float(np.median(d_vals))
        hi_mask = d_vals > 4.0 * med
        ax.scatter(t_vals[~hi_mask], d_vals[~hi_mask], color='#2166ac', alpha=0.82, s=34, edgecolor='white', lw=0.4,
                   label=f'Bulk NeuN+ donors (n={int((~hi_mask).sum())}, med={med:.0f})')
        if np.any(hi_mask):
            ax.scatter(t_vals[hi_mask], d_vals[hi_mask], color='#c51b7d', marker='^', s=46, edgecolor='white', lw=0.4,
                       label=f'Heavy-tail libraries (>4× med, n={int(hi_mask.sum())})')
        ax.axhline(med, color='#2166ac', lw=1.0, ls='--', alpha=0.75)
        ax.set_ylim(0.0, float(np.max(d_vals)) * 1.18)
    ra = s_pad.get('replicate_audit_summary') or {}
    ca = s_pad.get('ca_summary') or {}
    cp = s_pad.get('cg_ca_coupling_summary') or {}
    c4_pad = (s_pad.get('c4') or [{}])[0]
    sl_pad = {f"{r['region']}:{r['outcome']}": r for r in (s_pad.get('key_slopes_adjusted') or [])}
    e4_r = sl_pad.get('All:H_within_eq')
    n_bio_pad = int(s_pad.get('n_bio_donors', 0))
    n_eval_pad = int(s_pad.get('n_eval', 0))
    note_d = (
        f"n={n_bio_pad} unique bio donors ({n_eval_pad} eval), {int(s_pad.get('n_cpg', 0)):,} CGs\n"
        f"Replicates (n={ra.get('n_pairs', 0)} pairs): med r={ra.get('median_pearson_r', 0):.4f}, emp/binom={ra.get('median_ratio_emp_to_binom', 0):.2f}×\n"
        + (f"E4 H_within: {e4_r['slope_per_decade']*1e3:+.2f} [{e4_r['ci_low']*1e3:+.2f}, {e4_r['ci_high']*1e3:+.2f}]×10⁻³ bits/dec\n" if e4_r else '')
        + (f"C4 (PRC2 q<0.2): {c4_pad['slope_per_decade']*1e3:+.2f} [{c4_pad['ci_low']*1e3:+.2f}, {c4_pad['ci_high']*1e3:+.2f}]×10⁻³ β/dec\n" if c4_pad else '')
        + (f"Autosomal mCA (mean {100*ca.get('mean_ca_beta', 0):.2f}%): {ca.get('slope_per_decade', 0)*1e3:+.2f}×10⁻³ β/dec (p={ca.get('p_value', 1):.2f})\n" if ca and ca.get('slope_per_decade') is not None else '')
        + (f"CG–CA coupling: mean slope={cp.get('mean_coupling_slope', 0):+.3f} (ρ_β={cp.get('mean_spearman_beta', 0):+.3f})" if cp.get('n_donors', 0) > 0 else '')
    )
    ax.text(0.98, 0.56, note_d, transform=ax.transAxes, ha='right', va='center', fontsize=6.7,
            bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.94})
    ax.set_title('D. GSE110728 Targeted NeuN+ Padlock Seq (hg19)\nDonor-Level Noise-Corrected Departure & Replicate Audit', pad=6, fontweight='bold')
    ax.set_xlabel('Donor age (years; ref = youngest 14 donors, ages 54–72)')
    ax.set_ylabel('Noise-corrected All departure D_corr (10⁻⁴ β²)')
    ax.grid(color='#f0f0f0', lw=0.6)
    ax.legend(loc='upper right', frameon=True, framealpha=0.88, fontsize=6.8)

    fig.suptitle(
        'Figure 7. Wave 4 Sequencing & Single-Cell Validation (R1/R2, Longitudinal WGBS Guardrail #6, HSC ERRBS, NeuN+ Padlock Seq)',
        y=1.01, fontsize=11.4, fontweight='bold',
    )
    fig.text(
        0.5, -0.02,
        'Interpretation notes: Single-cell scRRBS != bulk single-read WGBS; R3 is honestly blocked (no aged single-molecule .pat/BAM archives on disk); exact binomial read noise subtracted.',
        ha='center', fontsize=7.2, color='#444444',
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    png, svg = _save_fig(fig, out_stem)
    return png, svg, {'n_sequencing_studies': len(seq_by_id)}


def build_synthesis_figures(
    *,
    paths: PathConfig | None = None,
    studies_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate all cross-study synthesis figures from Replication Ledger + study CSVs."""
    cfg_paths = paths or load_paths()
    sdir = Path(studies_dir).resolve() if studies_dir else cfg_paths.resolve('results', 'studies')
    ledger_json = sdir / 'replication_ledger.json'
    ledger_csv = sdir / 'replication_ledger.csv'
    if not ledger_json.is_file() or not ledger_csv.is_file():
        raise FileNotFoundError(f'Replication Ledger not found under {sdir}; run `itoa synthesis --overwrite` first')

    ledger = json.loads(ledger_json.read_text(encoding='utf-8'))
    ledger_df = pd.read_csv(ledger_csv)
    target = Path(out_dir).resolve() if out_dir else (sdir / 'figures')
    if not overwrite and (target / 'FIGURE_PROVENANCE.json').is_file():
        raise FileExistsError(f'Refusing to overwrite existing synthesis figures in {target}; pass --overwrite or a fresh --out')
    target.mkdir(parents=True, exist_ok=True)
    roots = [('', cfg_paths.repo_root), ('<results_root>', cfg_paths.results_root)]

    _setup_style()
    specs = [
        (
            'fig1_tier1_forest',
            'Cross-Study Tier 1 Framework & Compartment Claims',
            'Forest plot of pre-specified Tier 1 claims (G1, G2/G3, G2, E1/E3, C3_compartment, E4) across all completed '
            'studies, with prespecified_replication populations above the horizontal divider and isolated exploratory '
            'populations below. Dashed blue lines show locked MESA benchmarks.',
            lambda stem: _plot_tier1_forest(ledger_df, stem),
        ),
        (
            'fig2_direction_profiles',
            'Baseline-Stratified Direction Profiles (D1 / D2) Across Cell Lineages',
            'Mean covariate-adjusted age slope (10^-3 beta / decade) across 20 baseline youthful methylation (q_ref) bins '
            'for All CpGs (with 95% donor-bootstrap band), CpG Islands, and Non-Island CpGs. Vertical guides mark the '
            'symmetric-drift null (q = 0.5) and MESA monocyte zero-crossing (q* = 0.114).',
            lambda stem: _plot_direction_profiles(ledger, sdir, stem),
        ),
        (
            'fig3_functional_crossover',
            'Functional Architecture Contrasts (C2, C3, C4, C6) & S1 Component Crossover',
            'Age-blind 1:k matched-control excesses across clocks (C2 Delta Bc), ESC Polycomb/bivalent targets (C3 Delta s^2), '
            'low-q (<0.20) Polycomb signed-slope relative hypermethylation (C4), active regulatory chromatin (C6 Delta s^2), '
            'and direct S1 clock-minus-Polycomb/bivalent component crossovers (Delta Bc > 0 paired with Delta s^2 < 0).',
            lambda stem: _plot_functional_crossover(ledger_df, sdir, stem),
        ),
        (
            'fig4_paired_and_sensitivity',
            'Same-Donor Paired Contrasts (C3b, I1) & Technical Diagnostics (D4, Probe Mask)',
            'Synchronized donor-paired Polycomb dispersion excess differences (C3b), covariate-standardized marginal '
            'lineage-identity mutual information I(M; C) percent change across age on held-out reference panels (I1), '
            'D4 Type II / Type I |slope| ratio diagnostics across matched (CGI, q) strata, and Zhou Probe Mask sensitivity.',
            lambda stem: _plot_paired_and_sensitivity(ledger, stem),
        ),
    ]
    if ledger.get('developmental_studies'):
        has_pl = any(d.get('dataset') == 'GSE159526' for d in ledger['developmental_studies'])
        pl_txt = (
            ', and FACS-sorted human placental cells (GSE159526 Stromal, Endothelial, and Trophoblasts, First vs. Third trimester)'
            if has_pl else ''
        )
        specs.append((
            'fig5_developmental_v1',
            'Developmental Remodeling Benchmark (Claim V1 — Guardrail #8 Counterexample)',
            f'Forward vs. reversed reference-direction trajectories (full-anchor LOO with 95% CIs and held-out reference-split '
            f'MSE) for human sorted cortical neurons (GSE289184 SATB2+), naive CD4+ T cells (GSE288076 CD4Nv, including '
            f'its embedded Younger-to-Older adult contrast){pl_txt}, paired with cross-cohort systematic share comparison '
            f'(Bc/(Bc+s^2) and KL(mu||q)/E[KL]) against human adult aging. Strictly isolated from adult-aging tallies per Guardrail #8.',
            lambda stem: _plot_developmental_v1(ledger, sdir, stem),
        ))
    has_wave3b = bool(ledger.get('xc_concordance')) or bool(
        not ledger_df.empty and ledger_df['claim'].isin(['C5', 'I4']).any()
    )
    if has_wave3b:
        specs.append((
            'fig6_wave3b_claims',
            'Wave 3B Lineage-Identity Dispersion (I4, C5), Paired Contrasts & Purity (C8, I5), and MESA 55+ Concordance (XC)',
            'Six-panel synthesis of Wave 3B array claims: (A) I4 between-donor LOO residual dispersion slope (All & Loyfer '
            'lineage-identity 1:k matched-control excess, dB/decade), (B) C5 Loyfer lineage-identity Delta s^2 excess '
            '(10^-5 beta^2), (C) C8 same-donor paired total departure contrasts (PopB minus PopA), (D) I5 GSE87640 CD4-toward-CD14 '
            'directional shift unadjusted vs. non-circular Loyfer NNLS purity-adjusted, and (E-F) XC reference-free '
            'matched-slope concordance (directional_rate with site-slope r, and All vs. PRC2_Strong spread_trend) against '
            'MESA GSE56046:CD14 women aged 55-80 using out-of-sample split-half signs.',
            lambda stem: _plot_wave3b_claims(ledger, ledger_df, stem),
        ))
    if ledger.get('sequencing_studies'):
        seq_map = {s['id']: s for s in ledger['sequencing_studies']}
        sr1 = seq_map.get('gse158067_scrrbs_r1') or {}
        slg = (seq_map.get('gse222340_sperm_longitudinal') or {}).get('summary') or {}
        shs = seq_map.get('gse104405_hsc_errbs') or {}
        spd = seq_map.get('gse110728_neun_padlock') or {}
        specs.append((
            'fig7_wave4_sequencing',
            'Wave 4 Sequencing & Single-Cell Validation (R1/R2, Longitudinal WGBS, HSC ERRBS, NeuN+ Padlock Seq)',
            f"Four-panel synthesis of Wave 4 orthogonal sequencing studies (isolated from array-based adult-aging tallies): "
            f"(A) GSE158067 single-cell RRBS ({int(sr1.get('n_cells', 0)):,} human CD34+ HSPCs, {int(sr1.get('n_blocks_all', 0)):,} "
            f"consecutive 5-CpG blocks at d={sr1.get('target_depth_all', 15)}) Claim R1 unadjusted vs. marginal-beta-matched contrasts "
            f"and intra-cohort DNMT3A R882 Mutant minus WT paired contrasts, plus R2 matched-beta exemplar; "
            f"(B) GSE222340 longitudinal within-person sperm WGBS ({int(slg.get('n_donors', 0))} men, "
            f"{slg.get('min_delta_years', 0):.0f}-{slg.get('max_delta_years', 0):.0f} yr follow-up, {int(slg.get('n_cpg', 0)):,} CpGs) "
            f"comparing within-person vs. cross-sectional midpoint-q direction profiles with exact binomial noise subtraction (Guardrail #6); "
            f"(C) GSE104405 deep-coverage human HSC ERRBS ({int(shs.get('n_cpg', 0)):,} CpGs, {int(shs.get('n_young', 0))} Young vs. "
            f"{int(shs.get('n_old', 0))} Aged) noise-corrected compartment departure; and "
            f"(D) GSE110728 NeuN+ targeted padlock sequencing ({int(spd.get('n_bio_donors', 0))} unique biological donors, "
            f"{int(spd.get('n_cpg', 0)):,} common autosomal CGs) donor departure, full replicate audit, autosomal mCA aging, and CG-CA coupling. "
            f"Claim R3 is recorded as blocked (no aged single-molecule .pat/BAM archives locally).",
            lambda stem: _plot_wave4_sequencing(ledger, sdir, stem),
        ))

    fig_records: list[dict[str, Any]] = []
    legend_lines = [
        '# Cross-Study ITOA Synthesis Figure Legends',
        '',
        f"- **Generated at**: `{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}`",
        f"- **Source ledger**: `{portable_path(ledger_json, roots)}` ({len(ledger['studies'])} studies, {len(ledger.get('paired_studies') or [])} paired studies)",
        '',
        f'> {GUARDRAIL_FOOTER}',
        '',
    ]
    for fid, title, caption, fn in specs:
        png, svg, meta = fn(target / fid)
        rec = {
            'id': fid,
            'title': title,
            'caption': caption,
            'png': portable_path(png, roots),
            'svg': portable_path(svg, roots),
            'metadata': meta,
        }
        fig_records.append(rec)
        legend_lines += [
            f'## {title} (`{fid}`)',
            '',
            caption,
            '',
            f'- Raster (300 DPI): `{rec["png"]}` | Vector: `{rec["svg"]}`',
            '',
        ]

    prov = {
        'schema': 'itoa-synthesis-figures/1',
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'source_ledger': portable_path(ledger_json, roots),
        'output_dir': portable_path(target, roots),
        'figures': fig_records,
    }
    write_json_strict(target / 'FIGURE_PROVENANCE.json', prov)
    (target / 'FIGURE_LEGENDS.md').write_text('\n'.join(legend_lines), encoding='utf-8')
    return prov
