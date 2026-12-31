#!/usr/bin/env python3
"""Two-panel publication figure from the existing MESA GSE56046 follow-up outputs.

Panel A: donor-level covariate-adjusted age slopes (HC3 95% CI) of forward KL
D_KL(reference || donor) and marginal entropy, five chromatin compartments.
Panel B: strong Polycomb, change from the age-45 evaluation bracket in raw squared
mean shift and raw between-donor dispersion (equal-count donor bootstrap means and
95% percentile intervals of the paired changes).

I/O only: every plotted value is read from exported tables; nothing is re-estimated.
Inputs are read-only (results/aging/GSE56046/followup). Outputs go to
results/aging/GSE56046/figures. Run from anywhere with the project venv:
    .venv/bin/python analyses/aging/GSE56046/figure_divergence_decomposition.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from itoa.plotting.figure_components import (MM, INK, SECONDARY, SERIES, coefficient_column,
                                             decomposition_changes, label_endpoints, pending,
                                             series_label, style)

ROOT = Path(__file__).resolve().parents[3]
FOLLOWUP = ROOT / 'results/aging/GSE56046/followup'
REGIONAL = ROOT / 'results/aging/GSE56046/regional'
OUT = ROOT / 'results/aging/GSE56046/figures'
NAME = 'Fig_MESA_divergence_decomposition'

REGIONS = [('PRC2_Strong', 'Strong Polycomb-repressed'), ('Bivalent', 'Bivalent'),
           ('Het_Quies', 'Heterochromatin/quiescent'), ('Active_TSS', 'Active TSS'),
           ('Transcribed', 'Transcribed')]
HIGHLIGHT = 'Bivalent'
A_MODEL, A_CLASS = 'Covariate_adjusted', 'All'
A_METRICS = [('KL_forward_regularized', 'kl_forward',
              r'KL divergence  $D_{\mathrm{KL}}$(reference $\Vert$ donor)'),
             ('Entropy', 'entropy', r'Marginal entropy  $H$(donor)')]
A_XLIM = (-1.0, 3.0)  # display units (1e-3 bits per CpG per decade), shared by both columns
B_REGION, B_CLASS, BASE_AGE, END_AGE = 'PRC2_Strong', 'All', 45, 80
B_METRICS = {'drift': 'Delta_SystematicDrift', 'dispersion': 'Delta_InterIndividualDispersion',
             'total': 'Delta_TotalDistortion'}
SCALE = 1e3

# Cross-check targets transcribed from ITOA_GSE56046_MESA_aging_report.pdf (5 Dec 2026)
# and the figure brief. All are rounded as printed; compared at the printed precision.
REPORT_P8 = {  # region: (entropy slope, forward KL slope), bits/CpG/decade, 6 dp
    'PRC2_Strong': (0.000550, 0.002276), 'Bivalent': (0.000053, 0.001085),
    'Het_Quies': (0.000527, 0.000846), 'Active_TSS': (-0.000215, 0.000363),
    'Transcribed': (0.001427, 0.000317)}
REPORT_P8_CI = {('Bivalent', 'KL_forward_regularized'): (0.000881, 0.001289),
                ('Bivalent', 'Entropy'): (-0.000428, 0.000533),
                ('PRC2_Strong', 'KL_forward_regularized'): (0.001843, 0.002708)}
REPORT_P16 = {'total': (0.002055, 0.001346, 0.002983), 'drift': (0.000421, 0.000262, 0.000647),
              'dispersion': (0.001635, 0.001017, 0.002374)}
BRIEF_ENDPOINT = {'total': 0.002055, 'drift': 0.000421, 'dispersion': 0.001635}

REG_COLUMNS = {'Model', 'Region', 'Class', 'Metric', 'N', 'Slope_per_decade', 'CI_low', 'CI_high'}
BOOT_COLUMNS = {'Region', 'Class', 'Age', 'Metric', 'Estimate', 'Low', 'High'}


def read(path: Path, required: set[str]) -> pd.DataFrame:
    table = pd.read_csv(path)
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f'{path.name} lacks required columns {sorted(missing)}')
    return table


def panel_a_rows(reg: pd.DataFrame):
    """Rows per metric, plus missing inputs per metric (a column with any gap stays pending)."""
    rows, missing = {}, {}
    sel = reg[(reg.Model == A_MODEL) & (reg.Class == A_CLASS)]
    for metric, key, _ in A_METRICS:
        rows[key], missing[key] = [], []
        for region, label in REGIONS:
            hit = sel[(sel.Region == region) & (sel.Metric == metric)]
            if len(hit) != 1 or not np.all(np.isfinite(hit[['Slope_per_decade', 'CI_low', 'CI_high']].to_numpy(float))):
                missing[key].append(f'{metric} / {region} ({A_MODEL}, Class={A_CLASS}): estimate or HC3 CI')
                continue
            rows[key].append(dict(region=region, label=label, **hit.iloc[0][['N', 'Slope_per_decade', 'CI_low', 'CI_high', 'P', 'FDR_BH']].to_dict()))
    return rows, missing


def panel_b_series(boot: pd.DataFrame):
    """Change series from exported summaries; paired replicate draws only as a fallback."""
    sel = boot[(boot.Region == B_REGION) & (boot.Class == B_CLASS)]
    out, missing, source = {}, [], {}
    for key, metric in B_METRICS.items():
        g = sel[sel.Metric == metric].sort_values('Age')
        if len(g) and g[['Estimate', 'Low', 'High']].notna().all().all():
            out[key] = g[['Age', 'Estimate', 'Low', 'High']].reset_index(drop=True)
            source[key] = 'bootstrap_intervals.csv (exported)'
            continue
        rep_path = FOLLOWUP / 'bootstrap_replicates.csv'
        if rep_path.exists():
            rep = pd.read_csv(rep_path)
            rep = rep[(rep.Region == B_REGION) & (rep.Class == B_CLASS)]
            base_metric = metric.removeprefix('Delta_')
            if metric in rep:
                d = rep[['Replicate', 'Age', metric]].rename(columns={metric: 'v'})
            elif base_metric in rep:  # pair each draw with its own age-45 value
                base = rep[rep.Age == BASE_AGE].set_index('Replicate')[base_metric]
                d = rep[['Replicate', 'Age']].assign(v=rep[base_metric].to_numpy() - base.reindex(rep.Replicate).to_numpy())
            else:
                d = None
            if d is not None and d.v.notna().any():
                q = d.groupby('Age').v.agg(Estimate='mean', Low=lambda a: a.quantile(.025), High=lambda a: a.quantile(.975)).reset_index()
                out[key] = q; source[key] = 'bootstrap_replicates.csv (paired draws)'
                continue
        missing.append(f'{metric} / {B_REGION} ({B_CLASS}): estimate or percentile interval')
    return out, missing, source


def checks(rows, series, boot):
    """Cross-checks against the report and brief; raises if any fails."""
    rec = []
    def add(name, expected, observed, digits, source):
        ok = round(float(observed), digits) == round(float(expected), digits)
        rec.append(dict(check=name, source=source, expected=expected, observed=observed, compared_at_decimals=digits, passed=ok))
    for key, metric in (('entropy', 'Entropy'), ('kl_forward', 'KL_forward_regularized')):
        for r in rows.get(key, []):
            exp = REPORT_P8[r['region']][0 if key == 'entropy' else 1]
            add(f'A {metric} slope {r["region"]}', exp, r['Slope_per_decade'], 6, 'report p8 table')
            if (r['region'], metric) in REPORT_P8_CI:
                lo, hi = REPORT_P8_CI[(r['region'], metric)]
                add(f'A {metric} CI_low {r["region"]}', lo, r['CI_low'], 6, 'report p8 key contrast')
                add(f'A {metric} CI_high {r["region"]}', hi, r['CI_high'], 6, 'report p8 key contrast')
    end = {k: v.set_index('Age').loc[END_AGE] for k, v in series.items()}
    for k, (e, lo, hi) in REPORT_P16.items():
        if k in end:
            add(f'B {k} change 80-45 estimate', e, end[k].Estimate, 6, 'report p16 table')
            add(f'B {k} change 80-45 low', lo, end[k].Low, 6, 'report p16 table')
            add(f'B {k} change 80-45 high', hi, end[k].High, 6, 'report p16 table')
            add(f'B {k} change 80-45 estimate', BRIEF_ENDPOINT[k], end[k].Estimate, 6, 'figure brief')
    if {'total', 'drift', 'dispersion'} <= set(end):
        t, d, v = (float(end[k].Estimate) for k in ('total', 'drift', 'dispersion'))
        rec.append(dict(check='B additivity at 80: total - (drift + dispersion)', source='identity', expected=0.0,
                        observed=t - (d + v), compared_at_decimals=12, passed=abs(t - (d + v)) < 1e-12))
        add('B ratio dispersion/total at 80 (printed ~79.6%)', 0.796, v / t, 2, 'report p12/p16 (from rounded values)')
        # Fig. 7 plots absolute bootstrap means: the change must equal their difference.
        sel = boot[(boot.Region == B_REGION) & (boot.Class == B_CLASS)].set_index(['Metric', 'Age']).Estimate
        for k, metric in B_METRICS.items():
            a = metric.removeprefix('Delta_')
            diff = sel[(a, END_AGE)] - sel[(a, BASE_AGE)]
            rec.append(dict(check=f'B {k}: Delta mean == mean({a}, 80) - mean({a}, 45) [Fig. 7 values]',
                            source='report Fig. 7 / bootstrap_intervals.csv', expected=diff,
                            observed=float(end[k].Estimate), compared_at_decimals=15,
                            passed=abs(diff - float(end[k].Estimate)) < 1e-15))
    # Fig. 4 is the full-cohort (unequal n, all probes) decomposition: direction only.
    cd_path = REGIONAL / 'cohort_decomposition.csv'
    if cd_path.exists():
        cd = pd.read_csv(cd_path).query('Region == @B_REGION').set_index('Age')
        for k, col in (('total', 'TotalDistortion'), ('drift', 'SystematicDrift'), ('dispersion', 'InterIndividualDispersion')):
            if k not in end:
                continue
            full = float(cd.loc[END_AGE, col] - cd.loc[BASE_AGE, col])
            rec.append(dict(check=f'B {k}: sign of full-cohort change 80-45 [Fig. 4]', source='report Fig. 4 / regional/cohort_decomposition.csv',
                            expected=full, observed=float(end[k].Estimate), compared_at_decimals=np.nan,
                            passed=np.sign(full) == np.sign(float(end[k].Estimate))))
    table = pd.DataFrame(rec)
    if not table.passed.all():
        raise ValueError('Cross-checks failed:\n' + table[~table.passed].to_string(index=False))
    return table


def bracket_labels(ages):
    donors = pd.read_csv(FOLLOWUP / 'regression_donors.csv')
    span = donors.groupby('Age').ExactAge.agg(['min', 'max'])
    return [f'{int(a)}–{int(span.loc[a, "max"])}' if a in span.index else str(int(a)) for a in ages]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = read(FOLLOWUP / 'age_regression_HC3.csv', REG_COLUMNS)
    boot = read(FOLLOWUP / 'bootstrap_intervals.csv', BOOT_COLUMNS)
    manifest = json.loads((FOLLOWUP / 'followup_manifest.json').read_text())
    probes = pd.read_csv(FOLLOWUP / 'bootstrap_probe_counts.csv').query('Region == @B_REGION and Class == @B_CLASS').iloc[0]
    donors = pd.read_csv(FOLLOWUP / 'regression_donors.csv')
    if manifest['evaluation_n'] != manifest['regression_n']:
        raise ValueError('Bootstrap and regression donor sets differ; per-bracket n cannot be read from regression_donors.csv')
    n_per_bracket = int(donors.groupby('Age').size().min())
    n_rep = int(manifest['options']['bootstrap'])

    rows, miss_a = panel_a_rows(reg)
    rows = {k: v for k, v in rows.items() if not miss_a[k]}  # never plot a partial column
    series, miss_b, b_source = panel_b_series(boot)
    check_table = checks(rows, series, boot)

    plotted = []
    with style():
        fig = plt.figure(figsize=(180 * MM, 150 * MM))
        ax = lambda x, y, w, h: fig.add_axes([x / 180, y / 150, w / 180, h / 150])

        # ---- Panel A
        fig.text(2 / 180, 146.5 / 150, 'A', fontsize=10, fontweight='bold', va='top')
        n_a = sorted({int(r['N']) for v in rows.values() for r in v})
        fig.text(7 / 180, 146.2 / 150, f'Adjusted age associations by chromatin compartment  '
                 f'(n = {", ".join(f"{n:,}" for n in n_a) or "—"} donors; HC3 95% CI)',
                 fontsize=7.5, va='top', color=INK)
        axes_a = [ax(37, 104, 64, 31), ax(113, 104, 64, 31)]
        labelled = next((k for _, k, _ in A_METRICS if not miss_a[k]), None)  # row labels on first drawn column
        for (metric, key, title), a in zip(A_METRICS, axes_a):
            if miss_a[key]:
                pending(a, title + '\nMissing inputs:\n' + '\n'.join(miss_a[key]))
                continue
            rr = [(r['label'], r['Slope_per_decade'] * SCALE, r['CI_low'] * SCALE, r['CI_high'] * SCALE) for r in rows[key]]
            coefficient_column(a, rr, key, xlim=A_XLIM, highlight=HIGHLIGHT, show_labels=(key == labelled),
                               xlabel=r'Age slope ($10^{-3}$ bits per CpG per decade)', title=title)
            for j, r in enumerate(rows[key]):
                plotted.append(dict(panel='A', series=key, series_label=SERIES[key].label, source_file='age_regression_HC3.csv',
                                    source_selection=f'Model={A_MODEL}; Class={A_CLASS}; Metric={metric}', region=r['region'],
                                    region_label=r['label'], row=j + 1, age_bracket=np.nan, x_plotted=r['Slope_per_decade'] * SCALE,
                                    estimate=r['Slope_per_decade'], low=r['CI_low'], high=r['CI_high'], interval='HC3 95% CI',
                                    units='bits per CpG per decade', display_scale=SCALE, n=int(r['N']), highlighted=r['region'] == HIGHLIGHT))

        # ---- Panel B
        fig.text(2 / 180, 87 / 150, 'B', fontsize=10, fontweight='bold', va='top')
        fig.text(7 / 180, 86.7 / 150, 'Strong Polycomb-repressed chromatin: change from the age-45 evaluation bracket',
                 fontsize=7.5, va='top', color=INK)
        fig.text(7 / 180, 82.6 / 150,
                 f'Equal-count donor bootstrap: {n_per_bracket} donors per bracket, {n_rep} replicates, '
                 f'{int(probes.Used):,} of {int(probes.Available):,} CpGs.\n'
                 'Points are replicate means; whiskers are 95% percentile intervals of the paired change from age 45.',
                 fontsize=6.5, va='top', color=SECONDARY, linespacing=1.35)
        b = ax(21, 13, 157, 60)
        if miss_b:
            pending(b, 'Missing inputs:\n' + '\n'.join(miss_b))
        else:
            ages = series['total'].Age.to_numpy(float)
            if not all(np.array_equal(series[k].Age.to_numpy(float), ages) for k in series) or ages[0] != BASE_AGE:
                raise ValueError('Panel B series must share age brackets starting at the evaluation baseline')
            disp = {k: (v.Estimate * SCALE, v.Low * SCALE, v.High * SCALE) for k, v in series.items()}
            res = decomposition_changes(b, ages, disp, unit='donor', dodge=0.75)
            b.set_xlim(43, 93.5)
            lows = min(float(np.min(v[1])) for v in disp.values()); highs = max(float(np.max(v[2])) for v in disp.values())
            b.set_ylim(lows - 0.12, max(3.75, highs + 0.7))  # never clip an interval; headroom for the legend
            b.set_yticks(np.arange(np.ceil(lows * 2) / 2, b.get_ylim()[1], 0.5))
            b.set_xticks(ages)
            b.set_xticklabels(bracket_labels(ages))
            b.set_xlabel('Age bracket (years)')
            b.set_ylabel('Change from age-45 bracket\n' + r'($10^{-3}$ methylation fraction$^2$)')
            b.spines['bottom'].set_bounds(ages[0] - 1.5, ages[-1] + 1.5)
            handles = [res['handles'][k] for k in ('total', 'dispersion', 'drift')]
            labels = ['Total squared distortion (shift + dispersion)', series_label('dispersion', 'donor'),
                      series_label('drift')]
            b.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=3.2,
                     borderaxespad=0.2, labelspacing=0.45)
            endv = {k: float(v.set_index('Age').loc[END_AGE].Estimate) for k, v in series.items()}
            x_end = END_AGE + max(res['offsets'].values()) + 1.0
            label_endpoints(b, x_end, [(f'Total  +{endv["total"]*SCALE:.3f}', endv['total'] * SCALE),
                                       (f'Dispersion  +{endv["dispersion"]*SCALE:.3f}', endv['dispersion'] * SCALE),
                                       (f'Mean shift  +{endv["drift"]*SCALE:.3f}', endv['drift'] * SCALE)],
                            min_gap=0.22, fontsize=6.5)
            ratio = endv['dispersion'] / endv['total']
            b.text(x_end, endv['dispersion'] * SCALE - 0.2,
                   f'≈ {100 * ratio:.0f}% of the total increase\n'
                   f'({endv["dispersion"]*SCALE:.3f} / {endv["total"]*SCALE:.3f}, age 80 vs 45)',
                   ha='left', va='top', fontsize=6.5, color=INK, linespacing=1.3)
            b.text(0.012, 0.735, 'Ratio of the reported bootstrap mean changes in observed\n'
                   'between-donor dispersion and total distortion; not a causal\n'
                   'fraction and not an interval estimate. Finite-sample corrected\n'
                   'drift is not an additive component and is not shown.',
                   transform=b.transAxes, ha='left', va='top', fontsize=6, color=SECONDARY, linespacing=1.3)
            for k, v in series.items():
                for _, r in v.iterrows():
                    plotted.append(dict(panel='B', series=k, series_label=series_label(k, 'donor'), source_file=b_source[k],
                                        source_selection=f'Region={B_REGION}; Class={B_CLASS}; Metric={B_METRICS[k]}',
                                        region=B_REGION, region_label='Strong Polycomb-repressed', row=np.nan,
                                        age_bracket=int(r.Age), x_plotted=r.Age + res['offsets'][k], estimate=r.Estimate,
                                        low=r.Low, high=r.High, interval=f'95% percentile interval, {n_rep} paired bootstrap replicates',
                                        units='methylation fraction^2', display_scale=SCALE, n=n_per_bracket, highlighted=False))
            plotted.append(dict(panel='B', series='annotation_ratio', series_label='Delta dispersion / Delta total, age 80 vs 45',
                                source_file='bootstrap_intervals.csv', source_selection='Estimate ratio; not a causal fraction; no interval',
                                region=B_REGION, region_label='Strong Polycomb-repressed', row=np.nan, age_bracket=END_AGE,
                                x_plotted=np.nan, estimate=ratio, low=np.nan, high=np.nan, interval='none',
                                units='ratio', display_scale=100, n=n_per_bracket, highlighted=False))

        for ext in ('pdf', 'svg'):
            fig.savefig(OUT / f'{NAME}.{ext}')
        plt.close(fig)

    pd.DataFrame(plotted).to_csv(OUT / f'{NAME}_plotted_values.csv', index=False)
    check_table.to_csv(OUT / f'{NAME}_checks.csv', index=False)
    print(f'Panel A missing: {[m for v in miss_a.values() for m in v] or "none"}\nPanel B missing: {miss_b or "none"}\nPanel B sources: {b_source}')
    print(f'Checks passed: {int(check_table.passed.sum())}/{len(check_table)}\nWrote {OUT}')


if __name__ == '__main__':
    main()
