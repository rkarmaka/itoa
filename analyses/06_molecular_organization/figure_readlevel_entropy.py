#!/usr/bin/env python3
"""Three-panel read-level figure for GSE186458 (Loyfer et al. human cell-type WGBS atlas).

A  Mathematical example: exact two-CpG joint-state probabilities (no data).
B  Two illustrative younger white-blood-cell 5-CpG blocks (SGCE, B4GALNT1):
   observed read patterns and the reported block statistics, read from the
   figure review packet tables behind Figure1_Real_WGBS.
C  Polycomb (13_ReprPC) minus active-promoter (1_TssA) Grassberger joint-entropy
   slopes for the core units (k = 3, 5) and the 13-lineage k = 5 analysis. Left
   PENDING unless provenance-matched source tables are supplied (see SOURCES).

I/O only. Inputs are read in place (zip members are checksum-verified against the
packet's SHA256SUMS.txt) and never modified. Outputs: results/aging/GSE186458/figures.
    .venv/bin/python -I analyses/aging/GSE186458/figure_readlevel_entropy.py [--packet PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from itoa.plotting.figure_components import MM, INK, SECONDARY, style

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/aging/GSE186458/figures'
NAME = 'Fig_GSE186458_readlevel_entropy'
DOWNLOADS = Path(os.environ.get('ITOA_REVIEW_PACKET_DIR', 'data/raw'))
PACKET_ROOT = 'ITOA_FIGURE_HANDOFF/'
M_SUMMARY = 'fig1/candidate_A/panel_a_summary.tsv'
M_READS = 'fig1/candidate_A/panel_a_data.tsv'
M_SLOPES10 = 'fig1/candidate_A/panel_b_data.csv'

# Panel B: values the figure must carry, and where they must come from.
B_LOCI = [  # gene, expected ChromHMM state, display region, expected (mean beta 3 dp, entropy 2 dp, mixed %)
    ('SGCE', '1_TssA', 'Active TSS (1_TssA)', (0.484, 1.39, 9)),
    ('B4GALNT1', '13_ReprPC', 'Polycomb-repressed (13_ReprPC)', (0.463, 3.61, 78)),
]
B_GROUP = 'Young_21_39_n4'
METH_INK = '#1f3b57'
MIXED_TINT = '#f6ead8'
CMAP = LinearSegmentedColormap.from_list('prob', ['#f4f8fe', '#9dc8f7', '#338ced', '#1757ac', '#0e3d7e'])

# Panel C requirements (brief) and what was found locally.
C_MISSING = [
    'Core-unit table: depth-matched Grassberger joint-entropy age slopes (bits/decade) for 13_ReprPC and 1_TssA in the '
    'eight deduplicated core units (three T-cell subsets averaged into one unit), k = 5: not found.',
    'The same core-unit table at k = 3 (counts marginalized to three CpGs): not found.',
    'Thirteen-lineage k = 5 per-lineage table (including the three additional epithelial lineages): not found.',
    'Series for the primary depth (>= 8 reads, cap 80, five draws), the >= 15-read sensitivity and the empirical-entropy '
    'comparison: described in the manuscript Methods only; no tables found.',
    'Compatible intervals for any of these series: none found.',
]
C_NOT_MATCHED = ('Packet table fig1/candidate_A/panel_b_data.csv (and figs2_to_6/fig4/plot_data/a1_loyfer_continuous_age_slopes.csv) '
                 'has 10 lineages at k = 5 only, from the v4 pipeline (matched to the minimum donor depth, one draw, no 80-read cap), '
                 'and deduplicates by dropping two T-cell subsets rather than averaging them; it lacks the three epithelial lineages. '
                 'Its definitions do not match the manuscript read-level figure, so it is not plotted. Values in '
                 'fig4_relabelled.pdf exist only as artwork and are not digitized.')


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Packet:
    """Read-only access to checksum-verified members of the review packet zip."""

    def __init__(self, path: Path):
        self.path = path
        self.zf = zipfile.ZipFile(path)
        sums = self.zf.read(PACKET_ROOT + 'SHA256SUMS.txt').decode()
        self.sums = {}
        for line in sums.splitlines():
            parts = line.split()
            if len(parts) == 2:
                self.sums[parts[1]] = parts[0]

    def read(self, member: str) -> tuple[bytes, str]:
        data = self.zf.read(PACKET_ROOT + member)
        digest = sha256(data)
        if self.sums.get(member) != digest:
            raise ValueError(f'{member}: checksum {digest[:16]} does not match SHA256SUMS.txt')
        return data, digest


def checks_table(rows):
    t = pd.DataFrame(rows)
    if not t.passed.all():
        raise ValueError('Checks failed:\n' + t[~t.passed].to_string(index=False))
    return t


# ---------------------------------------------------------------- Panel A (mathematics)
def grid_metrics(p: np.ndarray) -> dict:
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (2, 2) or np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError('A two-CpG grid needs four non-negative probabilities summing to 1')
    def h(x):
        x = x[x > 0]
        return float(-(x * np.log2(x)).sum())
    m1, m2 = p.sum(axis=1), p.sum(axis=0)  # rows: CpG 1 state; columns: CpG 2 state (index 1 = methylated)
    joint = h(p.ravel())
    return dict(marg1_meth=float(m1[1]), marg2_meth=float(m2[1]), joint_entropy=joint, total_correlation=h(m1) + h(m2) - joint)


GRIDS = [('Coordinated states', np.array([[0.5, 0.0], [0.0, 0.5]]), (1.0, 1.0)),
         ('Independent states', np.array([[0.25, 0.25], [0.25, 0.25]]), (2.0, 0.0))]


def draw_state(ax, x, y, methylated, size=4.2, transform=None, clip=False):
    ax.plot([x], [y], marker='o', ms=size, mew=0.9, mec=METH_INK, mfc=METH_INK if methylated else 'white',
            transform=transform or ax.transData, clip_on=clip, ls='none', zorder=5)


def draw_grid(ax, p, title, met):
    norm = Normalize(0, 0.5)
    for i in range(2):          # CpG 1 state, row (0 = unmethylated on top)
        for j in range(2):      # CpG 2 state, column
            v = p[i, j]
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, facecolor=CMAP(norm(v)), edgecolor='white', lw=1.2))
            ax.text(j + 0.5, 1.5 - i, f'{v:g}', ha='center', va='center', fontsize=7,
                    color='white' if v > 0.3 else INK)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect('equal'); ax.set_axis_off()
    for k, meth in enumerate([False, True]):
        draw_state(ax, -0.22, 1.5 - k, meth, clip=False)               # CpG 1 state (rows)
        draw_state(ax, k + 0.5, 2.22, meth, clip=False)               # CpG 2 state (columns)
        ax.text(2.12, 1.5 - k, f'{p[k].sum():g}', ha='left', va='center', fontsize=6.3, color=SECONDARY)
        ax.text(k + 0.5, -0.17, f'{p[:, k].sum():g}', ha='center', va='top', fontsize=6.3, color=SECONDARY)
    ax.text(-0.5, 1.0, 'CpG 1', rotation=90, ha='center', va='center', fontsize=6.3, color=SECONDARY)
    ax.text(1.0, 2.5, 'CpG 2', ha='center', va='bottom', fontsize=6.3, color=SECONDARY)
    ax.text(1.0, 2.95, title, ha='center', va='bottom', fontsize=7, color=INK)
    ax.text(1.0, -0.62, f'Joint entropy {met["joint_entropy"]:g} bit{"s" if met["joint_entropy"] != 1 else ""}\n'
            f'Total correlation {met["total_correlation"]:g} bit{"s" if met["total_correlation"] != 1 else ""}',
            ha='center', va='top', fontsize=6.5, color=INK, linespacing=1.4)


# ---------------------------------------------------------------- Panel B (data)
def load_b(pk: Packet, ck: list):
    raw_s, h_s = pk.read(M_SUMMARY)
    raw_r, h_r = pk.read(M_READS)
    ck.append(dict(panel='B', check='packet checksums (summary, reads) match SHA256SUMS.txt', expected='match',
                   observed=f'{h_s[:16]}, {h_r[:16]}', passed=True, source='SHA256SUMS.txt'))
    s = pd.read_csv(io.BytesIO(raw_s), sep='\t')
    r = pd.read_csv(io.BytesIO(raw_r), sep='\t', dtype={'haplotype_str': str})
    out = {}
    for gene, state, region, (eb, eh, emix) in B_LOCI:
        row = s[(s.gene == gene) & (s.age_group == B_GROUP)]
        if len(row) != 1:
            raise ValueError(f'{M_SUMMARY}: expected one {gene} {B_GROUP} row')
        row = row.iloc[0]
        betas = row[[f'cpg{i}_beta' for i in range(1, 6)]].to_numpy(float)
        def add(name, exp, obs, ok):
            ck.append(dict(panel='B', check=f'{gene}: {name}', expected=exp, observed=obs, passed=bool(ok), source=M_SUMMARY))
        add('lineage/group (white blood cells, younger donors)', B_GROUP, row.age_group, row.age_group == B_GROUP)
        add('region (ChromHMM)', state, row.chromhmm_state, row.chromhmm_state == state)
        add('block length (CpGs with a beta column)', 5, int(np.isfinite(betas).sum()), np.isfinite(betas).sum() == 5)
        add('donors; matched reads per donor', '4; 20', f'{int(row.n_donors)}; {int(row.d_matched_per_donor)}',
            int(row.n_donors) == 4 and int(row.d_matched_per_donor) == 20)
        add('mean methylation (3 dp)', eb, round(float(row.mean_beta), 3), round(float(row.mean_beta), 3) == eb)
        add('mean of the five CpG fractions equals block mean', float(row.mean_beta), float(betas.mean()), np.isclose(betas.mean(), row.mean_beta, atol=1e-6))
        add('reported entropy equals plug-in column h_plugin_bits (2 dp)', eh, round(float(row.h_plugin_bits), 2), round(float(row.h_plugin_bits), 2) == eh)
        add('reported entropy is not the Grassberger or Miller-Madow value', f'!= {eh}',
            f'GB {row.h_gb_bits:.3f}; MM {row.h_mm_bits:.3f}', round(float(row.h_gb_bits), 2) != eh and round(float(row.h_mm_bits), 2) != eh)
        add('mixed reads = PDR, % (0 dp)', emix, round(100 * float(row.pdr)), round(100 * float(row.pdr)) == emix)
        rd = r[(r.gene == gene) & (r.age_group == B_GROUP)].copy()
        cp = rd[[f'cpg{i}' for i in range(1, 6)]].to_numpy(int)
        nm = cp.sum(axis=1)
        ok_reads = len(rd) == 32 and rd.donor_gsm.nunique() == 4 and (rd.groupby('donor_gsm').size() == 8).all() \
            and set(np.unique(cp)) <= {0, 1} and (nm == rd.n_meth_cpgs.to_numpy()).all() \
            and (((nm >= 1) & (nm <= 4)).astype(int) == rd.is_discordant.to_numpy()).all()
        ck.append(dict(panel='B', check=f'{gene}: displayed reads (32 = 8 per donor x 4; calls 0/1; counts consistent)',
                       expected='consistent', observed=f'{len(rd)} reads, {rd.donor_gsm.nunique()} donors', passed=bool(ok_reads), source=M_READS))
        pat = pd.Series([''.join(map(str, c)) for c in cp])
        counts = pat.value_counts()
        order = sorted(counts.index, key=lambda q: (q.count('1'), q[::-1]))  # 00000 first, 11111 last
        out[gene] = dict(row=row, betas=betas, region=region, patterns=[(q, int(counts[q])) for q in order],
                         n_display=len(rd), donors=sorted(rd.donor_age.unique().tolist()), sha_s=h_s, sha_r=h_r)
    return out


def draw_locus(fig, ax_beta, ax_pat, gene, d, n_rows_max):
    betas, pats = d['betas'], d['patterns']
    x = np.arange(5)
    ax_beta.bar(x, betas, width=0.62, color=METH_INK, alpha=0.8)
    for xi, b in zip(x, betas):
        ax_beta.text(xi, b + 0.05, f'{b:.3f}', ha='center', va='bottom', fontsize=5.6, color=INK, rotation=90)
    ax_beta.set_xlim(-0.6, 8.6); ax_beta.set_ylim(0, 1.3)
    ax_beta.set_yticks([]); ax_beta.set_xticks([])
    for sp in ('left', 'top', 'right'):
        ax_beta.spines[sp].set_visible(False)
    ax_beta.spines['bottom'].set_bounds(-0.4, 4.4)
    ax_beta.text(-0.75, 0.25, r'$\beta_j$', ha='right', va='center', fontsize=6.5, color=INK)

    n = len(pats)
    for k, (q, c) in enumerate(pats):
        y = -k
        mixed = 0 < q.count('1') < 5
        if mixed:
            ax_pat.add_patch(Rectangle((-0.5, y - 0.5), 5.0, 1.0, facecolor=MIXED_TINT, edgecolor='none', zorder=1))
        ax_pat.plot([0, 4], [y, y], color='#c9d3de', lw=0.5, zorder=2)
        for xi, bit in enumerate(q):
            draw_state(ax_pat, xi, y, bit == '1', size=3.6, clip=True)
        share = c / d['n_display']
        ax_pat.add_patch(Rectangle((5.0, y - 0.32), share * 6.0, 0.64, facecolor='#8a96a6', edgecolor='none', zorder=2))
        ax_pat.text(5.0 + share * 6.0 + 0.15, y, str(c), ha='left', va='center', fontsize=5.8, color=INK)
    ax_pat.set_xlim(-0.6, 8.6); ax_pat.set_ylim(-(n_rows_max - 0.5), 0.6)
    ax_pat.set_axis_off()
    ax_pat.text(5.0, 1.0, f'reads (of {d["n_display"]})', ha='left', va='bottom', fontsize=5.8, color=SECONDARY)
    for xi in x:
        ax_pat.text(xi, -(n - 0.5) - 0.35, str(xi + 1), ha='center', va='top', fontsize=5.8, color=SECONDARY)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--packet', type=Path, default=DOWNLOADS / 'ITOA_FIGURE_REVIEW_PACKET.zip')
    ap.add_argument('--examples-pdf', type=Path, default=DOWNLOADS / 'Figure1_Real_WGBS.pdf')
    ap.add_argument('--manuscript-zip', type=Path, default=DOWNLOADS / 'ITOA_final_LaTeX.zip')
    opt = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ck, plotted = [], []

    # Panel A: exact mathematics
    mets = []
    for title, p, (eh, etc) in GRIDS:
        m = grid_metrics(p); mets.append(m)
        ok = np.isclose(m['joint_entropy'], eh) and np.isclose(m['total_correlation'], etc) and \
            np.isclose(m['marg1_meth'], 0.5) and np.isclose(m['marg2_meth'], 0.5)
        ck.append(dict(panel='A', check=f'{title}: marginals 0.5; joint entropy {eh:g} b; total correlation {etc:g} b',
                       expected=f'0.5, 0.5, {eh:g}, {etc:g}', observed=f'{m["marg1_meth"]:g}, {m["marg2_meth"]:g}, '
                       f'{m["joint_entropy"]:g}, {m["total_correlation"]:g}', passed=bool(ok), source='computed'))
        for i in range(2):
            for j in range(2):
                plotted.append(dict(panel='A', element=title, item=f'P(CpG1={i}, CpG2={j})', value=p[i, j], unit='probability',
                                    source='mathematical example (brief)', source_column='', sha256=''))
        for k, v in m.items():
            plotted.append(dict(panel='A', element=title, item=k, value=v, unit='bits' if 'entropy' in k or 'correlation' in k else 'probability',
                                source='computed from the grid', source_column='', sha256=''))

    # Panel B: packet tables
    pk = Packet(opt.packet)
    B = load_b(pk, ck)
    checks = checks_table(ck)

    with style():
        H = 152
        fig = plt.figure(figsize=(180 * MM, H * MM))
        ax = lambda x, y, w, h: fig.add_axes([x / 180, y / H, w / 180, h / H])
        letter = lambda x, y, t: fig.text(x / 180, y / H, t, fontsize=10, fontweight='bold', va='top')
        text = lambda x, y, t, **k: fig.text(x / 180, y / H, t, va='top', **{'fontsize': 7.5, 'color': INK, **k})

        # ---- A
        letter(2, 149.5, 'A')
        text(7, 149.2, 'Mathematical example: two CpGs')
        text(7, 145.3, 'Same marginal methylation (0.5 at each site),\ndifferent joint structure', fontsize=6.5, color=SECONDARY, linespacing=1.35)
        for (title, p, _), m, x0 in zip(GRIDS, mets, (14, 49)):
            draw_grid(ax(x0, 98, 24, 24), p, title, m)
        cax = ax(14, 76, 59, 2.4)
        sm = plt.cm.ScalarMappable(norm=Normalize(0, 0.5), cmap=CMAP)
        cb = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=[0, 0.25, 0.5])
        cb.solids.set_rasterized(False)  # keep the gradient vector in PDF/SVG
        cb.solids.set_edgecolor('face')  # no hairline seams between vector segments
        cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6, length=2)
        cb.set_label('Joint-state probability (both grids share this scale)', fontsize=6.3, color=SECONDARY, labelpad=2)
        # encoding key (shared with B)
        kx = ax(14, 62, 60, 6); kx.set_xlim(0, 10); kx.set_ylim(0, 1); kx.set_axis_off()
        draw_state(kx, 0.3, 0.5, True); kx.text(0.65, 0.5, 'methylated CpG', va='center', fontsize=6.3)
        draw_state(kx, 4.0, 0.5, False); kx.text(4.35, 0.5, 'unmethylated CpG', va='center', fontsize=6.3)
        text(14, 59.5, 'Margins: row and column sums, the probability of\neach CpG state; each CpG is methylated with\nprobability 0.5. Same circle encoding in B.', fontsize=6.3, color=SECONDARY, linespacing=1.35)

        # ---- B
        letter(80, 149.5, 'B')
        text(85, 149.2, 'Observed read patterns: white blood cells, younger donors')
        ages = B['SGCE']['donors']
        text(85, 145.3, f'Illustrative 5-CpG loci (GSE186458; hg19). Donors aged {int(min(ages))}–{int(max(ages))} y (n = {len(ages)}).',
             fontsize=6.5, color=SECONDARY)
        n_rows_max = max(len(d['patterns']) for d in B.values())
        for (gene, _, _, _), x0 in zip(B_LOCI, (84, 133)):
            d = B[gene]; row = d['row']
            text(x0 + 2, 141.6, gene, fontsize=8, fontweight='bold')
            text(x0 + 2, 137.8, d['region'], fontsize=6.3, color=SECONDARY)
            fig.text((x0 + 2) / 180, 134.7 / H, f'{row.chrom}:{int(row.start_bp_hg19):,}–{int(row.end_bp_hg19):,}',
                     fontsize=5.8, color=SECONDARY, va='top')
            ab = ax(x0, 119.5, 44, 11.5); ap_ = ax(x0, 71, 44, 48)
            draw_locus(fig, ab, ap_, gene, d, n_rows_max)
            text(x0 + 2, 67.5, f'Mean methylation {row.mean_beta:.3f}\n'
                 f'Joint entropy {row.h_plugin_bits:.2f} bits per block\n'
                 f'Mixed reads {100 * row.pdr:.0f}%', fontsize=6.5, linespacing=1.4)
            for k, b in enumerate(d['betas'], start=1):
                plotted.append(dict(panel='B', element=gene, item=f'cpg{k}_beta', value=b, unit='methylation fraction',
                                    source=M_SUMMARY, source_column=f'cpg{k}_beta (age_group={B_GROUP})', sha256=d['sha_s']))
            for item, col, unit in (('mean methylation', 'mean_beta', 'methylation fraction'),
                                    ('joint entropy (plug-in)', 'h_plugin_bits', 'bits per 5-CpG block'),
                                    ('mixed reads (1-4 of 5 CpGs methylated)', 'pdr', 'fraction of reads'),
                                    ('joint entropy (Grassberger; not displayed)', 'h_gb_bits', 'bits per 5-CpG block')):
                plotted.append(dict(panel='B', element=gene, item=item, value=float(row[col]), unit=unit, source=M_SUMMARY,
                                    source_column=f'{col} (age_group={B_GROUP})', sha256=d['sha_s']))
            for q, c in d['patterns']:
                plotted.append(dict(panel='B', element=gene, item=f'pattern {q}', value=c, unit=f'reads of {d["n_display"]} displayed',
                                    source=M_READS, source_column=f'cpg1..cpg5 (age_group={B_GROUP})', sha256=d['sha_r']))
        text(84, 55.5, textwrap.fill(
            'Rows: distinct patterns among the 32 displayed reads (8 per donor, drawn without replacement), mixed patterns shaded; '
            'bars: number of displayed reads with that pattern. Bars above: fraction methylated at each CpG. Statistics: '
            'donor means of 100 draws of 20 reads per donor; joint entropy is the plug-in (empirical) estimate. '
            'Similar block means do not imply matched CpG fractions.', 94), fontsize=6, color=SECONDARY, linespacing=1.35)

        # ---- C
        letter(2, 37.5, 'C')
        text(7, 37.2, 'Polycomb minus active-promoter joint-entropy slopes (13_ReprPC − 1_TssA; Grassberger, bits per decade)')
        pc = ax(7, 3, 171, 30)
        pc.set_axis_off()
        msg = 'PENDING: provenance-matched source tables not found.\n' + '\n'.join(
            textwrap.fill('• ' + m, 150, subsequent_indent='  ') for m in C_MISSING) + '\n' + textwrap.fill(
            'Not substituted: ' + C_NOT_MATCHED, 150)
        pc.text(0.0, 1.0, msg, transform=pc.transAxes, ha='left', va='top', fontsize=6, color=SECONDARY, linespacing=1.35)

        for ext in ('pdf', 'svg'):
            fig.savefig(OUT / f'{NAME}.{ext}')
        plt.close(fig)

    # Source-file mapping
    pk_sha = sha256(opt.packet.read_bytes())
    sources = [
        dict(source='Figure review packet', path=str(opt.packet), member='', sha256=pk_sha, role='container', status='USED', note='members verified against SHA256SUMS.txt'),
        dict(source='Packet table', path=str(opt.packet), member=PACKET_ROOT + M_SUMMARY, sha256=B['SGCE']['sha_s'], role='Panel B statistics and CpG fractions',
             status='USED', note='rows age_group=Young_21_39_n4, genes SGCE and B4GALNT1; entropy column h_plugin_bits'),
        dict(source='Packet table', path=str(opt.packet), member=PACKET_ROOT + M_READS, sha256=B['SGCE']['sha_r'], role='Panel B displayed reads',
             status='USED', note='32 displayed reads per block; same reads as the Figure1_Real_WGBS artwork'),
        dict(source='Figure1_Real_WGBS.pdf', path=str(opt.examples_pdf), member='', sha256=sha256(opt.examples_pdf.read_bytes()) if opt.examples_pdf.exists() else 'missing',
             role='Panel B label cross-check (0.484/1.39/9%; 0.463/3.61/78%)', status='REFERENCE_ONLY', note='artwork; no values read from graphics'),
        dict(source='Manuscript read-level figure', path=str(opt.manuscript_zip), member='figures/fig4_relabelled.pdf', sha256='',
             role='Panel C definitions (core units, k = 3/5, 13 lineages)', status='REFERENCE_ONLY', note='artwork only; values not digitized'),
        dict(source='Packet table', path=str(opt.packet), member=PACKET_ROOT + M_SLOPES10, sha256=pk.sums.get(M_SLOPES10, ''),
             role='candidate for Panel C', status='NOT_PROVENANCE_MATCHED', note=C_NOT_MATCHED),
    ] + [dict(source='Panel C input', path='', member='', sha256='', role='Panel C', status='MISSING', note=m) for m in C_MISSING]
    pd.DataFrame(sources).to_csv(OUT / f'{NAME}_source_map.csv', index=False)
    pd.DataFrame(plotted).to_csv(OUT / f'{NAME}_plotted_values.csv', index=False)
    checks.to_csv(OUT / f'{NAME}_checks.csv', index=False)
    print('Panel A: drawn (mathematical example)\nPanel B: drawn\nPanel C: PENDING - missing:')
    for m in C_MISSING:
        print('  -', m)
    print(f'Checks passed: {int(checks.passed.sum())}/{len(checks)}\nWrote {OUT}')


if __name__ == '__main__':
    main()
