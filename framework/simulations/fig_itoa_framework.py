#!/usr/bin/env python3
"""Theoretical Figure 1 (fig_itoa_framework.pdf): six panels A-F, all analytical.

Redraws the manuscript's toy_fidelity/toy_information panels plus the two
identities (previously a LaTeX table) as one vector PDF, with the notation of
the framework section:
A  H(p), JSD(p, 0) [bits] and p^2 [squared fraction, own scale] on p in [0, 1].
B  Five samples: fixed variance with a common mean shift; fourfold variance at a
   fixed mean. Mean ticks and L_N = 10 log10(N / N^Y) labelled.
C  Two equally weighted groups at 0.5 - a and 0.5 + a: H(0.5 - a), 1 - H(0.5 - a)
   [bits] and variance a^2 [own scale].
D  Balanced binary symmetric channel: 1 - H(e), H(e) [bits] and e [probability].
E/F The quadratic and KL identities with group-shift and heterogeneity terms.
Curves use itoa.core.metrics (exact; 0 log 0 = 0). No data are shown.
    .venv/bin/python analyses/theory/fig_itoa_framework.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.transforms
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from itoa.core.metrics import entropy as H, jsd
from itoa.plotting.figure_components import MM, INK, SECONDARY, GRID, AXIS, SERIES, style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/theory'
NAME = 'fig_itoa_framework.pdf'

UNCERTAINTY = '#C47B28'   # entropies (manuscript orange)
DIVERGENCE = '#257de0'    # reference divergence (JSD)
INFORMATION = '#00b894'   # information terms (I_het, retained information)
NONBIT = '#69757E'        # quantities not in bits (p^2, a^2, e): dashed, own axis
DASH = (0, (4, 2))


def checks():
    """Exact identities behind the panels; raises on failure."""
    p = np.linspace(0, 1, 1001)
    assert np.allclose(jsd(p, np.zeros_like(p)), H(p / 2) - H(p) / 2, atol=1e-12)
    assert H(np.array([0.0, 1.0])).tolist() == [0.0, 0.0] and np.isclose(H(np.array([0.5]))[0], 1.0)
    a = np.linspace(0, 0.5, 501)
    i_het = jsd(0.5 - a, 0.5 + a)  # equal weights: H(pooled) - mean H(within)
    assert np.allclose(i_het, 1 - H(0.5 - a), atol=1e-12)
    ref = np.array([.15, .20, .25, .30, .35]); spread = np.array([.05, .15, .25, .35, .45])
    assert np.isclose(spread.var() / ref.var(), 4.0) and np.isclose((ref + .30).var(), ref.var())
    e = 0.15
    assert round(1 - H(np.array([e]))[0], 3) == 0.390 and round(H(np.array([e]))[0], 3) == 0.610
    return dict(L_N_fourfold=10 * np.log10(4.0))


def panel_head(fig, x, y, letter, title, H_):
    fig.text(x / 180, y / H_, letter, fontsize=10, fontweight='bold', va='top')
    fig.text((x + 5) / 180, (y - 0.3) / H_, title, fontsize=7.5, va='top', color=INK)


def strip(ax, xlabel, ylabel, ylim, yticks):
    ax.set_ylim(*ylim); ax.set_yticks(yticks)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel, fontsize=6.3, color=SECONDARY, labelpad=3)
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.tick_params(axis='y', labelsize=6)


def main_axis(ax, ylabel='Bits'):
    ax.set_ylabel(ylabel); ax.set_ylim(0, 1.06); ax.set_yticks([0, 0.5, 1])
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.tick_params(axis='x', labelbottom=False)


def brace(fig, x0, x1, y, h, **kw):
    """Under-brace in figure coordinates from x0 to x1 at height y (tips point up)."""
    xm = (x0 + x1) / 2; d = min(0.006, (x1 - x0) / 6)
    fig.add_artist(Line2D([x0, x0, xm - d, xm, xm + d, x1, x1], [y + h, y, y, y - h, y, y, y + h],
                          transform=fig.transFigure, lw=0.6, color=kw.get('color', SECONDARY)))


def identity(fig, x0, y0, pieces, fs=8.5):
    """Typeset an identity term by term; pieces are (mathtext, label or None)."""
    r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); x = x0; low = []
    for tex, lab in pieces:
        t = fig.text(x, y0, tex, fontsize=fs, va='baseline', ha='left')
        bb = t.get_window_extent(r).transformed(inv)
        if lab:
            low.append((bb.x0, bb.x1, bb.y0, lab))
        x = bb.x1 + 0.006
    ybr = min(b[2] for b in low) - 0.006
    for x0_, x1_, _, lab in low:
        brace(fig, x0_, x1_, ybr, 0.006)
        fig.text((x0_ + x1_) / 2, ybr - 0.011, lab, ha='center', va='top', fontsize=6.3, color=INK, linespacing=1.3)
    return ybr


def main():
    vals = checks()
    OUT.mkdir(parents=True, exist_ok=True)
    W, Hh = 180, 176
    with style():
        plt.rcParams['mathtext.fontset'] = 'stix'  # italic serif symbols, as in the manuscript
        fig = plt.figure(figsize=(W * MM, Hh * MM))
        ax = lambda x, y, w, h: fig.add_axes([x / W, y / Hh, w / W, h / Hh])

        # ---------------- A
        panel_head(fig, 2, 173, 'A', 'Uncertainty and mismatch from an unmethylated reference', Hh)
        p = np.linspace(0, 1, 1001)
        a1, a2 = ax(17, 132, 66, 33), ax(17, 116, 66, 12)
        a1.plot(p, H(p), color=UNCERTAINTY, lw=1.4)
        a1.plot(p, jsd(p, np.zeros_like(p)), color=DIVERGENCE, lw=1.4)
        a1.axvline(0.5, color=AXIS, lw=0.6, ls=':')
        a1.text(0.5, 1.035, 'Entropy $H(p)$', color=INK, fontsize=6.5, ha='center', va='bottom')
        a1.text(0.6, 0.27, 'Reference divergence\n' + r'$\mathrm{JSD}(p,0)$', color=INK, fontsize=6.5, va='top', linespacing=1.35)
        a1.annotate('', xy=(0.66, 0.44), xytext=(0.66, 0.29), arrowprops=dict(arrowstyle='-', lw=0.5, color=SECONDARY))
        main_axis(a1); a1.set_xlim(0, 1)
        a2.plot(p, p ** 2, color=NONBIT, lw=1.3, ls=DASH)
        a2.text(0.03, 0.62, r'$p^2$, squared deviation from 0', color=INK, fontsize=6.3, va='center')
        a2.set_xlim(0, 1); strip(a2, 'Methylation fraction $p$', 'Squared\nfraction', (0, 1.05), [0, 1])

        # ---------------- B
        panel_head(fig, 94, 173, 'B', 'Common mean shift versus fourfold variance', Hh)
        b = ax(99, 121, 46, 44)
        ref = np.array([.15, .20, .25, .30, .35]); mu_y = ref.mean(); n_y = ref.var()
        cases = [('Youthful reference', ref, dict(marker='o', mfc='white', mec=INK, color=INK)),
                 ('Common mean shift, fixed variance', ref + 0.30, dict(marker=SERIES['drift'].marker, mfc=SERIES['drift'].color,
                                                                         mec=SERIES['drift'].color, color=SERIES['drift'].color)),
                 ('Fourfold variance, fixed mean', np.array([.05, .15, .25, .35, .45]),
                  dict(marker=SERIES['dispersion'].marker, mfc=SERIES['dispersion'].color, mec=SERIES['dispersion'].color,
                       color=SERIES['dispersion'].color))]
        b.axvline(mu_y, color=AXIS, lw=0.7, ls=':', zorder=0)
        side = matplotlib.transforms.blended_transform_factory(b.transAxes, b.transData)
        for k, (lab, v, st) in enumerate(cases):
            y = (2.4, 1.2, 0.0)[k]; mu = v.mean(); n = v.var(); bdr = (mu - mu_y) ** 2
            ln = round(10 * np.log10(n / n_y), 1) + 0.0  # avoid printing -0.0
            b.text(0.0, y + 0.38, lab, ha='left', va='bottom', fontsize=6.5, color=INK)
            b.plot([v.min(), v.max()], [y, y], color=st['color'], lw=0.9, zorder=1)
            b.plot(v, np.full(5, y), ls='none', marker=st['marker'], ms=5, mfc=st['mfc'], mec=st['mec'], mew=1.0, zorder=3)
            b.plot([mu, mu], [y - 0.2, y + 0.2], color=INK, lw=1.6, zorder=4)
            sym = r'\mu^{Y}' if k == 0 else r'\mu'
            b.text(mu, y - 0.24, f'${sym}={mu:.2f}$', ha='center', va='top', fontsize=6.3, color=INK)
            if k == 0:
                txt = f'$N^{{Y}}={n_y:.3f}$\nreference'
            else:
                txt = f'$\\delta={mu - mu_y:+.2f}$,  $B={bdr:.3f}$\n$N={n:.3f}$,  $L_N={ln:+.1f}$ dB' if ln else f'$\\delta={mu - mu_y:+.2f}$,  $B={bdr:.3f}$\n$N={n:.3f}$,  $L_N=0.0$ dB'
            b.text(1.05, y, txt, transform=side, ha='left', va='center', fontsize=6.5, color=INK, linespacing=1.45, clip_on=False)
        b.set_xlim(0, 0.7); b.set_ylim(-0.6, 3.1); b.set_xticks([0, 0.2, 0.4, 0.6])
        b.set_yticks([]); b.spines['left'].set_visible(False)
        b.set_xlabel(r'Methylation fraction $\beta_i$ of five samples')
        fig.text(99 / W, 110.4 / Hh, r'Ticks: group means.  $L_N=10\,\log_{10}(N/N^{Y})$;' + '\n'
                 f'a fourfold variance increase gives {vals["L_N_fourfold"]:.2f} dB.', fontsize=6.2, color=SECONDARY, va='top', linespacing=1.4)

        # ---------------- C
        panel_head(fig, 2, 101, 'C', 'Uncertainty within and between samples', Hh)
        a = np.linspace(0, 0.5, 501)
        within = H(0.5 - a); het = jsd(0.5 - a, 0.5 + a)
        c1, c2 = ax(17, 61, 66, 32), ax(17, 45, 66, 12)
        c1.fill_between(a, 0, within, color=UNCERTAINTY, alpha=0.85, lw=0)
        c1.fill_between(a, within, within + het, color=INFORMATION, alpha=0.85, lw=0)
        c1.plot(a, within + het, color=INK, lw=0.8)
        c1.text(0.02, 1.035, r'Pooled entropy $H(\mu)=1$ bit', fontsize=6.5, va='bottom', color=INK)
        c1.text(0.03, 0.42, 'Within-sample entropy\n' + r'$H(M\mid S,t)=H(0.5-a)$', fontsize=6.3, color='white', va='center', linespacing=1.35)
        c1.text(0.49, 0.90, 'Heterogeneity\n' + r'$I(M;S\mid t)=1-H(0.5-a)$', fontsize=6.3, color=INK, va='center', ha='right', linespacing=1.35)
        main_axis(c1); c1.set_xlim(0, 0.5); c1.set_axisbelow(True); c1.grid(False)
        c2.plot(a, a ** 2, color=NONBIT, lw=1.3, ls=DASH)
        c2.text(0.015, 0.19, r'Variance $a^2$ (dashed)', fontsize=6.3, color=INK, va='center')
        c2.set_xlim(0, 0.5); strip(c2, r'Group offset $a$; equal-weight groups at $0.5-a$ and $0.5+a$', 'Squared\nfraction', (0, 0.26), [0, 0.25])

        # ---------------- D
        panel_head(fig, 94, 101, 'D', 'Retained information in a binary symmetric channel', Hh)
        e = np.linspace(0, 0.5, 501)
        d1, d2 = ax(108, 61, 66, 32), ax(108, 45, 66, 12)
        d1.plot(e, 1 - H(e), color=INFORMATION, lw=1.4)
        d1.plot(e, H(e), color=UNCERTAINTY, lw=1.4)
        e0 = 0.15; h0 = float(H(np.array([e0]))[0])
        d1.axvline(e0, color=AXIS, lw=0.6, ls=':')
        d1.plot([e0, e0], [1 - h0, h0], ls='none', marker='o', ms=3, color=INK, zorder=4)
        d1.text(e0 - 0.008, 1 - h0 - 0.02, f'{1 - h0:.3f}', fontsize=6, va='top', ha='right', color=INK)
        d1.text(e0 - 0.008, h0 + 0.02, f'{h0:.3f}', fontsize=6, va='bottom', ha='right', color=INK)
        d1.text(0.30, 0.17, 'Retained information\n' + r'$I(M_Y;M_t)=1-H(e)$', fontsize=6.3, color=INK, va='center', linespacing=1.35)
        d1.text(0.30, 0.86, 'Conditional entropy\n' + r'$H(M_Y\mid M_t)=H(e)$', fontsize=6.3, color=INK, va='center', linespacing=1.35)
        main_axis(d1); d1.set_xlim(0, 0.5)
        d2.plot(e, e, color=NONBIT, lw=1.3, ls=DASH)
        d2.text(0.015, 0.40, r'Flip probability $e$ (dashed)', fontsize=6.3, color=INK, va='center')
        d2.set_xlim(0, 0.5); strip(d2, 'Independent flip probability $e$', 'Probability', (0, 0.52), [0, 0.5])

        # ---------------- E / F
        panel_head(fig, 2, 30, 'E', 'Quadratic representation', Hh)
        panel_head(fig, 94, 30, 'F', 'Probabilistic representation', Hh)
        ye = 20 / Hh
        y1 = identity(fig, 8 / W, ye, [(r'$\mathbb{E}_i[(\beta_{ij}-\mu_j^{Y})^2]$', '$D_j$\ntotal departure'), ('$=$', None),
                                        (r'$(\mu_j-\mu_j^{Y})^2$', '$B_j$\ngroup shift'), ('$+$', None),
                                        (r'$\mathrm{Var}_i(\beta_{ij})$', '$N_j$\nheterogeneity')])
        y2 = identity(fig, 99 / W, ye, [(r'$\mathbb{E}_S[D_{\mathrm{KL}}(P_S\Vert P_Y)]$', 'mean over evaluation\nunits $S$'), ('$=$', None),
                                         (r'$D_{\mathrm{KL}}(P_t\Vert P_Y)$', 'group shift'), ('$+$', None),
                                         (r'$I(M;S\mid t)$', 'heterogeneity')])
        fig.text(8 / W, 6.0 / Hh, r'Squared methylation fraction: $B_j$ is systematic drift, $N_j$ dispersion', fontsize=6.2, color=SECONDARY, va='top')
        fig.text(99 / W, 6.0 / Hh, r'Bits; requires $P_Y>0$ wherever $P_t>0$', fontsize=6.2, color=SECONDARY, va='top')
        fig.text(178 / W, 1.2 / Hh, 'All panels are theoretical examples.', fontsize=6, color=SECONDARY, ha='right', va='bottom')
        fig.savefig(OUT / NAME)
        plt.close(fig)
    print(f'Checks passed; L_N for fourfold variance = {vals["L_N_fourfold"]:.4f} dB\nWrote {OUT / NAME}')


if __name__ == '__main__':
    main()
