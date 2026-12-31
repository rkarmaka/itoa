"""Shared components for ITOA publication figures.

Table-driven: callers pass values read from exported results, already scaled for
display. Nothing here recalculates a scientific metric.

The quadratic-decomposition component is shared by the MESA (GSE56046) aging
figure and the embryo (GSE121708) developmental figure. The point estimators
match (raw squared mean shift B = mean[(p - q)^2] and raw dispersion
V = mean[Var(b)] with a population denominator). The interval estimators and
sampling units do not match, so callers must name both:

* ``unit``: whose dispersion it is ("donor" for MESA, "unit" for embryo
  pseudobulk units). Between-donor dispersion is not cell-to-cell variability.
* ``interval_label``: what the whiskers are (a bootstrap percentile interval,
  or a reference-split range, which is not a confidence interval).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import matplotlib as mpl
import numpy as np

MM = 1 / 25.4  # inches per millimetre

INK = '#191919'
SECONDARY = '#666666'
GRID = '#e7e7e7'
AXIS = '#9a9a9a'
HIGHLIGHT = '#ececec'


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    color: str
    marker: str
    linestyle: object
    filled: bool = True


# Fixed identities: a component keeps its colour, marker and line in every figure.
# Hues are slots of the validated dataviz palette; red vs dark yellow sits in the
# CVD warning band, so marker, line style and direct labels carry identity too.
SERIES = {
    'kl_forward': SeriesStyle('KL divergence', '#257de0', 'o', '-'),
    'entropy': SeriesStyle('Marginal entropy', '#008a17', 's', '-'),
    'dispersion': SeriesStyle('Raw between-{unit} dispersion', '#ec4647', 'o', '-'),
    'drift': SeriesStyle('Raw squared mean shift', '#d28e05', '^', (0, (4, 1.8))),
    'total': SeriesStyle('Total squared distortion', INK, 'D', (0, (1, 1.6)), filled=False),
    # Reference trajectories (e.g. distance from an early or a late developmental reference).
    'reference_early': SeriesStyle('{stage} reference', '#6a4ce2', 'o', '-'),
    'reference_late': SeriesStyle('{stage} reference', '#00b894', 's', (0, (4, 1.8))),
}

RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 7,
    'legend.fontsize': 6.5,
    'axes.edgecolor': AXIS,
    'axes.linewidth': 0.6,
    'axes.labelcolor': INK,
    'text.color': INK,
    'xtick.color': AXIS,
    'ytick.color': AXIS,
    'xtick.labelcolor': INK,
    'ytick.labelcolor': INK,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'mathtext.sf': 'Arial',
    'mathtext.cal': 'Arial',
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
}


def style():
    """Context manager with the shared figure style."""
    return mpl.rc_context(RC)


def save_figure(fig, out, name: str, formats: Sequence[str] = ('png', 'pdf', 'svg'), **savefig_kwargs) -> list:
    """Write ``fig`` as ``out/name.<format>`` for each format, then close it. Never overwrites.

    Every target is checked before anything is written, so a refused call leaves no partial set. Keyword arguments go
    to ``Figure.savefig`` unchanged (for example ``dpi``, ``bbox_inches``, ``facecolor``).
    """
    import os
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, f'{name}.{ext}') for ext in formats]
    for path in paths:
        if os.path.exists(path):
            raise FileExistsError(f'refusing to overwrite {path}')
    for path in paths:
        fig.savefig(path, **savefig_kwargs)
    plt.close(fig)
    return paths


def series_label(key: str, unit: str | None = None, **fields) -> str:
    """Series label; placeholders such as {unit} or {stage} must be supplied explicitly."""
    if unit is not None:
        fields['unit'] = unit
    try:
        return SERIES[key].label.format(**fields)
    except KeyError as missing:
        raise ValueError(f'Series {key!r} needs {missing.args[0]!r} named explicitly') from None


def _marker_kwargs(s: SeriesStyle, size: float) -> dict:
    return dict(marker=s.marker, ms=size, mec=s.color, mew=0.9,
                mfc=s.color if s.filled else 'white')


def coefficient_column(ax, rows: Sequence[tuple[str, float, float, float]], key: str, *,
                       xlim: tuple[float, float], highlight: str | None = None,
                       show_labels: bool = True, xlabel: str | None = None,
                       title: str | None = None) -> None:
    """Horizontal point-and-interval column; rows are (label, estimate, low, high), top first."""
    s = SERIES[key]
    labels = [r[0] for r in rows]
    est, lo, hi = (np.array([r[i] for r in rows], dtype=np.float64) for i in (1, 2, 3))
    if not (np.all(np.isfinite(est)) and np.all(lo <= est) and np.all(est <= hi)):
        raise ValueError('Each row needs finite estimate inside its interval')
    if lo.min() < xlim[0] or hi.max() > xlim[1]:
        raise ValueError(f'Intervals span {lo.min():.3g}..{hi.max():.3g}, outside shared limits {xlim}; widen them')
    y = -np.arange(len(rows), dtype=float)
    if highlight is not None:
        k = labels.index(highlight)
        ax.axhspan(y[k] - 0.5, y[k] + 0.5, color=HIGHLIGHT, lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.7, zorder=1)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    ax.hlines(y, lo, hi, color=s.color, lw=1.3, linestyles=s.linestyle, zorder=2)
    ax.plot(est, y, ls='none', zorder=3, **_marker_kwargs(s, 4.2))
    ax.set_xlim(*xlim)
    ax.set_ylim(y[-1] - 0.5, 0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels if show_labels else [])
    ax.tick_params(axis='y', length=0)
    if show_labels and highlight is not None:
        ax.get_yticklabels()[labels.index(highlight)].set_fontweight('bold')
    ax.spines['left'].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc='left', pad=4)


def decomposition_changes(ax, x: Sequence[float], series: Mapping[str, tuple], *, unit: str,
                          dodge: float = 0.0, order: Sequence[str] = ('total', 'dispersion', 'drift'),
                          atol: float = 1e-12) -> dict:
    """Additive quadratic decomposition, one line per component.

    ``series`` maps 'drift', 'dispersion' and optionally 'total' to
    (estimate, low, high) arrays aligned with ``x``. The display is additive, so the
    total estimate must equal drift + dispersion; a finite-sample corrected drift
    is not an additive component and is rejected here.
    """
    if not {'drift', 'dispersion'} <= set(series) or not set(series) <= {'drift', 'dispersion', 'total'}:
        raise ValueError('Additive display takes drift, dispersion and optionally total only')
    x = np.asarray(x, dtype=np.float64)
    arr = {k: tuple(np.asarray(v, dtype=np.float64) for v in series[k]) for k in series}
    if 'total' in arr and not np.allclose(arr['total'][0], arr['drift'][0] + arr['dispersion'][0], rtol=1e-9, atol=atol):
        raise ValueError('Total must equal raw drift + raw dispersion; corrected drift cannot be displayed additively')
    keys = [k for k in order if k in arr]
    offsets = {k: dodge * (i - (len(keys) - 1) / 2) for i, k in enumerate(keys)}
    handles = {}
    for k in keys:
        s = SERIES[k]; est, lo, hi = arr[k]
        if not (np.all(lo <= hi) and len(est) == len(x)):
            raise ValueError(f'Invalid intervals for {k}')
        xx = x + offsets[k]
        ax.vlines(xx, lo, hi, color=s.color, lw=0.9, zorder=2)
        (h,) = ax.plot(xx, est, color=s.color, lw=1.3, ls=s.linestyle, zorder=3,
                       label=series_label(k, unit), **_marker_kwargs(s, 4.0))
        handles[k] = h
    ax.axhline(0, color=AXIS, lw=0.7, zorder=1)
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    return dict(handles=handles, offsets=offsets)


def label_endpoints(ax, x: float, items: Sequence[tuple[str, float]], *, min_gap: float, **text) -> None:
    """Direct labels at the right end of lines, nudged apart by at least ``min_gap`` (data units)."""
    ys = sorted(((y, t) for t, y in items))
    placed = []
    for y, t in ys:
        if placed and y - placed[-1][0] < min_gap:
            y = placed[-1][0] + min_gap
        placed.append((y, t))
    for y, t in placed:
        ax.text(x, y, t, va='center', ha='left', color=INK, **text)


def range_trajectory(ax, x: Sequence[float], est, lo, hi, key: str, *, label: str):
    """Mean line with a shaded min-max band. The band is a sensitivity range, not a confidence interval."""
    s = SERIES[key]
    x, est, lo, hi = (np.asarray(a, dtype=np.float64) for a in (x, est, lo, hi))
    if not (np.all(np.isfinite(est)) and np.all(lo <= est) and np.all(est <= hi)):
        raise ValueError('Each point needs a finite mean inside its range')
    ax.fill_between(x, lo, hi, color=s.color, alpha=0.2, lw=0, zorder=1)
    (h,) = ax.plot(x, est, color=s.color, lw=1.3, ls=s.linestyle, label=label, zorder=3, **_marker_kwargs(s, 4.0))
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    return h


def share_bar(ax, parts: Sequence[tuple[str, float]], total: float, texts: Mapping[str, str], *,
              inside_min: float = 0.25, height: float = 0.42, rtol: float = 1e-9, atol: float = 1e-12) -> list[float]:
    """One horizontal stacked bar of additive parts, every part labelled.

    A part narrower than ``inside_min`` of the total is labelled outside with a leader
    line, so a sliver (e.g. dispersion < 1%) is still named. Returns each part's share of ``total``.
    """
    values = np.array([v for _, v in parts], dtype=np.float64)
    if np.any(values < 0) or not np.isclose(values.sum(), total, rtol=rtol, atol=atol):
        raise ValueError(f'Parts {values.sum()!r} must be non-negative and sum to the total {total!r}')
    left, shares, outside = 0.0, [], 0
    for (key, v), share in zip(parts, values / total):
        s = SERIES[key]
        ax.barh(0, v, left=left, height=height, color=s.color, edgecolor='white', linewidth=0.8, zorder=2)
        if share >= inside_min:
            ax.text(left + v / 2, 0, texts[key], ha='center', va='center', color='#0b0b0b', fontsize=6.5, zorder=3)
        else:
            xm = left + v / 2; ytxt = height / 2 + 0.28 + 0.3 * outside; outside += 1
            ax.annotate(texts[key], xy=(xm, height / 2), xytext=(xm, ytxt), ha='right', va='center', fontsize=6.5,
                        color=INK, arrowprops=dict(arrowstyle='-', lw=0.6, color=INK, shrinkA=0, shrinkB=0,
                                                   connectionstyle='angle,angleA=0,angleB=90,rad=0', relpos=(1, 0.5)))
        left += v; shares.append(float(share))
    ax.set_ylim(-height / 2 - 0.25, height / 2 + 0.3 + 0.3 * max(outside, 1))
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    return shares


def assignment_dots(ax, groups: Sequence[tuple[str, Sequence[float]]], *, xlim: tuple[float, float],
                    mean_text, show_labels: bool = True, xlabel: str | None = None,
                    title: str | None = None) -> list[float]:
    """Aligned dot plot: every value and its arithmetic mean, deliberately without error bars.

    For values that reuse the same libraries or donors, so no inferential interval applies.
    ``mean_text`` formats the mean label. Returns the means.
    """
    y = -np.arange(len(groups), dtype=float); means = []
    for yi, (_, vals) in zip(y, groups):
        v = np.asarray(vals, dtype=np.float64)
        if not np.all(np.isfinite(v)) or v.min() < xlim[0] or v.max() > xlim[1]:
            raise ValueError('Values must be finite and inside the axis limits')
        off = np.linspace(-0.16, 0.16, len(v)) if len(v) > 1 else np.zeros(1)
        ax.plot(v, yi + off, ls='none', marker='o', ms=3.6, mfc='white', mec=SECONDARY, mew=0.8, zorder=3)
        m = float(v.mean()); means.append(m)
        ax.plot([m, m], [yi - 0.27, yi + 0.27], color=INK, lw=1.8, solid_capstyle='butt', zorder=4)
        ax.text(m, yi + 0.33, mean_text(m), ha='center', va='bottom', fontsize=6.5, color=INK)
    ax.set_xlim(*xlim); ax.set_ylim(y[-1] - 0.5, 0.75)
    ax.set_yticks(y); ax.set_yticklabels([g[0] for g in groups] if show_labels else [])
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc='left', pad=4)
    return means


def pending(ax, message: str) -> None:
    """Placeholder for a panel whose required inputs are missing."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, 'PENDING\n' + message, ha='center', va='center', transform=ax.transAxes,
            color=SECONDARY, fontsize=7, wrap=True)
