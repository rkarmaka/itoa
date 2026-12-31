"""E6. Quantify the low-q hypermethylation arm and test it across lineages.

Motivation. E5 reduced the slope-vs-q profile to one number (the zero crossing). That
number hides the shape: T cells show a large HYPERmethylation arm at low q and a smaller
loss arm at high q, while monocytes show almost no gain arm and loss everywhere above
q ~ 0.2. This script measures the arm directly, with donor-level error bars.

Statistics, per population:

  FGL  fraction of low-q CpGs (q in [0.05, 0.45]) whose age slope is positive, averaged
       EQUALLY OVER BINS so the cell-type-specific distribution of q cannot drive it.
       0.5 = no net direction. A sign statistic, so it is invariant to any multiplicative
       scale (age range, array, residual noise); only noise ATTENUATES it toward 0.5.
  FGH  the same for high-q CpGs (q in [0.55, 0.95]).
  gain raw mean slope over the low-q window (bin-averaged), per decade.
  loss raw mean slope over the high-q window (bin-averaged), per decade.
  peak_gain / peak_loss  the extreme bin means below / above q = 0.5.

Within one study the age range, array and pipeline are identical and bin means average
noise away, so the RAW amplitudes are directly comparable between cell types; no
normalisation is needed and none is applied. Cross-study comparison uses FGL, which is
scale-free, with the noise-attenuation caveat stated in the report.

q is estimated on HELD-OUT reference donors and the slopes on the remaining donors, as in
E5, so the profile is not pulled by regression to the mean.

Uncertainty: delete-one-group jackknife over the slope donors (12 groups).

Usage: e6_gainarm.py <outdir> [--qhalf]     (--qhalf: halve the reference donors, to test
                                             sensitivity to noise in q)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import core

W = 0.025
NB = int(round(1.0 / W))
LO_WIN = (0.05, 0.45)
HI_WIN = (0.55, 0.95)
G_JACK = 12
MIN_BIN = 200


def slopes(beta, age, idx):
    """OLS slope per CpG, beta per decade (covariates already removed in prep)."""
    a = age[idx] / 10.0
    a = a - a.mean()
    Y = np.asarray(beta[idx], dtype=np.float64)
    Y = Y - Y.mean(0)
    return (a @ Y) / float(a @ a)


def bin_stats(bidx, cnt, sl):
    """Per-bin mean slope and per-bin fraction of positive slopes."""
    tot = np.bincount(bidx, weights=sl, minlength=NB)
    pos = np.bincount(bidx, weights=(sl > 0).astype(np.float64), minlength=NB)
    with np.errstate(invalid='ignore', divide='ignore'):
        return tot / cnt, pos / cnt


def window(cnt, lo, hi):
    """Usable bins whose centre falls in [lo, hi]."""
    c = (np.arange(NB) + 0.5) * W
    return np.flatnonzero((c >= lo - 1e-9) & (c <= hi + 1e-9) & (cnt >= MIN_BIN))


def summarise(mean, frac, wl, wh, ok):
    g = float(np.mean(mean[wl])) if len(wl) else np.nan
    l = float(np.mean(mean[wh])) if len(wh) else np.nan
    fl = float(np.mean(frac[wl])) if len(wl) else np.nan
    fh = float(np.mean(frac[wh])) if len(wh) else np.nan
    c = (np.arange(NB) + 0.5) * W
    below = ok & (c < 0.5)
    above = ok & (c > 0.5)
    pg = float(np.max(mean[below])) if below.any() else np.nan
    pl = float(np.min(mean[above])) if above.any() else np.nan
    return g, l, fl, fh, pg, pl


def run(key, band, qhalf, rows, prof):
    beta, age, cpg, sid = core.load(key)
    if band == 'mesa':
        ref, yev, old = core.bands_fixed(age, 45, 54, 65, 74)
    else:
        ref, yev, old = core.bands_tertile(age)
    rest = np.setdiff1d(np.arange(len(age)), ref)
    if len(ref) < 6 or len(rest) < 15:
        print(f'{key}: too few donors')
        return
    ruse = ref[0::2] if qhalf else ref
    if len(ruse) < 4:
        print(f'{key}: too few reference donors for --qhalf')
        return

    q = np.asarray(beta[ruse], dtype=np.float64).mean(0)
    bidx = np.clip((q / W).astype(np.int64), 0, NB - 1)
    cnt = np.bincount(bidx, minlength=NB).astype(np.float64)
    wl, wh = window(cnt, *LO_WIN), window(cnt, *HI_WIN)
    ok = cnt >= MIN_BIN

    mean, frac = bin_stats(bidx, cnt, slopes(beta, age, rest))
    g, l, fl, fh, pg, pl = summarise(mean, frac, wl, wh, ok)

    reps = {k: [] for k in ('g', 'l', 'fl', 'fh', 'pg', 'pl')}
    pbin = []
    for grp in core.groups(len(rest), G_JACK, seed=5):
        keep = np.setdiff1d(np.arange(len(rest)), grp)
        m2, f2 = bin_stats(bidx, cnt, slopes(beta, age, rest[keep]))
        vals = summarise(m2, f2, wl, wh, ok)
        for k, v in zip(('g', 'l', 'fl', 'fh', 'pg', 'pl'), vals):
            reps[k].append(v)
        pbin.append(m2)
    se = {k: core.jackknife_se(v, G_JACK) for k, v in reps.items()}
    pbin = np.array(pbin)
    bin_se = np.sqrt((G_JACK - 1) / G_JACK * np.nansum((pbin - np.nanmean(pbin, 0)) ** 2, 0))

    rows.append(dict(key=key, n_ref=len(ruse), n_slope=len(rest),
                     n_lo_bins=len(wl), n_hi_bins=len(wh),
                     frac_gain_low=fl, frac_gain_low_se=se['fl'],
                     frac_gain_high=fh, frac_gain_high_se=se['fh'],
                     gain=g, gain_se=se['g'], loss=l, loss_se=se['l'],
                     peak_gain=pg, peak_gain_se=se['pg'],
                     peak_loss=pl, peak_loss_se=se['pl']))
    for i in np.flatnonzero(ok):
        prof.append(dict(key=key, q_mid=(i + 0.5) * W, mean_slope=mean[i],
                         mean_slope_se=bin_se[i], frac_pos=frac[i], n_cpg=int(cnt[i])))
    print(f'{key:48s} FGL = {fl:.3f} +- {se["fl"]:.3f}   gain {g*1e4:+7.2f} +- {se["g"]*1e4:5.2f}'
          f'   loss {l*1e4:+7.2f}   peak_gain {pg*1e4:+7.2f}  (n_slope={len(rest)})')


if __name__ == '__main__':
    outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    qhalf = '--qhalf' in sys.argv
    tag = '_qhalf' if qhalf else ''
    keys = sorted(p.stem for p in core.MAT.glob('*.npz'))
    rows, prof = [], []
    for k in keys:
        band = 'mesa' if k.startswith('gse56046') else 'tertile'
        try:
            run(k, band, qhalf, rows, prof)
        except Exception as e:
            print(f'{k}: FAILED {type(e).__name__}: {e}')
    pd.DataFrame(rows).to_csv(outdir / f'e6_arm{tag}.csv', index=False)
    pd.DataFrame(prof).to_csv(outdir / f'e6_profile{tag}.csv', index=False)
    print(f'\nwrote {outdir}/e6_arm{tag}.csv and e6_profile{tag}.csv')
