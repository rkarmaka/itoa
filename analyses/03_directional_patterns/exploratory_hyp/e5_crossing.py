"""E5. Where does the mean age slope cross zero as a function of the reference methylation q?

Under the symmetric corruption null (THEORY.md 4.16) the slope must carry the sign of
(1/2 - q), so the crossing sits at q = 0.5. Under the asymmetric two-state model the
crossing is the aggregate equilibrium  beta_eq = k01/(k01+k10).

q is estimated on HELD-OUT reference donors and the slope on the remaining donors, so the
crossing is not pulled by regression to the mean (a CpG whose young mean is high by chance
would otherwise show a spurious negative slope).

Usage: e5_crossing.py <outdir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import core

EDGES = np.array([0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5,
                  .55, .6, .65, .7, .75, .8, .85, .9, .95, 1.0])
G_JACK = 12
MIN_BIN = 200


def slopes(beta, age, idx):
    """OLS slope per CpG, beta per decade (covariates already removed in prep)."""
    a = age[idx] / 10.0
    a = a - a.mean()
    Y = np.asarray(beta[idx], dtype=np.float64)
    Y = Y - Y.mean(0)
    return (a @ Y) / float(a @ a)


def binned(q, sl):
    mid, val, cnt = [], [], []
    for i in range(len(EDGES) - 1):
        m = (q >= EDGES[i]) & (q < EDGES[i + 1])
        c = int(m.sum())
        if c < MIN_BIN:
            mid.append(np.nan); val.append(np.nan); cnt.append(c); continue
        mid.append(float(q[m].mean()))
        val.append(float(sl[m].mean()))
        cnt.append(c)
    return np.array(mid), np.array(val), np.array(cnt)


def crossing(mid, val):
    """First sign change from positive to negative, linearly interpolated."""
    ok = np.isfinite(mid) & np.isfinite(val)
    m, v = mid[ok], val[ok]
    if len(m) < 3:
        return np.nan
    for i in range(len(m) - 1):
        if v[i] > 0 >= v[i + 1]:
            t = v[i] / (v[i] - v[i + 1])
            return float(m[i] + t * (m[i + 1] - m[i]))
    return 0.0 if v[0] <= 0 else np.nan      # 0.0 = loses at every q


def run(key, band, rows, prof, outdir):
    beta, age, cpg, sid = core.load(key)
    if band == 'mesa':
        ref, yev, old = core.bands_fixed(age, 45, 54, 65, 74)
    else:
        ref, yev, old = core.bands_tertile(age)
    rest = np.setdiff1d(np.arange(len(age)), ref)
    if len(ref) < 6 or len(rest) < 15:
        print(f'{key}: too few donors'); return
    q = np.asarray(beta[ref], dtype=np.float64).mean(0)
    sl = slopes(beta, age, rest)
    mid, val, cnt = binned(q, sl)
    x0 = crossing(mid, val)

    reps = []
    for gi, grp in enumerate(core.groups(len(rest), G_JACK, seed=5)):
        keep = np.setdiff1d(np.arange(len(rest)), grp)
        s2 = slopes(beta, age, rest[keep])
        m2, v2, _ = binned(q, s2)
        reps.append(crossing(m2, v2))
    se = core.jackknife_se(reps, G_JACK)

    rows.append(dict(key=key, band=band, n_ref=len(ref), n_slope=len(rest),
                     crossing=x0, crossing_se=se,
                     ci_lo=x0 - 1.96 * se if np.isfinite(se) else np.nan,
                     ci_hi=x0 + 1.96 * se if np.isfinite(se) else np.nan,
                     mean_slope=float(np.nanmean(sl))))
    for m, v, c in zip(mid, val, cnt):
        prof.append(dict(key=key, q_mid=m, mean_slope=v, n_cpg=c))
    print(f"{key:48s} crossing q = {x0:6.3f} +- {se if np.isfinite(se) else float('nan'):.3f} "
          f"(n_slope={len(rest)})  mean_slope={np.nanmean(sl)*1e3:+7.3f}e-3/dec")


if __name__ == '__main__':
    outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    keys = sorted(p.stem for p in core.MAT.glob('*.npz'))
    rows, prof = [], []
    for k in keys:
        band = 'mesa' if k.startswith('gse56046') else 'tertile'
        try:
            run(k, band, rows, prof, outdir)
        except Exception as e:
            print(f'{k}: FAILED {type(e).__name__}: {e}')
    pd.DataFrame(rows).to_csv(outdir / 'e5_crossing.csv', index=False)
    pd.DataFrame(prof).to_csv(outdir / 'e5_profile.csv', index=False)
    print(f'\nwrote {outdir}/e5_crossing.csv and e5_profile.csv')
