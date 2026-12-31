"""E6d. Covariate-matched contrast, plus a noise-invariant version of the statistic.

Two problems with the e6 primary result as first run:

(1) COVARIATE MISMATCH. GSE131989 CD14 lives in a different study config from CD19/CD4Mem/
    CD4Nv and is adjusted for [disease, sample_plate, smokerever] while the other three add
    array_row. Dropping a nuisance covariate leaves extra variance in the slopes, and extra
    variance ATTENUATES a sign statistic toward 0.5 -- which is exactly the direction of the
    reported effect. The _MATCH matrices re-prep the three lymphoid populations on CD14's
    covariate set so all four share one adjustment.

(2) NOISE ATTENUATION in general. frac_gain_low is a sign statistic, so a noisier population
    sits closer to 0.5 for purely technical reasons. The defence is that noise attenuates the
    gain arm and the loss arm by the SAME factor, so their ratio

        RPEAK = peak_gain / |peak_loss|

    is invariant to a common attenuation. A population that is merely noisy keeps its ratio;
    a population that genuinely lacks a gain arm has a ratio near zero. RPEAK is only
    meaningful where peak_loss is reliably negative, so it is reported for blood only.

Usage: e6_final.py <outdir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import core

W, NB, MIN_BIN, G = 0.025, 40, 200, 12
LO, HI = (0.05, 0.45), (0.55, 0.95)

BLOOD = ['gse56046_cd14_benchmark__CD14', 'gse131989_cd14__CD14',
         'gse87640_leukocyte_replication__CD14',
         'gse131989_leukocyte_replication__CD19', 'gse137594_cd19_replication__CD19',
         'gse131989_leukocyte_replication__CD4Mem', 'gse131989_leukocyte_replication__CD4Nv',
         'gse137593_cd4_replication__CD4', 'gse59065_cd4_exploratory__CD4',
         'gse79237_cd4nv_replication__CD4Nv',
         'gse87640_leukocyte_replication__CD4', 'gse87640_leukocyte_replication__CD8']
MATCHED = [('GSE131989 matched', 'gse131989_cd14__CD14',
            'gse131989_leukocyte_replication__CD4Nv_MATCH'),
           ('GSE131989 matched', 'gse131989_cd14__CD14',
            'gse131989_leukocyte_replication__CD4Mem_MATCH'),
           ('GSE131989 matched', 'gse131989_cd14__CD14',
            'gse131989_leukocyte_replication__CD19_MATCH')]
NEG_MATCHED = [('GSE131989 matched negctrl',
                'gse131989_leukocyte_replication__CD4Mem_MATCH',
                'gse131989_leukocyte_replication__CD4Nv_MATCH')]


def slopes(beta, age, idx):
    a = age[idx] / 10.0
    a = a - a.mean()
    Y = np.asarray(beta[idx], dtype=np.float64)
    Y = Y - Y.mean(0)
    return (a @ Y) / float(a @ a)


def stats(key):
    """Return (frac_gain_low, peak_gain, peak_loss, rpeak, resid_sd) with jackknife SEs."""
    beta, age, cpg, sid = core.load(key)
    band = 'mesa' if key.startswith('gse56046') else 'tertile'
    ref, _, _ = (core.bands_fixed(age, 45, 54, 65, 74) if band == 'mesa'
                 else core.bands_tertile(age))
    rest = np.setdiff1d(np.arange(len(age)), ref)
    q = np.asarray(beta[ref], dtype=np.float64).mean(0)
    b = np.clip((q / W).astype(np.int64), 0, NB - 1)
    cnt = np.bincount(b, minlength=NB).astype(np.float64)
    c = (np.arange(NB) + 0.5) * W
    ok = cnt >= MIN_BIN
    wl = np.flatnonzero(ok & (c >= LO[0] - 1e-9) & (c <= LO[1] + 1e-9))
    below, above = np.flatnonzero(ok & (c < 0.5)), np.flatnonzero(ok & (c > 0.5))

    # residual SD inside the reference band: the assay-noise proxy, computed on donors
    # that are NOT used for any slope, so it is independent of the statistics below
    rsd = float(np.median(np.asarray(beta[ref], dtype=np.float64).std(0, ddof=1)))

    def one(ii):
        sl = slopes(beta, age, ii)
        tot = np.bincount(b, weights=sl, minlength=NB)
        pos = np.bincount(b, weights=(sl > 0).astype(float), minlength=NB)
        with np.errstate(invalid='ignore'):
            m, f = tot / cnt, pos / cnt
        pg, pl = float(np.max(m[below])), float(np.min(m[above]))
        return (float(np.mean(f[wl])), pg, pl, pg / abs(pl) if pl < 0 else np.nan)

    v = one(rest)
    reps = np.array([one(rest[np.setdiff1d(np.arange(len(rest)), g)])
                     for g in core.groups(len(rest), G, seed=5)])
    se = [core.jackknife_se(reps[:, j], G) for j in range(reps.shape[1])]
    return dict(key=key, n_slope=len(rest), resid_sd=rsd,
                fgl=v[0], fgl_se=se[0], peak_gain=v[1], peak_gain_se=se[1],
                peak_loss=v[2], peak_loss_se=se[2], rpeak=v[3], rpeak_se=se[3])


def pair(df, label, a, b, col, sec):
    if a not in df.index or b not in df.index:
        print(f'  {label}: missing {a if a not in df.index else b}')
        return
    d = df.loc[b, col] - df.loc[a, col]
    s = float(np.sqrt(df.loc[a, sec] ** 2 + df.loc[b, sec] ** 2))
    print(f'  {label:26s} {a.split("__")[-1]:>8s} {df.loc[a,col]:7.3f}  vs '
          f'{b.split("__")[-1]:>14s} {df.loc[b,col]:7.3f}   diff {d:+.3f} +- {s:.3f}  z = {d/s:+5.2f}')


if __name__ == '__main__':
    outdir = Path(sys.argv[1])
    keys = BLOOD + [x for _, _, x in MATCHED] + [x for _, x, _ in NEG_MATCHED] \
                 + [x for _, _, x in NEG_MATCHED]
    keys = sorted(set(k for k in keys if (core.MAT / f'{k}.npz').exists()))
    rows = []
    for k in keys:
        try:
            r = stats(k)
            rows.append(r)
            print(f'{k:52s} FGL {r["fgl"]:.3f}+-{r["fgl_se"]:.3f}  '
                  f'peak_gain {r["peak_gain"]*1e4:+7.2f}  peak_loss {r["peak_loss"]*1e4:+7.2f}  '
                  f'RPEAK {r["rpeak"]:6.3f}+-{r["rpeak_se"]:5.3f}  resid_sd {r["resid_sd"]:.4f}')
        except Exception as e:
            print(f'{k}: FAILED {type(e).__name__}: {e}')
    df = pd.DataFrame(rows).set_index('key')
    df.to_csv(outdir / 'e6_final.csv')

    for col, sec, name in (('fgl', 'fgl_se', 'frac_gain_low'),
                           ('rpeak', 'rpeak_se', 'RPEAK (noise-invariant)')):
        print(f'\n--- covariate-matched contrasts, {name} ---')
        for label, a, b in MATCHED:
            pair(df, label, a, b, col, sec)
        print(f'--- matched negative control, {name} ---')
        for label, a, b in NEG_MATCHED:
            pair(df, label, a, b, col, sec)

    print('\n--- assay-noise proxy: median within-reference-band SD ---')
    for k in df.index:
        print(f'  {k:52s} {df.loc[k,"resid_sd"]:.4f}   FGL {df.loc[k,"fgl"]:.3f}')
    print(f'\nwrote {outdir}/e6_final.csv')
