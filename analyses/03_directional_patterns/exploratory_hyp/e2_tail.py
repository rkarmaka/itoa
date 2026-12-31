"""E2. Is the age-related growth in D and N a shift of the whole donor distribution,
or a tail of a few donors?

Everything comes from  d_i = mean_j (b_ij - q_j)^2,  for which  mean_i d_i == D exactly.

 (a) Quantile comparison, young-eval band vs old band. No donor is selected on anything,
     so there is no selection bias: it simply asks whether the median donor moves.

 (b) Trimmed D / B / N. Donors are RANKED for trimming on one random half of the CpGs and
     the statistics MEASURED on the other half (then swapped and averaged), so trimming
     cannot shrink the measured statistic by construction. The same fraction is trimmed
     from both bands. Implemented by removing donors one at a time in rank order and
     updating running sums, so every trim level costs one pass.

Usage: e2_tail.py <outdir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import core

TRIMS = [0.0, 0.025, 0.05, 0.10, 0.20]
N_CPGSPLIT = 4


def trim_curve(beta, q, idx, rank_by, mea, trims):
    """D, B, N on CpG set `mea` after dropping the top-k donors ranked by `rank_by`."""
    order = np.argsort(rank_by)[::-1]            # worst first
    Y = np.asarray(beta[np.ix_(idx[order], mea)], dtype=np.float64)
    qq = q[mea]
    n = Y.shape[0]
    S1 = Y.sum(0)
    S2 = (Y ** 2).sum(0)
    out = {}
    k = 0
    want = sorted({int(np.floor(t * n)) for t in trims})
    for kk in want:
        while k < kk:                            # drop donors one at a time, worst first
            S1 -= Y[k]
            S2 -= Y[k] ** 2
            k += 1
        m = n - k
        mu = S1 / m
        ey2 = S2 / m
        D = float(np.mean(ey2 - 2 * mu * qq + qq ** 2))
        B = float(np.mean((mu - qq) ** 2))
        N = float(np.mean(ey2 - mu ** 2))
        out[kk] = (D, B, N, m)
    return out, want


def trimmed(beta, q, yev, old, rng, trims):
    d = beta.shape[1]
    acc = {t: {k: [] for k in ('Dy', 'By', 'Ny', 'Do', 'Bo', 'No', 'ny', 'no')}
           for t in trims}
    for _ in range(N_CPGSPLIT):
        perm = rng.permutation(d)
        hA, hB = np.sort(perm[:d // 2]), np.sort(perm[d // 2:])
        for sel, mea in ((hA, hB), (hB, hA)):
            ry = core.donor_departure(beta[np.ix_(yev, sel)], q[sel])
            ro = core.donor_departure(beta[np.ix_(old, sel)], q[sel])
            cy, wy = trim_curve(beta, q, yev, ry, mea, trims)
            co, wo = trim_curve(beta, q, old, ro, mea, trims)
            for t in trims:
                ky = int(np.floor(t * len(yev)))
                ko = int(np.floor(t * len(old)))
                Dy, By, Ny, my = cy[ky]
                Do, Bo, No, mo = co[ko]
                a = acc[t]
                a['Dy'].append(Dy); a['By'].append(By); a['Ny'].append(Ny); a['ny'].append(my)
                a['Do'].append(Do); a['Bo'].append(Bo); a['No'].append(No); a['no'].append(mo)
    return {t: {k: float(np.mean(v)) for k, v in a.items()} for t, a in acc.items()}


def run(key, band, rows_q, rows_t, outdir):
    beta, age, cpg, sid = core.load(key)
    if band == 'mesa':
        ref, yev, old = core.bands_fixed(age, 45, 54, 65, 74)
    else:
        ref, yev, old = core.bands_tertile(age)
    if min(len(ref), len(yev), len(old)) < 8:
        print(f'{key}: too few donors'); return
    q = np.asarray(beta[ref], dtype=np.float64).mean(0)

    dy = core.donor_departure(beta[yev], q)
    do = core.donor_departure(beta[old], q)

    pct = [10, 25, 50, 75, 90, 95]
    qy = np.percentile(dy, pct)
    qo = np.percentile(do, pct)
    row = dict(key=key, band=band, n_yng=len(yev), n_old=len(old),
               mean_y=dy.mean(), mean_o=do.mean(),
               ratio_mean=do.mean() / dy.mean(),
               ratio_median=np.median(do) / np.median(dy),
               skew_y=float(pd.Series(dy).skew()), skew_o=float(pd.Series(do).skew()))
    for p, a, b in zip(pct, qy, qo):
        row[f'p{p}_y'] = a; row[f'p{p}_o'] = b; row[f'p{p}_ratio'] = b / a
    k = max(1, int(round(0.10 * len(do))))
    top = np.sort(do)[-k:]
    excess_total = do.sum() - len(do) * dy.mean()
    excess_top = top.sum() - k * dy.mean()
    row['top10_share_of_excess'] = excess_top / excess_total if excess_total > 0 else np.nan
    rows_q.append(row)

    rng = np.random.default_rng(42)
    tr = trimmed(beta, q, yev, old, rng, TRIMS)
    base = tr[0.0]
    dD0 = base['Do'] - base['Dy']; dN0 = base['No'] - base['Ny']; dB0 = base['Bo'] - base['By']
    for t in TRIMS:
        a = tr[t]
        dD = a['Do'] - a['Dy']; dN = a['No'] - a['Ny']; dB = a['Bo'] - a['By']
        rows_t.append(dict(key=key, band=band, trim=t,
                           n_yng=a['ny'], n_old=a['no'],
                           D_old=a['Do'], D_yng=a['Dy'], dD=dD, dB=dB, dN=dN,
                           dN_over_dD=dN / dD if dD != 0 else np.nan,
                           dD_frac=dD / dD0 if dD0 != 0 else np.nan,
                           dN_frac=dN / dN0 if dN0 != 0 else np.nan,
                           dB_frac=dB / dB0 if dB0 != 0 else np.nan))

    pd.DataFrame({'sid': np.concatenate([sid[yev], sid[old]]),
                  'age': np.concatenate([age[yev], age[old]]),
                  'band': ['young'] * len(yev) + ['old'] * len(old),
                  'd_i': np.concatenate([dy, do])}).to_csv(
        outdir / f'donors__{key}.csv', index=False)

    t00 = [r for r in rows_t if r['key'] == key and r['trim'] == 0.0][0]
    t10 = [r for r in rows_t if r['key'] == key and r['trim'] == 0.10][0]
    print(f"{key:46s} med_r={row['ratio_median']:5.2f} mean_r={row['ratio_mean']:5.2f} "
          f"top10%={row['top10_share_of_excess']*100:5.1f}%  "
          f"dD keeps {t10['dD_frac']*100:6.1f}%  dN keeps {t10['dN_frac']*100:6.1f}%  "
          f"dN/dD {t00['dN_over_dD']:.3f}->{t10['dN_over_dD']:.3f}")


if __name__ == '__main__':
    outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    keys = sorted(p.stem for p in core.MAT.glob('*.npz'))
    rq, rt = [], []
    for k in keys:
        band = 'mesa' if k.startswith('gse56046') else 'tertile'
        try:
            run(k, band, rq, rt, outdir)
        except Exception as e:
            print(f'{k}: FAILED {type(e).__name__}: {e}')
    pd.DataFrame(rq).to_csv(outdir / 'e2_quantiles.csv', index=False)
    pd.DataFrame(rt).to_csv(outdir / 'e2_trim.csv', index=False)
    print(f'\nwrote {outdir}/e2_quantiles.csv and e2_trim.csv')
