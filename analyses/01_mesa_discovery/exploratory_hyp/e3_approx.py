"""E3. Does the second-order approximation  I_het ~= N / (2 ln2 mu(1-mu))  degrade with age?

The manuscript's claim 7 reports the approximation failing for skewed/multimodal donor
distributions (+17% / -13% on synthetic data). H1 says donor distributions become more
skewed with age. If so the error must itself be age-dependent, and I_het and N must stop
agreeing in the old band.

Plug-in I_het = H(mu_hat) - mean_i H(b_i) is biased DOWNWARD because H is concave and
mu_hat is noisy:  E[H(mu_hat)] ~= H(mu) - N/(2 n ln2 mu(1-mu)) = H(mu) - approx/n.
Both the plug-in and the bias-corrected version are reported. Donor counts are matched
between bands by subsampling so the residual bias is comparable.

Usage: e3_approx.py <out.csv>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as sps
import core

R_DRAW = 8
CHUNK = 40000
EPS = 1e-6


def band_terms(beta, idx, chunk=CHUNK):
    """Per-CpG mu, N (ddof=1), plug-in I_het, approx, donor skewness."""
    d = beta.shape[1]
    mu = np.empty(d); N = np.empty(d); I = np.empty(d); A = np.empty(d); S = np.empty(d)
    for s in range(0, d, chunk):
        e = min(s + chunk, d)
        Y = np.asarray(beta[np.ix_(idx, np.arange(s, e))], dtype=np.float64)
        np.clip(Y, EPS, 1 - EPS, out=Y)
        m = Y.mean(0)
        v = Y.var(0, ddof=1)
        mu[s:e] = m
        N[s:e] = v
        I[s:e] = core.Hb(m) - core.Hb(Y).mean(0)
        A[s:e] = v / (2 * core.LN2 * m * (1 - m))
        c = Y - m
        sd = np.sqrt(Y.var(0, ddof=0))
        S[s:e] = np.where(sd > 0, (c ** 3).mean(0) / np.maximum(sd, 1e-12) ** 3, 0.0)
    return mu, N, I, A, S


def run(key, band, rows):
    beta, age, cpg, sid = core.load(key)
    if band == 'mesa':
        ref, yev, old = core.bands_fixed(age, 45, 54, 65, 74)
    else:
        ref, yev, old = core.bands_tertile(age)
    nmin = min(len(yev), len(old))
    if nmin < 10:
        print(f'{key}: too few donors ({nmin})'); return
    rng = np.random.default_rng(42)

    acc = {b: [] for b in ('young', 'old')}
    for r in range(R_DRAW):
        sy = yev if len(yev) == nmin else rng.choice(yev, nmin, replace=False)
        so = old if len(old) == nmin else rng.choice(old, nmin, replace=False)
        for nm, idx in (('young', np.sort(sy)), ('old', np.sort(so))):
            acc[nm].append(band_terms(beta, idx))
        if len(yev) == nmin and len(old) == nmin:
            break

    out = {}
    for nm in ('young', 'old'):
        mu = np.mean([a[0] for a in acc[nm]], axis=0)
        N = np.mean([a[1] for a in acc[nm]], axis=0)
        I = np.mean([a[2] for a in acc[nm]], axis=0)
        A = np.mean([a[3] for a in acc[nm]], axis=0)
        S = np.mean([a[4] for a in acc[nm]], axis=0)
        Ic = I + A / nmin                       # bias-corrected plug-in
        ok = (A > 0) & np.isfinite(A) & np.isfinite(Ic)
        ratio = np.full(len(A), np.nan)
        ratio[ok] = Ic[ok] / A[ok]
        out[nm] = dict(mu=mu, N=N, I=I, Ic=Ic, A=A, S=S, ratio=ratio, ok=ok)

    y, o = out['young'], out['old']
    both = y['ok'] & o['ok']
    row = dict(key=key, band=band, n_matched=nmin, d=beta.shape[1],
               # levels
               I_y=np.nanmean(y['Ic']), I_o=np.nanmean(o['Ic']),
               A_y=np.nanmean(y['A']), A_o=np.nanmean(o['A']),
               N_y=np.nanmean(y['N']), N_o=np.nanmean(o['N']),
               I_plugin_y=np.nanmean(y['I']), I_plugin_o=np.nanmean(o['I']),
               # approximation quality
               med_ratio_y=np.nanmedian(y['ratio']), med_ratio_o=np.nanmedian(o['ratio']),
               frac_err10_y=np.nanmean(np.abs(y['ratio'][y['ok']] - 1) > 0.10),
               frac_err10_o=np.nanmean(np.abs(o['ratio'][o['ok']] - 1) > 0.10),
               med_abserr_y=np.nanmedian(np.abs(y['ratio'][y['ok']] - 1)),
               med_abserr_o=np.nanmedian(np.abs(o['ratio'][o['ok']] - 1)),
               # donor skewness
               med_absskew_y=np.nanmedian(np.abs(y['S'])),
               med_absskew_o=np.nanmedian(np.abs(o['S'])),
               )
    row['dI'] = row['I_o'] - row['I_y']
    row['dA'] = row['A_o'] - row['A_y']
    row['dN'] = row['N_o'] - row['N_y']
    row['dI_over_dA'] = row['dI'] / row['dA'] if row['dA'] else np.nan
    # does the per-CpG approximation error track donor skewness?
    m = both & np.isfinite(o['S'])
    sub = np.flatnonzero(m)
    if len(sub) > 20000:
        sub = np.random.default_rng(1).choice(sub, 20000, replace=False)
    row['rho_abserr_absskew_o'] = sps.spearmanr(np.abs(o['ratio'][sub] - 1),
                                                np.abs(o['S'][sub])).statistic
    row['rho_N_I_y'] = sps.spearmanr(y['N'][sub], y['Ic'][sub]).statistic
    row['rho_N_I_o'] = sps.spearmanr(o['N'][sub], o['Ic'][sub]).statistic
    rows.append(row)
    print(f"{key:48s} n={nmin:4d}  |err| {row['med_abserr_y']*100:5.2f}% -> "
          f"{row['med_abserr_o']*100:5.2f}%   |skew| {row['med_absskew_y']:.2f} -> "
          f"{row['med_absskew_o']:.2f}   dI/dA={row['dI_over_dA']:.3f}  "
          f"rho(N,I) {row['rho_N_I_y']:.3f}/{row['rho_N_I_o']:.3f}")


if __name__ == '__main__':
    out = Path(sys.argv[1])
    keys = sorted(p.stem for p in core.MAT.glob('*.npz'))
    rows = []
    for k in keys:
        band = 'mesa' if k.startswith('gse56046') else 'tertile'
        try:
            run(k, band, rows)
        except Exception as e:
            print(f'{k}: FAILED {type(e).__name__}: {e}')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'\nwrote {out}')
