import os
"""Scratch analysis 6: where does between-donor dispersion growth live, and is it shared?

vslope = change in residual variance of beta per decade (per CpG, covariate-adjusted).
Questions:
  (a) Is dispersion growth concentrated in the same CpGs across cell types?
  (b) Does it track the mean shift (|slope|) or is it independent?
  (c) By reference methylation and chromatin state.
"""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache'))
V = pd.read_parquet(P / 'vslopes_common.parquet')
S = pd.read_parquet(P / 'slopes_common.parquet')
ann = pd.read_parquet(P / 'ann_common.parquet')
inf = pd.read_csv(P / 'pop_info.csv').set_index('key')
lab = {k: f'{inf.loc[k,"lineage"]}:{inf.loc[k,"pop"]}:{k.split("__")[0][:10]}' for k in V.columns}
big = [k for k in V.columns if inf.loc[k, 'n'] >= 40]
pd.set_option('display.width', 250)

print('Spearman correlation of per-CpG dispersion growth (n>=40 cohorts):')
C = V[big].corr(method='spearman')
C.index = C.columns = [lab[k] for k in big]
print((C * 100).round(0).astype(int).to_string())

print('\nCorrelation between dispersion growth and squared mean shift, per population:')
rows = []
for k in big:
    v, s = V[k].to_numpy(), S[k].to_numpy()
    rows.append({'pop': lab[k], 'n': int(inf.loc[k, 'n']),
                 'rho(v, s^2)': pd.Series(v).corr(pd.Series(s ** 2), method='spearman'),
                 'rho(v, |s|)': pd.Series(v).corr(pd.Series(np.abs(s)), method='spearman'),
                 'mean_v_1e4': v.mean() * 1e4,
                 'frac_v_pos': float((v > 0).mean())})
print(pd.DataFrame(rows).round(3).to_string(index=False))

q = ann['q_young'].to_numpy()
st = ann['region'].astype(str).to_numpy()
print('\nMean dispersion growth (1e-4 per decade) by reference methylation bin:')
bins = [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.)]
print(' ' * 34 + ' '.join(f'{a:.1f}-{b:.1f}'.rjust(9) for a, b in bins))
for k in sorted(big, key=lambda c: (inf.loc[c, 'lineage'], inf.loc[c, 'pop'])):
    print(f'{lab[k]:<34}' + ' '.join(f'{V.loc[(q>=a)&(q<b), k].mean()*1e4:9.2f}' for a, b in bins))

print('\nMean dispersion growth (1e-4 per decade) by chromatin compartment:')
states = [s for s in pd.unique(st) if (st == s).sum() > 3000]
print(' ' * 34 + ' '.join(s[:11].rjust(12) for s in states))
for k in sorted(big, key=lambda c: (inf.loc[c, 'lineage'], inf.loc[c, 'pop'])):
    print(f'{lab[k]:<34}' + ' '.join(f'{V.loc[st==s, k].mean()*1e4:12.2f}' for s in states))
