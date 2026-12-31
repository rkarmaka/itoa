import os
"""Scratch analysis 8: how much of a sorted population's age-change direction is
   explained by the naive->memory differentiation axis, and what does the shared
   cross-tissue aging axis look like by chromatin state?"""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache'))
PC = P / 'percpg'
inf = pd.read_csv(P / 'pop_info.csv').set_index('key')


def col(k, c):
    return pd.read_parquet(PC / f'{k}.parquet', columns=[c])[c]


print('Share of the per-CpG age-slope VARIANCE explained by a differentiation axis')
print('(axis = memory-minus-naive young profile from the same cohort; R^2 of slope on axis)')
pairs = [('gse131989_leukocyte_replication__CD4Nv', 'gse131989_leukocyte_replication__CD4Mem', 'CD4Nv'),
         ('gse131989_leukocyte_replication__CD4Mem', 'gse131989_leukocyte_replication__CD4Nv', 'CD4Mem'),
         ('gse252045_cd8_replication__CD8_Naive', 'gse252045_cd8_replication__CD8_CM', 'CD8_Naive'),
         ('gse252045_cd8_replication__CD8_CM', 'gse252045_cd8_replication__CD8_Naive', 'CD8_CM')]
for a, b, nm in pairs:
    A = pd.read_parquet(PC / f'{a}.parquet', columns=['slope', 'q_young'])
    B = col(b, 'q_young')
    idx = A.index.intersection(B.index)
    q = A.loc[idx, 'q_young'].to_numpy()
    y = A.loc[idx, 'slope'].to_numpy()
    ax = B.loc[idx].to_numpy() - q
    X = np.column_stack([np.ones_like(q), 0.5 - q])
    r0 = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    X2 = np.column_stack([X, ax])
    r1 = y - X2 @ np.linalg.lstsq(X2, y, rcond=None)[0]
    print(f'  {nm:<10} R2(axis | shift+0.5 already removed) = {1 - r1.var() / r0.var():6.1%}'
          f'   total slope SD = {y.std()*1e3:.2f}e-3/dec')

# ---- shared cross-tissue axis profile
S = pd.read_parquet(P / 'slopes_common.parquet')
ann = pd.read_parquet(P / 'ann_common.parquet')
Z = (S - S.mean()) / S.std()
lin = inf.loc[S.columns, 'lineage']
# one consensus per lineage, then average lineages equally
cons = pd.DataFrame({l: Z[[c for c in S.columns if lin[c] == l]].mean(axis=1)
                     for l in sorted(set(lin)) if l not in ('msc',)})
shared = cons.drop(columns=[c for c in cons.columns if c == 'msc']).mean(axis=1)
print('\nCross-lineage consensus axis: correlation between lineage consensus profiles')
print((cons.corr(method='spearman') * 100).round(0).astype(int).to_string())
q = ann['q_young'].to_numpy(); st = ann['region'].astype(str).to_numpy()
print('\nShared axis (z units) by reference methylation bin:')
for a, b in [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.)]:
    m = (q >= a) & (q < b)
    print(f'  q {a:.1f}-{b:.1f}: {shared[m].mean():+.3f}  (n={m.sum()})')
print('\nShared axis (z units) by chromatin compartment:')
for s_ in pd.unique(st):
    m = st == s_
    if m.sum() > 3000:
        print(f'  {s_:<14}: {shared[m].mean():+.3f}  (n={m.sum()})')
print('\nShared axis by compartment WITHIN q<0.2 (low-methylation sites only):')
lowq = q < 0.2
for s_ in pd.unique(st):
    m = (st == s_) & lowq
    if m.sum() > 2000:
        print(f'  {s_:<14}: {shared[m].mean():+.3f}  (n={m.sum()})')
