import os
"""Scratch analysis 4: does each sorted population's age slope point toward another
   co-sorted cell type's profile (lineage convergence OR sort-purity drift)?

For population A, axis d_AB = mu_B(young) - mu_A(young) over the same CpGs.
Regress A's per-CpG age slope on [1, (0.5 - q_A), d_AB].  The d coefficient is the
implied fraction of B mixed in (or drifted toward) per decade."""
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd

P = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache')) / 'percpg'
inf = pd.read_csv(P.parent / 'pop_info.csv').set_index('key')
cohorts = {}
for k in inf.index:
    cohorts.setdefault(k.split('__')[0], []).append(k)
multi = {c: v for c, v in cohorts.items() if len(v) > 1}

cache = {}
def get(k):
    if k not in cache:
        cache[k] = pd.read_parquet(P / f'{k}.parquet', columns=['slope', 'se', 'q_young'])
    return cache[k]

rows = []
for coh, pops in multi.items():
    for a, b in permutations(pops, 2):
        A, B = get(a), get(b)
        idx = A.index.intersection(B.index)
        qa = A.loc[idx, 'q_young'].to_numpy()
        d = B.loc[idx, 'q_young'].to_numpy() - qa
        y = A.loc[idx, 'slope'].to_numpy()
        X = np.column_stack([np.ones_like(qa), 0.5 - qa, d])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        se = np.sqrt((res ** 2).sum() / (len(y) - 3) * np.linalg.inv(X.T @ X)[2, 2])
        rows.append({'cohort': coh[:22], 'from': inf.loc[a, 'pop'], 'to': inf.loc[b, 'pop'],
                     'n_cpg': len(idx), 'toward_other_per_decade': beta[2], 'se': se,
                     'z': beta[2] / se, 'converge_0.5': beta[1], 'shift_1e3': beta[0] * 1e3,
                     'axis_sd': d.std()})
R = pd.DataFrame(rows)
pd.set_option('display.width', 220)
print('Projection of age slope onto the axis pointing at another co-sorted cell type')
print('(positive = moves toward that cell type; units: fraction per decade)')
print(R.round(4).to_string(index=False))
