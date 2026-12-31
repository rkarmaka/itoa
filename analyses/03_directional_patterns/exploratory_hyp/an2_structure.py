import os
"""Scratch analysis 2: shared vs cell-type-specific aging components, direction by lineage."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache'))
S = pd.read_parquet(P / 'slopes_common.parquet')
ann = pd.read_parquet(P / 'ann_common.parquet')
inf = pd.read_csv(P / 'pop_info.csv').set_index('key')
lab = {k: f'{inf.loc[k, "lineage"]}:{inf.loc[k, "pop"]}:{k.split("__")[0][:10]}' for k in S.columns}

# scale each population's slopes to unit SD so cohort span/noise does not dominate
Z = (S - S.mean()) / S.std()
# ---- PCA over populations
C = np.corrcoef(Z.T.to_numpy())
w, v = np.linalg.eigh(C)
order = np.argsort(w)[::-1]
w, v = w[order], v[:, order]
print('variance explained:', (w[:6] / w.sum() * 100).round(1))
load = pd.DataFrame(v[:, :4], index=[lab[k] for k in S.columns], columns=['PC1', 'PC2', 'PC3', 'PC4'])
print(load.round(2).sort_values('PC1').to_string())

# ---- Direction of change by q stratum and lineage (common CpG set, matched probes)
q = ann['q_young'].to_numpy()
isl = ann['region'].to_numpy() if 'region' in ann else None
bins = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]
print('\nMean age slope (1e-3 beta/decade) by reference-methylation bin:')
hdr = ' '.join(f'{a:.1f}-{b:.1f}'.rjust(9) for a, b in bins)
print(' ' * 34 + hdr + '   n/bin')
for k in sorted(S.columns, key=lambda c: (inf.loc[c, 'lineage'], inf.loc[c, 'pop'])):
    vals = []
    for a, b in bins:
        m = (q >= a) & (q < b)
        vals.append(S.loc[m, k].mean() * 1e3)
    print(f'{lab[k]:<34}' + ' '.join(f'{x:9.2f}' for x in vals))
print(' ' * 34 + ' '.join(f'{int(((q >= a) & (q < b)).sum() / 1000):8d}k' for a, b in bins))
