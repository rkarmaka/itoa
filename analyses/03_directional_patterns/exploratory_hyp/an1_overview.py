import os
"""Scratch analysis 1: cross-population structure of per-CpG age slopes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache')) / 'percpg'
files = sorted(P.glob('*.parquet'))
meta = {f.stem: json.load(open(f.with_suffix('.json'))) for f in files}
print(f'{len(files)} populations')

LIN = {
    'CD14': 'myeloid', 'IRF8Pos': 'myeloid',
    'CD19': 'B', 'CD4': 'T', 'CD4Mem': 'T', 'CD4Nv': 'T', 'CD8': 'T', 'CD8_CM': 'T', 'CD8_Naive': 'T',
    'NeuN': 'neuron', 'NeuNPos': 'neuron', 'Neuron': 'neuron',
    'Glia': 'glia', 'Sox10Pos': 'glia',
    'SubQ_450K': 'adipo', 'Visc_450K': 'adipo', 'SubQ_EPIC': 'adipo', 'Visc_EPIC': 'adipo',
    'MSC': 'msc',
}
rows = {}
info = []
for f in files:
    d = pd.read_parquet(f, columns=['slope', 'se', 't', 'vslope', 'vse', 'q_young', 'state', 'region', 'chrom'])
    key = f.stem
    pop = key.split('__')[1]
    info.append({'key': key, 'pop': pop, 'lineage': LIN.get(pop, '?'), 'n': meta[key]['n'],
                 'age_min': meta[key]['age_min'], 'age_max': meta[key]['age_max'], 'n_cpg': len(d)})
    rows[key] = d
inf = pd.DataFrame(info).sort_values(['lineage', 'pop'])
print(inf.to_string(index=False))

# common CpGs across all
common = None
for k, d in rows.items():
    idx = d.index
    common = idx if common is None else common.intersection(idx)
print('common CpGs across all populations:', len(common))
S = pd.DataFrame({k: rows[k].loc[common, 'slope'] for k in rows})
T = pd.DataFrame({k: rows[k].loc[common, 't'] for k in rows})
V = pd.DataFrame({k: rows[k].loc[common, 'vslope'] for k in rows})
ann = rows[list(rows)[0]].loc[common, ['q_young', 'state', 'region']]
S.to_parquet(P.parent / 'slopes_common.parquet')
V.to_parquet(P.parent / 'vslopes_common.parquet')
ann.to_parquet(P.parent / 'ann_common.parquet')
inf.to_csv(P.parent / 'pop_info.csv', index=False)

C = S.corr(method='spearman')
lab = inf.set_index('key')['lineage'].to_dict()
C.index = [f'{lab[k]}:{k.split("__")[1]}:{k.split("__")[0][:12]}' for k in C.index]
C.columns = C.index
pd.set_option('display.width', 300)
print('\nSpearman correlation of per-CpG age slopes:')
print((C * 100).round(0).astype(int).to_string())
