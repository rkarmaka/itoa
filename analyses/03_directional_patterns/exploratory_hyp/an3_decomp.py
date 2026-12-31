import os
"""Scratch analysis 3: decompose each population's age-slope profile into
   global shift + convergence-toward-0.5 + residual, and measure a shared aging axis."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache'))
S = pd.read_parquet(P / 'slopes_common.parquet')
ann = pd.read_parquet(P / 'ann_common.parquet')
inf = pd.read_csv(P / 'pop_info.csv').set_index('key')
lab = {k: f'{inf.loc[k,"lineage"]}:{inf.loc[k,"pop"]}:{k.split("__")[0][:10]}' for k in S.columns}
q = ann['q_young'].to_numpy()
X = np.column_stack([np.ones_like(q), 0.5 - q])          # shift + convergence
Xi = np.linalg.pinv(X)

rows = []
for k in S.columns:
    y = S[k].to_numpy()
    b = Xi @ y
    fit = X @ b
    res = y - fit
    rows.append({
        'pop': lab[k], 'n': int(inf.loc[k, 'n']),
        'shift_1e3': b[0] * 1e3,            # global mean shift, beta/decade
        'converge': b[1],                   # >0: toward 0.5 ; <0: away from 0.5
        'conv_var_share': 1 - res.var() / y.var(),
        'resid_sd_1e3': res.std() * 1e3,
        'total_sd_1e3': y.std() * 1e3,
    })
D = pd.DataFrame(rows).sort_values('converge')
pd.set_option('display.width', 220)
print('Decomposition of per-CpG age slopes (common 254k CpGs):')
print(D.round(3).to_string(index=False))

# shared axis: leave-one-lineage-out consensus of z-scored slopes
Z = ((S - S.mean()) / S.std())
lin = inf.loc[S.columns, 'lineage'].to_dict()
print('\nAgreement with a consensus axis built WITHOUT the population\'s own lineage:')
out = []
for k in S.columns:
    others = [c for c in S.columns if lin[c] != lin[k]]
    cons = Z[others].mean(axis=1)
    cons = (cons - cons.mean()) / cons.std()
    y = S[k].to_numpy()
    # amplitude in real units: regression of real slopes on unit-SD consensus
    amp = np.polyfit(cons, y, 1)[0] * 1e3
    r = np.corrcoef(cons, y)[0, 1]
    out.append({'pop': lab[k], 'n': int(inf.loc[k, 'n']), 'r_consensus': r, 'amplitude_1e3': amp,
                'span_yr': inf.loc[k, 'age_max'] - inf.loc[k, 'age_min']})
O = pd.DataFrame(out).sort_values('amplitude_1e3', ascending=False)
print(O.round(3).to_string(index=False))
