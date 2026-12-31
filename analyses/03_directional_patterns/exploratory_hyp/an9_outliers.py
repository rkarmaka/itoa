import os
"""Scratch analysis 9: is the age-related dispersion growth spread over all donors,
   or carried by a minority of outlier donors (clonal-expansion signature)?

Per donor: squared distance of covariate-adjusted beta from the age-matched mean,
averaged over CpGs. Report the distribution shape in young vs old thirds, and how
much of the old-minus-young growth the top few donors carry.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from itoa.recipes import load_from_recipe
from itoa.studies import apply_study_derived_covariates

ROOT = Path(os.environ.get('ITOA_REPO_ROOT', str(Path(__file__).resolve().parents[3])))
study, pop = sys.argv[1], sys.argv[2]
NC = 40000
cfg = yaml.safe_load(open(ROOT / 'config/studies' / f'{study}.yaml'))
m = [k for k, v in cfg['models'].items() if v.get('role') == 'primary'][0]
mspec = cfg['models'][m]
d = load_from_recipe(cfg['dataset'], pop)
d.samples = apply_study_derived_covariates(d.samples, cfg.get('derived_covariates'))
s = d.samples
f = d.features
fk = np.flatnonzero(~(f['mask_general'].astype(bool).to_numpy() | f['mask_snp_common'].astype(bool).to_numpy()))
rng = np.random.default_rng(1)
fk = np.sort(rng.choice(fk, min(NC, len(fk)), replace=False))
age = pd.to_numeric(s['time'], errors='coerce').to_numpy(float)
ok = np.isfinite(age)
cats = set(mspec.get('categorical') or [])
X = [np.ones(len(s))]
for c in (mspec.get('covariates') or []):
    colv = s[c]; num = pd.to_numeric(colv, errors='coerce')
    if c not in cats and num.notna().mean() > 0.9:
        X.append(num.fillna(num.median()).to_numpy(float))
    else:
        colv = colv.astype(str); ok &= (colv != 'nan').to_numpy()
        for l in sorted(colv[ok].unique())[1:]:
            X.append((colv == l).to_numpy(float))
X = np.column_stack(X)[ok]
keep = [0]
for j in range(1, X.shape[1]):
    if np.std(X[:, j]) > 0 and np.linalg.matrix_rank(X[:, keep + [j]]) == len(keep) + 1:
        keep.append(j)
X = X[:, keep]
Y = np.asarray(d.beta[np.ix_(ok, fk)], float)
a = age[ok]
A = np.column_stack([X, a / 10.0])
R = Y - A @ (np.linalg.pinv(A) @ Y)      # residual after covariates AND linear age
dist = (R ** 2).mean(1)
lo, hi = np.quantile(a, [1 / 3, 2 / 3])
out = []
for nm, g in (('young', a <= lo), ('old', a >= hi)):
    v = dist[g]
    v = v / dist[a <= lo].mean()          # scale so young mean = 1
    sv = np.sort(v)[::-1]
    out.append({'group': nm, 'n': len(v), 'mean': v.mean(), 'median': np.median(v),
                'top10%_share': sv[:max(1, len(v) // 10)].sum() / sv.sum(),
                'p90/p50': np.quantile(v, .9) / np.median(v),
                'skew': float(pd.Series(v).skew())})
D = pd.DataFrame(out)
gy, go = D.iloc[0], D.iloc[1]
# how much of the mean growth comes from the worst 10% of old donors
v_old = np.sort(dist[a >= hi])[::-1] / dist[a <= lo].mean()
k = max(1, len(v_old) // 10)
growth = go['mean'] - 1.0
growth_top = (v_old[:k].sum() - k * np.median(v_old)) / len(v_old)
print(f'{study}/{pop}  n_young={int(gy.n)} n_old={int(go.n)}  d={len(fk)}')
print(D.round(3).to_string(index=False))
print(f'  dispersion growth (old/young mean) = {go["mean"]:.3f}x ; '
      f'median ratio = {go["median"]:.3f}x')
print(f'  share of the excess carried by the top 10% of old donors = '
      f'{growth_top / growth * 100 if growth > 0 else float("nan"):.0f}%')
