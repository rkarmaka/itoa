import os
"""Scratch analysis 7: is the age-related growth in between-donor dispersion
   concentrated ALONG the mean age-change direction (one latent 'pace' factor),
   or spread isotropically (independent stochastic drift)?

Decomposition, per population:
  u  = unit vector of the mean per-CpG age slope (estimated leave-one-donor-out)
  s_i= projection of donor i's covariate-adjusted residual onto u
  Compare young vs old donors:
     var_along      = var(s)                      (1 dimension)
     var_orth       = mean residual variance off u (d-1 dimensions)
  A purely stochastic model predicts the growth to be shared over all d dimensions,
  so growth_along / growth_total ~ 1/d.  A pace model predicts it ~1.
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
NCPG = int(sys.argv[3]) if len(sys.argv) > 3 else 60000

cfg = yaml.safe_load(open(ROOT / 'config/studies' / f'{study}.yaml'))
m = [k for k, v in cfg['models'].items() if v.get('role') == 'primary'][0]
mspec = cfg['models'][m]
d = load_from_recipe(cfg['dataset'], pop)
d.samples = apply_study_derived_covariates(d.samples, cfg.get('derived_covariates'))
s = d.samples
f = d.features
fk = np.flatnonzero(~(f['mask_general'].astype(bool).to_numpy() | f['mask_snp_common'].astype(bool).to_numpy()))
rng = np.random.default_rng(1)
if len(fk) > NCPG:
    fk = np.sort(rng.choice(fk, NCPG, replace=False))
age = pd.to_numeric(s['time'], errors='coerce').to_numpy(float)
ok = np.isfinite(age)
cats = set(mspec.get('categorical') or [])
X, names = [np.ones(len(s))], ['icpt']
for c in (mspec.get('covariates') or []):
    col = s[c]
    num = pd.to_numeric(col, errors='coerce')
    if c not in cats and num.notna().mean() > 0.9:
        X.append(num.fillna(num.median()).to_numpy(float)); names.append(c)
    else:
        col = col.astype(str)
        ok &= (col != 'nan').to_numpy()
        for l in sorted(col[ok].unique())[1:]:
            X.append((col == l).to_numpy(float)); names.append(c + '=' + l)
X = np.column_stack(X)[ok]
keep = [0]
for j in range(1, X.shape[1]):
    if np.std(X[:, j]) > 0 and np.linalg.matrix_rank(X[:, keep + [j]]) == len(keep) + 1:
        keep.append(j)
X = X[:, keep]
Y = np.asarray(d.beta[np.ix_(ok, fk)], float)
a = age[ok] / 10.0
# remove covariates only (keep age signal)
R = Y - X @ (np.linalg.pinv(X) @ Y)
ac = a - a.mean()

lo, hi = np.quantile(a, [1 / 3, 2 / 3])
grpY, grpO = a <= lo, a >= hi
n = len(a)
rows = []
for name, g in (('young', grpY), ('old', grpO)):
    idx = np.flatnonzero(g)
    proj, tot = [], []
    for i in idx:                       # leave-one-donor-out direction
        o = np.ones(n, bool); o[i] = False
        u = (ac[o] @ R[o]) / (ac[o] @ ac[o])
        u = u / np.linalg.norm(u)
        c = R[idx][:, :]
        cm = R[np.setdiff1d(idx, [i])].mean(0)
        r = R[i] - cm
        proj.append(r @ u)
        tot.append(r @ r)
    proj, tot = np.array(proj), np.array(tot)
    rows.append({'group': name, 'n': len(idx), 'var_along': proj.var(ddof=1),
                 'var_total': tot.mean() / R.shape[1], 'mean_age': a[g].mean() * 10})
D = pd.DataFrame(rows)
d_along = D.var_along.iloc[1] - D.var_along.iloc[0]
d_total = (D.var_total.iloc[1] - D.var_total.iloc[0]) * R.shape[1]
print(f'{study}/{pop}  n={n}  d={R.shape[1]} CpGs')
print(D.to_string(index=False))
print(f'growth along mean-change direction : {d_along:.4g}')
print(f'growth in total (all {R.shape[1]} dims)   : {d_total:.4g}')
print(f'share of dispersion growth on ONE direction = {d_along / d_total * 100:.2f}%   '
      f'(isotropic null = {100 / R.shape[1]:.4f}%)')
