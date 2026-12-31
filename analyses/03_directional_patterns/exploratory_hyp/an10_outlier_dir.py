import os
"""Scratch analysis 10: do the high-dispersion old donors deviate along a SHARED
   direction (one recurrent state, e.g. a clonal expansion signature) or along
   idiosyncratic directions (independent stochastic damage)?

Pairwise cosine similarity between donors' covariate+age-adjusted deviation vectors,
for the top-decile donors vs the rest, in old donors only.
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
cfg = yaml.safe_load(open(ROOT / 'config/studies' / f'{study}.yaml'))
m = [k for k, v in cfg['models'].items() if v.get('role') == 'primary'][0]
mspec = cfg['models'][m]
d = load_from_recipe(cfg['dataset'], pop)
d.samples = apply_study_derived_covariates(d.samples, cfg.get('derived_covariates'))
s, f = d.samples, d.features
fk = np.flatnonzero(~(f['mask_general'].astype(bool).to_numpy() | f['mask_snp_common'].astype(bool).to_numpy()))
rng = np.random.default_rng(1)
fk = np.sort(rng.choice(fk, min(40000, len(fk)), replace=False))
age = pd.to_numeric(s['time'], errors='coerce').to_numpy(float)
ok = np.isfinite(age)
cats = set(mspec.get('categorical') or [])
X = [np.ones(len(s))]
for c in (mspec.get('covariates') or []):
    cv = s[c]; num = pd.to_numeric(cv, errors='coerce')
    if c not in cats and num.notna().mean() > 0.9:
        X.append(num.fillna(num.median()).to_numpy(float))
    else:
        cv = cv.astype(str); ok &= (cv != 'nan').to_numpy()
        for l in sorted(cv[ok].unique())[1:]:
            X.append((cv == l).to_numpy(float))
X = np.column_stack(X)[ok]
keep = [0]
for j in range(1, X.shape[1]):
    if np.std(X[:, j]) > 0 and np.linalg.matrix_rank(X[:, keep + [j]]) == len(keep) + 1:
        keep.append(j)
X = X[:, keep]
Y = np.asarray(d.beta[np.ix_(ok, fk)], float)
a = age[ok]
A = np.column_stack([X, a / 10.0])
R = Y - A @ (np.linalg.pinv(A) @ Y)
hi = np.quantile(a, 2 / 3)
oi = np.flatnonzero(a >= hi)
Ro = R[oi]
dist = (Ro ** 2).mean(1)
order = np.argsort(dist)[::-1]
k = max(3, len(oi) // 5)
U = Ro / np.linalg.norm(Ro, axis=1, keepdims=True)
C = U @ U.T
np.fill_diagonal(C, np.nan)
top, rest = order[:k], order[k:]
print(f'{study}/{pop}: {len(oi)} old donors, top {k} by dispersion')
print(f'  mean cosine  top-vs-top   = {np.nanmean(C[np.ix_(top, top)]):+.3f}')
print(f'  mean cosine  rest-vs-rest = {np.nanmean(C[np.ix_(rest, rest)]):+.3f}')
print(f'  mean cosine  top-vs-rest  = {np.nanmean(C[np.ix_(top, rest)]):+.3f}')
w, v = np.linalg.eigh(np.cov(Ro))
print(f'  share of old-donor residual variance in PC1 = {w[-1] / w.sum():.1%}, PC2 = {w[-2]/w.sum():.1%}')
sc = v[:, -1] * np.sqrt(w[-1])
print(f'  PC1 score: |skew| = {abs(pd.Series(sc).skew()):.2f}; '
      f'top-decile donors are {np.isin(order[:max(1,len(oi)//10)], np.argsort(np.abs(sc))[::-1][:max(1,len(oi)//10)]).sum()}'
      f'/{max(1,len(oi)//10)} of the largest |PC1|')
