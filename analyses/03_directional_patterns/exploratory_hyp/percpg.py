import os
"""Exploratory per-CpG age models for one study population (scratch only, not project code).

Output: <out>/<study>__<pop>.parquet with per-CpG
  slope (beta per decade, covariate-adjusted), se, t,
  vslope (change in residual variance per decade, from squared residuals on the same design), vse,
  q_young (mean beta in youngest third), sd_young, n.
Probes flagged mask_general or mask_snp_common are dropped.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from itoa.recipes import load_from_recipe
from itoa.studies import apply_study_derived_covariates, _filter_samples_mask

ROOT = Path(os.environ.get('ITOA_REPO_ROOT', str(Path(__file__).resolve().parents[3])))
study, pop, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
cfg = yaml.safe_load(open(ROOT / 'config/studies' / f'{study}.yaml'))
mname = [k for k, v in cfg['models'].items() if v.get('role') == 'primary'][0]
mspec = cfg['models'][mname]

d = load_from_recipe(cfg['dataset'], pop)
s = apply_study_derived_covariates(d.samples, cfg.get('derived_covariates'))
keep = np.ones(len(s), bool)
if mspec.get('evaluate'):
    ev = mspec['evaluate']
    # keep the evaluation filter only when it is an age floor; disease filters keep all labelled donors
    if ev.get('column') == 'time':
        keep &= _filter_samples_mask(s, ev)
feat = d.features
fkeep = ~(feat['mask_general'].astype(bool).to_numpy() | feat['mask_snp_common'].astype(bool).to_numpy())

age = pd.to_numeric(s['time'], errors='coerce').to_numpy(float) / 10.0
covs = list(mspec.get('covariates') or [])
cats = set(mspec.get('categorical') or [])
X = [np.ones(len(s)), age]
names = ['icpt', 'age']
ok = keep & np.isfinite(age)
for c in covs:
    col = s[c]
    num = pd.to_numeric(col, errors='coerce')
    if c not in cats and num.notna().mean() > 0.9:
        ok &= num.notna().to_numpy()
        X.append(num.fillna(num.median()).to_numpy(float)); names.append(c)
    else:
        col = col.astype(str)
        ok &= (col != 'nan').to_numpy()
        lv = sorted(col[ok].unique())
        for l in lv[1:]:
            X.append((col == l).to_numpy(float)); names.append(f'{c}={l}')
X = np.column_stack(X)[ok]
# drop constant / collinear columns
keepc = [0, 1]
for j in range(2, X.shape[1]):
    trial = X[:, keepc + [j]]
    if np.std(X[:, j]) > 0 and np.linalg.matrix_rank(trial) == len(keepc) + 1:
        keepc.append(j)
X = X[:, keepc]
Y = np.asarray(d.beta[ok][:, fkeep], dtype=np.float64)
n, p = X.shape
XtXi = np.linalg.inv(X.T @ X)
B = XtXi @ (X.T @ Y)
R = Y - X @ B
dof = n - p
s2 = (R ** 2).sum(0) / dof
se = np.sqrt(s2 * XtXi[1, 1])
R2 = R ** 2
V = XtXi @ (X.T @ R2)
RV = R2 - X @ V
vse = np.sqrt((RV ** 2).sum(0) / dof * XtXi[1, 1])
a = age[ok]
young = a <= np.quantile(a, 1 / 3)
df = pd.DataFrame({
    'slope': B[1], 'se': se, 't': B[1] / se,
    'vslope': V[1], 'vse': vse,
    'q_young': Y[young].mean(0), 'sd_young': Y[young].std(0, ddof=1),
    'resid_sd': np.sqrt(s2),
}, index=feat.index[fkeep])
for c in ['chrom', 'position', 'probe_type', 'state', 'region']:
    if c in feat:
        df[c] = feat.loc[fkeep, c].to_numpy()
df['n'] = n
out.mkdir(parents=True, exist_ok=True)
df.to_parquet(out / f'{study}__{pop}.parquet')
meta = {'study': study, 'pop': pop, 'n': int(n), 'p': int(p), 'design': [names[i] for i in keepc],
        'age_min': float(a.min() * 10), 'age_max': float(a.max() * 10), 'n_cpg': int(fkeep.sum())}
json.dump(meta, open(out / f'{study}__{pop}.json', 'w'))
print(json.dumps(meta))
