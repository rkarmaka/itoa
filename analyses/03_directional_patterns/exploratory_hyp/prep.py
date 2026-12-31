"""Cache covariate-adjusted per-donor beta matrices (scratch only, not project code).

For one study population: load via recipe, apply the study's primary-model covariates
(but NOT age), residualise beta on those covariates, add the per-CpG mean back so values
stay on the beta scale, and save the donor x CpG matrix with ages.

Output: <out>/<study>__<pop>.npz
  beta  float32 (n_donor, n_cpg)   covariate-adjusted
  age   float64 (n_donor,)          years
  cpg   object  (n_cpg,)            probe ids
  q_j   float64                     column means (unadjusted grand mean, for reference)
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from itoa.recipes import load_from_recipe
from itoa.studies import apply_study_derived_covariates, _filter_samples_mask

ROOT = Path(os.environ.get('ITOA_REPO_ROOT', str(Path(__file__).resolve().parents[3])))


def build(study, pop):
    cfg = yaml.safe_load(open(ROOT / 'config/studies' / f'{study}.yaml'))
    mname = [k for k, v in cfg['models'].items() if v.get('role') == 'primary'][0]
    mspec = cfg['models'][mname]

    d = load_from_recipe(cfg['dataset'], pop)
    s = apply_study_derived_covariates(d.samples, cfg.get('derived_covariates'))
    keep = np.ones(len(s), bool)
    if mspec.get('evaluate'):
        ev = mspec['evaluate']
        if ev.get('column') == 'time':
            keep &= _filter_samples_mask(s, ev)

    feat = d.features
    fkeep = ~(feat['mask_general'].astype(bool).to_numpy()
              | feat['mask_snp_common'].astype(bool).to_numpy())

    age = pd.to_numeric(s['time'], errors='coerce').to_numpy(float)
    covs = list(mspec.get('covariates') or [])
    # PREP_COVS overrides the study's covariate list, so two populations processed under
    # different study configs can be put on a common adjustment before being contrasted.
    if os.environ.get('PREP_COVS'):
        covs = [c.strip() for c in os.environ['PREP_COVS'].split(',') if c.strip()]
    cats = set(mspec.get('categorical') or [])
    X = [np.ones(len(s))]
    names = ['icpt']
    ok = keep & np.isfinite(age)
    for c in covs:
        col = s[c]
        num = pd.to_numeric(col, errors='coerce')
        if c not in cats and num.notna().mean() > 0.9:
            ok &= num.notna().to_numpy()
            X.append(num.fillna(num.median()).to_numpy(float))
            names.append(c)
        else:
            col = col.astype(str)
            ok &= (col != 'nan').to_numpy()
            lv = sorted(col[ok].unique())
            for l in lv[1:]:
                X.append((col == l).to_numpy(float))
                names.append(f'{c}={l}')
    X = np.column_stack(X)[ok]
    # drop collinear columns, keeping the intercept
    keepc = [0]
    for j in range(1, X.shape[1]):
        trial = X[:, keepc + [j]]
        if np.std(X[:, j]) > 0 and np.linalg.matrix_rank(trial) == len(keepc) + 1:
            keepc.append(j)
    X = X[:, keepc]
    names = [names[j] for j in keepc]

    Y = np.asarray(d.beta[ok][:, fkeep], dtype=np.float64)
    a = age[ok]

    # residualise on covariates only (age is deliberately NOT in the design)
    XtXi = np.linalg.pinv(X.T @ X)
    B = XtXi @ (X.T @ Y)
    mu = Y.mean(0)
    if X.shape[1] > 1:
        Yadj = Y - X @ B + mu          # add the per-CpG mean back
    else:
        Yadj = Y.copy()
    np.clip(Yadj, 1e-6, 1 - 1e-6, out=Yadj)

    return dict(
        beta=Yadj.astype(np.float32),
        age=a,
        cpg=feat.index[fkeep].to_numpy().astype(str),
        q_j=mu,
        design=names,
        n=int(X.shape[0]),
        model=mname,
        samples=s.loc[ok].copy(),
        sid=s.index[ok].to_numpy().astype(str),
    )


if __name__ == '__main__':
    study, pop, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    r = build(study, pop)
    np.savez(out / f"{study}__{pop}{os.environ.get('PREP_SUFFIX','')}.npz",
             beta=r['beta'], age=r['age'], cpg=r['cpg'], q_j=r['q_j'], sid=r['sid'])
    sfx = os.environ.get('PREP_SUFFIX', '')
    r['samples'].astype(str).to_parquet(out / f'{study}__{pop}{sfx}__samples.parquet')
    json.dump({'design': r['design'], 'n': r['n'], 'model': r['model'],
               'n_cpg': int(r['beta'].shape[1]),
               'age_min': float(r['age'].min()), 'age_max': float(r['age'].max())},
              open(out / f'{study}__{pop}{sfx}.json', 'w'), indent=1)
    print(f"{study}__{pop}: n={r['n']} cpg={r['beta'].shape[1]} "
          f"age {r['age'].min():.0f}-{r['age'].max():.0f} design={len(r['design'])}")
