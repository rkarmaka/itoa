import os
"""Scratch analysis 5: split-donor version of the 'drift toward another cell type' test.

The axis mu_B - mu_A is estimated on one half of the donors and the age slope on the
other half, so noise in the young mean cannot inflate the projection. Donor-level
inference by jackknife over the slope-half donors.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from itoa.recipes import load_from_recipe
from itoa.studies import apply_study_derived_covariates

ROOT = Path(os.environ.get('ITOA_REPO_ROOT', str(Path(__file__).resolve().parents[3])))
OUT = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache'))


def design(s, mspec, ok):
    age = pd.to_numeric(s['time'], errors='coerce').to_numpy(float) / 10.0
    cats = set(mspec.get('categorical') or [])
    X, names = [np.ones(len(s)), age], ['icpt', 'age']
    for c in (mspec.get('covariates') or []):
        col = s[c]
        num = pd.to_numeric(col, errors='coerce')
        if c not in cats and num.notna().mean() > 0.9:
            X.append(num.fillna(num.median()).to_numpy(float)); names.append(c)
        else:
            col = col.astype(str)
            for l in sorted(col[ok].unique())[1:]:
                X.append((col == l).to_numpy(float)); names.append(f'{c}={l}')
    return np.column_stack(X), age


def fit_slope(Y, X):
    keep = [0, 1]
    for j in range(2, X.shape[1]):
        if np.std(X[:, j]) > 0 and np.linalg.matrix_rank(X[:, keep + [j]]) == len(keep) + 1:
            keep.append(j)
    Xk = X[:, keep]
    return (np.linalg.pinv(Xk) @ Y)[1], Xk


def load(study, pop):
    cfg = yaml.safe_load(open(ROOT / 'config/studies' / f'{study}.yaml'))
    m = [k for k, v in cfg['models'].items() if v.get('role') == 'primary'][0]
    d = load_from_recipe(cfg['dataset'], pop)
    d.samples = apply_study_derived_covariates(d.samples, cfg.get('derived_covariates'))
    f = d.features
    fk = ~(f['mask_general'].astype(bool).to_numpy() | f['mask_snp_common'].astype(bool).to_numpy())
    return d, cfg['models'][m], fk


def run(study, popA, popB, seed=0):
    dA, mA, fkA = load(study, popA)
    dB, _, fkB = load(study, popB)
    idx = dA.features.index[fkA].intersection(dB.features.index[fkB])
    ia = dA.features.index.get_indexer(idx); ib = dB.features.index.get_indexer(idx)
    sA, sB = dA.samples, dB.samples
    donA = sA['replicate_id'].astype(str).to_numpy()
    donB = sB['replicate_id'].astype(str).to_numpy()
    ageA = pd.to_numeric(sA['time'], errors='coerce').to_numpy(float)
    ageB = pd.to_numeric(sB['time'], errors='coerce').to_numpy(float)
    rng = np.random.default_rng(seed)
    donors = np.unique(np.concatenate([donA, donB]))
    half = set(rng.permutation(donors)[: len(donors) // 2])

    res = {}
    for tag, axis_half in (('splitA', True), ('splitB', False)):
        inax_A = np.array([(d in half) == axis_half for d in donA])
        inax_B = np.array([(d in half) == axis_half for d in donB])
        yq = np.quantile(ageA[inax_A], 1 / 3)
        mu_A = dA.beta[np.ix_(inax_A & (ageA <= yq), ia)].mean(0)
        yqB = np.quantile(ageB[inax_B], 1 / 3)
        mu_B = dB.beta[np.ix_(inax_B & (ageB <= yqB), ib)].mean(0)
        axis = mu_B - mu_A
        use = ~inax_A
        X, age = design(sA, mA, use)
        Y = dA.beta[np.ix_(use, ia)]
        slope, Xk = fit_slope(Y, X[use])
        Z = np.column_stack([np.ones_like(mu_A), 0.5 - mu_A, axis])
        coef = np.linalg.lstsq(Z, slope, rcond=None)[0]
        # jackknife over donors used for the slope
        du = np.unique(donA[use])
        jk = []
        for d0 in du:
            k2 = donA[use] != d0
            s2, _ = fit_slope(Y[k2], Xk[k2])
            jk.append(np.linalg.lstsq(Z, s2, rcond=None)[0][2])
        jk = np.array(jk); nj = len(jk)
        se = np.sqrt((nj - 1) / nj * ((jk - jk.mean()) ** 2).sum())
        res[tag] = (coef[2], se, coef[1], len(du))
    (c1, s1, v1, n1), (c2, s2, v2, n2) = res['splitA'], res['splitB']
    c = (c1 + c2) / 2; se = np.sqrt(s1 ** 2 + s2 ** 2) / 2
    print(f'{study[:24]:<24} {popA:>9} -> {popB:<9} toward={c:+.4f}/dec  se={se:.4f}  z={c/se:+.2f}'
          f'  [halves {c1:+.4f},{c2:+.4f}]  conv0.5={(v1+v2)/2:+.4f}  n_cpg={len(idx)}', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3])
