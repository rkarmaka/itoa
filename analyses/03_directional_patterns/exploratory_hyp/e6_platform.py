"""E6c. Is the 450K-vs-EPIC disagreement technical noise, or different probe sets?

GSE222595 measured adipose on both arrays. e6_contrast.py found |z| ~ 2 between them,
which would put the technical floor at the same size as the biological effect claimed.
But the two arrays carry different CpGs, so part of that gap is "different probes", not
"unstable measurement". This recomputes the statistic on the INTERSECTION of probes.
"""
import numpy as np, pandas as pd, core

W, NB, MIN_BIN, G = 0.025, 40, 200, 12
PAIRS = [('SubQ', 'gse222595_adipocyte_replication__SubQ_450K',
          'gse222595_adipocyte_replication__SubQ_EPIC'),
         ('Visc', 'gse222595_adipocyte_replication__Visc_450K',
          'gse222595_adipocyte_replication__Visc_EPIC')]


def slopes(beta, age, idx, cols):
    a = age[idx] / 10.0; a = a - a.mean()
    Y = np.asarray(beta[idx][:, cols], dtype=np.float64); Y = Y - Y.mean(0)
    return (a @ Y) / float(a @ a)


def fgl(key, cols=None):
    beta, age, cpg, sid = core.load(key)
    if cols is None:
        cols = np.arange(len(cpg))
    ref, _, _ = core.bands_tertile(age)
    rest = np.setdiff1d(np.arange(len(age)), ref)
    q = np.asarray(beta[ref][:, cols], dtype=np.float64).mean(0)
    b = np.clip((q / W).astype(np.int64), 0, NB - 1)
    cnt = np.bincount(b, minlength=NB).astype(np.float64)
    c = (np.arange(NB) + 0.5) * W
    win = np.flatnonzero((c >= 0.05 - 1e-9) & (c <= 0.45 + 1e-9) & (cnt >= MIN_BIN))

    def stat(ii):
        sl = slopes(beta, age, ii, cols)
        pos = np.bincount(b, weights=(sl > 0).astype(float), minlength=NB)
        with np.errstate(invalid='ignore'):
            return float(np.mean((pos / cnt)[win]))
    v = stat(rest)
    reps = [stat(rest[np.setdiff1d(np.arange(len(rest)), g)])
            for g in core.groups(len(rest), G, seed=5)]
    return v, core.jackknife_se(reps, G), len(cols)


for name, a, b in PAIRS:
    ca = core.load(a)[2]; cb = core.load(b)[2]
    common = np.intersect1d(ca, cb)
    ia = np.flatnonzero(np.isin(ca, common)); ib = np.flatnonzero(np.isin(cb, common))
    fa, sa, na = fgl(a); fb, sb, nb = fgl(b)
    ga, qa, _ = fgl(a, ia); gb, qb, _ = fgl(b, ib)
    d1, s1 = fb - fa, np.sqrt(sa**2 + sb**2)
    d2, s2 = gb - ga, np.sqrt(qa**2 + qb**2)
    print(f'{name}: probes 450K={na} EPIC={nb} common={len(common)}')
    print(f'   all probes    450K {fa:.3f}+-{sa:.3f}  EPIC {fb:.3f}+-{sb:.3f}'
          f'   diff {d1:+.3f}+-{s1:.3f}  z={d1/s1:+.2f}')
    print(f'   common probes 450K {ga:.3f}+-{qa:.3f}  EPIC {gb:.3f}+-{qb:.3f}'
          f'   diff {d2:+.3f}+-{s2:.3f}  z={d2/s2:+.2f}')
