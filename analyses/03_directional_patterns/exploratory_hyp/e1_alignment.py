"""E1. Where does the between-donor dispersion N actually live?

Two questions, one script.

(1) ENRICHMENT ALONG THE AGE-CHANGE DIRECTION.
    V_delta = delta' Cov delta / |delta|^2  is the between-donor variance along the mean
    age-change direction. A random direction gives V = N (the mean per-CpG variance), so
        enrichment E = V_delta / N      (random direction -> 1)
        share of N in that single direction = E / d   (random direction -> 1/d)
    Measured in the old band AND the young band: if pace heterogeneity accumulates with
    age the enrichment must be higher in the old band.

    delta_hat = delta + e has e drawn from the population covariance, so one estimate
    tilts toward high-variance directions and inflates E in every band. Two independent
    estimates (disjoint thirds of the old band, disjoint halves of the reference band)
    give unbiased cross-moments:
        num = Cov_O3(<y,d1>, <y,d2>) -> delta' Cov delta ;  den = d1.d2 -> |delta|^2

(2) EIGENSPECTRUM OF THE DONOR COVARIANCE in the old band, via the n x n Gram matrix
    (eigenvalues sum to d*N). Gives the variance fraction on each PC, the effective rank,
    how much of delta lies on the leading PCs, and how concentrated PC1 is on one donor
    -- a single-donor PC1 means the "dispersion" is one person, not a population property.

Usage: e1_alignment.py <out.csv>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import core

R_SPLITS = 80
G_JACK = 12
NPC = 5


def bands_for(age, band):
    if band == 'mesa':
        return core.bands_fixed(age, 45, 54, 65, 74)
    n = len(age)
    if n >= 36:
        return core.bands_tertile(age)
    order = np.argsort(age, kind='stable')
    k = max(3, n // 4)
    return order[:k], order[k:2 * k], order[2 * k:]


def moments(beta, refA, refB, old, yev, rng, r_splits):
    qA = np.asarray(beta[refA], dtype=np.float64).mean(0)
    qB = np.asarray(beta[refB], dtype=np.float64).mean(0)
    Ye = np.asarray(beta[yev], dtype=np.float64)
    Ye_c = Ye - Ye.mean(0)
    acc = {k: [] for k in ('nV_o', 'nV_y', 'den')}
    for _ in range(r_splits):
        p = rng.permutation(len(old))
        t = len(old) // 3
        O1, O2, O3 = old[p[:t]], old[p[t:2 * t]], old[p[2 * t:]]
        if min(len(O1), len(O2), len(O3)) < 3:
            continue
        d1 = np.asarray(beta[O1], dtype=np.float64).mean(0) - qA
        d2 = np.asarray(beta[O2], dtype=np.float64).mean(0) - qB
        Y3 = np.asarray(beta[O3], dtype=np.float64)
        Y3c = Y3 - Y3.mean(0)
        acc['nV_o'].append(float(np.cov(Y3c @ d1, Y3c @ d2, ddof=1)[0, 1]))
        acc['nV_y'].append(float(np.cov(Ye_c @ d1, Ye_c @ d2, ddof=1)[0, 1]))
        acc['den'].append(float(d1 @ d2))
    if not acc['den']:
        return None
    return {k: float(np.mean(v)) for k, v in acc.items()}


def enrich(beta, refA, refB, old, yev, seed, r_splits):
    m = moments(beta, refA, refB, old, yev, np.random.default_rng(seed), r_splits)
    if m is None or m['den'] <= 0:
        return None
    d = beta.shape[1]
    Yo = np.asarray(beta[old], dtype=np.float64)
    Ye = np.asarray(beta[yev], dtype=np.float64)
    N_old = float(np.mean(Yo.var(0, ddof=1)))
    N_yng = float(np.mean(Ye.var(0, ddof=1)))
    return dict(enrich_old=(m['nV_o'] / m['den']) / N_old,
                enrich_yng=(m['nV_y'] / m['den']) / N_yng,
                N_old=N_old, N_yng=N_yng, B=m['den'] / d, d=d)


def spectrum(beta, refA, refB, old, seed=5):
    """Eigenspectrum of the old-band donor covariance + unbiased alignment of delta."""
    Yo = np.asarray(beta[old], dtype=np.float64)
    n, d = Yo.shape
    Yc = Yo - Yo.mean(0)
    G = (Yc @ Yc.T) / (n - 1)                      # n x n, trace = d * N_old
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    tot = w.sum()
    f = w / tot

    # PC1 donor concentration: squared score share of the single largest donor
    sc1 = U[:, 0]
    conc1 = float(np.max(sc1 ** 2) / np.sum(sc1 ** 2))
    top3 = float(np.sum(np.sort(sc1 ** 2)[-3:]) / np.sum(sc1 ** 2))

    # alignment of delta with the leading PCs, delta from donors outside the PCA set
    rng = np.random.default_rng(seed)
    qA = np.asarray(beta[refA], dtype=np.float64).mean(0)
    qB = np.asarray(beta[refB], dtype=np.float64).mean(0)
    aligns = np.zeros(min(NPC, n - 1))
    reps = 0
    for _ in range(20):
        p = rng.permutation(n)
        h = n // 2
        A, Bx = old[p[:h]], old[p[h:]]
        if min(len(A), len(Bx)) < 4:
            continue
        ha = len(A) // 2
        d1 = np.asarray(beta[A[:ha]], dtype=np.float64).mean(0) - qA
        d2 = np.asarray(beta[A[ha:]], dtype=np.float64).mean(0) - qB
        den = float(d1 @ d2)
        if den <= 0:
            continue
        Yb = np.asarray(beta[Bx], dtype=np.float64)
        Ybc = Yb - Yb.mean(0)
        Gb = (Ybc @ Ybc.T) / (len(Bx) - 1)
        wb, Ub = np.linalg.eigh(Gb)
        ob = np.argsort(wb)[::-1]
        wb, Ub = wb[ob], Ub[:, ob]
        for k in range(len(aligns)):
            if k >= len(wb) or wb[k] <= 0:
                continue
            vk = (Ybc.T @ Ub[:, k]) / np.sqrt(wb[k] * (len(Bx) - 1))   # unit CpG-space PC
            aligns[k] += float((d1 @ vk) * (d2 @ vk) / den)
        reps += 1
    if reps:
        aligns /= reps
    return f, float((tot ** 2) / np.sum(w ** 2)), conc1, top3, aligns


def run(key, band, rows):
    beta, age, cpg, sid = core.load(key)
    ref, yev, old = bands_for(age, band)
    if len(ref) < 6 or len(yev) < 4 or len(old) < 9:
        print(f'{key}: too few donors ({len(ref)}/{len(yev)}/{len(old)})'); return
    rp = np.random.default_rng(3).permutation(len(ref))
    refA, refB = ref[np.sort(rp[:len(ref) // 2])], ref[np.sort(rp[len(ref) // 2:])]

    base = enrich(beta, refA, refB, old, yev, 42, R_SPLITS)
    if base is None:
        print(f'{key}: no usable direction'); return
    f, effrank, conc1, top3, aligns = spectrum(beta, refA, refB, old)

    reps = []
    for gi, grp in enumerate(core.groups(len(old), G_JACK, seed=11)):
        keep = np.setdiff1d(np.arange(len(old)), grp)
        if len(keep) < 9:
            continue
        s = enrich(beta, refA, refB, old[keep], yev, 100 + gi, max(20, R_SPLITS // 4))
        if s:
            reps.append(s['enrich_old'])
    se = core.jackknife_se(reps, G_JACK)
    d = base['d']

    row = dict(key=key, band=band, n_ref=len(ref), n_yng=len(yev), n_old=len(old), d=d,
               enrich_old=base['enrich_old'], enrich_old_se=se,
               enrich_yng=base['enrich_yng'],
               enrich_ratio=base['enrich_old'] / base['enrich_yng']
               if base['enrich_yng'] else np.nan,
               share_old=base['enrich_old'] / d, share_yng=base['enrich_yng'] / d,
               z=(base['enrich_old'] - 1) / se if se and se > 0 else np.nan,
               eff_rank=effrank, pc1_frac=f[0], pc2_frac=f[1] if len(f) > 1 else np.nan,
               pc3_frac=f[2] if len(f) > 2 else np.nan,
               pc1to5_frac=float(np.sum(f[:5])),
               pc1_top1_donor=conc1, pc1_top3_donor=top3,
               N_old=base['N_old'], N_yng=base['N_yng'], B=base['B'])
    for k in range(len(aligns)):
        row[f'align_pc{k+1}'] = aligns[k]
    rows.append(row)
    print(f"{key:46s} n={len(old):4d}  E_old={base['enrich_old']:9.1f}"
          f"+-{(se if se else np.nan):8.1f}  E_yng={base['enrich_yng']:9.1f}  "
          f"share={row['share_old']*100:6.3f}%  effrank={effrank:5.1f}  "
          f"PC1={f[0]*100:5.1f}% (1 donor {conc1*100:4.1f}%)  "
          f"alignPC1={aligns[0]*100 if len(aligns) else np.nan:6.2f}%")


if __name__ == '__main__':
    out = Path(sys.argv[1])
    keys = sorted(p.stem for p in core.MAT.glob('*.npz'))
    rows = []
    for k in keys:
        band = 'mesa' if k.startswith('gse56046') else 'tertile'
        try:
            run(k, band, rows)
        except Exception as e:
            print(f'{k}: FAILED {type(e).__name__}: {e}')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'\nwrote {out}')
