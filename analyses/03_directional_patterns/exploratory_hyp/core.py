import os
"""Shared math for the hypothesis experiments (scratch only, not project code).

Mirrors docs/THEORY.md sections 4.9, 4.13-4.15:
  D_j = E_i[(b_ij - q_j)^2];  B_j = (mu_j - q_j)^2;  N_j = Var_i(b_ij);  D = B + N (ddof=0)
  I_het,j = H(mu_j) - E_i[H(b_ij)]
  approx   I_het,j ~= N_j / (2 ln2 mu_j (1 - mu_j))
"""
import numpy as np
from pathlib import Path

MAT = Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache')) / 'mat'
LN2 = np.log(2.0)


def load(key):
    z = np.load(MAT / f'{key}.npz', allow_pickle=True)
    return z['beta'], z['age'].astype(np.float64), z['cpg'], z['sid']


def Hb(p):
    """Bernoulli entropy in bits. Exact convention 0 log2 0 = 0."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.shape, dtype=np.float64)
    m = (p > 0.0) & (p < 1.0)
    pp = p[m]
    out[m] = -(pp * np.log2(pp) + (1.0 - pp) * np.log2(1.0 - pp))
    return out


def decomp(Y, q, ddof=0):
    """D, B, N averaged over CpGs. With ddof=0 the identity D = B + N is exact."""
    Y = np.asarray(Y, dtype=np.float64)
    mu = Y.mean(0)
    B = float(np.mean((mu - q) ** 2))
    N = float(np.mean(Y.var(0, ddof=ddof)))
    D = float(np.mean((Y - q) ** 2))
    return D, B, N


def b_corrected(Y, q, Yref):
    """Finite-sample drift correction, THEORY.md 4.14 (ddof=1 variance terms)."""
    Y = np.asarray(Y, dtype=np.float64)
    Yref = np.asarray(Yref, dtype=np.float64)
    B = float(np.mean((Y.mean(0) - q) ** 2))
    return B - float(np.mean(Y.var(0, ddof=1))) / Y.shape[0] \
             - float(np.mean(Yref.var(0, ddof=1))) / Yref.shape[0]


def donor_departure(Y, q):
    """d_i = mean_j (y_ij - q_j)^2.  mean_i d_i == D."""
    return ((np.asarray(Y, dtype=np.float64) - q) ** 2).mean(1)


def bands_tertile(age, seed=42):
    """ref / young-eval / old. Young tertile split 50/50 by alternating age rank."""
    n = len(age)
    order = np.argsort(age, kind='stable')
    k = n // 3
    young = order[:k]
    old = order[n - k:]
    ya = young[np.argsort(age[young], kind='stable')]
    ref = ya[0::2]
    yev = ya[1::2]
    return ref, yev, old


def bands_fixed(age, ref_lo, ref_hi, old_lo, old_hi, seed=42):
    """Paper-style: 50/50 split of a fixed reference band, fixed old band."""
    rng = np.random.default_rng(seed)
    inref = np.flatnonzero((age >= ref_lo) & (age <= ref_hi))
    rng.shuffle(inref)
    h = len(inref) // 2
    ref, yev = np.sort(inref[:h]), np.sort(inref[h:])
    old = np.flatnonzero((age >= old_lo) & (age <= old_hi))
    return ref, yev, old


def jackknife_se(vals, n_groups):
    """Delete-d jackknife SE from leave-one-group-out replicates."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    g = len(v)
    if g < 3:
        return np.nan
    return float(np.sqrt((g - 1) / g * np.sum((v - v.mean()) ** 2)))


def groups(n, g, seed=42):
    """Partition 0..n-1 into g roughly equal random groups."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [np.sort(a) for a in np.array_split(idx, min(g, n))]
