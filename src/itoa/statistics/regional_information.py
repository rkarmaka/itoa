"""Fixed-bin information measures for paired regional values, and additive reference-fidelity sums.

Mathematics only; no I/O, no dataset constants, no biological interpretation.

Definitions
-----------
Fixed bins
    Strictly increasing edges e_0 < e_1 < ... < e_K, identical for every sample being compared. A value v is in
    bin k when e_k <= v < e_{k+1}; the last bin is closed, [e_{K-1}, e_K]. Values outside [e_0, e_K] are an error.

Plug-in (empirical) entropies, in bits, of the joint histogram n_{ab} of paired values (X, Y), with
P(a, b) = n_{ab} / N and the convention 0 log 0 = 0:
    H(X), H(Y)            marginal entropies
    H(X, Y)               joint entropy
    I(X; Y) = H(X) + H(Y) - H(X, Y)                      mutual information (shared information)
    H(Y | X) = H(X, Y) - H(X),  H(X | Y) = H(X, Y) - H(Y)  conditional entropies (conditional uncertainty)
These are exact identities of the empirical histogram, so H(Y) = I(X; Y) + H(Y | X) holds by construction.
The Miller-Madow first-order bias of the plug-in MI, (B_xy - B_x - B_y + 1) / (2 N ln 2) with B the number of
occupied cells, is reported separately and is not subtracted.

Here the samples are genomic windows, so these quantities describe the across-window distribution of regional
values. They are not entropies of joint molecular states on individual DNA molecules.

Reference fidelity (``fidelity_sums``)
    Per-feature quantities of an observed probability p against a reference probability q, summed over features so
    that chunks (for example chromosomes) can be merged exactly by addition. Every per-feature value comes from
    ``itoa.core``: BCE(q, p), H(q), H(p), KL(q || p) = BCE(q, p) - H(q), JSD(p, q), (p - q)^2, |p - q| and the
    centred reference power (2q - 1)^2. ``fidelity_from_sums`` returns means and the ITOA decibel quantities:
    SDR = 10 log10[mean (2q - 1)^2 / (4 mean (p - q)^2)] (as ``itoa.core.sdr``) and, for a supplied baseline distortion
    D_0, L_D = 10 log10[D / D_0].
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import xlogy

from ..core import bce, entropy, forward_kl, jsd, power_db, probability, regularize

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- fixed bins
def check_edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype=np.float64)
    if e.ndim != 1 or e.size < 2 or not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        raise ValueError("edges must be a 1-D, finite, strictly increasing array with at least two values")
    return e


def bin_index(values, edges) -> np.ndarray:
    """0-based bin of each value; left-closed bins, last bin closed. Out-of-range or non-finite values raise."""
    e = check_edges(edges)
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("values must be finite")
    if v.size and (v.min() < e[0] or v.max() > e[-1]):
        raise ValueError(f"values must lie in [{e[0]}, {e[-1]}]")
    idx = np.searchsorted(e, v, side="right") - 1
    idx[v == e[-1]] = e.size - 2
    return idx.astype(np.int64)


def joint_counts(ix, iy, kx: int, ky: int) -> np.ndarray:
    """(kx, ky) int64 contingency table of paired bin indices."""
    ix = np.asarray(ix, dtype=np.int64)
    iy = np.asarray(iy, dtype=np.int64)
    if ix.shape != iy.shape or ix.ndim != 1:
        raise ValueError("ix and iy must be 1-D and aligned")
    if ix.size and (ix.min() < 0 or ix.max() >= kx or iy.min() < 0 or iy.max() >= ky):
        raise ValueError("bin index out of range")
    return np.bincount(ix * ky + iy, minlength=kx * ky).astype(np.int64).reshape(kx, ky)


def coarsen(counts, fx: int, fy: int) -> np.ndarray:
    """Merge blocks of fx x fy adjacent cells (equivalent to keeping every fx-th / fy-th edge)."""
    c = np.asarray(counts)
    kx, ky = c.shape
    if kx % fx or ky % fy:
        raise ValueError("bin counts must be divisible by the coarsening factors")
    return c.reshape(kx // fx, fx, ky // fy, fy).sum(axis=(1, 3))


def _entropy_of_counts(c) -> float:
    c = np.asarray(c, dtype=np.float64).ravel()
    n = c.sum()
    if n <= 0:
        raise ValueError("empty histogram")
    p = c / n
    return float(-xlogy(p, p).sum() / LN2)


def information_decomposition(counts) -> dict:
    """Plug-in entropies (bits) of a 2-D histogram with rows = X bins and columns = Y bins."""
    c = np.asarray(counts)
    if c.ndim != 2 or not np.issubdtype(c.dtype, np.integer) or np.any(c < 0):
        raise ValueError("counts must be a 2-D array of non-negative integers")
    n = int(c.sum())
    hx = _entropy_of_counts(c.sum(axis=1))
    hy = _entropy_of_counts(c.sum(axis=0))
    hxy = _entropy_of_counts(c)
    mi = hx + hy - hxy
    bx, by, bxy = int((c.sum(axis=1) > 0).sum()), int((c.sum(axis=0) > 0).sum()), int((c > 0).sum())
    return dict(n=n, H_x=hx, H_y=hy, H_xy=hxy, MI=mi, H_y_given_x=hxy - hx, H_x_given_y=hxy - hy,
                MI_over_H_x=mi / hx if hx > 0 else float("nan"), MI_over_H_y=mi / hy if hy > 0 else float("nan"),
                MI_mm_bias=(bxy - bx - by + 1) / (2.0 * n * LN2), occupied_x=bx, occupied_y=by, occupied_xy=bxy)


# --------------------------------------------------------------------------- reference fidelity
SUM_KEYS = ("n", "sum_bce", "n_bce_divergent", "sum_bce_clipped", "n_clipped", "sum_h_q", "sum_h_p", "sum_kl",
            "sum_kl_clipped", "sum_jsd", "sum_sq", "sum_abs", "sum_power", "sum_p", "sum_q")


def fidelity_sums(p, q, *, epsilon: float) -> dict:
    """Additive per-feature sums of reference-fidelity quantities (float64).

    ``sum_bce`` and ``sum_kl`` are exact and become +inf when any feature has p in {0, 1} with q != p; such features
    are counted in ``n_bce_divergent``. ``*_clipped`` use p clipped to [epsilon, 1 - epsilon] (``itoa.core.regularize``)
    with the same, unclipped q, and ``n_clipped`` counts the clipped p values.
    """
    p, q = probability(p), probability(q)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("p and q must be 1-D and aligned")
    with np.errstate(divide="ignore"):
        b = bce(q, p)
    pc, rec = regularize(p, epsilon)
    bc = bce(q, pc)
    hq, hp = entropy(q), entropy(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = forward_kl(q, p)
    d = p - q
    return dict(n=int(p.size), sum_bce=float(b.sum()), n_bce_divergent=int((~np.isfinite(b)).sum()),
                sum_bce_clipped=float(bc.sum()), n_clipped=int(rec["affected"]), sum_h_q=float(hq.sum()),
                sum_h_p=float(hp.sum()), sum_kl=float(kl.sum()), sum_kl_clipped=float((bc - hq).sum()),
                sum_jsd=float(jsd(p, q).sum()), sum_sq=float(d @ d), sum_abs=float(np.abs(d).sum()),
                sum_power=float(((2 * q - 1) ** 2).sum()), sum_p=float(p.sum()), sum_q=float(q.sum()))


def merge_sums(parts) -> dict:
    parts = list(parts)
    if not parts:
        raise ValueError("nothing to merge")
    out = {}
    for k in SUM_KEYS:
        vals = [s[k] for s in parts]
        out[k] = int(sum(vals)) if k in ("n", "n_bce_divergent", "n_clipped") else math.fsum(vals)
    return out


def fidelity_from_sums(s: dict, baseline_distortion: float | None = None) -> dict:
    """Means per feature and decibel quantities. SDR is undefined (NaN) for zero reference power and +inf for zero
    distortion, as ``itoa.core.sdr``. L_D is returned only when ``baseline_distortion`` is given."""
    n = s["n"]
    if n <= 0:
        raise ValueError("no features")
    distortion = s["sum_sq"] / n
    power = s["sum_power"] / n
    sdr = float("nan") if power == 0 else float(power_db(power, 4 * distortion))
    out = dict(n_features=n, mean_p=s["sum_p"] / n, mean_q=s["sum_q"] / n, bce=s["sum_bce"] / n,
               bce_divergent_fraction=s["n_bce_divergent"] / n, bce_clipped=s["sum_bce_clipped"] / n,
               clipped_fraction=s["n_clipped"] / n, reference_entropy=s["sum_h_q"] / n, entropy=s["sum_h_p"] / n,
               excess_bce=s["sum_kl"] / n, excess_bce_clipped=s["sum_kl_clipped"] / n, jsd=s["sum_jsd"] / n,
               distortion=distortion, mae=s["sum_abs"] / n, reference_power=power, sdr_db=sdr,
               distortion_db=float(power_db(distortion)))
    if baseline_distortion is not None:
        out["signal_loss_db"] = float(power_db(distortion, baseline_distortion))
    return out
