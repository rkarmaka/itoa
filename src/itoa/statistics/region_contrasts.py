"""Region-level matched-control contrasts and count-aware quadratic summaries (mathematics only; no I/O).

All reductions use float64 and explicit probability boundaries. Reuses ``itoa.statistics.count_framework``,
``itoa.analysis.rejuvenation_validation``, ``itoa.analysis.paired_design``, and ``itoa.statistics.panel_contrast``.

Definitions
-----------
- 22 reference-methylation strata (``q`` bins): exact ``q = 0`` (bin 0), twenty 0.05-wide interior bins on
  ``(0, 1)`` (bin 1: ``(0, 0.05)``, bin 2: ``[0.05, 0.10)``, ..., bin 20: ``[0.95, 1.00)``), and exact ``q = 1``
  (bin 21).
- Per-animal signed methylation shift: ``shift_i = mean_j (p_ij - q_j)``.
- Per-animal binomial-corrected departure (first-pass ``MSE_binomial_corrected`` / framework ``D_c``):
  ``D_c,i = mean_j [(p_ij - q_j)^2 - v_ij] - mean_j [sum_{r in R} v_rj / n_R^2]``,
  where ``v_ij = p_ij (1 - p_ij) / (n_ij - 1)``.
- Per-animal decibel departure relative to held-out young mean:
  ``L_Dc,i = 10 log10(D_c,i / mean_{y in Y} D_c,y)``, undefined (``NaN``) when either numerator or denominator
  is non-positive (never silently clipped).
- Group-level corrected shift ``B_c`` and between-animal spread ``N_c`` follow ``itoa.statistics.count_framework``.
- Interval algebra operates on 0-based half-open ``[start, end)`` coordinates; 1-based cytosine position ``pos``
  lies inside ``[start, end)`` iff ``start < pos <= end`` (equivalently ``start <= pos - 1 < end``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..analysis.paired_design import paired_contrast
from ..analysis.rejuvenation_validation import contrast as welch_contrast
from .count_framework import quadratic, read_variance
from .panel_contrast import balance_table


# --------------------------------------------------------------------------- reference q strata (22 bins)
def q_bin_metadata(n_interior: int = 20) -> list[dict[str, Any]]:
    """Metadata for the 22 reference-methylation bins: exact q = 0, ``n_interior`` interior bins, exact q = 1."""
    if n_interior < 1:
        raise ValueError("n_interior must be >= 1")
    edges = np.linspace(0.0, 1.0, n_interior + 1, dtype=np.float64)
    meta: list[dict[str, Any]] = [
        {"bin": 0, "bin_label": "q = 0", "q_low": 0.0, "q_high": 0.0, "q_mid": 0.0, "is_boundary": True}
    ]
    for k in range(n_interior):
        lo, hi = float(edges[k]), float(edges[k + 1])
        meta.append({
            "bin": k + 1,
            "bin_label": f"{lo:.2f}–{hi:.2f}",
            "q_low": lo,
            "q_high": hi,
            "q_mid": 0.5 * (lo + hi),
            "is_boundary": False,
        })
    meta.append({
        "bin": n_interior + 1,
        "bin_label": "q = 1",
        "q_low": 1.0,
        "q_high": 1.0,
        "q_mid": 1.0,
        "is_boundary": True,
    })
    return meta


def assign_q_bins(q: ArrayLike, n_interior: int = 20) -> NDArray[np.int64]:
    """Assign each reference methylation value q in [0, 1] to one of ``n_interior + 2`` exact bins.

    Bin 0 is exact ``q == 0.0``; bin ``n_interior + 1`` is exact ``q == 1.0``; interior values ``0 < q < 1``
    are assigned via ``ceil(q * n_interior)`` clipped to ``[1, n_interior]`` (right-closed interior bins
    ``(0.00, 0.05]``, ``(0.05, 0.10]``, ..., ``(0.95, 1.00)``), matching the 2026-12-10 first-pass fine bins
    exactly across all 1,861,550 CpGs.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.ndim != 1:
        raise ValueError("q must be a 1-D array")
    if not np.isfinite(q_arr).all() or np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("q must be finite and within [0, 1]")
    out = np.empty(len(q_arr), dtype=np.int64)
    is_zero = q_arr == 0.0
    is_one = q_arr == 1.0
    interior = ~(is_zero | is_one)
    out[is_zero] = 0
    out[is_one] = n_interior + 1
    if interior.any():
        idx = np.ceil(q_arr[interior] * float(n_interior)).astype(np.int64)
        out[interior] = np.clip(idx, 1, n_interior)
    return out


# --------------------------------------------------------------------------- interval algebra (0-based half-open)
def merge_intervals(intervals: ArrayLike) -> NDArray[np.int64]:
    """Merge overlapping or directly adjacent 0-based half-open intervals ``[start, end)`` -> sorted disjoint array."""
    arr = np.asarray(intervals, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("intervals must have shape (m, 2)")
    if np.any(arr[:, 0] < 0) or np.any(arr[:, 1] <= arr[:, 0]):
        raise ValueError("intervals must satisfy 0 <= start < end")
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    s = arr[order, 0]
    e = arr[order, 1]
    out_s = [int(s[0])]
    out_e = [int(e[0])]
    for start, end in zip(s[1:], e[1:]):
        st, en = int(start), int(end)
        if st <= out_e[-1]:
            if en > out_e[-1]:
                out_e[-1] = en
        else:
            out_s.append(st)
            out_e.append(en)
    return np.column_stack([np.asarray(out_s, dtype=np.int64), np.asarray(out_e, dtype=np.int64)])


def intervals_overlap_mask(a: ArrayLike, b: ArrayLike) -> NDArray[np.bool_]:
    """Boolean mask of length ``len(a)``: True where interval ``a[i]`` overlaps at least 1 bp of any interval in ``b``."""
    a_arr = np.asarray(a, dtype=np.int64)
    if a_arr.size == 0:
        return np.zeros(0, dtype=bool)
    if a_arr.ndim != 2 or a_arr.shape[1] != 2:
        raise ValueError("a must have shape (m, 2)")
    b_merged = merge_intervals(b)
    if len(b_merged) == 0:
        return np.zeros(len(a_arr), dtype=bool)
    # Two half-open intervals [s1, e1) and [s2, e2) overlap iff s1 < e2 and s2 < e1.
    # For disjoint sorted b_merged, the first interval with e2 > s1 is at idx = searchsorted(b_end, a_start, side='right').
    idx = np.searchsorted(b_merged[:, 1], a_arr[:, 0], side="right")
    valid = idx < len(b_merged)
    hits = np.zeros(len(a_arr), dtype=bool)
    hits[valid] = b_merged[idx[valid], 0] < a_arr[valid, 1]
    return hits


def intersect_intervals(a: ArrayLike, b: ArrayLike) -> NDArray[np.int64]:
    """Exact merged intersection of two 0-based half-open interval sets ``a`` and ``b``."""
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    if len(ma) == 0 or len(mb) == 0:
        return np.empty((0, 2), dtype=np.int64)
    i = j = 0
    out: list[tuple[int, int]] = []
    na, nb = len(ma), len(mb)
    while i < na and j < nb:
        lo = int(max(ma[i, 0], mb[j, 0]))
        hi = int(min(ma[i, 1], mb[j, 1]))
        if lo < hi:
            out.append((lo, hi))
        if ma[i, 1] < mb[j, 1]:
            i += 1
        else:
            j += 1
    if not out:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(out, dtype=np.int64)


def build_polycomb_and_bivalent_regions(
    h3k27me3: Mapping[str, ArrayLike],
    h3k4me3: Mapping[str, ArrayLike],
    tss_windows: Mapping[str, ArrayLike],
    chroms: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Construct Polycomb, Bivalent, and all-H3K27me3 region maps across ``chroms`` (0-based half-open).

    - ``polycomb``: whole H3K27me3 peaks (after merging within H3K27me3? No: raw peak intervals tested individually
      for zero overlap with any H3K4me3 peak, then reported both as raw peak count and merged intervals/bp).
      Wait: if two overlapping H3K27me3 subpeaks exist and one overlaps H3K4me3 while the other does not, testing
      raw peaks preserves every non-overlapping peak while downstream CpG mutual-exclusion drops any CpG in both.
    - ``bivalent``: unclipped intersection intervals ``H3K27me3 ∩ H3K4me3`` that overlap at least 1 bp of any
      protein-coding TSS +/-1 kb window.
    - ``all_h3k27me3``: merged union of all H3K27me3 peaks (used to define the control pool outside all H3K27me3).
    """
    poly_raw: dict[str, NDArray[np.int64]] = {}
    poly_merged: dict[str, NDArray[np.int64]] = {}
    biv_intervals: dict[str, NDArray[np.int64]] = {}
    all_k27_merged: dict[str, NDArray[np.int64]] = {}

    for chrom in chroms:
        k27 = np.asarray(h3k27me3.get(chrom, np.empty((0, 2), dtype=np.int64)), dtype=np.int64)
        k4 = np.asarray(h3k4me3.get(chrom, np.empty((0, 2), dtype=np.int64)), dtype=np.int64)
        tss = np.asarray(tss_windows.get(chrom, np.empty((0, 2), dtype=np.int64)), dtype=np.int64)

        all_k27_merged[chrom] = merge_intervals(k27)

        if len(k27):
            has_k4 = intervals_overlap_mask(k27, k4)
            p_keep = k27[~has_k4]
        else:
            p_keep = np.empty((0, 2), dtype=np.int64)
        poly_raw[chrom] = p_keep
        poly_merged[chrom] = merge_intervals(p_keep)

        inter = intersect_intervals(k27, k4)
        if len(inter):
            near_tss = intervals_overlap_mask(inter, tss)
            b_keep = inter[near_tss]
        else:
            b_keep = np.empty((0, 2), dtype=np.int64)
        biv_intervals[chrom] = merge_intervals(b_keep)

    def _stats(raw_map: Mapping[str, NDArray[np.int64]], merged_map: Mapping[str, NDArray[np.int64]]) -> dict[str, int]:
        n_raw = int(sum(len(raw_map[c]) for c in chroms))
        n_merged = int(sum(len(merged_map[c]) for c in chroms))
        total_bp = int(sum(int(np.sum(merged_map[c][:, 1] - merged_map[c][:, 0])) for c in chroms if len(merged_map[c])))
        return {"n_raw_regions": n_raw, "n_merged_regions": n_merged, "total_bp": total_bp}

    return {
        "polycomb": {"raw": poly_raw, "merged": poly_merged, **_stats(poly_raw, poly_merged)},
        "bivalent": {"raw": biv_intervals, "merged": biv_intervals, **_stats(biv_intervals, biv_intervals)},
        "all_h3k27me3": {"merged": all_k27_merged, **_stats(all_k27_merged, all_k27_merged)},
    }


def positions_in_intervals(
    chroms: Sequence[str] | NDArray,
    pos_1based: ArrayLike,
    intervals_by_chrom: Mapping[str, ArrayLike],
) -> NDArray[np.bool_]:
    """Boolean mask of length ``len(pos_1based)``: True where 1-based cytosine ``pos`` lies in ``[start, end)``.

    Uses exact 1-based to 0-based conversion ``pos0 = pos - 1`` so ``start <= pos0 < end`` (i.e. ``start < pos <= end``).
    """
    c_arr = np.asarray(chroms, dtype=object)
    p_arr = np.asarray(pos_1based, dtype=np.int64)
    if len(c_arr) != len(p_arr):
        raise ValueError("chroms and pos_1based must have equal length")
    if np.any(p_arr < 1):
        raise ValueError("1-based positions must be >= 1")
    out = np.zeros(len(p_arr), dtype=bool)
    pos0 = p_arr - 1
    for chrom, iv in intervals_by_chrom.items():
        merged = merge_intervals(iv)
        if len(merged) == 0:
            continue
        cmask = c_arr == chrom
        if not cmask.any():
            continue
        pts = pos0[cmask]
        idx = np.searchsorted(merged[:, 1], pts, side="right")
        valid = idx < len(merged)
        hit = np.zeros(len(pts), dtype=bool)
        hit[valid] = merged[idx[valid], 0] <= pts[valid]
        out[cmask] = hit
    return out


# --------------------------------------------------------------------------- per-animal & group quadratic quantities
def reference_profile(
    k: ArrayLike,
    n: ArrayLike,
    ref_idx: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reference mean ``q``, sample SD ``sd_ref`` (ddof=1), and per-site reference read-variance term ``sum(v_r)/n_r^2``."""
    r_ix = np.asarray(ref_idx, dtype=np.int64)
    if len(r_ix) < 2:
        raise ValueError("Need >= 2 reference animals")
    kr = np.asarray(k[r_ix], dtype=np.float64)
    nr = np.asarray(n[r_ix], dtype=np.float64)
    pr = kr / nr
    q = pr.mean(axis=0, dtype=np.float64)
    sd_ref = pr.std(axis=0, ddof=1, dtype=np.float64)
    v_ref_sq = read_variance(kr, nr).sum(axis=0, dtype=np.float64) / float(len(r_ix) ** 2)
    return q, sd_ref, v_ref_sq


def per_animal_quadratic(
    k: ArrayLike,
    n: ArrayLike,
    ref_idx: ArrayLike,
    young_idx: ArrayLike,
    site_idx: ArrayLike | None = None,
    *,
    q_all: NDArray[np.float64] | None = None,
    v_ref_sq_all: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Compute per-animal ``shift``, raw ``D``, corrected ``D_c``, and ``L_Dc_dB_vs_young`` over ``site_idx``.

    Matches the 2026-12-10 framework specification:
        shift_i = mean_j (p_ij - q_j)
        D_c,i   = mean_j [(p_ij - q_j)^2 - v_ij] - mean_j [sum_{r in R} v_rj / n_R^2]
        L_Dc,i  = 10 * log10(D_c,i / mean_{y in Y} D_c,y)  (NaN when D_c,i <= 0 or baseline <= 0)
    """
    n_samples = k.shape[0]
    if q_all is None or v_ref_sq_all is None:
        q_full, _, vref_full = reference_profile(k, n, ref_idx)
    else:
        q_full, vref_full = q_all, v_ref_sq_all

    if site_idx is None:
        q = q_full
        vref_mean = float(np.mean(vref_full, dtype=np.float64))
        n_sites = len(q)
    else:
        idx = np.asarray(site_idx)
        q = q_full[idx]
        vref_mean = float(np.mean(vref_full[idx], dtype=np.float64))
        n_sites = int(len(q))

    if n_sites == 0:
        raise ValueError("site subset is empty")

    shift = np.empty(n_samples, dtype=np.float64)
    D_raw = np.empty(n_samples, dtype=np.float64)
    read_var_mean = np.empty(n_samples, dtype=np.float64)
    D_c = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        ki = np.asarray(k[i] if site_idx is None else k[i, site_idx], dtype=np.float64)
        ni = np.asarray(n[i] if site_idx is None else n[i, site_idx], dtype=np.float64)
        pi = ki / ni
        diff = pi - q
        shift[i] = float(np.mean(diff, dtype=np.float64))
        d_i = float(np.mean(diff * diff, dtype=np.float64))
        v_i = float(np.mean(read_variance(ki, ni), dtype=np.float64))
        D_raw[i] = d_i
        read_var_mean[i] = v_i
        D_c[i] = d_i - v_i - vref_mean

    y_ix = np.asarray(young_idx, dtype=np.int64)
    y_mean_dc = float(np.mean(D_c[y_ix], dtype=np.float64))
    L_dB = np.full(n_samples, np.nan, dtype=np.float64)
    if np.isfinite(y_mean_dc) and y_mean_dc > 0.0:
        pos = np.isfinite(D_c) & (D_c > 0.0)
        L_dB[pos] = 10.0 * np.log10(D_c[pos] / y_mean_dc)

    return {
        "n_cpg": np.full(n_samples, n_sites, dtype=np.int64),
        "shift": shift,
        "D": D_raw,
        "read_var": read_var_mean,
        "D_c": D_c,
        "L_Dc_dB_vs_young": L_dB,
        "young_mean_Dc": np.float64(y_mean_dc),
    }


def group_quadratic_summary(
    k: ArrayLike,
    n: ArrayLike,
    group_idx: ArrayLike,
    ref_idx: ArrayLike,
    site_idx: ArrayLike | None = None,
) -> dict[str, float | int]:
    """Scalar float64 means of ``count_framework.quadratic`` over ``site_idx`` for one animal group."""
    g_ix = np.asarray(group_idx, dtype=np.int64)
    r_ix = np.asarray(ref_idx, dtype=np.int64)
    if site_idx is None:
        kg, ng = k[g_ix], n[g_ix]
        kr, nr = k[r_ix], n[r_ix]
    else:
        kg, ng = k[g_ix][:, site_idx], n[g_ix][:, site_idx]
        kr, nr = k[r_ix][:, site_idx], n[r_ix][:, site_idx]
    res = quadratic(kg, ng, kr, nr)
    means = {key: float(np.mean(val, dtype=np.float64)) for key, val in res.items()}
    means["n_animals"] = int(len(g_ix))
    means["n_cpg"] = int(kg.shape[1])
    means["D_c"] = float(means["B_c"] + means["N_c"])
    means["identity_residual"] = float(means["D"] - means["B"] - means["N"])
    return means


def systematic_share(delta_B_c: float, delta_N_c: float) -> float:
    """Systematic share ``delta_B_c / (delta_B_c + delta_N_c)`` (NaN if denominator is zero)."""
    denom = float(delta_B_c) + float(delta_N_c)
    if not np.isfinite(denom) or abs(denom) <= 1e-18:
        return float("nan")
    return float(delta_B_c) / denom


# --------------------------------------------------------------------------- statistical tests (animals = replicates)
def evaluate_animal_contrasts(
    values: ArrayLike,
    y_idx: Sequence[int],
    a_idx: Sequence[int],
    old_pairs: Sequence[tuple[int, int]],
    young_pairs: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Run age (Welch Y vs A), OSK in old (paired t), and OSK in young (paired t) on a per-animal vector."""
    v = np.asarray(values, dtype=np.float64)
    y_vals = v[list(y_idx)]
    a_vals = v[list(a_idx)]
    age_delta, age_lo, age_hi = welch_contrast(y_vals, a_vals)

    oc = np.array([v[c] for c, _ in old_pairs], dtype=np.float64)
    ot = np.array([v[t] for _, t in old_pairs], dtype=np.float64)
    od = ot - oc
    old_delta, old_lo, old_hi, old_n = paired_contrast(oc, ot)

    yc = np.array([v[c] for c, _ in young_pairs], dtype=np.float64)
    yt = np.array([v[t] for _, t in young_pairs], dtype=np.float64)
    yd = yt - yc
    yng_delta, yng_lo, yng_hi, yng_n = paired_contrast(yc, yt)

    return [
        {
            "contrast": "age",
            "test": "welch_unpaired",
            "delta": float(age_delta),
            "ci_low": float(age_lo),
            "ci_high": float(age_hi),
            "n": int(len(y_vals) + len(a_vals)),
            "n_control_or_young": int(len(y_vals)),
            "n_treated_or_old": int(len(a_vals)),
            "pairs_down": None,
            "pairs_up": None,
        },
        {
            "contrast": "osk_old",
            "test": "paired_t",
            "delta": float(old_delta),
            "ci_low": float(old_lo),
            "ci_high": float(old_hi),
            "n": int(old_n),
            "n_control_or_young": int(old_n),
            "n_treated_or_old": int(old_n),
            "pairs_down": int(np.sum(od < 0)) if np.isfinite(od).all() else None,
            "pairs_up": int(np.sum(od > 0)) if np.isfinite(od).all() else None,
        },
        {
            "contrast": "osk_young",
            "test": "paired_t",
            "delta": float(yng_delta),
            "ci_low": float(yng_lo),
            "ci_high": float(yng_hi),
            "n": int(yng_n),
            "n_control_or_young": int(yng_n),
            "n_treated_or_old": int(yng_n),
            "pairs_down": int(np.sum(yd < 0)) if np.isfinite(yd).all() else None,
            "pairs_up": int(np.sum(yd > 0)) if np.isfinite(yd).all() else None,
        },
    ]


# --------------------------------------------------------------------------- 1:1 stratified nearest-neighbor matching
def match_controls_1to1_stratified(
    treated_features: ArrayLike,
    pool_features: ArrayLike,
    treated_strata: ArrayLike,
    pool_strata: ArrayLike,
    rng: np.random.Generator,
    *,
    scale: ArrayLike | None = None,
    rebuild_query_threshold: int = 512,
) -> NDArray[np.int64]:
    """Exact-stratum 1:1 nearest-neighbor matching without replacement via cKDTree.

    Matches every treated CpG to its nearest unused control in the same exact stratum (e.g. 22 ``q`` bins)
    under standardized Euclidean distance on ``features``. Rebuilds the stratum tree on remaining unused
    pool points whenever query expansion reaches ``rebuild_query_threshold``, preserving exact nearest-unused
    semantics while staying fast on large clustered RRBS strata.

    Returns 1-D integer array of length ``len(treated_features)`` giving matched indices into ``pool_features``
    (or ``-1`` if a stratum has fewer pool candidates than treated CpGs).
    """
    t = np.asarray(treated_features, dtype=np.float64)
    p = np.asarray(pool_features, dtype=np.float64)
    ts = np.asarray(treated_strata, dtype=np.int64)
    ps = np.asarray(pool_strata, dtype=np.int64)
    if t.ndim != 2 or p.ndim != 2 or t.shape[1] != p.shape[1]:
        raise ValueError("treated_features and pool_features must be (n, d) with matching d")
    if len(ts) != len(t) or len(ps) != len(p):
        raise ValueError("strata length must match feature row count")
    if not (np.isfinite(t).all() and np.isfinite(p).all()):
        raise ValueError("matching features must be finite")

    if scale is None:
        sd = p.std(axis=0, ddof=0)
        sc = np.where(sd > 0.0, sd, 1.0)
    else:
        sc = np.asarray(scale, dtype=np.float64)
        if sc.shape != (t.shape[1],) or np.any(sc <= 0.0) or not np.isfinite(sc).all():
            raise ValueError("scale must be a positive finite vector of length d")

    t_scaled = t / sc
    p_scaled = p / sc
    out = np.full(len(t), -1, dtype=np.int64)

    for s in np.unique(ts):
        t_idx = np.flatnonzero(ts == s)
        p_idx = np.flatnonzero(ps == s)
        if len(p_idx) == 0:
            continue
        order = rng.permutation(t_idx)
        active_pool = p_idx.copy()
        used = np.zeros(len(active_pool), dtype=bool)
        n_used = 0
        tree = cKDTree(p_scaled[active_pool])

        for ti in order:
            if n_used == len(active_pool):
                break
            rem = len(active_pool) - n_used
            # Compact tree if too many slots are used and search would scan deeply
            q_k = min(len(active_pool), 16)
            found_local = -1
            while True:
                _, nbrs = tree.query(t_scaled[ti], k=q_k)
                nbrs = np.atleast_1d(nbrs)
                avail = nbrs[~used[nbrs]]
                if len(avail):
                    found_local = int(avail[0])
                    break
                if q_k >= len(active_pool):
                    break
                if q_k >= rebuild_query_threshold and rem < len(active_pool):
                    keep_mask = ~used
                    active_pool = active_pool[keep_mask]
                    used = np.zeros(len(active_pool), dtype=bool)
                    n_used = 0
                    tree = cKDTree(p_scaled[active_pool])
                    q_k = min(len(active_pool), 16)
                else:
                    q_k = min(len(active_pool), q_k * 4)

            if found_local >= 0:
                used[found_local] = True
                n_used += 1
                out[ti] = int(active_pool[found_local])

    return out


def compute_balance_summary(
    treated_all_features: ArrayLike,
    control_all_features: ArrayLike,
    feature_names: Sequence[str],
    *,
    smd_flag_threshold: float = 0.1,
) -> list[dict[str, Any]]:
    """Compute standardized mean difference (SMD) and KS balance summary, flagging ``|SMD| > smd_flag_threshold``."""
    rows = balance_table(treated_all_features, control_all_features, list(feature_names))
    for r in rows:
        r["smd_flagged"] = bool(np.isfinite(r["smd"]) and abs(r["smd"]) > smd_flag_threshold)
    return rows
