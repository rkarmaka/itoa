"""Genomic interval arithmetic on 0-based, half-open intervals [start, end) (pure functions, no I/O)."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def merge(starts: ArrayLike, ends: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Sort and merge overlapping or touching intervals of one chromosome."""
    s = np.asarray(starts, dtype=np.int64); e = np.asarray(ends, dtype=np.int64)
    if s.shape != e.shape or np.any(e <= s) or np.any(s < 0):
        raise ValueError("intervals must satisfy 0 <= start < end")
    if s.size == 0:
        return s, e
    o = np.argsort(s, kind="stable"); s, e = s[o], e[o]
    run_end = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] > run_end[:-1]]
    gid = np.cumsum(new) - 1
    ms = s[new]
    me = np.zeros(ms.size, dtype=np.int64); np.maximum.at(me, gid, e)
    return ms, me


def contains(merged: dict, chrom: ArrayLike, pos0: ArrayLike) -> NDArray[np.bool_]:
    """True where 0-based position pos0 on chrom lies inside a merged interval (dict chrom -> (starts, ends))."""
    c = np.asarray(chrom).astype(str); p = np.asarray(pos0, dtype=np.int64)
    out = np.zeros(p.shape, dtype=bool)
    for ch in np.unique(c):
        if ch not in merged:
            continue
        s, e = merged[ch]
        ix = np.flatnonzero(c == ch)
        k = np.searchsorted(s, p[ix], side="right") - 1
        ok = k >= 0
        out[ix[ok]] = p[ix[ok]] < e[k[ok]]
    return out


def window_count(sorted_positions: ArrayLike, query: ArrayLike, half_window: int, exclude_self: bool = True
                 ) -> NDArray[np.int64]:
    """Number of positions within [q - half_window, q + half_window] for each query (one chromosome, sorted input)."""
    s = np.asarray(sorted_positions, dtype=np.int64); q = np.asarray(query, dtype=np.int64)
    if s.size > 1 and np.any(np.diff(s) < 0):
        raise ValueError("positions must be sorted")
    n = np.searchsorted(s, q + half_window, side="right") - np.searchsorted(s, q - half_window, side="left")
    if exclude_self:
        i = np.searchsorted(s, q)
        present = (i < s.size) & (s[np.minimum(i, s.size - 1)] == q)
        n = n - present.astype(np.int64)
    return n
