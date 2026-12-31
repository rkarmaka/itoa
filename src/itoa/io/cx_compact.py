"""Adapter for the compact per-chromosome CX cache (``data/GSE309680/compact_cx``). I/O and validation only."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

CONTEXTS = ("CG", "CA")
AUTOSOMES = tuple(str(i) for i in range(1, 23))
THIRD_BASE = {0: "A", 1: "C", 2: "G", 3: "T", 4: "N"}


@dataclass
class Sites:
    position: np.ndarray      # uint32, 1-based
    minus: np.ndarray         # bool, True for the '-' strand
    meth: np.ndarray          # uint32
    unmeth: np.ndarray        # uint32
    third_base: np.ndarray    # uint8 (A=0, C=1, G=2, T=3, other=4)
    n_collapsed: int          # source rows merged into a preceding identical (pos, strand)

    @property
    def coverage(self) -> np.ndarray:
        return self.meth.astype(np.int64) + self.unmeth


def donor_age(donor: str) -> int:
    """'GSM9271962_35y' -> 35."""
    return int(donor.rsplit("_", 1)[1].rstrip("y"))


def donors(cache_dir: str, context: str) -> list[str]:
    root = os.path.join(cache_dir, context)
    found = [d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "meta.json"))]
    return sorted(found, key=donor_age)


def meta(cache_dir: str, context: str, donor: str) -> dict:
    with open(os.path.join(cache_dir, context, donor, "meta.json")) as fh:
        return json.load(fh)


def coverage_histogram(cache_dir: str, context: str, donor: str) -> np.ndarray:
    """(5, 65536) int64 histogram of per-site depth by third base, over source rows."""
    return np.load(os.path.join(cache_dir, context, donor, "cov_hist_by_nb.npy"))


def load_sites(cache_dir: str, context: str, donor: str, chrom: str, *, collapse_duplicates: bool = True) -> Sites:
    """Load one chromosome. Rows must be non-decreasing in (pos, strand).

    Rows that repeat the preceding key are summed when ``collapse_duplicates`` (9 rows in GSE309680).
    """
    if context not in CONTEXTS:
        raise ValueError(f"context must be one of {CONTEXTS}")
    base = os.path.join(cache_dir, context, donor, chrom)
    key = np.fromfile(base + ".key.u32", dtype=np.uint32)
    m = np.fromfile(base + ".m.u16", dtype=np.uint16)
    u = np.fromfile(base + ".u.u16", dtype=np.uint16)
    nb = np.fromfile(base + ".nb.u8", dtype=np.uint8)
    if not (key.size == m.size == u.size == nb.size):
        raise ValueError(f"misaligned arrays in {base}")
    if key.size > 1 and np.any(key[1:] < key[:-1]):
        raise ValueError(f"decreasing coordinates in {base}")
    m = m.astype(np.uint32)
    u = u.astype(np.uint32)
    n_collapsed = 0
    if key.size > 1:
        new = np.r_[True, key[1:] != key[:-1]]
        n_collapsed = int(key.size - new.sum())
        if n_collapsed:
            if not collapse_duplicates:
                raise ValueError(f"{n_collapsed} duplicate keys in {base}")
            first = np.flatnonzero(new)
            m = np.add.reduceat(m, first, dtype=np.uint32)
            u = np.add.reduceat(u, first, dtype=np.uint32)
            key, nb = key[first], nb[first]
    return Sites(position=key >> np.uint32(1), minus=(key & np.uint32(1)).astype(bool), meth=m, unmeth=u,
                 third_base=nb, n_collapsed=n_collapsed)
