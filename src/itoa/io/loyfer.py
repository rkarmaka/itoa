"""Loyfer et al. 2023 (GSE186458) WGBS atlas adapter: wgbstools hg38 CpG index and .beta files.

I/O only. wgbstools numbers every CpG of the reference 1..N in chromosome order
chr1..chr22, chrX, chrY, chrM, by the 1-based position of the C on the + strand.
A .beta file is N x 2 uint8 (methylated, covered) reads, each capped at 255.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WGBSTOOLS_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]


def _fai(fasta: Path) -> dict[str, tuple[int, int, int, int]]:
    out = {}
    for line in Path(str(fasta) + ".fai").read_text().splitlines():
        name, length, offset, bases, width = line.split("\t")[:5]
        out[name] = (int(length), int(offset), int(bases), int(width))
    return out


def chrom_sequence(fasta, chrom: str) -> bytes:
    """Upper-case sequence of one chromosome via the .fai index (chrM falls back to chrMT)."""
    fai = _fai(Path(fasta))
    key = chrom if chrom in fai else ("chrMT" if chrom == "chrM" and "chrMT" in fai else None)
    if key is None:
        raise KeyError(f"{chrom} not in {fasta}.fai")
    length, offset, bases, width = fai[key]
    n_lines = -(-length // bases)
    with open(fasta, "rb") as f:
        f.seek(offset)
        raw = f.read(length + n_lines * (width - bases))
    seq = raw.replace(b"\n", b"").replace(b"\r", b"")[:length].upper()
    if len(seq) != length:
        raise ValueError(f"{chrom}: read {len(seq)} bases, expected {length}")
    return seq


def cpg_positions(seq: bytes) -> np.ndarray:
    """1-based positions of C in every CG dinucleotide (+ strand)."""
    a = np.frombuffer(seq, dtype=np.uint8)
    return (np.flatnonzero((a[:-1] == 67) & (a[1:] == 71)) + 1).astype(np.int64)


def build_cpg_index(fasta, out) -> Path:
    """Write positions (int32, concatenated in wgbstools order) and per-chromosome offsets."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pos, starts, counts = [], [], []
    total = 0
    for chrom in WGBSTOOLS_CHROMS:
        p = cpg_positions(chrom_sequence(fasta, chrom))
        pos.append(p.astype(np.int32)); starts.append(total + 1); counts.append(len(p)); total += len(p)
    np.save(out / "cpg_pos.npy", np.concatenate(pos))
    np.savez(out / "cpg_chrom_offsets.npz", chroms=np.array(WGBSTOOLS_CHROMS), first_index=np.array(starts),
             n_cpg=np.array(counts))
    return out


class CpGIndex:
    """Map (chrom, 1-based C position) to the wgbstools CpG index."""

    def __init__(self, path):
        path = Path(path)
        self.pos = np.load(path / "cpg_pos.npy", mmap_mode="r")
        z = np.load(path / "cpg_chrom_offsets.npz")
        self.first = dict(zip(z["chroms"].tolist(), z["first_index"].tolist()))
        self.count = dict(zip(z["chroms"].tolist(), z["n_cpg"].tolist()))
        self.total = int(sum(self.count.values()))

    def positions(self, chrom: str) -> np.ndarray:
        a = self.first[chrom] - 1
        return np.asarray(self.pos[a:a + self.count[chrom]], dtype=np.int64)

    def lookup(self, chrom: str, pos1) -> np.ndarray:
        """wgbstools index (1-based) for each position, or 0 where the position is not a CpG C."""
        p = self.positions(chrom); q = np.asarray(pos1, dtype=np.int64)
        i = np.searchsorted(p, q); ok = (i < len(p)) & (p[np.minimum(i, len(p) - 1)] == q)
        return np.where(ok, i + self.first[chrom], 0)


def read_beta(path, index=None, n_cpg: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(methylated, covered) uint8 counts; index is 1-based wgbstools CpG indices (None = all)."""
    a = np.fromfile(path, dtype=np.uint8)
    if a.size % 2 or (n_cpg is not None and a.size != 2 * n_cpg):
        raise ValueError(f"{path}: {a.size} bytes is not a {n_cpg}-CpG .beta file")
    a = a.reshape(-1, 2)
    if index is not None:
        a = a[np.asarray(index, dtype=np.int64) - 1]
    if np.any(a[:, 0] > a[:, 1]):
        raise ValueError(f"{path}: methylated reads exceed coverage")
    return a[:, 0].copy(), a[:, 1].copy()
