"""I/O adapters for mouse mm10 ENCODE4 BED peaks, GENCODE vM25 GTF TSSs, and UCSC mm10.2bit CpG density.

I/O and coordinate parsing only; interval algebra and statistics live in ``itoa.statistics.region_contrasts``.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .bismark_zip import AUTOSOMES

AUTOSOME_NAMES: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 20))

_GENE_TYPE_RE = re.compile(r'gene_type\s+"([^"]+)"')
_TRANSCRIPT_TYPE_RE = re.compile(r'transcript_type\s+"([^"]+)"')


def _open_maybe_gz(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def read_encode_bed(
    path: str | Path,
    *,
    autosomes: set[str] | tuple[str, ...] = AUTOSOME_NAMES,
) -> tuple[dict[str, NDArray[np.int64]], dict[str, int]]:
    """Read an ENCODE BED / narrowPeak (.bed or .bed.gz) file into 0-based half-open autosomal intervals.

    Returns ``(intervals_by_chrom, summary_counts)`` where ``intervals_by_chrom[chrom]`` has shape ``(m, 2)``.
    Validates that every retained interval satisfies ``0 <= start < end``.
    """
    allowed = set(autosomes)
    buckets: dict[str, list[tuple[int, int]]] = {c: [] for c in AUTOSOME_NAMES if c in allowed}
    total_rows = 0
    non_autosomal = 0

    with _open_maybe_gz(Path(path)) as fh:
        for line in fh:
            if not line or line[0] == "#" or line.startswith(("track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                raise ValueError(f"Malformed BED line with fewer than 3 columns: {line[:80]!r}")
            total_rows += 1
            chrom = parts[0]
            start = int(parts[1])
            end = int(parts[2])
            if start < 0 or end <= start:
                raise ValueError(f"Invalid 0-based half-open BED interval: {chrom}:{start}-{end}")
            if chrom in buckets:
                buckets[chrom].append((start, end))
            else:
                non_autosomal += 1

    out: dict[str, NDArray[np.int64]] = {}
    retained = 0
    for chrom, pairs in buckets.items():
        if pairs:
            out[chrom] = np.asarray(pairs, dtype=np.int64)
            retained += len(pairs)
        else:
            out[chrom] = np.empty((0, 2), dtype=np.int64)

    summary = {
        "total_peaks": int(total_rows),
        "autosomal_peaks": int(retained),
        "non_autosomal_peaks": int(non_autosomal),
    }
    return out, summary


def read_gencode_protein_coding_tss_windows(
    gtf_path: str | Path,
    *,
    flank_bp: int = 1000,
    autosomes: set[str] | tuple[str, ...] = AUTOSOME_NAMES,
) -> tuple[dict[str, NDArray[np.int64]], dict[str, int]]:
    """Extract protein-coding transcript TSS +/-``flank_bp`` windows (0-based half-open) from GENCODE GTF.

    Selects rows with ``feature == 'transcript'``, ``gene_type == 'protein_coding'``, and
    ``transcript_type == 'protein_coding'``. In 1-based closed GTF coordinates, TSS is ``start`` on ``+``
    and ``end`` on ``-``; converting to 0-based ``tss0 = tss1 - 1``, the exact symmetric +/-``flank_bp``
    window is ``[max(0, tss0 - flank_bp), tss0 + flank_bp + 1)``.
    """
    if flank_bp < 0:
        raise ValueError("flank_bp must be >= 0")
    allowed = set(autosomes)
    buckets: dict[str, list[tuple[int, int]]] = {c: [] for c in AUTOSOME_NAMES if c in allowed}
    n_transcripts = 0
    n_non_autosomal = 0
    unique_tss_per_chrom: dict[str, set[int]] = {c: set() for c in buckets}

    with _open_maybe_gz(Path(gtf_path)) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "transcript":
                continue
            attrs = parts[8]
            m_gt = _GENE_TYPE_RE.search(attrs)
            if m_gt is None or m_gt.group(1) != "protein_coding":
                continue
            m_tt = _TRANSCRIPT_TYPE_RE.search(attrs)
            if m_tt is None or m_tt.group(1) != "protein_coding":
                continue
            chrom = parts[0]
            if chrom not in buckets:
                n_non_autosomal += 1
                continue
            start_1 = int(parts[3])
            end_1 = int(parts[4])
            strand = parts[6]
            if strand == "+":
                tss0 = start_1 - 1
            elif strand == "-":
                tss0 = end_1 - 1
            else:
                raise ValueError(f"Unexpected GTF strand {strand!r} on {chrom}:{start_1}-{end_1}")
            n_transcripts += 1
            unique_tss_per_chrom[chrom].add(tss0)
            lo = max(0, tss0 - flank_bp)
            hi = tss0 + flank_bp + 1
            buckets[chrom].append((lo, hi))

    out: dict[str, NDArray[np.int64]] = {}
    for chrom, pairs in buckets.items():
        out[chrom] = np.asarray(pairs, dtype=np.int64) if pairs else np.empty((0, 2), dtype=np.int64)

    summary = {
        "autosomal_protein_coding_transcripts": int(n_transcripts),
        "autosomal_unique_tss": int(sum(len(s) for s in unique_tss_per_chrom.values())),
        "non_autosomal_protein_coding_transcripts": int(n_non_autosomal),
        "flank_bp": int(flank_bp),
    }
    return out, summary


def count_cg_in_sequence_windows(
    seq_upper_ascii: NDArray[np.uint8],
    pos_1based: NDArray[np.int64],
    *,
    flank_bp: int = 50,
) -> NDArray[np.int32]:
    """Count ``CG`` dinucleotides fully inside ``[max(0, pos0 - flank_bp), min(L, pos0 + flank_bp + 1))``."""
    L = int(len(seq_upper_ascii))
    if L < 2:
        return np.zeros(len(pos_1based), dtype=np.int32)
    pos0 = np.asarray(pos_1based, dtype=np.int64) - 1
    if np.any((pos0 < 0) | (pos0 >= L)):
        raise ValueError("1-based position out of chromosome bounds")
    is_cg = (seq_upper_ascii[:-1] == ord("C")) & (seq_upper_ascii[1:] == ord("G"))
    # cs[k] = number of CG dinucleotides starting at index < k
    cs = np.empty(L, dtype=np.int32)
    cs[0] = 0
    np.cumsum(is_cg, dtype=np.int32, out=cs[1:])
    # A CG at index j spans [j, j+1]; it is inside [lo, hi) iff lo <= j <= hi - 2, i.e., j in [lo, hi - 1).
    lo = np.maximum(0, pos0 - flank_bp)
    hi = np.minimum(L, pos0 + flank_bp + 1)
    upper = np.maximum(lo, hi - 1)
    return (cs[upper] - cs[lo]).astype(np.int32)


def compute_local_cpg_density(
    twobit_path: str | Path,
    positions: pd.DataFrame,
    *,
    flank_bp: int = 50,
) -> NDArray[np.int32]:
    """Compute local ``mm10`` CpG density (count of ``CG`` dinucleotides within +/-``flank_bp`` bp) for each site.

    ``positions`` must have columns ``chrom`` and ``pos`` (1-based). Reads each chromosome sequence once from
    ``twobit_path`` via ``py2bit`` and computes exact counts via prefix sums.
    """
    if "chrom" not in positions or "pos" not in positions:
        raise ValueError("positions DataFrame must have columns 'chrom' and 'pos'")
    try:
        import py2bit
    except ImportError as exc:
        raise ImportError(
            "py2bit is required for compute_local_cpg_density(); install with `pip install 'itoa[sequencing]'`."
        ) from exc
    tb = py2bit.open(str(twobit_path))
    try:
        chrom_sizes = tb.chroms()
        out = np.empty(len(positions), dtype=np.int32)
        chroms = positions["chrom"].to_numpy()
        pos_arr = positions["pos"].to_numpy(dtype=np.int64)
        for chrom in pd.unique(chroms):
            if chrom not in chrom_sizes:
                raise ValueError(f"Chromosome {chrom!r} not found in {twobit_path}")
            mask = chroms == chrom
            seq_str = tb.sequence(str(chrom)).upper()
            seq_u8 = np.frombuffer(seq_str.encode("ascii"), dtype=np.uint8)
            out[mask] = count_cg_in_sequence_windows(seq_u8, pos_arr[mask], flank_bp=flank_bp)
    finally:
        tb.close()
    return out
