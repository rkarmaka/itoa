"""Bismark CpG coverage files inside a zip archive, described by a sample sheet (I/O only).

Each ``.cov.gz`` row is one cytosine: chromosome, start, end (1-based, start == end), methylation percentage,
methylated count, unmethylated count. Cytosine positions are kept as supplied; opposite strands are not inferred
or collapsed. Only autosomes named ``chr1``..``chr19`` (mm10) are retained. A source-hashed cache lets reruns skip
decompression.
"""
import gzip
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from ..provenance import sha256_file

AUTOSOMES = {f'chr{i}': i for i in range(1, 20)}
POSITION_SCALE = 10**10  # key = chromosome number * POSITION_SCALE + 1-based position
SHEET_COLUMNS = ['sample_id', 'condition', 'age_group', 'animal_id', 'file']


sha256 = sha256_file   # kept under its historical name for existing callers


def read_sample_sheet(path):
    sheet = pd.read_csv(path, dtype=str)
    missing = [c for c in SHEET_COLUMNS if c not in sheet]
    if missing:
        raise ValueError(f'Sample sheet lacks columns {missing}')
    if sheet[SHEET_COLUMNS].isna().any().any():
        raise ValueError('Sample sheet has missing values')
    if sheet.sample_id.duplicated().any() or sheet.file.duplicated().any():
        raise ValueError('Duplicate sample identifiers or files')
    return sheet


def _members(archive, files):
    """Map each sheet file name to exactly one archive member, ignoring macOS resource forks."""
    names = [n for n in archive.namelist() if not n.startswith('__MACOSX/') and not n.endswith('/')]
    found = {}
    for f in files:
        hits = [n for n in names if PurePosixPath(n).name == f]
        if len(hits) != 1:
            raise ValueError(f'Expected one archive member for {f}, found {len(hits)}')
        found[f] = hits[0]
    return found


def _parse(raw):
    frame = pd.read_csv(raw, sep='\t', header=None, names=['chrom', 'start', 'end', 'percent', 'm', 'u'],
                        dtype={'chrom': str, 'start': np.float64, 'end': np.float64, 'percent': np.float64,
                               'm': np.float64, 'u': np.float64})
    numeric = frame[['start', 'end', 'percent', 'm', 'u']].to_numpy(np.float64)
    if not np.isfinite(numeric).all() or (numeric[:, [0, 1, 3, 4]] % 1 != 0).any():
        raise ValueError('Nonfinite or noninteger coordinates/counts')
    if (frame.start < 1).any() or (frame.start != frame.end).any() or (frame[['m', 'u']] < 0).any().any():
        raise ValueError('Invalid Bismark coordinates/counts')
    n = frame.m + frame.u
    if (n <= 0).any() or not np.allclose(frame.percent, 100 * frame.m / n, atol=1e-6):
        raise ValueError('Reported percentage inconsistent with counts')
    chrom = frame.chrom.map(AUTOSOMES)
    auto = chrom.notna().to_numpy()
    key = chrom.fillna(0).to_numpy(np.int64) * POSITION_SCALE + frame.start.to_numpy(np.int64)
    if pd.Series(np.where(auto, key, -np.arange(len(key)) - 1)).duplicated().any():
        raise ValueError('Duplicate cytosine coordinate')
    return key, frame.m.to_numpy(np.int64), n.to_numpy(np.int64), auto, frame.chrom.nunique()


def load_counts(zip_path, sheet, cache, min_coverage=10):
    """Read each sample once and keep autosomal positions with >= min_coverage reads in every sheet sample.

    Returns methylated and coverage arrays (samples x positions, int32, sheet order), positions as a frame
    (chrom, pos; 1-based) and per-sample QC records.
    """
    if min_coverage < 2:
        raise ValueError('Minimum coverage must be >= 2')
    cache = Path(cache)
    sidecar = cache.with_suffix('.json')
    fingerprint = {'archive_sha256': sha256(zip_path), 'minimum_coverage': int(min_coverage),
                   'samples': sheet.sample_id.tolist(), 'files': sheet.file.tolist(),
                   'loader_sha256': sha256(__file__)}
    if cache.exists() and sidecar.exists():
        stored = json.loads(sidecar.read_text())
        if stored['fingerprint'] == fingerprint:
            with np.load(cache, allow_pickle=False) as data:
                key = data['key']
                positions = pd.DataFrame({'chrom': 'chr' + (key // POSITION_SCALE).astype(str),
                                          'pos': key % POSITION_SCALE})
                return data['methylated'], data['coverage'], positions, stored['qc']
    kept, qc = [], []
    with zipfile.ZipFile(zip_path) as archive:
        members = _members(archive, sheet.file.tolist())
        for row in sheet.itertuples():
            with archive.open(members[row.file]) as fh, gzip.GzipFile(fileobj=fh) as raw:
                key, m, n, auto, n_contigs = _parse(raw)
            keep = auto & (n >= min_coverage)
            qc.append({'sample_id': row.sample_id, 'input_sites': int(len(key)), 'contigs': int(n_contigs),
                       'non_autosomal': int((~auto).sum()), 'below_coverage_autosomal': int((auto & ~keep).sum()),
                       'retained_sites': int(keep.sum()), 'total_calls': int(n.sum()),
                       'median_coverage_all_sites': float(np.median(n))})
            kept.append((key[keep], m[keep], n[keep]))
            print(f'{row.sample_id}: {keep.sum():,} autosomal positions >= {min_coverage} reads', flush=True)
    common = kept[0][0]
    for key, _, _ in kept[1:]:
        common = np.intersect1d(common, key, assume_unique=True)
    if not len(common):
        raise ValueError('No common adequately covered positions')
    methylated = np.empty((len(kept), len(common)), dtype=np.int32)
    coverage = np.empty_like(methylated)
    for i, (key, m, n) in enumerate(kept):
        order = np.argsort(key)
        idx = order[np.searchsorted(key, common, sorter=order)]
        if not np.array_equal(key[idx], common):
            raise AssertionError('Position alignment failed')
        methylated[i], coverage[i] = m[idx], n[idx]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, methylated=methylated, coverage=coverage, key=common)
    sidecar.write_text(json.dumps({'fingerprint': fingerprint, 'qc': qc}, indent=2))
    positions = pd.DataFrame({'chrom': 'chr' + (common // POSITION_SCALE).astype(str), 'pos': common % POSITION_SCALE})
    return methylated, coverage, positions, qc
