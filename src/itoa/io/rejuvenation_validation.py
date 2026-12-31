"""Local GEO metadata and count-preserving Bismark archive adapters."""
import gzip
import json
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from ..provenance import sha256_file


sha256 = sha256_file   # kept under its historical name for existing callers


def soft_samples(path):
    records, row = [], None
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.startswith('^'):
                if row is not None:
                    records.append(row)
                row = {'sample_id': line.strip().split(' = ')[1]} if line.startswith('^SAMPLE') else None
            elif row is not None and line.startswith('!Sample_') and ' = ' in line:
                key, value = line.rstrip().split(' = ', 1)
                key = key.removeprefix('!Sample_')
                if key == 'characteristics_ch1':
                    key, value = value.split(':', 1)
                    key, value = key.lower().strip(), value.strip()
                row[key] = row[key] + ' | ' + value if key in row else value
    if row is not None:
        records.append(row)
    result = pd.DataFrame(records)
    if result.sample_id.duplicated().any():
        raise ValueError('Duplicate GEO sample identifiers')
    return result


def archive_inventory(path):
    with tarfile.open(path) as archive:
        return pd.DataFrame([{'file': m.name, 'bytes': m.size,
                              'sample_id': m.name.split('_')[0]} for m in archive if m.isfile()])


def rrbs_counts(archive_path, samples, cache, min_coverage=10):
    """Read each sample once; retain a common autosomal universe per tissue.

    Cytosine positions are kept separate as supplied; no strand collapse is inferred.
    A source-hashed cache permits report/debug reruns without decompression.
    """
    cache = Path(cache)
    fingerprint = {'archive_sha256': sha256(archive_path), 'minimum_coverage': min_coverage,
                   'samples': samples.sample_id.tolist(), 'loader_sha256': sha256(__file__)}
    sidecar = cache.with_suffix('.json')
    if cache.exists() and sidecar.exists() and json.loads(sidecar.read_text())['fingerprint'] == fingerprint:
        with np.load(cache, allow_pickle=False) as data:
            return data['methylated'], data['coverage'], data['positions'], json.loads(sidecar.read_text())['qc']
    arrays, qc = [], []
    with tarfile.open(archive_path) as archive:
        members = {m.name: m for m in archive.getmembers()}
        for sample in samples.itertuples():
            matches = [m for name, m in members.items() if name.startswith(sample.sample_id+'_') and name.endswith('.cov.gz')]
            if len(matches) != 1:
                raise ValueError(f'Expected one count file for {sample.sample_id}')
            with gzip.GzipFile(fileobj=archive.extractfile(matches[0])) as f:
                frame = pd.read_csv(f, sep='\t', names=['chrom','start','end','percent','m','u'], dtype={'chrom':str})
            numeric = frame[['start','end','percent','m','u']].to_numpy(float)
            if not np.isfinite(numeric).all() or (numeric[:,[0,1,3,4]] % 1 != 0).any():
                raise ValueError('Nonfinite or noninteger coordinates/counts')
            if (frame.start < 1).any() or (frame.start != frame.end).any() or (frame[['m','u']] < 0).any().any():
                raise ValueError('Invalid Bismark coordinates/counts')
            frame['n'] = frame.m + frame.u
            if (frame.n <= 0).any() or not np.allclose(frame.percent, 100*frame.m/frame.n, atol=1e-6):
                raise ValueError('Reported percentage inconsistent with counts')
            keys = frame.chrom + ':' + frame.start.astype(str)
            if keys.duplicated().any():
                raise ValueError('Duplicate cytosine coordinate')
            auto = frame.chrom.isin([str(i) for i in range(1,20)])
            keep = auto & (frame.n >= min_coverage)
            qc.append({'sample_id':sample.sample_id, 'input_sites':len(frame), 'non_autosomal':int((~auto).sum()),
                       'below_coverage_autosomal':int((auto & ~keep).sum()), 'retained_sites':int(keep.sum())})
            arrays.append(pd.DataFrame({'m':frame.loc[keep,'m'].to_numpy(), 'n':frame.loc[keep,'n'].to_numpy()}, index=keys[keep]))
            print(f'{sample.sample_id}: {keep.sum():,} adequately covered autosomal sites', flush=True)
    common = arrays[0].index
    for frame in arrays[1:]:
        common = common.intersection(frame.index, sort=False)
    common = common.sort_values()
    if not len(common):
        raise ValueError('No common adequately covered sites')
    m = np.stack([f.loc[common,'m'].to_numpy() for f in arrays])
    n = np.stack([f.loc[common,'n'].to_numpy() for f in arrays])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, methylated=m, coverage=n, positions=common.to_numpy(dtype=str))
    sidecar.write_text(json.dumps({'fingerprint':fingerprint, 'qc':qc}, indent=2))
    return m, n, common.to_numpy(dtype=str), qc
