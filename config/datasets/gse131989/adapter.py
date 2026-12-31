"""GSE131989 processed-beta adapter (one sorted subset per call); parsing and validation only, no metrics.

The series holds four sorted leukocyte subsets from women with rheumatoid arthritis and controls, each normalised
separately by the submitters (Lehne et al. 2015 pipeline; non-autosomal and polymorphic probes already removed;
missing values imputed). One processed file per subset, space-separated, columns named by Sentrix ID.

Record facts used here (GEO series matrix):
- matrix columns are matched to GEO samples by ``sentrix_id`` + ``_`` + ``sentrix_position``;
- ``subjecttype`` 1 and 2 are read as rheumatoid arthritis and control only when every sample title agrees
  ("RA ..." for 1, "control ..." for 2); otherwise loading stops;
- no participant identifier is on record, so each GEO sample within one subset is treated as one woman
  (``replicate_id`` = GSM). This holds within a subset only; do not pool subsets as independent donors.
"""
import csv
import gzip
import numpy as np
import pandas as pd
from itoa import Dataset
from itoa.io.annotations import illumina, map_intervals

SUBSETS = {'CD14', 'CD19', 'CD4Mem', 'CD4Nv'}
TITLE_PREFIX = {'1': ('RA', 'RA'), '2': ('control', 'control')}          # code -> (title prefix, label)


def read_series_metadata(path):
    """GEO series-matrix sample table: one row per GSM with every characteristics field."""
    rows, characteristics = {}, []
    with gzip.open(path, 'rt') as handle:
        for line in handle:
            fields = next(csv.reader([line], delimiter='\t'))
            if not fields: continue
            if fields[0] == '!series_matrix_table_begin': break
            if fields[0] == '!Sample_characteristics_ch1': characteristics.append(fields[1:])
            elif fields[0] in ('!Sample_geo_accession', '!Sample_title'): rows[fields[0]] = fields[1:]
        else:
            raise ValueError('Missing GEO matrix boundary')
    ids = rows['!Sample_geo_accession']
    if len(set(ids)) != len(ids) or any(len(v) != len(ids) for v in [rows['!Sample_title'], *characteristics]):
        raise ValueError('GEO metadata dimensions or accessions invalid')
    records = []
    for i, gsm in enumerate(ids):
        record = {'gsm': gsm, 'title': rows['!Sample_title'][i]}
        for values in characteristics:
            key, value = values[i].split(':', 1); record[key.strip()] = value.strip()
        records.append(record)
    return pd.DataFrame(records)


def load(config):
    source = config['input']
    subset = source['sample_type']
    if subset not in SUBSETS: raise ValueError(f'Unknown GSE131989 subset {subset!r}; expected one of {sorted(SUBSETS)}')
    if source.get('scale') != 'beta': raise ValueError('GSE131989 processed files hold beta values; set scale: beta')
    if source.get('assembly') != 'hg19' or source.get('interval_assembly') != 'hg19':
        raise ValueError('GPL13534 annotation and Roadmap E029 intervals are hg19')

    meta = read_series_metadata(source['metadata'])
    meta = meta[meta.sample_type.eq(subset)].copy()
    codes = meta.subjecttype.astype(str)
    if not codes.isin(list(TITLE_PREFIX)).all(): raise ValueError(f'Unexpected subjecttype codes: {sorted(set(codes))}')
    agree = [title.startswith(TITLE_PREFIX[c][0] + ' ') for title, c in zip(meta.title, codes)]
    if not all(agree): raise ValueError('subjecttype codes disagree with sample titles; disease labels are not settled')
    meta['disease'] = codes.map({k: v[1] for k, v in TITLE_PREFIX.items()})
    meta['array_id'] = meta.sentrix_id + '_' + meta.sentrix_position
    if meta.array_id.duplicated().any(): raise ValueError('Duplicate Sentrix IDs within the subset')

    with gzip.open(source['matrix'], 'rt') as handle:
        header = handle.readline().split()
    if header[0] != 'ID' or len(set(header)) != len(header): raise ValueError('Unexpected processed-file header')
    columns = header[1:]
    unmatched_columns = sorted(set(columns) - set(meta.array_id))
    if unmatched_columns: raise ValueError(f'Matrix columns with no GEO sample: {unmatched_columns}')
    absent = meta[~meta.array_id.isin(columns)]                         # in GEO but not in the processed file
    samples = meta.set_index('array_id').loc[columns].copy()
    samples.index.name = 'sample_id'
    samples['time'] = pd.to_numeric(samples.ageatblooddraw, errors='raise')
    samples['smokerever'] = pd.to_numeric(samples.smokerever, errors='raise')
    samples['plate'] = samples.sample_plate
    samples['replicate_id'] = samples.gsm

    annotation = illumina(source['annotation'])
    bed = pd.read_csv(source['intervals'], sep='\t', header=None, usecols=[0, 1, 2, 3], names=['chrom', 'start', 'end', 'state'])
    bed.chrom = bed.chrom.str.replace('chr', '', regex=False)
    annotation['state'] = map_intervals(annotation, bed, position_base=1, probe_assembly='hg19', interval_assembly='hg19')
    state_map = {str(s): region for region, states in config['regions'].items() for s in states}
    annotation['region'] = annotation.state.str.split('_').str[0].map(state_map).fillna('Other')
    annotation = annotation[annotation.state.notna()]

    blocks, features, excluded, total, seen = [], [], [], 0, set()
    for frame in pd.read_csv(source['matrix'], sep=' ', header=0, dtype={c: np.float64 for c in columns}, chunksize=20000):
        if list(frame.columns) != header: raise ValueError('Processed-file columns changed between chunks')
        names = frame['ID'].astype(str).to_numpy(); total += len(names)
        if len(set(names)) != len(names) or seen.intersection(names): raise ValueError('Duplicate CpG identifiers')
        seen.update(names)
        x = frame[columns].to_numpy(np.float64)
        if np.any(np.isfinite(x) & ((x < 0) | (x > 1))): raise ValueError('Values outside [0, 1]: not beta scale')
        keep = np.isfinite(x).all(1) & (annotation.index.get_indexer(names) >= 0)
        features.extend(names[keep]); excluded.extend(names[~keep]); blocks.append(x[keep])
    if not features: raise ValueError('No complete, annotated CpGs')
    feature_table = annotation.loc[features].copy(); feature_table.index.name = 'cpg_id'
    empty = set(config['regions']) - set(feature_table.region)
    if empty: raise ValueError(f'Empty configured genomic compartments: {sorted(empty)}')
    qc = dict(sample_type=subset, matrix_probes=total, retained_probes=len(features), excluded_probes=len(excluded),
              excluded_probe_ids=excluded, n_samples=len(samples),
              geo_samples_not_in_matrix=absent[['gsm', 'title']].to_dict('records'),
              missingness='complete-case; submitters imputed missing values (impute.knn) before release',
              disease_coding='subjecttype 1 = RA, 2 = control; confirmed against every sample title',
              replicate_definition='GSM within one subset; no participant id on record')
    return Dataset(np.concatenate(blocks).T, samples, feature_table, assembly='hg19',
                   provenance={'config': config, 'quality_control': qc,
                               'biological_context': 'Sorted cells from a case-control series; between-donor dispersion '
                                                     'is not cell-to-cell variability; cross-sectional age slopes are '
                                                     'not transition rates.'})
