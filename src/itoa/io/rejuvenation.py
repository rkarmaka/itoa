"""Read author-supplied GSE165179 metadata and alternating beta/detection columns."""
import csv
import gzip
import re
import pandas as pd

CONDITIONS = {
    'Failed to transiently reprogram fibroblast': ('recovered', 'failed'),
    'Negative control fibroblast': ('recovered', 'mock'),
    'Transiently reprogrammed fibroblast': ('recovered', 'successful'),
    'Fibroblast': ('baseline', 'untreated'),
    'Failing to transiently reprogram intermediate': ('intermediate', 'failed'),
    'Negative control intermediate': ('intermediate', 'mock'),
    'Transient reprogramming intermediate': ('intermediate', 'successful'),
    'iPSC': ('pluripotent', 'iPSC'),
}


def manifest(path):
    rows = {}
    with gzip.open(path, 'rt') as f:
        for row in csv.reader(f, delimiter='\t'):
            if row and row[0].startswith('!Sample_'):
                rows.setdefault(row[0], []).append(row[1:])
    ids = rows['!Sample_geo_accession'][0]
    if any(len(r) != len(ids) for v in rows.values() for r in v):
        raise ValueError('GEO metadata lengths differ')
    records = []
    for i, gsm in enumerate(ids):
        title = rows['!Sample_title'][0][i]
        chars = dict(r[i].split(': ', 1) for r in rows['!Sample_characteristics_ch1'])
        condition = chars['cell type']
        stage, status = CONDITIONS[condition]
        donor = re.match(r'^(O[123])(?:_| )', title)
        # O1/O2/O3 are author donor labels, not inferred from age. iPSCs unassigned.
        donor_id = donor[1] if donor else None
        exp = re.search(r'_exp([12])$', title)
        experiment = exp[1] if exp else 'baseline' if stage == 'baseline' else 'unknown'
        chip = re.search(r'_(\d+)_(R\d+C\d+)_Grn', rows['!Sample_supplementary_file'][0][i])
        records.append(dict(sample_id=title, GSM=gsm, donor_id=donor_id,
                            donor_age=int(chars['donor age (years)']),
                            duration_days=int(chars['length of reprogramming phase (days)']),
                            condition=condition, stage=stage, status=status, experiment=experiment,
                            recovery_weeks=({'1':4,'2':5}.get(experiment) if stage=='recovered' else None),
                            replicate_type='repeated culture experiment within donor' if exp else 'single array',
                            technical_replicate='none identified in GEO',
                            chip_id=chip[1] if chip else None, chip_position=chip[2] if chip else None,
                            metadata_source='GSE165179 GEO title/characteristics; Gill 2022 methods',
                            donor_verification='author O-label; age cross-checked with GEO; paper reports three donors' if donor else 'unresolved; excluded from donor comparisons',
                            primary_analysis=stage!='pluripotent'))
    m = pd.DataFrame(records)
    if m.GSM.duplicated().any() or m.sample_id.duplicated().any():
        raise ValueError('Duplicate sample identifiers')
    expected = {'O1':53, 'O2':53, 'O3':38}
    for d, age in expected.items():
        if set(m.loc[m.donor_id.eq(d), 'donor_age']) != {age}:
            raise ValueError('Author donor label and GEO age disagree')
    return m


def matrix_chunks(path, samples, chunksize=12000):
    with gzip.open(path, 'rt') as f:
        header = next(csv.reader(f))
    if len(header) != 1+2*len(samples) or header[1::2] != list(samples):
        raise ValueError('Matrix sample titles/order differ from verified GEO manifest')
    if any(v.strip() != 'Detection Pval' for v in header[2::2]):
        raise ValueError('Expected paired detection P-value columns')
    for frame in pd.read_csv(path, chunksize=chunksize, index_col=0):
        yield frame.index.astype(str), frame.iloc[:,::2].to_numpy(dtype='float64'), frame.iloc[:,1::2].to_numpy(dtype='float64')
