"""GSE131989 adapter and the CD14 standalone design rules, on a tiny synthetic series (no real data)."""
import gzip
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _fixture(tmp_path, titles=('control CD14 1', 'control CD14 2', 'RA CD14 1', 'control CD14 3', 'RA CD14 2 (excluded)')):
    gsm = [f'GSM{i}' for i in range(1, 6)]
    q = lambda xs: '\t'.join(f'"{x}"' for x in xs)
    chars = {'sample_type': ['CD14', 'CD14', 'CD14', 'CD14', 'CD14'], 'subjecttype': ['2', '2', '1', '2', '1'],
             'ageatblooddraw': ['25', '30', '40', '60', '50'], 'smokerever': ['0', '1', '0', '1', '0'],
             'sample_plate': ['P1', 'P1', 'P2', 'P2', 'P2'], 'sentrix_id': ['100', '100', '200', '200', '300'],
             'sentrix_position': ['R01C01', 'R02C01', 'R01C01', 'R02C01', 'R01C01']}
    series = tmp_path / 'series.txt.gz'
    with gzip.open(series, 'wt') as f:
        f.write(f'!Sample_title\t{q(titles)}\n!Sample_geo_accession\t{q(gsm)}\n')
        for key, values in chars.items():
            f.write('!Sample_characteristics_ch1\t' + q(f'{key}: {v}' for v in values) + '\n')
        f.write('!series_matrix_table_begin\n!series_matrix_table_end\n')
    matrix = tmp_path / 'cd14.txt.gz'                       # fifth GEO sample absent, columns in a different order
    with gzip.open(matrix, 'wt') as f:
        f.write('ID 200_R02C01 100_R01C01 100_R02C01 200_R01C01\n')
        f.write('cg1 0.1 0.2 0.3 0.4\ncg2 0.5 0.6 0.7 0.8\ncg3 0.9 NA 0.9 0.9\ncg4 0.2 0.2 0.2 0.2\n')
    annotation = tmp_path / 'manifest.csv'
    annotation.write_text('IlmnID,CHR,MAPINFO,Genome_Build\ncg1,1,100,37\ncg2,1,2000,37\ncg3,1,3000,37\ncg4,2,10,37\n')
    bed = tmp_path / 'e029.bed.gz'
    with gzip.open(bed, 'wt') as f:
        f.write('chr1\t0\t1000\t1_TssA\nchr1\t1000\t5000\t15_Quies\nchr2\t0\t500\t7_Enh\n')
    return {'input': {'matrix': str(matrix), 'metadata': str(series), 'annotation': str(annotation), 'intervals': str(bed),
                      'sample_type': 'CD14', 'scale': 'beta', 'assembly': 'hg19', 'interval_assembly': 'hg19'},
            'regions': {'Active_TSS': [1, 2], 'Het_Quies': [9, 15]}}


def test_adapter_matches_columns_labels_disease_and_reports_absent_samples(tmp_path):
    adapter = _module('gse131989_adapter', 'config/datasets/gse131989/adapter.py')
    d = adapter.load(_fixture(tmp_path))
    assert list(d.samples.index) == ['200_R02C01', '100_R01C01', '100_R02C01', '200_R01C01']
    assert list(d.samples.gsm) == ['GSM4', 'GSM1', 'GSM2', 'GSM3']
    assert list(d.samples.disease) == ['control', 'control', 'control', 'RA']
    assert list(d.samples.time) == [60, 25, 30, 40] and list(d.samples.replicate_id) == list(d.samples.gsm)
    assert list(d.features.index) == ['cg1', 'cg2', 'cg4']           # cg3 has a missing value
    assert list(d.features.region) == ['Active_TSS', 'Het_Quies', 'Other']
    assert d.beta[0].tolist() == [0.1, 0.5, 0.2]
    assert d.provenance['quality_control']['geo_samples_not_in_matrix'] == [{'gsm': 'GSM5', 'title': 'RA CD14 2 (excluded)'}]


def test_adapter_stops_when_codes_and_titles_disagree(tmp_path):
    adapter = _module('gse131989_adapter', 'config/datasets/gse131989/adapter.py')
    config = _fixture(tmp_path, titles=('RA CD14 1', 'control CD14 2', 'RA CD14 3', 'control CD14 3', 'RA CD14 4'))
    with pytest.raises(ValueError, match='disagree'):
        adapter.load(config)


def test_design_reference_is_young_controls_and_models_differ_in_evaluated_disease(tmp_path):
    if not (ROOT / 'experiments/gse131989_cd14_standalone/run_itoa.py').is_file():
        pytest.skip('Standalone exploratory script experiments/gse131989_cd14_standalone/run_itoa.py excluded from manuscript baseline')
    adapter = _module('gse131989_adapter', 'config/datasets/gse131989/adapter.py')
    run = _module('gse131989_run', 'experiments/gse131989_cd14_standalone/run_itoa.py')
    d = adapter.load(_fixture(tmp_path))
    settings = {'reference': {'disease': 'control', 'max_age_exclusive': 45}, 'cohort_width': 10,
                'models': {'primary': {'evaluate': ['control']}, 'all': {'evaluate': ['control', 'RA']}}}
    reference_ids, models = run.build_design(d, settings)
    assert reference_ids == ['100_R01C01', '100_R02C01']               # controls aged 25 and 30; RA aged 40 excluded
    assert models['primary'].tolist() == [True, True, True, False]
    assert models['all'].tolist() == [True, True, True, True]
    assert list(d.samples.age_group) == [60, 20, 30, 40]
