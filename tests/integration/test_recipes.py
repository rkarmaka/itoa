"""Unit tests for the declarative Dataset Recipe schema, validation, and streaming loader."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import yaml

from itoa import Dataset
from itoa.paths import load_paths
from itoa.provenance import sha256_file
from itoa.recipes import RecipeError, load_from_recipe, validate_recipe


def _build_synthetic_repo(tmp_path: Path):
    """Build a minimal self-contained repo with manifest, reference catalog, and synthetic GEO dataset."""
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "itoa"\n')
    data = tmp_path / 'data'
    ds_dir = data / 'SYN1'
    ann_dir = data / 'annotations'
    ds_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    (tmp_path / 'config' / 'manifests').mkdir(parents=True)
    (tmp_path / 'config' / 'references').mkdir(parents=True)
    (tmp_path / 'config' / 'recipes').mkdir(parents=True)

    # Probe manifest (Zhou 0-based hg19) + mask + ChromHMM BED
    man = ann_dir / 'epic.hg19.tsv.gz'
    with gzip.open(man, 'wt') as f:
        f.write('Probe_ID\tCpG_chrm\tCpG_beg\tCpG_end\ttype\n')
        f.write('cg00000001\tchr1\t10\t12\tII\n')
        f.write('cg00000002\tchr1\t110\t112\tII\n')
        f.write('cg00000003\tchr1\t210\t212\tI\n')
        f.write('cg00000004\tchrX\t10\t12\tII\n')
    mask = ann_dir / 'epic.mask.tsv.gz'
    with gzip.open(mask, 'wt') as f:
        f.write('Probe_ID\tmaskUniq\tM_general\n')
        f.write('cg00000002\tM_SNPcommon_1pt\tTRUE\n')
    bed = ann_dir / 'E073.bed.gz'
    with gzip.open(bed, 'wt') as f:
        f.write('chr1\t0\t100\t1_TssA\n')
        f.write('chr1\t100\t200\t13_ReprPC\n')
        f.write('chr1\t200\t300\t15_Quies\n')

    # Reference Asset catalog
    catalog = {
        'schema': 'itoa-reference-assets/1',
        'compartment_presets': {
            'roadmap_15state_standard': {
                'regions': {'Active_TSS': [1, 2], 'PRC2_Strong': [13], 'Het_Quies': [9, 15]}
            }
        },
        'assets': {
            'syn_epic_hg19': {
                'kind': 'probe_manifest', 'format': 'zhou_manifest_tsv', 'genome_build': 'hg19',
                'position_base': 0, 'root': 'data', 'path': 'annotations/epic.hg19.tsv.gz',
                'description': 'syn manifest', 'bytes': man.stat().st_size,
                'sha256': sha256_file(man), 'checksum_source': 'test',
            },
            'syn_mask': {
                'kind': 'probe_mask', 'format': 'zhou_mask_tsv', 'genome_build': 'hg38',
                'root': 'data', 'path': 'annotations/epic.mask.tsv.gz',
                'description': 'syn mask', 'bytes': mask.stat().st_size,
                'sha256': sha256_file(mask), 'checksum_source': 'test',
            },
            'syn_e073_hg19': {
                'kind': 'chromatin_segmentation', 'format': 'chromhmm_bed15', 'genome_build': 'hg19',
                'root': 'data', 'path': 'annotations/E073.bed.gz',
                'description': 'syn bed', 'bytes': bed.stat().st_size,
                'sha256': sha256_file(bed), 'checksum_source': 'test',
            },
            'syn_e073_hg38': {
                'kind': 'chromatin_segmentation', 'format': 'chromhmm_bed15', 'genome_build': 'hg38',
                'root': 'data', 'path': 'annotations/E073.bed.gz',
                'description': 'wrong build bed', 'bytes': bed.stat().st_size,
                'sha256': sha256_file(bed), 'checksum_source': 'test',
            },
        },
    }
    (tmp_path / 'config' / 'references' / 'assets.yaml').write_text(yaml.safe_dump(catalog))

    # GEO series matrix: 6 samples (D1 clean, D2 clean duplicate x2, D3 missing age, D4 age contradiction x2, D5 bulk)
    sm = ds_dir / 'SYN1_series_matrix.txt.gz'
    with gzip.open(sm, 'wt') as f:
        f.write('!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\t"GSM5"\t"GSM6"\t"GSM7"\n')
        f.write('!Sample_title\t"D1 N"\t"D2 N a"\t"D2 N b"\t"D3 N"\t"D4 N a"\t"D4 N b"\t"D5 Total"\n')
        f.write('!Sample_source_name_ch1\t"NeuNPos"\t"NeuNPos"\t"NeuNPos"\t"NeuNPos"\t"NeuNPos"\t"NeuNPos"\t"Total"\n')
        f.write('!Sample_platform_id\t"GPL21145"\t"GPL21145"\t"GPL21145"\t"GPL21145"\t"GPL21145"\t"GPL21145"\t"GPL21145"\n')
        f.write('!Sample_characteristics_ch1\t"cell type: NeuNPos"\t"cell type: NeuNPos"\t"cell type: NeuNPos"\t"cell type: NeuNPos"\t"cell type: NeuNPos"\t"cell type: NeuNPos"\t"cell type: Total"\n')
        f.write('!Sample_characteristics_ch1\t"individual id: D1"\t"individual id: D2"\t"individual id: D2"\t"individual id: D3"\t"individual id: D4"\t"individual id: D4"\t"individual id: D5"\n')
        f.write('!Sample_characteristics_ch1\t"age: 30"\t"age: 40"\t"age: 40"\t"age: NA"\t"age: 44"\t"age: 47"\t"age: 50"\n')
        f.write('!Sample_characteristics_ch1\t"Sex: F"\t"Sex: M"\t"Sex: M"\t"Sex: M"\t"Sex: F"\t"Sex: F"\t"Sex: F"\n')
        f.write('!Sample_characteristics_ch1\t"basename: A1"\t"basename: A2"\t"basename: A3"\t"basename: A4"\t"basename: A5"\t"basename: A6"\t"basename: A7"\n')
        f.write('!series_matrix_table_begin\n!series_matrix_table_end\n')

    # Matrix CSV with empty quoted probe header "" and intentionally shuffled column order vs GEO
    mat = ds_dir / 'SYN1_betas.csv.gz'
    with gzip.open(mat, 'wt') as f:
        f.write('"","A7","A3","A1","A2","A4","A5","A6"\n')
        f.write('"cg00000001",0.1,0.30,0.20,0.10,0.5,0.4,0.4\n')   # D2 mean = (0.30+0.10)/2 = 0.20
        f.write('"cg00000002",0.8,0.80,0.70,0.60,0.5,0.6,0.6\n')   # D2 mean = (0.80+0.60)/2 = 0.70
        f.write('"cg00000003",0.5,0.50,0.40,0.50,0.5,0.5,0.5\n')   # D2 mean = 0.50
        f.write('"cg00000004",0.2,0.20,0.20,0.20,0.2,0.2,0.2\n')   # chrX excluded

    manifest = {
        'schema': 'itoa-dataset-manifest/1', 'id': 'SYN1', 'title': 'Synthetic',
        'accessions': [], 'organism': {'name': 'Homo sapiens', 'taxon_id': 9606},
        'biosample': {'tissue': 'cortex', 'cell_type': 'NeuNPos'},
        'modality': {'type': 'dna_methylation', 'assay': 'EPIC', 'platform': 'GPL21145',
                     'measurement': {'feature': 'CpG', 'values': 'beta', 'comparability': 'test'}},
        'design': {'type': 'cross-sectional', 'n_samples': 7, 'n_donors': 5},
        'source': {'provider': 'test'}, 'access': {'class': 'public'},
        'local': {'default_dir': 'SYN1'}, 'reference': {'genome_build': 'hg19', 'annotations': []},
        'files': [
            {'id': 'series_matrix', 'role': 'metadata', 'root': 'dataset', 'path': 'SYN1_series_matrix.txt.gz',
             'kind': 'file', 'bytes': sm.stat().st_size, 'sha256': sha256_file(sm), 'checksum_source': 'test'},
            {'id': 'betas', 'role': 'processed', 'root': 'dataset', 'path': 'SYN1_betas.csv.gz',
             'kind': 'file', 'bytes': mat.stat().st_size, 'sha256': sha256_file(mat), 'checksum_source': 'test'},
        ],
        'samples': {'metadata_file': 'series_matrix', 'key': 'basename'},
        'processing': {'steps': []}, 'studies': [], 'unknowns': [], 'provenance': [],
    }
    (tmp_path / 'config' / 'manifests' / 'SYN1.yaml').write_text(yaml.safe_dump(manifest))
    return load_paths(repo_root=tmp_path, data_root=data)


def _base_recipe() -> dict:
    return {
        'schema': 'itoa-dataset-recipe/1',
        'dataset': 'SYN1',
        'review': {'status': 'verified', 'reviewed_by': 'tester', 'reviewed_at': '2026-12-15', 'notes': 'ok'},
        'unresolved': [],
        'metadata': {
            'source': 'series_matrix',
            'format': 'geo_series_matrix',
            'sample_key': {'column': 'basename'},
            'time': {'column': 'age', 'type': 'numeric', 'drop_missing_time': True},
            'replicate': {
                'column': 'individual id',
                'duplicate_policy': 'aggregate_mean',
                'consistency_columns': ['time', 'Sex'],
                'exclude_ids': [{'id': 'D4', 'reason': 'conflicting ages 44 vs 47'}],
            },
        },
        'matrix': {
            'file': 'betas', 'delimiter': ',', 'quotechar': '"', 'probe_column': 0,
            'scale': 'beta', 'storage_dtype': 'float64', 'missingness': 'complete_case',
            'autosomal_cg_only': True,
        },
        'annotations': {
            'probe_manifest': 'syn_epic_hg19',
            'probe_mask': 'syn_mask',
            'compartment_preset': 'roadmap_15state_standard',
        },
        'populations': {
            'NeuNPos': {
                'filter': {'column': 'cell type', 'equals': 'NeuNPos'},
                'chromatin': 'syn_e073_hg19',
                'chromatin_match': 'tissue_proxy',
            }
        },
        'excluded_populations': {
            'Total': {'filter': {'column': 'cell type', 'equals': 'Total'}, 'reason': 'bulk'}
        },
    }


def test_verified_recipe_loads_aggregates_and_attaches_masks(tmp_path):
    paths = _build_synthetic_repo(tmp_path)
    rpath = tmp_path / 'config' / 'recipes' / 'SYN1.yaml'
    rpath.write_text(yaml.safe_dump(_base_recipe()))

    ds = Dataset.from_recipe('SYN1', 'NeuNPos', paths=paths)
    assert ds.beta.dtype == np.float64
    assert ds.beta.shape == (2, 3)  # D2 (aggregated) and D1; 3 autosomal cg probes
    assert list(ds.samples['replicate_id']) == ['D2', 'D1']  # matrix order: A3/A2 before A1? Wait: A3 is col 1, A1 col 2
    d2_row = ds.beta[list(ds.samples['replicate_id']).index('D2')]
    d1_row = ds.beta[list(ds.samples['replicate_id']).index('D1')]
    assert np.allclose(d2_row, [0.20, 0.70, 0.50])
    assert np.allclose(d1_row, [0.20, 0.70, 0.40])
    # Non-destructive mask columns attached
    assert bool(ds.features.loc['cg00000001', 'mask_general']) is False
    assert bool(ds.features.loc['cg00000002', 'mask_general']) is True
    assert bool(ds.features.loc['cg00000002', 'mask_snp_common']) is True
    assert list(ds.features['region']) == ['Active_TSS', 'PRC2_Strong', 'Het_Quies']
    qc = ds.provenance['quality_control']
    assert len(qc['excluded_replicates']) == 2  # D4's two rows
    assert len(qc['dropped_missing_time']) == 1  # D3
    assert len(qc['aggregated_replicates']) == 1
    assert qc['aggregated_replicates'][0]['replicate_id'] == 'D2'


def test_draft_recipe_refused_unless_allow_draft(tmp_path):
    paths = _build_synthetic_repo(tmp_path)
    rec = _base_recipe()
    rec['review'] = {'status': 'draft'}
    rec['unresolved'] = [{'field': 'populations.NeuNPos.chromatin', 'reason': 'needs confirmation'}]
    (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').write_text(yaml.safe_dump(rec))

    with pytest.raises(RecipeError, match='status=\'draft\''):
        load_from_recipe('SYN1', 'NeuNPos', paths=paths)
    ds = load_from_recipe('SYN1', 'NeuNPos', paths=paths, allow_draft=True)
    assert ds.beta.shape == (2, 3)


def test_contradiction_missing_time_and_build_mismatch_hard_fail(tmp_path):
    paths = _build_synthetic_repo(tmp_path)
    # 1. Remove D4 exclusion -> must hard-fail on age 44 vs 47 contradiction
    rec = _base_recipe()
    rec['metadata']['replicate']['exclude_ids'] = []
    (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').write_text(yaml.safe_dump(rec))
    with pytest.raises(RecipeError, match='contradiction'):
        load_from_recipe('SYN1', 'NeuNPos', paths=paths)

    # 2. Disable drop_missing_time -> must hard-fail on D3 age=NA
    rec = _base_recipe()
    rec['metadata']['time']['drop_missing_time'] = False
    (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').write_text(yaml.safe_dump(rec))
    with pytest.raises(RecipeError, match='missing time'):
        load_from_recipe('SYN1', 'NeuNPos', paths=paths)

    # 3. duplicate_policy=error with D2 -> must hard-fail
    rec = _base_recipe()
    rec['metadata']['replicate']['duplicate_policy'] = 'error'
    (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').write_text(yaml.safe_dump(rec))
    with pytest.raises(RecipeError, match='duplicate replicate_id'):
        load_from_recipe('SYN1', 'NeuNPos', paths=paths)

    # 4. Genome build mismatch between hg19 probe manifest and hg38 chromatin BED -> fails validation
    rec = _base_recipe()
    rec['populations']['NeuNPos']['chromatin'] = 'syn_e073_hg38'
    (tmp_path / 'config' / 'recipes' / 'SYN1.yaml').write_text(yaml.safe_dump(rec))
    with pytest.raises(RecipeError, match='genome build mismatch'):
        load_from_recipe('SYN1', 'NeuNPos', paths=paths)


def test_genomestudio_repeated_detection_pval_columns(tmp_path):
    """Unused repeated GenomeStudio 'Detection Pval' columns load cleanly; duplicate matched sample columns fail."""
    import gzip as _gzip
    import pandas as pd
    from itoa.recipes import _match_matrix_columns, _stream_tabular_matrix

    mat_p = tmp_path / 'gs.tsv.gz'
    with _gzip.open(mat_p, 'wt') as f:
        f.write('ID_REF\tEA01\tDetection Pval\tEA02\tDetection Pval\n')
        f.write('cg00000001\t0.25\t0.0\t0.75\t0.0\n')
        f.write('cg00000002\t0.60\t0.0\t0.40\t0.0\n')

    meta = pd.DataFrame({'__sample_key__': ['EA01', 'EA02'], 'gsm': ['G1', 'G2'], 'title': ['EA01', 'EA02']})
    header = ['ID_REF', 'EA01', 'Detection Pval', 'EA02', 'Detection Pval']
    m = _match_matrix_columns(header, meta, probe_col_spec='ID_REF', detection_suffix='Detection Pval')
    assert m['matched_cols'] == ['EA01', 'EA02']
    assert m['unmatched_cols'] == []
    assert m['ignored_duplicate_columns'] == ['Detection Pval']

    beta, pids, _ = _stream_tabular_matrix(
        mat_p, header, m['probe_idx'], m['matched_cols'],
        delimiter='\t', scale='beta', storage_dtype='float64',
    )
    assert pids == ['cg00000001', 'cg00000002']
    assert np.allclose(beta, [[0.25, 0.60], [0.75, 0.40]])

    # Duplicate matched sample column must still hard-fail
    bad_header = ['ID_REF', 'EA01', 'EA01', 'EA02']
    with pytest.raises(RecipeError, match='Duplicate matched sample column'):
        _match_matrix_columns(bad_header, meta, probe_col_spec='ID_REF')


def test_apply_filter_all_and_numeric_bounds():
    import pandas as pd
    from itoa.recipes import _apply_filter

    df = pd.DataFrame({
        'time': ['13', '18', '45', '70', 'NA'],
        'source': ['a', 'a', 'b', 'a', 'a'],
    })
    m_adult = _apply_filter(df, {'column': 'time', 'ge': 18})
    assert m_adult.tolist() == [False, True, True, True, False]

    m_conj = _apply_filter(df, {'all': [
        {'column': 'time', 'ge': 18, 'lt': 60},
        {'column': 'source', 'equals': 'a'},
    ]})
    assert m_conj.tolist() == [False, True, False, False, False]


def test_validate_recipe_multisource_and_pop_probe_override():
    from itoa.recipes import validate_recipe

    manifest = {
        'id': 'GSE_MULTI',
        'files': [
            {'id': 'sm_450k', 'role': 'metadata', 'path': 'a.txt.gz'},
            {'id': 'sm_epic', 'role': 'metadata', 'path': 'b.txt.gz'},
            {'id': 'comb', 'role': 'processed', 'path': 'c.txt.gz'},
        ],
    }
    catalog = {
        'assets': {
            'pm_450k': {'kind': 'probe_manifest', 'genome_build': 'hg19'},
            'pm_epic': {'kind': 'probe_manifest', 'genome_build': 'hg19'},
            'mk_450k': {'kind': 'probe_mask', 'genome_build': 'hg38'},
            'mk_epic': {'kind': 'probe_mask', 'genome_build': 'hg38'},
            'ch_hg19': {'kind': 'chromatin_segmentation', 'genome_build': 'hg19'},
            'ch_hg38': {'kind': 'chromatin_segmentation', 'genome_build': 'hg38'},
        },
        'compartment_presets': {'std': {'Active': ['1_TssA']}},
    }
    rec = {
        'schema': 'itoa-dataset-recipe/1',
        'dataset': 'GSE_MULTI',
        'review': {'status': 'verified', 'reviewed_by': 't', 'reviewed_at': '2026-12-16', 'notes': 'ok'},
        'unresolved': [],
        'metadata': {
            'source': ['sm_450k', 'sm_epic'],
            'format': 'geo_series_matrix',
            'sample_key': {'column': 'gsm'},
            'time': {'column': 'age', 'type': 'numeric'},
            'replicate': {'column': 'gsm', 'duplicate_policy': 'error'},
        },
        'matrix': {
            'file': 'comb',
            'scale': 'beta',
            'allow_unmatched_matrix_columns': True,
            'unmatched_matrix_columns_reason': 'documented extra columns',
        },
        'annotations': {
            'probe_manifest': 'pm_450k',
            'probe_mask': 'mk_450k',
            'compartment_preset': 'std',
        },
        'populations': {
            'P450': {'chromatin': 'ch_hg19'},
            'PEPIC': {'chromatin': 'ch_hg19', 'probe_manifest': 'pm_epic', 'probe_mask': 'mk_epic'},
        },
    }
    assert validate_recipe(rec, manifest=manifest, catalog=catalog) == []

    # Missing reason when allow_unmatched_matrix_columns is true must fail
    bad = {**rec, 'matrix': {'file': 'comb', 'scale': 'beta', 'allow_unmatched_matrix_columns': True}}
    errs = validate_recipe(bad, manifest=manifest, catalog=catalog)
    assert any('unmatched_matrix_columns_reason' in e for e in errs)

    # Genome build mismatch against per-population probe_manifest must fail
    bad_build = {**rec, 'populations': {'PEPIC': {'chromatin': 'ch_hg38', 'probe_manifest': 'pm_epic'}}}
    errs_b = validate_recipe(bad_build, manifest=manifest, catalog=catalog)
    assert any('genome build mismatch' in e for e in errs_b)


def test_idat_tar_loader_synthetic(tmp_path):
    import gzip
    import struct
    import tarfile
    import pandas as pd
    from itoa.recipes import _load_idat_tar_matrix, _match_idat_tar_members

    def make_idat_bytes(addresses, means, beads):
        n = len(addresses)
        # Header: magic(4) + ver(8) + n_fields(4) + 4*(code H + offset q) = 56 bytes
        hdr_size = 16 + 4 * 10
        off_count = hdr_size
        off_addr = off_count + 4
        off_mean = off_addr + 4 * n
        off_beads = off_mean + 2 * n
        buf = bytearray()
        buf += b'IDAT'
        buf += struct.pack('<q', 3)
        buf += struct.pack('<i', 4)
        for code, off in ((1000, off_count), (102, off_addr), (104, off_mean), (107, off_beads)):
            buf += struct.pack('<Hq', code, off)
        buf += struct.pack('<i', n)
        buf += np.asarray(addresses, dtype='<i4').tobytes()
        buf += np.asarray(means, dtype='<u2').tobytes()
        buf += np.asarray(beads, dtype='u1').tobytes()
        return bytes(buf)

    # 2 autosomal Type II probes + 1 chrX + 1 chrY + 12 NEGATIVE controls
    neg_addrs = list(range(9000, 9012))
    all_addrs = [1001, 1002, 2001, 2002] + neg_addrs
    g1 = make_idat_bytes(all_addrs, [8000, 2000, 5000, 100] + [200 + i * 5 for i in range(12)], [10] * len(all_addrs))
    r1 = make_idat_bytes(all_addrs, [2000, 8000, 5000, 100] + [200 + i * 5 for i in range(12)], [10] * len(all_addrs))
    g2 = make_idat_bytes(all_addrs, [6000, 4000, 5000, 5000] + [200 + i * 5 for i in range(12)], [10] * len(all_addrs))
    r2 = make_idat_bytes(all_addrs, [4000, 6000, 5000, 5000] + [200 + i * 5 for i in range(12)], [10] * len(all_addrs))

    manifest_csv = (
        '[Assay]\n'
        'IlmnID,AddressA_ID,AddressB_ID,Infinium_Design_Type,Color_Channel,CHR\n'
        'cg00000001,1001,,II,,1\n'
        'cg00000002,1002,,II,,1\n'
        'cg00000003,2001,,II,,X\n'
        'cg00000004,2002,,II,,Y\n'
        '[Controls]\n'
        + ''.join(f'{a},NEGATIVE,Green,Neg{i}\n' for i, a in enumerate(neg_addrs))
    )

    tar_p = tmp_path / 'SYNTH_RAW.tar'
    with tarfile.open(tar_p, 'w') as tf:
        for fname, payload in [
            ('GPL_EPIC.csv.gz', gzip.compress(manifest_csv.encode('utf-8'))),
            ('GSM1_12345_R01C01_Grn.idat.gz', gzip.compress(g1)),
            ('GSM1_12345_R01C01_Red.idat.gz', gzip.compress(r1)),
            ('GSM2_12345_R02C01_Grn.idat.gz', gzip.compress(g2)),
            ('GSM2_12345_R02C01_Red.idat.gz', gzip.compress(r2)),
        ]:
            fp = tmp_path / fname
            fp.write_bytes(payload)
            tf.add(fp, arcname=fname)

    meta = pd.DataFrame({'__sample_key__': ['GSM1', 'GSM2'], 'gsm': ['GSM1', 'GSM2'], 'title': ['s1', 's2']})
    m = _match_idat_tar_members(tar_p, meta)
    assert m['matched_keys'] == ['GSM1', 'GSM2']
    assert m['manifest_member'] == 'GPL_EPIC.csv.gz'

    beta, kept_ids, stats, qc_df = _load_idat_tar_matrix(
        tar_p, m['manifest_member'], ['GSM1', 'GSM2'], m['matched_pairs'],
        storage_dtype='float64', valid_probe_index=pd.Index(['cg00000001', 'cg00000002']),
        missingness='complete_case', detection_threshold=0.01, min_beads=3,
    )
    assert kept_ids == ['cg00000001', 'cg00000002']
    assert stats['reader'] == 'idat_tar'
    assert np.allclose(beta[0], [8000 / 10100, 2000 / 10100], atol=1e-12)
    assert qc_df.loc['GSM1', 'inferred_sex'] == 'F'
    assert qc_df.loc['GSM2', 'inferred_sex'] == 'M'
