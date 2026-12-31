"""Phase 0 tests: Reference Asset catalog, Zhou/Illumina annotation parsers, probe masks, and fetch safety."""
from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
import pytest

from itoa.io.annotations import (
    attach_probe_mask,
    chromhmm_bed,
    load_probe_manifest,
    map_chromatin_compartments,
    zhou_manifest,
    zhou_mask,
)
from itoa.paths import load_paths
from itoa.provenance import sha256_file
from itoa.references import (
    ReferenceAssetError,
    check_asset,
    check_assets,
    fetch_asset,
    get_compartment_preset,
    load_reference_catalog,
    validate_reference_catalog,
)


def test_repo_reference_catalog_is_valid():
    cat = load_reference_catalog()
    assert validate_reference_catalog(cat) == []
    preset = get_compartment_preset(cat, 'roadmap_15state_standard')
    assert preset['Active_TSS'] == [1, 2]
    assert preset['PRC2_Strong'] == [13]
    for aid in ('illumina_450k_hg19', 'zhou_epic_hg19',
                'roadmap_e029_hg19', 'roadmap_e032_hg19', 'roadmap_e037_hg19', 'roadmap_e038_hg19',
                'roadmap_e073_hg19'):
        assert aid in cat['assets']
        assert cat['assets'][aid]['genome_build'] == 'hg19'
    for aid in ('zhou_hm450_mask_hg38', 'zhou_epic_mask_hg38'):
        assert aid in cat['assets']
        assert cat['assets'][aid]['kind'] == 'probe_mask'
        assert not cat['assets'][aid].get('optional', False)
    assert cat['assets']['zhou_epic_hg38']['optional'] is True
    assert cat['assets']['zhou_epic_hg38']['genome_build'] == 'hg38'


def test_catalog_rejects_missing_build_and_bad_paths():
    bad = {
        'schema': 'itoa-reference-assets/1',
        'assets': {
            'bad_asset': {
                'kind': 'probe_manifest',
                'format': 'zhou_manifest_tsv',
                'genome_build': '',
                'root': 'data',
                'path': '../escape.tsv.gz',
                'description': 'bad',
                'sha256': None,
            }
        },
    }
    errs = validate_reference_catalog(bad)
    assert any('genome_build' in e for e in errs)
    assert any('relative' in e for e in errs)
    assert any('position_base' in e for e in errs)
    assert any('checksum_status' in e for e in errs)


def test_zhou_manifest_mask_and_chromatin_mapping(tmp_path):
    man_path = tmp_path / 'EPIC.hg19.manifest.tsv.gz'
    with gzip.open(man_path, 'wt') as f:
        f.write('Probe_ID\tCpG_chrm\tCpG_beg\tCpG_end\ttype\n')
        f.write('cg00000029\tchr1\t100\t102\tII\n')
        f.write('cg00000103\tchr1\t250\t252\tI\n')
        f.write('cg00000109\tchrX\t100\t102\tII\n')
        f.write('rs12345\tchr1\t300\t302\tII\n')
    mask_path = tmp_path / 'EPIC.hg19.mask.tsv.gz'
    with gzip.open(mask_path, 'wt') as f:
        f.write('probeID\tM_general\tmaskUniq\n')
        f.write('cg00000029\tTRUE\tM_SNPcommon_1pt;M_mapping\n')
        f.write('cg00000103\tFALSE\tM_other\n')
    bed_path = tmp_path / 'E073.bed.gz'
    with gzip.open(bed_path, 'wt') as f:
        f.write('chr1\t0\t200\t1_TssA\n')
        f.write('chr1\t200\t300\t13_ReprPC\n')

    asset = {'format': 'zhou_manifest_tsv', 'genome_build': 'hg19', 'position_base': 0}
    probes, base, build = load_probe_manifest(asset, man_path, autosomal_cg_only=True)
    assert base == 0 and build == 'hg19'
    assert list(probes.index) == ['cg00000029', 'cg00000103']
    assert probes.loc['cg00000029', 'position'] == 100

    masks = zhou_mask(mask_path)
    probes = attach_probe_mask(probes, masks)
    assert bool(probes.loc['cg00000029', 'mask_general']) is True
    assert bool(probes.loc['cg00000029', 'mask_snp_common']) is True
    assert bool(probes.loc['cg00000103', 'mask_general']) is False
    assert bool(probes.loc['cg00000103', 'mask_snp_common']) is False

    bed = chromhmm_bed(bed_path)
    mapped = map_chromatin_compartments(
        probes, bed, position_base=base, probe_assembly=build, interval_assembly='hg19',
        regions={'Active_TSS': [1, 2], 'PRC2_Strong': [13]},
    )
    assert mapped.loc['cg00000029', 'state'] == '1_TssA'
    assert mapped.loc['cg00000029', 'region'] == 'Active_TSS'
    assert mapped.loc['cg00000103', 'state'] == '13_ReprPC'
    assert mapped.loc['cg00000103', 'region'] == 'PRC2_Strong'

    with pytest.raises(ValueError, match='Genome assembly mismatch'):
        map_chromatin_compartments(
            probes, bed, position_base=base, probe_assembly='hg38', interval_assembly='hg19',
            regions={'Active_TSS': [1, 2]},
        )


def test_fetch_verifies_checksum_and_refuses_overwrite(tmp_path):
    src = tmp_path / 'upstream.bed'
    src.write_bytes(b'chr1\t0\t100\t1_TssA\n')
    good_sha = sha256_file(src)
    data_root = tmp_path / 'data'
    data_root.mkdir()
    paths = load_paths(repo_root=tmp_path, data_root=data_root)
    cat = {
        'schema': 'itoa-reference-assets/1',
        'assets': {
            'test_bed': {
                'kind': 'chromatin_segmentation',
                'format': 'chromhmm_bed15',
                'genome_build': 'hg19',
                'root': 'data',
                'path': 'annotations/test.bed',
                'description': 'synthetic test bed',
                'source_url': src.as_uri(),
                'bytes': src.stat().st_size,
                'sha256': good_sha,
                'checksum_source': 'test',
            }
        },
    }
    assert check_assets(cat, paths)[0]['status'] == 'missing'
    res = fetch_asset(cat, 'test_bed', paths)
    assert res['action'] == 'downloaded' and res['status'] == 'verified'
    assert check_asset(cat, 'test_bed', paths)['status'] == 'verified'

    # Second fetch skips existing valid file
    res2 = fetch_asset(cat, 'test_bed', paths)
    assert res2['action'] == 'skipped-existing'

    # Corrupted local file refuses to overwrite
    target = data_root / 'annotations' / 'test.bed'
    target.write_bytes(b'corrupted')
    with pytest.raises(ReferenceAssetError, match='refusing to overwrite'):
        fetch_asset(cat, 'test_bed', paths)

    # Bad upstream checksum cleans up .part file and does not write target
    target.unlink()
    cat['assets']['test_bed']['sha256'] = '0' * 64
    with pytest.raises(ReferenceAssetError, match='SHA-256'):
        fetch_asset(cat, 'test_bed', paths)
    assert not target.exists()
    assert not target.with_name(target.name + '.part').exists()
