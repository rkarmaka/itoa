"""Genomic interval mapping, array probe manifests, and non-destructive probe masks (I/O only)."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import read_annotation_table

AUTOSOMES = frozenset(str(i) for i in range(1, 23))
SNP_COMMON_MASK_TOKENS = ('M_SNPcommon_1pt', 'M_2extBase_SNPcommon_1pt')


def map_intervals(probes, intervals, *, position_base, probe_assembly, interval_assembly):
    if probe_assembly != interval_assembly: raise ValueError('Genome assembly mismatch')
    if position_base not in (0,1): raise ValueError('Position base must be 0 or 1')
    if probes.index.has_duplicates: raise ValueError('Duplicate CpG annotations')
    b=intervals.copy()
    for col in ['start','end']:
        b[col]=pd.to_numeric(b[col],errors='raise')
    if b[['chrom','start','end','state']].isna().any().any() or np.any((b.start<0)|(b.end<=b.start)|(b.start%1!=0)|(b.end%1!=0)):
        raise ValueError('Malformed genomic intervals')
    pos=pd.to_numeric(probes.position,errors='raise')-position_base
    if pos.isna().any() or np.any((pos<0)|(pos%1!=0)): raise ValueError('Malformed probe coordinates')
    result=pd.Series(index=probes.index,dtype=object)
    for chrom,z in b.groupby('chrom'):
        z=z.sort_values('start'); starts=z.start.to_numpy(); ends=z.end.to_numpy()
        if np.any(starts[1:]<ends[:-1]): raise ValueError(f'Overlapping intervals on {chrom}')
        ix=probes.chrom.eq(chrom); p=pos[ix].to_numpy(); hit=np.searchsorted(starts,p,side='right')-1
        safe=np.maximum(hit,0); valid=(hit>=0)&(p<ends[safe])
        result.loc[probes.index[ix][valid]]=z.state.to_numpy()[safe[valid]]
    return result


def illumina(path, *, autosomal_cg_only: bool = True):
    """Read an Illumina CSV/TSV array manifest (1-based MAPINFO, build 37 / hg19)."""
    fields = {
        'probe_id': ('IlmnID', 'Name', 'ID', 'probe_id'),
        'chrom': ('CHR', 'chrom'),
        'position': ('MAPINFO', 'position'),
        'genome_build': ('Genome_Build',),
    }
    # Attach optional probe chemistry ('I' / 'II') when present without breaking minimal test manifests.
    try:
        a = read_annotation_table(path, {**fields, 'probe_type': ('Infinium_Design_Type', 'designType', 'type')})
    except ValueError:
        a = read_annotation_table(path, fields)
    a.chrom = a.chrom.astype(str).str.replace(r'^chr', '', regex=True)
    if 'probe_type' in a.columns:
        a['probe_type'] = a['probe_type'].astype(str).str.strip()
    if autosomal_cg_only:
        a = a[a.probe_id.str.startswith('cg') & a.chrom.isin(AUTOSOMES)]
        if not a.genome_build.isin(['37', '37.0']).all():
            raise ValueError('Selected autosomal CpGs contain non-hg19 genome builds')
    else:
        a = a[a.probe_id.astype(str).str.len() > 0]
    a = a.drop_duplicates().set_index('probe_id')
    if a.index.has_duplicates:
        raise ValueError(f'Duplicate probe_id entries in Illumina manifest {path}')
    return a


def _open_text(path):
    return gzip.open(path, 'rt', encoding='utf-8-sig') if str(path).lower().endswith('.gz') else open(path, 'rt', encoding='utf-8-sig')


def zhou_manifest(path, *, autosomal_cg_only: bool = True, expected_build: str | None = None) -> pd.DataFrame:
    """Read a Zhou lab InfiniumAnnotationV1 manifest TSV (0-based CpG_beg coordinates)."""
    path = Path(path)
    with _open_text(path) as f:
        header = f.readline().rstrip('\r\n').split('\t')
    norm = {c.strip().casefold(): c for c in header}

    def pick(aliases, required=True):
        for al in aliases:
            if al.casefold() in norm:
                return norm[al.casefold()]
        if required:
            raise ValueError(f'{path}: missing required Zhou manifest column among {aliases}; got {header[:15]}')
        return None

    id_col = pick(('Probe_ID', 'probeID', 'IlmnID', 'ID'))
    chr_col = pick(('CpG_chrm', 'chrm', 'CHR', 'chrom'))
    beg_col = pick(('CpG_beg', 'beg', 'MAPINFO', 'position'))
    type_col = pick(('type', 'designType', 'Infinium_Design_Type'), required=False)
    usecols = [id_col, chr_col, beg_col] + ([type_col] if type_col else [])
    df = pd.read_csv(path, sep='\t', usecols=usecols, dtype=str, na_filter=True, low_memory=False)
    rename = {id_col: 'probe_id', chr_col: 'chrom', beg_col: 'position'}
    if type_col:
        rename[type_col] = 'probe_type'
    df = df.rename(columns=rename)
    df = df[df['probe_id'].notna() & df['chrom'].notna() & df['position'].notna()].copy()
    df['probe_id'] = df['probe_id'].astype(str).str.strip()
    df['chrom'] = df['chrom'].astype(str).str.strip().str.replace(r'^chr', '', regex=True)
    pos = pd.to_numeric(df['position'], errors='coerce')
    df = df[pos.notna() & (pos >= 0)].copy()
    df['position'] = pos.loc[df.index].astype(np.int64)
    if autosomal_cg_only:
        df = df[df['probe_id'].str.startswith('cg') & df['chrom'].isin(AUTOSOMES)].copy()
    if expected_build is not None:
        df['genome_build'] = expected_build
    df = df.drop_duplicates(subset=['probe_id']).set_index('probe_id')
    if df.empty:
        raise ValueError(f'{path}: no probes remained after parsing Zhou manifest')
    return df


def _to_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.casefold().isin({'true', 't', '1', 'yes'})


def zhou_mask(path) -> pd.DataFrame:
    """Read a Zhou lab InfiniumAnnotationV1 mask TSV into non-destructive boolean columns.

    Returns DataFrame indexed by ``probe_id`` with ``mask_general`` (bool) and ``mask_snp_common`` (bool).
    """
    path = Path(path)
    with _open_text(path) as f:
        header = f.readline().rstrip('\r\n').split('\t')
    norm = {c.strip().casefold(): c for c in header}

    def pick(aliases, required=True):
        for al in aliases:
            if al.casefold() in norm:
                return norm[al.casefold()]
        if required:
            raise ValueError(f'{path}: missing required Zhou mask column among {aliases}; got {header[:20]}')
        return None

    id_col = pick(('Probe_ID', 'probeID', 'IlmnID', 'ID'))
    gen_col = pick(('M_general', 'MASK_general', 'general'), required=False)
    uniq_col = pick(('maskUniq', 'MASK_uniq', 'mask_names'), required=False)
    snp_col = pick(('MASK_snp5_common', 'M_SNPcommon_1pt'), required=False)
    snp_ext_col = pick(('M_2extBase_SNPcommon_1pt', 'MASK_extBase'), required=False)
    if gen_col is None and uniq_col is None:
        raise ValueError(f'{path}: Zhou mask file must provide M_general/MASK_general or maskUniq; got {header}')
    usecols = [c for c in (id_col, gen_col, uniq_col, snp_col, snp_ext_col) if c is not None]
    df = pd.read_csv(path, sep='\t', usecols=usecols, dtype=str, na_filter=True, low_memory=False)
    df = df[df[id_col].notna()].copy()
    probe_id = df[id_col].astype(str).str.strip()
    if gen_col is not None:
        mask_general = _to_bool_series(df[gen_col])
    else:
        mask_general = pd.Series(False, index=df.index, dtype=bool)
    mask_snp = pd.Series(False, index=df.index, dtype=bool)
    if uniq_col is not None:
        u = df[uniq_col].fillna('').astype(str)
        for tok in SNP_COMMON_MASK_TOKENS:
            mask_snp = mask_snp | u.str.contains(tok, regex=False)
    if snp_col is not None:
        mask_snp = mask_snp | _to_bool_series(df[snp_col])
    if snp_ext_col is not None:
        mask_snp = mask_snp | _to_bool_series(df[snp_ext_col])
    out = pd.DataFrame(
        {'mask_general': mask_general.to_numpy(dtype=bool), 'mask_snp_common': mask_snp.to_numpy(dtype=bool)},
        index=pd.Index(probe_id, name='probe_id'),
    )
    if out.index.has_duplicates:
        out = out.groupby(level=0).any()
    return out


def chromhmm_bed(path) -> pd.DataFrame:
    """Read a 0-based half-open ChromHMM segmentation BED (chrom, start, end, state)."""
    bed = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2, 3], names=['chrom', 'start', 'end', 'state'])
    bed['chrom'] = bed['chrom'].astype(str).str.replace(r'^chr', '', regex=True)
    return bed


def load_probe_manifest(asset: dict, path: str | Path, *, autosomal_cg_only: bool = True) -> tuple[pd.DataFrame, int, str]:
    """Load a probe manifest Reference Asset; returns (DataFrame, position_base, genome_build)."""
    fmt = asset['format']
    build = asset['genome_build']
    if fmt == 'illumina_csv':
        df = illumina(path, autosomal_cg_only=autosomal_cg_only)
        base = int(asset.get('position_base', 1))
    elif fmt == 'zhou_manifest_tsv':
        df = zhou_manifest(path, autosomal_cg_only=autosomal_cg_only, expected_build=build)
        base = int(asset.get('position_base', 0))
    else:
        raise ValueError(f'Unsupported probe_manifest format {fmt!r}')
    df['assembly'] = build
    return df, base, build


def attach_probe_mask(probes: pd.DataFrame, mask_df: pd.DataFrame) -> pd.DataFrame:
    """Attach non-destructive boolean probe-mask flags to a probe annotation table."""
    out = probes.copy()
    for col in ('mask_general', 'mask_snp_common'):
        if col in mask_df.columns:
            out[col] = mask_df[col].reindex(out.index).fillna(False).astype(bool)
    return out


def map_chromatin_compartments(
    probes: pd.DataFrame,
    intervals: pd.DataFrame,
    *,
    position_base: int,
    probe_assembly: str,
    interval_assembly: str,
    regions: dict[str, list],
) -> pd.DataFrame:
    """Map probes onto chromatin intervals and assign Chromatin Compartments while preserving raw state."""
    out = probes.copy()
    out['state'] = map_intervals(
        out,
        intervals,
        position_base=position_base,
        probe_assembly=probe_assembly,
        interval_assembly=interval_assembly,
    )
    state_map = {str(s): region for region, states in regions.items() for s in states}
    out['region'] = out['state'].str.split('_').str[0].map(state_map).fillna('Other')
    return out


def biolearn_clock_csv(path: str | Path) -> pd.DataFrame:
    """Read a biolearn-format clock CSV (CpGmarker, CoefficientTraining) keyed by cg probe ID."""
    path = Path(path)
    df = pd.read_csv(path, dtype=str)
    norm = {c.strip().casefold(): c for c in df.columns}
    id_col = next((norm[k] for k in ('cpgmarker', 'probe_id', 'probeid', 'cpg', 'id') if k in norm), None)
    coef_col = next((norm[k] for k in ('coefficienttraining', 'coefficient', 'weight', 'coef') if k in norm), None)
    if id_col is None:
        raise ValueError(f'{path}: missing clock probe-ID column; got {list(df.columns)}')
    out = pd.DataFrame({'probe_id': df[id_col].astype(str).str.strip()})
    if coef_col is not None:
        out['coefficient'] = pd.to_numeric(df[coef_col], errors='coerce').astype(np.float64)
    else:
        out['coefficient'] = np.nan
    out = out[out['probe_id'].str.startswith('cg')].drop_duplicates(subset=['probe_id']).set_index('probe_id')
    if out.empty:
        raise ValueError(f'{path}: no cg probe IDs found in clock panel')
    return out


def ucsc_cpg_islands(path: str | Path) -> pd.DataFrame:
    """Read UCSC cpgIslandExt TSV (0-based half-open intervals) into (chrom, start, end)."""
    path = Path(path)
    df = pd.read_csv(path, sep='\t', header=None, usecols=[1, 2, 3], names=['chrom', 'start', 'end'], dtype=str)
    df['chrom'] = df['chrom'].astype(str).str.strip().str.replace(r'^chr', '', regex=True)
    df['start'] = pd.to_numeric(df['start'], errors='coerce')
    df['end'] = pd.to_numeric(df['end'], errors='coerce')
    df = df.dropna(subset=['chrom', 'start', 'end']).copy()
    df['start'] = df['start'].astype(np.int64)
    df['end'] = df['end'].astype(np.int64)
    df = df[(df['start'] >= 0) & (df['end'] > df['start'])].copy()
    if df.empty:
        raise ValueError(f'{path}: no valid UCSC CpG island intervals')
    return df.sort_values(['chrom', 'start', 'end']).reset_index(drop=True)


def _merge_sorted_intervals(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(starts) <= 1:
        return starts, ends
    m_starts = [int(starts[0])]
    m_ends = [int(ends[0])]
    for s, e in zip(starts[1:], ends[1:]):
        si, ei = int(s), int(e)
        if si <= m_ends[-1]:
            if ei > m_ends[-1]:
                m_ends[-1] = ei
        else:
            m_starts.append(si)
            m_ends.append(ei)
    return np.asarray(m_starts, dtype=np.int64), np.asarray(m_ends, dtype=np.int64)


def assign_cgi_class(
    probes: pd.DataFrame,
    islands: pd.DataFrame,
    *,
    position_base: int,
    probe_assembly: str,
    island_assembly: str,
    shore_bp: int = 2000,
    shelf_bp: int = 4000,
) -> pd.Series:
    """Assign exact distance-based UCSC CpG-island relation: Island, Shore, Shelf, or OpenSea."""
    if probe_assembly != island_assembly:
        raise ValueError(f'Genome assembly mismatch: probes={probe_assembly!r}, islands={island_assembly!r}')
    if position_base not in (0, 1):
        raise ValueError('position_base must be 0 or 1')
    pos = pd.to_numeric(probes['position'], errors='raise').to_numpy(dtype=np.int64) - position_base
    if np.any(pos < 0):
        raise ValueError('Malformed negative probe coordinates')
    chroms = probes['chrom'].astype(str).to_numpy()
    labels = np.full(len(probes), 'OpenSea', dtype=object)

    isl_by_chrom = {}
    for chrom, g in islands.groupby('chrom', sort=False):
        g = g.sort_values(['start', 'end'])
        isl_by_chrom[str(chrom)] = _merge_sorted_intervals(
            g['start'].to_numpy(dtype=np.int64), g['end'].to_numpy(dtype=np.int64)
        )

    for chrom in np.unique(chroms):
        if chrom not in isl_by_chrom:
            continue
        starts, ends = isl_by_chrom[chrom]
        ix = np.flatnonzero(chroms == chrom)
        p = pos[ix]
        # Left neighbor interval: largest start <= p
        left = np.searchsorted(starts, p, side='right') - 1
        in_isl = (left >= 0) & (p < ends[np.maximum(left, 0)])
        dist = np.full(len(p), np.iinfo(np.int64).max, dtype=np.int64)
        dist[in_isl] = 0
        # Distance from left interval's right edge (end - 1 is last base inside half-open [start, end))
        has_left = (left >= 0) & (~in_isl)
        if np.any(has_left):
            d_left = p[has_left] - (ends[left[has_left]] - 1)
            dist[has_left] = np.minimum(dist[has_left], d_left)
        # Distance to right neighbor interval: smallest start > p
        right = left + 1
        has_right = (right < len(starts)) & (~in_isl)
        if np.any(has_right):
            d_right = starts[right[has_right]] - p[has_right]
            dist[has_right] = np.minimum(dist[has_right], d_right)

        c_labels = np.full(len(p), 'OpenSea', dtype=object)
        c_labels[dist <= shelf_bp] = 'Shelf'
        c_labels[dist <= shore_bp] = 'Shore'
        c_labels[dist == 0] = 'Island'
        labels[ix] = c_labels

    return pd.Series(labels, index=probes.index, name='cgi_class')


def load_loyfer_lineage_panel(path: str | Path, *, lineage: str | None = None) -> pd.DataFrame:
    """Read a Loyfer blood-lineage Reference Asset CSV keyed by ``probe_id``.

    Supports:
    - ``loyfer_monocyte_identity_320`` (``identity_panel.csv``; all rows are Monocyte identity CpGs),
    - ``loyfer_blood_lineage_panel`` (``deconvolution_panel.csv``; filters ``dir_<lineage> != 0`` when
      ``lineage`` is one of ``Granulocyte``, ``B``, ``NK``, ``CD4_T``, ``CD8_T``, or uses
      ``|contrast_<lineage>| >= 0.30`` for ``CD4_vs_Mono`` / ``CD8_vs_Mono``),
    - ``loyfer_published_blood_markers`` (``published_markers_verified.csv``; filters by ``group``,
      ``panel``, or ``primary_panel_member == True`` when ``lineage == 'primary_mono_t'``).
    """
    df = pd.read_csv(Path(path))
    if 'probe_id' not in df.columns:
        raise ValueError(f'{path}: missing probe_id column')
    df['probe_id'] = df['probe_id'].astype(str).str.strip()
    df = df[df['probe_id'].str.startswith('cg')].drop_duplicates(subset=['probe_id']).copy()
    if lineage is None:
        return df.set_index('probe_id')

    lin = str(lineage)
    if f'dir_{lin}' in df.columns:
        sub = df[pd.to_numeric(df[f'dir_{lin}'], errors='coerce').fillna(0) != 0]
    elif lin in ('CD4_vs_Mono', 'CD8_vs_Mono'):
        col = 'contrast_CD4_T' if lin == 'CD4_vs_Mono' else 'contrast_CD8_T'
        if col not in df.columns:
            raise ValueError(f'{path}: missing {col} for {lin}')
        sub = df[pd.to_numeric(df[col], errors='coerce').abs() >= 0.30]
    elif lin == 'primary_mono_t' and 'primary_panel_member' in df.columns:
        sub = df[df['primary_panel_member'].astype(str).str.lower() == 'true']
    elif 'group' in df.columns and lin in set(df['group'].astype(str)):
        sub = df[df['group'].astype(str) == lin]
    elif 'panel' in df.columns and lin in set(df['panel'].astype(str)):
        sub = df[df['panel'].astype(str) == lin]
    elif lin.lower() in ('monocyte', 'cd14') and 'atlas_Monocyte' in df.columns and 'dir_CD4_T' not in df.columns:
        sub = df
    else:
        raise ValueError(f'{path}: unsupported lineage selector {lineage!r}')
    if sub.empty:
        raise ValueError(f'{path}: lineage selector {lineage!r} matched 0 CpGs')
    return sub.set_index('probe_id')
