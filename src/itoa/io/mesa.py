"""Local MESA/GSE56046 adapter. Explicit M-value scale and hg19 annotation."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.special import expit
from ..data import Dataset
from .geo import metadata, op
from .annotations import illumina, map_intervals


def load(config):
    c=config['input']; m=metadata(c['metadata']); original_metadata_ids=m.GSM.tolist()
    if c['scale'] not in ('m','beta'): raise ValueError('Explicit m or beta input scale required')
    if c['assembly']!='hg19' or c['interval_assembly']!='hg19': raise ValueError('MESA manifest and E029 require hg19')
    a=illumina(c['annotation'])
    bed=pd.read_csv(c['intervals'],sep='\t',header=None,usecols=[0,1,2,3],names=['chrom','start','end','state'])
    bed.chrom=bed.chrom.str.replace('chr','',regex=False)
    a['state']=map_intervals(a,bed,position_base=1,probe_assembly=c['assembly'],interval_assembly=c['interval_assembly'])
    state_map={str(s):region for region,states in config['regions'].items() for s in states}
    a['region']=a.state.str.split('_').str[0].map(state_map).fillna('Other')
    a=a[a.state.notna()]
    for col in ['GSM','DonorID']:
        if m[col].isna().any() or m[col].duplicated().any(): raise ValueError('Invalid or duplicated GEO donor IDs')
    quantile=c.get('contamination_quantile')
    if quantile is not None:
        if not 0 < quantile <= 1: raise ValueError('Invalid contamination quantile')
        for col in ['bcell','tcell','nkcell','neutro']:
            v=pd.to_numeric(m[col],errors='coerce'); m=m[v.notna()&(v<=v.quantile(quantile))]
    with op(c['matrix']) as f: header=f.readline().rstrip('\r\n').split('\t')
    if len(header)!=len(set(header)): raise ValueError('Duplicate matrix headers')
    lookup={**dict(zip(m.GSM,m.index)),**dict(zip(m.DonorID,m.index))}
    pairs=[(h,lookup.get(h,lookup.get(h.split('.')[0]))) for h in header[1:] if not re.search('pval|detect',h,re.I)]
    pairs=[(h,i) for h,i in pairs if i is not None]
    if not pairs: raise ValueError('No verified donor matches')
    mm=m.loc[[i for _,i in pairs]].copy(); mm.index=pd.Index([h for h,_ in pairs],name='sample_id')
    if mm.GSM.duplicated().any(): raise ValueError('Multiple columns match one donor')
    mm=mm[mm.ExactAge.notna()&(mm.ExactAge>=config.get('minimum_age',45))]
    mm['time']=mm.ExactAge; mm['age_group']=(mm.time//5)*5; mm['replicate_id']=mm.DonorID
    cols=list(mm.index); blocks=[]; ids=[]; seen=set(); total=0; excluded=[]
    detection={}
    threshold=c.get('detection_threshold')
    if threshold is not None:
        if not 0 <= threshold <= 1: raise ValueError('Detection threshold must be in [0,1]')
        for sample in cols:
            candidates=[h for h in header[1:] if re.search('pval|detect',h,re.I) and h.split('.')[0]==sample.split('.')[0]]
            if len(candidates)!=1: raise ValueError(f'Ambiguous detection column for {sample}')
            detection[sample]=candidates[0]
    if c['scale']=='m' and not all(h.endswith('.Mvalue') for h in cols):
        raise ValueError('MESA M-value scale not supported by matrix column labels')
    for frame in pd.read_csv(c['matrix'],sep='\t',usecols=[header[0]]+cols+list(detection.values()),dtype={h:np.float32 for h in cols+list(detection.values())},chunksize=1000):
        names=frame.iloc[:,0].astype(str).to_numpy(); total+=len(names)
        if len(set(names))!=len(names) or seen.intersection(names): raise ValueError('Duplicate matrix CpG IDs')
        seen.update(names)
        x=frame[cols].to_numpy(dtype=np.float32)
        finite=np.isfinite(x)
        if c['scale']=='m': x=expit(x*np.float32(np.log(2))); x[~finite]=np.nan
        elif np.any(finite&((x<0)|(x>1))): raise ValueError('Invalid beta scale')
        if detection:
            pv=frame[list(detection.values())].to_numpy()
            if np.any(np.isfinite(pv)&((pv<0)|(pv>1))): raise ValueError('Invalid detection P values')
            x[(~np.isfinite(pv))|(pv>threshold)]=np.nan
        keep=np.isfinite(x).all(1)&(a.index.get_indexer(names)>=0)
        excluded.extend(names[~keep].tolist())
        if total % 50000 == 0: print(f'Parsed {total:,} probes',flush=True)
        ids.extend(names[keep]); blocks.append(x[keep])
    if not ids: raise ValueError('No complete mapped probes')
    features=a.loc[ids].copy(); features.index.name='cpg_id'
    absent=set(config['regions'])-set(features.region)
    if absent: raise ValueError(f'Empty configured genomic compartments: {sorted(absent)}')
    qc=dict(matrix_probes=total,retained_probes=len(ids),excluded_probes=total-len(ids),eligible_donors=len(mm),
            unmatched_matrix_columns=[h for h,i in [(h,lookup.get(h,lookup.get(h.split('.')[0]))) for h in header[1:]] if i is None],
            excluded_probe_ids=excluded, missingness='complete-case across eligible donors', detection_filter=threshold,
            excluded_metadata_samples=sorted(set(original_metadata_ids)-set(mm.GSM)), scale_evidence='Mvalue column suffix', manifest_build='37')
    return Dataset(np.concatenate(blocks).T,mm,features,time_variable='time',assembly='hg19',provenance={'config':config,'quality_control':qc})


# --------------------------------------------------------------------------- beta cache
def build_beta_cache(matrix, out, *, block_size=1 << 26):
    """Stream the GSE56046 normalized matrix once into a regenerable float32 beta cache.

    I/O only: M-values are converted with beta = 2^M / (1 + 2^M) (expit(M ln 2)); no filtering.
    Writes beta.npy (probes x samples, float32, NaN where missing), det_fail.npy (uint16 count of
    samples with detection P > 0.01 per probe), det_max.npy (float32 max detection P per probe),
    probe_ids.npy and samples.npy (matrix column prefix, i.e. the MESA participant id).
    """
    import pyarrow as pa
    import pyarrow.csv as pacsv
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with op(matrix) as f: header = [h.strip('"') for h in f.readline().rstrip('\r\n').split('\t')]  # GSE56581 quotes names
    if len(header) != len(set(header)): raise ValueError('Duplicate matrix headers')
    mcols = [h for h in header[1:] if h.endswith('.Mvalue')]
    pcols = [h for h in header[1:] if h.endswith('.detectionPval')]
    samples = [h.split('.')[0] for h in mcols]
    if [h.split('.')[0] for h in pcols] != samples or len(mcols) + len(pcols) != len(header) - 1:
        raise ValueError('Matrix columns are not paired Mvalue/detectionPval per sample')
    import gzip as _gz
    opener = _gz.open if str(matrix).endswith('.gz') else open
    with opener(matrix, 'rb') as f:
        n_rows = sum(chunk.count(b'\n') for chunk in iter(lambda: f.read(1 << 24), b'')) - 1
    beta = np.lib.format.open_memmap(out / 'beta.npy', mode='w+', dtype=np.float32, shape=(n_rows, len(mcols)))
    det_fail = np.zeros(n_rows, np.uint16); det_max = np.zeros(n_rows, np.float32); ids = []; r0 = 0
    types = {h: 'float32' for h in mcols + pcols}; types[header[0]] = 'string'
    reader = pacsv.open_csv(pa.input_stream(str(matrix), compression='detect'), read_options=pacsv.ReadOptions(block_size=block_size),
                            parse_options=pacsv.ParseOptions(delimiter='\t'),
                            convert_options=pacsv.ConvertOptions(column_types=types, null_values=['NA', 'NaN', '']))
    for batch in reader:
        n = batch.num_rows
        names = batch.column(header[0]).to_pylist(); ids.extend(names)
        m = np.column_stack([batch.column(h).to_numpy(zero_copy_only=False) for h in mcols]).astype(np.float32)
        b = expit(m * np.float32(np.log(2))); b[~np.isfinite(m)] = np.nan
        beta[r0:r0 + n] = b
        p = np.column_stack([batch.column(h).to_numpy(zero_copy_only=False) for h in pcols]).astype(np.float32)
        if np.any(np.isfinite(p) & ((p < 0) | (p > 1))): raise ValueError('Detection P outside [0,1]')
        det_fail[r0:r0 + n] = ((~np.isfinite(p)) | (p > 0.01)).sum(1)
        det_max[r0:r0 + n] = np.nanmax(np.where(np.isfinite(p), p, 1.0), axis=1)
        r0 += n
        print(f'Parsed {r0:,} / {n_rows:,} probes', flush=True)
    if r0 != n_rows or len(set(ids)) != len(ids): raise ValueError('Row count mismatch or duplicate probe IDs')
    beta.flush(); del beta
    np.save(out / 'det_fail.npy', det_fail); np.save(out / 'det_max.npy', det_max)
    np.save(out / 'probe_ids.npy', np.array(ids)); np.save(out / 'samples.npy', np.array(samples))
    return out


def load_beta_cache(path, mmap=True):
    """Load the cache written by build_beta_cache (beta is memory-mapped by default)."""
    path = Path(path)
    return dict(beta=np.load(path / 'beta.npy', mmap_mode='r' if mmap else None),
                det_fail=np.load(path / 'det_fail.npy'), det_max=np.load(path / 'det_max.npy'),
                probe_ids=np.load(path / 'probe_ids.npy'), samples=np.load(path / 'samples.npy'))
