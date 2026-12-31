"""GSE58885 processed series-matrix adapter; no scientific metric implementation."""
import csv
import gzip
import numpy as np
import pandas as pd
from itoa import Dataset
from itoa.io.annotations import illumina


def load(config):
    source=config['input']; rows={}; characteristics=[]
    with gzip.open(source['matrix'],'rt') as handle:
        for line in handle:
            fields=next(csv.reader([line],delimiter='\t'))
            if not fields: continue
            if fields[0]=='!series_matrix_table_begin': break
            if fields[0]=='!Sample_characteristics_ch1': characteristics.append(fields[1:])
            elif fields[0] in ['!Sample_geo_accession','!Sample_title','!Sample_data_processing']: rows[fields[0]]=fields[1:]
        else: raise ValueError('Missing GEO matrix boundary')
        ids=rows['!Sample_geo_accession']
        if len(set(ids))!=len(ids) or any(len(v)!=len(ids) for v in characteristics): raise ValueError('GEO metadata dimensions/IDs invalid')
        if source['scale']!='beta' or not all('Normalized beta values' in p for p in rows['!Sample_data_processing']): raise ValueError('Processed beta scale not confirmed')
        records=[]
        for i,sample in enumerate(ids):
            record={'sample_id':sample,'replicate_id':sample,'tissue':'fetal brain','title':rows['!Sample_title'][i]}
            for values in characteristics:
                key,value=values[i].split(':',1); record[key.strip()]=value.strip()
            records.append(record)
        samples=pd.DataFrame(records).set_index('sample_id'); samples['time']=pd.to_numeric(samples['days post-conception'],errors='raise')
        samples['developmental_group']=(samples.time//20)*20
        header=next(csv.reader([next(handle)],delimiter='\t'))
        if header[1:]!=ids: raise ValueError('GEO sample order differs between metadata and matrix')
        annotation=illumina(source['annotation']); blocks=[]; features=[]; excluded=[]; total=0; seen=set()
        # pandas parses numeric rows in chunks; the explicit GEO end marker is a comment.
        for frame in pd.read_csv(handle,sep='\t',names=header,comment='!',dtype={s:np.float32 for s in ids},chunksize=2000):
            names=frame.iloc[:,0].astype(str).to_numpy(); total+=len(names)
            if len(set(names))!=len(names) or seen.intersection(names): raise ValueError('Duplicate CpG identifiers')
            seen.update(names); p=frame[ids].to_numpy(np.float32)
            if np.any(np.isfinite(p)&((p<0)|(p>1))): raise ValueError('Invalid normalized beta values')
            keep=np.isfinite(p).all(1)&(annotation.index.get_indexer(names)>=0)
            features.extend(names[keep]); excluded.extend(names[~keep]); blocks.append(p[keep])
    annotation=annotation.loc[features].copy(); annotation.index.name='cpg_id'
    # Chromosomes are physical groupings; no monocyte chromatin annotation is transferred.
    annotation['region']='Autosomal'
    return Dataset(np.concatenate(blocks).T,samples,annotation,assembly='hg19',provenance={
        'config':config,'quality_control':{'matrix_probes':total,'retained_probes':len(features),'excluded_probe_ids':excluded,'n_samples':len(samples),'missingness':'complete-case autosomal CpGs'},
        'biological_context':'Mixed fetal brain tissue; developmental remodeling, not damage. Specimen accessions treated as biological replicates according to series design; no cross-sectional transition-rate inference.'})
