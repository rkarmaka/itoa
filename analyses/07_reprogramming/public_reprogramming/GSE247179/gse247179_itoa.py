#!/usr/bin/env python3
"""GSE247179: use author RDS-exported metadata, not GEO titles."""
from itoa_array_core import *


def main():
    p=parser('GSE247179')
    p.set_defaults(out=Path('results/rejuvenation/GSE247179/exploratory'))
    p.add_argument('--key',type=Path)
    p.add_argument('--verified-units',action='store_true')
    opt=p.parse_args()
    if not opt.verified_units: opt.descriptive_only=True
    if (opt.verified_units or opt.paired) and not opt.manifest:
        p.error('Inference requires a reviewed --manifest and verified units')
    if opt.paired and not opt.verified_units: p.error('--paired requires --verified-units')
    opt.beta=opt.beta or get_input(opt.data,'GSE247179_beta_converted.csv.gz')
    folder=opt.beta.parent
    opt.key=opt.key or folder/'GSE247179_sample_key.csv'
    opt.detection=opt.detection or folder/'GSE247179_detP.csv.gz'
    b=load_beta(opt.beta)
    d=pd.read_csv(opt.key,dtype=str).fillna('')
    required={'SID','ExternalSampleName','Tissue','AgeMonths','Treatment'}
    if not required<=set(d): raise ValueError(f'Missing metadata fields: {required-set(d)}')
    if d.SID.duplicated().any() or set(d.SID)!=set(b.columns): raise ValueError('Author metadata IDs do not match beta columns exactly')
    d['matrix_id']=d.SID
    d['stratum']='Dermal_fibroblasts'; d['group']='exclude'; d['unit']=''
    for i,z in d.iterrows():
        tissue=z.Tissue.strip().lower(); tr=z.Treatment.strip().lower()
        if tissue=='ipscs':
            if tr!='oskm': raise ValueError('Unexpected iPSC treatment: '+z.SID)
            continue
        if tissue!='fibroblasts': raise ValueError('Unexpected tissue: '+z.Tissue)
        age=float(z.AgeMonths)
        match=re.fullmatch(r'(4|20)_(\d+)([ABC])',z.ExternalSampleName.strip())
        if not match or age not in (4,20) or int(match[1])!=age or {'A':'control','B':'2c','C':'7c'}[match[3]]!=tr:
            raise ValueError('Inconsistent author metadata: '+z.SID)
        d.loc[i,'unit']=f'{int(age)}m_rep{match[2]}'
        d.loc[i,'group']=('Y' if age==4 else 'A') if tr=='control' else ('Y_' if age==4 else 'T_')+tr
    d['review_note']='Source replicate labels only; biological pairing unverified. Exclude young treatments sharing reference labels conservatively.'
    if opt.manifest:
        reviewed=pd.read_csv(opt.manifest,dtype=str).fillna('')
        if not {'matrix_id','stratum','group','unit'}<=set(reviewed): raise ValueError('Invalid reviewed manifest')
        if reviewed.matrix_id.duplicated().any() or set(reviewed.matrix_id)!=set(d.matrix_id): raise ValueError('Reviewed manifest must cover all matrix IDs exactly')
        d=reviewed
    opt.out.mkdir(parents=True,exist_ok=True)
    print(d.groupby('group').size().to_string(),flush=True)
    if opt.prepare:
        d.to_csv(opt.out/'proposed_manifest.csv',index=False); return
    if (opt.out/'SUMMARY.md').exists(): raise ValueError('Choose a new --out directory to preserve previous run')
    # Restrict to author-mapped autosomal probes, even in exploratory mode.
    annotation=folder/'GSE247179_probe_annotation.csv.gz'
    a=pd.read_csv(annotation,usecols=['Probe_ID','seqnames','CGstart'],dtype=str)
    if a.Probe_ID.duplicated().any(): raise ValueError('Duplicate annotation probe IDs')
    if not set(b.index)<=set(a.Probe_ID): raise ValueError('Beta row IDs not covered by author annotation')
    chrom=a.seqnames.str.replace(r'^chr','',regex=True)
    keep=chrom.isin([str(i) for i in range(1,20)]) & (pd.to_numeric(a.CGstart,errors='coerce')>0) & a.Probe_ID.str.startswith('cg')
    original=len(b); b=b.loc[b.index.isin(a.loc[keep,'Probe_ID'])]
    print(f'Author autosomal coordinate filter: {original} -> {len(b)} probes',flush=True)
    (opt.out/'annotation_filter.json').write_text(json.dumps({'input_probes':original,'mapped_autosomal_CpG_probes':len(b),'annotation':str(annotation),'note':'Coordinate filter only, not a validated probe reliability mask; replicate probe designs may remain.'},indent=2))
    run(b,d,opt,opt.out)

if __name__=='__main__': main()
