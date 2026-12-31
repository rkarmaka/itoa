#!/usr/bin/env python3
"""ITOA / MESA GSE56046: fixed-reference, age-independent methylation analysis.
Requires numpy pandas scipy matplotlib. Run --help for inputs, --self-test for demo.
All estimates are cross-sectional; marginal molecular variance is not observed cell-level variance.
"""
import argparse, gzip, json, re, warnings, csv, shutil
from urllib.request import urlopen, Request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LN2=np.log(2.)
COLORS={'PRC2_Strong':'#D88921','Bivalent':'#B64C81','Active_TSS':'#3775B9','Transcribed':'#25896D','Het_Quies':'#777777','Other':'#999999','All':'#222222'}


ROADMAP_URL = "https://egg2.wustl.edu/roadmap/data/byFileType/chromhmmSegmentations/ChmmModels/coreMarks/jointModel/final/E029_15_coreMarks_mnemonics.bed.gz"
GPL_URL = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/soft/GPL13534_family.soft.gz"


def download_cached(url, path):
    path = Path(path)
    if path.exists() and path.stat().st_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    print('Downloading', url, flush=True)
    try:
        with urlopen(Request(url, headers={'User-Agent':'ITOA-analysis/1.0'}), timeout=120) as r, tmp.open('wb') as f:
            shutil.copyfileobj(r, f)
        with gzip.open(tmp, 'rb') as f:
            f.read(1)
        tmp.replace(path)
    finally:
        if tmp.exists(): tmp.unlink()
    return path


def gpl_coordinates(soft, output):
    """Extract autosomal 1-based hg19 coordinates from GPL13534 SOFT.
    Refuse unknown schemas rather than guess coordinate columns.
    """
    rows = []
    with op(soft) as f:
        for line in f:
            if line.strip() == '!platform_table_begin': break
        else: raise ValueError('GPL13534 SOFT has no platform table')
        reader = csv.reader(f, delimiter='\t')
        header = next(reader)
        names = {h.strip().upper(): i for i,h in enumerate(header)}
        required = ['ID','CHR','MAPINFO']
        if not all(k in names for k in required):
            raise ValueError(f'GPL13534 schema lacks ID/CHR/MAPINFO: {header}. Supply --probe-annotation instead.')
        for row in reader:
            if not row or row[0].startswith('!platform_table_end'): break
            if len(row) <= max(names[k] for k in required): continue
            probe, chrom, pos = [row[names[k]].strip() for k in required]
            chrom = chrom.removeprefix('chr')
            if not probe.startswith('cg') or chrom not in {str(i) for i in range(1,23)}: continue
            try: pos = int(pos)
            except ValueError: continue
            if pos > 0: rows.append((probe,'chr'+chrom,pos))
    df = pd.DataFrame(rows, columns=['probe_id','chrom','position'])
    if df.empty or df.probe_id.duplicated().any(): raise ValueError('Empty or duplicate GPL13534 coordinates')
    df.to_csv(output,index=False)
    print('Autosomal GPL13534 CpGs:',len(df),flush=True)


def prepare_region_inputs(args):
    if args.probe_states: return
    cache = Path(args.annotation_dir)
    cache.mkdir(parents=True, exist_ok=True)
    roots = [Path('data'), Path('data/mesa'), cache, Path(__file__).resolve().parent/'data']
    def local(names):
        for root in roots:
            for name in names:
                candidate = root/name
                if candidate.is_file(): return candidate
        return None
    if not args.chromhmm:
        bed = local(['E029_15_coreMarks_mnemonics.bed.gz', 'E029_15_coreMarks_mnemonics.bed'])
        args.chromhmm = str(bed or download_cached(ROADMAP_URL, cache/'E029_15_coreMarks_mnemonics.bed.gz'))
    if not args.probe_annotation:
        coord = local(['GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz',
                       'GPL13534_HumanMethylation450_15017482_v.1.1.csv',
                       'GPL13534_hg19_coordinates.csv'])
        if coord is None:
            coord = cache/'GPL13534_hg19_coordinates.csv'
            soft = download_cached(GPL_URL, cache/'GPL13534_family.soft.gz')
            gpl_coordinates(soft, coord)
        args.probe_annotation = str(coord)
    print('ChromHMM:', args.chromhmm, flush=True)
    print('Probe annotation:', args.probe_annotation, flush=True)


def read_annotation_table(path, fields):
    """Find a CSV/TSV header after optional manifest metadata; stop at a new section.
    fields maps canonical column names to (requested name, aliases...).
    Read only needed fields, preserving quoted CSV values and checking row widths.
    """
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    def norm(x): return x.strip().lstrip('\ufeff').casefold()
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        for line_no, line in enumerate(f, 1):
            for delimiter in (',', '\t'):
                header = next(csv.reader([line], delimiter=delimiter))
                names = [norm(x) for x in header]
                indices = {}
                for canonical, aliases in fields.items():
                    for alias in aliases:
                        if norm(alias) in names:
                            indices[canonical] = names.index(norm(alias)); break
                if len(indices) == len(fields): break
            else: continue
            break
        else:
            raise ValueError(f'No annotation header matching {fields} found in {path}')
        print(f'Annotation header at line {line_no}: ' + ', '.join(f'{k}={header[i]}' for k,i in indices.items()), flush=True)
        rows = []
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            if not row or not any(x.strip() for x in row): continue
            if row[0].strip().startswith('[') and row[0].strip().endswith(']'): break
            if row[0].strip().startswith('!platform_table_end'): break
            if len(row) != len(header):
                # Some manifests omit trailing empty fields; required fields must exist.
                if len(row) < len(header) and len(row) > max(indices.values()):
                    row += ['']*(len(header)-len(row))
                elif len(row)>len(header) and not any(x.strip() for x in row[len(header):]):
                    row = row[:len(header)]
                else:
                    raise ValueError(f'Malformed annotation record near line {line_no+reader.line_num}: expected {len(header)} fields, got {len(row)}')
            rows.append([row[i].strip() for i in indices.values()])
    if not rows: raise ValueError(f'No annotation records in {path}')
    return pd.DataFrame(rows, columns=list(indices))


def op(p):
    return gzip.open(p,'rt') if str(p).endswith('.gz') else open(p,encoding='utf-8')

def metadata(path):
    rows={}; chars=[]
    with op(path) as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'): break
            a=line.rstrip('\r\n').split('\t'); vals=[x.strip('"') for x in a[1:]]
            if a[0] in ('!Sample_title','!Sample_geo_accession'): rows[a[0]]=vals
            elif a[0]=='!Sample_characteristics_ch1': chars.append(vals)
    ids=rows['!Sample_geo_accession']; titles=rows['!Sample_title']
    if len(ids)!=len(titles) or any(len(c)!=len(ids) for c in chars): raise ValueError('Metadata row lengths differ')
    records=[]
    for i,(gsm,title) in enumerate(zip(ids,titles)):
        d={'GSM':gsm,'Title':title}
        for c in chars:
            if ':' in c[i]:
                k,v=c[i].split(':',1); d[k.strip().lower()]=v.strip()
        records.append(d)
    m=pd.DataFrame(records)
    agecols=[c for c in m if re.match(r'^age(?:$|\s|\()',c)]
    if len(agecols)!=1: raise ValueError(f'Expected one age field: {agecols}; fields={list(m)}')
    m['ExactAge']=pd.to_numeric(m[agecols[0]],errors='coerce')
    m['DonorID']=m.Title.str.extract(r'^(\d+)',expand=False)
    return m

def state_group(s):
    s=str(s).strip()
    if s in COLORS and s!='All': return s
    k=s.split('_')[0]
    if k=='13': return 'PRC2_Strong'
    if k in ('10','11','12'): return 'Bivalent'
    if k in ('1','2'): return 'Active_TSS'
    if k in ('3','4','5'): return 'Transcribed'
    if k in ('9','15'): return 'Het_Quies'
    return 'Other'

def annotation(args):
    if args.probe_states:
        a=pd.read_csv(args.probe_states,sep=None,engine='python',dtype=str)
        if not {'probe_id','state'}<=set(a): raise ValueError('Mapping requires probe_id,state columns')
        if a.probe_id.duplicated().any(): raise ValueError('Duplicate probe IDs in mapping')
        if 'chrom' in a: a=a[a.chrom.str.replace('chr','',regex=False).isin([str(i) for i in range(1,23)])]
        else: warnings.warn('Mapping lacks chrom: autosomal restriction must have been applied upstream')
        return dict(zip(a.probe_id,a.state.map(state_group)))
    if not args.chromhmm: return None
    a=read_annotation_table(args.probe_annotation, {
        'probe_id': (args.probe_id_col, 'IlmnID', 'Name', 'ID', 'probe_id'),
        'chrom': (args.chrom_col, 'CHR', 'chrom', 'chromosome'),
        'pos': (args.pos_col, 'MAPINFO', 'position', 'pos')})
    a['chrom']=a.chrom.str.replace(r'^chr','',regex=True,case=False).str.strip()
    a['pos']=pd.to_numeric(a.pos,errors='coerce')-args.position_base
    valid=a.probe_id.str.startswith('cg') & a.chrom.isin([str(i) for i in range(1,23)]) & a.pos.notna() & (a.pos>=0) & (a.pos%1==0)
    print(f'Autosomal mapped-coordinate CpGs: {valid.sum():,} / {len(a):,}',flush=True)
    a=a.loc[valid].copy()
    if a.empty: raise ValueError('No valid autosomal CpG coordinates')
    a=a.drop_duplicates(subset=['probe_id','chrom','pos'])
    if a.probe_id.duplicated().any(): raise ValueError('Conflicting duplicate annotation probe IDs')
    b=pd.read_csv(args.chromhmm,sep='\t',header=None,comment='#',usecols=[0,1,2,3],names=['chrom','start','end','state'])
    b['chrom']=b.chrom.astype(str).str.replace('chr','',regex=False)
    result={}
    for chrom,g in a.groupby('chrom'):
        z=b[b.chrom==chrom].sort_values('start'); starts=z.start.to_numpy(); ends=z.end.to_numpy()
        if not len(z): continue
        if np.any(starts[1:]<ends[:-1]): raise ValueError('Overlapping ChromHMM intervals')
        pos=g.pos.to_numpy(); ix=np.searchsorted(starts,pos,side='right')-1; safe=np.maximum(ix,0)
        ok=(ix>=0)&(pos<ends[safe]); states=z.state.to_numpy()[safe[ok]]
        result.update(zip(g.probe_id.to_numpy()[ok],map(state_group,states)))
    return result

def load(args):
    m=metadata(args.metadata)
    if args.contamination_quantile is not None:
        for c in ['bcell','tcell','nkcell','neutro']:
            if c in m:
                v=pd.to_numeric(m[c],errors='coerce'); m=m[v.notna() & (v<=v.quantile(args.contamination_quantile))]
    with op(args.matrix) as f: header=f.readline().rstrip('\r\n').split('\t')
    if len(set(header))!=len(header): raise ValueError('Duplicate matrix headers')
    value_cols=[c for c in header[1:] if not re.search('pval|detect',c,re.I)]
    # Original notebook matches donor prefix before the first dot; GSM supported too.
    if m.GSM.duplicated().any() or m.DonorID.dropna().duplicated().any(): raise ValueError('Duplicate metadata IDs')
    byid={**dict(zip(m.GSM,m.index)),**dict(zip(m.DonorID.dropna(),m.DonorID.dropna().index))}
    pairs=[(c,byid.get(c,byid.get(c.split('.')[0]))) for c in value_cols]
    matched=[(c,i) for c,i in pairs if i is not None]
    if not matched: raise ValueError('No matrix columns match metadata donor IDs')
    cols=[c for c,i in matched]; mm=m.loc[[i for c,i in matched]].copy().reset_index(drop=True)
    if mm.GSM.duplicated().any(): raise ValueError('Multiple matrix columns matched same donor')
    mm['Sample']=cols; mm['Age']=(mm.ExactAge//args.bin_width)*args.bin_width
    mm=mm[mm.ExactAge.notna() & (mm.Age>=args.ref_age)].copy(); cols=mm.Sample.tolist(); mm=mm.reset_index(drop=True)
    if not cols: raise ValueError('No eligible donors')
    # Optional detection p-value columns: match by donor prefix, fail closed if ambiguous.
    qc={}
    if args.detection_threshold is not None:
        for c in cols:
            candidates=[p for p in header[1:] if re.search('pval|detect',p,re.I) and p.split('.')[0]==c.split('.')[0]]
            if len(candidates)!=1: raise ValueError(f'Expected one detection column for {c}: {candidates}')
            qc[c]=candidates[0]
    mapping=annotation(args); ids=[]; blocks=[]; groups=[]; seen=set(); total=0
    for df in pd.read_csv(args.matrix,sep='\t',usecols=[header[0]]+cols+list(qc.values()),chunksize=args.chunk_size,na_values=['NA','NaN',''],dtype={c:np.float32 for c in cols+list(qc.values())}):
        names=df[header[0]].astype(str).to_numpy(); total+=len(names)
        if len(set(names))!=len(names) or seen.intersection(names): raise ValueError('Duplicate probe IDs')
        seen.update(names)
        x=df[cols].to_numpy(dtype=np.float32,copy=True)
        if args.scale=='m': x=expit(x*np.float32(LN2)); x[~np.isfinite(df[cols].to_numpy())]=np.nan
        elif np.any(np.isfinite(x)&((x<0)|(x>1))): raise ValueError('Beta values outside [0,1]; check --scale')
        if qc:
            d=df[list(qc.values())].to_numpy(); x[(~np.isfinite(d))|(d>args.detection_threshold)]=np.nan
        # Fixed probe universe for exact donor/cohort comparisons; no imputation.
        keep=np.isfinite(x).all(axis=1)
        if mapping is not None: keep &= np.array([p in mapping for p in names])
        ids.extend(names[keep]); blocks.append(x[keep]); groups.extend([mapping[p] if mapping is not None else 'All' for p in names[keep]])
    if not ids: raise ValueError('No complete, mapped probes remain; inspect QC and mapping')
    print(f'Matched eligible donors={len(mm)}; matrix methylation columns={len(value_cols)}; retained probes={len(ids)}/{total}')
    return np.concatenate(blocks),mm,np.array(ids),np.array(groups),{'matrix_probes':total,'retained_probes':len(ids),'matrix_value_columns':len(value_cols),'matched_columns_before_age_filter':len(matched),'eligible_donors':len(mm),'detection_filter_applied':bool(qc)}

def entropy(p): return -(xlogy(p,p)+xlogy(1-p,1-p))/LN2

def kl(p,q): # D(p || q), exact at p endpoints; may be infinite if support fails
    return (xlogy(p,p)-xlogy(p,q)+xlogy(1-p,1-p)-xlogy(1-p,1-q))/LN2

def db(x):
    with np.errstate(divide='ignore',invalid='ignore'): return float(10*np.log10(x))

def metrics(p,q,eps):
    p=p.astype(np.float64); q=q.astype(np.float64); d=p-q; mse=np.mean(d*d)
    # Only forward KL/BCE regularize the observed probabilities, explicitly.
    pp=np.clip(p,eps,1-eps); qq=np.clip(q,eps,1-eps)
    h=entropy(p).mean(); hq=entropy(q).mean(); forward=kl(q,pp).mean(); js=(kl(q,(p+q)/2)+kl(p,(p+q)/2)).mean()/2
    power=np.mean((2*q-1)**2)
    return dict(Entropy=h,ReferenceEntropy=hq,BCE_regularized=forward+hq,KL_forward_regularized=forward,KL_reverse_regularized=kl(p,qq).mean(),JSD=js,MAE=np.abs(d).mean(),MSE=mse,Distortion_dB=db(mse),SDR_dB=db(power/4)-db(mse),MolecularVariance=np.mean(p*(1-p)))

def binary_metrics(p,y):
    e=np.abs(p.astype(np.float64)-y); mu=e.mean(); v=e.var(); d=np.mean(e*e); vm=np.mean(e*(1-e))
    assert np.isclose(mu,d+vm) and np.isclose(d,mu*mu+v)
    return dict(MeanError=mu,AcrossCpGErrorVariance=v,IdealDistortion=d,WithinSiteVariance=vm,IdealSDR_dB=db(1/4)-db(d),IdealBCE_exact=float(np.mean(-np.log1p(-e)/LN2)) if np.all(e<1) else np.inf,IdealEntropy=entropy(e).mean())

def savefig(fig,out,name):
    for ext in ['png','pdf','svg']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def panels(df,cols,out,name,relative=False,ci=True):
    n=len(cols); fig,axs=plt.subplots((n+2)//3,3,figsize=(12,3.2*((n+2)//3)),squeeze=False)
    for ax,(key,label) in zip(axs.flat,cols):
        for region,g in df.groupby('Region',sort=False):
            z=g.groupby('Age')[key].agg(['mean','std','count']).sort_index(); z=z.replace([np.inf,-np.inf],np.nan)
            if relative:
                if z.empty: continue
                z['mean']-=z['mean'].iloc[0]
            color=COLORS.get(region,None)
            err=student_t.ppf(.975,np.maximum(z['count']-1,1))*z['std']/np.sqrt(z['count']) if ci and not relative else None
            if err is not None and err.notna().any(): ax.errorbar(z.index,z['mean'],yerr=err,marker='o',ms=3,lw=1.4,capsize=2,color=color,label=region)
            else: ax.plot(z.index,z['mean'],marker='o',ms=3,lw=1.4,color=color,label=region)
        ax.set(title=label,xlabel='Age bracket (lower bound)'); ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)
    for ax in list(axs.flat)[n:]: ax.set_visible(False)
    handles,labels=axs.flat[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=min(6,len(labels)),frameon=False); fig.tight_layout(rect=(0,0,1,.92)); savefig(fig,out,name)

def run(x,m,ids,groups,args,out,quality):
    rng=np.random.default_rng(args.seed); ages=m.Age.to_numpy(); young=np.flatnonzero(ages==args.ref_age)
    if len(young)<4: raise ValueError('Need at least four youthful donors for disjoint reference/evaluation')
    nref=min(len(young)-2,max(2,round(len(young)*args.reference_fraction)))
    ref=np.sort(rng.choice(young,nref,replace=False)); ev=np.setdiff1d(np.arange(len(m)),ref)
    q=x[:,ref].mean(axis=1,dtype=np.float64); sd=x[:,ref].std(axis=1,dtype=np.float64,ddof=1)
    conserved=((q<=args.binary_threshold)|(q>=1-args.binary_threshold)) & (sd<=args.reference_sd_max)
    y=(q>=.5).astype(float)
    m=m.copy(); m['Role']='evaluation'; m.loc[ref,'Role']='reference'; m.to_csv(out/'donor_manifest.csv',index=False)
    pd.DataFrame(dict(probe_id=ids,Region=groups,reference_beta=q,reference_sd=sd,binary_reference=conserved,ideal_state=np.where(conserved,y,np.nan))).to_csv(out/'reference_probes.csv',index=False)
    regions={r:np.flatnonzero(groups==r) for r in np.unique(groups) if r!='Other'}
    if 'All' not in regions: regions['All']=np.arange(len(q))
    rows=[]; binary=[]; cohort=[]; trajectories=[]; sensitivity=[]
    for region,ix in regions.items():
        if not len(ix): continue
        qr=q[ix]; bi=ix[conserved[ix]]
        for i in ev:
            base=dict(Region=region,Age=int(ages[i]),ExactAge=m.ExactAge.iloc[i],Sample=m.Sample.iloc[i],N_probes=len(ix))
            p=x[ix,i]; rows.append({**base,**metrics(p,qr,args.eps)})
            for eps in [1e-4,1e-6,1e-8]: sensitivity.append({**base,'epsilon':eps,'KL_forward':kl(qr,np.clip(p.astype(float),eps,1-eps)).mean()})
            if len(bi): binary.append({**base,'N_probes':len(bi),**binary_metrics(x[bi,i],y[bi])})
        for age in sorted(set(ages[ev])):
            jj=ev[ages[ev]==age]; p=x[np.ix_(ix,jj)].astype(np.float64); mu=p.mean(axis=1)
            drift=np.mean((mu-qr)**2); dispersion=np.mean(p.var(axis=1,ddof=0)); total=np.mean((p-qr[:,None])**2)
            assert np.isclose(total,drift+dispersion,rtol=1e-9,atol=1e-12)
            # Exact reverse-KL decomposition with the same regularized baseline in both terms.
            rq=np.clip(qr,args.eps,1-args.eps); rev=np.mean(kl(p,rq[:,None])); center=np.mean(kl(mu,rq)); het=np.mean(entropy(mu)-entropy(p).mean(axis=1))
            assert np.isclose(rev,center+het,atol=1e-10)
            cohort.append(dict(Region=region,Age=int(age),N_donors=len(jj),N_probes=len(ix),TotalDistortion=total,SystematicDrift=drift,InterIndividualDispersion=dispersion,ReverseKL=rev,ReverseKL_Drift=center,DonorHeterogeneity_bits=het))
            for label,sub in [('Conserved unmethylated',bi[y[bi]==0]),('Conserved methylated',bi[y[bi]==1])]:
                if len(sub):
                    for i in jj: trajectories.append(dict(Region=region,Age=int(age),Sample=m.Sample.iloc[i],Class=label,N_probes=len(sub),Beta=float(x[sub,i].mean()),Error=float(np.abs(x[sub,i]-y[sub]).mean())))
    df=pd.DataFrame(rows); bf=pd.DataFrame(binary); cf=pd.DataFrame(cohort); tf=pd.DataFrame(trajectories)
    for name,data in [('donor_metrics',df),('binary_metrics',bf),('cohort_decomposition',cf),('conserved_trajectories',tf),('kl_sensitivity',pd.DataFrame(sensitivity))]: data.to_csv(out/f'{name}.csv',index=False)
    # Avoid plotting pooled All over regional curves when regions exist.
    def regional(d): return d[d.Region!='All'] if not d.empty and (d.Region!='All').any() else d
    fields=[('Entropy','Shannon entropy (bits/CpG)'),('KL_forward_regularized','Forward KL (bits/CpG)'),('JSD','JSD (bits/CpG)'),('MAE','Mean absolute deviation'),('Distortion_dB','Reference distortion (dB)'),('SDR_dB','Centered-reference SDR (dB)')]
    panels(regional(df),fields,out,'02_absolute_metrics'); panels(regional(df),fields,out,'03_change_from_youth',relative=True)
    panels(regional(cf),[('TotalDistortion','Total MSE'),('SystematicDrift','Systematic drift power'),('InterIndividualDispersion','Between-donor dispersion'),('ReverseKL','Reverse KL (bits/CpG)'),('ReverseKL_Drift','Reverse KL drift'),('DonorHeterogeneity_bits','Donor heterogeneity (bits/CpG)')],out,'04_cohort_decomposition',ci=False)
    if not bf.empty: panels(regional(bf),[('MeanError','Mean molecular mismatch'),('AcrossCpGErrorVariance','Across-CpG error variance'),('IdealDistortion','Ideal distortion'),('WithinSiteVariance','Within-site molecular variance'),('IdealEntropy','Marginal entropy (bits/CpG)'),('IdealSDR_dB','Ideal SDR (dB)')],out,'05_binary_reference')
    if not tf.empty:
        fig,axs=plt.subplots(1,2,figsize=(10,4)); z=regional(tf)
        for ax,(label,g) in zip(axs,z.groupby('Class')):
            for region,gg in g.groupby('Region'):
                a=gg.groupby('Age').Beta.mean(); ax.plot(a.index,a.values,marker='o',label=region,color=COLORS.get(region))
            ax.set(title=label,xlabel='Age bracket',ylabel='Mean beta'); ax.legend(frameon=False,fontsize=8); ax.grid(alpha=.2)
        fig.tight_layout(); savefig(fig,out,'01_conserved_trajectories')
    quality.update(reference_donors=len(ref),evaluation_donors=len(ev),binary_probes=int(conserved.sum()),region_counts={r:len(ix) for r,ix in regions.items()},age_counts=m.groupby(['Age','Role']).size().rename('n').reset_index().to_dict('records'))
    (out/'run_manifest.json').write_text(json.dumps({'arguments':vars(args),'quality':quality,'notes':['Conditional donor-level 95% t intervals in absolute plots; reference uncertainty not propagated.','Relative plots have no intervals; baseline subtraction uses held-out young donors.','Cohort variance uses ddof=0 for exact decomposition.','No covariate adjustment; no causal or longitudinal interpretation.','Complete-case probe filtering may introduce selection bias.','ChromHMM grouping uses documented defaults; verify against original regional mapping.']},indent=2,default=str))
    print('Exports:',out)

def selftest(args,out):
    rng=np.random.default_rng(123); n=48; ages=np.repeat([45,55,65,80],12); y=rng.integers(0,2,300); groups=np.repeat(['Active_TSS','Bivalent','PRC2_Strong'],100); r=np.repeat([.0004,.001,.002],100)
    e=.5-.48*np.exp(-2*r[:,None]*(ages-45)); x=np.clip(np.where(y[:,None]==1,1-e,e)+rng.normal(0,.005,(300,n)),0,1).astype(np.float32)
    m=pd.DataFrame({'Age':ages,'ExactAge':ages,'Sample':[f'd{i}' for i in range(n)]}); run(x,m,np.array([f'cg{i}' for i in range(300)]),groups,args,out,{'synthetic':True})
    assert np.isclose(metrics(np.array([0.,1.]),np.array([0.,1.]),1e-6)['JSD'],0)
    assert np.isclose(binary_metrics(np.array([.1,.9]),np.array([0,1]))['MeanError'],.1)
    print('Synthetic checks passed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',default='data/mesa/GSE56046_methylome_normalized.txt.gz'); p.add_argument('--metadata',default='data/mesa/GSE56046_series_matrix.txt.gz'); p.add_argument('--scale',choices=['m','beta'],default='m',help='Input scale, explicitly set (default follows report)')
    p.add_argument('--out',default='results/aging/GSE56046/regional'); p.add_argument('--ref-age',type=int,default=45); p.add_argument('--bin-width',type=int,default=5); p.add_argument('--reference-fraction',type=float,default=.5); p.add_argument('--seed',type=int,default=42); p.add_argument('--eps',type=float,default=1e-6); p.add_argument('--binary-threshold',type=float,default=.05); p.add_argument('--reference-sd-max',type=float,default=.05); p.add_argument('--chunk-size',type=int,default=2000)
    p.add_argument('--annotation-dir',default='data/mesa/annotation',help='Cache for automatic hg19 annotations'); p.add_argument('--pooled-only',action='store_true',help='Explicitly opt out of regional analysis'); p.add_argument('--probe-states',help='CSV/TSV with probe_id,state and optional chrom (hg19 autosomes)'); p.add_argument('--chromhmm',help='Roadmap E029 15-state hg19 BED or BED.gz'); p.add_argument('--probe-annotation',help='450k hg19 probe coordinate CSV/TSV'); p.add_argument('--probe-id-col',default='probe_id'); p.add_argument('--chrom-col',default='chrom'); p.add_argument('--pos-col',default='position'); p.add_argument('--position-base',type=int,choices=[0,1],default=1)
    p.add_argument('--detection-threshold',type=float,default=None,help='Optional detection p-value cutoff; matching columns required'); p.add_argument('--contamination-quantile',type=float,default=None); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if not (0<args.eps<.5 and 0<args.reference_fraction<1 and 0<args.binary_threshold<.5 and args.bin_width>0 and args.ref_age%args.bin_width==0 and args.reference_sd_max>=0 and args.chunk_size>0): p.error('Invalid analysis parameters')
    if args.probe_states and (args.chromhmm or args.probe_annotation): p.error('Choose one annotation mode')
    if args.detection_threshold is not None and not 0<args.detection_threshold<=1: p.error('Invalid detection threshold')
    if args.contamination_quantile is not None and not 0<args.contamination_quantile<=1: p.error('Invalid contamination quantile')
    if args.self_test:
        # Synthetic outputs go to an isolated temporary folder that is deleted afterwards; --out is never created or
        # written, because it holds real A1 outputs (its donor_manifest.csv is a locked A6 input).
        import tempfile
        with tempfile.TemporaryDirectory(prefix='itoa_a1_selftest_') as tmp:
            selftest(args,Path(tmp))
        return
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    if args.pooled_only:
        if args.chromhmm or args.probe_states or args.probe_annotation: p.error('--pooled-only conflicts with annotation inputs')
    else:
        prepare_region_inputs(args)
    x,m,ids,groups,quality=load(args)
    if not args.pooled_only:
        expected=set(COLORS)-{'All','Other'}
        counts={r:int(np.sum(groups==r)) for r in expected}
        print('Mapped regional probe counts:',counts,flush=True)
        if not all(counts.values()): raise ValueError(f'Missing required chromatin compartments: {counts}. Check build and annotation.')
    run(x,m,ids,groups,args,out,quality)
if __name__=='__main__': main()
