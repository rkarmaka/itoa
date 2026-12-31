"""Lightweight array-only ITOA analysis. No raw normalization or network calls."""
import argparse,csv,gzip,itertools,json,re,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def ent(p): return -(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2)
def kl(p,q): return (xlogy(p,p)-xlogy(p,q)+xlogy(1-p,1-p)-xlogy(1-p,1-q))/np.log(2)
def db(p): return 10*np.log10(p) if p>0 else -np.inf

def metrics(p,q,eps=1e-6):
    d=np.mean((p-q)**2); h=ent(p).mean()
    return dict(MSE=d,MAE=np.abs(p-q).mean(),Entropy=h,JSD=np.mean(ent((p+q)/2)-(ent(p)+ent(q))/2),ForwardKL=kl(q,np.clip(p,eps,1-eps)).mean(),ReverseKL=kl(p,np.clip(q,eps,1-eps)).mean(),Distortion_dB=db(d),SDR_dB=db(np.mean((q-.5)**2))-db(d))

def binary(p,y):
    e=np.abs(p-y); m=e.mean(); v=e.var(); d=(e**2).mean(); w=(e*(1-e)).mean()
    assert np.isclose(m,d+w,atol=1e-12) and np.isclose(d,m*m+v,atol=1e-12)
    with np.errstate(divide='ignore'): b=-np.log2(1-e).mean()
    return dict(MeanError=m,ErrorVariance=v,IdealDistortion=d,MolecularVariance=w,IdealBCE=b,IdealSDR_dB=-db(4*d),IdealEntropy=ent(e).mean())

def read_geo(path):
    fields={}; chars=[]
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path)) as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'): break
            if not line.startswith('!Sample_'): continue
            a=next(csv.reader([line],delimiter='\t')); k=a[0][8:].lower(); vals=a[1:]
            if k.startswith('characteristics'): chars.append(vals)
            else: fields[k]=vals
    if 'geo_accession' not in fields: raise ValueError('Not a GEO series matrix metadata file')
    n=len(fields['geo_accession']); d=pd.DataFrame({k:v for k,v in fields.items() if len(v)==n})
    for row in chars:
        if len(row)!=n: continue
        for i,v in enumerate(row):
            if ':' in v:
                k,z=v.split(':',1); k=k.strip().lower(); d.loc[i,'char_'+k]=z.strip()
    return d.fillna('')

def aliases(s):
    s=str(s).strip(); a={s,s.replace('.','_'),s.replace('_','.')}; a.update(re.findall(r'GSM\d+',s)); a.update(re.findall(r'\d{10,}_R\d+C\d+',s.replace('.','_'))); return a

def load_beta(path):
    sep='\t' if re.search(r'\.(tsv|txt)(\.gz)?$',str(path),re.I) else ','
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path)) as f: header=next(csv.reader(f,delimiter=sep))
    if len(set(header[1:]))!=len(header[1:]): raise ValueError('Duplicate matrix column names')
    b=pd.read_csv(path,sep=sep,index_col=0); b.index=b.index.astype(str); b.columns=b.columns.astype(str)
    if b.index.has_duplicates: raise ValueError('Duplicate matrix row IDs')
    return b

def map_geo(b,d):
    lookup={}
    for i,row in d.iterrows():
        for key in ['geo_accession','title','description']:
            for a in aliases(row.get(key,''))-{''}: lookup.setdefault(a,set()).add(i)
    def match(labels):
        result={}
        for c in labels:
            hits=set().union(*(lookup.get(a,set()) for a in aliases(c)))
            if len(hits)==1: result[c]=hits.pop()
        return result
    cols=match(b.columns); rows=match(b.index)
    if len(rows)>len(cols): b=b.T; cols=rows
    if len(cols)!=b.shape[1] or len(set(cols.values()))!=len(cols):
        raise ValueError(f'Matrix-to-GEO mapping incomplete/ambiguous ({len(cols)}/{b.shape[1]}). Supply --sample-map CSV with matrix_id,gsm. Matrix columns: {list(b.columns[:10])}')
    d=d.loc[list(cols.values())].copy(); d['matrix_id']=list(cols); return b,d

def get_input(root,pattern):
    hits=sorted(root.rglob(pattern));
    if len(hits)!=1: raise ValueError(f'Expected exactly one {pattern} under {root}; found {hits}. Supply explicit file path.')
    return hits[0]

def welch(a,b):
    a=np.asarray(a); b=np.asarray(b); delta=b.mean()-a.mean()
    if min(len(a),len(b))<2: return delta,np.nan,np.nan
    x=a.var(ddof=1)/len(a); y=b.var(ddof=1)/len(b); se=np.sqrt(x+y)
    if se==0: return delta,np.nan,np.nan
    df=(x+y)**2/(x*x/(len(a)-1)+y*y/(len(b)-1)); w=t.ppf(.975,df)*se
    return delta,delta-w,delta+w

def summarize_effect(a,b,paired):
    if paired:
        a,b=a.align(b,join='inner'); v=(b-a).to_numpy(); n=len(v)
        if not n: return np.nan,np.nan,np.nan,0,0
        m=v.mean(); w=t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
        return m,m-w,m+w,n,n
    return (*welch(a,b),len(a),len(b))

def qc(b,opt,out):
    b=b.apply(pd.to_numeric,errors='raise'); arr=b.to_numpy(float); invalid=(arr<0)|(arr>1)|np.isinf(arr)
    if invalid.any(): raise ValueError('Non-beta values outside [0,1]; do not silently transform')
    n0=len(b); pd.DataFrame({'matrix_id':b.columns,'missing_fraction':b.isna().mean().values,'mean_beta':b.mean().values}).to_csv(out/'sample_qc.csv',index=False)
    if opt.probe_mask:
        mask=pd.read_csv(opt.probe_mask,dtype=str); required={'probe_id','chrom','pass_qc'}
        if not required<=set(mask): raise ValueError('Mask needs probe_id,chrom,pass_qc')
        if mask.probe_id.duplicated().any(): raise ValueError('Duplicate mask probe IDs')
        autos=mask.chrom.str.replace('chr','',regex=False).isin([str(i) for i in range(1,20)]); ok=mask.pass_qc.str.lower().isin(['true','1','yes']); b=b.loc[b.index.isin(mask.loc[autos&ok,'probe_id'])]
    elif not opt.exploratory_unmasked: raise ValueError('Provide validated mouse probe mask or explicitly use --exploratory-unmasked (not publication QC)')
    # Author normalized missing values are respected. Optional external detection matrix.
    if opt.detection:
        p=load_beta(opt.detection); p=p.reindex(index=b.index,columns=b.columns).apply(pd.to_numeric,errors='raise'); b=b.loc[((p>=0)&(p<=.01)).all(axis=1)]
    nmask=len(b); b=b.dropna(axis=0,how='any');
    if len(b)<opt.min_probes: raise ValueError(f'Only {len(b)} complete probes; verify mask/IDs')
    (out/'qc_summary.json').write_text(json.dumps(dict(input_probes=n0,after_mask_detection=nmask,complete_probes=len(b),samples=b.shape[1],mask=str(opt.probe_mask),detection=str(opt.detection),exploratory_unmasked=not bool(opt.probe_mask),raw_intensity_QC=False,notes='No automatic sample removal; no renormalization; mask provenance must be verified by user.'),indent=2))
    b.corr().to_csv(out/'sample_correlations.csv')
    return b

def pca(b,d,out):
    x=b.to_numpy(float); x=x-x.mean(axis=1,keepdims=True); gram=x.T@x; vals,v=np.linalg.eigh(gram); order=np.argsort(vals)[::-1][:2]; z=v[:,order]*np.sqrt(np.maximum(vals[order],0)); p=pd.DataFrame(z,index=b.columns,columns=['PC1','PC2']); p=p.join(d.set_index('matrix_id')[['group','stratum']]); p.to_csv(out/'pca.csv'); fig,ax=plt.subplots(figsize=(7,5))
    for g,f in p.groupby('group'): ax.scatter(f.PC1,f.PC2,label=g,s=16,alpha=.7)
    ax.legend(fontsize=7); ax.set(xlabel='PC1',ylabel='PC2',title='Descriptive PCA (all selected samples)'); fig.tight_layout(); fig.savefig(out/'qc_pca.png',dpi=160); plt.close(fig)

def run(b,d,opt,out):
    # Explicit strata: one tissue/protocol-compatible reference and comparison set.
    req={'matrix_id','stratum','group','unit'}
    if not req<=set(d): raise ValueError(f'Manifest requires {req}')
    d=d.fillna(''); d=d[d.group!='exclude'].copy();
    if d.matrix_id.duplicated().any() or (d[list(req)]=='').any().any(): raise ValueError('Missing or duplicate manifest IDs')
    if not set(d.matrix_id)<=set(b.columns): raise ValueError('Manifest sample IDs absent from matrix')
    if d.duplicated(['stratum','group','unit']).any(): raise ValueError('Multiple samples per biological unit/group: aggregate verified technical replicates first')
    if opt.splits<1: raise ValueError('Require at least one reference split')
    b=qc(b.loc[:,d.matrix_id],opt,out); d.to_csv(out/'sample_manifest.csv',index=False); pca(b,d,out)
    allrows=[]; effects=[]; decom=[]; refs=[]; skips=[]
    for stratum,m in d.groupby('stratum'):
        young=m[m.group=='Y']; old=m[m.group=='A']; treatments=[g for g in m.group.unique() if g not in ['Y','A'] and not g.startswith('Y_')];
        if len(young)<3 or len(old)<2 or not treatments: skips.append(stratum); continue
        if set(young.unit)&set(old.unit): raise ValueError('Young and old units overlap; check manifest')
        ny=len(young); nr=max(2,ny//2); rng=np.random.default_rng(opt.seed)
        if math.comb(ny,nr)<=10000:
            choices=list(itertools.combinations(sorted(young.matrix_id),nr)); rng.shuffle(choices); choices=choices[:opt.splits]
        else:
            chosen=set(); choices=[]
            while len(choices)<min(opt.splits,math.comb(ny,nr)):
                ids=tuple(sorted(rng.choice(young.matrix_id,nr,replace=False)))
                if ids not in chosen: chosen.add(ids); choices.append(ids)
        x=b.loc[:,m.matrix_id];
        for split,ids in enumerate(choices):
            ref=x.loc[:,list(ids)].to_numpy(); q=ref.mean(axis=1); sd=ref.std(axis=1,ddof=1); ref_units=set(young[young.matrix_id.isin(ids)].unit)
            # Exclude reference-derived young treatments when source replicate labels are shared.
            ev=m[~m.matrix_id.isin(ids)&~(m.group.str.startswith('Y_')&m.unit.isin(ref_units))]; refs.append(dict(stratum=stratum,split=split,reference_ids=';'.join(ids),n_ref=nr))
            masks={'Unmethylated':(q<=.05)&(sd<=.05),'Methylated':(q>=.95)&(sd<=.05)}; rows=[]
            for z in ev.itertuples():
                p=x[z.matrix_id].to_numpy(); base=dict(stratum=stratum,split=split,group=z.group,unit=z.unit,matrix_id=z.matrix_id)
                rows.append(dict(**base,subset='All',n_probes=len(p),**metrics(p,q)))
                for name,keep in masks.items():
                    if keep.sum()>=10: rows.append(dict(**base,subset=name,n_probes=int(keep.sum()),**binary(p[keep],(q[keep]>=.95).astype(float))))
            allrows.extend(rows); f=pd.DataFrame(rows)
            for subset,g in f.groupby('subset'):
                for metric in (['MSE','JSD','Entropy','MAE','ForwardKL','ReverseKL','SDR_dB'] if subset=='All' else ['MeanError','ErrorVariance','IdealDistortion','MolecularVariance','IdealBCE','IdealEntropy']):
                    for target in treatments+[g for g in ev.group.unique() if g.startswith('Y_')]:
                        ctrl='Y' if target.startswith('Y_') else 'A'; a=g[g.group==ctrl].set_index('unit')[metric].replace([np.inf,-np.inf],np.nan).dropna(); v=g[g.group==target].set_index('unit')[metric].replace([np.inf,-np.inf],np.nan).dropna(); y=g[g.group=='Y'][metric].replace([np.inf,-np.inf],np.nan).dropna(); oldv=g[g.group=='A'][metric].replace([np.inf,-np.inf],np.nan).dropna()
                        if not len(a) or not len(v): continue
                        # Without verified pairing, no inferential treatment CI for chemical cultures.
                        delta,lo,hi,na,nt=summarize_effect(a,v,opt.paired)
                        if not opt.paired and set(a.index)&set(v.index): lo=hi=np.nan
                        if opt.descriptive_only: lo=hi=np.nan
                        age,al,ah=welch(y,oldv) if len(y) and len(oldv) else (np.nan,)*3
                        if opt.descriptive_only: al=ah=np.nan
                        ratio=-delta/age if ctrl=='A' and metric in ['MSE','JSD','MAE','ForwardKL','ReverseKL','MeanError','IdealDistortion'] and al>0 else np.nan
                        effects.append(dict(stratum=stratum,split=split,subset=subset,metric=metric,target=target,control=ctrl,n_control=na,n_treated=nt,change=delta,CI_low=lo,CI_high=hi,age_change=age,age_CI_low=al,age_CI_high=ah,reversal_fraction=ratio))
            for group,g in ev.groupby('group'):
                if len(g)<2: continue
                p=x.loc[:,g.matrix_id].to_numpy(); mu=p.mean(axis=1); v=p.var(axis=1,ddof=0).mean(); drift=((mu-q)**2).mean(); vh=p.var(axis=1,ddof=1).mean(); rv=ref.var(axis=1,ddof=1).mean(); rq=np.clip(q,1e-6,1-1e-6); info=(ent(mu)-ent(p).mean(axis=1)).mean(); rd=kl(mu,rq).mean()
                decom.append(dict(stratum=stratum,split=split,group=group,n=len(g),Total=drift+v,Drift=drift,Dispersion=v,CorrectedDrift=drift-vh/len(g)-rv/nr,UnbiasedDispersion=vh,ReverseKL=rd+info,KLDrift=rd,InformationHeterogeneity=info))
    if not allrows: raise ValueError(f'No usable strata; skipped {skips}')
    f=pd.DataFrame(allrows); e=pd.DataFrame(effects); f.to_csv(out/'sample_metrics.csv',index=False); e.to_csv(out/'reference_split_effects.csv',index=False); pd.DataFrame(refs).to_csv(out/'reference_splits.csv',index=False); pd.DataFrame(decom).to_csv(out/'cohort_decomposition.csv',index=False)
    primary=e[e.split==0]; primary.to_csv(out/'primary_effects.csv',index=False); keys=['stratum','subset','metric','target','control']; e.groupby(keys).change.agg(splits='size',median='median',minimum='min',maximum='max',fraction_negative=lambda x:(x<0).mean()).reset_index().to_csv(out/'split_sensitivity.csv',index=False)
    for metric in ['MSE','JSD','Entropy','SDR_dB','MeanError','ErrorVariance']:
        if metric not in f: continue
        z=f[(f.split==0)&f[metric].notna()];
        if z.empty: continue
        groups=list(z.groupby(['stratum','subset','group'])); fig,ax=plt.subplots(figsize=(max(8,len(groups)*.48),4.8)); labels=[]
        for i,(key,g) in enumerate(groups):
            vals=g[metric].replace([np.inf,-np.inf],np.nan).dropna(); ax.scatter(i+np.linspace(-.12,.12,len(vals)),vals,s=22); ax.plot([i-.2,i+.2],[vals.mean()]*2,color='black'); labels.append('/'.join(key))
        ax.set_xticks(range(len(labels)),labels,rotation=65,ha='right',fontsize=7); ax.set_ylabel(metric); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=180); fig.savefig(out/f'{metric}.pdf'); plt.close(fig)
    text=['# First-pass array ITOA','',f'QC probes: {len(b)}. Reference splits: up to {opt.splits}. Skipped strata: {skips}.','', 'Primary split fixed by seed; intervals conditional on reference, not adjusted for multiple comparisons. Split sensitivity is descriptive, not independent replication.', 'No raw-array intensity QC, functional or historical information inference. Regional annotation not implemented in this first pass. Probe mask/detection status is in qc_summary.json. Doxycycline-only effects and age/sex/batch adjustment are not estimated.',f'Paired inference: {opt.paired}; descriptive only: {opt.descriptive_only}.','', '## Primary treatment effects']
    for z in primary[(primary.subset=='All')&primary.metric.isin(['MSE','JSD','Entropy'])].itertuples(): text.append(f'- {z.stratum} {z.target} vs {z.control}: {z.metric} change {z.change:.6g}; conditional CI [{z.CI_low:.6g}, {z.CI_high:.6g}]; n={z.n_control}/{z.n_treated}.')
    (out/'SUMMARY.md').write_text('\n'.join(text)); (out/'run_manifest.json').write_text(json.dumps(vars(opt),default=str,indent=2)); print('Finished',out)

def parser(accession):
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data')); p.add_argument('--beta',type=Path); p.add_argument('--geo',type=Path); p.add_argument('--manifest',type=Path,help='Reviewed CSV: matrix_id,stratum,group,unit. Y/A/other treatment labels; exclude to omit.'); p.add_argument('--sample-map',type=Path); p.add_argument('--probe-mask',type=Path); p.add_argument('--detection',type=Path); p.add_argument('--exploratory-unmasked',action='store_true'); p.add_argument('--out',type=Path,default=Path('itoa_'+accession+'_results')); p.add_argument('--splits',type=int,default=10); p.add_argument('--seed',type=int,default=42); p.add_argument('--min-probes',type=int,default=1000); p.add_argument('--paired',action='store_true',help='Only if same biological source explicitly confirmed'); p.add_argument('--descriptive-only',action='store_true'); p.add_argument('--prepare',action='store_true',help='Export proposed manifest and stop'); return p

def inputs(opt,acc,beta_pattern):
    b=load_beta(opt.beta or get_input(opt.data,beta_pattern));
    if opt.manifest:
        d=pd.read_csv(opt.manifest,dtype=str).fillna('')
        if set(d.matrix_id)<=set(b.index) and not set(d.matrix_id)<=set(b.columns): b=b.T
        return b,d
    d=read_geo(opt.geo or get_input(opt.data,acc+'*series_matrix.txt.gz'))
    if opt.sample_map:
        s=pd.read_csv(opt.sample_map,dtype=str); s=s.merge(d,left_on='gsm',right_on='geo_accession',validate='one_to_one');
        if set(s.matrix_id)==set(b.index): b=b.T
        if set(s.matrix_id)!=set(b.columns): raise ValueError('Sample map does not cover matrix columns')
        return b,s
    try: return map_geo(b,d)
    except ValueError:
        opt.out.mkdir(parents=True,exist_ok=True); d.to_csv(opt.out/'geo_metadata_unmapped.csv',index=False); pd.DataFrame({'matrix_id':b.columns}).to_csv(opt.out/'matrix_columns.csv',index=False); raise
