#!/usr/bin/env python3
"""Follow-up to mesa_itoa.py. Run from the same project root, with the original
results and input data available. Python dependencies: numpy pandas scipy
matplotlib statsmodels. Use --self-test for a synthetic smoke test.
All estimates are cross-sectional. Bootstrap conditions on the selected CpGs
and original independent reference/evaluation split; no probe resampling.
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import mesa_itoa as core
import matplotlib.pyplot as plt


def load_previous(folder):
    manifest=json.loads((folder/'run_manifest.json').read_text())
    args=argparse.Namespace(**manifest['arguments'])
    if not args.pooled_only: core.prepare_region_inputs(args)
    x,m,ids,groups,_=core.load(args)
    donors=pd.read_csv(folder/'donor_manifest.csv',dtype={'Sample':str})
    probes=pd.read_csv(folder/'reference_probes.csv',dtype={'probe_id':str})
    if donors.Sample.duplicated().any() or probes.probe_id.duplicated().any(): raise ValueError('Duplicate manifest IDs')
    if set(m.Sample.astype(str))!=set(donors.Sample) or set(ids)!=set(probes.probe_id): raise ValueError('Inputs do not reproduce the original donor/probe universe')
    donors=donors.set_index('Sample').loc[m.Sample.astype(str)].reset_index()
    probes=probes.set_index('probe_id').loc[ids].reset_index()
    if not np.array_equal(groups,probes.Region.to_numpy()): raise ValueError('Region mapping changed')
    ref=np.flatnonzero(donors.Role.eq('reference')); ev=np.flatnonzero(donors.Role.eq('evaluation'))
    if len(ref)+len(ev)!=len(m) or not len(ref) or not len(ev): raise ValueError('Invalid donor roles')
    q=x[:,ref].mean(axis=1,dtype=float)
    if not np.allclose(q,probes.reference_beta,atol=1e-9): raise ValueError('Reference does not reproduce original run')
    return x,donors,probes,ref,ev,args


def design(m,ev,covariates, categorical):
    z=m.iloc[ev].copy(); d=pd.DataFrame({'Age10':(z.ExactAge.astype(float)-45)/10},index=z.index)
    for c in covariates:
        if c not in z: raise ValueError(f'Unknown covariate {c!r}; available: {list(z)}')
        raw=z[c].replace(r'^\s*(?:NA|N/A|unknown|missing|not available|)\s*$',np.nan,regex=True)
        numeric=pd.to_numeric(raw,errors='coerce')
        if c not in categorical and numeric.notna().sum()==raw.notna().sum():
            d[c]=numeric
        else:
            dummy=pd.get_dummies(raw,prefix=c,drop_first=True,dtype=float)
            dummy.loc[raw.isna(),:]=np.nan
            d=pd.concat([d,dummy],axis=1)
            if dummy.shape[1]==0: d.loc[raw.isna(),'Age10']=np.nan
    d=d.replace([np.inf,-np.inf],np.nan).dropna(); d=d.loc[:,d.nunique()>1]
    if 'Age10' not in d: raise ValueError('No age variation after covariate filtering')
    d=sm.add_constant(d,has_constant='add').astype(float)
    if len(d)<=d.shape[1]+2 or np.linalg.matrix_rank(d.to_numpy())<d.shape[1]: raise ValueError('Covariate design is rank deficient or has insufficient donors')
    return d


def regression(df,d,m,label):
    rows=[]; samples=m.loc[d.index,'Sample'].astype(str)
    for keys,g in df.groupby(['Region','Class'],sort=False):
        g=g.set_index('Sample').reindex(samples)
        for metric in [c for c in g if c not in ('Region','Class','Age','ExactAge','N_probes') and pd.api.types.is_numeric_dtype(g[c])]:
            v=g[metric].to_numpy(float); keep=np.isfinite(v); a=d.to_numpy()[keep]
            if keep.sum()<=a.shape[1]+2 or np.linalg.matrix_rank(a)<a.shape[1]: continue
            fit=sm.OLS(v[keep],a).fit(cov_type='HC3'); k=list(d).index('Age10'); ci=fit.conf_int()[k]
            rows.append(dict(Model=label,Region=keys[0],Class=keys[1],Metric=metric,N=int(keep.sum()),Slope_per_decade=fit.params[k],CI_low=ci[0],CI_high=ci[1],P=fit.pvalues[k]))
    return rows


def binary_classes(x,m,probes,ev):
    rows=[]; selected=probes.binary_reference.astype(str).str.lower().isin(['true','1']); y=probes.ideal_state.to_numpy(float)
    for region in sorted(set(probes.Region)-{'Other'}):
        for state in [0,1]:
            ix=np.flatnonzero((probes.Region==region)&selected&(y==state))
            if not len(ix): continue
            for i in ev:
                b=core.binary_metrics(x[ix,i],y[ix]); rows.append(dict(Region=region,Class='Methylated' if state else 'Unmethylated',Sample=str(m.Sample.iloc[i]),Age=int(m.Age.iloc[i]),N_probes=len(ix),**b))
    return pd.DataFrame(rows)


def site_slopes(x,m,probes,d,out):
    # Frisch-Waugh-Lovell: residualize age against other design terms once.
    a=d.Age10.to_numpy(); z=d.drop(columns='Age10').to_numpy(); ar=a-z@np.linalg.lstsq(z,a,rcond=None)[0]; w=ar/(ar@ar)
    selected=probes.binary_reference.astype(str).str.lower().isin(['true','1']).to_numpy(); y=probes.ideal_state.to_numpy(float); ix=np.flatnonzero(selected & (probes.Region!='Other').to_numpy()); rows=[]
    for block in np.array_split(ix,max(1,(len(ix)+1999)//2000)):
        if not len(block): continue
        p=x[np.ix_(block,d.index.to_numpy())].astype(float); e=np.where(y[block,None]==1,1-p,p); slopes=e@w
        g=probes.iloc[block][['probe_id','Region','reference_beta','ideal_state']].copy(); g['ErrorSlope_per_decade']=slopes; rows.append(g)
    if not rows: raise ValueError('No binary-reference CpGs')
    result=pd.concat(rows,ignore_index=True); result.to_csv(out/'per_cpg_error_slopes.csv',index=False)
    result['Class']=np.where(result.ideal_state==1,'Methylated','Unmethylated')
    summary=result.groupby(['Region','Class']).ErrorSlope_per_decade.agg(N='size',Mean='mean',Median='median',SD='std',PositiveFraction=lambda a:(a>0).mean(),Q05=lambda a:a.quantile(.05),Q95=lambda a:a.quantile(.95)).reset_index(); summary.to_csv(out/'per_cpg_slope_summary.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,(cls,g) in zip(axs,result.groupby('Class')):
        labels=[]; data=[]
        for r,v in g.groupby('Region'): labels.append(r); data.append(v.ErrorSlope_per_decade.to_numpy()*100)
        ax.boxplot(data,showfliers=False); ax.set_xticks(range(1,len(labels)+1),labels,rotation=25,ha='right'); ax.axhline(0,color='gray',lw=.8); ax.set_title(cls); ax.set_ylabel('Mismatch slope (percentage points/decade)')
    fig.tight_layout(); core.savefig(fig,out,'09_site_slope_distributions')


def boot_metrics(p,q,refvar,nref,eps):
    # p is probe x donor, q is resampled reference mean. Raw decomposition exact.
    mu=p.mean(axis=1); v=p.var(axis=1); drift=np.mean((mu-q)**2); disp=v.mean(); total=drift+disp
    # Finite-sample correction under independent, identically distributed donors within groups.
    unbiased_disp=disp*p.shape[1]/(p.shape[1]-1)
    corrected=drift-unbiased_disp/p.shape[1]-refvar/nref
    h=core.entropy(p); hmu=core.entropy(mu); rq=np.clip(q,eps,1-eps); mid=(p+q[:,None])/2
    fkl=core.kl(q[:,None],np.clip(p,eps,1-eps)).mean(); js=(core.entropy(mid)-.5*(h+core.entropy(q)[:,None])).mean()
    revdrift=core.kl(mu,rq).mean(); het=(hmu-h.mean(axis=1)).mean()
    mse=np.mean((p-q[:,None])**2,axis=0)
    with np.errstate(divide="ignore",invalid="ignore"):
        distortion_db=float(np.mean(10*np.log10(mse))); sdr=core.db(np.mean((q-.5)**2))-distortion_db
    return dict(TotalDistortion=total,SystematicDrift=drift,InterIndividualDispersion=disp,CorrectedDrift=corrected,UnbiasedDispersion=unbiased_disp,ReverseKL=revdrift+het,ReverseKL_Drift=revdrift,DonorHeterogeneity_bits=het,Entropy=h.mean(),ForwardKL=fkl,JSD=js,MAE=np.abs(p-q[:,None]).mean(),Distortion_dB=distortion_db,SDR_dB=sdr)


def bootstrap(x,m,probes,ref,ev,args,opt,out):
    rng=np.random.default_rng(opt.seed); ages=m.Age.to_numpy(); bins=sorted(set(ages[ev])); cohorts={a:ev[ages[ev]==a] for a in bins}; n=min(map(len,cohorts.values()))
    if n<3: raise ValueError('Need >=3 evaluation donors per age bin for bootstrap; combine sparse age bins upstream')
    print(f'Equal-n bootstrap: {n} donors per bin; {opt.bootstrap} replicates',flush=True)
    # Shared draws across regions and metrics, with a shared youthful baseline per replicate.
    draws=[(rng.choice(ref,len(ref),replace=True),{a:rng.choice(v,n,replace=True) for a,v in cohorts.items()}) for _ in range(opt.bootstrap)]
    selected=probes.binary_reference.astype(str).str.lower().isin(['true','1']).to_numpy(); y=probes.ideal_state.to_numpy(float); rows=[]; counts=[]; full=[]
    for region in sorted(set(probes.Region)-{'Other'}):
        ix=np.flatnonzero(probes.Region==region); sub=np.sort(rng.choice(ix,min(len(ix),opt.bootstrap_probes or len(ix)),replace=False)); data=x[sub].astype(float)
        # Fixed representative probe subsets; binary subgroups sampled separately so rare states survive.
        classes={}
        for state in [0,1]:
            ci=ix[selected[ix]&(y[ix]==state)]
            if len(ci):
                ci=np.sort(rng.choice(ci,min(len(ci),opt.bootstrap_probes or len(ci)),replace=False)); classes[state]=x[ci].astype(float); counts.append(dict(Region=region,Class=str(state),Available=int(np.sum(selected[ix]&(y[ix]==state))),Used=len(ci)))
        counts.append(dict(Region=region,Class='All',Available=len(ix),Used=len(sub)))
        original_q=data[:,ref].mean(axis=1); original_rv=data[:,ref].var(axis=1,ddof=1).mean()
        for age,jj in cohorts.items():
            full.append(dict(Region=region,Age=age,N_donors=len(jj),N_probes=len(sub),**boot_metrics(data[:,jj],original_q,original_rv,len(ref),args.eps)))
        for b,(rr,dd) in enumerate(draws):
            rp=data[:,rr]; q=rp.mean(axis=1); rv=rp.var(axis=1,ddof=1).mean(); base=None
            for age in bins:
                jj=dd[age]; v=boot_metrics(data[:,jj],q,rv,len(rr),args.eps)
                if base is None: base=v.copy()
                v.update({'Delta_'+k:v[k]-base[k] for k in base}); rows.append(dict(Replicate=b,Region=region,Class='All',Age=age,**v))
                for state,mat in classes.items():
                    # Keep original binary assignments fixed; reference resampling does not reselect sites.
                    p=mat[:,jj]; e=1-p if state else p; mu=e.mean(axis=0); var=e.var(axis=0); dist=(e*e).mean(axis=0)
                    rows.append(dict(Replicate=b,Region=region,Class='Methylated' if state else 'Unmethylated',Age=age,MeanBeta=p.mean(),MeanError=mu.mean(),AcrossCpGErrorVariance=var.mean(),IdealDistortion=dist.mean(),WithinSiteVariance=(e*(1-e)).mean()))
        print('Bootstrap finished:',region,flush=True)
    pd.DataFrame(full).to_csv(out/'full_cohort_matched_probe_metrics.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'bootstrap_probe_counts.csv',index=False)
    raw=pd.DataFrame(rows); raw.to_csv(out/'bootstrap_replicates.csv',index=False)
    long=raw.melt(id_vars=['Replicate','Region','Class','Age'],var_name='Metric',value_name='Value').dropna(subset=['Value']); summary=long.groupby(['Region','Class','Age','Metric']).Value.agg(Estimate='mean',Low=lambda a:a.quantile(.025),High=lambda a:a.quantile(.975)).reset_index(); summary.to_csv(out/'bootstrap_intervals.csv',index=False)
    return summary


def plot_intervals(s,metrics,out,name,cls='All'):
    fig,axs=plt.subplots((len(metrics)+2)//3,3,figsize=(12,3.4*((len(metrics)+2)//3)),squeeze=False)
    for ax,(key,title) in zip(axs.flat,metrics):
        for region,g in s[(s.Class==cls)&(s.Metric==key)].groupby('Region'):
            g=g.sort_values('Age'); a=g.Age.to_numpy(float); v=g.Estimate.to_numpy(float); lo=g.Low.to_numpy(float); hi=g.High.to_numpy(float); color=core.COLORS.get(region)
            ax.plot(a,v,'o-',ms=3,color=color,label=region); ax.fill_between(a,lo,hi,color=color,alpha=.13)
        ax.set(title=title,xlabel='Age bracket'); ax.grid(alpha=.15)
    for ax in list(axs.flat)[len(metrics):]: ax.set_visible(False)
    h,l=axs.flat[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=5,frameon=False); fig.tight_layout(rect=(0,0,1,.91)); core.savefig(fig,out,name)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--previous',default='results/aging/GSE56046/regional'); p.add_argument('--out',default='results/aging/GSE56046/followup'); p.add_argument('--covariates',nargs='*',default=None,help='Exact metadata column names; quote names with spaces. Default: discover common fields; see manifest.'); p.add_argument('--categorical',nargs='*',default=[]); p.add_argument('--bootstrap',type=int,default=100); p.add_argument('--bootstrap-probes',type=int,default=1000,help='Fixed random probes per region/class for bootstrap; 0 uses all, expensive'); p.add_argument('--seed',type=int,default=2026); p.add_argument('--self-test',action='store_true'); opt=p.parse_args()
    if opt.self_test:   # synthetic outputs: an isolated temporary folder removed at exit; --out (real A1 outputs) is never touched
        import atexit, shutil, tempfile
        out=Path(tempfile.mkdtemp(prefix='itoa_a1_followup_selftest_')); atexit.register(shutil.rmtree,out,True)
    else:
        out=Path(opt.out); out.mkdir(parents=True,exist_ok=True)
    if opt.bootstrap<20 or opt.bootstrap_probes<0: p.error('Require >=20 bootstrap replicates and nonnegative probe count')
    if opt.self_test:
        rng=np.random.default_rng(42); ages=np.repeat([45,55,65,80],16); n=len(ages); groups=np.repeat(['PRC2_Strong','Bivalent','Active_TSS'],100); y=np.tile([0,1],150); e=.025+(ages-45)[None,:]*np.repeat([.0004,.0002,.0001],100)[:,None]+rng.normal(0,.003,(300,n)); x=np.clip(np.where(y[:,None],1-e,e),0,1); m=pd.DataFrame(dict(Sample=[f'd{i}' for i in range(n)],Age=ages,ExactAge=ages,sex=np.tile(['F','M'],n//2))); ref=np.arange(8); ev=np.arange(8,n); q=x[:,ref].mean(axis=1); probes=pd.DataFrame(dict(probe_id=[f'cg{i}' for i in range(300)],Region=groups,reference_beta=q,binary_reference=True,ideal_state=y)); args=argparse.Namespace(eps=1e-6); donor=pd.DataFrame([dict(Region=r,Sample=m.Sample.iloc[i],**core.metrics(x[groups==r,i],q[groups==r],args.eps)) for r in np.unique(groups) for i in ev])
    else:
        folder=Path(opt.previous); x,m,probes,ref,ev,args=load_previous(folder); donor=pd.read_csv(folder/'donor_metrics.csv',dtype={'Sample':str}); donor=donor[donor.Region!='All'].copy()
    donor['Class']='All'; binary=binary_classes(x,m,probes,ev); binary.to_csv(out/'binary_metrics_by_state.csv',index=False)
    candidates={'sex','gender','race','race/ethnicity','ethnicity','batch','plate','chip','site','study site','smoking','smoking status','bcell','tcell','nkcell','neutro'}
    cov=opt.covariates if opt.covariates is not None else [c for c in m if c.lower() in candidates and m[c].nunique(dropna=True)>1]
    print('Available metadata:',list(m),'\nSelected covariates:',cov,flush=True)
    if not cov: warnings.warn('No covariates selected: results are age-only, not adjusted')
    cat=set(opt.categorical)|{c for c in cov if c.lower() in {'sex','gender','race','race/ethnicity','ethnicity','batch','plate','chip','site','study site','smoking','smoking status'}}
    d=design(m,ev,cov,cat); d0=design(m,d.index.to_numpy(),[],set()); frames=[donor,binary]; rr=[]
    for f in frames:
        rr+=regression(f,d0,m,'Age_only_same_donors')
        if cov: rr+=regression(f,d,m,'Covariate_adjusted')
    reg=pd.DataFrame(rr); reg['FDR_BH']=np.nan
    for _,g in reg.groupby(['Model','Class']):
        ix=g.index[g.P.notna()]; reg.loc[ix,'FDR_BH']=multipletests(reg.loc[ix,'P'],method='fdr_bh')[1] if len(ix) else []
    reg.to_csv(out/'age_regression_HC3.csv',index=False); m.loc[d.index].to_csv(out/'regression_donors.csv',index=False); site_slopes(x,m,probes,d,out)
    s=bootstrap(x,m,probes,ref,ev,args,opt,out)
    plot_intervals(s,[(k,k.replace('Delta_','Change: ')) for k in ['Delta_Entropy','Delta_ForwardKL','Delta_JSD','Delta_MAE','Delta_Distortion_dB','Delta_SDR_dB'] ],out,'06_relative_bootstrap')
    plot_intervals(s,[(k,k) for k in ['TotalDistortion','SystematicDrift','InterIndividualDispersion','CorrectedDrift','ReverseKL_Drift','DonorHeterogeneity_bits']],out,'07_cohort_bootstrap')
    for cls in ['Methylated','Unmethylated']:
        plot_intervals(s,[(k,k) for k in ['MeanBeta','MeanError','AcrossCpGErrorVariance','IdealDistortion','WithinSiteVariance']],out,'08_'+cls.lower(),cls)
    (out/'followup_manifest.json').write_text(json.dumps(dict(options=vars(opt),covariates=cov,categorical=sorted(cat),regression_n=len(d),evaluation_n=len(ev),design_columns=list(d),notes=['HC3 donor-level cross-sectional slopes; reference treated as fixed for regression.','Age-only comparison uses same complete covariate cases.','Bootstrap resamples independent youthful reference donors and equal numbers of evaluation donors per age group with replacement; shared draws across regions.','Percentile intervals and replicate means are descriptive, conditional on fixed original split and fixed probe subsets, not covariate adjusted.','Corrected drift subtracts estimated sampling variance of evaluation and reference means; can be negative.','Per-CpG slopes are descriptive, not tests of individual loci.','Binary classes fixed from original training reference; no re-selection in bootstrap.','No causal, longitudinal or mechanistic inference.']),indent=2)); print('Done:',out)

if __name__=='__main__': main()
