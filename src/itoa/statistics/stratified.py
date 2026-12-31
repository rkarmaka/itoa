"""Shared-reference, stratified equal-count sensitivity bootstrap.

One observation per independent biological donor. Fixed probe subsets and binary
assignments. This is a sample-size sensitivity analysis, not the primary cohort.
"""
import numpy as np
import pandas as pd
from ..core import cohort, entropy, forward_kl, jsd, mae, distortion, sdr, power_db, molecular, regularize


def cohort_statistics(p, reference_draw, epsilon):
    q=reference_draw.mean(0); rq,_=regularize(q,epsilon); pp,_=regularize(p,epsilon)
    c=cohort(p,q); info=cohort(p,rq)
    c['reverse_kl_total']=info['reverse_kl_total']; c['reverse_kl_mean']=info['reverse_kl_mean']
    c['sample_dispersion']=p.var(0,ddof=1).mean()
    c['corrected_drift']=c['drift']-c['sample_dispersion']/len(p)-reference_draw.var(0,ddof=1).mean()/len(reference_draw)
    c.update(entropy=entropy(p).mean(),forward_kl=forward_kl(q,pp).mean(),jsd=jsd(p,q).mean(),mae=mae(p,q).mean(),
             distortion_db=power_db(distortion(p,q)).mean(),sdr_db=sdr(p,q).mean())
    return c


def stratified_reference_bootstrap(data, reference, *, group_by, cohort_by,
                                   replicates=100, max_features=1000, seed=2026, epsilon=1e-6, exclude_regions=('Other',)):
    if not np.array_equal(data.features.index,reference.feature_ids): raise ValueError('Reference feature alignment differs')
    if data.samples.replicate_id.duplicated().any(): raise ValueError('Require independent biological donors')
    if data.coverage is not None: raise ValueError('Count data require a coverage-aware estimator, not the array statistical interface')
    if not np.isfinite(data.beta).all(): raise ValueError('Array statistics require complete finite feature support')
    if replicates<2 or max_features<1: raise ValueError('Invalid bootstrap settings')
    ref=data.samples.index.get_indexer(reference.sample_ids); ev=data.samples.index.get_indexer(reference.evaluation_ids)
    if len(ref)<2 or np.any(ref<0) or np.any(ev<0) or set(ref)&set(ev): raise ValueError('Invalid independent donor split')
    labels=data.samples[cohort_by].to_numpy(); cohorts={a:ev[labels[ev]==a] for a in sorted(set(labels[ev]))}
    n=min(map(len,cohorts.values()))
    if n<3: raise ValueError('Need at least three donors per stratum')
    rng=np.random.default_rng(seed)
    draws=[(rng.choice(ref,len(ref),replace=True),{a:rng.choice(ix,n,replace=True) for a,ix in cohorts.items()}) for _ in range(replicates)]
    rows=[]; full=[]; probes=[]
    for region in sorted(set(data.features[group_by])-set(exclude_regions)):
        ix=np.flatnonzero(data.features[group_by].eq(region)); sub=np.sort(rng.choice(ix,min(len(ix),max_features),replace=False))
        matrix=np.asarray(data.beta[:,sub],float); classes={}
        for state in [0,1]:
            ci=ix[reference.ideal[ix]==state]
            if len(ci):
                selected=np.sort(rng.choice(ci,min(len(ci),max_features),replace=False)); classes[state]=np.asarray(data.beta[:,selected],float)
                probes.extend({'region':region,'reference_state':str(state),'cpg_id':data.features.index[j]} for j in selected)
        probes.extend({'region':region,'reference_state':'All','cpg_id':data.features.index[j]} for j in sub)
        for age,indices in cohorts.items():
            full.append(dict(region=region,cohort=age,n_donors=len(indices),n_cpg=len(sub),**cohort_statistics(matrix[indices],matrix[ref],epsilon)))
        for b,(rr,cohort_draws) in enumerate(draws):
            baseline=None
            for age,indices in cohort_draws.items():
                c=cohort_statistics(matrix[indices],matrix[rr],epsilon)
                if not np.isfinite(list(c.values())).all():
                    raise ValueError('Nonfinite bootstrap statistics: exact boundary dB outcomes cannot support percentile intervals; no implicit flooring or dropped draws is allowed')
                if baseline is None: baseline=c.copy()
                c.update({'delta_'+k:c[k]-baseline[k] for k in baseline})
                rows.append(dict(replicate=b,region=region,reference_state='All',cohort=age,**c))
                for state,mat in classes.items():
                    p=mat[indices]; metrics=molecular(p,np.full(p.shape[1],state))
                    metrics={k:np.mean(v) for k,v in metrics.items()}
                    rows.append(dict(replicate=b,region=region,reference_state='Methylated' if state else 'Unmethylated',cohort=age,mean_beta=p.mean(),**metrics))
    raw=pd.DataFrame(rows); full=pd.DataFrame(full)
    long=raw.melt(id_vars=['replicate','region','reference_state','cohort'],var_name='metric',value_name='value').dropna(subset=['value'])
    intervals=long.groupby(['region','reference_state','cohort','metric']).value.agg(bootstrap_mean='mean',ci_low=lambda x:x.quantile(.025),ci_high=lambda x:x.quantile(.975)).reset_index()
    return {'bootstrap_replicates':raw,'full_cohort_subset_metrics':full,'bootstrap_probe_selection':pd.DataFrame(probes),'bootstrap_sensitivity_intervals':intervals},dict(seed=seed,replicates=replicates,equal_donor_count=n,max_features=max_features,binary_assignments='fixed',baseline='first sorted cohort',uncertainty='independent reference donors and equal-count evaluation donors; shared across regions; fixed probes')
