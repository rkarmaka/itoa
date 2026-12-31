"""Compare new output tables to preserved historical MESA outputs, no forced agreement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

old=Path('results/aging/GSE56046/regional'); new=Path('results/mesa_v01'); rows=[]

def compare(table,legacy,newtable,mapping,keys,filter_new=None):
    a=pd.read_csv(old/legacy).rename(columns={'Region':'region','Sample':'sample_id','Age':'cohort','probe_id':'cpg_id'})
    b=pd.read_csv(new/newtable)
    if filter_new: b=filter_new(b)
    joined=a.merge(b,on=keys,suffixes=('_old','_new'),validate='one_to_one')
    if len(joined)!=len(a): raise ValueError(f'{table}: unmatched legacy rows {len(a)-len(joined)}')
    for before,after in mapping.items():
        ac=before+'_old' if before in b.columns and before not in keys else before
        bc=after+'_new' if after in a.columns and after not in keys else after
        x,y=joined[ac].to_numpy(float),joined[bc].to_numpy(float)
        finite=np.isfinite(x)&np.isfinite(y); diff=np.abs(x-y)
        same_special=(np.isnan(x)&np.isnan(y))|(np.isposinf(x)&np.isposinf(y))|(np.isneginf(x)&np.isneginf(y))
        passed=np.all((finite&(diff<=1e-10))|same_special)
        k=np.argmax(np.where(finite,diff,-1)) if len(x) else 0
        rows.append(dict(table=table,metric=after,n_compared=len(x),legacy_value=x[k],new_value=y[k],
                         absolute_difference=float(diff[finite].max()) if finite.any() else 0,
                         relative_difference=float(np.max(diff[finite]/np.maximum(np.abs(x[finite]),1e-300))) if finite.any() else 0,
                         expected_tolerance=1e-10,reason='float64 reduction order; identical definitions and input conversion',status='pass' if passed else 'FAIL'))

compare('reference','reference_probes.csv','reference_probes.csv',{'reference_beta':'reference_beta','reference_sd':'reference_sd','ideal_state':'ideal_state'},['cpg_id'])
compare('sample','donor_metrics.csv','sample_metrics.csv',{'Entropy':'entropy','ReferenceEntropy':'reference_entropy','KL_forward_regularized':'forward_kl_regularized','KL_reverse_regularized':'reverse_kl_regularized','JSD':'jsd','MAE':'mae','MSE':'distortion','Distortion_dB':'distortion_db','SDR_dB':'sdr_db'},['region','sample_id'])
compare('molecular','binary_metrics.csv','molecular_metrics.csv',{'MeanError':'mean_mismatch','AcrossCpGErrorVariance':'across_cpg_error_variance','IdealDistortion':'ideal_distortion','WithinSiteVariance':'within_site_variance','IdealSDR_dB':'ideal_sdr_db','IdealBCE_exact':'ideal_bce','IdealEntropy':'ideal_entropy'},['region','sample_id'],lambda b:b[b.reference_state.eq('All')])
compare('cohort','cohort_decomposition.csv','cohort_decomposition.csv',{'TotalDistortion':'total_distortion','SystematicDrift':'drift','InterIndividualDispersion':'individual_dispersion','ReverseKL':'reverse_kl_total','ReverseKL_Drift':'reverse_kl_mean','DonorHeterogeneity_bits':'information_heterogeneity'},['region','cohort'])
legacy=pd.read_csv(old/'donor_manifest.csv')
selection={}
for role in ['reference','evaluation']:
    a=set(legacy.loc[legacy.Role.eq(role),'Sample']); b=set(pd.read_csv(new/f'{role}_samples.csv').sample_id)
    selection[role]={'legacy_n':len(a),'new_n':len(b),'identical':a==b}
report=pd.DataFrame(rows); report.to_csv(new/'legacy_comparison.csv',index=False)
(new/'selection_comparison.json').write_text(json.dumps(selection,indent=2))
print(report[['table','metric','absolute_difference','status']].to_string(index=False)); print(selection)
if not report.status.eq('pass').all() or not all(v['identical'] for v in selection.values()): raise SystemExit(1)
