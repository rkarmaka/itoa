"""Historical settings, new shared mathematical engine; fixed subset sensitivity."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from itoa import Dataset,Reference
from itoa.statistics.stratified import stratified_reference_bootstrap

out=Path('results/mesa_v01')
d=Dataset.from_config('config/datasets/mesa/config.yaml'); r=Reference.fit(d,**d.provenance['config']['reference'])
tables,settings=stratified_reference_bootstrap(d,r,group_by='region',cohort_by='age_group')
for name,table in tables.items(): table.to_csv(out/f'{name}.csv',index=False)
(out/'bootstrap_settings.json').write_text(json.dumps(settings,indent=2))
legacy=pd.read_csv('results/aging/GSE56046/followup/bootstrap_replicates.csv').rename(columns={'Replicate':'replicate','Region':'region','Class':'reference_state','Age':'cohort'})
new=tables['bootstrap_replicates']; keys=['replicate','region','reference_state','cohort']; z=legacy.merge(new,on=keys,validate='one_to_one')
if len(z)!=len(legacy): raise ValueError('Bootstrap rows not reproduced')
mapping={'TotalDistortion':'total_distortion','SystematicDrift':'drift','InterIndividualDispersion':'individual_dispersion','CorrectedDrift':'corrected_drift','UnbiasedDispersion':'sample_dispersion','ReverseKL':'reverse_kl_total','ReverseKL_Drift':'reverse_kl_mean','DonorHeterogeneity_bits':'information_heterogeneity','Entropy':'entropy','ForwardKL':'forward_kl','JSD':'jsd','MAE':'mae','Distortion_dB':'distortion_db','SDR_dB':'sdr_db','MeanBeta':'mean_beta','MeanError':'mean_mismatch','AcrossCpGErrorVariance':'across_cpg_error_variance','IdealDistortion':'ideal_distortion','WithinSiteVariance':'within_site_variance'}
rows=[]
for old,new in mapping.items():
    mask=z[old].notna()&z[new].notna(); a=z.loc[mask,old].to_numpy(); b=z.loc[mask,new].to_numpy(); delta=np.abs(a-b); k=np.argmax(delta)
    rows.append(dict(metric=new,n_compared=len(a),legacy_value=a[k],new_value=b[k],absolute_difference=delta.max(),relative_difference=np.max(delta/np.maximum(np.abs(a),1e-300)),expected_tolerance=1e-10,status='pass' if delta.max()<1e-10 else 'FAIL',reason='Identical RNG donor draws and probe subsets; float64 reduction order'))
pd.DataFrame(rows).to_csv(out/'bootstrap_comparison.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
