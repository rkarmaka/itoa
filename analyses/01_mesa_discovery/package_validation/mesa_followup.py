"""Reproduce nonredundant follow-up regressions and direct contrasts from new tables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from itoa.analysis import Results
from itoa.statistics import paired_contrast

out=Path('results/mesa_v01'); result=Results.load(out)
legacy=pd.read_csv('results/aging/GSE56046/followup/age_regression_HC3.csv')
print('Legacy columns',legacy.columns.tolist(),flush=True)
covariates=['chip','bcell','tcell','nkcell','neutro']
reg=result.regression(covariates=covariates,categorical=['chip'])
reg.to_csv(out/'followup_regression.csv',index=False)
result.tables['regression_exclusions'].to_csv(out/'followup_regression_exclusions.csv',index=False)
contrasts=[]
for a,b in [('PRC2_Strong','Active_TSS'),('PRC2_Strong','Bivalent'),('Bivalent','Transcribed')]:
    for metric in ['entropy','forward_kl_regularized','distortion']:
        table,_=paired_contrast(result.tables['sample_metrics'],result.metadata,a,b,metric,covariates=covariates,categorical=['chip'])
        contrasts.append(table)
pd.concat(contrasts,ignore_index=True).to_csv(out/'regional_contrasts.csv',index=False)
# Reconcile labels after explicitly inspecting the historical table schema.
mapping={'Entropy':'entropy','KL_forward_regularized':'forward_kl_regularized','JSD':'jsd','MAE':'mae','MSE':'distortion','MeanError':'mean_mismatch','AcrossCpGErrorVariance':'across_cpg_error_variance'}
rows=[]
for _,old in legacy.iterrows():
    if old.Metric not in mapping or old.Class!='All': continue
    model='adjusted' if 'adjust' in str(old.Model).lower() and 'unadjust' not in str(old.Model).lower() else 'unadjusted'
    match=reg[reg.region.eq(old.Region)&reg.outcome.eq(mapping[old.Metric])&reg.model.eq(model)]
    if len(match)!=1: continue
    new=match.iloc[0]; delta=float(new.estimate*10-old.Slope_per_decade)
    rows.append(dict(region=old.Region,metric=mapping[old.Metric],model=model,n=int(new.n),legacy_value=old.Slope_per_decade,new_value=new.estimate*10,absolute_difference=abs(delta),relative_difference=abs(delta)/max(abs(old.Slope_per_decade),1e-300),expected_tolerance=1e-10,status='pass' if abs(delta)<1e-10 else 'FAIL',reason='Same HC3 fit; coefficient converted from per-year to per-decade; BH family intentionally changed'))
pd.DataFrame(rows).to_csv(out/'followup_comparison.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)

# Also compare intervals and raw P values; BH changes intentionally with the test family.
full=[]
for _,old in legacy.iterrows():
    if old.Metric not in mapping or old.Class!='All': continue
    model='adjusted' if 'adjust' in str(old.Model).lower() and 'unadjust' not in str(old.Model).lower() else 'unadjusted'
    match=reg[reg.region.eq(old.Region)&reg.outcome.eq(mapping[old.Metric])&reg.model.eq(model)]
    if len(match)!=1: continue
    current=match.iloc[0]
    for before,after,scale in [('Slope_per_decade','estimate',10),('CI_low','ci_low',10),('CI_high','ci_high',10),('P','p_value',1)]:
        a,b=float(old[before]),float(current[after])*scale; error=abs(a-b)
        full.append(dict(region=old.Region,metric=mapping[old.Metric],model=model,quantity=after,legacy_value=a,new_value=b,absolute_difference=error,relative_difference=error/max(abs(a),1e-300),expected_tolerance=1e-10,status='pass' if error<=1e-10 else 'FAIL',reason='Equivalent HC3 design; per-year coefficients/intervals converted to per-decade; BH family intentionally changed'))
pd.DataFrame(full).to_csv(out/'followup_full_comparison.csv',index=False)
