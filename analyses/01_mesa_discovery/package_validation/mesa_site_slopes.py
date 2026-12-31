"""Adjusted site slopes using the same data, references and HC3 design."""
import numpy as np
import pandas as pd
from pathlib import Path
from itoa import Dataset,Reference
from itoa.statistics.slopes import site_slopes

d=Dataset.from_config('config/datasets/mesa/config.yaml'); r=Reference.fit(d,**d.provenance['config']['reference'])
s=site_slopes(d,r,covariates=['chip','bcell','tcell','nkcell','neutro'],categorical=['chip'])
out=Path('results/mesa_v01'); s.to_csv(out/'per_cpg_adjusted_slopes.csv',index=False)
a=pd.read_csv('results/aging/GSE56046/followup/per_cpg_error_slopes.csv').rename(columns={'probe_id':'cpg_id','Region':'region'})
z=a.merge(s,on=['cpg_id','region'],validate='one_to_one'); error=np.abs(z.ErrorSlope_per_decade-z.slope*10)
if len(z)!=len(a): raise ValueError('Site universe differs')
comparison=pd.DataFrame({'cpg_id':z.cpg_id,'legacy_value':z.ErrorSlope_per_decade,'new_value':z.slope*10,'absolute_difference':error,'relative_difference':error/np.maximum(np.abs(z.ErrorSlope_per_decade),1e-300),'expected_tolerance':1e-10,'status':np.where(error<1e-10,'pass','FAIL'),'reason':'HC3-adjusted time coefficient converted to per decade'})
comparison.to_csv(out/'site_slope_comparison.csv',index=False)
print('Adjusted site comparisons',len(z),'max absolute error',error.max(),flush=True)
