"""Recreate supplemental analyses from exported MESA result tables."""
import json
import pandas as pd
from itoa.analysis import Results
from itoa.statistics.interactions import interaction

result=Results.load('results/mesa_v01'); out=result.output
intervals=result.bootstrap(cohort_by='age_group',baseline=45,replicates=100,seed=42)
intervals.to_csv(out/'bootstrap_intervals.csv',index=False)
molecular=result.tables['molecular_metrics']; molecular=molecular[~molecular.region.isin(['All','Other'])&molecular.reference_state.ne('All')]
interaction(molecular,'mean_mismatch').to_csv(out/'interaction_results.csv',index=False)
slopes=pd.read_csv(out/'per_cpg_adjusted_slopes.csv'); slopes['reference_state']=slopes.ideal_state.map({0:'Unmethylated',1:'Methylated'})
summary=slopes.groupby(['region','reference_state']).slope.agg(n='size',median='median',mean='mean',positive_fraction=lambda x:(x>0).mean()).reset_index()
summary.to_csv(out/'adjusted_slope_summary.csv',index=False)
manifest=json.loads((out/'run_manifest.json').read_text()); manifest['conditional_bootstrap']=result.manifest['bootstrap']
manifest['reference_bootstrap']=json.loads((out/'bootstrap_settings.json').read_text())
manifest['followup_regression']={'covariates':['chip','bcell','tcell','nkcell','neutro'],'categorical':['chip'],'complete_case_counts':sorted(pd.read_csv(out/'followup_regression.csv').n.unique().tolist()),'time_unit':'year','table':'followup_regression.csv'}
(out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
