"""Declared representative-probe sensitivity and baseline-matched contrasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from itoa import Dataset,Reference,Analysis
from itoa.analysis.signals import signal_table
from itoa.statistics.sensitivity import reference_sensitivity
from itoa.statistics import regress,paired_contrast
from itoa.statistics.sampling import match_reference_sites

out=Path('results/mesa_v01'); d=Dataset.from_config('config/datasets/mesa/config.yaml'); options=d.provenance['config']['reference']; r=Reference.fit(d,**options)
signal_table(d,r,cohort_by='age_group').to_csv(out/'signal_profiles.csv',index=False)
selection=pd.read_csv(out/'bootstrap_probe_selection.csv',dtype={'reference_state':str}); ids=selection.loc[selection.reference_state.eq('All'),'cpg_id'].unique(); ix=d.features.index.get_indexer(ids)
subset=Dataset(d.beta[:,ix],d.samples,d.features.iloc[ix],assembly=d.assembly)
settings=[dict(options),{**options,'seed':43},{**options,'seed':44},{**options,'binary_threshold':.025},{**options,'binary_threshold':.1},{**options,'sd_max':.025},{**options,'sd_max':.1}]
raw,references=reference_sensitivity(subset,settings,analysis_settings={'group_by':'region','cohort_by':'age_group'})
raw.to_csv(out/'sensitivity_sample_metrics.csv',index=False); (out/'sensitivity_references.json').write_text(json.dumps(references,indent=2))
rows=[]
for run,g in raw.groupby('sensitivity_run'):
    fit,_=regress(g,d.samples,covariates=['chip','bcell','tcell','nkcell','neutro'],categorical=['chip']); fit['sensitivity_run']=run; fit['probe_scope']='fixed representative 1000 per historical region'; rows.append(fit)
pd.concat(rows,ignore_index=True).to_csv(out/'sensitivity_results.csv',index=False)
matched=match_reference_sites(d.features,r,'PRC2_Strong','Active_TSS',ideal_state=0)
matched.to_csv(out/'baseline_matched_probes.csv',index=False); ix=d.features.index.get_indexer(matched.cpg_id)
matched_data=Dataset(d.beta[:,ix],d.samples,d.features.iloc[ix],assembly=d.assembly)
matched_ref=Reference.fit(matched_data,**options); result=Analysis(matched_data,matched_ref).run(group_by='region',cohort_by='age_group')
result.tables['molecular_metrics'].to_csv(out/'baseline_matched_molecular_metrics.csv',index=False)
table=result.tables['molecular_metrics']; table=table[table.reference_state.eq('All')]
contrast,_=paired_contrast(table,result.metadata,'PRC2_Strong','Active_TSS','mean_mismatch',covariates=['chip','bcell','tcell','nkcell','neutro'],categorical=['chip'])
contrast.to_csv(out/'baseline_matched_contrasts.csv',index=False)
print('Sensitivity configurations',len(settings),'fixed probes',len(ids),'matched probes',len(matched),flush=True)
