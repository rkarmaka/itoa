"""Explicit reference reconstruction; binary assignments reselected per setting."""
import pandas as pd
from ..reference import Reference
from ..analysis import Analysis


def reference_sensitivity(data, settings, *, analysis_settings=None):
    tables=[]; references=[]
    for run_id,options in enumerate(settings):
        reference=Reference.fit(data,**options)
        result=Analysis(data,reference).run(**(analysis_settings or {}))
        table=result.tables['sample_metrics'].copy()
        molecular=result.tables['molecular_metrics']
        if not molecular.empty:
            selected=molecular[molecular.reference_state.eq('All')]
            table=table.merge(selected[['sample_id','region','mean_mismatch','across_cpg_error_variance']],on=['sample_id','region'],how='left',validate='one_to_one')
        table['sensitivity_run']=run_id
        tables.append(table)
        references.append({'run':run_id,'settings':reference.settings,'reference_ids':reference.sample_ids.tolist(),
                           'binary_reselected':True,'n_binary':int(pd.notna(reference.ideal).sum())})
    if not tables: raise ValueError('Supply at least one sensitivity configuration')
    return pd.concat(tables,ignore_index=True),references
