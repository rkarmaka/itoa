"""Donor-clustered continuous-time regional/reference-state interactions."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def interaction(table, outcome):
    required=['sample_id','region','reference_state','time',outcome]
    frame=table[required].replace([np.inf,-np.inf],np.nan).dropna().rename(columns={outcome:'outcome_value'})
    if frame.duplicated(['sample_id','region','reference_state']).any(): raise ValueError('Duplicate repeated-measure cells')
    if frame.sample_id.nunique()<10: raise ValueError('Clustered inference requires at least 10 donors; small-cluster inference unsupported')
    model=smf.ols('outcome_value ~ time * C(region) * C(reference_state)',data=frame)
    if np.linalg.matrix_rank(model.exog)<model.exog.shape[1]: raise ValueError('Rank-deficient interaction design')
    fit=model.fit(cov_type='cluster',cov_kwds={'groups':frame.sample_id})
    return pd.DataFrame({'term':fit.params.index,'estimate':fit.params,'ci_low':fit.conf_int()[0],
                         'ci_high':fit.conf_int()[1],'p_value':fit.pvalues,'n_donors':frame.sample_id.nunique()}).reset_index(drop=True)
