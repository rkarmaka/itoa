"""Reference-ranked representative site signals, explicitly not genomic spatial plots."""
import numpy as np
import pandas as pd


def signal_table(data, reference, *, cohort_by=None, max_features=500):
    if data.coverage is not None: raise ValueError('Count data require a coverage-aware estimator, not the array statistical interface')
    if not np.isfinite(data.beta).all(): raise ValueError('Array statistics require complete finite feature support')
    if max_features<1: raise ValueError('max_features must be positive')
    order=np.argsort(reference.q,kind='stable')
    chosen=order[np.unique(np.linspace(0,len(order)-1,min(max_features,len(order))).astype(int))]
    ev=data.samples.index.get_indexer(reference.evaluation_ids); meta=data.samples.iloc[ev]
    rows=[]
    for group,indices in meta.groupby(cohort_by or data.time_variable,observed=True).indices.items():
        observed=np.asarray(data.beta[np.ix_(ev[indices],chosen)],float).mean(0)
        for rank,(j,p) in enumerate(zip(chosen,observed)):
            rows.append(dict(cpg_id=data.features.index[j],reference_rank=rank,cohort=group,reference_beta=reference.q[j],ideal_state=reference.ideal[j],observed_beta=p,n_donors=len(indices),position_type='reference-ranked representative CpGs, not genomic position'))
    return pd.DataFrame(rows)
