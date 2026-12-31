"""Conditional donor-table bootstrap; no claim of reference uncertainty propagation."""
import numpy as np
import pandas as pd


def bootstrap_tables(table, metadata, *, cohort_by='time', baseline=None,
                     outcomes=('entropy','forward_kl_regularized','jsd','distortion'), replicates=100, seed=42):
    if replicates<2: raise ValueError('At least two bootstrap replicates required')
    if metadata.replicate_id.duplicated().any(): raise ValueError('Require one row per independent biological replicate')
    if baseline is not None and baseline not in set(metadata[cohort_by]): raise ValueError('Unknown evaluation baseline')
    wide=table.pivot(index='sample_id',columns='region',values=list(outcomes)).reindex(metadata.index)
    if not np.isfinite(wide.to_numpy()).all(): raise ValueError('Bootstrap requires complete finite donor-region outcomes')
    rng=np.random.default_rng(seed); draws={}; points={}; sizes={}
    for group,indices in metadata.groupby(cohort_by,observed=True).indices.items():
        x=wide.iloc[indices].to_numpy(float)
        if len(x)<2: raise ValueError(f'Need >=2 donors in cohort {group}')
        sizes[group]=len(x); points[group]=x.mean(0)
        draws[group]=np.array([x[rng.integers(len(x),size=len(x))].mean(0) for _ in range(replicates)])
    rows=[]
    for group in draws:
        for mode in ['absolute','baseline_change'] if baseline is not None else ['absolute']:
            point=points[group] if mode=='absolute' else points[group]-points[baseline]
            distribution=draws[group] if mode=='absolute' else draws[group]-draws[baseline]
            lo,hi=np.quantile(distribution,[.025,.975],axis=0)
            for j,(metric,region) in enumerate(wide.columns):
                rows.append(dict(cohort=group,region=region,metric=metric,mode=mode,point=point[j],bootstrap_mean=distribution[:,j].mean(),ci_low=lo[j],ci_high=hi[j],n_donors=sizes[group],replicates=replicates,seed=seed,uncertainty='conditional on fixed reference and probes'))
    return pd.DataFrame(rows)
