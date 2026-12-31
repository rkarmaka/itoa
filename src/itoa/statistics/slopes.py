"""Blockwise HC3 site-level slopes, including explicit covariate adjustment."""
import numpy as np
import pandas as pd
from scipy.stats import norm


def site_slopes(data, reference, *, covariates=(), categorical=(), block_size=2000):
    if not np.array_equal(data.features.index,reference.feature_ids): raise ValueError('Reference feature alignment differs')
    if data.samples.replicate_id.duplicated().any(): raise ValueError('Site slopes require independent biological replicates')
    if data.coverage is not None: raise ValueError('Count data require a coverage-aware estimator, not the array statistical interface')
    if not np.isfinite(data.beta).all(): raise ValueError('Array statistics require complete finite feature support')
    meta=data.samples.loc[reference.evaluation_ids]
    x=meta[[data.time_variable]+list(covariates)].copy()
    for column in x:
        if column not in categorical: x[column]=pd.to_numeric(x[column],errors='coerce')
    x=x.replace([np.inf,-np.inf],np.nan).dropna()
    x=pd.get_dummies(x,columns=list(categorical),drop_first=True,dtype=float).astype(float)
    x.insert(0,'intercept',1.); design=x.to_numpy(); k=list(x).index(data.time_variable)
    if len(x)<=design.shape[1]+2 or np.linalg.matrix_rank(design)<design.shape[1]: raise ValueError('Insufficient or rank-deficient slope design')
    inv=np.linalg.pinv(design); weights=inv[k]; leverage=np.sum(design*inv.T,axis=1)
    if np.any(leverage>=1-1e-12): raise ValueError('Unit leverage prevents HC3 inference')
    donor_indices=data.samples.index.get_indexer(x.index)
    selected=np.flatnonzero(np.isfinite(reference.ideal)); output=[]
    for start in range(0,len(selected),block_size):
        part=selected[start:start+block_size]; y=np.abs(np.asarray(data.beta[np.ix_(donor_indices,part)],float)-reference.ideal[part])
        coefficients=inv@y; residual=y-design@coefficients
        se=np.sqrt(np.sum((weights[:,None]*residual/(1-leverage[:,None]))**2,axis=0))
        slope=coefficients[k]
        frame=data.features.iloc[part].copy(); frame.insert(0,'cpg_id',frame.index); frame=frame.reset_index(drop=True)
        frame['reference_beta']=reference.q[part]; frame['ideal_state']=reference.ideal[part]
        frame['slope']=slope; frame['se_hc3']=se; frame['ci_low']=slope-norm.ppf(.975)*se; frame['ci_high']=slope+norm.ppf(.975)*se; frame['n_donors']=len(x)
        output.append(frame)
    return pd.concat(output,ignore_index=True) if output else pd.DataFrame()
