"""Baseline-matched probe sampling; never uses evaluation outcomes."""
import numpy as np
import pandas as pd


def match_reference_sites(features, reference, region_a, region_b, *, group_by='region',
                          q_width=.01, sd_width=.01, ideal_state=None, context=(), seed=42):
    if q_width<=0 or sd_width<=0: raise ValueError('Matching widths must be positive')
    if not np.array_equal(features.index,reference.feature_ids): raise ValueError('Reference alignment differs')
    frame=features.copy(); frame['q_bin']=np.floor(reference.q/q_width)
    frame['sd_bin']=np.floor(reference.sd/sd_width)
    keep=frame[group_by].isin([region_a,region_b])&np.isfinite(reference.sd)
    if ideal_state is not None: keep &= reference.ideal==ideal_state
    frame=frame.loc[keep]; keys=['q_bin','sd_bin']+list(context)
    if frame[keys].isna().any().any(): raise ValueError('Missing matching context')
    rng=np.random.default_rng(seed); rows=[]
    for strata,g in frame.groupby(keys,observed=True,sort=True):
        a=g.index[g[group_by].eq(region_a)].to_numpy(); b=g.index[g[group_by].eq(region_b)].to_numpy(); n=min(len(a),len(b))
        if not n: continue
        for region,ids in [(region_a,a),(region_b,b)]:
            for identifier in rng.choice(ids,n,replace=False): rows.append(dict(cpg_id=identifier,region=region,stratum=str(strata),seed=seed,q_width=q_width,sd_width=sd_width))
    if not rows: raise ValueError('No shared reference strata for matching')
    return pd.DataFrame(rows)
