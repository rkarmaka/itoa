"""HC3 regressions and paired within-donor contrasts."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

PRIMARY = ['entropy','forward_kl_regularized','jsd','mae','distortion','mean_mismatch','across_cpg_error_variance']


def regress(table, metadata, time='time', covariates=(), categorical=(), outcomes=PRIMARY):
    rows=[]; skipped=[]
    requested=[time]+list(covariates)
    x=metadata[requested].copy()
    for col in requested:
        if col not in categorical: x[col]=pd.to_numeric(x[col],errors='coerce')
    x=x.replace([np.inf,-np.inf],np.nan).dropna()
    if time in categorical:
        time_dummies = pd.get_dummies(x[[time]], columns=[time], drop_first=True, dtype=float)
        other_cols = [c for c in x.columns if c != time]
        other_cat = [c for c in categorical if c != time]
        terms = list(time_dummies.columns)
        if other_cols:
            rest = pd.get_dummies(x[other_cols], columns=other_cat, drop_first=True, dtype=float)
            x = pd.concat([time_dummies, rest], axis=1).astype(float)
        else:
            x = time_dummies.astype(float)
    else:
        x = pd.get_dummies(x, columns=list(categorical), drop_first=True, dtype=float).astype(float)
        terms = [time]
    if x.columns.duplicated().any():
        raise ValueError('Duplicate design columns after categorical encoding')
    for region,g in table.groupby('region'):
        g=g.set_index('sample_id')
        ids=g.index.intersection(x.index); design=x.loc[ids]
        for outcome in outcomes:
            if outcome not in g: continue
            y=g.loc[ids,outcome].to_numpy(float); good=np.isfinite(y); yy=y[good]; xx=design.loc[good]
            if not len(yy) or np.ptp(yy)<=1e-12*max(1.,np.max(np.abs(yy))):
                skipped.append(dict(region=region,outcome=outcome,reason='constant or near-constant outcome')); continue
            # Both models use the same donors, including complete-case covariates.
            for label,columns in [('unadjusted',terms),('adjusted',list(xx))] if covariates else [('unadjusted',terms)]:
                a=sm.add_constant(xx[columns],has_constant='add')
                if len(a)<=a.shape[1]+2 or np.linalg.matrix_rank(a)<a.shape[1]:
                    skipped.append(dict(region=region,outcome=outcome,model=label,reason='rank deficiency or insufficient donors')); continue
                q,_=np.linalg.qr(a.to_numpy(float))
                if np.any(np.sum(q**2,axis=1)>=1-1e-12):
                    skipped.append(dict(region=region,outcome=outcome,model=label,reason='unit leverage prevents HC3 inference')); continue
                fit=sm.OLS(yy,a).fit(cov_type='HC3')
                for term in terms:
                    ci=fit.conf_int().loc[term]
                    rows.append(dict(region=region,outcome=outcome,model=label,term=term,n=len(a),excluded=len(g)-len(a),
                                     estimate=fit.params[term],ci_low=ci.iloc[0],ci_high=ci.iloc[1],p_value=fit.pvalues[term]))
    result=pd.DataFrame(rows)
    if len(result):
        result['q_value']=np.nan
        finite=np.isfinite(result.p_value.to_numpy(float))
        if finite.any():
            result.loc[finite,'q_value']=multipletests(result.loc[finite,'p_value'],method='fdr_bh')[1]
    return result,pd.DataFrame(skipped)


def paired_contrast(table, metadata, region_a, region_b, outcome, **kwargs):
    wide=table.pivot(index='sample_id',columns='region',values=outcome)
    difference=(wide[region_a]-wide[region_b]).dropna()
    frame=pd.DataFrame({'sample_id':difference.index,'region':f'{region_a} minus {region_b}',outcome:difference.to_numpy()})
    return regress(frame,metadata,outcomes=[outcome],**kwargs)
