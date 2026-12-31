"""Shared youthful-reference analysis, conditional on verified biological design."""
import numpy as np
import pandas as pd
from scipy.stats import t
from ..core import metrics as core
from .rejuvenation import metrics, binary_metrics
from ..io.sequencing import sampling_variance, corrected_between_sample_variance

PRIMARY = ('MSE', 'JSD')
# SDR and distortion dB are transformations of MSE and are not separately tested.
TESTED = ('MSE', 'JSD', 'Entropy', 'N_M', 'ErrorVariance')


def contrast(a, b):
    """Unpaired b-a and Welch 95% CI; biological subjects only."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if min(len(a), len(b)) < 2 or not np.isfinite(np.r_[a,b]).all():
        return np.nan, np.nan, np.nan
    delta = b.mean()-a.mean()
    va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    se = np.sqrt(va+vb)
    if se == 0:
        return delta, np.nan, np.nan  # constant outcomes are not tested
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
    radius = t.ppf(.975, df)*se
    return delta, delta-radius, delta+radius


def effects(frame, columns):
    rows=[]
    for col in columns:
        groups = {g:frame.loc[frame.role.eq(g),col].to_numpy(float) for g in ['Y','A','T']}
        if not all(len(x) for x in groups.values()):
            continue
        y,a,z = (groups[g] for g in ['Y','A','T'])
        age = contrast(y,a); treatment = contrast(a,z)
        mismatch = col in ['MSE','JSD','MAE','KL_forward_regularized','KL_reverse_regularized','N_M','IdealDistortion']
        eligible = mismatch and np.isfinite(age[1]) and age[1] > 1e-12
        rows.append(dict(metric=col,n_Y=len(y),n_A=len(a),n_T=len(z),mean_Y=y.mean(),mean_A=a.mean(),mean_T=z.mean(),
                         delta_age=a.mean()-y.mean(),delta_treatment=z.mean()-a.mean(),
                         age_ci_low=age[1],age_ci_high=age[2],treatment_ci_low=treatment[1],treatment_ci_high=treatment[2],
                         reversal_fraction=(a.mean()-z.mean())/(a.mean()-y.mean()) if eligible else np.nan,
                         ratio_status='eligible; conditional on fixed reference' if eligible else 'withheld: non-mismatch or age CI not positive',
                         inference='exploratory unadjusted CI' if col in TESTED else 'descriptive; no separate significance test'))
    return pd.DataFrame(rows)


def analyze(beta, manifest, *, methylated=None, coverage=None, epsilon=1e-6):
    """One tissue/protocol/platform, fixed disjoint young reference and evaluation.

    Roles R/Y/A/T/X must be explicitly supplied. Samples are independent within
    each comparison; cross-tissue independence is never assumed.
    """
    p = core.probability(beta)
    if p.ndim != 2 or len(p) != len(manifest) or manifest.sample_id.duplicated().any():
        raise ValueError('Invalid sample alignment')
    if not set(manifest.role).issubset({'R','Y','A','T','X'}):
        raise ValueError('Unrecognized sample role')
    masks={r:manifest.role.eq(r).to_numpy() for r in ['R','Y','A','T']}
    if any(m.sum()<2 for m in masks.values()):
        raise ValueError('Need >=2 independent reference/evaluation subjects in each group')
    ref=p[masks['R']]; q=ref.mean(0); sd=ref.std(0,ddof=1)
    binary={'unmethylated':(q<=.05)&(sd<=.05), 'methylated':(q>=.95)&(sd<=.05)}
    qreg,qinfo=core.regularize(q,epsilon)
    sample_rows=[]; binary_rows=[]
    technical = None
    if methylated is not None:
        if coverage is None or np.shape(methylated)!=p.shape or np.shape(coverage)!=p.shape or not np.allclose(p,np.asarray(methylated)/coverage):
            raise ValueError('Counts must match probabilities')
        technical = sampling_variance(methylated,coverage)
    for i,row in enumerate(manifest.to_dict('records')):
        values=metrics(p[i],q,epsilon)
        values['KL_reverse_regularized']=core.reverse_kl(p[i],qreg).mean()
        values['reference_KL_regularized_count']=qinfo['affected']
        if technical is not None:
            values['mean_coverage']=np.mean(coverage[i],dtype=np.float64)
            values['mean_sampling_variance']=technical[i].mean()
            # Independent evaluation profile and reference reads only.
            values['MSE_binomial_corrected']=values['MSE']-technical[i].mean()-technical[masks['R']].sum(0).mean()/len(ref)**2 if row['role']!='R' else np.nan
        sample_rows.append({**row,**values})
        for name,mask in binary.items():
            if mask.any():
                binary_rows.append({**row,'subset':name,'n_cpg':int(mask.sum()),
                                    **binary_metrics(p[i,mask],np.full(mask.sum(),float(name=='methylated')))})
    samples=pd.DataFrame(sample_rows); binaries=pd.DataFrame(binary_rows)
    fx=effects(samples,[c for c in values if c not in ['KL_regularized_count','reference_KL_regularized_count','mean_coverage','mean_sampling_variance']])
    fx['subset']='all'
    if len(binaries):
        for subset,frame in binaries.groupby('subset'):
            b=effects(frame,['N_M','ErrorVariance','IdealDistortion','V_M','L_I','IdealSDR_dB']);b['subset']=subset
            fx=pd.concat([fx,b],ignore_index=True)
    cohorts=[]
    for group in ['Y','A','T']:
        x=p[masks[group]]
        c=core.cohort(x,qreg)
        # Quadratic identity uses raw q; KL identity regularizes only its denominator.
        c.update(total_distortion=np.mean((x-q)**2),drift=np.mean((x.mean(0)-q)**2))
        c['distortion_residual']=c['total_distortion']-c['drift']-c['individual_dispersion']
        c['reverse_kl_residual']=c['reverse_kl_total']-c['reverse_kl_mean']-c['information_heterogeneity']
        c['drift_finite_sample_corrected']=core.corrected_drift(x,ref)
        if technical is not None:
            c['dispersion_binomial_corrected']=corrected_between_sample_variance(np.asarray(methylated)[masks[group]],np.asarray(coverage)[masks[group]]).mean()
        if max(abs(c['distortion_residual']),abs(c['reverse_kl_residual']))>1e-10:
            raise ArithmeticError('Cohort identity failed')
        cohorts.append({'group':group,'n':len(x),**c})
    a=p[masks['A']].mean(0)-p[masks['Y']].mean(0)
    r=p[masks['T']].mean(0)-p[masks['A']].mean(0)
    norm=np.dot(a,a)
    parallel=-np.dot(r,a)/norm if norm>1e-12 else np.nan
    direction=pd.DataFrame([{'R_parallel':parallel,'orthogonal_rms':np.sqrt(np.mean((r+parallel*a)**2)),
                             'remaining_youthful_reference_rms':np.sqrt(np.mean((p[masks['T']].mean(0)-q)**2)),
                             'aging_direction_rms':np.sqrt(np.mean(a*a)),
                             'status':'exploratory; shared A induces estimation bias; no independent aging direction'}])
    reference={'reference_ids':manifest.loc[masks['R'],'sample_id'].tolist(),'young_evaluation_ids':manifest.loc[masks['Y'],'sample_id'].tolist(),
               'n_cpg':p.shape[1],'conserved_counts':{k:int(v.sum()) for k,v in binary.items()},
               'epsilon_KL':epsilon,'strategy':'caller-supplied disjoint reference/evaluation roles; no treatment-dependent selection',
               'n_reference':len(ref),
               'uncertainty':'effect CIs conditional on estimated reference; limited reference replication affects stability',
               'forward_KL':'D(q || clipped p), bits','reverse_KL':'D(p || clipped q), bits'}
    return {'sample_metrics':samples,'binary_reference_metrics':binaries,'rejuvenation_effects':fx,
            'cohort_decomposition':pd.DataFrame(cohorts),'directional_restoration':direction},reference,q,sd


def reference_split_sensitivity(beta, manifest):
    """Exhaustive small-cohort two-young reference splits; no resampling inference."""
    from itertools import combinations
    p=core.probability(beta)
    young=np.flatnonzero(manifest.role.isin(['R','Y']))
    if len(young)>8 or len(young)<4:
        raise ValueError('This lightweight audit is limited to 4–8 young samples')
    rows=[]
    for chosen in combinations(young,2):
        q=p[list(chosen)].mean(0)
        roles=manifest.role.copy()
        roles.loc[manifest.role.isin(['R','Y'])]='Y'
        roles.iloc[list(chosen)]='R'
        frame=pd.DataFrame({'role':roles.to_numpy(),'MSE':np.mean((p-q)**2,axis=1),
                            'JSD':core.jsd(p,q).mean(1)})
        fx=effects(frame,['MSE','JSD'])
        fx['reference_ids']=' | '.join(manifest.iloc[list(chosen)].sample_id.astype(str))
        rows.append(fx)
    return pd.concat(rows,ignore_index=True)
