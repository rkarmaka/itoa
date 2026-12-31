"""Permanent demonstrations of the ten requested mathematical scenarios."""
import numpy as np
from ..core import *
from ..core.stochastic import symmetric
from ..io.sequencing import sampling_variance


def balanced_channel_information(flip_probability):
    """Only for a specified binary symmetric channel with equiprobable inputs."""
    return 1-entropy(flip_probability)


def joint_entropy(pattern_probabilities):
    p=probability(pattern_probabilities)
    if not np.isclose(p.sum(),1,atol=1e-12,rtol=0): raise ValueError('Joint probabilities must sum to one')
    nonzero=p>0
    return float(-np.sum(p[nonzero]*np.log2(p[nonzero])))


def validate_scenarios(seed=42, scenario='all'):
    rng=np.random.default_rng(seed); checks={}
    t=np.arange(100); e=symmetric(.02,.02,t)
    checks['1_symmetric']=bool(np.all(np.diff(e)>0) and np.all(np.diff(entropy(e))>0) and np.all(np.diff(-np.log2(1-e))>0) and np.allclose((e+1-e)/2,.5))
    checks['2_susceptibility']=bool(np.all(symmetric(.02,.03,t)[1:]>symmetric(.02,.01,t)[1:]))
    a=molecular([.1,.1],[0,0]); b=molecular([.02,.18],[0,0])
    checks['3_mean_preserving_spread']=bool(b['ideal_distortion']>a['ideal_distortion'] and b['within_site_variance']<a['within_site_variance'] and b['ideal_bce']>a['ideal_bce'] and b['ideal_entropy']<a['ideal_entropy'])
    checks['4_inversion']=bool(entropy(0)==entropy(1)==0 and entropy(.5)==1 and np.isinf(bce(0,1)) and jsd(0,1)==1)
    checks['5_baseline_stability']=bool(power_db(.04**2,.02**2)>power_db(.22**2,.2**2) and .04**2-.02**2<.22**2-.2**2)
    independent=[.25]*4; coherent=[.5,0,0,.5]
    checks['6_joint_organization']=bool(joint_entropy(independent)==2 and joint_entropy(coherent)==1) # Both marginals .5, TC 0 versus 1.
    first=symmetric(.02,.01,10); perturbed=symmetric(first,.05,10)
    checks['7_changing_exposure']=bool(perturbed>symmetric(.02,.01,20))
    a=cohort([[.2],[.4]],[.3]); b=cohort([[.3],[.5]],[.3]); c=cohort([[.1],[.5]],[.3])
    checks['8_drift_dispersion']=bool(np.isclose(a['individual_dispersion'],b['individual_dispersion']) and b['drift']>a['drift'] and np.isclose(a['drift'],c['drift']) and c['individual_dispersion']>a['individual_dispersion'])
    raw=[]; corrected=[]
    for _ in range(2000):
        r=rng.beta(3,8,(8,5)); p=rng.beta(3,8,(16,5)); raw.append(np.mean((p.mean(0)-r.mean(0))**2)); corrected.append(corrected_drift(p,r))
    checks['9_finite_sample']=bool(abs(np.mean(corrected))<np.mean(raw)*.1)
    estimates=[]
    for n in [5,100]:
        counts=rng.binomial(n,.3,size=30000); estimates.append((np.var(counts/n),np.mean(sampling_variance(counts,n))))
    checks['10_coverage']=bool(estimates[0][0]>estimates[1][0] and all(abs(v-s)<.03*v for v,s in estimates))
    if scenario!='all': checks={k:v for k,v in checks.items() if k.split('_')[0]==str(scenario)}
    if not checks: raise ValueError('Scenario must be all or 1 through 10')
    if not all(checks.values()): raise AssertionError(checks)
    return checks
