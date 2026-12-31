import numpy as np
import pandas as pd
import pytest
from itoa.core import *
from itoa.core.stochastic import symmetric, asymmetric
from itoa import Dataset, Reference


def test_boundaries():
    np.testing.assert_array_equal(entropy([0,.5,1]),[0,1,0])
    np.testing.assert_array_equal(bce([0,1],[0,1]),[0,0])
    assert np.isinf(bce(1,0)) and np.isinf(forward_kl(0,1))
    assert jsd(0,1)==1
    assert forward_kl(.2,.7)!=reverse_kl(.7,.2)
    for x in [[np.nan],[-.01],[1.01],[],[np.inf]]:
        with pytest.raises(ValueError): probability(x)


def test_random_identities():
    rng=np.random.default_rng(42)
    for _ in range(20):
        p=rng.uniform(.001,.999,(12,30)); q=rng.uniform(.001,.999,30); y=rng.integers(0,2,30)
        m=molecular(p,y)
        np.testing.assert_allclose(m['mean_mismatch'],m['ideal_distortion']+m['within_site_variance'],atol=1e-12)
        np.testing.assert_allclose(m['ideal_distortion'],m['mean_mismatch']**2+m['across_cpg_error_variance'],atol=1e-12)
        c=cohort(p,q)
        assert abs(c['total_distortion']-c['drift']-c['individual_dispersion'])<1e-12
        assert abs(c['reverse_kl_total']-c['reverse_kl_mean']-c['information_heterogeneity'])<1e-12
        np.testing.assert_allclose(jsd(p,q),jsd(q,p),atol=1e-12)
        assert np.all((jsd(p,q)>=0)&(jsd(p,q)<=1))
        np.testing.assert_allclose(entropy(p),entropy(mismatch(p,y)),atol=1e-12)


def test_db_landmarks():
    e=np.array([0,.01,.1,.25,.5,1])
    s=np.array([sdr([v],[0]) for v in e])
    assert np.isposinf(s[0])
    np.testing.assert_allclose(s[1:],[33.9794000867,13.9794000867,6.0205999133,0,-6.0205999133],atol=1e-9)
    assert abs(power_db(2)-3.01029995664)<1e-10
    assert np.isnan(power_db(0,0)) and np.isnan(sdr([.5],[.5]))
    assert abs((sdr([.2],[0])-sdr([.1],[0]))+power_db(.04,.01))<1e-10


def fixture_data():
    return Dataset(np.tile([.01,.99,.5],(10,1)),pd.DataFrame({'time':[45]*6+[60]*4,'replicate_id':list('abcdefghij')},index=list('abcdefghij')),pd.DataFrame(index=['x','y','z']))


def test_data_reference():
    d=fixture_data(); r=Reference.fit(d); r2=Reference.fit(d)
    np.testing.assert_array_equal(r.sample_ids,r2.sample_ids)
    assert not set(r.sample_ids)&set(r.evaluation_ids)
    assert np.isnan(r.ideal[2])
    with pytest.raises(ValueError): Dataset(d.beta,d.samples.set_axis(['a']*10),d.features)
    with pytest.raises(ValueError): Dataset(d.beta.T,d.samples,d.features)
    with pytest.raises(ValueError): Dataset.from_frame(pd.DataFrame(d.beta,index=d.samples.index,columns=['z','y','x']),d.samples,d.features)


def test_stochastic_and_spread():
    e=symmetric(.02,.03,np.arange(100)); assert np.all(np.diff(e)>0) and e[-1]<.5
    assert asymmetric(.3,0,0,100)==.3
    a=molecular([.1,.1],[0,0]); b=molecular([.02,.18],[0,0])
    assert b['ideal_distortion']>a['ideal_distortion'] and b['within_site_variance']<a['within_site_variance']
    assert b['ideal_bce']>a['ideal_bce'] and b['ideal_entropy']<a['ideal_entropy']
