import numpy as np
import pandas as pd
from itoa.analysis.rejuvenation_validation import analyze, effects


def test_independent_reference_and_exact_decompositions():
    p=np.array([[0,.99,.4],[0,1,.5],[.01,.98,.45],[.02,.97,.47],[.2,.8,.7],[.3,.7,.8],[.05,.95,.5],[.07,.93,.55]])
    m=pd.DataFrame({'sample_id':list('abcdefgh'),'role':list('RRYYAATT')})
    result,ref,q,sd=analyze(p,m)
    assert ref['reference_ids']==['a','b']
    np.testing.assert_allclose(q,p[:2].mean(0))
    c=result['cohort_decomposition']
    assert c.distortion_residual.abs().max()<1e-12
    assert c.reverse_kl_residual.abs().max()<1e-12
    b=result['binary_reference_metrics']
    assert b.identity_residual_1.abs().max()<1e-12
    assert b.identity_residual_2.abs().max()<1e-12
    changed=p.copy();changed[-2:]=.5
    _,_,q2,_=analyze(changed,m)
    np.testing.assert_array_equal(q,q2)


def test_unstable_reversal_ratio_is_withheld():
    frame=pd.DataFrame({'role':list('YYAATT'),'MSE':[.1,.3,.15,.25,.01,.02]})
    assert np.isnan(effects(frame,['MSE']).reversal_fraction.iloc[0])


def test_boundaries_remain_unclipped():
    p=np.array([[0,1],[0,1],[0,1],[0,1],[.1,.9],[.2,.8],[0,1],[0,1]])
    m=pd.DataFrame({'sample_id':range(8),'role':list('RRYYAATT')})
    tables,_,_,_=analyze(p,m)
    s=tables['sample_metrics'].iloc[0]
    assert s.Entropy==0 and s.MSE==0 and s.JSD==0 and np.isposinf(s.SDR_dB)


def test_count_loader_rejects_duplicates_and_inconsistent_percent(tmp_path):
    import gzip
    import io
    import tarfile
    import pytest
    from itoa.io.rejuvenation_validation import rrbs_counts
    samples=pd.DataFrame({'sample_id':['GSM1']})
    for text,error in [('1\t2\t2\t50\t5\t5\n1\t2\t2\t50\t5\t5\n','Duplicate'),
                       ('1\t2\t2\t60\t5\t5\n','inconsistent')]:
        archive=tmp_path/'input.tar'
        payload=gzip.compress(text.encode())
        with tarfile.open(archive,'w') as tar:
            member=tarfile.TarInfo('GSM1_test.cov.gz');member.size=len(payload)
            tar.addfile(member,io.BytesIO(payload))
        with pytest.raises(ValueError,match=error):
            rrbs_counts(archive,samples,tmp_path/'cache.npz')


def test_count_cache_realigns_when_sample_order_changes(tmp_path):
    import gzip
    import io
    import tarfile
    from itoa.io.rejuvenation_validation import rrbs_counts
    archive=tmp_path/'input.tar'
    with tarfile.open(archive,'w') as tar:
        for sample,methylated in [('GSM1',2),('GSM2',8)]:
            payload=gzip.compress(f'1\t2\t2\t{methylated*10}\t{methylated}\t{10-methylated}\n'.encode())
            member=tarfile.TarInfo(f'{sample}_test.cov.gz');member.size=len(payload)
            tar.addfile(member,io.BytesIO(payload))
    samples=pd.DataFrame({'sample_id':['GSM1','GSM2']})
    first=rrbs_counts(archive,samples,tmp_path/'cache.npz')[0]
    cached=rrbs_counts(archive,samples,tmp_path/'cache.npz')[0]
    reversed_counts=rrbs_counts(archive,samples.iloc[::-1],tmp_path/'cache.npz')[0]
    np.testing.assert_array_equal(first,cached)
    np.testing.assert_array_equal(first[::-1],reversed_counts)


def test_reference_split_audit_enumerates_disjoint_choices():
    from itoa.analysis.rejuvenation_validation import reference_split_sensitivity
    p=np.array([[0,1],[.01,.99],[.02,.98],[.03,.97],[.1,.9],[.2,.8],[.04,.96],[.05,.95]])
    m=pd.DataFrame({'sample_id':list('abcdefgh'),'role':list('RRYYAATT')})
    f=reference_split_sensitivity(p,m)
    assert len(f)==12 and f.reference_ids.nunique()==6
    assert (f.n_Y==2).all() and (f.n_A==2).all() and (f.n_T==2).all()
