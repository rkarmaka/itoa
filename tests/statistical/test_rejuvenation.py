import numpy as np
import pandas as pd
import pytest
from itoa.analysis.rejuvenation import metrics, binary_metrics, paired_effects


def test_exact_boundaries_and_identity():
    p=np.array([0.,1.,.2,.8]); q=np.array([0.,1.,0.,1.])
    m=metrics(p,q)
    assert m['MSE']==pytest.approx(.02)
    assert np.isfinite(m['KL_forward_regularized'])
    b=binary_metrics(p,q)
    assert b['N_M']==pytest.approx(b['IdealDistortion']+b['V_M'])
    assert b['IdealDistortion']==pytest.approx(b['N_M']**2+b['ErrorVariance'])
    assert np.isinf(binary_metrics(1-q,q)['L_I'])
    assert metrics(q,q)['SDR_dB']==np.inf
    assert metrics(q,q)['JSD']==pytest.approx(0)
    assert np.isnan(metrics(p,np.full(4,.5))['SDR_dB'])


def test_match_experiment_before_donor_reduction():
    rows=[]
    for exp,t,c in [('1',.2,.1),('2',.6,.2)]:
        for status,v in [('successful',t),('mock',c)]:
            rows.append(dict(donor_id='O1', duration_days=13, stage='recovered', experiment=exp,status=status,MSE=v))
    # An unmatched experiment must not contaminate the paired estimate.
    rows.append(dict(donor_id='O2',duration_days=13,stage='recovered',experiment='1',status='mock',MSE=.9))
    z=paired_effects(pd.DataFrame(rows),['MSE'])
    assert len(z)==1
    assert z.iloc[0].delta==pytest.approx(.25)
    assert z.iloc[0].matched_experiments==2
    assert z.iloc[0].relative_reduction==pytest.approx(1-.4/.15)


def test_invalid_probability_rejected():
    with pytest.raises(ValueError): metrics([1.1],[.5])


def test_processed_matrix_pairs_detection_columns_and_checks_sample_order(tmp_path):
    import gzip
    from itoa.io.rejuvenation import matrix_chunks
    path=tmp_path/'processed.txt.gz'
    with gzip.open(path,'wt') as f:
        f.write('ID_REF,A,Detection Pval,B,Detection Pval\ncg1,0.2,0.001,0.8,0.03\n')
    probes,beta,pval=next(matrix_chunks(path,['A','B']))
    assert list(probes)==['cg1']
    np.testing.assert_allclose(beta,[[.2,.8]])
    np.testing.assert_allclose(pval,[[.001,.03]])
    with pytest.raises(ValueError,match='order'):
        next(matrix_chunks(path,['B','A']))


def test_relative_change_is_undefined_for_zero_control():
    rows=[dict(donor_id='O1',duration_days=10,stage='recovered',experiment='1',status=s,MSE=v)
          for s,v in [('successful',.1),('mock',0.)]]
    z=paired_effects(pd.DataFrame(rows),['MSE']).iloc[0]
    assert z.delta==pytest.approx(.1)
    assert np.isnan(z.relative_reduction)
    assert np.isnan(z.gain_db)
