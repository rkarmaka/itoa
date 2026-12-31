import numpy as np
import pandas as pd
import pytest
from itoa.preprocessing import CoveragePolicy,validate_calls,filter_calls,probability_estimates,pseudobulk,sampling_corrected_variance
from itoa.preprocessing.sequencing import batch_design


def calls(): return pd.DataFrame({'chrom':['1','1'],'position':[1,10],'methylated':[0,2],'coverage':[0,3]})


def test_count_validation_and_filtering():
    c=validate_calls(calls(),{'1':10},position_base=1,assembly='mm10',reference_assembly='mm10')
    assert c.position.tolist()==[0,9]
    f,q=filter_calls(c,CoveragePolicy(min_sites_per_cell=1,min_reads_per_cell=1));assert len(f)==1 and q['pass_cell']
    for bad in [calls().assign(position=[0,11]),calls().assign(methylated=[1,4]),calls().assign(coverage=[.5,3])]:
        with pytest.raises(ValueError): validate_calls(bad,{'1':10},position_base=1,assembly='mm10',reference_assembly='mm10')
    with pytest.raises(ValueError): validate_calls(calls(),{'1':10},position_base=1,assembly='mm10',reference_assembly='hg19')


def test_missing_not_imputed_by_prior():
    p=probability_estimates([0,0,2],[0,1,3],prior=(.5,.5))
    assert all(np.isnan(v[0]) for v in p.values())
    assert p['beta_mle'][1]==0 and p['beta_posterior'][1]==.25
    with pytest.raises(ValueError): probability_estimates([2],[1])


def cell_calls(): return pd.DataFrame({'cell_id':['a','b','c'],'chrom':['1']*3,'position':[0]*3,'methylated':[1,0,1],'coverage':[1,9,1]})


def test_pseudobulk_weighting_and_replicates():
    c=cell_calls()
    m=pd.DataFrame({'replicate_id':['e1','e1','e2'],'stage':['E4.5']*3,'cell_type':['Epiblast']*3},index=['a','b','c'])
    r=pseudobulk(c,m);e=pseudobulk(c,m,weighting='equal_cell')
    assert r.beta.iloc[0]==.1 and e.beta.iloc[0]==.5 and r.coverage.iloc[0]==10 and len(r)==2
    m.loc['a','replicate_id']=None
    with pytest.raises(ValueError): pseudobulk(c,m)


def test_file_aggregation_matches_pseudobulk(tmp_path):
    # Parquet aggregation needs the 'sequencing' extra (polars, pyarrow); skipped with a plain '.[test]' install.
    pytest.importorskip('polars', reason="needs the 'sequencing' extra")
    pytest.importorskip('pyarrow', reason="needs the 'sequencing' extra")
    from itoa.preprocessing.pseudobulk import aggregate_count_files
    c=cell_calls(); paths=[]
    for cell in ['a','b']:
        p=tmp_path/f'{cell}.parquet';c[c.cell_id.eq(cell)].drop(columns='cell_id').to_parquet(p);paths.append(p)
    fast=aggregate_count_files(paths).to_pandas();assert fast.beta.iloc[0]==.1 and fast.equal_cell_beta.iloc[0]==.5


def test_variance_assumptions_and_batch_confounding():
    with pytest.raises(ValueError): sampling_corrected_variance([[1],[1]],[[2],[2]],independent_replicates=False,binomial_sampling=True)
    corrected=sampling_corrected_variance([[1],[1]],[[2],[2]],independent_replicates=True,binomial_sampling=True)
    assert corrected[0]<0
    m=pd.DataFrame({'stage':['E4','E4','E5','E5'],'plate':['p1','p1','p2','p2'],'cell_type':['epi']*4})
    assert not batch_design(m)['identifiable']
