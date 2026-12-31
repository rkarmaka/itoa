import numpy as np
import pandas as pd
import pytest
from itoa import Dataset,Reference,Analysis
from itoa.analysis import Results
from itoa.plotting import Plotter
from itoa.statistics import regress, donor_bootstrap
from itoa.io.annotations import map_intervals
from itoa.io.sequencing import from_counts, sampling_variance


def synthetic():
    rng=np.random.default_rng(3); t=np.r_[np.full(10,45),np.arange(50,80)]
    y=np.tile([0,1],8); e=.02+(t[:,None]-45)*.001+rng.uniform(-.003,.003,(len(t),16))
    p=np.where(y,1-e,e)
    return Dataset(p,pd.DataFrame({'time':t,'replicate_id':np.arange(len(t))},index=[f'd{i}' for i in range(len(t))]),pd.DataFrame({'region':['A']*8+['B']*8},index=[f'cg{i}' for i in range(16)]))


def test_pipeline(tmp_path):
    d=synthetic(); r=Reference.fit(d); result=Analysis(d,r).run(group_by='region')
    reg=result.regression(); assert (reg.loc[reg.outcome.eq('distortion'),'estimate']>0).all()
    assert all(result.validate().values()); result.export(tmp_path/'result')
    assert all(Results.load(tmp_path/'result').validate().values())
    Plotter(result).export_all(); assert len(list((tmp_path/'result'/'figures').glob('*.png')))==6
    with pytest.raises(FileExistsError): result.export(tmp_path/'result')


def test_constant_and_bootstrap():
    d=synthetic(); table=pd.DataFrame({'sample_id':d.samples.index,'region':'A','constant':np.ones(len(d.samples))})
    reg,skips=regress(table,d.samples,outcomes=['constant']); assert reg.empty and len(skips)==1
    f=lambda r,e: (e.mean(0)-r.mean(0))**2
    a=donor_bootstrap(d.beta[:5],d.beta[5:],f,replicates=10)
    b=donor_bootstrap(d.beta[:5],d.beta[5:],f,replicates=10)
    np.testing.assert_array_equal(a['draws'],b['draws'])


def test_intervals():
    p=pd.DataFrame({'chrom':['1']*4,'position':[1,10,11,21]},index=list('abcd'))
    b=pd.DataFrame({'chrom':['1','1'],'start':[0,10],'end':[10,20],'state':['A','B']})
    hit=map_intervals(p,b,position_base=1,probe_assembly='hg19',interval_assembly='hg19')
    assert list(hit[:3])==['A','A','B'] and pd.isna(hit.iloc[3])
    b.loc[1,'start']=9
    with pytest.raises(ValueError): map_intervals(p,b,position_base=1,probe_assembly='hg19',interval_assembly='hg19')


def test_sequencing():
    s=pd.DataFrame({'time':[1,2],'replicate_id':['a','b'],'cell_type':['T','T']}); f=pd.DataFrame(index=['x','y'])
    d=from_counts([[0,2],[2,3]],[[0,4],[5,5]],s,f,assembly='hg19'); assert np.isnan(d.beta[0,0])
    assert d.coverage[0,0]==0
    with pytest.raises(ValueError): sampling_variance([2],[1])
    np.testing.assert_allclose(sampling_variance([2],[4]),[1/12])


def test_categorical_stages():
    d=synthetic(); d.samples['time']=pd.Categorical(['early']*10+['late']*30)
    r=Reference.fit(d,strategy='explicit',sample_ids=list(d.samples.index[:5]))
    result=Analysis(d,r).run(group_by='region')
    assert result.tables['per_cpg_slopes'].empty
    regression=result.regression(categorical=['time'])
    assert 'mean_mismatch' in regression.outcome.values


def test_manifest_sections_and_quotes(tmp_path):
    from itoa.io.geo import read_annotation_table
    p=tmp_path/'manifest.csv'
    p.write_text('Vendor,metadata\n[Assay]\nIlmnID,CHR,MAPINFO,note\ncg1,1,11,"a,b"\n[Controls]\nx,y,z\n')
    a=read_annotation_table(p,{'id':('IlmnID',),'chr':('CHR',),'pos':('MAPINFO',)})
    assert a.iloc[0].tolist()==['cg1','1','11'] and len(a)==1
    p.write_text('IlmnID,CHR,MAPINFO\ncg1,1\n')
    with pytest.raises(ValueError): read_annotation_table(p,{'id':('IlmnID',),'chr':('CHR',),'pos':('MAPINFO',)})


def test_corrected_variance_negative():
    from itoa.io.sequencing import corrected_between_sample_variance
    assert corrected_between_sample_variance([[2],[2]],[[4],[4]])[0]<0


def test_generic_config(tmp_path):
    import yaml
    d=synthetic()
    pd.DataFrame(d.beta,index=d.samples.index,columns=d.features.index).to_csv(tmp_path/'beta.csv')
    d.samples.to_csv(tmp_path/'samples.csv'); d.features.to_csv(tmp_path/'features.csv')
    config={'adapter':'arrays','input':{'matrix':'beta.csv','samples':'samples.csv','features':'features.csv','orientation':'sample_by_feature','scale':'beta'}}
    (tmp_path/'config.yaml').write_text(yaml.safe_dump(config))
    loaded=Dataset.from_config(tmp_path/'config.yaml')
    np.testing.assert_allclose(loaded.beta,d.beta,rtol=0,atol=1e-15)
    assert loaded.samples.index.equals(d.samples.index)


def test_adjustment_and_paired_contrast():
    from itoa.statistics import paired_contrast
    d=synthetic(); n=len(d.samples); d.samples['covariate']=np.linspace(-1,1,n); d.samples.loc[d.samples.index[0],'covariate']=np.nan
    # Not collinear with time: random covariate, with one known excluded donor.
    d.samples['covariate']=np.random.default_rng(8).normal(size=n); d.samples.loc[d.samples.index[0],'covariate']=np.nan
    table=pd.concat([pd.DataFrame({'sample_id':d.samples.index,'region':r,'outcome':s*d.samples.time.to_numpy()+np.sin(np.arange(n))*.01}) for r,s in [('A',.2),('B',.1)]])
    fitted,_=paired_contrast(table,d.samples,'A','B','outcome',covariates=['covariate'])
    np.testing.assert_allclose(fitted.estimate,.1,atol=1e-12)
    assert (fitted.n==n-1).all()


def test_conditional_bootstrap_shared_baseline():
    from itoa.statistics.table_bootstrap import bootstrap_tables
    d=synthetic(); d.samples['group']=np.where(d.samples.time==45,'baseline','later')
    result=Analysis(d,Reference.fit(d)).run(group_by='region')
    interval=bootstrap_tables(result.tables['sample_metrics'],result.metadata,cohort_by='group',baseline='baseline',replicates=10)
    zero=interval[interval.cohort.eq('baseline')&interval['mode'].eq('baseline_change')]
    assert (zero[['point','ci_low','ci_high']].to_numpy()==0).all()


def test_reference_bootstrap():
    from itoa.statistics.stratified import stratified_reference_bootstrap
    d=synthetic(); d.samples['group']=np.where(d.samples.time==45,'baseline','later'); r=Reference.fit(d)
    tables,settings=stratified_reference_bootstrap(d,r,group_by='region',cohort_by='group',replicates=3,max_features=5)
    table=tables['bootstrap_replicates']; all_rows=table[table.reference_state.eq('All')]
    np.testing.assert_allclose(all_rows.total_distortion,all_rows.drift+all_rows.individual_dispersion,atol=1e-12)
    zero=all_rows[all_rows.cohort.eq('baseline')]
    assert (zero.delta_total_distortion==0).all() and settings['equal_donor_count']==5


def test_mesa_adapter_small_files(tmp_path):
    from itoa.io.mesa import load
    samples=[str(100001+i) for i in range(6)]
    metadata=tmp_path/'geo.txt'
    metadata.write_text('!Sample_title\t'+ '\t'.join('"'+s+' monocyte"' for s in samples)+'\n!Sample_geo_accession\t'+ '\t'.join('"GSM'+s+'"' for s in samples)+'\n!Sample_characteristics_ch1\t'+ '\t'.join('"age: 45"' for _ in samples)+'\n!series_matrix_table_begin\n')
    annotation=tmp_path/'manifest.csv'; annotation.write_text('[Assay]\nIlmnID,CHR,MAPINFO,Genome_Build\ncg1,1,1,37\ncg2,1,11,37\ncg3,1,12,37\n[Controls]\n')
    bed=tmp_path/'regions.bed'; bed.write_text('chr1\t0\t10\t1_TssA\nchr1\t10\t20\t13_ReprPC\n')
    matrix=tmp_path/'matrix.txt'; cols=['ID_REF']+[c for s in samples for c in [s+'.Mvalue',s+'.detectionPval']]
    matrix.write_text('\t'.join(cols)+'\n'+'\n'.join('\t'.join([probe]+[str(v) for _ in samples for v in [m,p]]) for probe,m,p in [('cg1',0,.001),('cg2',2,.001),('cg3',1,.1)]))
    config={'input':{'matrix':str(matrix),'metadata':str(metadata),'annotation':str(annotation),'intervals':str(bed),'assembly':'hg19','interval_assembly':'hg19','scale':'m','detection_threshold':.01},'regions':{'Active_TSS':[1],'PRC2_Strong':[13]}}
    d=load(config)
    assert d.beta.shape==(6,2) and d.provenance['quality_control']['excluded_probe_ids']==['cg3']
    np.testing.assert_allclose(d.beta[0],[.5,.8],atol=1e-7)
    assert list(d.features.region)==['Active_TSS','PRC2_Strong']


def test_site_slopes_match_independent_hc3_fit():
    import statsmodels.api as sm
    from itoa.statistics.slopes import site_slopes
    d=synthetic(); d.samples['covariate']=np.random.default_rng(14).normal(size=len(d.samples)); r=Reference.fit(d)
    slopes=site_slopes(d,r,covariates=['covariate'])
    meta=d.samples.loc[r.evaluation_ids]; indices=d.samples.index.get_indexer(meta.index)
    fit=sm.OLS(np.abs(d.beta[indices,0]-r.ideal[0]),sm.add_constant(meta[['time','covariate']])).fit(cov_type='HC3')
    np.testing.assert_allclose(slopes.slope.iloc[0],fit.params['time'],atol=1e-12)
    np.testing.assert_allclose(slopes.se_hc3.iloc[0],fit.bse['time'],atol=1e-12)


def test_fetal_adapter_blank_header_and_alignment(tmp_path):
    import gzip
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('fetal_adapter',Path(__file__).resolve().parents[2]/'config/datasets/fetal_brain/adapter.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    path=tmp_path/'matrix.gz'
    with gzip.open(path,'wt') as f:
        f.write('\n!Sample_geo_accession\t"GSM1"\t"GSM2"\n!Sample_title\t"Brain 1"\t"Brain 2"\n!Sample_data_processing\t"Normalized beta values"\t"Normalized beta values"\n!Sample_characteristics_ch1\t"days post-conception: 40"\t"days post-conception: 70"\n!series_matrix_table_begin\n"ID_REF"\t"GSM1"\t"GSM2"\ncg1\t0.2\t0.3\n!series_matrix_table_end\n')
    annotation=tmp_path/'manifest.csv'; annotation.write_text('IlmnID,CHR,MAPINFO,Genome_Build\ncg1,1,1,37\n')
    d=module.load({'input':{'matrix':str(path),'annotation':str(annotation),'scale':'beta'}})
    assert d.beta.shape==(2,1) and list(d.samples.time)==[40,70]


def test_config_can_name_an_adapter_file_beside_it(tmp_path):
    """adapter: <file>.py:<function> loads the adapter from the configuration's folder (no PYTHONPATH needed)."""
    from itoa.io.arrays import from_config
    (tmp_path/'my_adapter.py').write_text(
        'import numpy as np, pandas as pd\nfrom itoa import Dataset\n'
        'def load(config):\n'
        '    s=pd.DataFrame({"time":[1,2],"replicate_id":["a","b"]},index=["s1","s2"])\n'
        '    f=pd.DataFrame(index=["cg1"])\n'
        '    return Dataset(np.array([[0.1],[0.2]]),s,f,provenance={"matrix":config["input"]["matrix"]})\n')
    (tmp_path/'config.yaml').write_text('adapter: my_adapter.py:load\nroot: data\ninput: {matrix: m.csv}\n')
    d=from_config(tmp_path/'config.yaml')
    assert d.beta.shape==(2,1) and d.provenance['matrix']==str((tmp_path/'data'/'m.csv').resolve())


def test_baseline_matching_and_ranked_signals():
    from itoa.statistics.sampling import match_reference_sites
    from itoa.analysis.signals import signal_table
    d=synthetic(); r=Reference.fit(d)
    matched=match_reference_sites(d.features,r,'A','B',ideal_state=0)
    assert matched.groupby('region').size().nunique()==1
    assert np.all(r.ideal[d.features.index.get_indexer(matched.cpg_id)]==0)
    signals=signal_table(d,r,max_features=3)
    assert signals.cpg_id.nunique()==3 and signals.position_type.str.contains('not genomic').all()


def test_reference_sensitivity_metadata():
    from itoa.statistics.sensitivity import reference_sensitivity
    d=synthetic(); raw,refs=reference_sensitivity(d,[{'seed':42},{'seed':43}],analysis_settings={'group_by':'region'})
    assert len(refs)==2 and raw.sensitivity_run.nunique()==2 and 'mean_mismatch' in raw
    assert all(r['binary_reselected'] for r in refs)


def test_standalone_statistical_alignment_and_bootstrap_boundaries():
    from itoa.statistics.slopes import site_slopes
    from itoa.statistics.stratified import stratified_reference_bootstrap
    d=synthetic(); d.samples['group']=np.where(d.samples.time==45,'baseline','later'); r=Reference.fit(d)
    reordered=Dataset(d.beta[:,::-1],d.samples,d.features.iloc[::-1])
    with pytest.raises(ValueError,match='alignment'): site_slopes(reordered,r)
    with pytest.raises(ValueError,match='alignment'): stratified_reference_bootstrap(reordered,r,group_by='region',cohort_by='group',replicates=2)
    d.beta[:]=0; r=Reference.fit(d)
    with pytest.raises(ValueError,match='Nonfinite bootstrap'): stratified_reference_bootstrap(d,r,group_by='region',cohort_by='group',replicates=2)
    assert np.isnan(Reference.fit(d,assign_binary=False).ideal).all()


def test_regress_skips_unit_leverage_and_avoids_time_prefix_collision():
    d=synthetic(); n=len(d.samples)
    d.samples['plate']=['P1']*(n-1)+['P_singleton']
    table=pd.DataFrame({'sample_id':d.samples.index,'region':'A','y':0.01*d.samples.time.to_numpy()+np.sin(np.arange(n))*0.002})
    reg,skips=regress(table,d.samples,covariates=['plate'],categorical=['plate'],outcomes=['y'])
    assert list(reg.model)==['unadjusted'] and np.isfinite(reg.q_value).all()
    assert len(skips)==1 and 'unit leverage' in skips.reason.iloc[0]

    # Categorical time must not pull in a covariate whose name starts with '<time>_'.
    d2=synthetic(); d2.samples['time']=pd.Categorical(['early']*10+['late']*30)
    d2.samples['time_batch']=np.random.default_rng(7).normal(size=len(d2.samples))
    t2=pd.DataFrame({'sample_id':d2.samples.index,'region':'A','y':np.r_[np.zeros(10),np.ones(30)]+np.random.default_rng(1).normal(0,0.05,40)})
    reg2,_=regress(t2,d2.samples,covariates=['time_batch'],categorical=['time'],outcomes=['y'])
    assert set(reg2.term)=={'time_late'} and 'time_batch' not in set(reg2.term)


def test_from_config_honors_data_root_and_export_writes_portable_paths(tmp_path, monkeypatch):
    import json, yaml
    repo=tmp_path/'repo'; data_ext=tmp_path/'ext_data'; out=tmp_path/'out'
    (repo/'pyproject.toml').parent.mkdir(parents=True)
    (repo/'pyproject.toml').write_text('[project]\nname = "x"\n')
    (data_ext/'ds').mkdir(parents=True)
    d=synthetic()
    pd.DataFrame(d.beta,index=d.samples.index,columns=d.features.index).to_csv(data_ext/'ds'/'beta.csv')
    d.samples.to_csv(data_ext/'ds'/'samples.csv'); d.features.to_csv(data_ext/'ds'/'features.csv')
    cfg_dir=repo/'config'/'datasets'/'ds'; cfg_dir.mkdir(parents=True)
    cfg={'adapter':'arrays','root':'../../..','input':{'matrix':'data/ds/beta.csv','samples':'data/ds/samples.csv',
         'features':'data/ds/features.csv','orientation':'sample_by_feature','scale':'beta'}}
    (cfg_dir/'config.yaml').write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv('ITOA_REPO_ROOT',str(repo))
    monkeypatch.setenv('ITOA_DATA_ROOT',str(data_ext))
    loaded=Dataset.from_config(cfg_dir/'config.yaml')
    loaded.provenance['quality_control']={'excluded_probe_ids':['cg_bad_1','cg_bad_2'],'retained_probes':16}
    assert loaded.beta.shape==d.beta.shape
    res=Analysis(loaded,Reference.fit(loaded)).run(group_by='region')
    res.export(out)
    manifest=json.loads((out/'run_manifest.json').read_text())
    qc_saved=json.loads((out/'quality_control.json').read_text())
    resolved=yaml.safe_load((out/'config_resolved.yaml').read_text())
    assert str(tmp_path) not in (out/'run_manifest.json').read_text()
    assert str(tmp_path) not in (out/'config_resolved.yaml').read_text()
    assert resolved['input']['matrix']=='<data_root>/ds/beta.csv'
    assert manifest['input_files']['matrix']['path']=='<data_root>/ds/beta.csv'
    assert 'excluded_probe_ids' not in manifest['quality_control']
    assert manifest['quality_control']['excluded_probe_ids_count']==2
    assert qc_saved['excluded_probe_ids']==['cg_bad_1','cg_bad_2']
    assert 'git_dirty' in manifest and manifest['package_version']
