"""Reusable analysis producing tables; no dataset-specific biological constants."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..core import entropy, forward_kl, reverse_kl, jsd, mae, distortion, sdr, power_db, molecular, cohort, corrected_drift, regularize


@dataclass
class Results:
    tables: dict[str,pd.DataFrame]
    manifest: dict
    metadata: pd.DataFrame
    output: Path | None = None

    def regression(self, covariates=(), categorical=()):
        from ..statistics import regress
        table = self.tables['sample_metrics']
        molecular_table = self.tables['molecular_metrics']
        if not molecular_table.empty:
            molecular_table = molecular_table[molecular_table.reference_state.eq('All')]
            table = table.merge(molecular_table[['sample_id','region','mean_mismatch','across_cpg_error_variance']],
                                on=['sample_id','region'], how='left', validate='one_to_one')
        result,skips=regress(table,self.metadata,covariates=covariates,categorical=categorical)
        self.tables['regression_results']=result; self.tables['regression_exclusions']=skips
        self.manifest['regression']={'covariates':list(covariates),'categorical':list(categorical),'SE':'HC3','multiplicity':'BH over exported tests'}
        return result

    def bootstrap(self, **settings):
        from ..statistics.table_bootstrap import bootstrap_tables
        table = bootstrap_tables(self.tables['sample_metrics'], self.metadata, **settings)
        self.tables['bootstrap_intervals'] = table
        self.manifest['bootstrap'] = {**settings, 'uncertainty': 'fixed-reference conditional donor bootstrap; shared draws across regions'}
        return table

    def validate(self):
        checks={}
        m=self.tables['molecular_metrics']; c=self.tables['cohort_decomposition']
        for name,lhs,rhs in [('molecular',m.get('mean_mismatch'),m.get('ideal_distortion',0)+m.get('within_site_variance',0)),
                             ('regional',m.get('ideal_distortion'),m.get('mean_mismatch',0)**2+m.get('across_cpg_error_variance',0)),
                             ('cohort',c.total_distortion,c.drift+c.individual_dispersion),
                             ('information',c.reverse_kl_total,c.reverse_kl_mean+c.information_heterogeneity)]:
            if lhs is not None:
                checks[name]=bool(np.allclose(lhs,rhs,atol=1e-10,rtol=0,equal_nan=False))
        self.manifest['validation']=checks
        if not all(checks.values()): raise ValueError(f'Exact decomposition validation failed: {checks}')
        return checks

    def export(self, directory):
        from ..provenance import manifest_environment, portable_config
        import yaml
        out=Path(directory)
        if out.exists() and any(out.iterdir()): raise FileExistsError(f'Refusing to overwrite results: {out}')
        self.validate()
        raw_config=self.manifest.get('config',{})
        self.manifest.update(manifest_environment(raw_config))
        portable=portable_config(raw_config)
        manifest_export=dict(self.manifest)
        if 'config' in manifest_export: manifest_export['config']=portable
        qc=manifest_export.get('quality_control')
        if isinstance(qc,dict) and isinstance(qc.get('excluded_probe_ids'),list):
            manifest_export['quality_control']={k:v for k,v in qc.items() if k!='excluded_probe_ids'}
            manifest_export['quality_control']['excluded_probe_ids_count']=len(qc['excluded_probe_ids'])
            manifest_export['quality_control']['excluded_probe_ids_file']='quality_control.json'
        manifest_json=json.dumps(manifest_export,indent=2,default=str,allow_nan=False)
        out.mkdir(parents=True,exist_ok=True); self.output=out
        for name,table in self.tables.items(): table.to_csv(out/f'{name}.csv',index=False)
        self.metadata.to_csv(out/'evaluation_metadata.csv')
        (out/'run_manifest.json').write_text(manifest_json)
        (out/'config_resolved.yaml').write_text(yaml.safe_dump(portable))
        for name,value in [('quality_control',self.manifest.get('quality_control',{})),('validation_report',self.manifest['validation'])]:
            (out/f'{name}.json').write_text(json.dumps(value,indent=2,default=str))
        (out/'summary.md').write_text('# ITOA analysis\n\nReference mismatch is not automatically damage. See run_manifest.json for settings, exclusions and validation.\n')
        return out

    @classmethod
    def load(cls,directory):
        out=Path(directory); tables={}
        for p in out.glob('*.csv'):
            if p.stem=='evaluation_metadata': continue
            try: tables[p.stem]=pd.read_csv(p)
            except pd.errors.EmptyDataError: tables[p.stem]=pd.DataFrame()
        return cls(tables,json.loads((out/'run_manifest.json').read_text()),pd.read_csv(out/'evaluation_metadata.csv',index_col=0),out)


class Analysis:
    def __init__(self,data,reference):
        self.data,self.reference=data,reference
        if not np.array_equal(data.features.index,reference.feature_ids): raise ValueError('Reference feature alignment differs')
        if set(reference.sample_ids)&set(reference.evaluation_ids): raise ValueError('Reference/evaluation overlap')
        if data.samples.replicate_id.duplicated().any(): raise ValueError('Array cohort requires independent biological replicates')
        if data.coverage is not None: raise ValueError('Count data require coverage-aware analysis; complete-case array analysis is not appropriate')
        if not np.isfinite(data.beta).all(): raise ValueError('Array pipeline requires explicit complete feature support')

    def run(self, group_by=None, cohort_by=None, epsilon=1e-6, compute_per_cpg=True):
        d,r=self.data,self.reference
        ev=d.samples.index.get_indexer(r.evaluation_ids); ref=d.samples.index.get_indexer(r.sample_ids)
        if np.any(ev<0) or np.any(ref<0): raise ValueError('Unknown reference/evaluation IDs')
        meta=d.samples.iloc[ev].copy(); meta['time']=meta[d.time_variable]
        groups={'All':np.arange(len(d.features))}
        if group_by:
            if d.features[group_by].isna().any(): raise ValueError('Missing feature grouping')
            groups.update({str(k):np.flatnonzero(d.features[group_by].eq(k)) for k in d.features[group_by].unique() if str(k)!='All'})
        sample=[]; binary=[]; cohorts=[]; slopes=[]; skips=[]
        regularization={'method':'clip','epsilon':epsilon,'observed_affected':0,'reference_affected':0,'counting':'per region/sample use; All overlaps compartments'}
        for region,ix in groups.items():
            if not len(ix): raise ValueError(f'Empty compartment: {region}')
            q=r.q[ix]; y=r.ideal[ix]; rq,record=regularize(q,epsilon); regularization['reference_affected']+=record['affected']
            for pos,i in enumerate(ev):
                p=np.asarray(d.beta[i,ix],float); pp,record=regularize(p,epsilon); regularization['observed_affected']+=record['affected']
                base=dict(sample_id=d.samples.index[i],region=region,time=meta.time.iloc[pos],n_cpg=len(ix))
                sample.append(dict(**base,mean_beta=p.mean(),reference_beta=q.mean(),reference_entropy=entropy(q).mean(),
                    entropy=entropy(p).mean(),forward_kl=forward_kl(q,p).mean(),reverse_kl=reverse_kl(p,q).mean(),
                    forward_kl_regularized=forward_kl(q,pp).mean(),reverse_kl_regularized=reverse_kl(p,rq).mean(),
                    jsd=jsd(p,q).mean(),mae=mae(p,q),distortion=distortion(p,q),distortion_db=power_db(distortion(p,q)),sdr_db=sdr(p,q)))
                for label,mask in [('All',np.isfinite(y)),('Unmethylated',y==0),('Methylated',y==1)]:
                    if mask.any():
                        b={**base,'reference_state':label,'n_cpg':int(mask.sum()),'small_subset':bool(mask.sum()<30),'mean_beta':p[mask].mean(),**molecular(p[mask],y[mask])}
                        binary.append(b)
            for label,mask in meta.groupby(cohort_by or 'time',sort=True).indices.items():
                donor_ix=ev[mask]; accum={}; n=len(donor_ix)
                for start in range(0,len(ix),2000):
                    part=ix[start:start+2000]; p=np.asarray(d.beta[np.ix_(donor_ix,part)],float); qq=r.q[part]; qr,_=regularize(qq,epsilon)
                    # Quadratic uses biological q; reverse-KL uses the SAME explicitly regularized q throughout.
                    c=cohort(p,qq); information=cohort(p,qr)
                    for key in ['reverse_kl_total','reverse_kl_mean']: c[key]=information[key]
                    if n>1:
                        c['sample_dispersion']=p.var(0,ddof=1).mean()
                        if len(ref)>1: c['corrected_drift']=corrected_drift(p,d.beta[np.ix_(ref,part)])
                    for key,value in c.items(): accum[key]=accum.get(key,0)+value*len(part)/len(ix)
                cohorts.append(dict(region=region,cohort=label,n_donors=n,n_cpg=len(ix),**accum))
            if compute_per_cpg and pd.api.types.is_numeric_dtype(meta.time.dtype) and np.var(meta.time)>0:
                t=meta.time.to_numpy(float); centered=t-t.mean(); denom=centered@centered
                selected=ix[np.isfinite(y)]
                for start in range(0,len(selected),2000):
                    part=selected[start:start+2000]; p=np.asarray(d.beta[np.ix_(ev,part)],float); err=np.abs(p-r.ideal[part]); slope=centered@err/denom
                    for j,value in zip(part,slope): slopes.append(dict(cpg_id=d.features.index[j],region=region,reference_beta=r.q[j],ideal_state=r.ideal[j],slope=value,n_donors=len(ev)))
        tables=dict(sample_metrics=pd.DataFrame(sample),molecular_metrics=pd.DataFrame(binary),cohort_decomposition=pd.DataFrame(cohorts),per_cpg_slopes=pd.DataFrame(slopes),
                    reference_samples=pd.DataFrame({'sample_id':r.sample_ids}),evaluation_samples=pd.DataFrame({'sample_id':r.evaluation_ids}),
                    reference_probes=pd.DataFrame({'cpg_id':r.feature_ids,'reference_beta':r.q,'reference_sd':r.sd,'ideal_state':r.ideal}))
        manifest={**d.provenance,'reference':r.settings,'regularization':regularization,
                  'estimators':{'cohort_variance_ddof':0,'correction_variance_ddof':1,'correction_assumption':'independently sampled reference and evaluation donors'},
                  'skipped_modules':['joint organization: no joint observations','baseline-relative figures: no configured evaluation baseline', 'reference sensitivity and bootstrap: not automatically requested'],
                  'warnings':['Small binary subsets flagged at <30 CpGs','Near-zero centered reference power can make SDR unstable','Cross-sectional slopes are not transition rates']}
        for table in tables.values():
            for column in table:
                if len(table) and isinstance(table[column].iloc[0], np.ndarray):
                    table[column] = table[column].map(float)
        result=Results(tables,manifest,meta); result.validate(); return result
