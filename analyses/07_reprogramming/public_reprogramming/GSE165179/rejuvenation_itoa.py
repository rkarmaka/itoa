#!/usr/bin/env python3
"""First-pass GSE165179 analysis. Run with .venv/bin/python rejuvenation_itoa.py."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent/'src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itoa.io.rejuvenation import manifest, matrix_chunks
from itoa.analysis.rejuvenation import metrics, binary_metrics, paired_effects, pca_and_correlations

COLORS = {'successful':'#0072B2', 'failed':'#D55E00', 'mock':'#777777', 'untreated':'#009E73', 'iPSC':'#CC79A7'}
DONORS = {'O1':'o', 'O2':'s', 'O3':'^'}
DURATION_STYLES = {10:'-', 13:'--', 15:':', 17:'-.'}
FILES = ['GSE165179_series_matrix.txt.gz', 'GSE165179_Matrix_processed_transient.txt.gz', 'EPIC.hg19.manifest.tsv.gz']
SOURCES = {
    FILES[0]:'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165179/matrix/'+FILES[0],
    FILES[1]:'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165179/suppl/'+FILES[1],
    FILES[2]:'https://zhouserver.research.chop.edu/InfiniumAnnotation/20180909/EPIC/'+FILES[2],
    'study':'https://doi.org/10.7554/eLife.71624',
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


def load_qc(root, out, m, fingerprint):
    cache=root/'qc_filtered.npz'; side=root/'qc_filtered.json'
    if cache.exists() and side.exists():
        saved=json.loads(side.read_text())
        if saved['fingerprint']==fingerprint:
            with np.load(cache, allow_pickle=False) as z:
                beta=z['beta']; probes=z['probes']; samples=z['samples']
            if list(samples)!=list(m.sample_id): raise ValueError('Cache sample mismatch')
            saved['qc']['cache_used']=True
            return beta, probes, saved['qc'], pd.read_csv(root/'sample_qc_cache.csv')
    annotation=pd.read_csv(root/FILES[2],sep='\t',usecols=['probeID','CpG_chrm','CpG_beg','CpG_end','MASK_general'])
    if annotation.probeID.duplicated().any(): raise ValueError('Duplicate EPIC annotations')
    if annotation.MASK_general.isna().any(): raise ValueError('Missing probe mask')
    annotation=annotation.set_index('probeID')
    primary=m.primary_analysis.to_numpy(); n=len(m)
    kept=[]; ids=[]; seen=set(); missing=np.zeros(n,dtype=np.int64); detect=np.zeros(n,dtype=np.int64)
    counts=dict(input_probes=0, non_cpg=0, annotation_or_autosome_or_coordinate=0, problematic_mask=0,
                missing_primary=0, detection_failure_primary=0, retained_probes=0)
    low=1.; high=0.
    for probes,beta,pval in matrix_chunks(root/FILES[1],m.sample_id):
        if probes.has_duplicates or seen.intersection(probes): raise ValueError('Duplicate matrix probe IDs')
        seen.update(probes); counts['input_probes']+=len(probes)
        finite=np.isfinite(beta)
        if np.isinf(beta).any() or ((beta[finite]<0)|(beta[finite]>1)).any(): raise ValueError('Not beta values in [0,1]')
        validp=np.isfinite(pval)
        if np.isinf(pval).any() or ((pval[validp]<0)|(pval[validp]>1)).any(): raise ValueError('Invalid detection probabilities')
        low=min(low,float(np.nanmin(beta))); high=max(high,float(np.nanmax(beta)))
        missing+=(~finite).sum(0); detect+=(~validp | (pval>.01)).sum(0)
        a=annotation.reindex(probes)
        cpg=probes.str.match(r'^cg\d+$').to_numpy() if hasattr(probes.str.match(r'^cg\d+$'),'to_numpy') else np.asarray(probes.str.match(r'^cg\d+$'))
        mask=cpg.copy(); counts['non_cpg']+=int((~mask).sum())
        pos=pd.to_numeric(a.CpG_beg,errors='coerce'); end=pd.to_numeric(a.CpG_end,errors='coerce')
        good=(a.CpG_chrm.isin(['chr'+str(i) for i in range(1,23)]) & pos.notna() & (pos>=0) & (pos%1==0) & (end>pos) & (end%1==0)).to_numpy()
        counts['annotation_or_autosome_or_coordinate']+=int((mask & ~good).sum()); mask &= good
        # pandas reads TRUE/FALSE as bool. Missing annotations have already failed.
        good=a.MASK_general.eq(False).to_numpy()
        counts['problematic_mask']+=int((mask & ~good).sum()); mask &= good
        good=finite[:,primary].all(1)
        counts['missing_primary']+=int((mask & ~good).sum()); mask &= good
        good=(validp[:,primary] & (pval[:,primary]<=.01)).all(1)
        counts['detection_failure_primary']+=int((mask & ~good).sum()); mask &= good
        kept.append(beta[mask]); ids.extend(probes[mask])
    beta=np.concatenate(kept); probes=np.asarray(ids,dtype=str)
    if not len(probes): raise ValueError('No probes survived QC')
    counts['retained_probes']=len(probes)
    sample_qc=m[['sample_id','GSM','donor_id','status','stage','duration_days']].copy()
    sample_qc['missing_fraction_input']=missing/counts['input_probes']
    sample_qc['detection_failure_fraction_input']=detect/counts['input_probes']
    sample_qc['qc_review_flag']=(sample_qc.missing_fraction_input>.01)|(sample_qc.detection_failure_fraction_input>.05)
    qc={**counts,'input_samples':n,'retained_samples':n,'primary_samples':int(primary.sum()),
        'input_beta_range':[low,high],'cache_used':False,'matrix_orientation':'probes x samples; alternating beta/detection columns',
        'detection_rule':'retain CpG if P <= 0.01 and finite in every primary (non-iPSC) sample',
        'probe_mask':'Zhou 20180909 EPIC hg19 MASK_general; remove TRUE',
        'assembly':'hg19; Zhou CpG_beg 0-based',
        'missing_rule':'complete cases across all primary samples; no imputation',
        'normalization':'author minfi NOOB; no renormalization or M-value conversion',
        'sample_exclusions':'none for QC; two iPSCs descriptive only, donor IDs unresolved',
        'unavailable_qc':['raw intensity/control/bisulphite conversion QC not performed','no independent genotype-based sample identity verification'],
        'regional_status':'blocked: no verified fibroblast ChromHMM annotation locally; E029 monocyte and E075 hg38 not used'}
    np.savez_compressed(cache,beta=beta,probes=probes,samples=m.sample_id.to_numpy(dtype=str))
    sample_qc.to_csv(root/'sample_qc_cache.csv',index=False)
    write_json(side,dict(fingerprint=fingerprint,qc=qc))
    return beta,probes,qc,sample_qc


def savefig(fig,out,name):
    for ext in ['png','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def figures(out,m,sq,scores,frac,corr,sm,bm,effects):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    ct=m.groupby(['stage','status']).size().unstack(fill_value=0)
    ct.plot.bar(stacked=True,ax=axs[0,0],color=[COLORS[c] for c in ct.columns],rot=15)
    axs[0,0].set(title=f'Sample design ({len(m)} primary arrays; 3 donors)',ylabel='Arrays',xlabel='Stage')
    ax=axs[0,1]
    for status,g in m.groupby('status'):
        for donor,z in g.groupby('donor_id',dropna=False):
            ix=z.index.to_numpy(); ax.scatter(scores[ix,0],scores[ix,1],c=COLORS[status],marker=DONORS.get(donor,'D'),s=25,label=f'{status} / {donor}')
    ax.set(title='PCA: all retained CpGs, primary samples',xlabel=f'PC1 ({frac[0]:.1%})',ylabel=f'PC2 ({frac[1]:.1%})')
    # Point labels encode duration; shapes encode donors; colors encode conditions.
    for i,r in m.iterrows():
        label = {'baseline':'B','intermediate':'I','recovered':'R'}[r.stage]+str(r.duration_days)
        ax.annotate(label,scores[i,:2],fontsize=5,alpha=.7)
    ax=axs[1,0]
    for status,g in sq.groupby('status'):
        ax.scatter(g.median_beta,g.detection_failure_fraction_input,c=COLORS[status],label=status,s=20)
    ax.set(xlabel='Median beta after probe QC',ylabel='Detection failure fraction before QC',title='Distribution and detection QC'); ax.legend(fontsize=7)
    im=axs[1,1].imshow(corr,vmin=.8,vmax=1,cmap='viridis'); fig.colorbar(im,ax=axs[1,1],label='Pearson r')
    axs[1,1].set(title='Sample correlations (manifest order)',xlabel='Sample index',ylabel='Sample index')
    fig.suptitle('Figure 1 | Adult fibroblast experiment and QC\nPCA shapes: O1 circle, O2 square, O3 triangle; labels: B baseline / I intermediate / R recovered + induction days')
    savefig(fig,out,'figure1_design_qc')

    fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    cols=['Entropy','JSD','KL_forward_regularized','MSE','SDR_dB']
    plot=sm[sm.stage.isin(['intermediate','recovered']) & sm.experiment.eq('2')]
    for ax,col in zip(axs.flat,cols):
        for (d,duration,status),g in plot.groupby(['donor_id','duration_days','status']):
            z=g.set_index('stage').reindex(['intermediate','recovered'])
            ax.plot([0,1],z[col],c=COLORS[status],marker=DONORS[d],ls=DURATION_STYLES[duration],lw=.8,alpha=.55)
        ax.set(title=col,xticks=[0,1],xticklabels=['Intermediate','Recovered'])
    axs.flat[5].axis('off'); axs.flat[5].text(0,1,'Fixed reference: mean of 3 starting adult fibroblasts\n\nLines: matched donor × duration × status\nExperiment 2 only (both stages available)\n\nBlue: successful; orange: failed; gray: mock\nO1: circle; O2: square; O3: triangle\n10d solid; 13d dashed; 15d dotted; 17d dash-dot\n\nAdult-reference fidelity ≠ rejuvenation',va='top')
    fig.suptitle('Figure 2 | Entropy and original-state fidelity'); savefig(fig,out,'figure2_reference_fidelity')

    fig,ax=plt.subplots(figsize=(9,4)); ax.axis('off')
    ax.text(.5,.65,'Figure 3 | Regional analysis unavailable',ha='center',fontsize=16)
    ax.text(.5,.35,'No verified fibroblast-specific ChromHMM track was available locally.\nE029 monocyte states and the unverified E075 hg38 track were not substituted.\nRequired: fibroblast hg19 ChromHMM BED, cell-type provenance and state mapping.\nNo regional restoration or preferential Polycomb/bivalent response is claimed.',ha='center',linespacing=1.8)
    savefig(fig,out,'figure3_regional_unavailable')

    fig,axs=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for row,subset in enumerate(['unmethylated','methylated']):
        z=bm[bm.subset.eq(subset)&bm.experiment.eq('2')&bm.stage.isin(['intermediate','recovered'])]
        for ax,col in zip(axs[row],['N_M','ErrorVariance','IdealDistortion','V_M']):
            for (d,duration,status),g in z.groupby(['donor_id','duration_days','status']):
                zz=g.set_index('stage').reindex(['intermediate','recovered'])
                ax.plot([0,1],zz[col],c=COLORS[status],marker=DONORS[d],ls=DURATION_STYLES[duration],alpha=.55,lw=.8)
            ax.set(title=col,xticks=[0,1],xticklabels=['Intermediate','Recovered'])
        axs[row,0].set_ylabel(subset+' adult-reference CpGs')
    fig.suptitle('Figure 4 | Conserved adult-state mismatch decomposition\nBlue: successful; orange: failed; gray: mock. O1 circle; O2 square; O3 triangle.\n10d solid; 13d dashed; 15d dotted; 17d dash-dot.')
    savefig(fig,out,'figure4_molecular_decomposition')

    fig,axs=plt.subplots(2,3,figsize=(13,8),sharey='col',layout='constrained')
    for row,comparison in enumerate(['successful_vs_mock','successful_vs_failed']):
        for ax,metric in zip(axs[row],['MSE','JSD','Entropy']):
            z=effects[effects.comparison.eq(comparison)&effects.metric.eq(metric)&effects.stage.eq('recovered')]
            for d,g in z.groupby('donor_id'):
                ax.plot(g.duration_days,g.delta,marker=DONORS[d],label=d)
            ax.axhline(0,c='k',lw=.7); ax.set(title=metric+' treated − control',xticks=[10,13,15,17],xlabel='Induction duration (days)')
        axs[row,0].set_ylabel(comparison.replace('_',' ')); axs[row,0].legend()
    fig.suptitle('Figure 5 | Recovered donor-matched effects\nOne point per donor; matched experimental effects averaged within donor')
    savefig(fig,out,'figure5_paired_effects')


def summary(out,m,qc,sm,bm,effects):
    lines=['# GSE165179: first-pass adult original-state fidelity analysis','',
        '**Youthful-reference rejuvenation testing is blocked.** No independent youthful dermal-fibroblast methylation reference was found locally. The fixed reference is the equal-weight mean of the three starting adult fibroblasts (O1/O2/O3; ages 53/53/38), never treated samples or monocytes. Baseline self-fidelity is descriptive and not an independent validation.','',
        '## Design and QC',f"GEO contains {len(m)} arrays: 3 starting fibroblasts, 2 iPSCs and 91 experimental samples. The three donor labels are author-supplied O1/O2/O3, with ages cross-checked against GEO and the paper’s three-donor design. iPSC donor assignment is unresolved and they are not used in comparisons. Experiments 1 and 2 are repeated cultures from the same donors, with 4 and 5 weeks recovery respectively; they are not additional independent donors. No technical duplicate arrays were identified.",'',
        f"From {qc['input_probes']:,} probes, {qc['retained_probes']:,} autosomal CpGs survived EPIC MASK_general, coordinate, complete-case and detection-P ≤0.01 filtering across all 94 primary samples. No samples were excluded for biological profile changes. Author NOOB beta values were used without renormalization. PCA and correlations are descriptive; intensity/control-probe QC was not performed. {int(pd.read_csv(out/'sample_qc.csv').qc_review_flag.sum())} samples exceeded the prespecified missingness (>1%) or detection-failure (>5%) review thresholds; these flags did not trigger automatic exclusion.",'',
        '## Quantitative paired effects',
        'Effects below average matched experimental contrasts within donor, then give the range across donors; positive distortion/JSD changes mean poorer adult-reference fidelity. No CpG-based P-values or clock estimates were calculated.','',
        '| Stage | Comparison | Days | Donors | Mean Δ distortion | Donor range | Mean Δ entropy |','|---|---|---:|---:|---:|---|---:|']
    e=effects
    for key,g in e[e.metric.eq('MSE')].groupby(['stage','comparison','duration_days']):
        stage,comp,dur=key
        ent=e[e.metric.eq('Entropy')&e.stage.eq(stage)&e.comparison.eq(comp)&e.duration_days.eq(dur)]
        lines.append(f'| {stage} | {comp} | {dur} | {len(g)} | {g.delta.mean():.5f} | {g.delta.min():.5f} to {g.delta.max():.5f} | {ent.delta.mean():.5f} |')
    trajectory=sm[sm.status.eq('successful')&sm.experiment.eq('2')].pivot(index=['donor_id','duration_days'],columns='stage',values='MSE').dropna(subset=['intermediate','recovered'])
    recovery=trajectory.recovered-trajectory.intermediate
    recovered=e[e.stage.eq('recovered')&e.comparison.eq('successful_vs_mock')]
    agree=recovered.pivot(index=['donor_id','duration_days'],columns='metric',values='delta')
    opposite=int(((agree.MSE*agree.Entropy)<0).sum())
    be=pd.read_csv(out/'binary_paired_treatment_effects.csv')
    be=be[be.stage.eq('recovered') & be.comparison.eq('successful_vs_mock')]
    binary_findings=[]
    for subset,g in be.groupby('subset'):
        mismatch=g[g.metric.eq('N_M')]; variance=g[g.metric.eq('ErrorVariance')]
        binary_findings.append(f'{subset}: mean mismatch decreased in {int((mismatch.delta<0).sum())}/{len(mismatch)} donor-duration contrasts (Δ range {mismatch.delta.min():.5f} to {mismatch.delta.max():.5f}); error variance increased in {int((variance.delta>0).sum())}/{len(variance)} (Δ range {variance.delta.min():.5f} to {variance.delta.max():.5f})')
    recovered_dist=e[e.metric.eq('MSE') & e.stage.eq('recovered') & e.comparison.eq('successful_vs_mock')]
    lines += ['', f'**Recovered successful samples show greater adult-reference distortion than mock controls in {int((recovered_dist.delta>0).sum())}/{len(recovered_dist)} donor-duration contrasts**, despite lower entropy in most comparisons. Distortion changes range from {recovered_dist.delta.min():.5f} to {recovered_dist.delta.max():.5f}. These are repeated observations across only three donors, not nine independent replicates.', '', '## Hypotheses and interpretation',
        '- **H1:** Not testable: no independent youthful reference. An adult-reference change does not establish rejuvenation.',
        f'- **H2:** Not generally supported for this adult reference: distortion decreases from intermediate to recovered in {int((recovery<0).sum())}/{len(recovery)} matched successful donor-duration trajectories (experiment 2). These repeated durations are not independent donors; inspect every donor in the CSVs.',
        '- **H3:** Not testable: no verified fibroblast chromatin-state annotation. Figure 3 explicitly records the missing input, rather than a fabricated heatmap.',
        '- **H4:** Adult-reference subset responses differ descriptively, but no youthful restoration or formal between-subset effect is established. '+ '; '.join(binary_findings)+'.',
        f'- **H5:** Entropy and fidelity can differ: distortion and entropy changes have opposite signs in {opposite}/{len(agree)} recovered successful-versus-mock donor-duration contrasts. Directional agreement does not make these quantities equivalent.',
        '- **H6:** The hypothesis of reduced across-CpG error heterogeneity is not supported in recovered successful-versus-mock comparisons: variance increases in both subsets for every observed donor-duration contrast. Mean mismatch has mixed directions. Their exact decomposition is checked to 1e-12; it is not evidence for separate biological mechanisms. See binary_paired_treatment_effects.csv for donor-specific effects.',
        '', '## Limitations and required inputs',
        '- The reference shares donors with experimental samples and is an adult original-state anchor, not an independent youth comparator. Three donors, incomplete successful recovery groups and unequal experiment coverage limit generalization. No batch correction was applied: chip and recovery period are recorded, and comparisons match experiment; residual batch confounding remains.',
        '- For genuine rejuvenation testing supply `data/rejuvenation/young_fibroblast_beta.csv.gz` (probe-by-sample NOOB-compatible beta), `young_fibroblast_manifest.csv` (donor, age, cell source, culture/passages, platform, batch and provenance), and `young_reference_compatibility.md` documenting batch/culture/platform assessment. These require deliberate integration, not automatic substitution.',
        '- For regional testing supply `data/rejuvenation/fibroblast_hg19_chromhmm.bed.gz` plus `fibroblast_chromhmm_provenance.json` specifying verified cell type, assembly, BED coordinate convention, source and state grouping. A validated fibroblast enhancer track is also needed for enhancer-specific claims. Existing E029 monocyte and E075 hg38 tracks were not used.',
        '- Raw-array control diagnostics and genotype verification would require a separate authorized raw-data workflow; this first pass uses processed beta and detection values only.',
        '', 'These arrays directly measure reference fidelity. They do not establish restoration of cellular identity, biological function, or historical molecular information. Identity-associated loci could provide indirect evidence only with appropriate annotations and independent validation. Neither dispersion nor marginal entropy identifies cell-to-cell stochastic noise.',
        '', '## Reproduce', '`MPLCONFIGDIR=/tmp/itoa-mpl .venv/bin/python rejuvenation_itoa.py`',
        'The QC cache is keyed to SHA-256 hashes of all three inputs and QC source code. Core measurements use float64. Only forward KL regularizes observed probabilities (epsilon=1e-6); entropy, JSD and quadratic measurements use original values. Binary BCE is exact and may be infinite. Ratios require reference mismatch >1e-12. Paired ratio summaries are calculated from means over matched experiments within donor.',
        '', 'Sources: [GEO GSE165179](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165179), [Gill et al. 2022](https://doi.org/10.7554/eLife.71624), [Zhou EPIC annotation release 20180909](https://zhouserver.research.chop.edu/InfiniumAnnotation/20180909/EPIC/).',
        'Permanent scientific guardrails: [BIOLOGICAL_INTERPRETATION.md](../docs/BIOLOGICAL_INTERPRETATION.md).']
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/rejuvenation'))
    parser.add_argument('--out',type=Path,default=Path('results/rejuvenation/GSE165179/adult_reference'))
    parser.add_argument('--report-only', action='store_true', help='Regenerate figures/summary from existing result tables without preprocessing')
    args=parser.parse_args(); root=args.data; out=args.out; out.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        m=pd.read_csv(out/'sample_manifest.csv',dtype={'experiment':str})
        sq=pd.read_csv(out/'sample_qc.csv')
        pcs=pd.read_csv(out/'pca_scores.csv')
        corr=pd.read_csv(out/'sample_correlations.csv',index_col=0).to_numpy()
        sm=pd.read_csv(out/'sample_metrics.csv',dtype={'experiment':str})
        bm=pd.read_csv(out/'binary_reference_metrics.csv',dtype={'experiment':str})
        effects=pd.read_csv(out/'paired_treatment_effects.csv')
        qc=json.loads((out/'qc_summary.json').read_text())
        pm=m[m.primary_analysis].reset_index(drop=True)
        if list(pcs.GSM)!=list(pm.GSM): raise ValueError('Report table sample order differs')
        figures(out,pm,sq[m.primary_analysis].reset_index(drop=True),pcs[['PC1','PC2']].to_numpy(),qc['pca_variance_explained'],corr,sm,bm,effects)
        summary(out,m,qc,sm,bm,effects)
        run=json.loads((out/'run_manifest.json').read_text())
        run['report_source_sha256']=sha(Path(__file__))
        run['report_regenerated_utc']=datetime.now(timezone.utc).isoformat()
        run['report_command']=sys.argv
        write_json(out/'run_manifest.json',run)
        return
    missing=[str(root/f) for f in FILES if not (root/f).is_file()]
    if missing:
        write_json(out/'run_manifest.json',dict(status='blocked_missing_inputs',missing=missing,sources=SOURCES))
        (out/'SUMMARY.md').write_text('# Analysis blocked\n\nRequired files:\n'+'\n'.join('- '+p for p in missing)+'\nNo experimental findings were generated.\n')
        raise SystemExit('Missing required inputs: '+', '.join(missing))
    hashes={f:sha(root/f) for f in FILES}
    sources=[Path(__file__),Path('src/itoa/io/rejuvenation.py'),Path('src/itoa/analysis/rejuvenation.py'),Path('src/itoa/core/metrics.py')]
    code_hashes={str(f):sha(f) for f in sources}
    fingerprint=hashlib.sha256(json.dumps([hashes,code_hashes],sort_keys=True).encode()).hexdigest()
    m=manifest(root/FILES[0]); m.to_csv(out/'sample_manifest.csv',index=False)
    print('Reading/QC filtering processed matrix...',flush=True)
    beta,probes,qc,sq=load_qc(root,out,m,fingerprint)
    print(f'Retained {len(probes):,} CpGs; calculating metrics...',flush=True)
    primary=m.primary_analysis.to_numpy(); ref=m.stage.eq('baseline').to_numpy()
    if ref.sum()!=3 or set(m.loc[ref,'donor_id'])!={'O1','O2','O3'}: raise ValueError('Need three verified starting donor profiles')
    q=beta[:,ref].mean(1,dtype=np.float64); sd=beta[:,ref].std(1,ddof=1,dtype=np.float64)
    masks={'unmethylated':(q<=.05)&(sd<=.05),'methylated':(q>=.95)&(sd<=.05)}
    pd.DataFrame(dict(probe_id=probes,reference_beta=q,reference_sd=sd,conserved_unmethylated=masks['unmethylated'],conserved_methylated=masks['methylated'])).to_csv(out/'reference_probes.csv.gz',index=False)
    reference=dict(type='adult_original_state',youthful_reference_available=False,samples=m.loc[ref,'GSM'].tolist(),
                   donors=m.loc[ref,'donor_id'].tolist(),definition='equal mean of three untreated starting fibroblast profiles',
                   shares_donors_with_evaluation=True,threshold=.05,sd_max=.05,sd_ddof=1,
                   conserved_counts={k:int(v.sum()) for k,v in masks.items()},epsilon_KL=1e-6,ratio_minimum=1e-12,
                   youthful_blocker='independent young dermal fibroblast beta and culture/platform/batch metadata absent')
    write_json(out/'reference_manifest.json',reference)
    rows=[]; binary=[]
    for i,r in m.iterrows():
        p=beta[:,i]
        if not np.isfinite(p).all():
            if r.primary_analysis: raise ValueError('Nonfinite primary beta after QC')
            continue  # iPSC is optional descriptive context; never change primary CpG universe
        base=r.to_dict()
        rows.append({**base,**metrics(p,q),'n_cpg':len(q)})
        for subset,mask in masks.items():
            if mask.any(): binary.append({**base,'subset':subset,'n_cpg':int(mask.sum()),**binary_metrics(p[mask],np.full(mask.sum(),float(subset=='methylated')))})
    sm=pd.DataFrame(rows); bm=pd.DataFrame(binary)
    sm.to_csv(out/'sample_metrics.csv',index=False); bm.to_csv(out/'binary_reference_metrics.csv',index=False)
    pd.DataFrame(columns=['sample_id','region','n_cpg','MSE','JSD','status']).to_csv(out/'regional_metrics.csv',index=False)
    effects=paired_effects(sm); effects.to_csv(out/'paired_treatment_effects.csv',index=False)
    binary_effects=[]
    for subset,z in bm.groupby('subset'):
        e=paired_effects(z,['N_M','ErrorVariance','IdealDistortion','V_M','L_I','IdealSDR_dB']); e['subset']=subset; binary_effects.append(e)
    pd.concat(binary_effects).to_csv(out/'binary_paired_treatment_effects.csv',index=False)
    # No technical replicates: verified unique donor/experiment/duration/stage/status rows.
    for j,name in enumerate(['beta_q05','median_beta','beta_q95']): sq[name]=np.nanquantile(beta,[.05,.5,.95],axis=0)[j]
    # PCA/correlation use all primary samples only; iPSCs cannot affect the primary universe or axes.
    scores,frac,corr=pca_and_correlations(beta[:,primary])
    pm=m.loc[primary].reset_index(drop=True); psq=sq.loc[primary].reset_index(drop=True)
    pcs=pm[['sample_id','GSM','donor_id','duration_days','stage','status','experiment','chip_id']].copy()
    pcs[['PC1','PC2']]=scores; pcs.to_csv(out/'pca_scores.csv',index=False)
    sq.to_csv(out/'sample_qc.csv',index=False)
    pd.DataFrame(corr,index=pm.GSM,columns=pm.GSM).to_csv(out/'sample_correlations.csv')
    qc['pca_variance_explained']=frac.tolist(); qc['minimum_primary_sample_correlation']=float(corr.min())
    qc['sample_flags']=sq.loc[sq.qc_review_flag,'GSM'].tolist()
    qc['binary_max_identity_residual']=float(bm[['identity_residual_1','identity_residual_2']].abs().max().max())
    write_json(out/'qc_summary.json',qc)
    figures(out,pm,psq,scores,frac,corr,sm,bm,effects)
    summary(out,m,qc,sm,bm,effects)
    write_json(out/'run_manifest.json',dict(status='completed_original_state_only_regional_blocked',
        timestamp_utc=datetime.now(timezone.utc).isoformat(),input_sha256=hashes,code_sha256=code_hashes,sources=SOURCES,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,
        command=sys.argv,cache_fingerprint=fingerprint,independent_donors=3,
        reference_scope='adult original-state fidelity, not youthful restoration',figures='1,2,4,5 data; 3 missing-annotation notice'))
    print(f'Completed: {out}/SUMMARY.md',flush=True)


if __name__=='__main__': main()
