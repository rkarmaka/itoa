"""Compact descriptive figures; subjects, not CpGs, are plotted as replicates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from ..analysis.rejuvenation import pca_and_correlations

COLORS={'R':'#8d99ae','Y':'#008985','A':'#cc643c','T':'#7563b5','X':'#bbbbbb'}


def save(fig,out,name):
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(out/f'{name}.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)


def dataset_figures(out,bundles):
    fig,axes=plt.subplots(len(bundles),3,figsize=(13,3.5*len(bundles)),squeeze=False)
    for row,(tissue,p,n,manifest,tables) in zip(axes,bundles):
        scores,frac,corr=pca_and_correlations(p.T)
        for role,group in manifest.groupby('role'):
            idx=manifest.index.get_indexer(group.index)
            row[0].scatter(scores[idx,0],scores[idx,1],c=COLORS[role],label=f'{role} n={len(idx)}')
            row[1].scatter(np.median(p[idx],axis=1),np.mean(n[idx],axis=1),c=COLORS[role])
        row[0].set(title=tissue, xlabel=f'PC1 ({frac[0]:.1%})',ylabel=f'PC2 ({frac[1]:.1%})');row[0].legend(fontsize=7)
        row[1].set(xlabel='Median methylation',ylabel='Mean coverage (common sites)')
        im=row[2].imshow(corr,vmin=0,vmax=1,cmap='viridis');fig.colorbar(im,ax=row[2],label='Correlation')
        row[2].set(title='Sample correlations',xlabel='Sample order in manifest',ylabel='Sample order')
    fig.suptitle('GSE156557 | QC — R reference; Y young evaluation; A old; T treated; X age-mismatched',y=1.01)
    save(fig,out,'figure1_design_qc')
    for name,columns,table,subset in [('figure2_aging_rejuvenation',['Entropy','JSD','MSE','SDR_dB'],'sample_metrics',None),
                                     ('figure4_molecular_error',['N_M','ErrorVariance','IdealDistortion'],'binary_reference_metrics','subset')]:
        fig,axes=plt.subplots(len(bundles),len(columns),figsize=(3.7*len(columns),3.4*len(bundles)),squeeze=False)
        for row,(tissue,p,n,m,tables) in zip(axes,bundles):
            frame=tables[table]
            for ax,col in zip(row,columns):
                for j,role in enumerate(['Y','A','T']):
                    f=frame[frame.role.eq(role)] if len(frame) else frame
                    sets=list(f.groupby(subset)) if subset and len(f) else [('all',f)]
                    for k,(label,g) in enumerate(sets):
                        offset=(k-.5)*.22 if subset else 0
                        ax.scatter(j+offset+np.linspace(-.05,.05,len(g)),g[col] if len(g) else [],c=COLORS[role],marker='s' if label=='methylated' else 'o',s=24)
                ax.set(xticks=range(3),xticklabels=['Young','Old','Treated'],title=f'{tissue} | {col}')
        fig.suptitle('Squares: initially methylated; circles: initially unmethylated' if subset else 'Individual biological samples; fixed independent youthful reference',y=1.01)
        save(fig,out,name)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for tissue,_,_,_,tables in bundles:
        d=tables['directional_restoration'].iloc[0]
        axes[0].scatter(d.R_parallel,d.orthogonal_rms,label=tissue)
        axes[1].bar(tissue,d.remaining_youthful_reference_rms)
    axes[0].set(xlabel='Exploratory age-direction reversal',ylabel='Orthogonal remodeling RMS');axes[0].legend()
    axes[1].set(ylabel='Remaining RMS to youth reference')
    fig.suptitle('Exploratory only: shared old samples bias the aging-direction estimate')
    save(fig,out,'figure5_directional_restoration')


def summary_figure(out,frame,statuses):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    valid=frame[frame.metric.isin(['MSE','JSD']) & frame.subset.eq('all')] if len(frame) else frame
    for metric,ax in zip(['MSE','JSD'],axes):
        f=valid[valid.metric.eq(metric)] if len(valid) else valid
        for i,r in enumerate(f.itertuples()):
            ax.errorbar(r.delta_treatment,i,xerr=[[r.delta_treatment-r.treatment_ci_low],[r.treatment_ci_high-r.delta_treatment]],fmt='o',color='#7563b5')
        ax.axvline(0,c='gray',lw=1);ax.set(yticks=range(len(f)),yticklabels=[f'{r.dataset} / {r.tissue}' for r in f.itertuples()],xlabel=f'Treated − old: {metric} (95% CI)')
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.suptitle('Within-study effects; no cross-platform pooling\nOther accessions blocked: see SUMMARY.md',fontsize=11)
    save(fig,out,'cross_dataset_summary')
