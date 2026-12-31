"""Additional summaries of already-computed result tables."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t


def export_supplements(results,out,colors):
    def save(fig,name,source):
        for ext in ['svg','pdf','png']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig); source.to_csv(out/f'{name}_source.csv',index=False)
    generated=[]
    molecular=results.tables['molecular_metrics']
    if not molecular.empty:
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True); summaries=[]
        for ax,state in zip(axes,['Unmethylated','Methylated']):
            sub=molecular[molecular.reference_state.eq(state)]
            for region,g in sub.groupby('region'):
                summary=g.groupby('time').agg(mean_beta=('mean_beta','mean'),sd=('mean_beta','std'),n_donors=('sample_id','nunique'),n_cpg=('n_cpg','first')).reset_index()
                summary['ci_half_width']=t.ppf(.975,summary.n_donors-1)*summary.sd/np.sqrt(summary.n_donors)
                summary['region']=region; summary['reference_state']=state; summaries.append(summary)
                ax.errorbar(summary.time,summary.mean_beta,yerr=summary.ci_half_width,label=region,color=colors.get(region),lw=1,capsize=2)
            ax.set(title=state,xlabel='Biological time',ylabel='Mean beta (fraction)'); ax.legend(fontsize=7)
        fig.suptitle('Conserved-state trajectories; conditional donor t intervals')
        if summaries: save(fig,'02_trajectories',pd.concat(summaries)); generated.append('02_trajectories')
        else: plt.close(fig)
    slopes=results.tables['per_cpg_slopes']
    if not slopes.empty:
        fig,ax=plt.subplots(figsize=(9,5)); summaries=[]
        for region,g in slopes.groupby('region'):
            ax.hist(g.slope,bins=60,histtype='step',density=True,color=colors.get(region),label=region)
            summaries.append(dict(region=region,n_cpg=len(g),median=g.slope.median(),q025=g.slope.quantile(.025),q975=g.slope.quantile(.975),positive_fraction=(g.slope>0).mean()))
        ax.axvline(0,color='grey',lw=.7); ax.set(xlabel='Estimated mismatch slope (fraction / time unit)',ylabel='Density',title='Descriptive slopes; includes estimation error'); ax.legend(fontsize=8)
        save(fig,'08_slopes',slopes); pd.DataFrame(summaries).to_csv(out/'08_slope_summary.csv',index=False); generated.append('08_slopes')
    reg=results.tables.get('followup_regression',results.tables.get('regression_results',pd.DataFrame()))
    if not reg.empty:
        outcomes=reg.outcome.unique(); fig,axes=plt.subplots(len(outcomes),1,figsize=(10,max(4,2.6*len(outcomes))),squeeze=False,constrained_layout=True)
        for ax,outcome in zip(axes.flat,outcomes):
            g=reg[reg.outcome.eq(outcome)].reset_index(drop=True); yy=np.arange(len(g))
            for k,row in g.iterrows(): ax.errorbar(row.estimate,k,xerr=[[row.estimate-row.ci_low],[row.ci_high-row.estimate]],fmt='o',color=colors.get(row.region),capsize=2)
            ax.set_yticks(yy,[f'{r.region}, {r.model}, n={r.n}' for _,r in g.iterrows()],fontsize=7)
            ax.axvline(0,color='grey',lw=.7); ax.set(xlabel=f'{outcome}: change per biological-time unit (HC3 95% CI)')
        save(fig,'09_regression',reg); generated.append('09_regression')
    bootstrap=results.tables.get('bootstrap_intervals',pd.DataFrame())
    if not bootstrap.empty:
        delta=bootstrap[bootstrap['mode'].eq('baseline_change')]
        if not delta.empty:
            metrics=delta.metric.unique(); fig,axes=plt.subplots(1,len(metrics),figsize=(4*len(metrics),4),squeeze=False,constrained_layout=True)
            for ax,metric in zip(axes.flat,metrics):
                for region,g in delta[delta.metric.eq(metric)].groupby('region'):
                    ax.plot(g.cohort,g.point,label=region,color=colors.get(region))
                    ax.fill_between(g.cohort.to_numpy(float),g.ci_low.to_numpy(float),g.ci_high.to_numpy(float),color=colors.get(region),alpha=.12)
                ax.axhline(0,color='grey',lw=.7); ax.set(xlabel='Biological-time cohort',ylabel=metric.replace('_',' ')+' change')
            axes.flat[0].legend(fontsize=7); fig.suptitle('Change from evaluation baseline; donor bootstrap, fixed reference')
            save(fig,'04_relative',delta); generated.append('04_relative')
    contrasts=results.tables.get('regional_contrasts',pd.DataFrame())
    if not contrasts.empty:
        adjusted=contrasts[contrasts.model.eq('adjusted')]
        metrics=adjusted.outcome.unique(); fig,axes=plt.subplots(1,len(metrics),figsize=(5*len(metrics),4),squeeze=False,constrained_layout=True)
        for ax,metric in zip(axes.flat,metrics):
            g=adjusted[adjusted.outcome.eq(metric)].reset_index(drop=True)
            ax.errorbar(g.estimate,np.arange(len(g)),xerr=np.array([g.estimate-g.ci_low,g.ci_high-g.estimate]),fmt='o',capsize=2)
            ax.set_yticks(np.arange(len(g)),g.region,fontsize=7); ax.axvline(0,color='grey',lw=.7)
            ax.set(xlabel=metric.replace('_',' ')+' slope difference per time unit')
        fig.suptitle('Paired donor regional contrasts; adjusted HC3 95% intervals')
        save(fig,'06_susceptibility',adjusted); generated.append('06_susceptibility')
    signals=results.tables.get('signal_profiles',pd.DataFrame())
    if not signals.empty:
        fig,ax=plt.subplots(figsize=(12,4),constrained_layout=True)
        reference=signals.drop_duplicates('reference_rank').sort_values('reference_rank')
        ax.plot(reference.reference_rank,reference.reference_beta,color='black',lw=2,label='Biological reference')
        ideal=reference[reference.ideal_state.notna()]
        if not ideal.empty: ax.scatter(ideal.reference_rank,ideal.ideal_state,color='#CC79A7',s=8,label='Ideal state (justified loci only)')
        for group,g in signals.groupby('cohort'):
            ax.plot(g.reference_rank,g.observed_beta,lw=.8,alpha=.7,label=str(group))
        ax.set(xlabel='Representative CpGs ranked by reference beta (not genomic position)',ylabel='Mean beta (fraction)')
        ax.legend(fontsize=7,ncol=5); save(fig,'01_signal',signals); generated.append('01_signal')
    sensitivity=results.tables.get('sensitivity_results',pd.DataFrame())
    if not sensitivity.empty:
        sub=sensitivity[sensitivity.model.eq('adjusted')&sensitivity.outcome.isin(['entropy','forward_kl_regularized','mean_mismatch'])]
        metrics=sub.outcome.unique(); fig,axes=plt.subplots(1,len(metrics),figsize=(5*len(metrics),4),squeeze=False,constrained_layout=True)
        for ax,metric in zip(axes.flat,metrics):
            for region,g in sub[sub.outcome.eq(metric)].groupby('region'):
                ax.plot(g.sensitivity_run,g.estimate,'o-',color=colors.get(region),label=region,ms=3)
            ax.axhline(0,color='grey',lw=.7); ax.set(xlabel='Sensitivity configuration ID (see source manifest)',ylabel=metric.replace('_',' ')+' slope per time unit')
        axes.flat[0].legend(fontsize=7); fig.suptitle('Reference seeds, conserved-state and variability thresholds; fixed representative probes')
        save(fig,'10_robustness',sub); generated.append('10_robustness')
    return generated
