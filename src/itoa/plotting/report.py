"""Table-driven standard analytical figures; scientific metrics are never recalculated."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'All':'#444444','Active_TSS':'#0072B2','Bivalent':'#CC79A7','PRC2_Strong':'#D55E00','Transcribed':'#009E73','Het_Quies':'#E69F00','Other':'#999999'}
UNITS={'entropy':'bits','forward_kl_regularized':'bits','jsd':'bits','mae':'fraction','distortion':'fraction²','sdr_db':'dB', 'mean_mismatch':'fraction','ideal_distortion':'fraction²','across_cpg_error_variance':'fraction²','within_site_variance':'fraction²','ideal_entropy':'bits','ideal_bce':'bits','total_distortion':'fraction²','drift':'fraction²','individual_dispersion':'fraction²','corrected_drift':'fraction²','reverse_kl_mean':'bits','information_heterogeneity':'bits'}


class Plotter:
    def __init__(self,results): self.results=results

    def export_all(self,directory=None):
        if directory is None and self.results.output is None: raise ValueError('Export results first or specify figure directory')
        out=Path(directory or self.results.output/'figures'); out.mkdir(parents=True,exist_ok=True)
        tables=self.results.tables; skipped={}
        suites=[('03_absolute','sample_metrics',['entropy','forward_kl_regularized','jsd','mae','distortion','sdr_db'],'time'),
                ('05_molecular','molecular_metrics',['mean_mismatch','ideal_distortion','across_cpg_error_variance','within_site_variance','ideal_entropy','ideal_bce'],'time'),
                ('07_cohort','cohort_decomposition',['total_distortion','drift','individual_dispersion','corrected_drift','reverse_kl_mean','information_heterogeneity'],'cohort')]
        with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'}):
            for name,table,metrics,x in suites:
                data=tables[table]
                if 'reference_state' in data: data=data[data.reference_state.eq('All')]
                if data.empty: skipped[name]='No supported observations'; continue
                fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
                for panel,(ax,metric) in enumerate(zip(axes.flat,metrics)):
                    if metric not in data: ax.set_visible(False); continue
                    for region,g in data.groupby('region',sort=True):
                        grouped=g.groupby(x)[metric].agg(['mean','sem'])
                        xx=grouped.index.to_numpy(); yy=grouped['mean'].to_numpy(dtype=float)
                        ax.plot(xx,yy,label=region,color=COLORS.get(region),linewidth=1.4)
                        if table!='cohort_decomposition':
                            se=grouped['sem'].to_numpy(dtype=float); ax.fill_between(xx,yy-1.96*se,yy+1.96*se,color=COLORS.get(region),alpha=.12)
                    ax.set_title(chr(65+panel),loc='left',fontweight='bold')
                    ax.set(xlabel='Biological time / group',ylabel=f'{metric.replace("_"," ")} ({UNITS.get(metric,"fraction")})'); ax.axhline(0,color='#bbbbbb',lw=.5)
                axes.flat[0].legend(fontsize=7)
                fig.suptitle(name+'; donor mean ± 1.96 SEM (conditional on reference)' if table!='cohort_decomposition' else name+'; full-cohort point estimates')
                for extension in ['svg','pdf','png']: fig.savefig(out/f'{name}.{extension}',dpi=300)
                plt.close(fig); data.to_csv(out/f'{name}_source.csv',index=False)
        skipped.update({'01_signal':'Site-level signal table not exported','02_trajectories':'Dedicated CI/replicate table not yet implemented','04_relative':'Evaluation baseline not configured','06_susceptibility':'Dedicated contrasts figure pending','08_slopes':'Dedicated slope distribution figure pending','09_regression':'Forest plot pending','10_robustness':'Sensitivity suite not run'})
        from .supplement import export_supplements
        for name in export_supplements(self.results,out,COLORS): skipped.pop(name,None)
        (out/'skipped_figures.json').write_text(json.dumps(skipped,indent=2))
        return out
