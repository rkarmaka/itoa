import os
import pandas as pd, numpy as np
from pathlib import Path
O=Path(os.environ.get('ITOA_HYP_CACHE_DIR', 'validation_outputs/hyp_cache')) / 'out'
pd.set_option('display.width',240); pd.set_option('display.max_columns',40)

LIN={'CD19':'B','CD4':'T','CD4Mem':'T','CD4Nv':'T','CD8':'T','CD8_CM':'T','CD8_Naive':'T',
     'CD14':'mono','IRF8Pos':'mono','NeuN':'neuron','NeuNPos':'neuron','Neuron':'neuron',
     'Glia':'glia','Sox10Pos':'glia','MSC':'msc'}
def lin(k): 
    p=k.split('__')[1]
    return LIN.get(p, 'adipo' if 'SubQ' in p or 'Visc' in p else '?')

print('='*110); print('E5  ZERO-CROSSING OF THE MEAN AGE SLOPE  (symmetric null predicts 0.5)'); print('='*110)
c=pd.read_csv(O/'e5_crossing.csv'); c['lin']=c.key.map(lin)
c=c[(c.crossing_se<0.2)&(c.crossing>0)].sort_values(['lin','crossing'])
print(c[['key','lin','n_slope','crossing','crossing_se']].to_string(index=False))
print('\n  by lineage (SE-weighted mean):')
for L,g in c.groupby('lin'):
    w=1/g.crossing_se**2
    print(f"   {L:7s} n_pop={len(g)}  crossing = {np.sum(w*g.crossing)/np.sum(w):.3f}")

print(); print('='*110); print('E2  IS THE GROWTH IN D A TAIL OF A FEW DONORS?  (CpG-split corrected trimming)'); print('='*110)
q=pd.read_csv(O/'e2_quantiles.csv'); t=pd.read_csv(O/'e2_trim.csv')
t0=t[t.trim==0.0].set_index('key'); t10=t[t.trim==0.10].set_index('key')
q=q.set_index('key'); q['lin']=[lin(k) for k in q.index]
q['dD_keeps_10pct']=t10.dD_frac; q['dN_over_dD']=t0.dN_over_dD; q['dN_over_dD_tr']=t10.dN_over_dD
ok=q[(q.ratio_mean>1.02)&(t0.dD>0)].sort_values('dD_keeps_10pct')
print(ok[['lin','n_old','ratio_median','ratio_mean','dD_keeps_10pct','dN_over_dD','dN_over_dD_tr']].round(3).to_string())

print(); print('='*110); print('E1  DISPERSION STRUCTURE  (enrichment of the age direction; eigenspectrum)'); print('='*110)
e=pd.read_csv(O/'e1_alignment.csv'); e['lin']=e.key.map(lin)
e['effrank_norm']=e.eff_rank/(e.n_old-1)
e=e[e.enrich_old>0].sort_values('effrank_norm')
print(e[['key','lin','n_old','enrich_old','enrich_old_se','enrich_yng','eff_rank','effrank_norm',
         'pc1_frac','pc1_top1_donor','align_pc1']].round(3).to_string(index=False))

print(); print('='*110); print('E4  DRIFT ALONG A CELL-STATE AXIS  (share of systematic drift B)'); print('='*110)
a=pd.read_csv(O/'e4_axis.csv')
print(a[['label','n_old','frac_B','frac_B_rand','frac_N','frac_N_rand']].round(5).to_string(index=False))

print(); print('='*110); print('E3  I_het vs ITS SECOND-ORDER APPROXIMATION'); print('='*110)
x=pd.read_csv(O/'e3_approx.csv'); x['lin']=x.key.map(lin)
x=x[x.n_matched>=13]
print(x[['key','n_matched','med_abserr_y','med_abserr_o','med_absskew_y','med_absskew_o',
         'dI_over_dA','rho_N_I_y','rho_N_I_o']].round(4).to_string(index=False))

print(); print('='*110); print('MESA BENCHMARK, headline numbers'); print('='*110)
m='gse56046_cd14_benchmark__CD14'
mt=t[t.key==m].set_index('trim')
print(mt[['n_yng','n_old','D_yng','D_old','dD','dB','dN','dN_over_dD','dD_frac','dN_frac']].round(6).to_string())
