"""Donor-aware original-state fidelity analysis; no inference of rejuvenation."""
import numpy as np
import pandas as pd
from ..core import metrics as core

METRICS = ['MeanMethylation', 'Entropy', 'MAE', 'MSE', 'Distortion_dB',
           'SDR_dB', 'KL_forward_regularized', 'JSD']


def metrics(p, q, epsilon=1e-6):
    p, q = core.probability(p), core.probability(q)
    if p.ndim != 1 or p.shape != q.shape:
        raise ValueError('Require aligned one-dimensional profiles')
    pp, info = core.regularize(p, epsilon)
    return dict(MeanMethylation=p.mean(), Entropy=core.entropy(p).mean(),
                MAE=core.mae(p, q), MSE=core.distortion(p, q),
                Distortion_dB=core.power_db(core.distortion(p, q)),
                SDR_dB=core.sdr(p, q),
                KL_forward_regularized=core.forward_kl(q, pp).mean(),
                JSD=core.jsd(p, q).mean(), KL_regularized_count=info['affected'])


def binary_metrics(p, y):
    m = core.molecular(p, y)
    a = m['mean_mismatch'] - m['ideal_distortion'] - m['within_site_variance']
    b = m['ideal_distortion'] - m['mean_mismatch']**2 - m['across_cpg_error_variance']
    if max(abs(a), abs(b)) > 1e-12:
        raise ArithmeticError('Binary decomposition identity failed')
    return dict(N_M=m['mean_mismatch'], ErrorVariance=m['across_cpg_error_variance'],
                IdealDistortion=m['ideal_distortion'], V_M=m['within_site_variance'],
                L_I=m['ideal_bce'], IdealSDR_dB=m['ideal_sdr_db'],
                identity_residual_1=a, identity_residual_2=b)


def paired_effects(frame, columns=METRICS, minimum=1e-12):
    """Match experiments before collapsing repeats to a single donor effect.

    Input rows must already represent one profile per donor/experiment/condition.
    This intentionally does not pool intermediate and recovered stages.
    """
    keys = ['donor_id', 'duration_days', 'stage', 'experiment']
    x = frame[frame.stage.isin(['intermediate', 'recovered'])].copy()
    if x.duplicated(keys + ['status']).any():
        raise ValueError('Aggregate technical profiles before matching')
    rows = []
    for control in ['mock', 'failed']:
        a = x[x.status.eq('successful')]
        b = x[x.status.eq(control)]
        z = a.merge(b, on=keys, suffixes=('_treated', '_control'), validate='one_to_one')
        for _, r in z.iterrows():
            for col in columns:
                t, c = float(r[col+'_treated']), float(r[col+'_control'])
                rows.append({**{k:r[k] for k in keys}, 'comparison':'successful_vs_'+control,
                             'metric':col, 'treated':t, 'control':c, 'delta':t-c})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    group = ['donor_id', 'duration_days', 'stage', 'comparison', 'metric']
    out = out.groupby(group, as_index=False).agg(treated=('treated','mean'), control=('control','mean'),
                                              delta=('delta','mean'), matched_experiments=('experiment','nunique'))
    out['relative_reduction'] = np.nan
    out['gain_db'] = np.nan
    for i, r in out.iterrows():
        if r.metric in ['MSE', 'JSD', 'KL_forward_regularized'] and r.control > minimum:
            out.loc[i, 'relative_reduction'] = 1-r.treated/r.control
            if r.treated > minimum:
                out.loc[i, 'gain_db'] = 10*np.log10(r.control/r.treated)
    return out


def pca_and_correlations(beta):
    """Exact, unscaled probe-centered PCA using a small sample Gram matrix."""
    p = core.probability(beta)
    if p.ndim != 2:
        raise ValueError('Require probes x samples')
    centered = p-p.mean(axis=1, keepdims=True)
    gram = centered.T @ centered
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0)
    scores = vectors[:,order[:2]] * np.sqrt(values[:2])
    fractions = values[:2]/values.sum() if values.sum() else np.zeros(2)
    return scores, fractions, np.corrcoef(p.T)
