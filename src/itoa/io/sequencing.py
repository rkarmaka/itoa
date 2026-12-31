"""Count-preserving input; sparse observations are not an array cohort."""
import numpy as np
from ..data import Dataset


def from_counts(methylated, coverage, samples, features, *, assembly, time_variable='time'):
    if not assembly: raise ValueError('Genome assembly required')
    for col in ['cell_type',time_variable,'replicate_id']:
        if col not in samples or samples[col].isna().any(): raise ValueError(f'Sequencing metadata requires {col}')
    m,n=np.asarray(methylated),np.asarray(coverage)
    beta=np.divide(m,n,out=np.full(m.shape,np.nan),where=n>0)
    return Dataset(beta,samples,features,time_variable,assembly,m,n,allow_missing=True)


def sampling_variance(methylated, coverage):
    """Unbiased estimate of binomial beta sampling variance p(1-p)/n, n>1."""
    m,n=np.broadcast_arrays(np.asarray(methylated,float),np.asarray(coverage,float))
    if not np.isfinite(m).all() or not np.isfinite(n).all() or np.any((m<0)|(m>n)|(n<=1)|(m%1!=0)|(n%1!=0)):
        raise ValueError('Integer counts and coverage >1 required')
    p=m/n
    return p*(1-p)/(n-1)


def corrected_between_sample_variance(methylated, coverage):
    """Independent binomial reads, comparable independent biological replicates.

    Negative estimates retained. Does not correct entropy/divergence bias.
    """
    m,n=np.broadcast_arrays(np.asarray(methylated,float),np.asarray(coverage,float))
    technical=sampling_variance(m,n)
    if m.ndim!=2 or len(m)<2: raise ValueError('Need >=2 independent samples x common features')
    return (m/n).var(axis=0,ddof=1)-technical.mean(axis=0)
