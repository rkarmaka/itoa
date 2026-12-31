"""Long-form count preprocessing. No distributional normalization of probabilities."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution
from ..io.sequencing import corrected_between_sample_variance


@dataclass(frozen=True)
class CoveragePolicy:
    min_coverage: int = 1
    max_coverage: int | None = None
    min_sites_per_cell: int = 100_000
    min_reads_per_cell: int = 100_000

    def __post_init__(self):
        if self.min_coverage<1 or self.min_sites_per_cell<1 or self.min_reads_per_cell<1:
            raise ValueError('Coverage and cell thresholds must be positive')
        if self.max_coverage is not None and self.max_coverage<self.min_coverage:
            raise ValueError('Maximum coverage below minimum')


def validate_calls(calls: pd.DataFrame, chrom_sizes: dict, *, position_base: int, assembly: str, reference_assembly: str) -> pd.DataFrame:
    """Canonical long columns: chrom, position, methylated, coverage; one row per locus.

    Counts remain counts. Absent rows remain unobserved. Coordinates become
    zero-based cytosine positions; strands/dyads are NOT merged implicitly.
    """
    if assembly!=reference_assembly: raise ValueError('Genome assembly mismatch')
    if position_base not in (0,1): raise ValueError('Explicit position base 0 or 1 required')
    required=['chrom','position','methylated','coverage']
    if not set(required)<=set(calls): raise ValueError(f'Required call columns: {required}')
    out=calls.copy(); out['chrom']=out.chrom.astype(str).str.removeprefix('chr')
    numeric=out[['position','methylated','coverage']].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or np.any(numeric%1!=0): raise ValueError('Positions and counts must be finite integers')
    if np.any((out.methylated<0)|(out.coverage<0)|(out.methylated>out.coverage)):
        raise ValueError('Invalid methylated/total counts')
    out['position']=out.position.astype('int64')-position_base
    sizes=out.chrom.map(chrom_sizes)
    if sizes.isna().any() or np.any((out.position<0)|(out.position>=sizes)):
        raise ValueError('Unknown chromosome or out-of-assembly coordinate')
    if out.duplicated(['chrom','position']).any(): raise ValueError('Duplicate cytosine coordinates; resolve explicitly')
    out['methylated']=out.methylated.astype('int64'); out['coverage']=out.coverage.astype('int64')
    return out


def probability_estimates(methylated, coverage, *, prior=None):
    """MLE k/n plus optional explicit Beta prior. Zero-depth observations stay missing.

    Jeffreys posterior intervals quantify binomial sampling uncertainty only;
    they do not establish independent biological replication.
    """
    k,n=np.broadcast_arrays(np.asarray(methylated,float),np.asarray(coverage,float))
    if not np.isfinite(k).all() or not np.isfinite(n).all() or np.any((k<0)|(n<0)|(k>n)|(k%1!=0)|(n%1!=0)):
        raise ValueError('Invalid binomial counts')
    observed=n>0; mle=np.divide(k,n,out=np.full(k.shape,np.nan),where=observed)
    result={'beta_mle':mle}
    if prior is not None:
        a,b=prior
        if not np.isfinite([a,b]).all() or min(a,b)<=0: raise ValueError('Beta prior parameters must be positive')
        result['beta_posterior']=np.where(observed,(k+a)/(n+a+b),np.nan)
        result['ci_low']=np.where(observed,beta_distribution.ppf(.025,k+a,n-k+b),np.nan)
        result['ci_high']=np.where(observed,beta_distribution.ppf(.975,k+a,n-k+b),np.nan)
    return result


def filter_calls(calls, policy: CoveragePolicy):
    keep=calls.coverage>=policy.min_coverage
    if policy.max_coverage is not None: keep &= calls.coverage<=policy.max_coverage
    retained=calls.loc[keep].copy()
    qc={'observed_sites':len(calls),'retained_sites':len(retained),'retained_reads':int(retained.coverage.sum()),'excluded_coverage_sites':int((~keep).sum())}
    qc['pass_cell']=len(retained)>=policy.min_sites_per_cell and qc['retained_reads']>=policy.min_reads_per_cell
    return retained,qc


def pseudobulk(calls, metadata, *, group_columns=('replicate_id','stage','cell_type'), weighting='read_depth'):
    """Aggregate within explicit replicate/lineage strata and common genomic loci.

    read_depth: sum(k)/sum(n), random sequenced-copy estimand. equal_cell:
    mean(k/n) among observed cells at each locus, not an imputed cell mean.
    Both preserve summed counts, depth and observed-cell counts. Counts do not
    define a binomial sampling variance for the equal-cell estimate.
    """
    if weighting not in ('read_depth','equal_cell'): raise ValueError('Specify read_depth or equal_cell weighting')
    if metadata.index.has_duplicates: raise ValueError('Duplicate cell metadata')
    required=list(group_columns)
    if 'replicate_id' not in required: raise ValueError('Pseudobulk must retain biological replicate identity')
    if metadata[required].isna().any().any(): raise ValueError('Missing biological replicate/stage/lineage; do not invent identities')
    if calls.duplicated(['cell_id','chrom','position']).any(): raise ValueError('Duplicate cell-locus observations')
    # Validate all supplied counts, including unobserved rows.
    probability_estimates(calls.methylated,calls.coverage)
    joined=calls.join(metadata[required],on='cell_id',how='left',validate='many_to_one')
    if joined[required].isna().any().any(): raise ValueError('Unmatched cell identifiers')
    joined=joined[joined.coverage>0].copy()
    joined['cell_beta']=joined.methylated/joined.coverage
    keys=required+['chrom','position']
    out=joined.groupby(keys,observed=True).agg(methylated=('methylated','sum'),coverage=('coverage','sum'),n_cells=('cell_id','nunique'),equal_cell_beta=('cell_beta','mean')).reset_index()
    out['read_depth_beta']=out.methylated/out.coverage
    out['beta']=out['read_depth_beta' if weighting=='read_depth' else 'equal_cell_beta'];out['weighting']=weighting
    return out


def sampling_corrected_variance(methylated, coverage, *, independent_replicates: bool, binomial_sampling: bool):
    if not independent_replicates or not binomial_sampling:
        raise ValueError('Correction requires explicit independent-replicate and binomial-sampling assumptions')
    return corrected_between_sample_variance(methylated,coverage)


def batch_design(metadata, *, stage='stage', batch='plate', lineage='cell_type'):
    """Assess identifiability; do not residualize or rescale methylation."""
    columns=[stage,lineage,batch]; frame=metadata[columns].dropna()
    x=pd.get_dummies(frame.astype(str),drop_first=True,dtype=float);x.insert(0,'intercept',1.)
    rank=int(np.linalg.matrix_rank(x.to_numpy())) if len(x) else 0
    return {'n_cells':len(frame),'n_parameters':len(x.columns),'rank':rank,'identifiable':bool(len(x) and rank==len(x.columns)),
            'action':'diagnostic only; no methylation correction','stage_by_batch':pd.crosstab(frame[stage],frame[batch]).to_dict()}
