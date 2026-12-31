"""Independent donor bootstrap; reference draws shared across all output components."""
import numpy as np


def donor_bootstrap(reference, evaluation, statistic, *, replicates=100, seed=42):
    """statistic(reference_draw, evaluation_draw) returns a fixed-shape numeric vector.

    Pass one row per biological replicate. Vector components may encode paired
    regions and baseline changes, preserving shared draws. Point is observed.
    """
    r,e=np.asarray(reference),np.asarray(evaluation)
    if min(len(r),len(e))<2 or replicates<2: raise ValueError('Need >=2 donors per group and >=2 replicates')
    rng=np.random.default_rng(seed); point=np.asarray(statistic(r,e))
    draws=np.asarray([statistic(r[rng.integers(len(r),size=len(r))],e[rng.integers(len(e),size=len(e))]) for _ in range(replicates)])
    if not np.isfinite(draws).all(): raise ValueError('Nonfinite bootstrap statistic; explicitly regularize or change outcome')
    return dict(point=point,bootstrap_mean=draws.mean(0),ci_low=np.quantile(draws,.025,axis=0),ci_high=np.quantile(draws,.975,axis=0),draws=draws,seed=seed,replicates=replicates)
