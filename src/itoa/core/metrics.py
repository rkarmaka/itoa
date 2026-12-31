"""Exact marginal metrics; no implicit clipping, missingness or imputation."""
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import xlogy


def probability(x: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0 or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError('Expected nonempty finite probabilities in [0, 1]')
    return a


def entropy(p: ArrayLike) -> NDArray:
    p = probability(p)
    return -(xlogy(p, p) + xlogy(1-p, 1-p))/np.log(2)


def bce(q: ArrayLike, p: ArrayLike) -> NDArray:
    q, p = probability(q), probability(p)
    return -(xlogy(q, p) + xlogy(1-q, 1-p))/np.log(2)


def forward_kl(q: ArrayLike, p: ArrayLike) -> NDArray:
    return bce(q, p) - entropy(q)


def reverse_kl(p: ArrayLike, q: ArrayLike) -> NDArray:
    return forward_kl(p, q)


def jsd(p: ArrayLike, q: ArrayLike) -> NDArray:
    p, q = probability(p), probability(q)
    return entropy((p+q)/2) - (entropy(p)+entropy(q))/2


def regularize(p: ArrayLike, epsilon: float) -> tuple[NDArray, dict]:
    if not 0 < epsilon < .5:
        raise ValueError('epsilon must be in (0, .5)')
    p = probability(p)
    changed = (p < epsilon) | (p > 1-epsilon)
    return np.clip(p, epsilon, 1-epsilon), {'method': 'clip', 'epsilon': epsilon, 'affected': int(changed.sum())}


def distortion(p: ArrayLike, q: ArrayLike, axis: int = -1) -> NDArray:
    return np.mean((probability(p)-probability(q))**2, axis=axis)


def mae(p: ArrayLike, q: ArrayLike, axis: int = -1) -> NDArray:
    return np.mean(np.abs(probability(p)-probability(q)), axis=axis)


def power_db(power: ArrayLike, baseline: ArrayLike = 1.) -> NDArray:
    p, b = np.broadcast_arrays(np.asarray(power, float), np.asarray(baseline, float))
    if not np.isfinite(p).all() or not np.isfinite(b).all() or np.any(p < 0) or np.any(b < 0):
        raise ValueError('Powers must be finite and nonnegative')
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10*np.log10(p/b)  # 0/0 undefined, positive/0 +inf, 0/positive -inf


def sdr(p: ArrayLike, q: ArrayLike, axis: int = -1) -> NDArray:
    q = probability(q)
    power = np.mean((2*q-1)**2, axis=axis)
    value = power_db(power, 4*distortion(p, q, axis))
    return np.where(power == 0, np.nan, value)


def mismatch(p: ArrayLike, y: ArrayLike) -> NDArray:
    y = probability(y)
    if np.any((y != 0) & (y != 1)):
        raise ValueError('Ideal reference must be binary, biologically justified loci only')
    return np.abs(probability(p)-y)


def molecular(p: ArrayLike, y: ArrayLike, axis: int = -1) -> dict:
    e = mismatch(p, y)
    return dict(mean_mismatch=e.mean(axis), ideal_distortion=(e**2).mean(axis),
                within_site_variance=(e*(1-e)).mean(axis), across_cpg_error_variance=e.var(axis, ddof=0),
                ideal_entropy=entropy(e).mean(axis), ideal_bce=bce(y,p).mean(axis),
                ideal_sdr_db=power_db(1.,4*(e**2).mean(axis)))


def cohort(p: ArrayLike, q: ArrayLike) -> dict:
    p, q = probability(p), probability(q)
    if p.ndim != 2 or q.shape != (p.shape[1],):
        raise ValueError('Cohort requires donors x features and a feature reference')
    mu = p.mean(axis=0)
    return dict(total_distortion=((p-q)**2).mean(), drift=((mu-q)**2).mean(),
                individual_dispersion=p.var(axis=0, ddof=0).mean(),
                pooled_entropy=entropy(mu).mean(), within_donor_entropy=entropy(p).mean(),
                information_heterogeneity=(entropy(mu)-entropy(p).mean(axis=0)).mean(),
                reverse_kl_total=reverse_kl(p,q).mean(), reverse_kl_mean=reverse_kl(mu,q).mean())


def corrected_drift(p: ArrayLike, reference: ArrayLike) -> float:
    p, r = probability(p), probability(reference)
    if p.ndim != 2 or r.ndim != 2 or p.shape[1] != r.shape[1] or min(len(p),len(r)) < 2:
        raise ValueError('Independent groups require >=2 donors and matched features')
    return float(((p.mean(0)-r.mean(0))**2 - p.var(0,ddof=1)/len(p) - r.var(0,ddof=1)/len(r)).mean())


def heterogeneity_approximation(p: ArrayLike) -> NDArray:
    p = probability(p); mu = p.mean(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return p.var(0)/(2*np.log(2)*mu*(1-mu))
