"""Explicit transition models, not inference from cross-sectional age slopes."""
import numpy as np
from .metrics import probability


def _nonnegative(*values):
    for v in values:
        if not np.isfinite(v).all() or np.any(np.asarray(v) < 0):
            raise ValueError('Rates and elapsed times must be finite and nonnegative')


def symmetric(e0, rate, time):
    _nonnegative(rate,time)
    return .5+(probability(e0)-.5)*np.exp(-2*np.asarray(rate)*np.asarray(time))


def asymmetric(p0, k01, k10, time):
    _nonnegative(k01,k10,time)
    k = np.asarray(k01)+np.asarray(k10)
    eq = np.divide(k01,k,out=np.zeros_like(k,dtype=float),where=k>0)
    return eq+(probability(p0)-eq)*np.exp(-k*np.asarray(time))


def infer_symmetric_rate(error, slope, tolerance=1e-3):
    e = probability(error)
    if tolerance <= 0 or np.any(np.abs(1-2*e) < tolerance):
        raise ValueError('Transition-rate inference unstable near e=.5')
    rate = np.asarray(slope)/(1-2*e)
    _nonnegative(rate)
    return rate
