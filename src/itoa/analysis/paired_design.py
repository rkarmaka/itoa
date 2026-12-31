"""Within-subject contrasts for paired untreated/treated designs (definitions only; no I/O).

A pair is one subject (animal) measured untreated (control) and treated, each profile scored against the same fixed
reference. The treatment effect is the mean within-subject difference d = treated - control with a Student t
interval on n - 1 degrees of freedom (subjects, not CpGs, are replicates). The age-by-treatment interaction is the
difference between two independent sets of within-subject differences, with a Welch interval. Intervals are
exploratory, unadjusted for multiplicity and conditional on the reference.
"""
import numpy as np
import pandas as pd
from scipy.stats import t

from .rejuvenation_validation import contrast as welch_contrast


def paired_contrast(control, treated):
    """Mean of treated - control over subjects and its 95% t interval; (delta, low, high, n).

    Fewer than two pairs, nonfinite values or zero spread give no interval (NaN bounds)."""
    a, b = np.asarray(control, np.float64), np.asarray(treated, np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('Require aligned one-dimensional control and treated values')
    d = b - a
    n = len(d)
    if n < 2 or not np.isfinite(d).all():
        return (float(d.mean()) if n and np.isfinite(d).all() else np.nan), np.nan, np.nan, n
    delta = float(d.mean())
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return delta, np.nan, np.nan, n
    radius = t.ppf(.975, n - 1) * se
    return delta, delta - radius, delta + radius, n


def pair_differences(frame, pairs, columns):
    """Long table of per-subject differences. ``frame`` has one row per sample_id; ``pairs`` has subject,
    control_id, treated_id."""
    x = frame.set_index('sample_id')
    if x.index.duplicated().any():
        raise ValueError('One profile per sample required')
    rows = []
    for p in pairs.itertuples():
        for col in columns:
            c, tr = float(x.at[p.control_id, col]), float(x.at[p.treated_id, col])
            rows.append({'subject': p.subject, 'control_id': p.control_id, 'treated_id': p.treated_id,
                         'metric': col, 'control': c, 'treated': tr, 'difference': tr - c})
    return pd.DataFrame(rows)


def paired_effects(frame, pairs, columns):
    """Per-metric paired treatment effects for one set of subjects."""
    diffs = pair_differences(frame, pairs, columns)
    rows = []
    for col in columns:
        d = diffs[diffs.metric.eq(col)]
        delta, low, high, n = paired_contrast(d.control, d.treated)
        rows.append({'metric': col, 'n_pairs': n, 'mean_control': d.control.mean(), 'mean_treated': d.treated.mean(),
                     'delta_treatment': delta, 'ci_low': low, 'ci_high': high,
                     'n_pairs_decreased': int((d.difference < 0).sum()), 'n_pairs_increased': int((d.difference > 0).sum())})
    return pd.DataFrame(rows)


def interaction_effects(frame, pairs_first, pairs_second, columns):
    """Difference of mean within-subject treatment effects, first minus second, with a Welch 95% interval over
    the two independent subject sets."""
    d1 = pair_differences(frame, pairs_first, columns)
    d2 = pair_differences(frame, pairs_second, columns)
    if set(pairs_first.subject) & set(pairs_second.subject):
        raise ValueError('Interaction requires disjoint subject sets')
    rows = []
    for col in columns:
        x1 = d1.loc[d1.metric.eq(col), 'difference'].to_numpy(np.float64)
        x2 = d2.loc[d2.metric.eq(col), 'difference'].to_numpy(np.float64)
        delta, low, high = welch_contrast(x2, x1)  # returns mean(x1) - mean(x2)
        rows.append({'metric': col, 'n_first': len(x1), 'n_second': len(x2), 'effect_first': x1.mean(),
                     'effect_second': x2.mean(), 'interaction': delta, 'ci_low': low, 'ci_high': high})
    return pd.DataFrame(rows)
