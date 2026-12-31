"""Pure float64 mathematics for Claim XC: reference-free matched-slope concordance against MESA (ages 55–80).

Definitions only (zero I/O); reuses ``itoa.statistics.matched_slopes`` verbatim.

For MESA reference donors (split deterministically into two halves to prevent in-sample sign overfitting)
and an independent cohort evaluated in the matched age window:
1. ``directional_rate`` (beta/decade): covariate-adjusted age slope of donor mean ``sign(MESA_half_slope) * beta``
   averaged over the two MESA half-split sign vectors (evaluated out-of-sample on MESA's opposite half, and
   averaged across both sign vectors on the target cohort).
2. ``spread_trend`` (beta^2/decade): covariate-adjusted age slope of donor mean leverage-corrected squared
   residual ``u_ij = e_ij^2 / (1 - h_i)`` for ``All`` shared CpGs and each Chromatin Compartment (including
   ``PRC2_Strong``).
3. ``site_slope_pearson_r``: descriptive Pearson correlation between per-CpG covariate-adjusted age slopes in
   the target cohort and full MESA.
4. Direct statistical contrast ``cohort - MESA`` (normal approximation using HC3 standard errors; Guardrail #10).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .matched_slopes import contrast, directional_scores, donor_slope, fit_sites
from .study_contrasts import classify_replication

Z_975 = float(norm.ppf(0.975))


def mesa_split_half_reference(
    beta_mesa: np.ndarray,
    X_mesa_all: np.ndarray,
    k_all: int,
    X_half0: np.ndarray,
    k_half0: int,
    idx_half0: np.ndarray,
    X_half1: np.ndarray,
    k_half1: int,
    idx_half1: np.ndarray,
    site_groups: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit MESA full-sample site slopes/spread trends and cross-fitted split-half sign vectors."""
    fit_all = fit_sites(beta_mesa, X_mesa_all, k_all, groups=site_groups)
    fit_h0 = fit_sites(beta_mesa[idx_half0], X_half0, k_half0, groups=None)
    fit_h1 = fit_sites(beta_mesa[idx_half1], X_half1, k_half1, groups=None)

    sign_h0 = np.where(fit_h0['slope'] >= 0.0, 1.0, -1.0)
    sign_h1 = np.where(fit_h1['slope'] >= 0.0, 1.0, -1.0)

    # Cross-fitted MESA directional_rate: signs from half 0 scored on half 1, and vice versa
    sc_on_1 = directional_scores(beta_mesa[idx_half1], sign_h0, site_groups)
    sc_on_0 = directional_scores(beta_mesa[idx_half0], sign_h1, site_groups)

    mesa_dir: dict[str, dict[str, float]] = {}
    mesa_spread: dict[str, dict[str, float]] = {}
    for gname in site_groups:
        s1 = donor_slope(sc_on_1[gname].to_numpy(), X_half1, k_half1)
        s0 = donor_slope(sc_on_0[gname].to_numpy(), X_half0, k_half0)
        est = 0.5 * (s0['estimate'] + s1['estimate'])
        se = 0.5 * float(np.hypot(s0['se'], s1['se']))
        mesa_dir[gname] = {
            'estimate': est,
            'se': se,
            'ci_low': est - Z_975 * se,
            'ci_high': est + Z_975 * se,
            'n': int(beta_mesa.shape[0]),
        }
        mesa_spread[gname] = donor_slope(fit_all['u_mean'][gname].to_numpy(), X_mesa_all, k_all)

    return {
        'site_slope_all': fit_all['slope'],
        'sign_half0': sign_h0,
        'sign_half1': sign_h1,
        'directional_rate': mesa_dir,
        'spread_trend': mesa_spread,
    }


def evaluate_cohort_xc(
    beta_cohort: np.ndarray,
    X_cohort: np.ndarray,
    k_cohort: int,
    site_groups: dict[str, np.ndarray],
    mesa_ref: dict[str, Any],
    *,
    cohort_id: str,
    population: str,
    standing: str,
) -> pd.DataFrame:
    """Evaluate XC matched-slope directional_rate, spread_trend, site-slope r, and direct contrasts vs MESA."""
    fit_c = fit_sites(beta_cohort, X_cohort, k_cohort, groups=site_groups)
    sc0 = directional_scores(beta_cohort, mesa_ref['sign_half0'], site_groups)
    sc1 = directional_scores(beta_cohort, mesa_ref['sign_half1'], site_groups)

    m_slopes = mesa_ref['site_slope_all']
    c_slopes = fit_c['slope']
    rows: list[dict[str, Any]] = []

    for gname, gidx in site_groups.items():
        if gname not in mesa_ref['directional_rate'] or gname not in mesa_ref['spread_trend']:
            continue
        # Average donor-level directional scores from the two MESA half-sign sets (exact linear average)
        avg_score = 0.5 * (sc0[gname].to_numpy() + sc1[gname].to_numpy())
        d_res = donor_slope(avg_score, X_cohort, k_cohort)
        s_res = donor_slope(fit_c['u_mean'][gname].to_numpy(), X_cohort, k_cohort)

        m_dir = mesa_ref['directional_rate'][gname]
        m_spr = mesa_ref['spread_trend'][gname]
        c_dir = contrast(d_res, m_dir)
        c_spr = contrast(s_res, m_spr)

        ms = m_slopes[gidx]
        cs = c_slopes[gidx]
        fin = np.isfinite(ms) & np.isfinite(cs)
        pear = float(np.corrcoef(ms[fin], cs[fin])[0, 1]) if int(fin.sum()) >= 3 else float('nan')

        for metric, unit, scale, est_d, m_d, diff_d in (
            ('directional_rate', '1e-3 beta/decade', 1e3, d_res, m_dir, c_dir),
            ('spread_trend', '1e-5 beta^2/decade', 1e5, s_res, m_spr, c_spr),
        ):
            est_s = float(est_d['estimate']) * scale
            lo_s = float(est_d['ci_low']) * scale
            hi_s = float(est_d['ci_high']) * scale
            m_est_s = float(m_d['estimate']) * scale
            # Standard four-state pre-specified replication classifier against MESA benchmark
            verdict = classify_replication(est_s, lo_s, hi_s, m_est_s)

            rows.append({
                'study_id': cohort_id,
                'population': population,
                'standing': standing,
                'claim': 'XC',
                'region': gname,
                'n_cpg': int(len(gidx)),
                'n_donors': int(beta_cohort.shape[0]),
                'metric': metric,
                'unit': unit,
                'estimate': est_s,
                'se': float(est_d['se']) * scale,
                'ci_low': lo_s,
                'ci_high': hi_s,
                'p_value': float(est_d['p_value']),
                'mesa_estimate': m_est_s,
                'mesa_ci_low': float(m_d['ci_low']) * scale,
                'mesa_ci_high': float(m_d['ci_high']) * scale,
                'diff_minus_mesa': float(diff_d['estimate']) * scale,
                'diff_ci_low': float(diff_d['ci_low']) * scale,
                'diff_ci_high': float(diff_d['ci_high']) * scale,
                'diff_p_value': float(diff_d['p_value']),
                'site_slope_pearson_r': pear,
                'verdict': verdict,
            })

    return pd.DataFrame(rows)
