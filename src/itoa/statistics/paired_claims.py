"""Pure float64 same-donor paired cross-lineage claim mathematics (C3b, I1).

Zero I/O; every reduction is float64 with explicit probability boundaries and synchronized
donor-paired bootstrap resampling so shared donor variance cancels exactly across Population A
and Population B. Reuses ``itoa.statistics.identity_information`` and ``tier2_claims`` primitives.

Interpretation notes:
- I1 measures marginal methylation mutual information I(M; C) in bits/CpG across two populations;
  changes in I(M; C) do not establish cellular identity loss without independent biological evidence.
- Between-individual dispersion s^2 is not cell-to-cell variability.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .identity_information import band_identity_mi, identity_mi
from .panel_contrast import replicate_coefficients
from .study_contrasts import _boot_weights, _summarize_boot, accumulate_weighted_band_moments
from .tier2_claims import (
    CATEGORY_EXCESS_METRICS,
    DEFAULT_CALIPERS,
    DEFAULT_K_RULE,
    _build_design_matrix,
    _derived_contrast_series,
    match_category_controls,
)


# --------------------------------------------------------------------------- C3b: paired Polycomb dispersion contrast

def paired_polycomb_dispersion_contrast(
    beta_a: np.ndarray,
    beta_b: np.ndarray,
    ref_pos: np.ndarray,
    young_pos: np.ndarray,
    old_pos: np.ndarray,
    categories: dict[str, dict],
    *,
    pop_a: str = 'PopA',
    pop_b: str = 'PopB',
    cgi_class: np.ndarray | None = None,
    probe_type: np.ndarray | None = None,
    k_rule: list[tuple[int, int]] = DEFAULT_K_RULE,
    calipers: tuple[float, float] = DEFAULT_CALIPERS,
    max_treated: int = 20_000,
    min_matched: int = 20,
    n_boot: int = 500,
    seed: int = 42,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Claim C3b: same-donor paired contrast of matched-control category excesses between two cell types.

    ``beta_a`` and ``beta_b`` must be aligned ``(n_paired_donors, n_shared_probes)`` arrays in ``[0, 1]``.
    Age-blind 1:k control matching is run independently in Population A (on ``beta_a[ref_pos]``) and
    Population B (on ``beta_b[ref_pos]``), and ONE synchronized set of donor-bootstrap weight matrices
    ``(w_ref, w_y, w_o)`` is applied simultaneously to both populations.
    """
    if beta_a.shape != beta_b.shape:
        raise ValueError(f'Aligned paired beta matrices must share shape, got {beta_a.shape} vs {beta_b.shape}')
    ref_pos = np.asarray(ref_pos, dtype=np.int64)
    young_pos = np.asarray(young_pos, dtype=np.int64)
    old_pos = np.asarray(old_pos, dtype=np.int64)

    match_a = match_category_controls(
        beta_a, ref_pos, categories,
        cgi_class=cgi_class, probe_type=probe_type,
        k_rule=k_rule, calipers=calipers,
        max_treated=max_treated, min_matched=min_matched,
    )
    match_b = match_category_controls(
        beta_b, ref_pos, categories,
        cgi_class=cgi_class, probe_type=probe_type,
        k_rule=k_rule, calipers=calipers,
        max_treated=max_treated, min_matched=min_matched,
    )

    active_a = {c: (spec, nm, nc) for c, spec, nm, nc in match_a['active_cats']}
    active_b = {c: (spec, nm, nc) for c, spec, nm, nc in match_b['active_cats']}
    shared_cats = [c for c in categories if c in active_a and c in active_b]
    bal_a_df = pd.DataFrame(match_a['balance_rows'])
    bal_b_df = pd.DataFrame(match_b['balance_rows'])
    if not shared_cats:
        return pd.DataFrame(), bal_a_df, bal_b_df, {'max_quadratic_residual': 0.0, 'max_kl_residual': 0.0}

    weights_a = {f'{c}__{k}': match_a['weights'][f'{c}__{k}'] for c in shared_cats for k in ('treated', 'control')}
    weights_b = {f'{c}__{k}': match_b['weights'][f'{c}__{k}'] for c in shared_cats for k in ('treated', 'control')}

    # Single shared donor-paired bootstrap draw across both populations
    rng = np.random.default_rng(seed)
    w_ref = _boot_weights(len(ref_pos), n_boot, rng)
    w_y = _boot_weights(len(young_pos), n_boot, rng)
    w_o = _boot_weights(len(old_pos), n_boot, rng)

    means_a, diag_a = accumulate_weighted_band_moments(
        beta_a, ref_pos, young_pos, old_pos, weights_a, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
    )
    means_b, diag_b = accumulate_weighted_band_moments(
        beta_b, ref_pos, young_pos, old_pos, weights_b, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
    )
    max_q_res = max(diag_a['max_quadratic_residual'], diag_b['max_quadratic_residual'])
    max_kl_res = max(diag_a['max_kl_residual'], diag_b['max_kl_residual'])
    if max_q_res > 1e-10 or max_kl_res > 1e-10:
        raise ValueError(f'Paired category decomposition residual exceeded tolerance: q={max_q_res}, kl={max_kl_res}')

    der_a = {k: _derived_contrast_series(m) for k, m in means_a.items()}
    der_b = {k: _derived_contrast_series(m) for k, m in means_b.items()}

    rows: list[dict] = []
    for cname in shared_cats:
        spec, nm_a, nc_a = active_a[cname]
        _, nm_b, nc_b = active_b[cname]
        for mname in CATEGORY_EXCESS_METRICS:
            ex_a = der_a[f'{cname}__treated'][mname] - der_a[f'{cname}__control'][mname]
            ex_b = der_b[f'{cname}__treated'][mname] - der_b[f'{cname}__control'][mname]
            diff = ex_a - ex_b
            a_est, a_se, a_lo, a_hi = _summarize_boot(ex_a)
            b_est, b_se, b_lo, b_hi = _summarize_boot(ex_b)
            d_est, d_se, d_lo, d_hi = _summarize_boot(diff)
            rows.append({
                'population_a': pop_a,
                'population_b': pop_b,
                'category': cname,
                'family': str(spec.get('family', cname)),
                'claim': 'C3b' if spec.get('family') == 'polycomb' else str(spec.get('claim', '')),
                'metric': mname,
                'n_ref_pairs': len(ref_pos),
                'n_young_pairs': len(young_pos),
                'n_old_pairs': len(old_pos),
                'n_matched_a': nm_a,
                'n_controls_a': nc_a,
                'n_matched_b': nm_b,
                'n_controls_b': nc_b,
                'n_boot': n_boot,
                'seed': seed,
                'excess_a': a_est,
                'excess_a_ci_low': a_lo,
                'excess_a_ci_high': a_hi,
                'excess_b': b_est,
                'excess_b_ci_low': b_lo,
                'excess_b_ci_high': b_hi,
                'diff_a_minus_b': d_est,
                'diff_boot_se': d_se,
                'diff_ci_low': d_lo,
                'diff_ci_high': d_hi,
            })

    diag = {
        'max_quadratic_residual': float(max_q_res),
        'max_kl_residual': float(max_kl_res),
        'n_shared_categories': len(shared_cats),
    }
    return pd.DataFrame(rows), bal_a_df, bal_b_df, diag


# --------------------------------------------------------------------------- I1: paired lineage-identity information

def _ols_prediction_weights(
    X_raw: np.ndarray,
    age_raw: np.ndarray,
    age_grid: tuple[float, float],
    center: float,
    mult: np.ndarray,
    *,
    scale: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (2, n_obs) linear prediction weights for covariate-standardized WLS at age_grid.

    Matches ``itoa.statistics.identity_information.fitted_type_means`` with covariates centred at the
    weighted (bootstrap) sample mean so ``W @ Y`` gives exact covariate-standardized predicted means.
    """
    w = np.asarray(mult, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0:
        raise ValueError('Bootstrap weights must sum to a positive number')
    x_age = (age_raw - center) / scale
    if X_raw.shape[1] > 2:
        Z = X_raw[:, 2:]
        z_bar = (w @ Z) / w_sum
        Zc = Z - z_bar[None, :]
        X = np.column_stack([np.ones_like(x_age), x_age, Zc])
    else:
        X = np.column_stack([np.ones_like(x_age), x_age])

    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    # Normal equations via pseudoinverse: coef = pinv(Xw) @ (sw[:, None] * Y)
    P = np.linalg.pinv(Xw) * sw[None, :]  # (k, n_obs)
    g0 = np.zeros(X.shape[1], dtype=np.float64)
    g1 = np.zeros(X.shape[1], dtype=np.float64)
    g0[0], g0[1] = 1.0, (float(age_grid[0]) - center) / scale
    g1[0], g1[1] = 1.0, (float(age_grid[1]) - center) / scale
    return g0 @ P, g1 @ P


def paired_identity_information(
    beta_a: np.ndarray,
    beta_b: np.ndarray,
    samples_paired: pd.DataFrame,
    ref_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    pop_a: str = 'PopA',
    pop_b: str = 'PopB',
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    age_grid: tuple[float, float] = (50.0, 75.0),
    young_pos: np.ndarray | None = None,
    old_pos: np.ndarray | None = None,
    panel_thresholds: tuple[float, ...] = (0.20, 0.30),
    min_panel_cpg: int = 50,
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> pd.DataFrame:
    """Claim I1: same-donor paired marginal lineage-identity mutual information I(M; C) across age.

    Lineage-discriminating CpG panels (``|q_A - q_B| >= threshold``) are selected strictly from
    held-out paired ``ref_pos`` donors (age-blind, zero evaluation leakage), alongside an ``All``
    genome-wide control row. Covariate-standardized fitted means at ``age_grid`` (a_young, a_old)
    use exact linear WLS prediction weights matching ``itoa.statistics.identity_information.fitted_identity_mi``,
    with synchronized donor-paired bootstrap 95% CIs across Population A and Population B.
    """
    if beta_a.shape != beta_b.shape:
        raise ValueError(f'Aligned paired beta matrices must share shape, got {beta_a.shape} vs {beta_b.shape}')
    ref_pos = np.asarray(ref_pos, dtype=np.int64)
    eval_pos = np.asarray(eval_pos, dtype=np.int64)
    n_probes = beta_a.shape[1]

    # Age-blind reference panel selection strictly on held-out paired young reference donors
    q_a = np.asarray(beta_a[ref_pos], dtype=np.float64).mean(axis=0)
    q_b = np.asarray(beta_b[ref_pos], dtype=np.float64).mean(axis=0)
    abs_gap = np.abs(q_a - q_b)

    panels: list[tuple[str, np.ndarray]] = []
    for thr in panel_thresholds:
        ix = np.flatnonzero(abs_gap >= float(thr))
        if len(ix) >= min_panel_cpg:
            panels.append((f'ref_gap_ge_{int(round(thr * 100)):02d}', ix))
    panels.append(('All', np.arange(n_probes, dtype=np.int64)))

    # Complete-case evaluation paired donors
    ev_df = samples_paired.iloc[eval_pos]
    X_raw, keep = _build_design_matrix(ev_df, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) < max(6, X_raw.shape[1] + 2):
        return pd.DataFrame()
    eval_kept = eval_pos[keep]
    n_obs = len(eval_kept)
    age_raw = pd.to_numeric(ev_df[time_col], errors='raise').to_numpy(dtype=np.float64)[keep]
    center = float(age_raw.mean())

    # Synchronized paired donor bootstrap weights: row 0 = observed (all 1s), rows 1..B = multinomial counts
    rng = np.random.default_rng(seed)
    M_boot = _boot_weights(n_obs, n_boot, rng)
    M_boot[0] = np.ones(n_obs, dtype=np.float64)
    M_boot[1:] = M_boot[1:] * float(n_obs)

    n_rep = n_boot + 1
    W_y = np.empty((n_rep, n_obs), dtype=np.float64)
    W_o = np.empty((n_rep, n_obs), dtype=np.float64)
    for b in range(n_rep):
        W_y[b], W_o[b] = _ols_prediction_weights(X_raw, age_raw, age_grid, center, M_boot[b], scale=10.0)

    B_a_ev = np.asarray(beta_a[eval_kept], dtype=np.float64)
    B_b_ev = np.asarray(beta_b[eval_kept], dtype=np.float64)

    has_bands = (
        young_pos is not None and old_pos is not None
        and len(young_pos) >= 3 and len(old_pos) >= 3
    )
    if has_bands:
        y_pos = np.asarray(young_pos, dtype=np.int64)
        o_pos = np.asarray(old_pos, dtype=np.int64)
        band_mi_y = band_identity_mi(beta_a[y_pos], beta_b[y_pos])
        band_mi_o = band_identity_mi(beta_a[o_pos], beta_b[o_pos])

    rows: list[dict] = []
    for pname, idx in panels:
        n_cpg = len(idx)
        sum_mi_y = np.zeros(n_rep, dtype=np.float64)
        sum_mi_o = np.zeros(n_rep, dtype=np.float64)
        clipped_obs = 0

        for start in range(0, n_cpg, chunk_size):
            sl = idx[start:start + chunk_size]
            ba_c = B_a_ev[:, sl]
            bb_c = B_b_ev[:, sl]
            p1_y_raw = W_y @ ba_c
            p2_y_raw = W_y @ bb_c
            p1_o_raw = W_o @ ba_c
            p2_o_raw = W_o @ bb_c
            clipped_obs += int(
                np.sum((p1_y_raw[0] < 0) | (p1_y_raw[0] > 1))
                + np.sum((p2_y_raw[0] < 0) | (p2_y_raw[0] > 1))
                + np.sum((p1_o_raw[0] < 0) | (p1_o_raw[0] > 1))
                + np.sum((p2_o_raw[0] < 0) | (p2_o_raw[0] > 1))
            )
            sum_mi_y += identity_mi(np.clip(p1_y_raw, 0.0, 1.0), np.clip(p2_y_raw, 0.0, 1.0)).sum(axis=1)
            sum_mi_o += identity_mi(np.clip(p1_o_raw, 0.0, 1.0), np.clip(p2_o_raw, 0.0, 1.0)).sum(axis=1)

        i_y = sum_mi_y / float(n_cpg)
        i_o = sum_mi_o / float(n_cpg)
        delta_i = i_o - i_y
        with np.errstate(divide='ignore', invalid='ignore'):
            pct = np.where(i_y > 1e-6, 100.0 * delta_i / i_y, np.nan)

        iy_est, _, iy_lo, iy_hi = _summarize_boot(i_y)
        io_est, _, io_lo, io_hi = _summarize_boot(i_o)
        di_est, di_se, di_lo, di_hi = _summarize_boot(delta_i)
        pct_est, pct_se, pct_lo, pct_hi = _summarize_boot(pct)
        ref_mi = float(identity_mi(q_a[idx], q_b[idx]).mean())
        b_di = float(band_mi_o[idx].mean() - band_mi_y[idx].mean()) if has_bands else np.nan

        rows.append({
            'population_a': pop_a,
            'population_b': pop_b,
            'panel': pname,
            'claim': 'I1',
            'n_cpg': int(n_cpg),
            'n_ref_pairs': int(len(ref_pos)),
            'n_eval_pairs': int(n_obs),
            'age_young': float(age_grid[0]),
            'age_old': float(age_grid[1]),
            'n_boot': int(n_boot),
            'seed': int(seed),
            'ref_mi_bits': ref_mi,
            'I_young_bits': iy_est,
            'I_young_ci_low': iy_lo,
            'I_young_ci_high': iy_hi,
            'I_old_bits': io_est,
            'I_old_ci_low': io_lo,
            'I_old_ci_high': io_hi,
            'delta_I_bits': di_est,
            'delta_I_se': di_se,
            'delta_I_ci_low': di_lo,
            'delta_I_ci_high': di_hi,
            'pct_change': pct_est,
            'pct_change_se': pct_se,
            'pct_change_ci_low': pct_lo,
            'pct_change_ci_high': pct_hi,
            'band_delta_I_bits': b_di,
            'clipped_obs_predictions': int(clipped_obs),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- C8: paired departure comparison (dB)

def paired_departure_comparison(
    beta_a: np.ndarray,
    beta_b: np.ndarray,
    samples_paired: pd.DataFrame,
    ref_pos: np.ndarray,
    eval_pos: np.ndarray,
    young_pos: np.ndarray,
    old_pos: np.ndarray,
    *,
    pop_a: str = 'PopA',
    pop_b: str = 'PopB',
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    n_boot: int = 500,
    seed: int = 42,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> pd.DataFrame:
    """Claim C8: same-donor paired total departure contrast (PopB minus PopA) in dB and beta^2.

    Computes both:
    1. Band-contrast ``L_D_db = 10 log10(D_old / D_young)`` and ``delta_D`` (synchronized donor-paired
       bootstrap across ``ref_pos``, ``young_pos``, ``old_pos``), matching Part I C8
       (``CD4 +1.17 dB`` vs. ``CD14 +2.20 dB``, diff ``-1.03 dB``).
    2. Continuous covariate-adjusted ``distortion_db`` slope (``dB/decade`` on ``eval_pos``) and
       paired difference ``slope_b - slope_a`` for full statistical efficiency across continuous ages.
    """
    if beta_a.shape != beta_b.shape:
        raise ValueError(f'Aligned paired beta matrices must share shape, got {beta_a.shape} vs {beta_b.shape}')
    n_probes = beta_a.shape[1]
    ref_pos = np.asarray(ref_pos, dtype=np.int64)
    eval_pos = np.asarray(eval_pos, dtype=np.int64)
    young_pos = np.asarray(young_pos, dtype=np.int64)
    old_pos = np.asarray(old_pos, dtype=np.int64)

    rows: list[dict[str, Any]] = []

    # 1. Band-contrast C8 (when both bands have >= 3 paired donors)
    if len(ref_pos) >= 3 and len(young_pos) >= 3 and len(old_pos) >= 3:
        rng = np.random.default_rng(seed)
        w_ref = _boot_weights(len(ref_pos), n_boot, rng)
        w_y = _boot_weights(len(young_pos), n_boot, rng)
        w_o = _boot_weights(len(old_pos), n_boot, rng)
        w_all = {'All': np.full(n_probes, 1.0 / float(n_probes), dtype=np.float64)}
        ma, da = accumulate_weighted_band_moments(
            beta_a, ref_pos, young_pos, old_pos, w_all, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
        )
        mb, db = accumulate_weighted_band_moments(
            beta_b, ref_pos, young_pos, old_pos, w_all, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
        )
        if max(da['max_quadratic_residual'], db['max_quadratic_residual']) > 1e-10:
            raise ValueError('C8 band decomposition residual exceeded tolerance')
        der_a = _derived_contrast_series(ma['All'])
        der_b = _derived_contrast_series(mb['All'])
        for mname, unit in (
            ('L_D_db', 'dB'),
            ('delta_D', 'beta^2'),
            ('delta_s2', 'beta^2'),
            ('dispersion_share_delta', 'share'),
        ):
            va = der_a[mname]
            vb = der_b[mname]
            diff = vb - va  # PopB - PopA (e.g., CD4 - CD14)
            ae, _, alo, ahi = _summarize_boot(va)
            be, _, blo, bhi = _summarize_boot(vb)
            de, dse, dlo, dhi = _summarize_boot(diff)
            rows.append({
                'population_a': pop_a,
                'population_b': pop_b,
                'claim': 'C8',
                'design': 'band_contrast',
                'metric': mname,
                'unit': unit,
                'n_ref_pairs': int(len(ref_pos)),
                'n_eval_pairs': int(len(eval_pos)),
                'n_young_pairs': int(len(young_pos)),
                'n_old_pairs': int(len(old_pos)),
                'est_a': ae, 'ci_low_a': alo, 'ci_high_a': ahi,
                'est_b': be, 'ci_low_b': blo, 'ci_high_b': bhi,
                'diff_b_minus_a': de, 'diff_se': dse, 'diff_ci_low': dlo, 'diff_ci_high': dhi,
            })

    # 2. Continuous covariate-adjusted distortion_db slope (dB/decade) on eval_pos
    ev_df = samples_paired.iloc[eval_pos]
    X, keep = _build_design_matrix(ev_df, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) >= max(8, X.shape[1] + 2):
        ev_kept = eval_pos[keep]
        n_obs = len(ev_kept)
        q_a = np.asarray(beta_a[ref_pos], dtype=np.float64).mean(axis=0)
        q_b = np.asarray(beta_b[ref_pos], dtype=np.float64).mean(axis=0)
        da_vec = np.zeros(n_obs, dtype=np.float64)
        db_vec = np.zeros(n_obs, dtype=np.float64)
        for start in range(0, n_probes, chunk_size):
            end = min(start + chunk_size, n_probes)
            pa = np.asarray(beta_a[ev_kept, start:end], dtype=np.float64)
            pb = np.asarray(beta_b[ev_kept, start:end], dtype=np.float64)
            da_vec += np.sum((pa - q_a[start:end]) ** 2, axis=1)
            db_vec += np.sum((pb - q_b[start:end]) ** 2, axis=1)
        da_vec /= float(n_probes)
        db_vec /= float(n_probes)
        la_db = 10.0 * np.log10(np.maximum(da_vec, 1e-15))
        lb_db = 10.0 * np.log10(np.maximum(db_vec, 1e-15))

        Y = np.column_stack([la_db, lb_db, lb_db - la_db, da_vec, db_vec, db_vec - da_vec])
        rng2 = np.random.default_rng(seed + 313)
        W_b = _boot_weights(n_obs, n_boot, rng2)
        W_b[0] = np.ones(n_obs, dtype=np.float64)
        W_b[1:] = W_b[1:] * float(n_obs)
        coefs = replicate_coefficients(X, Y, W_b, pseudo=True)
        sl = coefs[:, 1, :]
        for base, mname, unit in ((0, 'distortion_db_slope', 'dB/decade'), (3, 'distortion_slope', 'beta^2/decade')):
            ae, _, alo, ahi = _summarize_boot(sl[:, base])
            be, _, blo, bhi = _summarize_boot(sl[:, base + 1])
            de, dse, dlo, dhi = _summarize_boot(sl[:, base + 2])
            rows.append({
                'population_a': pop_a,
                'population_b': pop_b,
                'claim': 'C8',
                'design': 'continuous_slope',
                'metric': mname,
                'unit': unit,
                'n_ref_pairs': int(len(ref_pos)),
                'n_eval_pairs': int(n_obs),
                'n_young_pairs': int(len(young_pos)),
                'n_old_pairs': int(len(old_pos)),
                'est_a': ae, 'ci_low_a': alo, 'ci_high_a': ahi,
                'est_b': be, 'ci_low_b': blo, 'ci_high_b': bhi,
                'diff_b_minus_a': de, 'diff_se': dse, 'diff_ci_low': dlo, 'diff_ci_high': dhi,
            })

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- I5: sort-purity directional shift

def estimate_nnls_lineage_fractions(
    beta_sub: np.ndarray,
    atlas_matrix: np.ndarray,
) -> np.ndarray:
    """Estimate non-negative normalized lineage fractions per donor via NNLS against Loyfer WGBS references.

    Parameters
    ----------
    beta_sub : ndarray of shape (n_donors, n_ref_cpgs)
    atlas_matrix : ndarray of shape (n_ref_cpgs, n_lineages)
    """
    beta_sub = np.asarray(beta_sub, dtype=np.float64)
    A = np.asarray(atlas_matrix, dtype=np.float64)
    n_donors, n_cpgs = beta_sub.shape
    if A.shape[0] != n_cpgs:
        raise ValueError(f'NNLS shape mismatch: beta {beta_sub.shape} vs atlas {A.shape}')
    n_lin = A.shape[1]
    fracs = np.zeros((n_donors, n_lin), dtype=np.float64)
    for i in range(n_donors):
        w, _ = nnls(A, beta_sub[i])
        tot = float(w.sum())
        fracs[i] = (w / tot) if tot > 0 else np.full(n_lin, 1.0 / n_lin, dtype=np.float64)
    return fracs


def paired_purity_directional_shift(
    beta_target: np.ndarray,
    samples_target: pd.DataFrame,
    marker_panels: dict[str, tuple[np.ndarray, np.ndarray]],
    deconv_probe_idx: np.ndarray,
    deconv_atlas_matrix: np.ndarray,
    contaminant_col_idx: int,
    *,
    target_pop: str = 'CD4',
    contaminant_pop: str = 'CD14',
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    n_boot: int = 500,
    n_perm: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Claim I5: test whether target-cell (CD4) shift toward contaminant (CD14) tracks sort purity.

    Primary vs. descriptive inference:
    - **Primary inference (`donor_bootstrap`)**: per-donor directional score
      ``s_i = mean_j signs_j * beta_{target, ij}`` regressed on age (per decade) with donor-bootstrap
      95% CIs before (`unadj_*`) and after (`adj_*`) NNLS purity adjustment (`donor_boot_verdict`).
    - **Descriptive only (`cpg_perm_*`)**: q-matched, sign-preserving CpG-permutation null drawing
      background CpGs from the same 5%-wide target methylation bins while holding donors fixed.
      Because holding donors fixed ignores cross-CpG correlation across shared donors, ``cpg_perm_p_two_sided``
      is anti-conservative (e.g. yields ``p = 0.0005`` for opposite-signed shifts in MESA and GSE87640) and
      MUST be reported as descriptive rather than primary inference.

    For each marker panel ``(idx, signs)`` where ``signs = sign(atlas_contaminant - atlas_target)``:
    1. Computes per-donor directional score ``s_i`` and its covariate-adjusted age slope with
       donor-bootstrap 95% CI (primary inference).
    2. Computes the descriptive q-matched, sign-preserving CpG-permutation null (donors held fixed).
    3. Estimates per-donor ``contaminant_fraction`` via NNLS strictly on ``deconv_probe_idx``
       disjoint from the evaluated marker panel (zero circularity), then re-estimates the age slope
       with ``contaminant_fraction`` added as a covariate, reporting ``attenuation_pct`` and the
       primary donor-bootstrap verdict.
    """
    n_samples, n_probes = beta_target.shape
    X, keep = _build_design_matrix(samples_target, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) < max(10, X.shape[1] + 3):
        return pd.DataFrame(), pd.DataFrame()
    B = np.asarray(beta_target[keep], dtype=np.float64)
    n_obs = B.shape[0]
    pinv_X = np.linalg.pinv(X)

    # Per-CpG covariate-adjusted age slopes and target mean methylation for q-matched permutation null
    site_slopes = np.empty(n_probes, dtype=np.float64)
    q_target = np.empty(n_probes, dtype=np.float64)
    for start in range(0, n_probes, 8192):
        end = min(start + 8192, n_probes)
        Bc = B[:, start:end]
        site_slopes[start:end] = (pinv_X @ Bc)[1]
        q_target[start:end] = Bc.mean(axis=0)

    n_qbins = 20
    q_bins = np.clip((q_target * n_qbins).astype(np.int64), 0, n_qbins - 1)
    bin_pools: dict[int, np.ndarray] = {}
    for b in range(n_qbins):
        pool = np.flatnonzero(q_bins == b)
        if pool.size > 0:
            bin_pools[b] = pool
    populated_bins = np.array(sorted(bin_pools.keys()), dtype=np.int64)
    all_idx_pool = np.arange(n_probes, dtype=np.int64)

    rng = np.random.default_rng(seed)
    W_boot = _boot_weights(n_obs, n_boot, rng)
    W_boot[0] = np.ones(n_obs, dtype=np.float64)
    W_boot[1:] = W_boot[1:] * float(n_obs)

    deconv_idx = np.asarray(deconv_probe_idx, dtype=np.int64)
    A_deconv = np.asarray(deconv_atlas_matrix, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    purity_rows: list[dict[str, Any]] = []

    for pname, (m_idx, m_signs) in marker_panels.items():
        m_idx = np.asarray(m_idx, dtype=np.int64)
        m_signs = np.asarray(m_signs, dtype=np.float64)
        if m_idx.size < 5:
            continue
        # Disjoint deconvolution CpGs (exclude any marker probe from purity estimation)
        m_set = set(m_idx.tolist())
        disjoint_mask = np.array([int(ix) not in m_set for ix in deconv_idx], dtype=bool)
        if int(disjoint_mask.sum()) < 20:
            continue
        fracs = estimate_nnls_lineage_fractions(B[:, deconv_idx[disjoint_mask]], A_deconv[disjoint_mask])
        contam_frac = fracs[:, int(contaminant_col_idx)]

        # Age slope of estimated contaminant purity fraction
        c_coefs = replicate_coefficients(X, contam_frac[:, None], W_boot, pseudo=True)
        cf_est, cf_se, cf_lo, cf_hi = _summarize_boot(c_coefs[:, 1, 0])
        purity_rows.append({
            'panel': pname,
            'target_pop': target_pop,
            'contaminant_pop': contaminant_pop,
            'n_deconv_cpgs': int(disjoint_mask.sum()),
            'n_obs': int(n_obs),
            'mean_contaminant_frac': float(contam_frac.mean()),
            'median_contaminant_frac': float(np.median(contam_frac)),
            'max_contaminant_frac': float(contam_frac.max()),
            'contaminant_frac_slope_per_decade': cf_est,
            'contaminant_frac_slope_ci_low': cf_lo,
            'contaminant_frac_slope_ci_high': cf_hi,
        })

        # Unadjusted directional score toward contaminant
        s_score = (B[:, m_idx] * m_signs[None, :]).mean(axis=1)
        unadj_coefs = replicate_coefficients(X, s_score[:, None], W_boot, pseudo=True)
        u_est, u_se, u_lo, u_hi = _summarize_boot(unadj_coefs[:, 1, 0])

        # q-matched, sign-preserving CpG permutation null (matches each marker's q_target bin and sign,
        # drawing strictly from non-marker background probes so markers never permute onto themselves)
        rng_p = np.random.default_rng(seed + 701 + len(rows))
        perm_sum = np.zeros(n_perm, dtype=np.float64)
        non_marker = np.ones(n_probes, dtype=bool)
        non_marker[m_idx] = False
        bg_all = np.flatnonzero(non_marker)
        bg_pools = {b: pool[non_marker[pool]] for b, pool in bin_pools.items()}
        bg_pop_bins = np.array([b for b, p in sorted(bg_pools.items()) if p.size >= 20], dtype=np.int64)
        marker_bins = q_bins[m_idx]
        for b_val in np.unique(marker_bins):
            in_b = np.flatnonzero(marker_bins == b_val)
            if int(b_val) in bg_pools and bg_pools[int(b_val)].size >= 20:
                pool = bg_pools[int(b_val)]
            elif bg_pop_bins.size > 0:
                nearest = int(bg_pop_bins[int(np.argmin(np.abs(bg_pop_bins - b_val)))])
                pool = bg_pools[nearest]
            else:
                pool = bg_all
            draws_b = pool[rng_p.integers(0, pool.size, size=(n_perm, in_b.size))]
            perm_sum += (site_slopes[draws_b] * m_signs[in_b][None, :]).sum(axis=1)
        perm_stats = perm_sum / float(m_idx.size)
        perm_null_mean = float(np.mean(perm_stats))
        perm_excess = float(u_est - perm_null_mean)
        p_cpg_two = float(
            (1 + np.sum(np.abs(perm_stats - perm_null_mean) >= abs(perm_excess))) / (n_perm + 1)
        )

        # Purity-adjusted directional score (adding contam_frac covariate)
        if float(np.std(contam_frac)) > 1e-12:
            X_adj = np.column_stack([X, contam_frac])
            adj_coefs = replicate_coefficients(X_adj, s_score[:, None], W_boot, pseudo=True)
            a_est, a_se, a_lo, a_hi = _summarize_boot(adj_coefs[:, 1, 0])
            atten = (100.0 * (1.0 - a_est / u_est)) if abs(u_est) > 1e-12 else float('nan')
            corr_s_purity = float(np.corrcoef(s_score, contam_frac)[0, 1])
        else:
            a_est, a_se, a_lo, a_hi, atten, corr_s_purity = u_est, u_se, u_lo, u_hi, 0.0, float('nan')

        ex_unadj = bool(np.isfinite(u_lo) and np.isfinite(u_hi) and ((u_lo > 0.0) or (u_hi < 0.0)))
        ex_adj = bool(np.isfinite(a_lo) and np.isfinite(a_hi) and ((a_lo > 0.0) or (a_hi < 0.0)))
        if not (np.isfinite(u_lo) and np.isfinite(u_hi)):
            boot_verdict = 'not_estimable'
        elif not ex_unadj:
            boot_verdict = 'unadj_unresolved'
        elif not ex_adj:
            boot_verdict = 'attenuated_to_null'
        elif (u_est * a_est) > 0.0:
            boot_verdict = 'persists_after_purity_adj'
        else:
            boot_verdict = 'sign_reversed_after_purity_adj'

        rows.append({
            'panel': pname,
            'claim': 'I5',
            'target_pop': target_pop,
            'contaminant_pop': contaminant_pop,
            'primary_inference': 'donor_bootstrap',
            'donor_boot_verdict': boot_verdict,
            'n_markers': int(m_idx.size),
            'n_obs': int(n_obs),
            'n_boot': int(n_boot),
            'n_perm': int(n_perm),
            'unadj_slope_per_decade': u_est,
            'unadj_boot_se': u_se,
            'unadj_ci_low': u_lo,
            'unadj_ci_high': u_hi,
            'adj_slope_per_decade': a_est,
            'adj_boot_se': a_se,
            'adj_ci_low': a_lo,
            'adj_ci_high': a_hi,
            'attenuation_pct': atten,
            'corr_score_with_purity': corr_s_purity,
            'donor_boot_excludes_zero_unadj': ex_unadj,
            'donor_boot_excludes_zero_adj': ex_adj,
            'cpg_perm_role': 'descriptive_only_donors_fixed_anticonservative',
            'cpg_perm_null_mean': perm_null_mean,
            'cpg_perm_excess_per_decade': perm_excess,
            'cpg_perm_p_two_sided': p_cpg_two,
        })

    return pd.DataFrame(rows), pd.DataFrame(purity_rows)
