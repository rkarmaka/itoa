"""Pure float64 count-preserving longitudinal and cross-sectional sequencing ITOA statistics.

Definitions only (zero I/O). Reuses ``itoa.statistics.count_framework`` and ``itoa.core`` for exact
binomial sampling-variance subtraction and equal-depth hypergeometric entropy comparisons.

Interpretation notes:
  - Read-depth sampling noise v = p(1 - p)/(n - 1) is separated from true biological drift and dispersion.
  - Within-person longitudinal drift (GSE222340) is explicitly compared against cross-sectional baseline
    slopes on the exact same CpGs (Guardrail #6).
  - Unbiased noise-corrected estimators (D_corr, B_c, N_c) are not truncated at zero.
"""
from __future__ import annotations

import itertools
import math
from typing import Mapping

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ..core import entropy as binary_entropy
from .count_framework import equal_depth, quadratic, read_variance, size_matched_information
from .coupling import PSEUDOCOUNT as COUPLING_PSEUDOCOUNT
from .coupling import association as coupling_association
from .coupling import coupling_metrics
from .study_contrasts import summarize_boot_centered
from .tier2_claims import _build_design_matrix, _find_zero_crossing


def _fit_hc3_safe(y: np.ndarray, X: np.ndarray):
    """Fit HC3 OLS with rank, non-constant outcome, and QR unit-leverage guards (matching regression.py)."""
    yy = np.asarray(y, dtype=np.float64)
    Xm = np.asarray(X, dtype=np.float64)
    if len(yy) <= Xm.shape[1] + 2:
        return None
    if not (np.isfinite(yy).all() and np.isfinite(Xm).all()):
        return None
    if np.ptp(yy) <= 1e-12 * max(1.0, float(np.max(np.abs(yy)))):
        return None
    if np.linalg.matrix_rank(Xm) < Xm.shape[1]:
        return None
    q_mat, _ = np.linalg.qr(Xm)
    if np.any(np.sum(q_mat ** 2, axis=1) >= 1.0 - 1e-12):
        return None
    return sm.OLS(yy, Xm).fit(cov_type='HC3')


def regress_scalar_age_hc3(
    samples: pd.DataFrame,
    outcome_col: str,
    *,
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    time_scale: float = 10.0,
) -> dict[str, float] | None:
    """Pure HC3 OLS regression of a scalar per-donor outcome column on age (per ``time_scale`` years)."""
    if outcome_col not in samples.columns or samples.empty:
        return None
    X, keep = _build_design_matrix(samples, time_col, covariates, categorical, time_scale=time_scale)
    y_all = pd.to_numeric(samples[outcome_col], errors='coerce').to_numpy(dtype=np.float64)
    keep_y = keep & np.isfinite(y_all)
    if int(keep_y.sum()) <= X.shape[1] + 2:
        return None
    sub_mask = np.isfinite(y_all[keep])
    X_use = X[sub_mask]
    y_use = y_all[keep][sub_mask]
    fit = _fit_hc3_safe(y_use, X_use)
    if fit is None:
        return None
    ci = fit.conf_int()
    return {
        'n': int(len(y_use)),
        'slope_per_decade': float(fit.params[1]),
        'se_hc3': float(fit.bse[1]),
        'ci_low': float(ci[1, 0]),
        'ci_high': float(ci[1, 1]),
        'p_value': float(fit.pvalues[1]),
    }


def evaluate_cg_ca_coupling_age(
    donor_tile_counts: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    samples: pd.DataFrame,
    *,
    id_col: str = 'sample_id',
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    min_tiles: int = 50,
    pseudocount: float = COUPLING_PSEUDOCOUNT,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute per-donor regional CG–CA coupling via ``itoa.statistics.coupling`` and test age association.

    Parameters
    ----------
    donor_tile_counts : mapping sample_id -> (cg_meth, cg_unmeth, ca_meth, ca_unmeth)
        Aligned autosomal 100-bp tile counts per donor (every tile covered in both CG and CA).
    """
    rows: list[dict[str, object]] = []
    for r in samples.itertuples(index=False):
        sid = str(getattr(r, id_col))
        if sid not in donor_tile_counts:
            continue
        cg_m, cg_u, ca_m, ca_u = donor_tile_counts[sid]
        if len(cg_m) < min_tiles:
            continue
        try:
            met = coupling_metrics(cg_m, cg_u, ca_m, ca_u, pseudocount=pseudocount)
        except ValueError:
            continue
        rec: dict[str, object] = {id_col: sid, time_col: float(getattr(r, time_col))}
        for c in covariates:
            if hasattr(r, c):
                rec[c] = getattr(r, c)
            elif c in samples.columns:
                rec[c] = samples.loc[samples[id_col].astype(str) == sid, c].iloc[0]
        rec.update(met)
        rows.append(rec)

    donor_df = pd.DataFrame(rows)
    if donor_df.empty:
        return {'donors': donor_df, 'summary': {'n_donors': 0}}

    ages = donor_df[time_col].to_numpy(dtype=np.float64)
    assoc_slope = coupling_association(
        donor_df['slope'].to_numpy(dtype=np.float64), ages, n_boot=n_boot, seed=seed, n_random_perm=5000,
    )
    assoc_spearman = coupling_association(
        donor_df['spearman_beta'].to_numpy(dtype=np.float64), ages, n_boot=n_boot, seed=seed + 1, n_random_perm=5000,
    )
    hc3_unadj = regress_scalar_age_hc3(donor_df, 'slope', time_col=time_col, covariates=(), categorical=())
    hc3_adj = regress_scalar_age_hc3(
        donor_df, 'slope', time_col=time_col, covariates=covariates, categorical=categorical,
    )
    return {
        'donors': donor_df,
        'summary': {
            'n_donors': int(len(donor_df)),
            'median_n_windows': float(np.median(donor_df['n_windows'])),
            'mean_coupling_slope': float(np.mean(donor_df['slope'])),
            'sd_coupling_slope': float(np.std(donor_df['slope'], ddof=1)) if len(donor_df) > 1 else np.nan,
            'mean_spearman_beta': float(np.mean(donor_df['spearman_beta'])),
            'mean_pearson_m': float(np.mean(donor_df['pearson_m'])),
            'age_association_slope': assoc_slope,
            'age_association_spearman_beta': assoc_spearman,
            'hc3_slope_unadjusted': hc3_unadj,
            'hc3_slope_adjusted': hc3_adj,
        },
    }


def exact_signflip_p(values: np.ndarray, *, max_exact: int = 16, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided paired sign-flip p-value for the mean of ``values`` (exact for n <= max_exact)."""
    d = np.asarray(values, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return np.nan
    obs = abs(float(np.mean(d)))
    if obs <= 1e-15:
        return 1.0
    if n <= max_exact:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        means = np.abs((signs @ d) / float(n))
        return float(np.mean(means >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
    means = np.abs((signs @ d) / float(n))
    return float((np.sum(means >= obs - 1e-15) + 1) / (n_perm + 1))


def _boot_mean_ci(values: np.ndarray, *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x[0]) if len(x) == 1 else np.nan), np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bm = x[idx].mean(axis=1)
    return float(np.mean(x)), float(np.std(bm, ddof=1)), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


# --------------------------------------------------------------------------- 1. Longitudinal Within-Person WGBS
def longitudinal_within_person_itoa(
    k_young: np.ndarray,
    n_young: np.ndarray,
    k_old: np.ndarray,
    n_old: np.ndarray,
    ages_young: np.ndarray,
    ages_old: np.ndarray,
    *,
    donor_ids: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    chunk_size: int = 200_000,
) -> dict[str, object]:
    """True within-person longitudinal ITOA decomposition and Guardrail #6 longitudinal-vs-cross-sectional test.

    Parameters
    ----------
    k_young, n_young, k_old, n_old : (M, J) integer arrays
        Paired read counts for M donors at two timepoints across J common CpGs (all n >= 2).
    ages_young, ages_old : (M,) float64 arrays
        Exact ages in years for each donor's younger and older samples (ages_old > ages_young).
    """
    ky = np.asarray(k_young, dtype=np.int64)
    ny = np.asarray(n_young, dtype=np.int64)
    ko = np.asarray(k_old, dtype=np.int64)
    no = np.asarray(n_old, dtype=np.int64)
    ay = np.asarray(ages_young, dtype=np.float64)
    ao = np.asarray(ages_old, dtype=np.float64)

    if not (ky.shape == ny.shape == ko.shape == no.shape) or ky.ndim != 2:
        raise ValueError('k_young, n_young, k_old, n_old must be 2-D arrays of identical shape (M, J)')
    M, J = ky.shape
    if M < 3 or J < 10:
        raise ValueError(f'Need M >= 3 paired donors and J >= 10 CpGs; got M={M}, J={J}')
    dt_dec = (ao - ay) / 10.0
    if np.any(dt_dec <= 0.0):
        raise ValueError('Every paired donor must satisfy ages_old > ages_young')
    if np.any(ny < 2) or np.any(no < 2):
        raise ValueError('All paired counts require coverage >= 2 for unbiased binomial variance subtraction')

    dids = donor_ids or [f'Donor_{i+1}' for i in range(M)]
    rng = np.random.default_rng(seed)

    # Precompute donor-level bootstrap weights (hoisted outside chunk loop)
    boot_idx = rng.integers(0, M, size=(n_boot, M))
    W_boot = np.zeros((n_boot, M), dtype=np.float64)
    for m_i in range(M):
        W_boot[:, m_i] = (boot_idx == m_i).sum(axis=1)
    W2_boot = W_boot * W_boot
    off_den = float(M * M) - W2_boot.sum(axis=1)  # sum_{i!=j} w_i w_j
    valid_b = off_den > 0.0
    safe_den = np.where(valid_b, off_den, 1.0)

    # Cross-sectional baseline age design (centered, per decade)
    ay_dec = (ay - ay.mean()) / 10.0
    sxx_y = float(np.sum(ay_dec * ay_dec))
    ao_dec = (ao - ao.mean()) / 10.0
    sxx_o = float(np.sum(ao_dec * ao_dec))

    # Accumulators across chunks (memory-light for millions of WGBS CpGs)
    sum_d_raw = np.zeros(M, dtype=np.float64)
    sum_v_delta = np.zeros(M, dtype=np.float64)
    sum_d_corr = np.zeros(M, dtype=np.float64)
    sum_delta = np.zeros(M, dtype=np.float64)
    sum_h_young_eq = np.zeros(M, dtype=np.float64)
    sum_h_old_eq = np.zeros(M, dtype=np.float64)
    sum_beta_y = np.zeros(M, dtype=np.float64)
    sum_beta_o = np.zeros(M, dtype=np.float64)

    # Cross-donor longitudinal decomposition sums (point + bootstrap)
    sum_B_raw = 0.0
    sum_N_raw = 0.0
    sum_B_c = 0.0
    sum_N_c = 0.0
    sum_D_raw_all = 0.0
    sum_V_all = 0.0
    boot_Bc = np.zeros(n_boot, dtype=np.float64)
    boot_Nc = np.zeros(n_boot, dtype=np.float64)
    boot_Dcorr = np.zeros(n_boot, dtype=np.float64)

    # longitudinal vs cross-sectional site-slope moments
    n_slope_tot = 0
    s_bl = 0.0
    s_bx = 0.0
    s_bl2 = 0.0
    s_bx2 = 0.0
    s_blbx = 0.0
    s_sign_agree = 0
    s_abs_bl = 0.0
    s_abs_bx = 0.0
    # 20 midpoint-q bins (symmetric across young & old to prevent baseline regression-to-the-mean)
    n_bins = 20
    bin_n = np.zeros(n_bins, dtype=np.int64)
    bin_q_sum = np.zeros(n_bins, dtype=np.float64)
    bin_qbase_sum = np.zeros(n_bins, dtype=np.float64)
    bin_long_donor_sum = np.zeros((M, n_bins), dtype=np.float64)
    bin_xsec_sum = np.zeros(n_bins, dtype=np.float64)
    bin_xsec_old_sum = np.zeros(n_bins, dtype=np.float64)

    for start in range(0, J, chunk_size):
        stop = min(J, start + chunk_size)
        ky_c = ky[:, start:stop]
        ny_c = ny[:, start:stop]
        ko_c = ko[:, start:stop]
        no_c = no[:, start:stop]

        py = ky_c.astype(np.float64) / ny_c.astype(np.float64)
        po = ko_c.astype(np.float64) / no_c.astype(np.float64)
        vy = read_variance(ky_c, ny_c)
        vo = read_variance(ko_c, no_c)

        delta = po - py  # (M, c)
        v_delta = vy + vo
        d2 = delta * delta

        sum_d_raw += d2.sum(axis=1)
        sum_v_delta += v_delta.sum(axis=1)
        sum_d_corr += (d2 - v_delta).sum(axis=1)
        sum_delta += delta.sum(axis=1)
        sum_beta_y += py.sum(axis=1)
        sum_beta_o += po.sum(axis=1)

        # Equal-depth paired downsampling per donor-site for unbiased E4 within-donor entropy
        d_min = np.minimum(ny_c, no_c)
        ky_eq = rng.hypergeometric(ky_c, ny_c - ky_c, d_min).astype(np.float64) / d_min.astype(np.float64)
        ko_eq = rng.hypergeometric(ko_c, no_c - ko_c, d_min).astype(np.float64) / d_min.astype(np.float64)
        sum_h_young_eq += binary_entropy(ky_eq).sum(axis=1)
        sum_h_old_eq += binary_entropy(ko_eq).sum(axis=1)

        # Cross-donor decomposition of longitudinal shifts delta (M, c)
        mu_d = delta.mean(axis=0)
        s2_d = delta.var(axis=0, ddof=1)
        v_mean = v_delta.mean(axis=0)
        B_raw = mu_d * mu_d
        N_raw = delta.var(axis=0, ddof=0)
        B_c = B_raw - s2_d / float(M)
        N_c = s2_d - v_mean

        sum_B_raw += float(B_raw.sum())
        sum_N_raw += float(N_raw.sum())
        sum_B_c += float(B_c.sum())
        sum_N_c += float(N_c.sum())
        sum_D_raw_all += float(d2.mean(axis=0).sum())
        sum_V_all += float(v_mean.sum())

        # Self-pair-free U-statistic donor bootstrap (eliminates small-M (M-1)/M shrinkage of s^2 and B_c):
        #   B_c = sum_{i!=j} delta_i.delta_j / (M(M-1)),  s^2 = sum_{i!=j} (delta_i-delta_j)^2 / (2 M(M-1))
        G_d = delta @ delta.T  # (M, M)
        diag_d = np.diag(G_d)  # sum_j delta_ij^2
        v_donor_sum = v_delta.sum(axis=1)  # (M,)
        mu2_b = np.einsum('bi,ij,bj->b', W_boot, G_d, W_boot) / float(M * M)
        draw_b = (W_boot @ diag_d) / float(M)
        v_b = (W_boot @ v_donor_sum) / float(M)
        s2_u_b = np.where(valid_b, (float(M * M) / safe_den) * (draw_b - mu2_b), np.nan)
        bc_u_b = np.where(valid_b, (float(M * M) * mu2_b - (W2_boot @ diag_d)) / safe_den, np.nan)
        boot_Bc += bc_u_b
        boot_Nc += s2_u_b - v_b
        boot_Dcorr += draw_b - v_b

        # : per-CpG longitudinal rate (per decade) vs cross-sectional baseline age slope
        rates = delta / dt_dec[:, None]  # (M, c)
        b_long = rates.mean(axis=0)
        b_xsec = (ay_dec[:, None] * (py - py.mean(axis=0, keepdims=True))).sum(axis=0) / sxx_y
        b_xsec_old = (ao_dec[:, None] * (po - po.mean(axis=0, keepdims=True))).sum(axis=0) / sxx_o

        n_slope_tot += (stop - start)
        s_bl += float(b_long.sum())
        s_bx += float(b_xsec.sum())
        s_bl2 += float(np.dot(b_long, b_long))
        s_bx2 += float(np.dot(b_xsec, b_xsec))
        s_blbx += float(np.dot(b_long, b_xsec))
        s_sign_agree += int(np.sum((b_long * b_xsec) > 0.0))
        s_abs_bl += float(np.abs(b_long).sum())
        s_abs_bx += float(np.abs(b_xsec).sum())

        # Midpoint q bins: Cov(p_o - p_y, 0.5*(p_o + p_y)) = 0 under symmetric read noise,
        # eliminating regression-to-the-mean artifacts from noisy 10x baseline binning.
        q_base = py.mean(axis=0)
        q_mid = 0.5 * (q_base + po.mean(axis=0))
        bidx = np.clip((q_mid * n_bins).astype(np.int64), 0, n_bins - 1)
        bin_n += np.bincount(bidx, minlength=n_bins)
        bin_q_sum += np.bincount(bidx, weights=q_mid, minlength=n_bins)
        bin_qbase_sum += np.bincount(bidx, weights=q_base, minlength=n_bins)
        bin_xsec_sum += np.bincount(bidx, weights=b_xsec, minlength=n_bins)
        bin_xsec_old_sum += np.bincount(bidx, weights=b_xsec_old, minlength=n_bins)
        for m_i in range(M):
            bin_long_donor_sum[m_i] += np.bincount(bidx, weights=rates[m_i], minlength=n_bins)

    # Per-donor summary table
    donor_rows = []
    for i in range(M):
        d_raw = sum_d_raw[i] / J
        v_del = sum_v_delta[i] / J
        d_corr = sum_d_corr[i] / J
        dh_eq = (sum_h_old_eq[i] - sum_h_young_eq[i]) / J
        donor_rows.append({
            'donor_id': dids[i],
            'age_young': float(ay[i]),
            'age_old': float(ao[i]),
            'delta_years': float(ao[i] - ay[i]),
            'delta_decades': float(dt_dec[i]),
            'mean_beta_young': float(sum_beta_y[i] / J),
            'mean_beta_old': float(sum_beta_o[i] / J),
            'mean_shift': float(sum_delta[i] / J),
            'mean_shift_per_decade': float((sum_delta[i] / J) / dt_dec[i]),
            'D_long_raw': float(d_raw),
            'read_var_delta': float(v_del),
            'D_long_corr': float(d_corr),
            'D_long_corr_per_decade': float(d_corr / dt_dec[i]),
            'H_within_young_eq': float(sum_h_young_eq[i] / J),
            'H_within_old_eq': float(sum_h_old_eq[i] / J),
            'delta_H_within_eq': float(dh_eq),
            'delta_H_within_eq_per_decade': float(dh_eq / dt_dec[i]),
        })
    donor_df = pd.DataFrame(donor_rows)

    # Group longitudinal summary metrics
    D_raw_mean = sum_D_raw_all / J
    V_mean = sum_V_all / J
    D_corr_mean = D_raw_mean - V_mean
    B_c_mean = sum_B_c / J
    N_c_mean = sum_N_c / J
    B_raw_mean = sum_B_raw / J
    N_raw_mean = sum_N_raw / J
    denom_c = B_c_mean + N_c_mean
    sys_share_c = (B_c_mean / denom_c) if denom_c > 0 else np.nan

    b_Bc = boot_Bc / J
    b_Nc = boot_Nc / J
    b_Dc = boot_Dcorr / J
    b_den = b_Bc + b_Nc
    b_sh = np.where(b_den > 0, b_Bc / b_den, np.nan)

    def _ci_arr(arr: np.ndarray) -> tuple[float, float, float]:
        fin = arr[np.isfinite(arr)]
        if len(fin) < 2:
            return np.nan, np.nan, np.nan
        return float(np.std(fin, ddof=1)), float(np.quantile(fin, 0.025)), float(np.quantile(fin, 0.975))

    # site-slope correlation (longitudinal vs cross-sectional)
    ml = s_bl / n_slope_tot
    mx = s_bx / n_slope_tot
    vl = max(0.0, s_bl2 / n_slope_tot - ml * ml)
    vx = max(0.0, s_bx2 / n_slope_tot - mx * mx)
    cov_lx = s_blbx / n_slope_tot - ml * mx
    r_long_xsec = float(cov_lx / math.sqrt(vl * vx)) if (vl > 0 and vx > 0) else np.nan

    # Direction profile across 20 midpoint q bins (longitudinal + baseline & follow-up cross-sectional)
    prof_rows = []
    q_mids = []
    l_means = []
    x_means = []
    xo_means = []
    for b in range(n_bins):
        if bin_n[b] < 50:
            continue
        qm = float(bin_q_sum[b] / bin_n[b])
        donor_rates_b = bin_long_donor_sum[:, b] / float(bin_n[b])
        lm, lse, llo, lhi = _boot_mean_ci(donor_rates_b, n_boot=n_boot, seed=seed + 300 + b)
        xm = float(bin_xsec_sum[b] / bin_n[b])
        xom = float(bin_xsec_old_sum[b] / bin_n[b])
        q_mids.append(qm); l_means.append(lm); x_means.append(xm); xo_means.append(xom)
        prof_rows.append({
            'bin_index': int(b),
            'q_low': b / float(n_bins),
            'q_high': (b + 1) / float(n_bins),
            'q_mean': qm,
            'q_base_mean': float(bin_qbase_sum[b] / bin_n[b]),
            'n_cpg': int(bin_n[b]),
            'long_slope_per_decade': lm,
            'long_boot_se': lse,
            'long_ci_low': llo,
            'long_ci_high': lhi,
            'xsec_young_slope_per_decade': xm,
            'xsec_old_slope_per_decade': xom,
        })
    dir_df = pd.DataFrame(prof_rows)
    q_star_long = _find_zero_crossing(np.array(q_mids), np.array(l_means)) if len(q_mids) >= 3 else np.nan
    q_star_xsec_young = _find_zero_crossing(np.array(q_mids), np.array(x_means)) if len(q_mids) >= 3 else np.nan
    q_star_xsec_old = _find_zero_crossing(np.array(q_mids), np.array(xo_means)) if len(q_mids) >= 3 else np.nan
    profile_r = float(np.corrcoef(l_means, x_means)[0, 1]) if len(l_means) >= 3 else np.nan
    profile_r_old = float(np.corrcoef(l_means, xo_means)[0, 1]) if len(l_means) >= 3 else np.nan

    dh_vals = donor_df['delta_H_within_eq_per_decade'].to_numpy(dtype=np.float64)
    dh_est, dh_se, dh_lo, dh_hi = _boot_mean_ci(dh_vals, n_boot=n_boot, seed=seed + 77)
    dh_p = exact_signflip_p(dh_vals)

    dcorr_vals = donor_df['D_long_corr'].to_numpy(dtype=np.float64)
    dcorr_p = exact_signflip_p(dcorr_vals)
    dcorr_dec_vals = donor_df['D_long_corr_per_decade'].to_numpy(dtype=np.float64)
    dc_dec_est, dc_dec_se, dc_dec_lo, dc_dec_hi = _boot_mean_ci(dcorr_dec_vals, n_boot=n_boot, seed=seed + 88)

    _, bc_se, bc_lo, bc_hi = summarize_boot_centered(np.concatenate(([B_c_mean], b_Bc)))
    _, nc_se, nc_lo, nc_hi = summarize_boot_centered(np.concatenate(([N_c_mean], b_Nc)))
    _, dc_se, dc_lo, dc_hi = summarize_boot_centered(np.concatenate(([D_corr_mean], b_Dc)))
    # Only report systematic_share CI when denominator is strictly positive (prevent NaN point + explosive ratio CI)
    if np.isfinite(sys_share_c) and denom_c > 0.0:
        _, sh_se, sh_lo, sh_hi = summarize_boot_centered(np.concatenate(([sys_share_c], b_sh)))
    else:
        sh_se = sh_lo = sh_hi = np.nan

    summary = {
        'n_donors': int(M),
        'n_cpg': int(J),
        'mean_delta_years': float(np.mean(ao - ay)),
        'min_delta_years': float(np.min(ao - ay)),
        'max_delta_years': float(np.max(ao - ay)),
        'D_long_raw': float(D_raw_mean),
        'B_long_raw': float(B_raw_mean),
        'N_long_raw': float(N_raw_mean),
        'identity_residual': float(D_raw_mean - (B_raw_mean + N_raw_mean)),
        'read_var_delta_mean': float(V_mean),
        'D_long_corr': float(D_corr_mean),
        'D_long_corr_ci': [dc_lo, dc_hi],
        'D_long_corr_signflip_p': float(dcorr_p),
        'D_long_corr_per_decade': float(dc_dec_est),
        'D_long_corr_per_decade_ci': [dc_dec_lo, dc_dec_hi],
        'B_c_long': float(B_c_mean),
        'B_c_long_ci': [bc_lo, bc_hi],
        'N_c_long': float(N_c_mean),
        'N_c_long_ci': [nc_lo, nc_hi],
        'systematic_share_long': float(sys_share_c),
        'systematic_share_long_ci': [sh_lo, sh_hi],
        'delta_H_within_eq_per_decade': float(dh_est),
        'delta_H_within_eq_per_decade_ci': [dh_lo, dh_hi],
        'delta_H_within_eq_signflip_p': float(dh_p),
        'site_slope_r_long_vs_xsec': float(r_long_xsec),
        'site_slope_sign_concordance': float(s_sign_agree / n_slope_tot),
        'mean_abs_slope_long': float(s_abs_bl / n_slope_tot),
        'mean_abs_slope_xsec': float(s_abs_bx / n_slope_tot),
        'q_profile_r_long_vs_xsec': float(profile_r),
        'q_profile_r_long_vs_xsec_old': float(profile_r_old),
        'q_star_long': float(q_star_long),
        'q_star_xsec': float(q_star_xsec_young),
        'q_star_xsec_young': float(q_star_xsec_young),
        'q_star_xsec_old': float(q_star_xsec_old),
    }
    return {'summary': summary, 'donors': donor_df, 'direction_profile': dir_df}


# --------------------------------------------------------------------------- 2. Count-Preserving Two-Group Sequencing ITOA (GSE104405)
def count_group_itoa(
    k_old: np.ndarray,
    n_old: np.ndarray,
    k_young: np.ndarray,
    n_young: np.ndarray,
    region_masks: Mapping[str, np.ndarray],
    *,
    cgi_class: np.ndarray | None = None,
    eq_depth: int = 10,
    epsilon: float = 0.005,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Count-preserving two-group (Aged vs Young) sequencing ITOA with binomial sampling-variance subtraction.

    Computes exact count_framework quadratic (D, B, N, read_var, B_c, N_c, D_corr = B_c + N_c) and equal-depth
    size-matched hypergeometric information quantities (E_KL, KL_mean, I, H_within) across chromatin compartments,
    plus C3_compartment (PRC2_Strong - Active_TSS), 4-bin q-stratified C4 (low-q Polycomb relative hypermethylation),
    and midpoint-binned D1/D2 direction profile (eliminating in-sample q_young regression-to-the-mean leakage).
    """
    if not 0.0 < float(epsilon) < 0.5:
        raise ValueError(f'epsilon must lie in (0, 0.5), got {epsilon}')
    ko = np.asarray(k_old, dtype=np.int64)
    no = np.asarray(n_old, dtype=np.int64)
    ky = np.asarray(k_young, dtype=np.int64)
    ny = np.asarray(n_young, dtype=np.int64)
    n_o, J = ko.shape
    n_y = ky.shape[0]
    if n_o < 2 or n_y < 2:
        raise ValueError('Need >= 2 old and >= 2 young donors')

    po = ko.astype(np.float64) / no.astype(np.float64)
    py = ky.astype(np.float64) / ny.astype(np.float64)
    q_young = py.mean(axis=0)
    # Symmetric midpoint methylation avoids in-sample q_young regression-to-the-mean leakage
    q_mid = 0.5 * (po.mean(axis=0) + q_young)

    # Equal-depth hypergeometric counts for bias-matched information / E4 entropy
    d_arr = np.full(J, int(eq_depth), dtype=np.int64)
    ko_eq = equal_depth(ko, no, d_arr, seed=seed + 11)
    ky_eq = equal_depth(ky, ny, d_arr, seed=seed + 23)
    po_eq = ko_eq.astype(np.float64) / float(eq_depth)
    py_eq = ky_eq.astype(np.float64) / float(eq_depth)
    h_o_eq = binary_entropy(po_eq)  # (n_o, J)
    h_y_eq = binary_entropy(py_eq)  # (n_y, J)

    rng = np.random.default_rng(seed)
    idx_o = rng.integers(0, n_o, size=(n_boot, n_o))
    idx_y = rng.integers(0, n_y, size=(n_boot, n_y))

    # Hoist bootstrap weight matrices outside the region loop
    Wo = np.zeros((n_boot, n_o), dtype=np.float64)
    for i in range(n_o):
        Wo[:, i] = (idx_o == i).sum(axis=1)
    Wy = np.zeros((n_boot, n_y), dtype=np.float64)
    for i in range(n_y):
        Wy[:, i] = (idx_y == i).sum(axis=1)
    Wo2 = Wo * Wo
    Wy2 = Wy * Wy
    den_o = float(n_o * n_o) - Wo2.sum(axis=1)
    den_y = float(n_y * n_y) - Wy2.sum(axis=1)
    ok_o = den_o > 0.0
    ok_y = den_y > 0.0
    safe_den_o = np.where(ok_o, den_o, 1.0)
    safe_den_y = np.where(ok_y, den_y, 1.0)
    m_info_size = min(n_o, n_y)

    # Precompute binomial read variances and young site variance for C3_compartment
    vo = read_variance(ko, no)
    vy = read_variance(ky, ny)
    s2_y_sites = py.var(axis=0, ddof=1)

    reg_rows = []
    # Also retain per-donor compartment distortion for direct paired compartment contrast (C3_compartment)
    donor_old_dist: dict[str, np.ndarray] = {}
    for rname, mask in region_masks.items():
        m = np.asarray(mask, dtype=bool)
        n_cpg = int(m.sum())
        if n_cpg < 20:
            continue
        qf = quadratic(ko[:, m], no[:, m], ky[:, m], ny[:, m])
        D_raw = float(qf['D'].mean())
        B_raw = float(qf['B'].mean())
        N_raw = float(qf['N'].mean())
        rv_old = float(qf['read_var'].mean())
        rv_yng = float(vy[:, m].mean())
        B_c = float(qf['B_c'].mean())
        N_c_old = float(qf['N_c'].mean())
        s2_yng = float(py[:, m].var(axis=0, ddof=1).mean())
        N_c_yng = s2_yng - rv_yng
        delta_N_c = N_c_old - N_c_yng
        D_corr = B_c + N_c_old
        sys_share = (B_c / D_corr) if D_corr > 0 else np.nan

        # Equal-depth E4 within-donor entropy difference (Old - Young)
        ho_d = h_o_eq[:, m].mean(axis=1)
        hy_d = h_y_eq[:, m].mean(axis=1)
        dH_eq = float(ho_d.mean() - hy_d.mean())

        # Equal-depth, group-size-matched information decomposition (explicit epsilon boundary)
        q_eq = py_eq[:, m].mean(axis=0)
        q_reg = np.clip(q_eq, float(epsilon), 1.0 - float(epsilon))
        inf_o = size_matched_information(
            ko_eq[:, m], np.full((n_o, n_cpg), eq_depth, dtype=np.int64), q_reg, size=m_info_size,
        )
        inf_y = size_matched_information(
            ky_eq[:, m], np.full((n_y, n_cpg), eq_depth, dtype=np.int64), q_reg, size=m_info_size,
        )
        dI_eq = float(inf_o['I'] - inf_y['I'])

        # Unbiased per-donor noise- and reference-variance-corrected distortion in Old against Young reference:
        # E[(p_old,i - q_young)^2 - v_old,i - s2_young / n_young] = B_c + N_c_old
        d_old_i = ((po[:, m] - q_young[m][None, :]) ** 2 - vo[:, m] - (s2_y_sites[m] / float(n_y))[None, :]).mean(axis=1)
        donor_old_dist[rname] = d_old_i

        # Fast donor bootstrap via Gram matrices (O(M^2) per region instead of O(n_boot * J))
        po_m = po[:, m]; py_m = py[:, m]
        vo_m = vo[:, m].mean(axis=1); vy_m = vy[:, m].mean(axis=1)
        G_oo = (po_m @ po_m.T) / float(n_cpg)
        G_yy = (py_m @ py_m.T) / float(n_cpg)
        G_oy = (po_m @ py_m.T) / float(n_cpg)
        diag_o = np.diag(G_oo); diag_y = np.diag(G_yy)

        mu_o2 = np.einsum('bi,ij,bj->b', Wo, G_oo, Wo) / float(n_o * n_o)
        mu_y2 = np.einsum('bi,ij,bj->b', Wy, G_yy, Wy) / float(n_y * n_y)
        mu_oy = np.einsum('bi,ij,bj->b', Wo, G_oy, Wy) / float(n_o * n_y)
        po2_b = (Wo @ diag_o) / float(n_o)
        py2_b = (Wy @ diag_y) / float(n_y)
        # Self-pair-free U-statistic variance & B_c (eliminates small-n downward bias at n_old=5, n_young=7)
        s2o_b = np.where(ok_o, (float(n_o * n_o) / safe_den_o) * (po2_b - mu_o2), np.nan)
        s2y_b = np.where(ok_y, (float(n_y * n_y) / safe_den_y) * (py2_b - mu_y2), np.nan)
        uu_o = np.where(ok_o, (float(n_o * n_o) * mu_o2 - (Wo2 @ diag_o)) / safe_den_o, np.nan)
        uu_y = np.where(ok_y, (float(n_y * n_y) * mu_y2 - (Wy2 @ diag_y)) / safe_den_y, np.nan)
        vo_b = (Wo @ vo_m) / float(n_o)
        vy_b = (Wy @ vy_m) / float(n_y)
        Bc_b = uu_o + uu_y - 2.0 * mu_oy
        Nco_b = s2o_b - vo_b
        Ncy_b = s2y_b - vy_b
        dNc_b = Nco_b - Ncy_b
        Dc_b = Bc_b + Nco_b
        dH_b = (Wo @ ho_d) / float(n_o) - (Wy @ hy_d) / float(n_y)

        _, _, bc_lo, bc_hi = summarize_boot_centered(np.concatenate(([B_c], Bc_b)))
        _, _, dnc_lo, dnc_hi = summarize_boot_centered(np.concatenate(([delta_N_c], dNc_b)))
        _, _, dc_lo, dc_hi = summarize_boot_centered(np.concatenate(([D_corr], Dc_b)))
        _, _, dh_lo, dh_hi = summarize_boot_centered(np.concatenate(([dH_eq], dH_b)))

        reg_rows.append({
            'region': rname,
            'n_cpg': n_cpg,
            'n_old': int(n_o),
            'n_young': int(n_y),
            'D_raw': D_raw,
            'B_raw': B_raw,
            'N_raw': N_raw,
            'read_var_old': rv_old,
            'read_var_young': rv_yng,
            'B_c': B_c,
            'B_c_ci_low': bc_lo,
            'B_c_ci_high': bc_hi,
            'N_c_old': N_c_old,
            'N_c_young': N_c_yng,
            'delta_N_c': delta_N_c,
            'delta_N_c_ci_low': dnc_lo,
            'delta_N_c_ci_high': dnc_hi,
            'D_corr': D_corr,
            'D_corr_ci_low': dc_lo,
            'D_corr_ci_high': dc_hi,
            'systematic_share': float(sys_share),
            'delta_I_eq': dI_eq,
            'delta_H_within_eq': dH_eq,
            'delta_H_within_eq_ci_low': dh_lo,
            'delta_H_within_eq_ci_high': dh_hi,
        })
    regions_df = pd.DataFrame(reg_rows)

    # Direct paired compartment contrasts & C4 low-q Polycomb relative hypermethylation
    contrast_rows = []
    if 'PRC2_Strong' in donor_old_dist and 'Active_TSS' in donor_old_dist:
        diff_i = donor_old_dist['PRC2_Strong'] - donor_old_dist['Active_TSS']
        est, se, lo, hi = _boot_mean_ci(diff_i, n_boot=n_boot, seed=seed + 501)
        contrast_rows.append({
            'claim': 'C3_compartment',
            'contrast': 'PRC2_Strong_minus_Active_TSS',
            'metric': 'D_corr_old',
            'unit': 'beta^2',
            'estimate': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
            'p_value': exact_signflip_p(diff_i),
        })

    # C4: low-q (< 0.20) Polycomb minus background mean shift, strictly 4-bin q_mid-stratified
    # across [0, 0.05), [0.05, 0.10), [0.10, 0.15), [0.15, 0.20) weighted by PRC2_Strong bin shares.
    if 'PRC2_Strong' in region_masks:
        prc_all = np.asarray(region_masks['PRC2_Strong'], dtype=bool)
        edges = (0.0, 0.05, 0.10, 0.15, 0.20)
        diffs_o_w = np.zeros(n_o, dtype=np.float64)
        diffs_y_w = np.zeros(n_y, dtype=np.float64)
        tot_prc_used = 0
        tot_bg_used = 0
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            in_bin = (q_mid >= lo_e) & (q_mid < hi_e)
            bp = prc_all & in_bin
            bb = (~prc_all) & in_bin
            np_b, nb_b = int(bp.sum()), int(bb.sum())
            if np_b >= 10 and nb_b >= 10:
                diffs_o_w += float(np_b) * (po[:, bp].mean(axis=1) - po[:, bb].mean(axis=1))
                diffs_y_w += float(np_b) * (py[:, bp].mean(axis=1) - py[:, bb].mean(axis=1))
                tot_prc_used += np_b
                tot_bg_used += nb_b
        if tot_prc_used >= 50 and tot_bg_used >= 50:
            diffs_o = diffs_o_w / float(tot_prc_used)
            diffs_y = diffs_y_w / float(tot_prc_used)
            est_c4 = float(diffs_o.mean() - diffs_y.mean())
            b_c4 = diffs_o[idx_o].mean(axis=1) - diffs_y[idx_y].mean(axis=1)
            _, se_c4, lo_c4, hi_c4 = summarize_boot_centered(np.concatenate(([est_c4], b_c4)))
            contrast_rows.append({
                'claim': 'C4',
                'contrast': 'PRC2_Strong_minus_bg_q_lt_02_qstrat',
                'metric': 'mean_shift_excess',
                'unit': 'beta (old - young)',
                'n_prc2_lowq': int(tot_prc_used),
                'n_bg_lowq': int(tot_bg_used),
                'estimate': est_c4,
                'boot_se': se_c4,
                'ci_low': lo_c4,
                'ci_high': hi_c4,
                'p_value': float(stats.mannwhitneyu(diffs_o, diffs_y, alternative='two-sided').pvalue),
            })

    # Direction profile across 20 midpoint-q bins (All + Island / NonIsland; zero q_young leakage)
    n_bins = 20
    strata = {'All': np.ones(J, dtype=bool)}
    if cgi_class is not None:
        ca = np.asarray(cgi_class, dtype=object)
        if int((ca == 'Island').sum()) >= 500 and int((ca != 'Island').sum()) >= 500:
            strata['Island'] = ca == 'Island'
            strata['NonIsland'] = ca != 'Island'
    dir_rows = []
    for sname, smask in strata.items():
        for b in range(n_bins):
            lo_q, hi_q = b / float(n_bins), (b + 1) / float(n_bins)
            bm = smask & (q_mid >= lo_q) & (q_mid <= hi_q if b == n_bins - 1 else q_mid < hi_q)
            if int(bm.sum()) < 50:
                continue
            mo_d = po[:, bm].mean(axis=1)
            my_d = py[:, bm].mean(axis=1)
            est_b = float(mo_d.mean() - my_d.mean())
            boot_b = mo_d[idx_o].mean(axis=1) - my_d[idx_y].mean(axis=1)
            _, _, lo_b, hi_b = summarize_boot_centered(np.concatenate(([est_b], boot_b)))
            dir_rows.append({
                'stratum': sname,
                'bin_index': b,
                'q_mean': float(q_mid[bm].mean()),
                'q_young_mean': float(q_young[bm].mean()),
                'n_cpg': int(bm.sum()),
                'mean_shift': est_b,
                'ci_low': lo_b,
                'ci_high': hi_b,
            })

    return {
        'regions': regions_df,
        'contrasts': pd.DataFrame(contrast_rows),
        'direction_profile': pd.DataFrame(dir_rows),
    }


# --------------------------------------------------------------------------- 3. Count-Preserving Continuous-Age Sequencing ITOA + Replicate Audit (GSE110728)
def replicate_technical_variance_audit(
    k_a: np.ndarray,
    n_a: np.ndarray,
    k_b: np.ndarray,
    n_b: np.ndarray,
    pair_labels: list[dict[str, str]],
) -> pd.DataFrame:
    """Compare empirical replicate-pair squared differences (p_a - p_b)^2 against binomial sampling variance v_a + v_b."""
    ka = np.asarray(k_a, dtype=np.int64)
    na = np.asarray(n_a, dtype=np.int64)
    kb = np.asarray(k_b, dtype=np.int64)
    nb = np.asarray(n_b, dtype=np.int64)
    rows = []
    for i, meta in enumerate(pair_labels):
        ok = (na[i] >= 10) & (nb[i] >= 10)
        if int(ok.sum()) < 100:
            continue
        pa = ka[i, ok].astype(np.float64) / na[i, ok].astype(np.float64)
        pb = kb[i, ok].astype(np.float64) / nb[i, ok].astype(np.float64)
        va = read_variance(ka[i, ok], na[i, ok])
        vb = read_variance(kb[i, ok], nb[i, ok])
        emp_msd = float(np.mean((pa - pb) ** 2))
        binom_msd = float(np.mean(va + vb))
        excess_tech = emp_msd - binom_msd
        r_val = float(np.corrcoef(pa, pb)[0, 1]) if (np.std(pa) > 0 and np.std(pb) > 0) else np.nan
        rows.append({
            **meta,
            'n_cpg': int(ok.sum()),
            'pearson_r': r_val,
            'empirical_msd': emp_msd,
            'binomial_expected_msd': binom_msd,
            'excess_nonbinomial_msd': excess_tech,
            'ratio_emp_to_binom': float(emp_msd / binom_msd) if binom_msd > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def count_continuous_itoa(
    k: np.ndarray,
    n: np.ndarray,
    samples: pd.DataFrame,
    region_masks: Mapping[str, np.ndarray],
    *,
    ref_mask: np.ndarray,
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    eq_depth: int = 10,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Count-preserving continuous-age sequencing ITOA with leverage-guarded HC3 covariate-adjusted slopes."""
    k_arr = np.asarray(k, dtype=np.int64)
    n_arr = np.asarray(n, dtype=np.int64)
    ref_m = np.asarray(ref_mask, dtype=bool)
    eval_m = ~ref_m
    if int(ref_m.sum()) < 3 or int(eval_m.sum()) < 10:
        raise ValueError(f'Insufficient reference ({int(ref_m.sum())}) or evaluation ({int(eval_m.sum())}) donors')

    p_all = k_arr.astype(np.float64) / n_arr.astype(np.float64)
    v_all = read_variance(k_arr, n_arr)
    q_ref = p_all[ref_m].mean(axis=0)

    # Equal-depth entropy
    J = k_arr.shape[1]
    k_eq = equal_depth(k_arr, n_arr, np.full(J, int(eq_depth), dtype=np.int64), seed=seed + 7)
    h_eq = binary_entropy(k_eq.astype(np.float64) / float(eq_depth))

    eval_df = samples.loc[eval_m].reset_index(drop=True)
    X_adj, keep_adj = _build_design_matrix(eval_df, time_col, covariates, categorical, time_scale=10.0)
    X_unadj, keep_unadj = _build_design_matrix(eval_df, time_col, (), (), time_scale=10.0)
    p_eval = p_all[eval_m]
    v_eval = v_all[eval_m]
    h_eval = h_eq[eval_m]

    donor_records = []
    slope_rows = []
    donor_dcorr_by_reg: dict[str, np.ndarray] = {}

    for rname, mask in region_masks.items():
        m = np.asarray(mask, dtype=bool)
        if int(m.sum()) < 50:
            continue
        d_raw = ((p_eval[:, m] - q_ref[m][None, :]) ** 2).mean(axis=1)
        rv = v_eval[:, m].mean(axis=1)
        d_corr = d_raw - rv
        he = h_eval[:, m].mean(axis=1)
        mb = p_eval[:, m].mean(axis=1)
        donor_dcorr_by_reg[rname] = d_corr
        for i in range(len(eval_df)):
            donor_records.append({
                'sample_id': str(eval_df.iloc[i]['sample_id']) if 'sample_id' in eval_df.columns else str(i),
                'time': float(eval_df.iloc[i][time_col]),
                'region': rname,
                'n_cpg': int(m.sum()),
                'D_raw': float(d_raw[i]),
                'read_var': float(rv[i]),
                'D_corr': float(d_corr[i]),
                'H_within_eq': float(he[i]),
                'mean_beta': float(mb[i]),
            })

        for outcome, y_vec in (('D_corr', d_corr), ('D_raw', d_raw), ('H_within_eq', he), ('mean_beta', mb)):
            for mlabel, X_mat, km in (('unadjusted', X_unadj, keep_unadj), ('adjusted', X_adj, keep_adj)):
                yy = y_vec[km]
                fit = _fit_hc3_safe(yy, X_mat)
                if fit is None:
                    continue
                ci = fit.conf_int()
                slope_rows.append({
                    'region': rname,
                    'outcome': outcome,
                    'model': mlabel,
                    'n': int(len(yy)),
                    'n_cpg': int(m.sum()),
                    'slope_per_decade': float(fit.params[1]),
                    'se_hc3': float(fit.bse[1]),
                    'ci_low': float(ci[1, 0]),
                    'ci_high': float(ci[1, 1]),
                    'p_value': float(fit.pvalues[1]),
                })

    # Direct donor-paired PRC2_Strong - Active_TSS slope contrast (C3_compartment)
    if 'PRC2_Strong' in donor_dcorr_by_reg and 'Active_TSS' in donor_dcorr_by_reg:
        diff = donor_dcorr_by_reg['PRC2_Strong'] - donor_dcorr_by_reg['Active_TSS']
        for mlabel, X_mat, km in (('unadjusted', X_unadj, keep_unadj), ('adjusted', X_adj, keep_adj)):
            yy = diff[km]
            fit = _fit_hc3_safe(yy, X_mat)
            if fit is None:
                continue
            ci = fit.conf_int()
            slope_rows.append({
                'region': 'PRC2_Strong_minus_Active_TSS',
                'outcome': 'D_corr',
                'model': mlabel,
                'n': int(len(yy)),
                'n_cpg': int(region_masks['PRC2_Strong'].sum()),
                'slope_per_decade': float(fit.params[1]),
                'se_hc3': float(fit.bse[1]),
                'ci_low': float(ci[1, 0]),
                'ci_high': float(ci[1, 1]),
                'p_value': float(fit.pvalues[1]),
            })

    slopes_df = pd.DataFrame(slope_rows)
    if not slopes_df.empty:
        fin = np.isfinite(slopes_df['p_value'].to_numpy(dtype=np.float64))
        slopes_df['q_value'] = np.nan
        if fin.any():
            slopes_df.loc[fin, 'q_value'] = multipletests(slopes_df.loc[fin, 'p_value'], method='fdr_bh')[1]

    # C4 low-q Polycomb relative hypermethylation (4-bin q_ref-stratified continuous age slope)
    c4_rows = []
    if 'PRC2_Strong' in region_masks and int(keep_adj.sum()) > X_adj.shape[1] + 2:
        prc_all = np.asarray(region_masks['PRC2_Strong'], dtype=bool)
        p_adj = p_eval[keep_adj]
        edges = (0.0, 0.05, 0.10, 0.15, 0.20)
        y_diff_w = np.zeros(len(p_adj), dtype=np.float64)
        tot_prc, tot_bg = 0, 0
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            in_bin = (q_ref >= lo_e) & (q_ref < hi_e)
            bp = prc_all & in_bin
            bb = (~prc_all) & in_bin
            np_b, nb_b = int(bp.sum()), int(bb.sum())
            if np_b >= 10 and nb_b >= 10:
                y_diff_w += float(np_b) * (p_adj[:, bp].mean(axis=1) - p_adj[:, bb].mean(axis=1))
                tot_prc += np_b
                tot_bg += nb_b
        if tot_prc >= 50 and tot_bg >= 50:
            y_diff = y_diff_w / float(tot_prc)
            fit = _fit_hc3_safe(y_diff, X_adj)
            if fit is not None:
                ci = fit.conf_int()
                c4_rows.append({
                    'claim': 'C4',
                    'contrast': 'PRC2_Strong_minus_bg_q_lt_02_qstrat',
                    'n': int(len(y_diff)),
                    'n_prc2_lowq': int(tot_prc),
                    'n_bg_lowq': int(tot_bg),
                    'slope_per_decade': float(fit.params[1]),
                    'ci_low': float(ci[1, 0]),
                    'ci_high': float(ci[1, 1]),
                    'p_value': float(fit.pvalues[1]),
                })

    return {
        'donor_table': pd.DataFrame(donor_records),
        'slopes': slopes_df,
        'c4': pd.DataFrame(c4_rows),
    }
