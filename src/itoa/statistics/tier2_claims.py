"""Phase 3 Tier 2 claim mathematics: q-stratified profiles (G4), direction/zero-crossing profiles (D1/D2/D4),
and age-blind 1:k matched-control category contrasts and clock-vs-Polycomb crossovers (C1/C2/C3/C6/S1).

Definitions only (no I/O); every numerical reduction uses float64 with explicit probability boundaries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .category_aging import matching_k
from .panel_contrast import balance_table, bootstrap_counts, knn_match, replicate_coefficients
from .study_contrasts import (
    _boot_counts,
    _boot_weights,
    _derived_contrast_series,
    _prepare_band_covariate_design,
    _weights_matrix_from_weights,
    accumulate_weighted_band_moments,
    accumulate_weighted_band_moments_jackknife,
    accumulate_weighted_band_moments_refit_covariates,
    accumulate_weighted_band_moments_refit_jackknife,
    covariate_standardize_band_betas,
    summarize_boot_centered as _summarize_boot,
    summarize_jackknife,
)

DEFAULT_Q_BINS: tuple[tuple[str, float, float], ...] = (
    ('q_00_05', 0.00, 0.05),
    ('q_05_20', 0.05, 0.20),
    ('q_20_40', 0.20, 0.40),
    ('q_40_60', 0.40, 0.60),
    ('q_60_80', 0.60, 0.80),
    ('q_80_90', 0.80, 0.90),
    ('q_90_100', 0.90, 1.000001),
)

DEFAULT_K_RULE: list[tuple[int, int]] = [(200, 10), (2000, 4), (10 ** 9, 1)]
DEFAULT_CALIPERS: tuple[float, float] = (0.03, 0.25)  # (q_ref, log_sd_ref)

CATEGORY_EXCESS_METRICS = (
    'delta_D',
    'delta_Bc',
    'delta_s2',
    'delta_KL_obs',
    'delta_I',
    'delta_H_within',
    'L_D_db',
    'L_N_db',
)


def _build_design_matrix(
    samples: pd.DataFrame,
    time_col: str,
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    *,
    time_scale: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build float64 OLS design matrix [1, time/time_scale, covariates...] returning (X, keep_mask)."""
    cols = [time_col] + [c for c in covariates if c != time_col]
    df = samples[cols].copy()
    df[time_col] = pd.to_numeric(df[time_col], errors='coerce') / float(time_scale)
    cat_set = set(categorical)
    keep = np.isfinite(df[time_col].to_numpy(dtype=np.float64))
    for c in covariates:
        if c == time_col:
            continue
        if c in cat_set:
            keep &= df[c].notna().to_numpy(dtype=bool) & (df[c].astype(str).str.strip() != '').to_numpy(dtype=bool)
        else:
            num = pd.to_numeric(df[c], errors='coerce')
            if num.notna().any():
                df[c] = num
                keep &= np.isfinite(num.to_numpy(dtype=np.float64))
            else:
                cat_set.add(c)
                keep &= df[c].notna().to_numpy(dtype=bool) & (df[c].astype(str).str.strip() != '').to_numpy(dtype=bool)

    sub = df.loc[keep].copy()
    parts = [np.ones((len(sub), 1), dtype=np.float64), sub[time_col].to_numpy(dtype=np.float64)[:, None]]
    for c in covariates:
        if c == time_col:
            continue
        if c in cat_set:
            dum = pd.get_dummies(sub[c].astype(str), prefix=c, drop_first=True, dtype=np.float64)
            if dum.shape[1] > 0:
                parts.append(dum.to_numpy(dtype=np.float64))
        else:
            vals = sub[c].to_numpy(dtype=np.float64)
            if float(np.std(vals)) > 0:
                parts.append(vals[:, None])
    X = np.hstack(parts)
    return X, keep


# --------------------------------------------------------------------------- G4: q-stratified departure profile
def q_stratified_profile(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    *,
    cgi_class: np.ndarray | None = None,
    q_bins: tuple[tuple[str, float, float], ...] = DEFAULT_Q_BINS,
    min_bin_cpg: int = 50,
    n_boot: int = 500,
    seed: int = 42,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute youthful-methylation (q) stratified band contrasts and G4 peak-at-intermediate contrasts."""
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    young_idx = np.asarray(young_idx, dtype=np.int64)
    old_idx = np.asarray(old_idx, dtype=np.int64)
    q_ref = np.asarray(beta[ref_idx], dtype=np.float64).mean(axis=0)
    n_probes = beta.shape[1]

    strata_masks: dict[str, np.ndarray] = {'All': np.ones(n_probes, dtype=bool)}
    if cgi_class is not None:
        cgi_arr = np.asarray(cgi_class, dtype=object)
        isl = cgi_arr == 'Island'
        if int(isl.sum()) >= min_bin_cpg and int((~isl).sum()) >= min_bin_cpg:
            strata_masks['Island'] = isl
            strata_masks['NonIsland'] = ~isl

    weights: dict[str, np.ndarray] = {}
    meta: dict[str, tuple[str, str, int, float]] = {}
    for sname, smask in strata_masks.items():
        for bname, lo, hi in q_bins:
            mask = smask & (q_ref >= lo) & (q_ref < hi)
            cnt = int(mask.sum())
            if cnt < min_bin_cpg:
                continue
            key = f'{sname}__{bname}'
            w = np.zeros(n_probes, dtype=np.float64)
            w[mask] = 1.0 / cnt
            weights[key] = w
            meta[key] = (sname, bname, cnt, float(q_ref[mask].mean()))

    if not weights:
        raise ValueError('No q-stratified bins met min_bin_cpg')

    rng = np.random.default_rng(seed)
    w_ref = _boot_weights(len(ref_idx), n_boot, rng)
    w_y = _boot_weights(len(young_idx), n_boot, rng)
    w_o = _boot_weights(len(old_idx), n_boot, rng)

    means, diag = accumulate_weighted_band_moments(
        beta, ref_idx, young_idx, old_idx, weights, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
    )
    if diag['max_quadratic_residual'] > 1e-10 or diag['max_kl_residual'] > 1e-10:
        raise ValueError(f'q-stratified decomposition residual exceeded tolerance: {diag}')

    derived = {k: _derived_contrast_series(m) for k, m in means.items()}
    out_metrics = ('delta_D', 'L_D_db', 'delta_Bc', 'delta_s2', 'L_N_db', 'delta_KL_obs', 'delta_I', 'delta_H_within')
    rows = []
    for key, (sname, bname, cnt, qmean) in meta.items():
        d = derived[key]
        for mname in out_metrics:
            est, se, lo, hi = _summarize_boot(d[mname])
            rows.append({
                'stratum': sname,
                'q_bin': bname,
                'n_cpg': cnt,
                'q_mean': qmean,
                'metric': mname,
                'n_ref': len(ref_idx),
                'n_young': len(young_idx),
                'n_old': len(old_idx),
                'n_boot': n_boot,
                'seed': seed,
                'estimate': est,
                'boot_se': se,
                'ci_low': lo,
                'ci_high': hi,
            })

    # Direct G4 paired-bootstrap contrasts on All probes: mid q [0.4, 0.6) vs low (<0.05) and high (>=0.9)
    summary_rows = []
    for cname, key_a, key_b, metric in (
        ('mid_vs_low_L_D_db', 'All__q_40_60', 'All__q_00_05', 'L_D_db'),
        ('mid_vs_high_L_D_db', 'All__q_40_60', 'All__q_90_100', 'L_D_db'),
        ('mid_vs_low_L_N_db', 'All__q_40_60', 'All__q_00_05', 'L_N_db'),
        ('mid_vs_high_L_N_db', 'All__q_40_60', 'All__q_90_100', 'L_N_db'),
        ('island_vs_nonisland_mid_delta_I', 'Island__q_40_60', 'NonIsland__q_40_60', 'delta_I'),
    ):
        if key_a in derived and key_b in derived:
            diff = derived[key_a][metric] - derived[key_b][metric]
            est, se, lo, hi = _summarize_boot(diff)
            summary_rows.append({
                'contrast': cname,
                'bin_a': key_a,
                'bin_b': key_b,
                'metric': metric,
                'n_boot': n_boot,
                'seed': seed,
                'estimate': est,
                'boot_se': se,
                'ci_low': lo,
                'ci_high': hi,
            })

    return pd.DataFrame(rows), pd.DataFrame(summary_rows), diag


# --------------------------------------------------------------------------- D1 / D2 / D4: direction & zero crossing
def _find_zero_crossing(q_vals: np.ndarray, slopes: np.ndarray) -> float:
    """Linear-interpolated positive-to-negative zero crossing of E[b(q)] along sorted q_vals."""
    order = np.argsort(q_vals)
    qv = q_vals[order]
    sv = slopes[order]
    fin = np.isfinite(qv) & np.isfinite(sv)
    qv, sv = qv[fin], sv[fin]
    if len(qv) < 2:
        return float('nan')
    # Prefer transitions from >=0 to <0 (the symmetric-drift direction: hyper at low q, hypo at high q)
    crossings = []
    for i in range(len(qv) - 1):
        s0, s1 = float(sv[i]), float(sv[i + 1])
        if s0 >= 0.0 and s1 < 0.0:
            frac = s0 / (s0 - s1)
            crossings.append(float(qv[i] + frac * (qv[i + 1] - qv[i])))
    if crossings:
        # If minor jitter near q~0 causes multiple crossings, take the last positive->negative crossing
        return crossings[-1]
    return float('nan')


def direction_profile(
    beta_eval: np.ndarray,
    samples_eval: pd.DataFrame,
    q_ref: np.ndarray,
    *,
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    cgi_class: np.ndarray | None = None,
    probe_type: np.ndarray | None = None,
    n_q_bins: int = 20,
    min_bin_cpg: int = 50,
    fdr_alpha: float = 0.05,
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute covariate-adjusted per-CpG age-slope direction profile, D2 zero crossing, D1 CGI split, and D4 ratio.

    Slopes are in beta per decade (time divided by 10). Donor bootstrap of bin means exploits exact linearity
    of OLS: mean_{j in bin} b_j(w) == WLS_slope(mean_{j in bin} beta_j, w).
    """
    q_ref = np.asarray(q_ref, dtype=np.float64)
    n_eval, n_probes = beta_eval.shape
    if q_ref.shape != (n_probes,):
        raise ValueError('q_ref length must match beta_eval columns')

    X, keep = _build_design_matrix(samples_eval, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) < max(6, X.shape[1] + 2):
        raise ValueError(f'Too few complete evaluation donors ({int(keep.sum())}) for direction_profile')
    B = np.asarray(beta_eval[keep], dtype=np.float64)
    n_obs = B.shape[0]

    # Exact vectorized OLS slopes + HC3 standard errors per CpG in chunks
    pinv_X = np.linalg.pinv(X)
    h_age = pinv_X[1]  # (n_obs,)
    P_res = np.eye(n_obs, dtype=np.float64) - X @ pinv_X
    H_diag = np.clip(np.einsum('ij,ji->i', X, pinv_X), 0.0, 1.0 - 1e-6)
    hc3_w2 = (h_age / (1.0 - H_diag)) ** 2  # (n_obs,)

    slopes = np.empty(n_probes, dtype=np.float64)
    se_hc3 = np.empty(n_probes, dtype=np.float64)
    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        Y_c = B[:, start:end]
        slopes[start:end] = h_age @ Y_c
        E_c = P_res @ Y_c
        var_c = hc3_w2 @ (E_c * E_c)
        se_hc3[start:end] = np.sqrt(np.maximum(var_c, 0.0))

    with np.errstate(divide='ignore', invalid='ignore'):
        z_stat = np.where(se_hc3 > 0, slopes / se_hc3, 0.0)
    pvals = 2.0 * stats.norm.sf(np.abs(z_stat))
    _, qvals, _, _ = multipletests(pvals, method='fdr_bh')
    sig = qvals < fdr_alpha

    # Build q bins across All, plus Island / NonIsland when CGI annotation is available
    edges = np.linspace(0.0, 1.0, n_q_bins + 1)
    edges[-1] = 1.000001
    strata_masks: dict[str, np.ndarray] = {'All': np.ones(n_probes, dtype=bool)}
    if cgi_class is not None:
        cgi_arr = np.asarray(cgi_class, dtype=object)
        isl = cgi_arr == 'Island'
        if int(isl.sum()) >= min_bin_cpg and int((~isl).sum()) >= min_bin_cpg:
            strata_masks['Island'] = isl
            strata_masks['NonIsland'] = ~isl

    # Collect bin-mean donor profiles (n_obs, n_total_bins) for exact donor bootstrap
    bin_records = []
    bin_means_list = []
    for sname, smask in strata_masks.items():
        for i in range(n_q_bins):
            lo, hi = float(edges[i]), float(edges[i + 1])
            mask = smask & (q_ref >= lo) & (q_ref < hi)
            cnt = int(mask.sum())
            if cnt < min_bin_cpg:
                continue
            q_mean = float(q_ref[mask].mean())
            bin_slopes = slopes[mask]
            bin_sig = sig[mask]
            # Fraction moving toward 0.5: positive slope if q < 0.5, negative slope if q >= 0.5
            toward_half = np.where(q_ref[mask] < 0.5, bin_slopes > 0, bin_slopes < 0)
            n_sig = int(bin_sig.sum())
            bin_records.append({
                'stratum': sname,
                'bin_index': i,
                'q_low': lo,
                'q_high': min(hi, 1.0),
                'q_mean': q_mean,
                'n_cpg': cnt,
                'n_sig': n_sig,
                'frac_sig': n_sig / float(cnt),
                'frac_toward_half_all': float(toward_half.mean()),
                'frac_toward_half_sig': float(toward_half[bin_sig].mean()) if n_sig > 0 else np.nan,
                'mean_abs_slope': float(np.abs(bin_slopes).mean()),
            })
            bin_means_list.append(B[:, mask].mean(axis=1))

    # Also add D1 region summaries as linear donor profiles for exact bootstrap CIs
    d1_keys = []
    if 'Island' in strata_masks and 'NonIsland' in strata_masks:
        m_isl_low = strata_masks['Island'] & (q_ref >= 0.10) & (q_ref < 0.30)
        m_non_low = strata_masks['NonIsland'] & (q_ref >= 0.10) & (q_ref < 0.30)
        m_non_mid = strata_masks['NonIsland'] & (q_ref >= 0.20) & (q_ref < 0.50)
        for key, mask in (
            ('D1_island_q10_30', m_isl_low),
            ('D1_nonisland_q10_30', m_non_low),
            ('D1_nonisland_q20_50', m_non_mid),
        ):
            if int(mask.sum()) >= min_bin_cpg:
                d1_keys.append((key, int(mask.sum())))
                bin_means_list.append(B[:, mask].mean(axis=1))

    if not bin_records:
        raise ValueError('No q bins met min_bin_cpg for direction_profile')

    Y_bins = np.column_stack(bin_means_list)  # (n_obs, n_bins + n_d1)
    # Row 0: point estimate; rows 1..n_boot: donor bootstrap via replicate_coefficients (pseudo=True for rare categories)
    counts = np.vstack([np.ones((1, n_obs), dtype=np.int64), bootstrap_counts(n_obs, n_boot, seed)]) if n_boot > 0 else np.ones((1, n_obs), dtype=np.int64)
    coefs = replicate_coefficients(X, Y_bins, counts, pseudo=True)  # (n_boot + 1, k, n_cols)
    age_slopes_boot = coefs[:, 1, :]  # (n_boot + 1, n_cols)

    n_bin_cols = len(bin_records)
    profile_rows = []
    all_q_means = []
    all_boot_cols = []
    for col_i, rec in enumerate(bin_records):
        s_vec = age_slopes_boot[:, col_i]
        est, se, lo, hi = _summarize_boot(s_vec)
        profile_rows.append({
            **rec,
            'mean_slope_per_decade': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
        })
        if rec['stratum'] == 'All':
            all_q_means.append(rec['q_mean'])
            all_boot_cols.append(col_i)

    # D2 zero crossing across All q bins
    summary_rows = []
    if len(all_q_means) >= 3:
        qv = np.asarray(all_q_means, dtype=np.float64)
        sub_boot = age_slopes_boot[:, all_boot_cols]  # (n_boot + 1, n_all_bins)
        q_cross = np.array([_find_zero_crossing(qv, sub_boot[b]) for b in range(sub_boot.shape[0])], dtype=np.float64)
        below_half = 0.5 - q_cross
        valid_frac = float(np.isfinite(q_cross[1:]).mean()) if n_boot > 0 else (1.0 if np.isfinite(q_cross[0]) else 0.0)
        if np.isfinite(q_cross[0]) and valid_frac >= 0.80:
            est_q, se_q, lo_q, hi_q = _summarize_boot(q_cross)
            est_bh, se_bh, lo_bh, hi_bh = _summarize_boot(below_half)
        else:
            est_q = float(q_cross[0]) if np.isfinite(q_cross[0]) else np.nan
            est_bh = float(below_half[0]) if np.isfinite(below_half[0]) else np.nan
            se_q = lo_q = hi_q = se_bh = lo_bh = hi_bh = np.nan
        summary_rows.append({
            'claim': 'D2',
            'metric': 'zero_crossing_q',
            'unit': 'beta',
            'n_cpg': n_probes,
            'n_obs': n_obs,
            'n_boot': n_boot,
            'estimate': est_q,
            'boot_se': se_q,
            'ci_low': lo_q,
            'ci_high': hi_q,
            'note': f'valid_boot_frac={valid_frac:.3f}; mean slope crossing from + to -',
        })
        summary_rows.append({
            'claim': 'D2',
            'metric': 'zero_crossing_below_half',
            'unit': 'beta',
            'n_cpg': n_probes,
            'n_obs': n_obs,
            'n_boot': n_boot,
            'estimate': est_bh,
            'boot_se': se_bh,
            'ci_low': lo_bh,
            'ci_high': hi_bh,
            'note': f'0.5 - q* (MESA benchmark 0.386); valid_boot_frac={valid_frac:.3f}',
        })

    # D1 summary statistics
    high_q = q_ref >= 0.50
    sig_high = sig & high_q
    frac_high_toward = float((slopes[sig_high] < 0).mean()) if int(sig_high.sum()) > 0 else float((slopes[high_q] < 0).mean())
    summary_rows.append({
        'claim': 'D1',
        'metric': 'frac_q_ge_05_hypomethylating',
        'unit': 'fraction',
        'n_cpg': int(sig_high.sum()) if int(sig_high.sum()) > 0 else int(high_q.sum()),
        'n_obs': n_obs,
        'n_boot': 0,
        'estimate': frac_high_toward,
        'boot_se': np.nan,
        'ci_low': np.nan,
        'ci_high': np.nan,
        'note': f'BH-sig CpGs={int(sig.sum())}/{n_probes} ({sig.mean():.1%}); evaluated on {"BH-sig" if int(sig_high.sum()) > 0 else "all"} q>=0.5 CpGs',
    })

    d1_col_map = {k: (n_bin_cols + idx, cnt) for idx, (k, cnt) in enumerate(d1_keys)}
    if 'D1_island_q10_30' in d1_col_map and 'D1_nonisland_q10_30' in d1_col_map:
        c_isl, n_isl = d1_col_map['D1_island_q10_30']
        c_non, n_non = d1_col_map['D1_nonisland_q10_30']
        diff_d1 = age_slopes_boot[:, c_isl] - age_slopes_boot[:, c_non]
        est, se, lo, hi = _summarize_boot(diff_d1)
        summary_rows.append({
            'claim': 'D1',
            'metric': 'island_minus_nonisland_slope_q10_30',
            'unit': 'beta / decade',
            'n_cpg': n_isl + n_non,
            'n_obs': n_obs,
            'n_boot': n_boot,
            'estimate': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
            'note': f'Island (n={n_isl}) minus NonIsland (n={n_non}) mean slope at 0.1<=q<0.3',
        })
    if 'D1_nonisland_q20_50' in d1_col_map:
        c_nm, n_nm = d1_col_map['D1_nonisland_q20_50']
        est, se, lo, hi = _summarize_boot(age_slopes_boot[:, c_nm])
        summary_rows.append({
            'claim': 'D1',
            'metric': 'nonisland_mean_slope_q20_50',
            'unit': 'beta / decade',
            'n_cpg': n_nm,
            'n_obs': n_obs,
            'n_boot': n_boot,
            'estimate': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
            'note': 'Negative slope at 0.2<=q<0.5 indicates non-island sites moving away from 0.5',
        })

    # D4: Type II vs Type I absolute-slope magnitude ratio within matched (cgi_class, q_bin) strata
    if probe_type is not None:
        pt = np.asarray(probe_type, dtype=object)
        is_i = pt == 'I'
        is_ii = pt == 'II'
        if int(is_i.sum()) >= 50 and int(is_ii.sum()) >= 50:
            cgi_arr = np.asarray(cgi_class, dtype=object) if cgi_class is not None else np.full(n_probes, 'All', dtype=object)
            ratios = []
            for cg_val in sorted(set(cgi_arr.tolist())):
                for _, lo_q, hi_q in DEFAULT_Q_BINS:
                    m_base = (cgi_arr == cg_val) & (q_ref >= lo_q) & (q_ref < hi_q)
                    m1 = m_base & is_i
                    m2 = m_base & is_ii
                    if int(m1.sum()) >= 30 and int(m2.sum()) >= 30:
                        a1 = float(np.abs(slopes[m1]).mean())
                        a2 = float(np.abs(slopes[m2]).mean())
                        if a1 > 0:
                            ratios.append(a2 / a1)
            if ratios:
                r_arr = np.asarray(ratios, dtype=np.float64)
                summary_rows.append({
                    'claim': 'D4',
                    'metric': 'typeII_over_typeI_abs_slope_ratio',
                    'unit': 'ratio',
                    'n_cpg': int((is_i | is_ii).sum()),
                    'n_obs': n_obs,
                    'n_boot': 0,
                    'estimate': float(np.median(r_arr)),
                    'boot_se': np.nan,
                    'ci_low': float(np.quantile(r_arr, 0.25)),
                    'ci_high': float(np.quantile(r_arr, 0.75)),
                    'note': f'median (IQR in ci_low/ci_high) across {len(ratios)} matched (cgi, q) strata',
                })

    return pd.DataFrame(profile_rows), pd.DataFrame(summary_rows)


# --------------------------------------------------------------------------- C1/C2/C3/C6/S1: matched category contrasts
def match_category_controls(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    categories: dict[str, dict],
    *,
    cgi_class: np.ndarray | None = None,
    probe_type: np.ndarray | None = None,
    k_rule: list[tuple[int, int]] = DEFAULT_K_RULE,
    calipers: tuple[float, float] = DEFAULT_CALIPERS,
    max_treated: int = 20_000,
    min_matched: int = 20,
    match_seed: int = 20261211,
    subsample_seed: int = 31,
) -> dict[str, Any]:
    """Age-blind 1:k nearest-neighbor control matching using exclusively held-out ``ref_idx`` donors.

    Returns ``q_ref``, ``weights`` (treated & control probe weight vectors per category), ``balance_rows``,
    ``active_cats``, and ``matched_pairs`` (exact per-treated matched control indices for downstream C4/C3b).
    """
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    n_probes = beta.shape[1]

    P_ref = np.asarray(beta[ref_idx], dtype=np.float64)
    q_ref = P_ref.mean(axis=0)
    sd_ref = P_ref.std(axis=0, ddof=1)
    log_sd_ref = np.log(sd_ref + 1e-4)
    feats = np.column_stack([q_ref, log_sd_ref])

    pt_s = np.asarray(probe_type, dtype=str) if probe_type is not None else np.full(n_probes, 'all', dtype=object)
    cgi_s = np.asarray(cgi_class, dtype=str) if cgi_class is not None else np.full(n_probes, 'all', dtype=object)
    strata = np.array([f'{a}|{b}' for a, b in zip(pt_s, cgi_s)], dtype=object)

    family_union: dict[str, np.ndarray] = {}
    for cname, spec in categories.items():
        fam = str(spec.get('family', cname))
        m = np.asarray(spec['mask'], dtype=bool)
        if m.shape != (n_probes,):
            raise ValueError(f'Category {cname!r} mask length mismatch')
        family_union[fam] = m.copy() if fam not in family_union else (family_union[fam] | m)

    sub_rng = np.random.default_rng(subsample_seed)
    match_rng = np.random.default_rng(match_seed)

    weights: dict[str, np.ndarray] = {}
    balance_rows: list[dict] = []
    active_cats: list[tuple[str, dict, int, int]] = []
    matched_pairs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for cname, spec in categories.items():
        fam = str(spec.get('family', cname))
        mask = np.asarray(spec['mask'], dtype=bool)
        treated_all = np.flatnonzero(mask)
        n_total = len(treated_all)
        if n_total < min_matched:
            balance_rows.append({
                'category': cname, 'family': fam, 'claim': spec.get('claim', ''),
                'n_total': n_total, 'n_subsampled': n_total, 'n_matched': 0, 'match_rate': 0.0,
                'k_target': 0, 'n_controls': 0, 'status': 'skipped_too_few',
                'smd_q_ref': np.nan, 'smd_log_sd_ref': np.nan, 'ks_q_ref': np.nan, 'ks_log_sd_ref': np.nan,
            })
            continue

        if n_total > max_treated:
            treated_ix = np.sort(sub_rng.choice(treated_all, size=max_treated, replace=False))
        else:
            treated_ix = treated_all

        excl = family_union[fam] if spec.get('exclude_family', True) else mask
        pool_ix = np.flatnonzero(~excl)
        if len(pool_ix) < min_matched:
            balance_rows.append({
                'category': cname, 'family': fam, 'claim': spec.get('claim', ''),
                'n_total': n_total, 'n_subsampled': len(treated_ix), 'n_matched': 0, 'match_rate': 0.0,
                'k_target': 0, 'n_controls': 0, 'status': 'skipped_empty_pool',
                'smd_q_ref': np.nan, 'smd_log_sd_ref': np.nan, 'ks_q_ref': np.nan, 'ks_log_sd_ref': np.nan,
            })
            continue

        k = matching_k(len(treated_ix), k_rule)
        matched = knn_match(
            feats[treated_ix], feats[pool_ix], strata[treated_ix], strata[pool_ix],
            k=k, calipers=np.asarray(calipers, dtype=np.float64), rng=match_rng,
        )
        has_ctrl = (matched >= 0).any(axis=1)
        n_matched = int(has_ctrl.sum())
        if n_matched < min_matched:
            balance_rows.append({
                'category': cname, 'family': fam, 'claim': spec.get('claim', ''),
                'n_total': n_total, 'n_subsampled': len(treated_ix), 'n_matched': n_matched,
                'match_rate': n_matched / float(len(treated_ix)), 'k_target': k, 'n_controls': 0,
                'status': 'skipped_insufficient_matches',
                'smd_q_ref': np.nan, 'smd_log_sd_ref': np.nan, 'ks_q_ref': np.nan, 'ks_log_sd_ref': np.nan,
            })
            continue

        kept_t = treated_ix[has_ctrl]
        kept_m = matched[has_ctrl]
        w_t = np.zeros(n_probes, dtype=np.float64)
        w_c = np.zeros(n_probes, dtype=np.float64)
        w_t[kept_t] = 1.0 / float(n_matched)

        ctrl_global_list = []
        ctrl_w_list = []
        for row in kept_m:
            valid = row[row >= 0]
            g_ix = pool_ix[valid]
            w_each = 1.0 / (float(n_matched) * float(len(g_ix)))
            w_c[g_ix] += w_each
            ctrl_global_list.append(g_ix)
            ctrl_w_list.append(np.full(len(g_ix), w_each, dtype=np.float64))

        ctrl_global = np.concatenate(ctrl_global_list)
        ctrl_w = np.concatenate(ctrl_w_list)
        bal = {row['feature']: row for row in balance_table(
            feats[kept_t], feats[ctrl_global], ['q_ref', 'log_sd_ref'], control_weights=ctrl_w
        )}
        balance_rows.append({
            'category': cname,
            'family': fam,
            'claim': spec.get('claim', ''),
            'n_total': n_total,
            'n_subsampled': len(treated_ix),
            'n_matched': n_matched,
            'match_rate': n_matched / float(len(treated_ix)),
            'k_target': k,
            'n_controls': len(ctrl_global),
            'status': 'matched',
            'smd_q_ref': bal['q_ref']['smd'],
            'smd_log_sd_ref': bal['log_sd_ref']['smd'],
            'ks_q_ref': bal['q_ref']['ks'],
            'ks_log_sd_ref': bal['log_sd_ref']['ks'],
        })
        weights[f'{cname}__treated'] = w_t
        weights[f'{cname}__control'] = w_c
        active_cats.append((cname, spec, n_matched, len(ctrl_global)))
        matched_pairs[cname] = (kept_t, kept_m, pool_ix)

    return dict(
        q_ref=q_ref,
        weights=weights,
        balance_rows=balance_rows,
        active_cats=active_cats,
        matched_pairs=matched_pairs,
    )


def matched_category_contrasts(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    categories: dict[str, dict],
    *,
    cgi_class: np.ndarray | None = None,
    probe_type: np.ndarray | None = None,
    k_rule: list[tuple[int, int]] = DEFAULT_K_RULE,
    calipers: tuple[float, float] = DEFAULT_CALIPERS,
    max_treated: int = 20_000,
    min_matched: int = 20,
    s1_pairs: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
    samples: pd.DataFrame | None = None,
    covariates: tuple[str, ...] | list[str] = (),
    categorical: tuple[str, ...] | list[str] = (),
    min_band_n: int = 2,
    min_band_df: float = 1.0,
    correct_dispersion_shrinkage: bool = True,
    refit_covariates_in_bootstrap: bool = True,
    inference_method: str = 'auto',
    record_bootstrap_comparison: bool = False,
    n_boot: int = 500,
    seed: int = 42,
    match_seed: int = 20261211,
    subsample_seed: int = 31,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
    precomputed_match: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Age-blind 1:k matched-control category contrasts and direct S1 component-crossover tests.

    ``categories`` maps category_name -> ``{'mask': bool ndarray, 'family': str, 'claim': str}``.
    Matching features (q_ref, log_sd_ref) are computed exclusively from held-out ``ref_idx`` donors.

    Supports ``inference_method`` in ``('jackknife', 'bootstrap', 'auto')``:
      - ``'jackknife'``: Stratified delete-one-donor jackknife (normal 95% CI), refitting covariates and
        per-band dispersion-shrinkage ``kappa_g`` on every deletion when ``samples`` and ``covariates`` are supplied.
      - ``'bootstrap'``: Stratified donor bootstrap (bias-centered 95% CI), refitting covariates when
        ``refit_covariates_in_bootstrap=True``.
      - ``'auto'``: Uses ``'jackknife'`` when ``min(n_ref, n_young, n_old) >= 3``, else ``'bootstrap'``.
    """
    if inference_method not in ('jackknife', 'bootstrap', 'auto'):
        raise ValueError(f"inference_method must be 'jackknife', 'bootstrap', or 'auto'; got {inference_method!r}")

    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    young_idx = np.asarray(young_idx, dtype=np.int64)
    old_idx = np.asarray(old_idx, dtype=np.int64)

    prep = _prepare_band_covariate_design(
        ref_idx, young_idx, old_idx, samples,
        covariates=covariates, categorical=categorical,
        min_band_n=min_band_n, min_band_df=min_band_df,
        correct_dispersion_shrinkage=correct_dispersion_shrinkage,
    )
    nr = len(prep['ref_clean'])
    ny = len(prep['young_clean'])
    no = len(prep['old_clean'])

    matched_obj = precomputed_match if precomputed_match is not None else match_category_controls(
        beta, prep['ref_clean'], categories,
        cgi_class=cgi_class, probe_type=probe_type,
        k_rule=k_rule, calipers=calipers,
        max_treated=max_treated, min_matched=min_matched,
        match_seed=match_seed, subsample_seed=subsample_seed,
    )
    weights = matched_obj['weights']
    balance_rows = matched_obj['balance_rows']
    active_cats = matched_obj['active_cats']

    if not active_cats:
        return pd.DataFrame(), pd.DataFrame(balance_rows), pd.DataFrame(), {
            'max_quadratic_residual': 0.0, 'max_kl_residual': 0.0, 'inference_method': inference_method,
        }

    method_used = inference_method
    if method_used == 'auto':
        method_used = 'jackknife' if min(nr, ny, no) >= 3 else 'bootstrap'
    if method_used == 'jackknife' and min(nr, ny, no) < 3:
        raise ValueError('Delete-one-donor jackknife requires >= 3 donors in reference, young, and old bands')

    col_names, W_mat = _weights_matrix_from_weights(beta.shape[1], weights)
    boot_comp_means: dict[str, dict[str, np.ndarray]] | None = None

    if method_used == 'jackknife':
        if prep['has_covariates']:
            means, diag = accumulate_weighted_band_moments_refit_jackknife(
                beta, prep['clean_idx'], nr, ny, no,
                prep['G'], prep['Z'], prep['z_star'],
                col_names, W_mat,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
                min_band_df=min_band_df,
                epsilon=epsilon,
                chunk_size=chunk_size,
            )
        else:
            means, diag = accumulate_weighted_band_moments_jackknife(
                beta, prep['ref_clean'], prep['young_clean'], prep['old_clean'],
                col_names, W_mat, epsilon=epsilon, chunk_size=chunk_size,
            )

        if record_bootstrap_comparison and n_boot > 0:
            rng_cmp = np.random.default_rng(seed)
            w_r_c = _boot_weights(nr, n_boot, rng_cmp)
            w_y_c = _boot_weights(ny, n_boot, rng_cmp)
            w_o_c = _boot_weights(no, n_boot, rng_cmp)
            beta_cmp, r_cmp, y_cmp, o_cmp, _ = covariate_standardize_band_betas(
                beta, ref_idx, young_idx, old_idx, samples,
                covariates=covariates, categorical=categorical,
                logit_eps=epsilon, chunk_size=chunk_size,
                min_band_n=min_band_n, min_band_df=min_band_df,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
            )
            boot_comp_means, _ = accumulate_weighted_band_moments(
                beta_cmp, r_cmp, y_cmp, o_cmp, weights, w_r_c, w_y_c, w_o_c,
                epsilon=epsilon, chunk_size=chunk_size,
            )
    else:
        rng = np.random.default_rng(seed)
        c_ref = _boot_counts(nr, n_boot, rng)
        c_y = _boot_counts(ny, n_boot, rng)
        c_o = _boot_counts(no, n_boot, rng)
        if prep['has_covariates'] and refit_covariates_in_bootstrap:
            means, diag = accumulate_weighted_band_moments_refit_covariates(
                beta, prep['clean_idx'], nr, ny, no,
                prep['G'], prep['Z'], prep['z_star'],
                col_names, W_mat, c_ref, c_y, c_o,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
                min_band_df=min_band_df,
                epsilon=epsilon,
                chunk_size=chunk_size,
            )
        else:
            beta_use, r_use, y_use, o_use, _ = covariate_standardize_band_betas(
                beta, ref_idx, young_idx, old_idx, samples,
                covariates=covariates, categorical=categorical,
                logit_eps=epsilon, chunk_size=chunk_size,
                min_band_n=min_band_n, min_band_df=min_band_df,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
            )
            w_ref = c_ref.astype(np.float64) / float(nr)
            w_y = c_y.astype(np.float64) / float(ny)
            w_o = c_o.astype(np.float64) / float(no)
            means, diag = accumulate_weighted_band_moments(
                beta_use, r_use, y_use, o_use, weights, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
            )

    if diag['max_quadratic_residual'] > 1e-10 or diag['max_kl_residual'] > 1e-10:
        raise ValueError(f'Matched category decomposition residual exceeded tolerance: {diag}')
    diag['inference_method'] = method_used
    diag['covariate_adjustment'] = prep['meta']

    def _summarize(arr: np.ndarray, *, bias_correct: bool = True, center: float | None = None) -> tuple[float, float, float, float]:
        if method_used == 'jackknife':
            return summarize_jackknife(arr, nr, ny, no, bias_correct=bias_correct, center=center)
        return _summarize_boot(arr)

    def _jbc_db_ratios(d_series: dict[str, np.ndarray]) -> dict[str, float]:
        dy = summarize_jackknife(d_series['D_young'], nr, ny, no, bias_correct=True)[0]
        do = summarize_jackknife(d_series['D_old'], nr, ny, no, bias_correct=True)[0]
        ny_v = summarize_jackknife(d_series['N_young'], nr, ny, no, bias_correct=True)[0]
        no_v = summarize_jackknife(d_series['N_old'], nr, ny, no, bias_correct=True)[0]
        l_d = float(10.0 * np.log10(do / dy)) if (np.isfinite(do) and np.isfinite(dy) and do > 0.0 and dy > 0.0) else float('nan')
        l_n = float(10.0 * np.log10(no_v / ny_v)) if (np.isfinite(no_v) and np.isfinite(ny_v) and no_v > 0.0 and ny_v > 0.0) else float('nan')
        return {'L_D_db': l_d, 'L_N_db': l_n}

    derived = {k: _derived_contrast_series(m) for k, m in means.items()}
    derived_boot = {k: _derived_contrast_series(m) for k, m in boot_comp_means.items()} if boot_comp_means is not None else None
    excess_series: dict[str, dict[str, np.ndarray]] = {}
    contrast_rows: list[dict] = []
    max_jbc_cat_res = 0.0

    for cname, spec, n_matched, n_ctrl in active_cats:
        dt = derived[f'{cname}__treated']
        dc = derived[f'{cname}__control']
        excess_series[cname] = {}
        db_t = _jbc_db_ratios(dt) if method_used == 'jackknife' else {}
        db_c = _jbc_db_ratios(dc) if method_used == 'jackknife' else {}
        cat_jbc_vals: dict[str, float] = {}
        for mname in CATEGORY_EXCESS_METRICS:
            ex = dt[mname] - dc[mname]
            excess_series[cname][mname] = ex
            plugin_val = float(ex[0])
            if method_used == 'jackknife' and mname in ('L_D_db', 'L_N_db'):
                t_val = db_t[mname]
                c_est = db_c[mname]
                ex_center = float(t_val - c_est) if (np.isfinite(t_val) and np.isfinite(c_est)) else float('nan')
                est, se, lo, hi = _summarize(ex, bias_correct=False, center=ex_center)
                t_est, _, t_lo, t_hi = _summarize(dt[mname], bias_correct=False, center=t_val)
            else:
                est, se, lo, hi = _summarize(ex, bias_correct=True)
                t_est, _, t_lo, t_hi = _summarize(dt[mname], bias_correct=True)
                c_est = _summarize(dc[mname], bias_correct=True)[0] if method_used == 'jackknife' else float(dc[mname][0])
            if method_used == 'jackknife':
                cat_jbc_vals[mname] = est
                if np.isfinite(est) and np.isfinite(t_est) and np.isfinite(c_est):
                    diff_r = abs(est - (t_est - c_est))
                    if diff_r > max_jbc_cat_res:
                        max_jbc_cat_res = diff_r
            row = {
                'category': cname,
                'family': str(spec.get('family', cname)),
                'claim': str(spec.get('claim', '')),
                'metric': mname,
                'n_matched': n_matched,
                'n_controls': n_ctrl,
                'n_ref': int(nr),
                'n_young': int(ny),
                'n_old': int(no),
                'n_boot': int(n_boot) if method_used == 'bootstrap' else 0,
                'n_jack': int(nr + ny + no) if method_used == 'jackknife' else 0,
                'seed': seed,
                'inference_method': method_used,
                'treated_estimate': t_est,
                'treated_ci_low': t_lo,
                'treated_ci_high': t_hi,
                'control_estimate': c_est,
                'excess_estimate': est,
                'estimate_plugin': plugin_val,
                'boot_se': se,
                'ci_low': lo,
                'ci_high': hi,
            }
            if derived_boot is not None:
                ex_b = derived_boot[f'{cname}__treated'][mname] - derived_boot[f'{cname}__control'][mname]
                _, b_se, b_lo, b_hi = _summarize_boot(ex_b)
                row['boot_se_bootstrap'] = b_se
                row['ci_low_bootstrap'] = b_lo
                row['ci_high_bootstrap'] = b_hi
            contrast_rows.append(row)
        if method_used == 'jackknife':
            add_r = abs(cat_jbc_vals['delta_D'] - (cat_jbc_vals['delta_Bc'] + cat_jbc_vals['delta_s2']))
            if add_r > max_jbc_cat_res:
                max_jbc_cat_res = add_r

    if method_used == 'jackknife' and max_jbc_cat_res > 1e-12:
        raise ValueError(f'Jackknife bias-corrected category identity residual exceeded 1e-12: {max_jbc_cat_res:.3e}')
    diag['max_jbc_category_residual'] = max_jbc_cat_res
    diag['jackknife_bias_corrected'] = bool(method_used == 'jackknife')

    # S1: direct component crossover contrasts between pairs (clock vs Polycomb/bivalent,
    # Polycomb/bivalent vs lineage identity, and clock vs lineage identity) on shared draws/deletions.
    s1_rows: list[dict] = []
    for cat_a, cat_b in s1_pairs:
        if cat_a not in excess_series or cat_b not in excess_series:
            continue
        diff_bc = excess_series[cat_a]['delta_Bc'] - excess_series[cat_b]['delta_Bc']
        diff_s2 = excess_series[cat_a]['delta_s2'] - excess_series[cat_b]['delta_s2']
        diff_d = excess_series[cat_a]['delta_D'] - excess_series[cat_b]['delta_D']
        bc_est, bc_se, bc_lo, bc_hi = _summarize(diff_bc, bias_correct=True)
        s2_est, s2_se, s2_lo, s2_hi = _summarize(diff_s2, bias_correct=True)
        d_est, d_se, d_lo, d_hi = _summarize(diff_d, bias_correct=True)
        if cat_a.startswith('CLK_') and (cat_b.startswith('PC_') or cat_b.startswith('BIV_')):
            pair_type = 'clock_vs_polycomb'
            crossover = bool(np.isfinite(bc_lo) and np.isfinite(s2_hi) and (bc_lo > 0.0) and (s2_hi < 0.0))
        elif (cat_a.startswith('PC_') or cat_a.startswith('BIV_')) and cat_b.startswith('ID_'):
            pair_type = 'polycomb_vs_identity'
            # Polycomb vs identity differs in dispersion (s2 > 0) while Bc is not resolved opposite
            crossover = bool(np.isfinite(s2_lo) and (s2_lo > 0.0))
        elif cat_a.startswith('CLK_') and cat_b.startswith('ID_'):
            pair_type = 'clock_vs_identity'
            crossover = bool(np.isfinite(bc_lo) and np.isfinite(s2_lo) and (bc_lo > 0.0) and (s2_lo > 0.0))
        else:
            pair_type = 'other'
            crossover = bool(np.isfinite(bc_lo) and np.isfinite(s2_hi) and (bc_lo > 0.0) and (s2_hi < 0.0))
        s1_rows.append({
            'category_a': cat_a,
            'category_b': cat_b,
            'pair_type': pair_type,
            'n_boot': int(n_boot) if method_used == 'bootstrap' else 0,
            'n_jack': int(nr + ny + no) if method_used == 'jackknife' else 0,
            'seed': seed,
            'inference_method': method_used,
            'diff_delta_Bc': bc_est,
            'diff_delta_Bc_plugin': float(diff_bc[0]),
            'diff_delta_Bc_se': bc_se,
            'diff_delta_Bc_ci_low': bc_lo,
            'diff_delta_Bc_ci_high': bc_hi,
            'diff_delta_s2': s2_est,
            'diff_delta_s2_plugin': float(diff_s2[0]),
            'diff_delta_s2_se': s2_se,
            'diff_delta_s2_ci_low': s2_lo,
            'diff_delta_s2_ci_high': s2_hi,
            'diff_delta_D': d_est,
            'diff_delta_D_plugin': float(diff_d[0]),
            'diff_delta_D_se': d_se,
            'diff_delta_D_ci_low': d_lo,
            'diff_delta_D_ci_high': d_hi,
            'crossover_resolved': crossover,
        })

    return pd.DataFrame(contrast_rows), pd.DataFrame(balance_rows), pd.DataFrame(s1_rows), diag


# --------------------------------------------------------------------------- C4: Polycomb low-q hypermethylation

def polycomb_lowq_hypermethylation(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    eval_idx: np.ndarray,
    samples_eval: pd.DataFrame,
    categories: dict[str, dict],
    *,
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    cgi_class: np.ndarray | None = None,
    probe_type: np.ndarray | None = None,
    q_max: float = 0.20,
    target_categories: tuple[str, ...] = ('PC_PRC2_ESC', 'BIV_ESC', 'PC_ReprPC_own', 'BIV_own'),
    young_idx: np.ndarray | None = None,
    old_idx: np.ndarray | None = None,
    min_matched: int = 20,
    n_boot: int = 500,
    seed: int = 42,
    precomputed_match: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Claim C4: Polycomb/bivalent signed-slope relative hypermethylation at low youthful methylation (q < q_max).

    Restricts each category's age-blind 1:k matched treated/control pairs strictly to treated CpGs with
    ``q_ref < q_max``, so every low-q Polycomb probe is contrasted against its own matched controls.
    Uses exact linear OLS donor-bootstrap for covariate-adjusted beta/decade slope excess.
    """
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    n_probes = beta.shape[1]

    matched_obj = precomputed_match if precomputed_match is not None else match_category_controls(
        beta, ref_idx, categories, cgi_class=cgi_class, probe_type=probe_type, min_matched=min_matched,
    )
    q_ref = matched_obj['q_ref']
    matched_pairs = matched_obj['matched_pairs']

    X, keep = _build_design_matrix(samples_eval, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) < max(6, X.shape[1] + 2):
        return pd.DataFrame()
    eval_kept = eval_idx[keep]
    n_obs = len(eval_kept)
    B_eval = np.asarray(beta[eval_kept], dtype=np.float64)

    has_bands = (
        young_idx is not None and old_idx is not None
        and len(young_idx) >= 2 and len(old_idx) >= 2
    )
    if has_bands:
        y_idx = np.asarray(young_idx, dtype=np.int64)
        o_idx = np.asarray(old_idx, dtype=np.int64)
        mu_y = np.asarray(beta[y_idx], dtype=np.float64).mean(axis=0)
        mu_o = np.asarray(beta[o_idx], dtype=np.float64).mean(axis=0)

    active_names: list[str] = []
    meta_rows: list[dict] = []
    prof_cols: list[np.ndarray] = []

    for cname in target_categories:
        if cname not in matched_pairs:
            continue
        kept_t, kept_m, pool_ix = matched_pairs[cname]
        low_mask = q_ref[kept_t] < float(q_max)
        n_low = int(low_mask.sum())
        if n_low < min_matched:
            continue
        lt = kept_t[low_mask]
        lm = kept_m[low_mask]
        w_t = np.zeros(n_probes, dtype=np.float64)
        w_c = np.zeros(n_probes, dtype=np.float64)
        w_t[lt] = 1.0 / float(n_low)
        n_ctrl = 0
        for row in lm:
            valid = row[row >= 0]
            g_ix = pool_ix[valid]
            w_each = 1.0 / (float(n_low) * float(len(g_ix)))
            w_c[g_ix] += w_each
            n_ctrl += len(g_ix)

        nz_t = np.flatnonzero(w_t > 0)
        nz_c = np.flatnonzero(w_c > 0)
        y_t = B_eval[:, nz_t] @ w_t[nz_t]
        y_c = B_eval[:, nz_c] @ w_c[nz_c]
        y_diff = y_t - y_c
        prof_cols.extend([y_t, y_c, y_diff])
        active_names.append(cname)
        band_shift = float(((mu_o[nz_t] - mu_y[nz_t]) @ w_t[nz_t]) - ((mu_o[nz_c] - mu_y[nz_c]) @ w_c[nz_c])) if has_bands else np.nan
        meta_rows.append({
            'category': cname,
            'claim': 'C4',
            'q_max': float(q_max),
            'n_matched_lowq': n_low,
            'n_controls_lowq': int(n_ctrl),
            'n_eval': n_obs,
            'q_mean_treated': float(q_ref[nz_t] @ w_t[nz_t]),
            'q_mean_control': float(q_ref[nz_c] @ w_c[nz_c]),
            'band_excess_shift': band_shift,
        })

    if not active_names:
        return pd.DataFrame()

    Y_all = np.column_stack(prof_cols)  # (n_obs, 3 * n_active)
    rng = np.random.default_rng(seed)
    W_boot = _boot_weights(n_obs, n_boot, rng)
    W_boot[0] = np.ones(n_obs, dtype=np.float64)
    W_boot[1:] = W_boot[1:] * float(n_obs)

    coefs = replicate_coefficients(X, Y_all, W_boot, pseudo=True)  # (B+1, k, 3*n_active)
    age_slopes = coefs[:, 1, :]  # beta / decade

    out_rows: list[dict] = []
    for i, info in enumerate(meta_rows):
        t_s = age_slopes[:, 3 * i]
        c_s = age_slopes[:, 3 * i + 1]
        d_s = age_slopes[:, 3 * i + 2]
        est, se, lo, hi = _summarize_boot(d_s)
        out_rows.append({
            **info,
            'n_boot': n_boot,
            'seed': seed,
            'treated_slope': float(t_s[0]),
            'control_slope': float(c_s[0]),
            'excess_slope': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
        })
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- I4: residual dispersion dB/decade

def residual_dispersion_trend(
    beta: np.ndarray,
    eval_idx: np.ndarray,
    samples_eval: pd.DataFrame,
    *,
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    matched_weights: dict[str, np.ndarray] | None = None,
    category_names: list[str] | tuple[str, ...] = (),
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> pd.DataFrame:
    """Claim I4: between-donor residual dispersion trend L_N = 10 log10(mean r_LOO^2) in dB/decade.

    Fits per-CpG OLS ``beta ~ age/10 + covariates`` on complete-case evaluation donors, forms
    leave-one-out squared residuals ``r_LOO^2 = (e_ij / (1 - h_i))^2``, aggregates per-donor
    mean residual power ``N_i(w) = sum_j w_j r_LOO^2`` for ``All`` CpGs and each matched
    ``(treated, control)`` category pair, and estimates the covariate-adjusted slope of
    ``10 log10(N_i)`` (and ``10 log10(N_treated / N_control)``) in dB/decade with donor bootstrap.

    Between-donor residual dispersion is NOT cell-to-cell variability.
    """
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    n_probes = beta.shape[1]

    X, keep = _build_design_matrix(samples_eval, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) < max(8, X.shape[1] + 2):
        return pd.DataFrame()
    eval_kept = eval_idx[keep]
    n_obs = len(eval_kept)

    # Projection and leverage (guard against exact-fit unit leverage)
    pinv_X = np.linalg.pinv(X)
    lev = np.sum(X * pinv_X.T, axis=1)
    if np.any(lev >= 1.0 - 1e-8):
        return pd.DataFrame()
    denom = (1.0 - lev) ** 2  # (n_obs,)

    # Assemble weight columns: col 0 = All (uniform), followed by treated/control pairs
    weight_names: list[str] = ['All']
    w_cols: list[np.ndarray] = [np.full(n_probes, 1.0 / float(n_probes), dtype=np.float64)]
    active_cats: list[tuple[str, int, int]] = []
    if matched_weights:
        for cname in category_names:
            tk = f'{cname}__treated'
            ck = f'{cname}__control'
            if tk in matched_weights and ck in matched_weights:
                wt = np.asarray(matched_weights[tk], dtype=np.float64)
                wc = np.asarray(matched_weights[ck], dtype=np.float64)
                if wt.sum() > 0 and wc.sum() > 0:
                    weight_names.extend([tk, ck])
                    w_cols.extend([wt / float(wt.sum()), wc / float(wc.sum())])
                    active_cats.append((cname, len(w_cols) - 2, len(w_cols) - 1))

    W_mat = np.column_stack(w_cols)  # (n_probes, n_w)
    N_power = np.zeros((n_obs, W_mat.shape[1]), dtype=np.float64)

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        Y = np.asarray(beta[eval_kept, start:end], dtype=np.float64)
        if not np.isfinite(Y).all():
            raise ValueError('residual_dispersion_trend requires finite methylation probabilities')
        coef = pinv_X @ Y
        resid = Y - X @ coef
        r2_loo = (resid * resid) / denom[:, None]
        N_power += r2_loo @ W_mat[start:end]

    if np.any(N_power <= 0) or not np.isfinite(N_power).all():
        return pd.DataFrame()
    L_db = 10.0 * np.log10(N_power)  # (n_obs, n_w) in dB

    # Append direct excess columns L_treated - L_control = 10 log10(N_treated / N_control)
    y_cols = [L_db[:, 0]]
    col_specs: list[dict[str, Any]] = [{
        'category': 'All',
        'metric': 'residual_dispersion_db_slope',
        'claim': 'I4',
        'n_eval': n_obs,
        'n_probes': n_probes,
    }]
    for cname, it, ic in active_cats:
        y_cols.extend([L_db[:, it], L_db[:, ic], L_db[:, it] - L_db[:, ic]])
        col_specs.append({
            'category': cname,
            'metric': 'identity_residual_dispersion_db_excess',
            'claim': 'I4',
            'n_eval': n_obs,
            'n_probes': int((W_mat[:, it] > 0).sum()),
        })

    Y_out = np.column_stack(y_cols)
    rng = np.random.default_rng(seed)
    W_boot = _boot_weights(n_obs, n_boot, rng)
    W_boot[0] = np.ones(n_obs, dtype=np.float64)
    W_boot[1:] = W_boot[1:] * float(n_obs)

    coefs = replicate_coefficients(X, Y_out, W_boot, pseudo=True)
    slopes = coefs[:, 1, :]  # dB / decade

    out_rows: list[dict[str, Any]] = []
    # Row 0: All CpGs
    est, se, lo, hi = _summarize_boot(slopes[:, 0])
    out_rows.append({
        **col_specs[0],
        'n_boot': n_boot,
        'seed': seed,
        'treated_slope_db': est,
        'control_slope_db': np.nan,
        'estimate': est,
        'boot_se': se,
        'ci_low': lo,
        'ci_high': hi,
    })
    for idx, spec in enumerate(col_specs[1:]):
        base = 1 + 3 * idx
        t_s = slopes[:, base]
        c_s = slopes[:, base + 1]
        d_s = slopes[:, base + 2]
        est, se, lo, hi = _summarize_boot(d_s)
        out_rows.append({
            **spec,
            'n_boot': n_boot,
            'seed': seed,
            'treated_slope_db': float(t_s[0]),
            'control_slope_db': float(c_s[0]),
            'estimate': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
        })
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- C1, C9, E5, I2/I3 summaries

def _infer_category_family(cat_name: str) -> str:
    """Fallback functional family label when ``family`` is absent from a category contrast table."""
    c = str(cat_name)
    if c.startswith('CLK_'):
        return 'clock'
    if c.startswith(('PC_', 'BIV_')):
        return 'polycomb'
    if c.startswith('REG_'):
        return 'regulatory_het' if 'Het' in c else 'regulatory_active'
    if c.startswith('ID_'):
        return 'identity'
    return c


C1_RULE_STATUS = 'amended after results were seen (post hoc)'


def summarize_c1_c9_claims(
    cat_df: pd.DataFrame,
    *,
    min_categories: int = 2,
    min_families: int = 2,
) -> dict[str, Any]:
    """Derive Claim C1 (omnibus functional divergence) and Claim C9 (total-departure masking) from category contrasts.

    - ``C1`` (multi-category / multi-family rule; **amended after results were seen (post hoc)** — ADR-0011,
      Guardrail #13):
      Tests whether functional genomic categories differ from age-blind matched controls on ``delta_Bc`` or
      ``delta_s2`` using BH-FDR ``q < 0.05`` across all evaluated ``category x {delta_Bc, delta_s2}`` tests AND
      95% bootstrap CI exclusion of zero. To prevent ``C1 = replicated`` from resting on a single BH-significant
      category or on correlated positive-control epigenetic clocks alone, ``replicated`` requires BOTH:
        1. at least ``min_categories`` (default ``2``) distinct BH-significant categories, AND
        2. at least ``min_families`` (default ``2``) distinct functional families (e.g. ``clock``, ``polycomb``,
           ``regulatory_active``, ``identity``) represented among those BH-significant categories.
      Otherwise returns ``uninformative`` (or ``not_estimable`` when zero tests are finite). Also returns
      ``verdict_legacy`` (the original ``>= 1`` BH-significant category rule) for transparent side-by-side
      reporting in the Replication Ledger.
    - ``C9``: Demonstrates whether a single total-departure excess ``delta_D`` misses resolved opposing or
      component-specific excesses (e.g., clock categories with resolved ``delta_Bc > 0`` whose ``delta_D`` is
      unresolved or offset by negative/flat ``delta_s2``, or lineage-identity categories with ``delta_s2 < 0``
      and non-negative/unresolved ``delta_Bc``).
    """
    if cat_df is None or cat_df.empty:
        return {'c1': None, 'c9': None}

    sub = cat_df[cat_df['metric'].isin(('delta_Bc', 'delta_s2'))].copy()
    if sub.empty:
        return {'c1': None, 'c9': None}

    if 'family' not in sub.columns:
        sub['family'] = sub['category'].map(_infer_category_family)
    else:
        sub['family'] = sub['family'].fillna('').astype(str)
        empty_fam = sub['family'].str.strip() == ''
        if empty_fam.any():
            sub.loc[empty_fam, 'family'] = sub.loc[empty_fam, 'category'].map(_infer_category_family)

    se = sub['boot_se'].to_numpy(dtype=np.float64)
    est = sub['excess_estimate'].to_numpy(dtype=np.float64)
    z = np.where((se > 0) & np.isfinite(se) & np.isfinite(est), est / se, np.nan)
    pvals = np.where(np.isfinite(z), 2.0 * stats.norm.sf(np.abs(z)), np.nan)
    qvals = np.full_like(pvals, np.nan)
    fin = np.isfinite(pvals)
    if fin.any():
        qvals[fin] = multipletests(pvals[fin], method='fdr_bh')[1]
    sub['p_norm'] = pvals
    sub['q_bh'] = qvals
    sub['ci_excludes_zero'] = (
        np.isfinite(sub['ci_low']) & np.isfinite(sub['ci_high'])
        & ((sub['ci_low'] > 0.0) | (sub['ci_high'] < 0.0))
    )
    sig_mask = (sub['q_bh'] < 0.05) & sub['ci_excludes_zero']
    n_cats = int(sub['category'].nunique())
    n_fams_tested = int(sub['family'].nunique())
    n_tests = int(fin.sum())
    n_sig_bh = int(sig_mask.sum())
    cats_sig = sorted(sub.loc[sig_mask, 'category'].unique().tolist())
    fams_sig = sorted(sub.loc[sig_mask, 'family'].unique().tolist())
    min_q = float(np.nanmin(qvals)) if fin.any() else float('nan')

    if n_tests == 0:
        verdict = 'not_estimable'
        verdict_legacy = 'not_estimable'
        rule_note = 'no finite component tests'
    else:
        verdict_legacy = 'replicated' if len(cats_sig) >= 1 else 'uninformative'
        if len(cats_sig) >= min_categories and len(fams_sig) >= min_families:
            verdict = 'replicated'
            rule_note = f'meets >= {min_categories} categories across >= {min_families} families'
        else:
            verdict = 'uninformative'
            if len(cats_sig) == 0:
                rule_note = '0 BH-significant categories'
            elif len(cats_sig) < min_categories:
                rule_note = f'single BH-significant category only (requires >= {min_categories} categories across >= {min_families} families)'
            else:
                rule_note = f'BH-significant categories confined to {len(fams_sig)} family (requires >= {min_families} families)'

    c1_out = {
        'n_categories': n_cats,
        'n_families_tested': n_fams_tested,
        'n_component_tests': n_tests,
        'n_bh_significant': n_sig_bh,
        'n_categories_bh_significant': len(cats_sig),
        'n_families_bh_significant': len(fams_sig),
        'significant_categories': cats_sig,
        'significant_families': fams_sig,
        'min_categories_required': int(min_categories),
        'min_families_required': int(min_families),
        'min_q_bh': min_q,
        'rule_status': C1_RULE_STATUS,
        'rule_note': rule_note,
        'verdict_legacy': verdict_legacy,
        'verdict': verdict,
    }

    # C9: inspect category-level (delta_D, delta_Bc, delta_s2) discordance
    piv: dict[str, dict[str, dict[str, float]]] = {}
    for r in cat_df[cat_df['metric'].isin(('delta_D', 'delta_Bc', 'delta_s2'))].itertuples(index=False):
        piv.setdefault(str(r.category), {})[str(r.metric)] = {
            'est': float(r.excess_estimate),
            'lo': float(r.ci_low),
            'hi': float(r.ci_high),
        }

    def _sig_pos(d: dict[str, float] | None) -> bool:
        return bool(d is not None and np.isfinite(d['lo']) and d['lo'] > 0.0)

    def _sig_neg(d: dict[str, float] | None) -> bool:
        return bool(d is not None and np.isfinite(d['hi']) and d['hi'] < 0.0)

    def _unres(d: dict[str, float] | None) -> bool:
        return bool(d is not None and np.isfinite(d['lo']) and np.isfinite(d['hi']) and d['lo'] <= 0.0 <= d['hi'])

    masked_examples: list[str] = []
    for cname, m in sorted(piv.items()):
        d_m, bc_m, s2_m = m.get('delta_D'), m.get('delta_Bc'), m.get('delta_s2')
        if d_m is None or bc_m is None or s2_m is None:
            continue
        # Pattern 1: Component(s) resolved in opposite signs OR resolved component masked by unresolved total delta_D
        opp_signs = (_sig_pos(bc_m) and _sig_neg(s2_m)) or (_sig_neg(bc_m) and _sig_pos(s2_m))
        masked_by_total = _unres(d_m) and (_sig_pos(bc_m) or _sig_neg(bc_m) or _sig_pos(s2_m) or _sig_neg(s2_m))
        # Pattern 2: Lineage identity lower delta_D driven strictly by negative delta_s2 while delta_Bc is not lower
        id_disp_only = cname.startswith('ID_') and _sig_neg(s2_m) and (not _sig_neg(bc_m))
        if opp_signs or masked_by_total or id_disp_only:
            masked_examples.append(cname)

    c9_out = {
        'n_categories_checked': len(piv),
        'n_masked_or_opposing': len(masked_examples),
        'examples': masked_examples,
        'verdict': 'replicated' if len(masked_examples) >= 1 else ('uninformative' if len(piv) > 0 else 'not_estimable'),
    }
    return {'c1': c1_out, 'c9': c9_out}


def evaluate_e5_divergence_entropy(
    cat_df: pd.DataFrame | None,
    q_prof_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Claim E5: test whether divergence rises (delta_KL_obs > 0) while within-donor entropy falls (delta_H_within < 0).

    Evaluates Part I's E5 regimes:
    1. Lineage-identity markers (``ID_lineage``, ``ID_monocyte_320``, ``ID_published_42``) when present in ``cat_df``.
    2. Interior youthful methylation bins (``q_20_40``, ``q_40_60``) in ``q_prof_df``.
    """
    rows: list[dict[str, Any]] = []
    if cat_df is not None and not cat_df.empty and 'treated_ci_low' in cat_df.columns:
        present_cats = set(cat_df['category'].astype(str))
        e5_cats = ('ID_lineage', 'ID_published_42', 'BIV_ESC') if 'ID_lineage' in present_cats else (
            'ID_monocyte_320', 'ID_published_42', 'BIV_ESC'
        )
        for cname in e5_cats:
            sub = cat_df[cat_df['category'] == cname]
            if sub.empty:
                continue
            r_kl = sub[sub['metric'] == 'delta_KL_obs']
            r_h = sub[sub['metric'] == 'delta_H_within']
            if r_kl.empty or r_h.empty:
                continue
            kl = r_kl.iloc[0]
            hh = r_h.iloc[0]
            kl_pos = bool(np.isfinite(kl['treated_ci_low']) and float(kl['treated_ci_low']) > 0.0)
            h_neg = bool(np.isfinite(hh['treated_ci_high']) and float(hh['treated_ci_high']) < 0.0)
            h_pos = bool(np.isfinite(hh['treated_ci_low']) and float(hh['treated_ci_low']) > 0.0)
            if kl_pos and h_neg:
                verdict = 'replicated'
            elif kl_pos and h_pos:
                verdict = 'contradicted'
            else:
                verdict = 'uninformative'
            rows.append({
                'claim': 'E5',
                'regime': cname,
                'delta_KL_obs': float(kl['treated_estimate']),
                'delta_KL_obs_ci_low': float(kl['treated_ci_low']),
                'delta_KL_obs_ci_high': float(kl['treated_ci_high']),
                'delta_H_within': float(hh['treated_estimate']),
                'delta_H_within_ci_low': float(hh['treated_ci_low']),
                'delta_H_within_ci_high': float(hh['treated_ci_high']),
                'verdict': verdict,
            })

    if q_prof_df is not None and not q_prof_df.empty and 'metric' in q_prof_df.columns:
        sub_q = q_prof_df[q_prof_df['stratum'] == 'All'] if 'stratum' in q_prof_df.columns else q_prof_df
        for bname in ('q_20_40', 'q_40_60'):
            bq = sub_q[sub_q['q_bin'] == bname]
            if bq.empty:
                continue
            r_kl = bq[bq['metric'] == 'delta_KL_obs']
            r_h = bq[bq['metric'] == 'delta_H_within']
            if r_kl.empty or r_h.empty:
                continue
            kl = r_kl.iloc[0]
            hh = r_h.iloc[0]
            kl_lo = float(kl['ci_low'])
            h_lo = float(hh['ci_low'])
            h_hi = float(hh['ci_high'])
            kl_pos = bool(np.isfinite(kl_lo) and kl_lo > 0.0)
            h_neg = bool(np.isfinite(h_hi) and h_hi < 0.0)
            h_pos = bool(np.isfinite(h_lo) and h_lo > 0.0)
            verdict = 'replicated' if (kl_pos and h_neg) else ('contradicted' if (kl_pos and h_pos) else 'uninformative')
            rows.append({
                'claim': 'E5',
                'regime': f'interior_{bname}',
                'delta_KL_obs': float(kl['estimate']),
                'delta_KL_obs_ci_low': kl_lo,
                'delta_KL_obs_ci_high': float(kl['ci_high']),
                'delta_H_within': float(hh['estimate']),
                'delta_H_within_ci_low': h_lo,
                'delta_H_within_ci_high': h_hi,
                'verdict': verdict,
            })
    return pd.DataFrame(rows)


def evaluate_identity_abs_slope_contrast(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    eval_idx: np.ndarray,
    samples_eval: pd.DataFrame,
    categories: dict[str, dict],
    *,
    time_col: str = 'time',
    covariates: list[str] | tuple[str, ...] = (),
    categorical: list[str] | tuple[str, ...] = (),
    cgi_class: np.ndarray | None = None,
    probe_type: np.ndarray | None = None,
    target_categories: tuple[str, ...] = ('ID_published_42', 'ID_monocyte_320', 'ID_lineage'),
    min_matched: int = 10,
    n_boot: int = 300,
    seed: int = 42,
    precomputed_match: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Claims I2 & I3: test whether lineage-identity markers resist or exceed matched controls in mean |age slope|.

    Computes covariate-adjusted per-CpG age slopes (beta/decade) on complete-case evaluation donors and
    compares mean |slope| of identity markers minus their age-blind 1:k matched non-identity controls
    with donor-bootstrap 95% CIs (Part I null claims I2: +0.0007 [-0.0015, +0.0036] on 42 published markers;
    I3: -0.00042 [-0.00079, +0.000004] on 320 monocyte markers).
    """
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    matched_obj = precomputed_match if precomputed_match is not None else match_category_controls(
        beta, ref_idx, categories, cgi_class=cgi_class, probe_type=probe_type, min_matched=min_matched,
    )
    matched_pairs = matched_obj['matched_pairs']

    X, keep = _build_design_matrix(samples_eval, time_col, covariates, categorical, time_scale=10.0)
    if int(keep.sum()) < max(10, X.shape[1] + 2):
        return pd.DataFrame()
    eval_kept = eval_idx[keep]
    n_obs = len(eval_kept)
    B_eval = np.asarray(beta[eval_kept], dtype=np.float64)

    active: list[tuple[str, str, np.ndarray, np.ndarray, int, int]] = []
    used_probes_set: set[int] = set()
    for cname in target_categories:
        if cname not in matched_pairs:
            continue
        kept_t, kept_m, pool_ix = matched_pairs[cname]
        if len(kept_t) < min_matched:
            continue
        n_t = len(kept_t)
        w_t = np.zeros(beta.shape[1], dtype=np.float64)
        w_c = np.zeros(beta.shape[1], dtype=np.float64)
        w_t[kept_t] = 1.0 / float(n_t)
        n_ctrl = 0
        for row in kept_m:
            valid = row[row >= 0]
            g_ix = pool_ix[valid]
            w_c[g_ix] += 1.0 / (float(n_t) * float(len(g_ix)))
            n_ctrl += len(g_ix)
        nz = np.union1d(np.flatnonzero(w_t > 0), np.flatnonzero(w_c > 0))
        used_probes_set.update(nz.tolist())
        claim_id = 'I2' if cname == 'ID_published_42' else ('I3' if cname == 'ID_monocyte_320' else 'I2_I3')
        active.append((cname, claim_id, w_t, w_c, n_t, n_ctrl))

    if not active:
        return pd.DataFrame()

    # Compute per-probe slopes only on the union of matched treated+control probes (fast even for 300 bootstraps)
    probe_sel = np.array(sorted(used_probes_set), dtype=np.int64)
    Y_sub = B_eval[:, probe_sel]  # (n_obs, P_sub)

    rng = np.random.default_rng(seed)
    W_boot = _boot_weights(n_obs, n_boot, rng)
    W_boot[0] = np.ones(n_obs, dtype=np.float64)
    W_boot[1:] = W_boot[1:] * float(n_obs)

    coefs = replicate_coefficients(X, Y_sub, W_boot, pseudo=True)  # (B+1, k, P_sub)
    abs_slopes = np.abs(coefs[:, 1, :])  # (B+1, P_sub)

    rows: list[dict[str, Any]] = []
    for cname, claim_id, w_t, w_c, n_t, n_ctrl in active:
        wt_s = w_t[probe_sel]
        wc_s = w_c[probe_sel]
        t_mean = abs_slopes @ wt_s
        c_mean = abs_slopes @ wc_s
        diff = t_mean - c_mean
        est, se, lo, hi = _summarize_boot(diff)
        rows.append({
            'claim': claim_id,
            'category': cname,
            'metric': 'mean_abs_slope_excess',
            'unit': 'beta/decade',
            'n_matched': int(n_t),
            'n_controls': int(n_ctrl),
            'n_eval': int(n_obs),
            'n_boot': int(n_boot),
            'seed': int(seed),
            'treated_mean_abs_slope': float(t_mean[0]),
            'control_mean_abs_slope': float(c_mean[0]),
            'excess_abs_slope': est,
            'boot_se': se,
            'ci_low': lo,
            'ci_high': hi,
            'excludes_zero': bool(np.isfinite(lo) and ((lo > 0.0) or (hi < 0.0))),
        })
    return pd.DataFrame(rows)
