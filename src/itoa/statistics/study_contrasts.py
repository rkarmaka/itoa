"""Phase 2 reusable statistical contrasts: framework band-contrast bootstrap, direct regional slope contrasts,
paired cross-population contrasts, and four-state replication classification.

Definitions only (no I/O); every numerical reduction uses float64 with explicit probability boundaries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve_triangular
from scipy.special import xlogy
from statsmodels.stats.multitest import multipletests

from ..analysis.paired_design import paired_contrast
from .balancing import covariate_standardizer, expit, logit
from .framework import LN2, _h
from .regression import regress

DEFAULT_REGIONAL_OUTCOMES = (
    'entropy',
    'forward_kl_regularized',
    'jsd',
    'mae',
    'distortion',
    'mean_mismatch',
    'across_cpg_error_variance',
)


def _check_unit_probs(arr: np.ndarray, context: str) -> None:
    """Enforce finite methylation probabilities inside [0, 1] (explicit probability boundaries)."""
    if not np.isfinite(arr).all():
        raise ValueError(f'{context} requires finite methylation probabilities')
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f'{context} requires methylation probabilities in [0, 1]')


def _boot_counts(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot + 1, n) int64 donor multiplicity matrix: row 0 is all ones (point estimate); rows 1..n_boot are draws."""
    counts = np.zeros((n_boot + 1, n), dtype=np.int64)
    counts[0] = 1
    if n_boot > 0:
        draws = rng.integers(0, n, size=(n_boot, n))
        for b in range(n_boot):
            counts[b + 1] = np.bincount(draws[b], minlength=n)
    return counts


def _boot_weights(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot + 1, n) float64 weight matrix: row 0 is uniform 1/n (point estimate); rows 1..n_boot are bootstrap."""
    return _boot_counts(n, n_boot, rng).astype(np.float64) / float(n)


def _accumulate_band_moments(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    groups: dict[str, np.ndarray],
    w_ref: np.ndarray,
    w_y: np.ndarray,
    w_o: np.ndarray,
    *,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Compute exact (n_boot + 1,) region means of quadratic and KL/MI decomposition quantities in chunks."""
    n_rep = w_ref.shape[0]
    n_ref, n_y, n_o = len(ref_idx), len(young_idx), len(old_idx)
    if min(n_ref, n_y, n_o) < 2:
        raise ValueError('Band contrast requires >= 2 donors in reference, young, and old groups')
    if not 0 < epsilon < 0.5:
        raise ValueError('epsilon must lie in (0, 0.5)')

    n_probes = beta.shape[1]
    reg_names = list(groups.keys())
    n_regions = len(reg_names)
    reg_sizes = np.array([len(groups[r]) for r in reg_names], dtype=np.float64)
    # Indicator matrix (n_probes, n_regions): one BLAS matmul per quantity instead of 140 fancy-index copies per chunk
    reg_indicator = np.zeros((n_probes, n_regions), dtype=np.float64)
    for col_i, r in enumerate(reg_names):
        ix = groups[r]
        if len(ix) == 0:
            raise ValueError(f'Empty compartment {r!r}')
        reg_indicator[ix, col_i] = 1.0

    keys = (
        'D_young', 'B_young', 'N_young', 'Bc_young', 's2_young',
        'D_old', 'B_old', 'N_old', 'Bc_old', 's2_old',
        'KL_obs_young', 'KL_mu_young', 'I_young', 'H_within_young', 'H_mu_young',
        'KL_obs_old', 'KL_mu_old', 'I_old', 'H_within_old', 'H_mu_old',
    )
    sums = {k: np.zeros((n_rep, n_regions), dtype=np.float64) for k in keys}
    max_quad_res = 0.0
    max_kl_res = 0.0

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        R_chunk = reg_indicator[start:end]
        P_r = np.asarray(beta[ref_idx, start:end], dtype=np.float64)
        P_y = np.asarray(beta[young_idx, start:end], dtype=np.float64)
        P_o = np.asarray(beta[old_idx, start:end], dtype=np.float64)
        _check_unit_probs(P_r, 'Band contrast (reference)')
        _check_unit_probs(P_y, 'Band contrast (young)')
        _check_unit_probs(P_o, 'Band contrast (old)')

        # Unclipped quadratic decomposition: D = B + N (exact to ~1e-15)
        q = w_ref @ P_r
        q2 = w_ref @ (P_r * P_r)
        s2_r = np.maximum(q2 - q * q, 0.0) * (n_ref / (n_ref - 1.0))

        my1 = w_y @ P_y
        my2 = w_y @ (P_y * P_y)
        Ny = np.maximum(my2 - my1 * my1, 0.0)
        By = (my1 - q) ** 2
        Dy = my2 - 2.0 * q * my1 + q * q
        s2_y = Ny * (n_y / (n_y - 1.0))
        Bcy = By - s2_y / n_y - s2_r / n_ref

        mo1 = w_o @ P_o
        mo2 = w_o @ (P_o * P_o)
        No = np.maximum(mo2 - mo1 * mo1, 0.0)
        Bo = (mo1 - q) ** 2
        Do = mo2 - 2.0 * q * mo1 + q * q
        s2_o = No * (n_o / (n_o - 1.0))
        Bco = Bo - s2_o / n_o - s2_r / n_ref

        # Consistently clipped KL / MI decomposition: E KL(p_s || q) = KL(mu || q) + I(M; S)
        P_rc = np.clip(P_r, epsilon, 1.0 - epsilon)
        P_yc = np.clip(P_y, epsilon, 1.0 - epsilon)
        P_oc = np.clip(P_o, epsilon, 1.0 - epsilon)
        qc = w_ref @ P_rc

        myc = w_y @ P_yc
        hyc = w_y @ _h(P_yc)
        H_mu_y = _h(np.clip(myc, epsilon, 1.0 - epsilon))
        I_y = H_mu_y - hyc
        bce_y = -(xlogy(myc, qc) + xlogy(1.0 - myc, 1.0 - qc)) / LN2
        KL_obs_y = bce_y - hyc
        KL_mu_y = bce_y - H_mu_y

        moc = w_o @ P_oc
        hoc = w_o @ _h(P_oc)
        H_mu_o = _h(np.clip(moc, epsilon, 1.0 - epsilon))
        I_o = H_mu_o - hoc
        bce_o = -(xlogy(moc, qc) + xlogy(1.0 - moc, 1.0 - qc)) / LN2
        KL_obs_o = bce_o - hoc
        KL_mu_o = bce_o - H_mu_o

        # Point-estimate (row 0) identity checks
        qr = max(float(np.max(np.abs(Dy[0] - (By[0] + Ny[0])))), float(np.max(np.abs(Do[0] - (Bo[0] + No[0])))))
        kr = max(
            float(np.max(np.abs(KL_obs_y[0] - (KL_mu_y[0] + I_y[0])))),
            float(np.max(np.abs(KL_obs_o[0] - (KL_mu_o[0] + I_o[0])))),
        )
        if qr > max_quad_res:
            max_quad_res = qr
        if kr > max_kl_res:
            max_kl_res = kr

        chunk_vals = {
            'D_young': Dy, 'B_young': By, 'N_young': Ny, 'Bc_young': Bcy, 's2_young': s2_y,
            'D_old': Do, 'B_old': Bo, 'N_old': No, 'Bc_old': Bco, 's2_old': s2_o,
            'KL_obs_young': KL_obs_y, 'KL_mu_young': KL_mu_y, 'I_young': I_y, 'H_within_young': hyc, 'H_mu_young': H_mu_y,
            'KL_obs_old': KL_obs_o, 'KL_mu_old': KL_mu_o, 'I_old': I_o, 'H_within_old': hoc, 'H_mu_old': H_mu_o,
        }
        for k, arr in chunk_vals.items():
            sums[k] += arr @ R_chunk

    means = {
        r: {k: sums[k][:, col_i] / reg_sizes[col_i] for k in keys}
        for col_i, r in enumerate(reg_names)
    }
    return means, {'max_quadratic_residual': max_quad_res, 'max_kl_residual': max_kl_res}


def accumulate_weighted_band_moments(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    weights: dict[str, np.ndarray],
    w_ref: np.ndarray,
    w_y: np.ndarray,
    w_o: np.ndarray,
    *,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Compute exact (n_boot + 1,) weighted means of quadratic and KL/MI band quantities in chunks.

    Each entry in ``weights`` is a non-negative length-``n_probes`` vector with positive sum; it is normalized
    internally to sum to 1.0 in float64. Chunks whose weight rows are identically zero are skipped.
    """
    n_rep = w_ref.shape[0]
    n_ref, n_y, n_o = len(ref_idx), len(young_idx), len(old_idx)
    if min(n_ref, n_y, n_o) < 2:
        raise ValueError('Weighted band contrast requires >= 2 donors in reference, young, and old groups')
    if not 0 < epsilon < 0.5:
        raise ValueError('epsilon must lie in (0, 0.5)')
    if not weights:
        raise ValueError('weights mapping must be non-empty')

    n_probes = beta.shape[1]
    col_names = list(weights.keys())
    n_cols = len(col_names)
    W = np.zeros((n_probes, n_cols), dtype=np.float64)
    for col_i, name in enumerate(col_names):
        vec = np.asarray(weights[name], dtype=np.float64)
        if vec.shape != (n_probes,) or np.any(vec < 0) or not np.isfinite(vec).all():
            raise ValueError(f'Invalid probe weight vector for {name!r}')
        tot = float(vec.sum())
        if tot <= 0:
            raise ValueError(f'Probe weight vector for {name!r} has zero total weight')
        W[:, col_i] = vec / tot

    keys = (
        'D_young', 'B_young', 'N_young', 'Bc_young', 's2_young',
        'D_old', 'B_old', 'N_old', 'Bc_old', 's2_old',
        'KL_obs_young', 'KL_mu_young', 'I_young', 'H_within_young', 'H_mu_young',
        'KL_obs_old', 'KL_mu_old', 'I_old', 'H_within_old', 'H_mu_old',
    )
    sums = {k: np.zeros((n_rep, n_cols), dtype=np.float64) for k in keys}
    max_quad_res = 0.0
    max_kl_res = 0.0

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        W_chunk = W[start:end]
        if not np.any(W_chunk):
            continue
        P_r = np.asarray(beta[ref_idx, start:end], dtype=np.float64)
        P_y = np.asarray(beta[young_idx, start:end], dtype=np.float64)
        P_o = np.asarray(beta[old_idx, start:end], dtype=np.float64)
        _check_unit_probs(P_r, 'Weighted band contrast (reference)')
        _check_unit_probs(P_y, 'Weighted band contrast (young)')
        _check_unit_probs(P_o, 'Weighted band contrast (old)')

        q = w_ref @ P_r
        q2 = w_ref @ (P_r * P_r)
        s2_r = np.maximum(q2 - q * q, 0.0) * (n_ref / (n_ref - 1.0))

        my1 = w_y @ P_y
        my2 = w_y @ (P_y * P_y)
        Ny = np.maximum(my2 - my1 * my1, 0.0)
        By = (my1 - q) ** 2
        Dy = my2 - 2.0 * q * my1 + q * q
        s2_y = Ny * (n_y / (n_y - 1.0))
        Bcy = By - s2_y / n_y - s2_r / n_ref

        mo1 = w_o @ P_o
        mo2 = w_o @ (P_o * P_o)
        No = np.maximum(mo2 - mo1 * mo1, 0.0)
        Bo = (mo1 - q) ** 2
        Do = mo2 - 2.0 * q * mo1 + q * q
        s2_o = No * (n_o / (n_o - 1.0))
        Bco = Bo - s2_o / n_o - s2_r / n_ref

        P_rc = np.clip(P_r, epsilon, 1.0 - epsilon)
        P_yc = np.clip(P_y, epsilon, 1.0 - epsilon)
        P_oc = np.clip(P_o, epsilon, 1.0 - epsilon)
        qc = w_ref @ P_rc

        myc = w_y @ P_yc
        hyc = w_y @ _h(P_yc)
        H_mu_y = _h(np.clip(myc, epsilon, 1.0 - epsilon))
        I_y = H_mu_y - hyc
        bce_y = -(xlogy(myc, qc) + xlogy(1.0 - myc, 1.0 - qc)) / LN2
        KL_obs_y = bce_y - hyc
        KL_mu_y = bce_y - H_mu_y

        moc = w_o @ P_oc
        hoc = w_o @ _h(P_oc)
        H_mu_o = _h(np.clip(moc, epsilon, 1.0 - epsilon))
        I_o = H_mu_o - hoc
        bce_o = -(xlogy(moc, qc) + xlogy(1.0 - moc, 1.0 - qc)) / LN2
        KL_obs_o = bce_o - hoc
        KL_mu_o = bce_o - H_mu_o

        qr = max(float(np.max(np.abs(Dy[0] - (By[0] + Ny[0])))), float(np.max(np.abs(Do[0] - (Bo[0] + No[0])))))
        kr = max(
            float(np.max(np.abs(KL_obs_y[0] - (KL_mu_y[0] + I_y[0])))),
            float(np.max(np.abs(KL_obs_o[0] - (KL_mu_o[0] + I_o[0])))),
        )
        if qr > max_quad_res:
            max_quad_res = qr
        if kr > max_kl_res:
            max_kl_res = kr

        chunk_vals = {
            'D_young': Dy, 'B_young': By, 'N_young': Ny, 'Bc_young': Bcy, 's2_young': s2_y,
            'D_old': Do, 'B_old': Bo, 'N_old': No, 'Bc_old': Bco, 's2_old': s2_o,
            'KL_obs_young': KL_obs_y, 'KL_mu_young': KL_mu_y, 'I_young': I_y, 'H_within_young': hyc, 'H_mu_young': H_mu_y,
            'KL_obs_old': KL_obs_o, 'KL_mu_old': KL_mu_o, 'I_old': I_o, 'H_within_old': hoc, 'H_mu_old': H_mu_o,
        }
        for k, arr in chunk_vals.items():
            sums[k] += arr @ W_chunk

    means = {
        name: {k: sums[k][:, col_i] for k in keys}
        for col_i, name in enumerate(col_names)
    }
    return means, {'max_quadratic_residual': max_quad_res, 'max_kl_residual': max_kl_res}


def _derived_contrast_series(m: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Derive contrast estimands from (B+1,) young/old region means."""
    dD = m['D_old'] - m['D_young']
    dB = m['B_old'] - m['B_young']
    dN = m['N_old'] - m['N_young']
    dBc = m['Bc_old'] - m['Bc_young']
    ds2 = m['s2_old'] - m['s2_young']
    dKL_obs = m['KL_obs_old'] - m['KL_obs_young']
    dKL_mu = m['KL_mu_old'] - m['KL_mu_young']
    dI = m['I_old'] - m['I_young']
    dH_within = m['H_within_old'] - m['H_within_young']
    with np.errstate(divide='ignore', invalid='ignore'):
        L_D_db = np.where((m['D_old'] > 0) & (m['D_young'] > 0), 10.0 * np.log10(m['D_old'] / m['D_young']), np.nan)
        L_N_db = np.where((m['N_old'] > 0) & (m['N_young'] > 0), 10.0 * np.log10(m['N_old'] / m['N_young']), np.nan)
        # Claim F8: shares use bias-corrected drift B_c and unbiased s^2.
        # Exact identity: (Bc_old + s2_old) - (Bc_young + s2_young) == D_old - D_young == dD
        # because the shared reference correction s2_ref / n_ref cancels identically in the difference.
        disp_share_delta = np.where(dD > 0, ds2 / dD, np.nan)
        drift_share_delta = np.where(dD > 0, dBc / dD, np.nan)
        tot_y = m['Bc_young'] + m['s2_young']
        tot_o = m['Bc_old'] + m['s2_old']
        sys_share_young = np.where(tot_y > 0, m['Bc_young'] / tot_y, np.nan)
        sys_share_old = np.where(tot_o > 0, m['Bc_old'] / tot_o, np.nan)
        delta_sys_share = sys_share_old - sys_share_young
    return {
        'D_young': m['D_young'],
        'D_old': m['D_old'],
        'delta_D': dD,
        'L_D_db': L_D_db,
        'B_young': m['B_young'],
        'B_old': m['B_old'],
        'delta_B': dB,
        'Bc_young': m['Bc_young'],
        'Bc_old': m['Bc_old'],
        'delta_Bc': dBc,
        'N_young': m['N_young'],
        'N_old': m['N_old'],
        'delta_N': dN,
        'L_N_db': L_N_db,
        's2_young': m['s2_young'],
        's2_old': m['s2_old'],
        'delta_s2': ds2,
        'dispersion_share_delta': disp_share_delta,
        'drift_share_delta': drift_share_delta,
        'systematic_share_young': sys_share_young,
        'systematic_share_old': sys_share_old,
        'delta_systematic_share': delta_sys_share,
        'KL_obs_young': m['KL_obs_young'],
        'KL_obs_old': m['KL_obs_old'],
        'delta_KL_obs': dKL_obs,
        'KL_mu_young': m['KL_mu_young'],
        'KL_mu_old': m['KL_mu_old'],
        'delta_KL_mu': dKL_mu,
        'I_young': m['I_young'],
        'I_old': m['I_old'],
        'delta_I': dI,
        'H_within_young': m['H_within_young'],
        'H_within_old': m['H_within_old'],
        'delta_H_within': dH_within,
    }


def summarize_boot_centered(arr: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(point, boot_se, ci_low, ci_high)`` with small-n plug-in bias centering.

    In multinomial donor resampling, quadratic and convex information statistics incur an exact
    O(1/n) bootstrap-world plug-in shift (``E*[s^2*] = ((n-1)/n) s^2``,
    ``E*[B_c*] = B_c + s^2/n + s_ref^2/n_ref``, and upward Jensen shift on ``KL(mu* || q*)``)
    that can displace raw percentile quantiles off the unbiased point estimate. Centering the
    bootstrap error distribution ``draws - center`` around ``point`` removes this O(1/n) shift
    while preserving asymmetry and width, converging identically to percentile intervals as n grows.
    """
    point = float(arr[0])
    if not np.isfinite(point) or len(arr) <= 1:
        return point, float('nan'), float('nan'), float('nan')
    draws = arr[1:]
    fin = draws[np.isfinite(draws)]
    if fin.size < 2:
        return point, float('nan'), float('nan'), float('nan')
    se = float(np.std(fin, ddof=1))
    q_lo, q_hi = np.quantile(fin, [0.025, 0.975])
    mu = float(np.mean(fin))
    # Guard heavy-tailed ratio distributions where extreme denominator draws pull mean outside [q_lo, q_hi]
    center = mu if (q_lo <= mu <= q_hi) else float(np.median(fin))
    return point, se, float(point + (q_lo - center)), float(point + (q_hi - center))


_summarize_boot = summarize_boot_centered
_Z_975 = float(stats.norm.ppf(0.975))

_BAND_RATIO_AND_DB_METRICS: frozenset[str] = frozenset({
    'L_D_db',
    'L_N_db',
    'dispersion_share_delta',
    'drift_share_delta',
    'systematic_share_young',
    'systematic_share_old',
    'delta_systematic_share',
})


def _ratios_and_db_from_components(comp: dict[str, float]) -> dict[str, float]:
    """Compute non-additive band shares and dB ratios directly from scalar additive components."""
    dy = float(comp['D_young'])
    do = float(comp['D_old'])
    dd = float(comp['delta_D'])
    ny = float(comp['N_young'])
    no = float(comp['N_old'])
    bcy = float(comp['Bc_young'])
    bco = float(comp['Bc_old'])
    dbc = float(comp['delta_Bc'])
    s2y = float(comp['s2_young'])
    s2o = float(comp['s2_old'])
    ds2 = float(comp['delta_s2'])

    l_d_db = float(10.0 * np.log10(do / dy)) if (np.isfinite(do) and np.isfinite(dy) and do > 0.0 and dy > 0.0) else float('nan')
    l_n_db = float(10.0 * np.log10(no / ny)) if (np.isfinite(no) and np.isfinite(ny) and no > 0.0 and ny > 0.0) else float('nan')
    tot_d = dbc + ds2
    denom_d = tot_d if (np.isfinite(tot_d) and tot_d > 0.0 and np.isfinite(dd) and dd > 0.0) else dd
    disp_share = float(ds2 / denom_d) if (np.isfinite(denom_d) and np.isfinite(ds2) and denom_d > 0.0) else float('nan')
    drift_share = float(dbc / denom_d) if (np.isfinite(denom_d) and np.isfinite(dbc) and denom_d > 0.0) else float('nan')
    tot_y = bcy + s2y
    tot_o = bco + s2o
    sys_y = float(bcy / tot_y) if (np.isfinite(tot_y) and np.isfinite(bcy) and tot_y > 0.0) else float('nan')
    sys_o = float(bco / tot_o) if (np.isfinite(tot_o) and np.isfinite(bco) and tot_o > 0.0) else float('nan')
    delta_sys = float(sys_o - sys_y) if (np.isfinite(sys_o) and np.isfinite(sys_y)) else float('nan')
    return {
        'L_D_db': l_d_db,
        'L_N_db': l_n_db,
        'dispersion_share_delta': disp_share,
        'drift_share_delta': drift_share,
        'systematic_share_young': sys_y,
        'systematic_share_old': sys_o,
        'delta_systematic_share': delta_sys,
    }


def summarize_jackknife(
    arr: np.ndarray,
    n_ref: int,
    n_young: int,
    n_old: int,
    *,
    alpha: float = 0.05,
    bias_correct: bool = True,
    center: float | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(point, jack_se, ci_low, ci_high)`` for a 3-stratum delete-one-donor jackknife (normal CI).

    ``arr`` has length ``1 + n_ref + n_young + n_old``:
      - ``arr[0]`` is the full-sample plug-in estimate ``psi_hat``.
      - ``arr[1 : 1 + n_ref]`` are leave-one-donor-out estimates deleting each reference donor.
      - ``arr[1 + n_ref : 1 + n_ref + n_young]`` delete each young donor.
      - ``arr[1 + n_ref + n_young : 1 + n_ref + n_young + n_old]`` delete each old donor.

    Because the reference, young, and old bands are disjoint independent donor strata:
      - The stratified jackknife bias-corrected estimate (when ``bias_correct=True`` and ``center is None``) is
        ``psi_jbc = psi_hat - sum_{g in {ref, young, old}} (m_g - 1) * (mean_g(psi_{-k}) - psi_hat)``,
        which removes O(1/n) plug-in bias (e.g. Miller-Madow -1/n bias on ``delta_I`` and finite-sample
        covariate estimation/leverage bias) while preserving every exact linear identity across components.
      - The stratified Efron-Stein jackknife variance is
        ``V_jack = sum_{g in {ref, young, old}} ((m_g - 1) / m_g) * sum_{k=1}^{m_g} (psi_{-k} - mean_g)^2``
        (identical for plug-in and pseudovalue/JBC estimators), with normal 95% CI centered on ``point``.
      - For non-additive ratios and dB statistics, pass ``bias_correct=False`` and ``center=<value computed
        from JBC additive components>`` so the CI is centered on the component-corrected ratio.
    """
    plugin = float(arr[0])
    expected = 1 + int(n_ref) + int(n_young) + int(n_old)
    if len(arr) != expected:
        pt = float(center) if center is not None else plugin
        return pt, float('nan'), float('nan'), float('nan')
    if center is None and not np.isfinite(plugin):
        return plugin, float('nan'), float('nan'), float('nan')

    slices = (
        arr[1:1 + n_ref],
        arr[1 + n_ref:1 + n_ref + n_young],
        arr[1 + n_ref + n_young:expected],
    )
    var_tot = 0.0
    bias_tot = 0.0
    for sl in slices:
        fin = sl[np.isfinite(sl)]
        m = fin.size
        if m < 2:
            pt = float(center) if center is not None else plugin
            return pt, float('nan'), float('nan'), float('nan')
        mean_g = float(np.mean(fin))
        if bias_correct and center is None:
            bias_tot += (m - 1.0) * (mean_g - plugin)
        diff = fin - mean_g
        var_tot += ((m - 1.0) / float(m)) * float(np.dot(diff, diff))

    se = float(np.sqrt(max(var_tot, 0.0)))
    if center is not None:
        point = float(center)
    elif bias_correct:
        point = float(plugin - bias_tot)
    else:
        point = plugin
    if not np.isfinite(point):
        return point, se, float('nan'), float('nan')
    z = _Z_975 if alpha == 0.05 else float(stats.norm.ppf(1.0 - alpha / 2.0))
    return point, se, float(point - z * se), float(point + z * se)


def _weights_matrix_from_groups(n_probes: int, groups: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Build normalized (n_probes, n_regions) weight matrix for disjoint or overlapping compartment index maps."""
    reg_names = list(groups.keys())
    if not reg_names:
        raise ValueError('groups mapping must be non-empty')
    W = np.zeros((n_probes, len(reg_names)), dtype=np.float64)
    for col_i, r in enumerate(reg_names):
        ix = np.asarray(groups[r], dtype=np.int64)
        if len(ix) == 0:
            raise ValueError(f'Empty compartment {r!r}')
        W[ix, col_i] = 1.0 / float(len(ix))
    return reg_names, W


def _weights_matrix_from_weights(n_probes: int, weights: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Validate and normalize non-negative probe weight vectors into a (n_probes, n_cols) float64 matrix."""
    if not weights:
        raise ValueError('weights mapping must be non-empty')
    col_names = list(weights.keys())
    W = np.zeros((n_probes, len(col_names)), dtype=np.float64)
    for col_i, name in enumerate(col_names):
        vec = np.asarray(weights[name], dtype=np.float64)
        if vec.shape != (n_probes,) or np.any(vec < 0) or not np.isfinite(vec).all():
            raise ValueError(f'Invalid probe weight vector for {name!r}')
        tot = float(vec.sum())
        if tot <= 0.0:
            raise ValueError(f'Probe weight vector for {name!r} has zero total weight')
        W[:, col_i] = vec / tot
    return col_names, W


def _band_leverage_and_kappa(
    G: np.ndarray,
    Z: np.ndarray,
    nr: int,
    ny: int,
    no: int,
    *,
    weights: np.ndarray | None = None,
    correct_dispersion_shrinkage: bool = True,
) -> dict[str, object]:
    """Compute within-band covariate leverage sums, residual df, and dispersion-shrinkage rescaling factors.

    For band ``g`` with ``n_g`` observations and within-band covariate hat-matrix diagonal ``h_{Z,i}`` (after
    partialling out group indicators ``G``), removing ``Z`` shrinks expected within-band residual variance by
    ``sum_{i in g} h_{Z,i} / (n_g - 1)``. Rescaling each donor's logit residual by
    ``kappa_g = sqrt((n_g - 1) / (n_g - 1 - sum_{i in g} h_{Z,i}))`` yields exact unbiased logit dispersion
    ``RSS_g / (n_g - 1 - sum_{i in g} h_{Z,i})`` while preserving band means.
    """
    n_bands_vec = np.array([float(nr), float(ny), float(no)], dtype=np.float64)
    if weights is not None:
        sqrt_w = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]
        G_w = G * sqrt_w
        Z_w = Z * sqrt_w
    else:
        G_w = G
        Z_w = Z

    # Columns of G_w are mutually orthogonal with squared norms (nr, ny, no)
    Z_perp = Z_w - G_w @ ((G_w.T @ Z_w) / n_bands_vec[:, None])
    q_z, _ = np.linalg.qr(Z_perp, mode='reduced')
    h_z = np.sum(q_z * q_z, axis=1)

    band_specs = (
        ('ref', G[:, 0] > 0.5, nr),
        ('young', G[:, 1] > 0.5, ny),
        ('old', G[:, 2] > 0.5, no),
    )
    h_sum: dict[str, float] = {}
    shrink: dict[str, float] = {}
    res_df: dict[str, float] = {}
    kappa: dict[str, float] = {}
    kappa_row = np.ones(G.shape[0], dtype=np.float64)
    for name, mask, ng in band_specs:
        hs = float(h_z[mask].sum())
        df_g = float(ng - 1) - hs
        h_sum[name] = round(hs, 6)
        shrink[name] = round(hs / max(ng - 1, 1), 6)
        res_df[name] = round(df_g, 6)
        if correct_dispersion_shrinkage:
            kg = float(np.sqrt(float(ng - 1) / df_g)) if df_g > 0.0 else float('nan')
        else:
            kg = 1.0
        kappa[name] = round(kg, 6) if np.isfinite(kg) else float('nan')
        kappa_row[mask] = kg

    return {
        'h_z': h_z,
        'h_z_sum': h_sum,
        'null_shrinkage_frac': shrink,
        'band_residual_df': res_df,
        'residual_scale_kappa': kappa,
        'kappa_per_row': kappa_row,
    }


def _select_covariate_columns(
    G: np.ndarray,
    candidates: list[tuple[str, str, np.ndarray]],
    n_bands: tuple[int, int, int],
    *,
    weights: np.ndarray | None = None,
    min_band_df: float = 1.0,
    allow_unit_leverage: bool = False,
) -> tuple[list[np.ndarray], list[str], list[str], list[str], list[str], list[str]]:
    """Sequentially select well-conditioned covariate columns and detect band-confounded collinear columns.

    A candidate column dropped for collinearity with ``[G, Z_kept]`` is flagged as ``confounded_with_band``
    iff it is NOT already linearly dependent on ``[1, Z_kept]`` alone — i.e., its collinearity arises
    specifically because it is linearly tied to the age-band indicators ``G`` (e.g. chip/batch perfectly
    aligned with age band). Duplicate covariates collinear with ``Z_kept`` alone are flagged as plain
    ``collinear`` and do not trigger ``covariate_confounded_with_band``.
    """
    nr, ny, no = n_bands
    n_total = nr + ny + no
    n_active = G.shape[0]
    sqrt_w = np.sqrt(np.asarray(weights, dtype=np.float64)) if weights is not None else None

    design_cur = (G * sqrt_w[:, None]) if sqrt_w is not None else G.copy()
    z_only_cur = (sqrt_w[:, None]) if sqrt_w is not None else np.ones((n_active, 1), dtype=np.float64)

    kept_vecs: list[np.ndarray] = []
    kept_cols: list[str] = []
    kept_covs: list[str] = []
    dropped: list[str] = []
    confounded_cols: list[str] = []
    confounded_covs: list[str] = []

    for cov, cname, vec in candidates:
        if n_active <= design_cur.shape[1] + 1 or n_total <= design_cur.shape[1] + 2:
            dropped.append(f'{cname}:insufficient_df')
            continue
        if float(np.ptp(vec)) <= 1e-12:
            dropped.append(f'{cname}:constant')
            continue
        vec_w = (vec * sqrt_w) if sqrt_w is not None else vec
        cand_design = np.column_stack([design_cur, vec_w])
        if np.linalg.matrix_rank(cand_design, tol=1e-10) <= design_cur.shape[1]:
            cand_z_only = np.column_stack([z_only_cur, vec_w])
            dep_on_z_only = np.linalg.matrix_rank(cand_z_only, tol=1e-10) <= z_only_cur.shape[1]
            if not dep_on_z_only:
                dropped.append(f'{cname}:confounded_with_band')
                confounded_cols.append(cname)
                if cov not in confounded_covs:
                    confounded_covs.append(cov)
            else:
                dropped.append(f'{cname}:collinear')
            continue
        if not allow_unit_leverage:
            q_mat, _ = np.linalg.qr(cand_design, mode='reduced')
            if float(np.max(np.sum(q_mat * q_mat, axis=1))) >= 1.0 - 1e-10:
                dropped.append(f'{cname}:unit_leverage')
                continue
        Z_cand = np.column_stack(kept_vecs + [vec])
        lev_cand = _band_leverage_and_kappa(
            G, Z_cand, nr, ny, no, weights=weights, correct_dispersion_shrinkage=True
        )
        if min(float(v) for v in lev_cand['band_residual_df'].values()) < float(min_band_df):
            dropped.append(f'{cname}:insufficient_band_df')
            continue
        design_cur = cand_design
        z_only_cur = np.column_stack([z_only_cur, vec_w])
        kept_vecs.append(vec)
        kept_cols.append(cname)
        if cov not in kept_covs:
            kept_covs.append(cov)

    return kept_vecs, kept_cols, kept_covs, dropped, confounded_cols, confounded_covs


def _prepare_band_covariate_design(
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    samples: pd.DataFrame | None,
    covariates: tuple[str, ...] | list[str] = (),
    categorical: tuple[str, ...] | list[str] = (),
    *,
    min_band_n: int = 2,
    min_band_df: float = 1.0,
    correct_dispersion_shrinkage: bool = True,
) -> dict[str, object]:
    """Build complete-case band-contrast covariate design, selection metadata, and leverage diagnostics."""
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    young_idx = np.asarray(young_idx, dtype=np.int64)
    old_idx = np.asarray(old_idx, dtype=np.int64)
    cov_list = [str(c) for c in (covariates or ())]
    cat_set = {str(c) for c in (categorical or ())}

    if samples is None or not cov_list:
        return {
            'has_covariates': False,
            'ref_clean': ref_idx,
            'young_clean': young_idx,
            'old_clean': old_idx,
            'clean_idx': np.concatenate([ref_idx, young_idx, old_idx]),
            'G': None,
            'Z': None,
            'z_star': None,
            'lev': None,
            'meta': {
                'method': 'unadjusted',
                'covariates_requested': cov_list,
                'covariates_used': [],
                'covariate_columns': [],
                'n_covariate_columns': 0,
                'dropped_covariates': [],
                'n_dropped_missing_cov': 0,
                'covariate_confounded_with_band': False,
                'confounded_covariates': [],
                'confounded_covariate_columns': [],
                'band_adjusted': False,
                'dispersion_shrinkage_corrected': False,
                'null_shrinkage_frac': {},
                'band_residual_df': {},
                'residual_scale_kappa': {},
            },
        }

    nr0, ny0, no0 = len(ref_idx), len(young_idx), len(old_idx)
    union_idx = np.concatenate([ref_idx, young_idx, old_idx])
    n_union = len(union_idx)
    sub_df = samples.iloc[union_idx]

    dropped: list[str] = []
    present_covs: list[tuple[str, bool]] = []
    valid_rows = np.ones(n_union, dtype=bool)
    for cov in cov_list:
        if cov not in sub_df.columns:
            dropped.append(f'{cov}:missing_column')
            continue
        col = sub_df[cov]
        is_cat = (cov in cat_set) or not pd.api.types.is_numeric_dtype(col)
        if cov not in cat_set and not pd.api.types.is_numeric_dtype(col):
            # Coerce string-stored numeric covariates (matching tier2_claims._build_design_matrix & regression.py)
            num_try = pd.to_numeric(col, errors='coerce')
            if num_try.notna().any():
                is_cat = False
                valid_rows &= np.isfinite(num_try.to_numpy(dtype=np.float64))
                present_covs.append((cov, False))
                continue
        if is_cat:
            s_str = col.astype(str).str.strip()
            valid_rows &= col.notna().to_numpy(dtype=bool) & (~s_str.isin(['', 'nan', 'None', 'NA', 'NaN'])).to_numpy(dtype=bool)
            present_covs.append((cov, True))
        else:
            num_vals = pd.to_numeric(col, errors='coerce').to_numpy(dtype=np.float64)
            valid_rows &= np.isfinite(num_vals)
            present_covs.append((cov, False))

    n_dropped_missing = int((~valid_rows).sum())
    v_ref = valid_rows[:nr0]
    v_young = valid_rows[nr0:nr0 + ny0]
    v_old = valid_rows[nr0 + ny0:]
    ref_clean = ref_idx[v_ref]
    young_clean = young_idx[v_young]
    old_clean = old_idx[v_old]
    nr, ny, no = len(ref_clean), len(young_clean), len(old_clean)
    if nr < min_band_n or ny < min_band_n or no < min_band_n:
        raise ValueError(
            f'Insufficient complete-case donors after covariate filtering '
            f'(ref={nr}, young={ny}, old={no}, min_band_n={min_band_n})'
        )

    clean_idx = np.concatenate([ref_clean, young_clean, old_clean])
    n_clean = len(clean_idx)
    clean_df = samples.iloc[clean_idx]

    G = np.zeros((n_clean, 3), dtype=np.float64)
    G[:nr, 0] = 1.0
    G[nr:nr + ny, 1] = 1.0
    G[nr + ny:, 2] = 1.0

    candidates: list[tuple[str, str, np.ndarray]] = []
    for cov, is_cat in present_covs:
        if is_cat:
            s_cat = clean_df[cov].astype(str).str.strip()
            dummies = pd.get_dummies(s_cat, prefix=cov, drop_first=True, dtype=np.float64)
            if dummies.shape[1] == 0:
                dropped.append(f'{cov}:constant')
                continue
            for dcol in dummies.columns:
                candidates.append((cov, str(dcol), dummies[dcol].to_numpy(dtype=np.float64)))
        else:
            vals = pd.to_numeric(clean_df[cov], errors='coerce').to_numpy(dtype=np.float64)
            candidates.append((cov, cov, vals))

    kept_vecs, kept_cols, kept_covs, sel_dropped, confounded_cols, confounded_covs = _select_covariate_columns(
        G, candidates, (nr, ny, no), min_band_df=min_band_df
    )
    dropped.extend(sel_dropped)
    is_confounded = len(confounded_cols) > 0

    if not kept_vecs:
        method_name = 'unadjusted_covariate_confounded_with_band' if is_confounded else 'unadjusted_after_pruning'
        return {
            'has_covariates': False,
            'ref_clean': ref_clean,
            'young_clean': young_clean,
            'old_clean': old_clean,
            'clean_idx': clean_idx,
            'G': G,
            'Z': None,
            'z_star': None,
            'lev': None,
            'meta': {
                'method': method_name,
                'covariates_requested': cov_list,
                'covariates_used': [],
                'covariate_columns': [],
                'n_covariate_columns': 0,
                'dropped_covariates': dropped,
                'n_dropped_missing_cov': n_dropped_missing,
                'covariate_confounded_with_band': is_confounded,
                'confounded_covariates': confounded_covs,
                'confounded_covariate_columns': confounded_cols,
                'band_adjusted': False,
                'dispersion_shrinkage_corrected': False,
                'null_shrinkage_frac': {},
                'band_residual_df': {},
                'residual_scale_kappa': {},
            },
        }

    Z = np.column_stack(kept_vecs)
    z_star = Z.mean(axis=0)
    lev = _band_leverage_and_kappa(
        G, Z, nr, ny, no, correct_dispersion_shrinkage=correct_dispersion_shrinkage
    )
    method_name = (
        'logit_regression_standardization_partial_confounded'
        if is_confounded
        else 'logit_regression_standardization'
    )
    meta: dict[str, object] = {
        'method': method_name,
        'covariates_requested': cov_list,
        'covariates_used': kept_covs,
        'covariate_columns': kept_cols,
        'n_covariate_columns': int(len(kept_cols)),
        'dropped_covariates': dropped,
        'n_dropped_missing_cov': n_dropped_missing,
        'covariate_confounded_with_band': is_confounded,
        'confounded_covariates': confounded_covs,
        'confounded_covariate_columns': confounded_cols,
        'band_adjusted': not is_confounded,
        'dispersion_shrinkage_corrected': bool(correct_dispersion_shrinkage),
        'null_shrinkage_frac': lev['null_shrinkage_frac'],
        'band_residual_df': lev['band_residual_df'],
        'residual_scale_kappa': lev['residual_scale_kappa'],
        'dispersion_correction_note': (
            'Within-band logit residuals rescaled by kappa_g = sqrt((n_g - 1) / (n_g - 1 - sum_{i in g} h_{Z,i})) '
            'before expit() back-transformation so per-band logit variance equals RSS_g / (n_g - 1 - sum h_{Z,i}). '
            'All downstream quadratic and KL/MI statistics (s^2, N, B_c bias correction -s_g^2/n_g - s_ref^2/n_ref, '
            'D, delta_s2, delta_Bc, delta_D, shares, KL, I) are computed on the corrected betas, preserving exact '
            'identities (D = B + N, Delta D = Delta Bc + Delta s^2, E[KL] = KL(mu||q) + I, H_pool = H_within + I) '
            'to machine precision.'
            if correct_dispersion_shrinkage
            else 'Unadjusted OLS logit residuals (dispersion shrinkage NOT corrected).'
        ),
    }
    return {
        'has_covariates': True,
        'ref_clean': ref_clean,
        'young_clean': young_clean,
        'old_clean': old_clean,
        'clean_idx': clean_idx,
        'G': G,
        'Z': Z,
        'z_star': z_star,
        'lev': lev,
        'meta': meta,
    }


def covariate_standardize_band_betas(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    samples: pd.DataFrame | None,
    covariates: tuple[str, ...] | list[str] = (),
    categorical: tuple[str, ...] | list[str] = (),
    *,
    logit_eps: float = 1e-6,
    chunk_size: int = 8192,
    min_band_n: int = 2,
    min_band_df: float = 1.0,
    correct_dispersion_shrinkage: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Logit-scale covariate standardization for band contrasts with per-band dispersion-shrinkage correction.

    Reuses lock-hashed ``itoa.statistics.balancing.{logit, expit, covariate_standardizer}`` across the union of
    ``(ref_idx, young_idx, old_idx)`` donors:

    1. Fits per-CpG OLS on the logit scale:
       ``logit(p_i) = sum_g alpha_g * 1[i in g] + z_i^T theta + e_i``,
       where ``g in {ref, young, old}`` and ``z_i`` holds the model's non-collinear numeric and one-hot covariates.
    2. Forms standardized logit band means ``L_bar_g = alpha_hat_g + z_star^T theta_hat`` (with ``z_star = mean(Z)``
       pooled across ``ref + young + old`` donors) and within-band residuals ``e_hat_i`` (``G^T e_hat = 0``).
    3. **Dispersion-shrinkage correction** (when ``correct_dispersion_shrinkage=True``, default): removing covariates
       shrinks expected within-band residual variance in band ``g`` by fraction ``sum_{i in g} h_{Z,i} / (n_g - 1)``,
       which induces spurious negative ``delta_s2`` when bands carry unequal covariate leverage (e.g., more chips in
       the old band). Rescaling each donor's residual by
       ``kappa_g = sqrt((n_g - 1) / (n_g - 1 - sum_{i in g} h_{Z,i}))`` via
       ``A_corr = P_G A + diag(kappa_g) (I - P_G) A`` yields ``L_corr_i = L_bar_{g(i)} + kappa_{g(i)} e_hat_i`` with
       exact unbiased within-band logit variance ``RSS_g / (n_g - 1 - sum_{i in g} h_{Z,i})`` and invariant band logit
       means. Back-transforming ``beta_corr = expit(L_corr) in (0, 1)`` corrects ``s^2``, ``N``, ``D``, the ``B_c``
       finite-sample bias correction (``-s_g^2/n_g - s_ref^2/n_ref``), ``delta_s2``, ``delta_Bc``, ``delta_D``, shares,
       and KL/MI together while preserving every exact ITOA identity (``D = B + N``, ``Delta D = Delta Bc + Delta s^2``,
       ``E[KL] = KL(mu||q) + I``, ``H_pool = H_within + I``) to ``< 1e-12``.
    4. **Confounded-covariate detection**: any candidate covariate column collinear with ``[G, Z_kept]`` but NOT with
       ``[1, Z_kept]`` alone (e.g., chip perfectly tied to age band) sets ``meta['covariate_confounded_with_band'] = True``
       and ``meta['band_adjusted'] = False``.
    """
    prep = _prepare_band_covariate_design(
        ref_idx, young_idx, old_idx, samples,
        covariates=covariates, categorical=categorical,
        min_band_n=min_band_n, min_band_df=min_band_df,
        correct_dispersion_shrinkage=correct_dispersion_shrinkage,
    )
    meta = dict(prep['meta'])
    if not prep['has_covariates']:
        return beta, prep['ref_clean'], prep['young_clean'], prep['old_clean'], meta

    clean_idx = prep['clean_idx']
    nr, ny, no = len(prep['ref_clean']), len(prep['young_clean']), len(prep['old_clean'])
    n_clean = len(clean_idx)
    G = prep['G']
    Z = prep['Z']
    z_star = prep['z_star']
    lev = prep['lev']

    st = covariate_standardizer(G, Z, z_star)
    A = st['A']
    if correct_dispersion_shrinkage:
        n_bands_vec = np.array([float(nr), float(ny), float(no)], dtype=np.float64)
        P_G_A = G @ ((G.T @ A) / n_bands_vec[:, None])
        kappa_row = lev['kappa_per_row']
        A_use = P_G_A + kappa_row[:, None] * (A - P_G_A)
    else:
        A_use = A

    n_probes = beta.shape[1]
    beta_adj = np.empty((n_clean, n_probes), dtype=np.float64)
    for start in range(0, n_probes, chunk_size):
        stop = min(n_probes, start + chunk_size)
        b_chunk = np.asarray(beta[clean_idx, start:stop], dtype=np.float64)
        _check_unit_probs(b_chunk, 'covariate_standardize_band_betas')
        L_chunk = logit(b_chunk, eps=logit_eps)
        beta_adj[:, start:stop] = expit(A_use @ L_chunk)

    ref_local = np.arange(0, nr, dtype=np.int64)
    young_local = np.arange(nr, nr + ny, dtype=np.int64)
    old_local = np.arange(nr + ny, n_clean, dtype=np.int64)
    meta['logit_eps'] = float(logit_eps)
    return beta_adj, ref_local, young_local, old_local, meta


def accumulate_weighted_band_moments_refit_covariates(
    beta: np.ndarray,
    clean_idx: np.ndarray,
    nr: int,
    ny: int,
    no: int,
    G: np.ndarray,
    Z: np.ndarray,
    z_star: np.ndarray,
    col_names: list[str],
    W_mat: np.ndarray,
    c_ref: np.ndarray,
    c_y: np.ndarray,
    c_o: np.ndarray,
    *,
    correct_dispersion_shrinkage: bool = True,
    min_band_df: float = 1.0,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object]]:
    """Accumulate weighted band moments while refitting ``(alpha_hat, theta_hat)`` and ``kappa_g`` inside every draw.

    Uses exact observation-multiplicity weighted least squares on the distinct active donors ``u`` in each replicate
    (algebraically identical to ordinary OLS on the ``nr + ny + no`` resampled rows), keeping the target covariate
    profile ``z_star`` fixed at the full-sample pooled mean and rescaling within-band residuals by replicate-specific
    ``kappa_{g,b} = sqrt((n_g - 1) / (n_g - 1 - sum_{i in g} h_{Z,i}^{(b)}))``. Replicate 0 (uniform multiplicities
    of 1) matches ``covariate_standardize_band_betas`` to machine precision (``< 1e-13``).
    """
    n_rep = c_ref.shape[0]
    n_probes = beta.shape[1]
    n_cols = len(col_names)

    p_full = Z.shape[1]
    plans: list[dict[str, object] | None] = []
    n_degen = 0
    refit_col_counts: list[int] = []

    for b in range(n_rep):
        counts = np.concatenate([c_ref[b], c_y[b], c_o[b]])
        u = np.flatnonzero(counts > 0)
        m_u = counts[u].astype(np.float64)
        g_u = np.where(u < nr, 0, np.where(u < nr + ny, 1, 2))
        mr = g_u == 0
        my = g_u == 1
        mo = g_u == 2
        if min(int(mr.sum()), int(my.sum()), int(mo.sum())) < 2:
            plans.append(None)
            if b > 0:
                n_degen += 1
            continue

        G_u = G[u]
        wr = m_u[mr] / float(nr)
        wy = m_u[my] / float(ny)
        wo = m_u[mo] / float(no)

        if b == 0:
            kept_idx = list(range(p_full))
        else:
            cands_b = [(str(j), str(j), Z[u, j]) for j in range(p_full)]
            _, kept_names_b, _, _, _, _ = _select_covariate_columns(
                G_u, cands_b, (nr, ny, no), weights=m_u, min_band_df=min_band_df
            )
            kept_idx = [int(name) for name in kept_names_b]

        if b > 0:
            refit_col_counts.append(len(kept_idx))

        if kept_idx:
            Z_b = Z[np.ix_(u, kept_idx)]
            z_star_b = z_star[kept_idx]
            X_b = np.column_stack([G_u, Z_b])
            sqrt_m = np.sqrt(m_u)
            X_tilde = X_b * sqrt_m[:, None]
            q_mat, r_mat = np.linalg.qr(X_tilde, mode='reduced')
            T_mat = solve_triangular(r_mat, q_mat.T, lower=False) * sqrt_m[None, :]
            lev_b = _band_leverage_and_kappa(
                G_u, Z_b, nr, ny, no, weights=m_u, correct_dispersion_shrinkage=correct_dispersion_shrinkage
            )
            kappa_u = lev_b['kappa_per_row']
        else:
            Z_b = None
            z_star_b = None
            T_mat = None
            kappa_u = None

        plans.append({
            'u': u,
            'g_u': g_u,
            'mr': mr,
            'my': my,
            'mo': mo,
            'wr': wr,
            'wy': wy,
            'wo': wo,
            'Z_b': Z_b,
            'z_star_b': z_star_b,
            'T': T_mat,
            'kappa_u': kappa_u,
        })

    keys = (
        'D_young', 'B_young', 'N_young', 'Bc_young', 's2_young',
        'D_old', 'B_old', 'N_old', 'Bc_old', 's2_old',
        'KL_obs_young', 'KL_mu_young', 'I_young', 'H_within_young', 'H_mu_young',
        'KL_obs_old', 'KL_mu_old', 'I_old', 'H_within_old', 'H_mu_old',
    )
    sums = {k: np.zeros((n_rep, n_cols), dtype=np.float64) for k in keys}
    max_quad_res = 0.0
    max_kl_res = 0.0
    rf_corr = nr / (nr - 1.0)
    yf_corr = ny / (ny - 1.0)
    of_corr = no / (no - 1.0)

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        W_chunk = W_mat[start:end]
        if not np.any(W_chunk):
            continue
        b_chunk = np.asarray(beta[clean_idx, start:end], dtype=np.float64)
        _check_unit_probs(b_chunk, 'Band contrast (refit bootstrap)')
        L_chunk = logit(b_chunk, eps=epsilon)

        for b, plan in enumerate(plans):
            if plan is None:
                continue
            L_u = L_chunk[plan['u']]
            T_mat = plan['T']
            if T_mat is not None:
                coef = T_mat @ L_u
                alpha = coef[:3]
                theta = coef[3:]
                band_means = alpha + (plan['z_star_b'] @ theta)[None, :]
                resid = L_u - alpha[plan['g_u']] - plan['Z_b'] @ theta
                P_u = expit(band_means[plan['g_u']] + plan['kappa_u'][:, None] * resid)
            else:
                P_u = expit(L_u)

            P_r = P_u[plan['mr']]
            P_y = P_u[plan['my']]
            P_o = P_u[plan['mo']]
            wr, wy, wo = plan['wr'], plan['wy'], plan['wo']

            q = wr @ P_r
            q2 = wr @ (P_r * P_r)
            s2_r = np.maximum(q2 - q * q, 0.0) * rf_corr

            my1 = wy @ P_y
            my2 = wy @ (P_y * P_y)
            Ny = np.maximum(my2 - my1 * my1, 0.0)
            By = (my1 - q) ** 2
            Dy = my2 - 2.0 * q * my1 + q * q
            s2_y = Ny * yf_corr
            Bcy = By - s2_y / ny - s2_r / nr

            mo1 = wo @ P_o
            mo2 = wo @ (P_o * P_o)
            No = np.maximum(mo2 - mo1 * mo1, 0.0)
            Bo = (mo1 - q) ** 2
            Do = mo2 - 2.0 * q * mo1 + q * q
            s2_o = No * of_corr
            Bco = Bo - s2_o / no - s2_r / nr

            P_rc = np.clip(P_r, epsilon, 1.0 - epsilon)
            P_yc = np.clip(P_y, epsilon, 1.0 - epsilon)
            P_oc = np.clip(P_o, epsilon, 1.0 - epsilon)
            qc = wr @ P_rc

            myc = wy @ P_yc
            hyc = wy @ _h(P_yc)
            H_mu_y = _h(np.clip(myc, epsilon, 1.0 - epsilon))
            I_y = H_mu_y - hyc
            bce_y = -(xlogy(myc, qc) + xlogy(1.0 - myc, 1.0 - qc)) / LN2
            KL_obs_y = bce_y - hyc
            KL_mu_y = bce_y - H_mu_y

            moc = wo @ P_oc
            hoc = wo @ _h(P_oc)
            H_mu_o = _h(np.clip(moc, epsilon, 1.0 - epsilon))
            I_o = H_mu_o - hoc
            bce_o = -(xlogy(moc, qc) + xlogy(1.0 - moc, 1.0 - qc)) / LN2
            KL_obs_o = bce_o - hoc
            KL_mu_o = bce_o - H_mu_o

            if b == 0:
                qr = max(float(np.max(np.abs(Dy - (By + Ny)))), float(np.max(np.abs(Do - (Bo + No)))))
                kr = max(
                    float(np.max(np.abs(KL_obs_y - (KL_mu_y + I_y)))),
                    float(np.max(np.abs(KL_obs_o - (KL_mu_o + I_o)))),
                )
                if qr > max_quad_res:
                    max_quad_res = qr
                if kr > max_kl_res:
                    max_kl_res = kr

            sums['D_young'][b] += Dy @ W_chunk
            sums['B_young'][b] += By @ W_chunk
            sums['N_young'][b] += Ny @ W_chunk
            sums['Bc_young'][b] += Bcy @ W_chunk
            sums['s2_young'][b] += s2_y @ W_chunk
            sums['D_old'][b] += Do @ W_chunk
            sums['B_old'][b] += Bo @ W_chunk
            sums['N_old'][b] += No @ W_chunk
            sums['Bc_old'][b] += Bco @ W_chunk
            sums['s2_old'][b] += s2_o @ W_chunk
            sums['KL_obs_young'][b] += KL_obs_y @ W_chunk
            sums['KL_mu_young'][b] += KL_mu_y @ W_chunk
            sums['I_young'][b] += I_y @ W_chunk
            sums['H_within_young'][b] += hyc @ W_chunk
            sums['H_mu_young'][b] += H_mu_y @ W_chunk
            sums['KL_obs_old'][b] += KL_obs_o @ W_chunk
            sums['KL_mu_old'][b] += KL_mu_o @ W_chunk
            sums['I_old'][b] += I_o @ W_chunk
            sums['H_within_old'][b] += hoc @ W_chunk
            sums['H_mu_old'][b] += H_mu_o @ W_chunk

    degen_mask = np.array([p is None for p in plans], dtype=bool)
    if degen_mask.any():
        for k in keys:
            sums[k][degen_mask, :] = np.nan

    means = {
        name: {k: sums[k][:, col_i] for k in keys}
        for col_i, name in enumerate(col_names)
    }
    n_boot_req = max(n_rep - 1, 0)
    diag: dict[str, object] = {
        'max_quadratic_residual': max_quad_res,
        'max_kl_residual': max_kl_res,
        'bootstrap_refit': {
            'enabled': True,
            'n_boot_requested': n_boot_req,
            'n_boot_valid': n_boot_req - n_degen,
            'n_boot_degenerate': n_degen,
            'mean_covariate_columns_refit': round(float(np.mean(refit_col_counts)), 3) if refit_col_counts else 0.0,
            'min_covariate_columns_refit': int(min(refit_col_counts)) if refit_col_counts else 0,
        },
    }
    return means, diag


def accumulate_weighted_band_moments_jackknife(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    col_names: list[str],
    W_mat: np.ndarray,
    *,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object]]:
    """Exact O(N * n_probes) vectorized delete-one-donor jackknife for unadjusted weighted band moments.

    Row 0 is the full-sample point estimate; rows ``1..nr``, ``1+nr..1+nr+ny``, and ``1+nr+ny..N`` delete
    each reference, young, and old donor respectively using exact reduced band sizes (``n_g - 1``) for ``s^2``
    and ``B_c`` bias corrections with zero resampled duplicates.
    """
    nr, ny, no = len(ref_idx), len(young_idx), len(old_idx)
    if min(nr, ny, no) < 3:
        raise ValueError('Delete-one-donor jackknife requires >= 3 donors in reference, young, and old bands')
    if not 0 < epsilon < 0.5:
        raise ValueError('epsilon must lie in (0, 0.5)')

    n_tot = nr + ny + no
    n_rep = 1 + n_tot
    n_probes = beta.shape[1]
    n_cols = len(col_names)
    keys = (
        'D_young', 'B_young', 'N_young', 'Bc_young', 's2_young',
        'D_old', 'B_old', 'N_old', 'Bc_old', 's2_old',
        'KL_obs_young', 'KL_mu_young', 'I_young', 'H_within_young', 'H_mu_young',
        'KL_obs_old', 'KL_mu_old', 'I_old', 'H_within_old', 'H_mu_old',
    )
    sums = {k: np.zeros((n_rep, n_cols), dtype=np.float64) for k in keys}
    max_quad_res = 0.0
    max_kl_res = 0.0

    sl_r = slice(1, 1 + nr)
    sl_y = slice(1 + nr, 1 + nr + ny)
    sl_o = slice(1 + nr + ny, n_rep)

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        W_chunk = W_mat[start:end]
        if not np.any(W_chunk):
            continue
        P_r = np.asarray(beta[ref_idx, start:end], dtype=np.float64)
        P_y = np.asarray(beta[young_idx, start:end], dtype=np.float64)
        P_o = np.asarray(beta[old_idx, start:end], dtype=np.float64)
        _check_unit_probs(P_r, 'Jackknife band contrast (reference)')
        _check_unit_probs(P_y, 'Jackknife band contrast (young)')
        _check_unit_probs(P_o, 'Jackknife band contrast (old)')

        # Full-sample (row 0) sufficient sums
        S1_r = P_r.sum(axis=0)
        S2_r = (P_r * P_r).sum(axis=0)
        S1_y = P_y.sum(axis=0)
        S2_y = (P_y * P_y).sum(axis=0)
        S1_o = P_o.sum(axis=0)
        S2_o = (P_o * P_o).sum(axis=0)

        q0 = S1_r / nr
        q2_0 = S2_r / nr
        s2_r0 = np.maximum(q2_0 - q0 * q0, 0.0) * (nr / (nr - 1.0))

        my1_0 = S1_y / ny
        my2_0 = S2_y / ny
        Ny_0 = np.maximum(my2_0 - my1_0 * my1_0, 0.0)
        By_0 = (my1_0 - q0) ** 2
        Dy_0 = my2_0 - 2.0 * q0 * my1_0 + q0 * q0
        s2_y0 = Ny_0 * (ny / (ny - 1.0))
        Bcy_0 = By_0 - s2_y0 / ny - s2_r0 / nr

        mo1_0 = S1_o / no
        mo2_0 = S2_o / no
        No_0 = np.maximum(mo2_0 - mo1_0 * mo1_0, 0.0)
        Bo_0 = (mo1_0 - q0) ** 2
        Do_0 = mo2_0 - 2.0 * q0 * mo1_0 + q0 * q0
        s2_o0 = No_0 * (no / (no - 1.0))
        Bco_0 = Bo_0 - s2_o0 / no - s2_r0 / nr

        P_rc = np.clip(P_r, epsilon, 1.0 - epsilon)
        P_yc = np.clip(P_y, epsilon, 1.0 - epsilon)
        P_oc = np.clip(P_o, epsilon, 1.0 - epsilon)
        S1c_r = P_rc.sum(axis=0)
        S1c_y = P_yc.sum(axis=0)
        h_y_mat = _h(P_yc)
        Sh_y = h_y_mat.sum(axis=0)
        S1c_o = P_oc.sum(axis=0)
        h_o_mat = _h(P_oc)
        Sh_o = h_o_mat.sum(axis=0)

        qc0 = S1c_r / nr
        myc0 = S1c_y / ny
        hyc0 = Sh_y / ny
        H_mu_y0 = _h(np.clip(myc0, epsilon, 1.0 - epsilon))
        I_y0 = H_mu_y0 - hyc0
        bce_y0 = -(xlogy(myc0, qc0) + xlogy(1.0 - myc0, 1.0 - qc0)) / LN2
        KL_obs_y0 = bce_y0 - hyc0
        KL_mu_y0 = bce_y0 - H_mu_y0

        moc0 = S1c_o / no
        hoc0 = Sh_o / no
        H_mu_o0 = _h(np.clip(moc0, epsilon, 1.0 - epsilon))
        I_o0 = H_mu_o0 - hoc0
        bce_o0 = -(xlogy(moc0, qc0) + xlogy(1.0 - moc0, 1.0 - qc0)) / LN2
        KL_obs_o0 = bce_o0 - hoc0
        KL_mu_o0 = bce_o0 - H_mu_o0

        qr = max(float(np.max(np.abs(Dy_0 - (By_0 + Ny_0)))), float(np.max(np.abs(Do_0 - (Bo_0 + No_0)))))
        kr = max(
            float(np.max(np.abs(KL_obs_y0 - (KL_mu_y0 + I_y0)))),
            float(np.max(np.abs(KL_obs_o0 - (KL_mu_o0 + I_o0)))),
        )
        if qr > max_quad_res:
            max_quad_res = qr
        if kr > max_kl_res:
            max_kl_res = kr

        # Precompute row-0 weighted contributions (reused for unchanged strata in each leave-one-out block)
        v0 = {
            'D_young': Dy_0 @ W_chunk, 'B_young': By_0 @ W_chunk, 'N_young': Ny_0 @ W_chunk,
            'Bc_young': Bcy_0 @ W_chunk, 's2_young': s2_y0 @ W_chunk,
            'D_old': Do_0 @ W_chunk, 'B_old': Bo_0 @ W_chunk, 'N_old': No_0 @ W_chunk,
            'Bc_old': Bco_0 @ W_chunk, 's2_old': s2_o0 @ W_chunk,
            'KL_obs_young': KL_obs_y0 @ W_chunk, 'KL_mu_young': KL_mu_y0 @ W_chunk,
            'I_young': I_y0 @ W_chunk, 'H_within_young': hyc0 @ W_chunk, 'H_mu_young': H_mu_y0 @ W_chunk,
            'KL_obs_old': KL_obs_o0 @ W_chunk, 'KL_mu_old': KL_mu_o0 @ W_chunk,
            'I_old': I_o0 @ W_chunk, 'H_within_old': hoc0 @ W_chunk, 'H_mu_old': H_mu_o0 @ W_chunk,
        }
        for k, val in v0.items():
            sums[k][0] += val

        # Block 1: delete each reference donor (nr' = nr - 1; young & old internal moments unchanged)
        nr1 = nr - 1.0
        qr_d = (S1_r[None, :] - P_r) / nr1
        q2r_d = (S2_r[None, :] - P_r * P_r) / nr1
        s2_r_d = np.maximum(q2r_d - qr_d * qr_d, 0.0) * (nr1 / (nr1 - 1.0))
        By_dr = (my1_0[None, :] - qr_d) ** 2
        Dy_dr = my2_0[None, :] - 2.0 * qr_d * my1_0[None, :] + qr_d * qr_d
        Bcy_dr = By_dr - (s2_y0 / ny)[None, :] - s2_r_d / nr1
        Bo_dr = (mo1_0[None, :] - qr_d) ** 2
        Do_dr = mo2_0[None, :] - 2.0 * qr_d * mo1_0[None, :] + qr_d * qr_d
        Bco_dr = Bo_dr - (s2_o0 / no)[None, :] - s2_r_d / nr1

        qc_dr = (S1c_r[None, :] - P_rc) / nr1
        bce_y_dr = -(xlogy(myc0[None, :], qc_dr) + xlogy(1.0 - myc0[None, :], 1.0 - qc_dr)) / LN2
        bce_o_dr = -(xlogy(moc0[None, :], qc_dr) + xlogy(1.0 - moc0[None, :], 1.0 - qc_dr)) / LN2
        sums['D_young'][sl_r] += Dy_dr @ W_chunk
        sums['B_young'][sl_r] += By_dr @ W_chunk
        sums['N_young'][sl_r] += v0['N_young'][None, :]
        sums['Bc_young'][sl_r] += Bcy_dr @ W_chunk
        sums['s2_young'][sl_r] += v0['s2_young'][None, :]
        sums['D_old'][sl_r] += Do_dr @ W_chunk
        sums['B_old'][sl_r] += Bo_dr @ W_chunk
        sums['N_old'][sl_r] += v0['N_old'][None, :]
        sums['Bc_old'][sl_r] += Bco_dr @ W_chunk
        sums['s2_old'][sl_r] += v0['s2_old'][None, :]
        sums['KL_obs_young'][sl_r] += (bce_y_dr - hyc0[None, :]) @ W_chunk
        sums['KL_mu_young'][sl_r] += (bce_y_dr - H_mu_y0[None, :]) @ W_chunk
        sums['I_young'][sl_r] += v0['I_young'][None, :]
        sums['H_within_young'][sl_r] += v0['H_within_young'][None, :]
        sums['H_mu_young'][sl_r] += v0['H_mu_young'][None, :]
        sums['KL_obs_old'][sl_r] += (bce_o_dr - hoc0[None, :]) @ W_chunk
        sums['KL_mu_old'][sl_r] += (bce_o_dr - H_mu_o0[None, :]) @ W_chunk
        sums['I_old'][sl_r] += v0['I_old'][None, :]
        sums['H_within_old'][sl_r] += v0['H_within_old'][None, :]
        sums['H_mu_old'][sl_r] += v0['H_mu_old'][None, :]

        # Block 2: delete each young donor (ny' = ny - 1; old unchanged)
        ny1 = ny - 1.0
        my1_d = (S1_y[None, :] - P_y) / ny1
        my2_d = (S2_y[None, :] - P_y * P_y) / ny1
        Ny_d = np.maximum(my2_d - my1_d * my1_d, 0.0)
        By_d = (my1_d - q0[None, :]) ** 2
        Dy_d = my2_d - 2.0 * q0[None, :] * my1_d + (q0 * q0)[None, :]
        s2_y_d = Ny_d * (ny1 / (ny1 - 1.0))
        Bcy_d = By_d - s2_y_d / ny1 - (s2_r0 / nr)[None, :]

        myc_d = (S1c_y[None, :] - P_yc) / ny1
        hyc_d = (Sh_y[None, :] - h_y_mat) / ny1
        H_mu_y_d = _h(np.clip(myc_d, epsilon, 1.0 - epsilon))
        I_y_d = H_mu_y_d - hyc_d
        bce_y_d = -(xlogy(myc_d, qc0[None, :]) + xlogy(1.0 - myc_d, 1.0 - qc0[None, :])) / LN2
        sums['D_young'][sl_y] += Dy_d @ W_chunk
        sums['B_young'][sl_y] += By_d @ W_chunk
        sums['N_young'][sl_y] += Ny_d @ W_chunk
        sums['Bc_young'][sl_y] += Bcy_d @ W_chunk
        sums['s2_young'][sl_y] += s2_y_d @ W_chunk
        sums['KL_obs_young'][sl_y] += (bce_y_d - hyc_d) @ W_chunk
        sums['KL_mu_young'][sl_y] += (bce_y_d - H_mu_y_d) @ W_chunk
        sums['I_young'][sl_y] += I_y_d @ W_chunk
        sums['H_within_young'][sl_y] += hyc_d @ W_chunk
        sums['H_mu_young'][sl_y] += H_mu_y_d @ W_chunk
        for k in ('D_old', 'B_old', 'N_old', 'Bc_old', 's2_old', 'KL_obs_old', 'KL_mu_old', 'I_old', 'H_within_old', 'H_mu_old'):
            sums[k][sl_y] += v0[k][None, :]

        # Block 3: delete each old donor (no' = no - 1; young unchanged)
        no1 = no - 1.0
        mo1_d = (S1_o[None, :] - P_o) / no1
        mo2_d = (S2_o[None, :] - P_o * P_o) / no1
        No_d = np.maximum(mo2_d - mo1_d * mo1_d, 0.0)
        Bo_d = (mo1_d - q0[None, :]) ** 2
        Do_d = mo2_d - 2.0 * q0[None, :] * mo1_d + (q0 * q0)[None, :]
        s2_o_d = No_d * (no1 / (no1 - 1.0))
        Bco_d = Bo_d - s2_o_d / no1 - (s2_r0 / nr)[None, :]

        moc_d = (S1c_o[None, :] - P_oc) / no1
        hoc_d = (Sh_o[None, :] - h_o_mat) / no1
        H_mu_o_d = _h(np.clip(moc_d, epsilon, 1.0 - epsilon))
        I_o_d = H_mu_o_d - hoc_d
        bce_o_d = -(xlogy(moc_d, qc0[None, :]) + xlogy(1.0 - moc_d, 1.0 - qc0[None, :])) / LN2
        sums['D_old'][sl_o] += Do_d @ W_chunk
        sums['B_old'][sl_o] += Bo_d @ W_chunk
        sums['N_old'][sl_o] += No_d @ W_chunk
        sums['Bc_old'][sl_o] += Bco_d @ W_chunk
        sums['s2_old'][sl_o] += s2_o_d @ W_chunk
        sums['KL_obs_old'][sl_o] += (bce_o_d - hoc_d) @ W_chunk
        sums['KL_mu_old'][sl_o] += (bce_o_d - H_mu_o_d) @ W_chunk
        sums['I_old'][sl_o] += I_o_d @ W_chunk
        sums['H_within_old'][sl_o] += hoc_d @ W_chunk
        sums['H_mu_old'][sl_o] += H_mu_o_d @ W_chunk
        for k in ('D_young', 'B_young', 'N_young', 'Bc_young', 's2_young', 'KL_obs_young', 'KL_mu_young', 'I_young', 'H_within_young', 'H_mu_young'):
            sums[k][sl_o] += v0[k][None, :]

    means = {
        name: {k: sums[k][:, col_i] for k in keys}
        for col_i, name in enumerate(col_names)
    }
    diag: dict[str, object] = {
        'max_quadratic_residual': max_quad_res,
        'max_kl_residual': max_kl_res,
        'jackknife': {
            'enabled': True,
            'refit_covariates': False,
            'n_deletions': int(n_tot),
            'n_ref': int(nr),
            'n_young': int(ny),
            'n_old': int(no),
        },
    }
    return means, diag


def accumulate_weighted_band_moments_refit_jackknife(
    beta: np.ndarray,
    clean_idx: np.ndarray,
    nr: int,
    ny: int,
    no: int,
    G: np.ndarray,
    Z: np.ndarray,
    z_star: np.ndarray,
    col_names: list[str],
    W_mat: np.ndarray,
    *,
    correct_dispersion_shrinkage: bool = True,
    min_band_df: float = 1.0,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object]]:
    """Exact delete-one-donor jackknife refitting ``(alpha_hat, theta_hat)`` and ``kappa_g`` on every deletion.

    Uses the exact Sherman-Morrison leave-one-out OLS update whenever deleting donor ``i`` preserves full rank,
    non-unit leverage, and ``df_g >= min_band_df`` across all ``p`` covariate columns, and falls back to exact QR
    re-selection via ``_select_covariate_columns`` whenever deleting donor ``i`` forces a rare covariate column to
    be dropped (e.g., a 2-donor chip). Exact reduced band sizes ``(n_g - 1)`` are used in ``s^2``, ``B_c``, and
    ``kappa_g`` for every deletion, with zero resampled duplicates.
    """
    if min(nr, ny, no) < 3:
        raise ValueError('Delete-one-donor jackknife requires >= 3 donors in reference, young, and old bands')
    if not 0 < epsilon < 0.5:
        raise ValueError('epsilon must lie in (0, 0.5)')

    n_clean = nr + ny + no
    n_rep = 1 + n_clean
    n_probes = beta.shape[1]
    n_cols = len(col_names)
    p_full = Z.shape[1]

    g_all = np.empty(n_clean, dtype=np.int64)
    g_all[:nr] = 0
    g_all[nr:nr + ny] = 1
    g_all[nr + ny:] = 2

    # Full-sample OLS QR & hat matrix H = Q Q^T
    X_full = np.column_stack([G, Z])
    q_full, r_full = np.linalg.qr(X_full, mode='reduced')
    T_full = solve_triangular(r_full, q_full.T, lower=False)  # (3 + p_full, n_clean)
    H_full = q_full @ q_full.T
    h_diag_full = np.diag(H_full)
    lev_full = _band_leverage_and_kappa(
        G, Z, nr, ny, no, correct_dispersion_shrinkage=correct_dispersion_shrinkage
    )
    kappa_full = lev_full['kappa_per_row']

    # Precompute leave-one-out deletion plans (fast Sherman-Morrison vs. fallback column-pruned QR)
    del_plans: list[dict[str, object]] = []
    n_fast = 0
    n_fallback = 0
    col_counts: list[int] = []
    all_idx = np.arange(n_clean, dtype=np.int64)

    for i in range(n_clean):
        u = np.delete(all_idx, i)
        g_u = g_all[u]
        mr = g_u == 0
        my = g_u == 1
        mo = g_u == 2
        nr_i = nr - (1 if i < nr else 0)
        ny_i = ny - (1 if nr <= i < nr + ny else 0)
        no_i = no - (1 if i >= nr + ny else 0)

        # Check whether deleting row i preserves all p_full columns at full rank and >= min_band_df.
        # Note: deleting one donor from a 2-donor chip leaves its chipmate at unit leverage (h_loo = 1.0, e = 0)
        # while [G_u, Z_u] remains full rank and Sherman-Morrison stays algebraically exact; keeping the column
        # preserves the same covariate model as row 0 (preventing O(1) model-change jumps in LOO bias/variance).
        denom_i = 1.0 - float(h_diag_full[i])
        use_fast = False
        if denom_i > 1e-10:
            h_col_i = H_full[u, i] / denom_i
            Z_u_full = Z[u]
            G_u = G[u]
            if np.linalg.matrix_rank(np.column_stack([G_u, Z_u_full]), tol=1e-10) == 3 + p_full:
                lev_i = _band_leverage_and_kappa(
                    G_u, Z_u_full, nr_i, ny_i, no_i,
                    correct_dispersion_shrinkage=correct_dispersion_shrinkage,
                )
                if min(float(v) for v in lev_i['band_residual_df'].values()) >= float(min_band_df):
                    use_fast = True
                    n_fast += 1
                    col_counts.append(p_full)
                    del_plans.append({
                        'mode': 'fast',
                        'del_row': i,
                        'u': u,
                        'g_u': g_u,
                        'mr': mr,
                        'my': my,
                        'mo': mo,
                        'nr_i': nr_i,
                        'ny_i': ny_i,
                        'no_i': no_i,
                        'delta_coef': T_full[:, i] / denom_i,  # (X^T X)^{-1} x_i / (1 - h_i)
                        'h_col': h_col_i,
                        'kappa_u': lev_i['kappa_per_row'],
                    })

        if not use_fast:
            n_fallback += 1
            G_u = G[u]
            cands_i = [(str(j), str(j), Z[u, j]) for j in range(p_full)]
            _, kept_names_i, _, _, _, _ = _select_covariate_columns(
                G_u, cands_i, (nr_i, ny_i, no_i), min_band_df=min_band_df, allow_unit_leverage=True,
            )
            kept_idx = [int(nm) for nm in kept_names_i]
            col_counts.append(len(kept_idx))
            if kept_idx:
                Z_b = Z[np.ix_(u, kept_idx)]
                z_star_b = z_star[kept_idx]
                q_b, r_b = np.linalg.qr(np.column_stack([G_u, Z_b]), mode='reduced')
                T_b = solve_triangular(r_b, q_b.T, lower=False)
                lev_b = _band_leverage_and_kappa(
                    G_u, Z_b, nr_i, ny_i, no_i,
                    correct_dispersion_shrinkage=correct_dispersion_shrinkage,
                )
                kappa_u = lev_b['kappa_per_row']
            else:
                Z_b = None
                z_star_b = None
                T_b = None
                kappa_u = None
            del_plans.append({
                'mode': 'fallback',
                'del_row': i,
                'u': u,
                'g_u': g_u,
                'mr': mr,
                'my': my,
                'mo': mo,
                'nr_i': nr_i,
                'ny_i': ny_i,
                'no_i': no_i,
                'Z_b': Z_b,
                'z_star_b': z_star_b,
                'T': T_b,
                'kappa_u': kappa_u,
            })

    keys = (
        'D_young', 'B_young', 'N_young', 'Bc_young', 's2_young',
        'D_old', 'B_old', 'N_old', 'Bc_old', 's2_old',
        'KL_obs_young', 'KL_mu_young', 'I_young', 'H_within_young', 'H_mu_young',
        'KL_obs_old', 'KL_mu_old', 'I_old', 'H_within_old', 'H_mu_old',
    )
    sums = {k: np.zeros((n_rep, n_cols), dtype=np.float64) for k in keys}
    max_quad_res = 0.0
    max_kl_res = 0.0

    def _accum_one(
        row_idx: int,
        P_r: np.ndarray,
        P_y: np.ndarray,
        P_o: np.ndarray,
        nr_c: int,
        ny_c: int,
        no_c: int,
        W_chunk: np.ndarray,
        check_id: bool,
    ) -> None:
        nonlocal max_quad_res, max_kl_res
        q = P_r.mean(axis=0)
        q2 = (P_r * P_r).mean(axis=0)
        s2_r = np.maximum(q2 - q * q, 0.0) * (nr_c / (nr_c - 1.0))

        my1 = P_y.mean(axis=0)
        my2 = (P_y * P_y).mean(axis=0)
        Ny = np.maximum(my2 - my1 * my1, 0.0)
        By = (my1 - q) ** 2
        Dy = my2 - 2.0 * q * my1 + q * q
        s2_y = Ny * (ny_c / (ny_c - 1.0))
        Bcy = By - s2_y / ny_c - s2_r / nr_c

        mo1 = P_o.mean(axis=0)
        mo2 = (P_o * P_o).mean(axis=0)
        No = np.maximum(mo2 - mo1 * mo1, 0.0)
        Bo = (mo1 - q) ** 2
        Do = mo2 - 2.0 * q * mo1 + q * q
        s2_o = No * (no_c / (no_c - 1.0))
        Bco = Bo - s2_o / no_c - s2_r / nr_c

        P_rc = np.clip(P_r, epsilon, 1.0 - epsilon)
        P_yc = np.clip(P_y, epsilon, 1.0 - epsilon)
        P_oc = np.clip(P_o, epsilon, 1.0 - epsilon)
        qc = P_rc.mean(axis=0)

        myc = P_yc.mean(axis=0)
        hyc = _h(P_yc).mean(axis=0)
        H_mu_y = _h(np.clip(myc, epsilon, 1.0 - epsilon))
        I_y = H_mu_y - hyc
        bce_y = -(xlogy(myc, qc) + xlogy(1.0 - myc, 1.0 - qc)) / LN2
        KL_obs_y = bce_y - hyc
        KL_mu_y = bce_y - H_mu_y

        moc = P_oc.mean(axis=0)
        hoc = _h(P_oc).mean(axis=0)
        H_mu_o = _h(np.clip(moc, epsilon, 1.0 - epsilon))
        I_o = H_mu_o - hoc
        bce_o = -(xlogy(moc, qc) + xlogy(1.0 - moc, 1.0 - qc)) / LN2
        KL_obs_o = bce_o - hoc
        KL_mu_o = bce_o - H_mu_o

        if check_id:
            qr = max(float(np.max(np.abs(Dy - (By + Ny)))), float(np.max(np.abs(Do - (Bo + No)))))
            kr = max(
                float(np.max(np.abs(KL_obs_y - (KL_mu_y + I_y)))),
                float(np.max(np.abs(KL_obs_o - (KL_mu_o + I_o)))),
            )
            if qr > max_quad_res:
                max_quad_res = qr
            if kr > max_kl_res:
                max_kl_res = kr

        sums['D_young'][row_idx] += Dy @ W_chunk
        sums['B_young'][row_idx] += By @ W_chunk
        sums['N_young'][row_idx] += Ny @ W_chunk
        sums['Bc_young'][row_idx] += Bcy @ W_chunk
        sums['s2_young'][row_idx] += s2_y @ W_chunk
        sums['D_old'][row_idx] += Do @ W_chunk
        sums['B_old'][row_idx] += Bo @ W_chunk
        sums['N_old'][row_idx] += No @ W_chunk
        sums['Bc_old'][row_idx] += Bco @ W_chunk
        sums['s2_old'][row_idx] += s2_o @ W_chunk
        sums['KL_obs_young'][row_idx] += KL_obs_y @ W_chunk
        sums['KL_mu_young'][row_idx] += KL_mu_y @ W_chunk
        sums['I_young'][row_idx] += I_y @ W_chunk
        sums['H_within_young'][row_idx] += hyc @ W_chunk
        sums['H_mu_young'][row_idx] += H_mu_y @ W_chunk
        sums['KL_obs_old'][row_idx] += KL_obs_o @ W_chunk
        sums['KL_mu_old'][row_idx] += KL_mu_o @ W_chunk
        sums['I_old'][row_idx] += I_o @ W_chunk
        sums['H_within_old'][row_idx] += hoc @ W_chunk
        sums['H_mu_old'][row_idx] += H_mu_o @ W_chunk

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        W_chunk = W_mat[start:end]
        if not np.any(W_chunk):
            continue
        b_chunk = np.asarray(beta[clean_idx, start:end], dtype=np.float64)
        _check_unit_probs(b_chunk, 'Band contrast (refit jackknife)')
        L_chunk = logit(b_chunk, eps=epsilon)

        # Row 0: full sample
        coef_0 = T_full @ L_chunk
        alpha_0 = coef_0[:3]
        theta_0 = coef_0[3:]
        band_means_0 = alpha_0 + (z_star @ theta_0)[None, :]
        resid_0 = L_chunk - alpha_0[g_all] - Z @ theta_0
        P_0 = expit(band_means_0[g_all] + kappa_full[:, None] * resid_0)
        _accum_one(0, P_0[:nr], P_0[nr:nr + ny], P_0[nr + ny:], nr, ny, no, W_chunk, check_id=True)

        # Rows 1..n_clean: leave-one-donor-out deletions
        for k_del, plan in enumerate(del_plans):
            row_idx = k_del + 1
            u = plan['u']
            g_u = plan['g_u']
            if plan['mode'] == 'fast':
                e_i = resid_0[plan['del_row']]
                coef_i = coef_0 - plan['delta_coef'][:, None] * e_i[None, :]
                alpha_i = coef_i[:3]
                theta_i = coef_i[3:]
                band_means_i = alpha_i + (z_star @ theta_i)[None, :]
                resid_i = resid_0[u] + plan['h_col'][:, None] * e_i[None, :]
                P_u = expit(band_means_i[g_u] + plan['kappa_u'][:, None] * resid_i)
            else:
                L_u = L_chunk[u]
                T_b = plan['T']
                if T_b is not None:
                    coef_b = T_b @ L_u
                    alpha_b = coef_b[:3]
                    theta_b = coef_b[3:]
                    band_means_b = alpha_b + (plan['z_star_b'] @ theta_b)[None, :]
                    resid_b = L_u - alpha_b[g_u] - plan['Z_b'] @ theta_b
                    P_u = expit(band_means_b[g_u] + plan['kappa_u'][:, None] * resid_b)
                else:
                    P_u = expit(L_u)
            _accum_one(
                row_idx,
                P_u[plan['mr']], P_u[plan['my']], P_u[plan['mo']],
                plan['nr_i'], plan['ny_i'], plan['no_i'],
                W_chunk, check_id=False,
            )

    means = {
        name: {k: sums[k][:, col_i] for k in keys}
        for col_i, name in enumerate(col_names)
    }
    diag: dict[str, object] = {
        'max_quadratic_residual': max_quad_res,
        'max_kl_residual': max_kl_res,
        'jackknife': {
            'enabled': True,
            'refit_covariates': True,
            'n_deletions': int(n_clean),
            'n_fast_sherman_morrison': int(n_fast),
            'n_fallback_reselect': int(n_fallback),
            'mean_covariate_columns_refit': round(float(np.mean(col_counts)), 3) if col_counts else 0.0,
            'min_covariate_columns_refit': int(min(col_counts)) if col_counts else 0,
        },
    }
    return means, diag


def _accumulate_band_moments_refit_covariates(
    beta: np.ndarray,
    clean_idx: np.ndarray,
    nr: int,
    ny: int,
    no: int,
    G: np.ndarray,
    Z: np.ndarray,
    z_star: np.ndarray,
    groups: dict[str, np.ndarray],
    c_ref: np.ndarray,
    c_y: np.ndarray,
    c_o: np.ndarray,
    *,
    correct_dispersion_shrinkage: bool = True,
    min_band_df: float = 1.0,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object]]:
    """Back-compat wrapper delegating region groups to ``accumulate_weighted_band_moments_refit_covariates``."""
    reg_names, W_mat = _weights_matrix_from_groups(beta.shape[1], groups)
    return accumulate_weighted_band_moments_refit_covariates(
        beta, clean_idx, nr, ny, no, G, Z, z_star, reg_names, W_mat, c_ref, c_y, c_o,
        correct_dispersion_shrinkage=correct_dispersion_shrinkage,
        min_band_df=min_band_df,
        epsilon=epsilon,
        chunk_size=chunk_size,
    )


def band_contrast_bootstrap(
    beta: np.ndarray,
    ref_idx: np.ndarray,
    young_idx: np.ndarray,
    old_idx: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    contrast_name: str = 'band_contrast',
    samples: pd.DataFrame | None = None,
    covariates: tuple[str, ...] | list[str] = (),
    categorical: tuple[str, ...] | list[str] = (),
    min_band_n: int = 2,
    min_band_df: float = 1.0,
    correct_dispersion_shrinkage: bool = True,
    refit_covariates_in_bootstrap: bool = True,
    inference_method: str = 'auto',
    record_bootstrap_comparison: bool = False,
    epsilon: float = 1e-6,
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Framework Band Contrast with delete-one-donor jackknife or stratified donor bootstrap inference.

    ``inference_method`` controls uncertainty estimation:
      - ``'jackknife'``: Stratified delete-one-donor jackknife (normal 95% CI) refitting ``(alpha_hat, theta_hat)``
        and dispersion-shrinkage ``kappa_g`` on every deletion when covariates are supplied (eliminates multinomial
        duplicate-collision SE inflation on quadratic estimands at small ``n``). Requires ``min(n_ref, n_young, n_old) >= 3``.
      - ``'bootstrap'``: Stratified donor bootstrap (bias-centered 95% CI), refitting covariates when
        ``refit_covariates_in_bootstrap=True``.
      - ``'auto'``: Uses ``'jackknife'`` when ``min(n_ref, n_young, n_old) >= 3`` (falling back to ``'bootstrap'``
        only when a band has exactly 2 donors).

    When ``record_bootstrap_comparison=True`` and ``inference_method != 'bootstrap'``, also evaluates standard
    stratified donor bootstrap CIs on the same (standardized) betas and emits ``ci_low_bootstrap``,
    ``ci_high_bootstrap``, and ``boot_se_bootstrap`` columns for Guardrail #13 side-by-side verdict audits.
    """
    if inference_method not in ('jackknife', 'bootstrap', 'auto'):
        raise ValueError(f"inference_method must be 'jackknife', 'bootstrap', or 'auto'; got {inference_method!r}")

    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    young_idx = np.asarray(young_idx, dtype=np.int64)
    old_idx = np.asarray(old_idx, dtype=np.int64)
    if set(ref_idx.tolist()) & (set(young_idx.tolist()) | set(old_idx.tolist())):
        raise ValueError('Reference donors must be disjoint from evaluation bands')
    if set(young_idx.tolist()) & set(old_idx.tolist()):
        raise ValueError('Young and old evaluation bands must be disjoint')

    prep = _prepare_band_covariate_design(
        ref_idx, young_idx, old_idx, samples,
        covariates=covariates, categorical=categorical,
        min_band_n=min_band_n, min_band_df=min_band_df,
        correct_dispersion_shrinkage=correct_dispersion_shrinkage,
    )
    cov_meta = dict(prep['meta'])
    nr = len(prep['ref_clean'])
    ny = len(prep['young_clean'])
    no = len(prep['old_clean'])

    method_used = inference_method
    if method_used == 'auto':
        method_used = 'jackknife' if min(nr, ny, no) >= 3 else 'bootstrap'
    if method_used == 'jackknife' and min(nr, ny, no) < 3:
        raise ValueError('Delete-one-donor jackknife requires >= 3 donors in reference, young, and old bands')

    reg_names, W_mat = _weights_matrix_from_groups(beta.shape[1], groups)
    did_refit = False
    boot_comp_means: dict[str, dict[str, np.ndarray]] | None = None

    if method_used == 'jackknife':
        if prep['has_covariates']:
            did_refit = True
            cov_meta['logit_eps'] = float(epsilon)
            means, residuals = accumulate_weighted_band_moments_refit_jackknife(
                beta, prep['clean_idx'], nr, ny, no,
                prep['G'], prep['Z'], prep['z_star'],
                reg_names, W_mat,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
                min_band_df=min_band_df,
                epsilon=epsilon,
                chunk_size=chunk_size,
            )
        else:
            means, residuals = accumulate_weighted_band_moments_jackknife(
                beta, prep['ref_clean'], prep['young_clean'], prep['old_clean'],
                reg_names, W_mat, epsilon=epsilon, chunk_size=chunk_size,
            )
        residuals['bootstrap_refit'] = {'enabled': False}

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
            boot_comp_means, _ = _accumulate_band_moments(
                beta_cmp, r_cmp, y_cmp, o_cmp, groups, w_r_c, w_y_c, w_o_c,
                epsilon=epsilon, chunk_size=chunk_size,
            )
    else:
        rng = np.random.default_rng(seed)
        c_ref = _boot_counts(nr, n_boot, rng)
        c_y = _boot_counts(ny, n_boot, rng)
        c_o = _boot_counts(no, n_boot, rng)

        did_refit = bool(prep['has_covariates'] and refit_covariates_in_bootstrap)
        if did_refit:
            cov_meta['logit_eps'] = float(epsilon)
            means, residuals = accumulate_weighted_band_moments_refit_covariates(
                beta, prep['clean_idx'], nr, ny, no,
                prep['G'], prep['Z'], prep['z_star'],
                reg_names, W_mat, c_ref, c_y, c_o,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
                min_band_df=min_band_df,
                epsilon=epsilon,
                chunk_size=chunk_size,
            )
        else:
            beta_use, r_use, y_use, o_use, cov_meta = covariate_standardize_band_betas(
                beta, ref_idx, young_idx, old_idx, samples,
                covariates=covariates, categorical=categorical,
                logit_eps=epsilon, chunk_size=chunk_size,
                min_band_n=min_band_n, min_band_df=min_band_df,
                correct_dispersion_shrinkage=correct_dispersion_shrinkage,
            )
            w_ref = c_ref.astype(np.float64) / float(nr)
            w_y = c_y.astype(np.float64) / float(ny)
            w_o = c_o.astype(np.float64) / float(no)
            means, residuals = _accumulate_band_moments(
                beta_use, r_use, y_use, o_use, groups, w_ref, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size
            )
            residuals['bootstrap_refit'] = {'enabled': False}

    if residuals['max_quadratic_residual'] > 1e-10 or residuals['max_kl_residual'] > 1e-10:
        raise ValueError(f'Framework identity residual exceeded 1e-10: {residuals}')

    adj_method = str(cov_meta['method'])
    covs_used_str = ','.join(cov_meta['covariates_used']) if cov_meta['covariates_used'] else 'none'
    is_confounded = bool(cov_meta.get('covariate_confounded_with_band', False))
    band_adj = bool(cov_meta.get('band_adjusted', False))
    shrink_corr = bool(cov_meta.get('dispersion_shrinkage_corrected', False))
    if method_used == 'jackknife':
        if prep['has_covariates']:
            shrink_tag = ', dispersion-shrinkage corrected' if shrink_corr else ', dispersion-shrinkage uncorrected'
            conf_tag = '; covariate_confounded_with_band (not counted as adjusted)' if is_confounded else ''
            unc_label = f'bias-corrected refit-theta_hat delete-one-donor jackknife normal CI (logit-scale covariate standardized{shrink_tag}){conf_tag}'
        elif is_confounded:
            unc_label = 'bias-corrected delete-one-donor jackknife normal CI (unadjusted; covariate_confounded_with_band)'
        else:
            unc_label = 'bias-corrected stratified delete-one-donor jackknife normal CI across reference, young, and old bands'
    elif prep['has_covariates']:
        boot_kind = 'refit-theta_hat' if did_refit else 'conditional-on-theta_hat'
        shrink_tag = ', dispersion-shrinkage corrected' if shrink_corr else ', dispersion-shrinkage uncorrected'
        conf_tag = '; covariate_confounded_with_band (not counted as adjusted)' if is_confounded else ''
        unc_label = f'{boot_kind} stratified donor bootstrap (logit-scale covariate standardized{shrink_tag}){conf_tag}'
    elif is_confounded:
        unc_label = 'stratified donor bootstrap (unadjusted; covariate_confounded_with_band)'
    else:
        unc_label = 'stratified donor bootstrap resampling reference, young, and old bands'

    rows = []
    max_jbc_quad_res = 0.0
    max_jbc_kl_res = 0.0
    for region, m in means.items():
        derived = _derived_contrast_series(m)
        derived_boot = _derived_contrast_series(boot_comp_means[region]) if boot_comp_means is not None else None
        n_cpg = int(len(groups[region]))

        jbc_additive: dict[str, tuple[float, float, float, float]] = {}
        jbc_ratios: dict[str, float] = {}
        if method_used == 'jackknife':
            for metric, arr in derived.items():
                if metric not in _BAND_RATIO_AND_DB_METRICS:
                    jbc_additive[metric] = summarize_jackknife(arr, nr, ny, no, bias_correct=True)
            jbc_comp = {k: v[0] for k, v in jbc_additive.items()}
            jbc_ratios = _ratios_and_db_from_components(jbc_comp)

            # Verify exact linear identities on JBC-corrected additive components (< 1e-12)
            h_mu_y_jbc = summarize_jackknife(m['H_mu_young'], nr, ny, no, bias_correct=True)[0]
            h_mu_o_jbc = summarize_jackknife(m['H_mu_old'], nr, ny, no, bias_correct=True)[0]
            q_checks = [
                abs(jbc_comp['D_young'] - (jbc_comp['B_young'] + jbc_comp['N_young'])),
                abs(jbc_comp['D_old'] - (jbc_comp['B_old'] + jbc_comp['N_old'])),
                abs(jbc_comp['delta_D'] - (jbc_comp['D_old'] - jbc_comp['D_young'])),
                abs(jbc_comp['delta_D'] - (jbc_comp['delta_B'] + jbc_comp['delta_N'])),
                abs(jbc_comp['delta_D'] - (jbc_comp['delta_Bc'] + jbc_comp['delta_s2'])),
            ]
            if np.isfinite(jbc_ratios['dispersion_share_delta']) and np.isfinite(jbc_ratios['drift_share_delta']):
                q_checks.append(abs((jbc_ratios['dispersion_share_delta'] + jbc_ratios['drift_share_delta']) - 1.0))
            k_checks = [
                abs(jbc_comp['KL_obs_young'] - (jbc_comp['KL_mu_young'] + jbc_comp['I_young'])),
                abs(jbc_comp['KL_obs_old'] - (jbc_comp['KL_mu_old'] + jbc_comp['I_old'])),
                abs(jbc_comp['delta_KL_obs'] - (jbc_comp['delta_KL_mu'] + jbc_comp['delta_I'])),
                abs(h_mu_y_jbc - (jbc_comp['H_within_young'] + jbc_comp['I_young'])),
                abs(h_mu_o_jbc - (jbc_comp['H_within_old'] + jbc_comp['I_old'])),
            ]
            qr_jbc = max(float(v) for v in q_checks)
            kr_jbc = max(float(v) for v in k_checks)
            if qr_jbc > max_jbc_quad_res:
                max_jbc_quad_res = qr_jbc
            if kr_jbc > max_jbc_kl_res:
                max_jbc_kl_res = kr_jbc

        for metric, arr in derived.items():
            plugin_val = float(arr[0])
            if method_used == 'jackknife':
                if metric in _BAND_RATIO_AND_DB_METRICS:
                    point, se, lo, hi = summarize_jackknife(
                        arr, nr, ny, no, bias_correct=False, center=jbc_ratios[metric],
                    )
                else:
                    point, se, lo, hi = jbc_additive[metric]
            else:
                point, se, lo, hi = _summarize_boot(arr)
            row = {
                'contrast': contrast_name,
                'region': region,
                'metric': metric,
                'n_cpg': n_cpg,
                'n_ref': int(nr),
                'n_young': int(ny),
                'n_old': int(no),
                'n_boot': int(n_boot) if method_used == 'bootstrap' else 0,
                'n_jack': int(nr + ny + no) if method_used == 'jackknife' else 0,
                'seed': int(seed),
                'estimate': point,
                'estimate_plugin': plugin_val,
                'boot_se': se,
                'ci_low': lo,
                'ci_high': hi,
                'inference_method': method_used,
                'adjustment_method': adj_method,
                'covariates_adjusted': covs_used_str,
                'covariate_confounded_with_band': is_confounded,
                'band_adjusted': band_adj,
                'dispersion_shrinkage_corrected': shrink_corr,
                'uncertainty': unc_label,
            }
            if derived_boot is not None:
                _, b_se, b_lo, b_hi = _summarize_boot(derived_boot[metric])
                row['boot_se_bootstrap'] = b_se
                row['ci_low_bootstrap'] = b_lo
                row['ci_high_bootstrap'] = b_hi
            rows.append(row)

    if method_used == 'jackknife' and (max_jbc_quad_res > 1e-12 or max_jbc_kl_res > 1e-12):
        raise ValueError(
            f'Jackknife bias-corrected identity residual exceeded 1e-12: '
            f'quad={max_jbc_quad_res:.3e}, kl={max_jbc_kl_res:.3e}'
        )
    diag: dict[str, object] = {
        **residuals,
        'max_jbc_quadratic_residual': max_jbc_quad_res,
        'max_jbc_kl_residual': max_jbc_kl_res,
        'jackknife_bias_corrected': bool(method_used == 'jackknife'),
        'inference_method': method_used,
        'covariate_adjustment': cov_meta,
    }
    return pd.DataFrame(rows), diag


def direct_regional_contrasts(
    sample_metrics: pd.DataFrame,
    molecular_metrics: pd.DataFrame,
    metadata: pd.DataFrame,
    pairs: list[tuple[str, str]],
    *,
    covariates: tuple[str, ...] = (),
    categorical: tuple[str, ...] = (),
    outcomes: tuple[str, ...] = DEFAULT_REGIONAL_OUTCOMES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Direct statistical contrasts of regional slopes via per-donor difference regression (HC3 + BH)."""
    table = sample_metrics.copy()
    if molecular_metrics is not None and not molecular_metrics.empty:
        mol = molecular_metrics[molecular_metrics['reference_state'].eq('All')]
        table = table.merge(
            mol[['sample_id', 'region', 'mean_mismatch', 'across_cpg_error_variance']],
            on=['sample_id', 'region'],
            how='left',
            validate='one_to_one',
        )
    available_regions = set(table['region'].unique())
    available_outcomes = [o for o in outcomes if o in table.columns]
    diff_rows = []
    skips = []
    for reg_a, reg_b in pairs:
        label = f'{reg_a}_minus_{reg_b}'
        if reg_a not in available_regions or reg_b not in available_regions:
            skips.append({'contrast': label, 'region_a': reg_a, 'region_b': reg_b, 'reason': 'region absent'})
            continue
        ta = table[table['region'].eq(reg_a)].set_index('sample_id')
        tb = table[table['region'].eq(reg_b)].set_index('sample_id')
        shared = ta.index.intersection(tb.index)
        if len(shared) < 3:
            skips.append({'contrast': label, 'region_a': reg_a, 'region_b': reg_b, 'reason': 'insufficient shared donors'})
            continue
        sub = pd.DataFrame({'sample_id': shared, 'region': label})
        for col in available_outcomes:
            sub[col] = ta.loc[shared, col].to_numpy(np.float64) - tb.loc[shared, col].to_numpy(np.float64)
        diff_rows.append(sub)
    if not diff_rows:
        return pd.DataFrame(), pd.DataFrame(skips)
    diff_table = pd.concat(diff_rows, ignore_index=True)
    res, reg_skips = regress(
        diff_table, metadata, covariates=covariates, categorical=categorical, outcomes=tuple(available_outcomes)
    )
    if not res.empty:
        res = res.rename(columns={'region': 'contrast'})
        split = res['contrast'].str.split('_minus_', n=1, expand=True)
        res.insert(1, 'region_a', split[0])
        res.insert(2, 'region_b', split[1])
    if not reg_skips.empty:
        reg_skips = reg_skips.rename(columns={'region': 'contrast'})
        skips_df = pd.concat([pd.DataFrame(skips), reg_skips], ignore_index=True)
    else:
        skips_df = pd.DataFrame(skips)
    return res, skips_df


def paired_population_contrast(
    sample_metrics_a: pd.DataFrame,
    meta_a: pd.DataFrame,
    sample_metrics_b: pd.DataFrame,
    meta_b: pd.DataFrame,
    *,
    name_a: str,
    name_b: str,
    covariates: tuple[str, ...] = (),
    categorical: tuple[str, ...] = (),
    outcomes: tuple[str, ...] = ('entropy', 'forward_kl_regularized', 'jsd', 'mae', 'distortion', 'distortion_db'),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Within-donor contrast between two Populations of the same dataset aligned by replicate_id.

    Asserts identical donor time (and matching covariates) across both populations.
    Returns ``(level_contrasts, slope_contrasts, slope_skips)``.
    """
    ma = meta_a.copy()
    mb = meta_b.copy()
    if ma['replicate_id'].duplicated().any() or mb['replicate_id'].duplicated().any():
        raise ValueError('Paired Population Contrast requires unique replicate_id within each Population')
    ma['__sample_id__'] = ma.index.astype(str)
    mb['__sample_id__'] = mb.index.astype(str)
    ma_r = ma.set_index(ma['replicate_id'].astype(str))
    mb_r = mb.set_index(mb['replicate_id'].astype(str))
    shared_rids = ma_r.index.intersection(mb_r.index)
    if len(shared_rids) < 3:
        raise ValueError(f'Need >= 3 paired donors across {name_a} and {name_b}; found {len(shared_rids)}')

    # Assert identical donor time and shared covariates
    if not np.allclose(
        pd.to_numeric(ma_r.loc[shared_rids, 'time']).to_numpy(float),
        pd.to_numeric(mb_r.loc[shared_rids, 'time']).to_numpy(float),
        equal_nan=False,
    ):
        raise ValueError(f'Paired donors have conflicting time values between {name_a} and {name_b}')
    for c in covariates:
        if c in ma_r.columns and c in mb_r.columns:
            if not (ma_r.loc[shared_rids, c].astype(str) == mb_r.loc[shared_rids, c].astype(str)).all():
                raise ValueError(f'Paired donors have conflicting covariate {c!r} between {name_a} and {name_b}')

    paired_meta = ma_r.loc[shared_rids].copy()
    paired_meta.index.name = 'sample_id'
    sid_a = ma_r.loc[shared_rids, '__sample_id__'].to_numpy()
    sid_b = mb_r.loc[shared_rids, '__sample_id__'].to_numpy()

    regions = sorted(set(sample_metrics_a['region'].unique()) & set(sample_metrics_b['region'].unique()))
    avail_outcomes = [o for o in outcomes if o in sample_metrics_a.columns and o in sample_metrics_b.columns]

    level_rows = []
    diff_frames = []
    for region in regions:
        ta = sample_metrics_a[sample_metrics_a['region'].eq(region)].set_index('sample_id')
        tb = sample_metrics_b[sample_metrics_b['region'].eq(region)].set_index('sample_id')
        sub = pd.DataFrame({'sample_id': shared_rids, 'region': region})
        for col in avail_outcomes:
            va = ta.loc[sid_a, col].to_numpy(np.float64)
            vb = tb.loc[sid_b, col].to_numpy(np.float64)
            # paired_contrast(control, treated) computes mean(treated - control); pass (b, a) for a - b
            delta, lo, hi, n = paired_contrast(vb, va)
            level_rows.append({
                'population_a': name_a,
                'population_b': name_b,
                'region': region,
                'outcome': col,
                'n_pairs': int(n),
                'mean_a': float(np.mean(va)),
                'mean_b': float(np.mean(vb)),
                'diff_a_minus_b': delta,
                'ci_low': lo,
                'ci_high': hi,
                'n_a_gt_b': int((va > vb).sum()),
                'n_a_lt_b': int((va < vb).sum()),
            })
            sub[col] = va - vb
        diff_frames.append(sub)

    diff_table = pd.concat(diff_frames, ignore_index=True)
    slope_res, slope_skips = regress(
        diff_table, paired_meta, covariates=covariates, categorical=categorical, outcomes=tuple(avail_outcomes)
    )
    if not slope_res.empty:
        slope_res.insert(0, 'population_a', name_a)
        slope_res.insert(1, 'population_b', name_b)
    return pd.DataFrame(level_rows), slope_res, slope_skips


def paired_band_contrast_bootstrap(
    beta_a: np.ndarray,
    beta_b: np.ndarray,
    ref_a: np.ndarray,
    ref_b: np.ndarray,
    young_a: np.ndarray,
    young_b: np.ndarray,
    old_a: np.ndarray,
    old_b: np.ndarray,
    groups_a: dict[str, np.ndarray],
    groups_b: dict[str, np.ndarray],
    *,
    name_a: str,
    name_b: str,
    contrast_name: str = 'mesa_band',
    paired_reference: bool = False,
    epsilon: float = 1e-6,
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> pd.DataFrame:
    """Paired-donor bootstrap difference (pop_a - pop_b) of Band Contrasts using shared donor draws."""
    if len(young_a) != len(young_b) or len(old_a) != len(old_b):
        raise ValueError('Paired band contrast requires identically ordered paired young and old donor indices')
    rng = np.random.default_rng(seed)
    if paired_reference:
        if len(ref_a) != len(ref_b):
            raise ValueError('paired_reference=True requires identically ordered paired reference indices')
        w_ra = _boot_weights(len(ref_a), n_boot, rng)
        w_rb = w_ra
    else:
        w_ra = _boot_weights(len(ref_a), n_boot, rng)
        w_rb = _boot_weights(len(ref_b), n_boot, rng)
    w_y = _boot_weights(len(young_a), n_boot, rng)
    w_o = _boot_weights(len(old_a), n_boot, rng)

    shared_regions = [r for r in groups_a if r in groups_b]
    ga = {r: groups_a[r] for r in shared_regions}
    gb = {r: groups_b[r] for r in shared_regions}
    means_a, _ = _accumulate_band_moments(beta_a, ref_a, young_a, old_a, ga, w_ra, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size)
    means_b, _ = _accumulate_band_moments(beta_b, ref_b, young_b, old_b, gb, w_rb, w_y, w_o, epsilon=epsilon, chunk_size=chunk_size)

    rows = []
    for region in shared_regions:
        da = _derived_contrast_series(means_a[region])
        db = _derived_contrast_series(means_b[region])
        for metric in ('delta_D', 'L_D_db', 'delta_Bc', 'delta_s2', 'L_N_db', 'delta_I', 'delta_H_within'):
            diff = da[metric] - db[metric]
            point, se, lo, hi = _summarize_boot(diff)
            rows.append({
                'contrast': contrast_name,
                'population_a': name_a,
                'population_b': name_b,
                'region': region,
                'metric': metric,
                'n_young_pairs': int(len(young_a)),
                'n_old_pairs': int(len(old_a)),
                'n_boot': int(n_boot),
                'seed': int(seed),
                'est_a': float(da[metric][0]),
                'est_b': float(db[metric][0]),
                'diff_a_minus_b': point,
                'boot_se': se,
                'ci_low': lo,
                'ci_high': hi,
            })
    return pd.DataFrame(rows)


MESA_BAND_SPAN_YEARS = 19.2  # Mean age gap between MESA 65-74 (68.7 y) and 45-54 (49.5 y = ref) bands
C5_NOT_STABLE_NI_MARGIN_MESA_1E5 = 10.0  # Non-inferiority margin (1e-5 beta^2 at MESA 19.2-yr span); amended after results were seen (post hoc; Guardrail #13)
C5_NOT_STABLE_RULE_STATUS = 'amended after results were seen (post hoc)'

# Canonical span-scaling law per MESA benchmark estimand:
#   - quadratic: Delta B_c = (mu(t_o) - q)^2 - (mu(t_y) - q)^2 ~ r^2 * [(t_o - t_ref)^2 - (t_y - t_ref)^2]
#   - linear:    Delta s^2 (diffusive/additive variance accumulation s^2(t) = s^2_0 + D_diff * t) and Delta I
#   - composite: Delta D = Delta B_c + Delta s^2 (sum of quadratically scaled B_c and linearly scaled s^2)
ESTIMAND_SPAN_SCALING: dict[str, str] = {
    'dBc': 'quadratic',
    'hannum': 'quadratic',
    'horvath': 'quadratic',
    'ds2': 'linear',
    'dI': 'linear',
    'prc2_esc': 'linear',
    'biv_esc': 'linear',
    'identity': 'linear',
    'tssa': 'linear',
    'enh': 'linear',
    'tx': 'linear',
    'dD': 'composite',
}

# Delta s^2-type estimands whose primary span scaling assumes linear diffusive variance growth
# (or composite quad Bc + linear s^2 for dD), evaluated under quadratic scaling as a sensitivity check.
DELTA_S2_SCALING_SENSITIVITY_ESTIMANDS: frozenset[str] = frozenset({
    'ds2',
    'dI',
    'dD',
    'prc2_esc',
    'biv_esc',
    'identity',
    'tssa',
    'enh',
    'tx',
})


def span_scaling_factor(
    cohort_span_years: float | None,
    *,
    scaling: str = 'linear',
    reference_span_years: float = MESA_BAND_SPAN_YEARS,
    ref_age_mean: float | None = None,
    young_age_mean: float | None = None,
    old_age_mean: float | None = None,
    mesa_young_offset_years: float = 0.0,
) -> float:
    """Compute the span-scaling multiplier for an age-band contrast benchmark relative to MESA.

    Mathematical scaling laws:
      - ``scaling='linear'`` (``Delta s^2``, ``Delta I`` under diffusive variance accumulation ``s^2(t) = s^2_0 + D_diff * t``):
        scales as ``cohort_span_years / reference_span_years``. (Note: if between-donor dispersion were purely from
        heterogeneous linear donor slopes ``r_i (t - t_ref)`` rather than diffusive increments, ``Delta s^2`` would grow
        quadratically; ITOA models diffusive variance growth linearly and systematic drift quadratically.)
      - ``scaling='quadratic'`` (``Delta B_c`` and clock ``delta_Bc`` excesses): under constant linear mean drift
        ``mu(t) - q = r * (t - t_ref)``, ``B_c(t) = r^2 * (t - t_ref)^2``, so
        ``Delta B_c = r^2 * [(t_old - t_ref)^2 - (t_young - t_ref)^2]``.
        When ``ref_age_mean``, ``young_age_mean``, and ``old_age_mean`` are provided with
        ``old_age_mean > young_age_mean >= ref_age_mean``, returns
        ``((old - ref)^2 - (young - ref)^2) / ((mesa_young_offset + reference_span)^2 - mesa_young_offset^2)``,
        which reduces identically to ``(cohort_span_years / reference_span_years)^2`` when ``young == ref`` (as in MESA).
        When age means are omitted, uses ``(cohort_span_years / reference_span_years)^2``.
      - ``scaling='none'``: returns ``1.0`` (ratios, decibels, per-decade slopes, or zero crossing ``q*``).
    """
    if scaling == 'none':
        return 1.0
    if scaling not in ('linear', 'quadratic'):
        raise ValueError(f"Unsupported span scaling mode {scaling!r}; expected 'linear', 'quadratic', or 'none'")
    ref_span = float(reference_span_years)
    if ref_span <= 0.0 or not np.isfinite(ref_span):
        raise ValueError(f'reference_span_years must be positive and finite; got {reference_span_years}')

    if scaling == 'linear':
        if cohort_span_years is None or not np.isfinite(float(cohort_span_years)) or float(cohort_span_years) <= 0.0:
            return 1.0
        return float(cohort_span_years) / ref_span

    # Quadratic scaling for Delta B_c
    mesa_denom = (float(mesa_young_offset_years) + ref_span) ** 2 - float(mesa_young_offset_years) ** 2
    if (
        ref_age_mean is not None
        and young_age_mean is not None
        and old_age_mean is not None
        and all(np.isfinite(float(v)) for v in (ref_age_mean, young_age_mean, old_age_mean))
    ):
        tr, ty, to = float(ref_age_mean), float(young_age_mean), float(old_age_mean)
        if to > ty >= tr:
            a_y = ty - tr
            a_o = to - tr
            return (a_o * a_o - a_y * a_y) / mesa_denom
    if cohort_span_years is None or not np.isfinite(float(cohort_span_years)) or float(cohort_span_years) <= 0.0:
        return 1.0
    return (float(cohort_span_years) / ref_span) ** 2


def scale_benchmark_for_span(
    benchmark_estimate: float,
    cohort_span_years: float | None,
    *,
    scaling: str = 'linear',
    reference_span_years: float = MESA_BAND_SPAN_YEARS,
    ref_age_mean: float | None = None,
    young_age_mean: float | None = None,
    old_age_mean: float | None = None,
) -> float:
    """Scale a MESA age-band benchmark using the estimand's physical span scaling law (linear, quadratic, or none)."""
    if benchmark_estimate is None or not np.isfinite(float(benchmark_estimate)):
        return float('nan')
    factor = span_scaling_factor(
        cohort_span_years,
        scaling=scaling,
        reference_span_years=reference_span_years,
        ref_age_mean=ref_age_mean,
        young_age_mean=young_age_mean,
        old_age_mean=old_age_mean,
    )
    return float(benchmark_estimate) * factor


def scale_composite_dD_benchmark(
    dBc_benchmark: float,
    ds2_benchmark: float,
    cohort_span_years: float | None,
    *,
    reference_span_years: float = MESA_BAND_SPAN_YEARS,
    ref_age_mean: float | None = None,
    young_age_mean: float | None = None,
    old_age_mean: float | None = None,
) -> float:
    """Scale total departure ``Delta D = Delta B_c + Delta s^2`` consistently as quadratic ``Delta B_c`` + linear ``Delta s^2``.

    Preserves the exact identity ``bench(Delta D) == bench(Delta B_c) + bench(Delta s^2)`` at every cohort span and
    reference offset.
    """
    bc_s = scale_benchmark_for_span(
        dBc_benchmark, cohort_span_years,
        scaling='quadratic', reference_span_years=reference_span_years,
        ref_age_mean=ref_age_mean, young_age_mean=young_age_mean, old_age_mean=old_age_mean,
    )
    s2_s = scale_benchmark_for_span(
        ds2_benchmark, cohort_span_years,
        scaling='linear', reference_span_years=reference_span_years,
        ref_age_mean=ref_age_mean, young_age_mean=young_age_mean, old_age_mean=old_age_mean,
    )
    if not (np.isfinite(bc_s) and np.isfinite(s2_s)):
        return float('nan')
    return float(bc_s + s2_s)


def classify_c5_not_stable(
    estimate: float,
    ci_low: float,
    ci_high: float,
    *,
    non_inferiority_margin: float = C5_NOT_STABLE_NI_MARGIN_MESA_1E5,
) -> str:
    """Four-state non-inferiority classifier for secondary claim ``C5_not_stable`` (``ID_lineage delta_Bc``).

    **Guardrail #13 provenance**: The ``10.0 × 10⁻⁵ β²`` non-inferiority margin (at MESA's 19.2-yr span, scaled
    quadratically) was **amended after results were seen (post hoc)** (ADR-0011) rather than pre-specified,
    replacing the overly lenient legacy rule (``ci_high >= 0 -> replicated``) so wide intervals cannot default to
    ``replicated``:
      - ``not_estimable``: non-finite estimate/CI or non-positive ``non_inferiority_margin``.
      - ``contradicted``: ``ci_high < 0.0`` (entire 95% CI strictly negative — lineage markers ARE more systematically
        stable than matched controls).
      - ``replicated``: ``ci_low > -non_inferiority_margin`` (entire 95% CI lies strictly above the negative
        non-inferiority bound ``-non_inferiority_margin``, either strictly positive or precisely bounded near zero so
        meaningful systematic protection is ruled out).
      - ``uninformative``: ``ci_low <= -non_inferiority_margin`` and ``ci_high >= 0.0`` (interval is too wide to rule
        out substantial systematic stability).
    """
    vals = (estimate, ci_low, ci_high, non_inferiority_margin)
    if any(v is None or not np.isfinite(float(v)) for v in vals):
        return 'not_estimable'
    _, lo, hi, margin = float(estimate), float(ci_low), float(ci_high), float(non_inferiority_margin)
    if margin <= 0.0:
        return 'not_estimable'
    if lo > hi:
        lo, hi = hi, lo
    if hi < 0.0:
        return 'contradicted'
    if lo > -margin:
        return 'replicated'
    return 'uninformative'


def classify_replication(
    estimate: float,
    ci_low: float,
    ci_high: float,
    benchmark_estimate: float,
) -> str:
    """Four-state pre-specified replication classifier (never suppresses nulls or contradictions).

    - ``replicated``: same sign as benchmark AND 95% CI excludes 0.
    - ``contradicted``: opposite sign from benchmark AND 95% CI excludes 0.
    - ``attenuated_or_null``: 95% CI includes 0 AND excludes the benchmark effect.
    - ``uninformative``: 95% CI includes both 0 and the benchmark effect.
    - ``not_estimable``: non-finite estimate or interval.
    """
    vals = (estimate, ci_low, ci_high, benchmark_estimate)
    if any(v is None or not np.isfinite(float(v)) for v in vals):
        return 'not_estimable'
    est, lo, hi, bench = float(estimate), float(ci_low), float(ci_high), float(benchmark_estimate)
    if lo > hi:
        lo, hi = hi, lo
    excludes_zero = (lo > 0.0) or (hi < 0.0)
    if bench == 0.0:
        return 'contradicted' if excludes_zero else 'replicated'
    same_sign = (est * bench) > 0.0
    if excludes_zero:
        return 'replicated' if same_sign else 'contradicted'
    includes_bench = (lo <= bench <= hi)
    return 'uninformative' if includes_bench else 'attenuated_or_null'
