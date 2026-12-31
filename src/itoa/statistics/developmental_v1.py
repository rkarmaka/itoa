"""Pure float64 mathematics for Wave 3A Developmental Remodeling Benchmark (Claim V1; ADR-0007).

Definitions only (zero I/O); every numerical reduction uses float64 with explicit probability boundaries.

Implements:
1. Stage-wise exact quadratic decomposition D = B + N, finite-sample bias-corrected drift
   B_c = B - s^2 / n - s_ref^2 / n_ref, and exact consistently-clipped KL/MI decomposition
   E[KL(p_s || q)] = KL(mu_s || q) + I(M; S) across ordered developmental stages and Chromatin
   Compartments with stratified donor bootstrapping.
2. Out-of-sample reference-split MSE (and KL/MI) splitting the anchor stage deterministically into
   disjoint fit and holdout halves so every stage—including the anchor's held-out donors—is evaluated
   against the exact same fixed reference profile (matching Part I's V1 reference-split MSE test).
3. Reference-direction reversal analysis comparing forward anchoring (earliest developmental stage)
   against reversed anchoring (mature developmental endpoint), verifying that reference-relative
   divergence reverses when the reference endpoint flips.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import spearmanr

from .framework import LN2, _h
from .study_contrasts import (
    _boot_weights,
    _check_unit_probs,
    summarize_boot_centered as _summarize_boot_centered,
)

# Locked Part I MESA monocyte old-band (65-74) total departure D benchmark (CLAIMS_REGISTER_PART_I_SANITIZED.md:100):
# D rises from 9.54e-4 (45-54) to 14.36e-4 (65-74), giving Delta D = +4.82e-4.
MESA_ADULT_AGING_D_BENCHMARK = 14.36e-4
MESA_ADULT_AGING_DELTA_D_BENCHMARK = 4.82e-4


def _validate_stage_indices(
    stage_indices: dict[str, np.ndarray],
    stage_order: list[str],
    ref_stage: str,
    n_samples: int,
) -> dict[str, np.ndarray]:
    if not stage_order:
        raise ValueError('stage_order must be non-empty')
    if ref_stage not in stage_indices:
        raise ValueError(f'ref_stage {ref_stage!r} not found in stage_indices')
    cleaned: dict[str, np.ndarray] = {}
    seen: set[int] = set()
    for s in stage_order:
        if s not in stage_indices:
            raise ValueError(f'stage {s!r} in stage_order missing from stage_indices')
        idx = np.asarray(stage_indices[s], dtype=np.int64)
        if idx.ndim != 1 or idx.size < 2:
            raise ValueError(f'stage {s!r} requires >= 2 donors, got {idx.size}')
        if np.any((idx < 0) | (idx >= n_samples)):
            raise ValueError(f'stage {s!r} contains out-of-range donor index')
        idx_set = set(idx.tolist())
        if len(idx_set) != idx.size:
            raise ValueError(f'stage {s!r} contains duplicate donor indices')
        overlap = seen & idx_set
        if overlap:
            raise ValueError(f'stage {s!r} shares donor index(es) {sorted(overlap)[:5]} with another stage')
        seen |= idx_set
        cleaned[s] = idx
    return cleaned


def stage_decomposition_bootstrap(
    beta: np.ndarray,
    stage_indices: dict[str, np.ndarray],
    stage_order: list[str],
    ref_stage: str,
    groups: dict[str, np.ndarray],
    *,
    epsilon: float = 1e-6,
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute exact stage-wise quadratic and KL/MI decompositions with stratified donor bootstrap.

    Parameters
    ----------
    beta : ndarray of shape (n_samples, n_probes)
        Finite methylation beta probabilities in [0, 1].
    stage_indices : dict[str, ndarray]
        Disjoint 1D integer donor index arrays for each stage.
    stage_order : list[str]
        Ordered stages to evaluate (must include ``ref_stage``).
    ref_stage : str
        Stage serving as the Reference Profile anchor.
    groups : dict[str, ndarray]
        Probe-index groups (e.g., ``{'All': all_idx, 'Active_TSS': ..., ...}``).

    Returns
    -------
    df : DataFrame
        One row per ``(stage, region)`` with point estimates and 95% donor-bootstrap CIs.
    diagnostics : dict[str, float]
        Point-estimate exact identity residuals (``max_quadratic_residual``, ``max_kl_residual``).
    """
    if not 0 < epsilon < 0.5:
        raise ValueError('epsilon must lie in (0, 0.5)')
    if not groups:
        raise ValueError('groups mapping must be non-empty')

    n_samples, n_probes = beta.shape
    cleaned = _validate_stage_indices(stage_indices, stage_order, ref_stage, n_samples)

    reg_names = list(groups.keys())
    n_regions = len(reg_names)
    reg_sizes = np.array([len(groups[r]) for r in reg_names], dtype=np.float64)
    reg_indicator = np.zeros((n_probes, n_regions), dtype=np.float64)
    for col_i, r in enumerate(reg_names):
        ix = np.asarray(groups[r], dtype=np.int64)
        if ix.size == 0:
            raise ValueError(f'Empty probe group {r!r}')
        reg_indicator[ix, col_i] = 1.0

    rng = np.random.default_rng(seed)
    w_by_stage = {s: _boot_weights(len(cleaned[s]), n_boot, rng) for s in stage_order}
    n_rep = n_boot + 1
    ref_idx = cleaned[ref_stage]
    n_ref = len(ref_idx)
    w_ref = w_by_stage[ref_stage]

    metric_keys = ('D', 'B', 'N', 'Bc', 's2', 'KL_obs', 'KL_mu', 'I_exact', 'H_within', 'H_mu')
    sums = {
        s: {k: np.zeros((n_rep, n_regions), dtype=np.float64) for k in metric_keys}
        for s in stage_order
    }
    max_quad_res = 0.0
    max_kl_res = 0.0

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        R_chunk = reg_indicator[start:end]
        P_r = np.asarray(beta[ref_idx, start:end], dtype=np.float64)
        _check_unit_probs(P_r, f'Stage decomposition (reference {ref_stage!r})')

        q = w_ref @ P_r
        q2 = w_ref @ (P_r * P_r)
        N_r = np.maximum(q2 - q * q, 0.0)
        s2_r = N_r * (n_ref / (n_ref - 1.0))

        P_rc = np.clip(P_r, epsilon, 1.0 - epsilon)
        qc = w_ref @ P_rc
        hr_c = w_ref @ _h(P_rc)
        H_q = _h(np.clip(qc, epsilon, 1.0 - epsilon))
        I_r = np.maximum(H_q - hr_c, 0.0)

        for s in stage_order:
            if s == ref_stage:
                # Out-of-sample leave-one-out MSE within the anchor stage:
                # (1/n) sum_i (p_i - q_{-i})^2 = (n / (n - 1)) * s^2_ref
                D_loo = s2_r * (n_ref / (n_ref - 1.0))
                zeros = np.zeros_like(D_loo)
                chunk_vals = {
                    'D': D_loo,
                    'B': zeros,
                    'N': N_r,
                    'Bc': zeros,
                    's2': s2_r,
                    'KL_obs': I_r,
                    'KL_mu': zeros,
                    'I_exact': I_r,
                    'H_within': hr_c,
                    'H_mu': H_q,
                }
            else:
                s_idx = cleaned[s]
                n_s = len(s_idx)
                w_s = w_by_stage[s]
                P_s = np.asarray(beta[s_idx, start:end], dtype=np.float64)
                _check_unit_probs(P_s, f'Stage decomposition ({s!r})')

                m1 = w_s @ P_s
                m2 = w_s @ (P_s * P_s)
                N_s = np.maximum(m2 - m1 * m1, 0.0)
                B_s = (m1 - q) ** 2
                D_s = m2 - 2.0 * q * m1 + q * q
                s2_s = N_s * (n_s / (n_s - 1.0))
                Bc_s = B_s - s2_s / n_s - s2_r / n_ref

                P_sc = np.clip(P_s, epsilon, 1.0 - epsilon)
                mc = w_s @ P_sc
                hc = w_s @ _h(P_sc)
                H_mu = _h(np.clip(mc, epsilon, 1.0 - epsilon))
                I_s = H_mu - hc
                bce = -(xlogy(mc, qc) + xlogy(1.0 - mc, 1.0 - qc)) / LN2
                KL_obs = bce - hc
                KL_mu = bce - H_mu

                qr = float(np.max(np.abs(D_s[0] - (B_s[0] + N_s[0]))))
                kr = float(np.max(np.abs(KL_obs[0] - (KL_mu[0] + I_s[0]))))
                if qr > max_quad_res:
                    max_quad_res = qr
                if kr > max_kl_res:
                    max_kl_res = kr

                chunk_vals = {
                    'D': D_s,
                    'B': B_s,
                    'N': N_s,
                    'Bc': Bc_s,
                    's2': s2_s,
                    'KL_obs': KL_obs,
                    'KL_mu': KL_mu,
                    'I_exact': I_s,
                    'H_within': hc,
                    'H_mu': H_mu,
                }
            for k, arr in chunk_vals.items():
                sums[s][k] += arr @ R_chunk

    rows: list[dict[str, Any]] = []
    for stage_rank, s in enumerate(stage_order):
        is_ref = (s == ref_stage)
        n_s = int(len(cleaned[s]))
        for col_i, region in enumerate(reg_names):
            m = {k: sums[s][k][:, col_i] / reg_sizes[col_i] for k in metric_keys}
            with np.errstate(divide='ignore', invalid='ignore'):
                if is_ref:
                    share_raw = np.zeros_like(m['D'])
                    share_bc = np.zeros_like(m['D'])
                    share_kl = np.zeros_like(m['D'])
                    D_bc = m['s2'].copy()
                else:
                    share_raw = np.where(m['D'] > 0, m['B'] / m['D'], np.nan)
                    D_bc = m['Bc'] + m['s2']
                    share_bc = np.where(D_bc > 0, m['Bc'] / D_bc, np.nan)
                    share_kl = np.where(m['KL_obs'] > 0, m['KL_mu'] / m['KL_obs'], np.nan)

            rec: dict[str, Any] = {
                'stage_rank': stage_rank,
                'stage': s,
                'region': region,
                'n_probes': int(reg_sizes[col_i]),
                'ref_stage': ref_stage,
                'is_reference': is_ref,
                'n_stage': n_s,
                'n_ref': int(n_ref),
                'anchor_estimator': 'loo_within_ref' if is_ref else 'independent_stage',
            }
            for name, series in (
                ('D', m['D']),
                ('B', m['B']),
                ('N', m['N']),
                ('Bc', m['Bc']),
                ('s2', m['s2']),
                ('D_bc', D_bc),
                ('systematic_share_raw', share_raw),
                ('systematic_share_bc', share_bc),
                ('KL_obs', m['KL_obs']),
                ('KL_mu', m['KL_mu']),
                ('I_exact', m['I_exact']),
                ('systematic_share_kl', share_kl),
                ('H_within', m['H_within']),
                ('H_mu', m['H_mu']),
            ):
                pt, se, lo, hi = _summarize_boot_centered(series)
                rec[name] = pt
                rec[f'{name}_se'] = se
                rec[f'{name}_ci_low'] = lo
                rec[f'{name}_ci_high'] = hi
            rows.append(rec)

    return pd.DataFrame(rows), {
        'max_quadratic_residual': max_quad_res,
        'max_kl_residual': max_kl_res,
    }


def reference_split_mse(
    beta: np.ndarray,
    stage_indices: dict[str, np.ndarray],
    stage_order: list[str],
    ref_stage: str,
    *,
    epsilon: float = 1e-6,
    chunk_size: int = 8192,
) -> pd.DataFrame:
    """Deterministic out-of-sample reference-split MSE and KL/MI across all stages.

    Splits ``ref_stage`` into alternating even/odd halves (``ref_fit = idx[0::2]``,
    ``ref_holdout = idx[1::2]``) so EVERY stage—including ``ref_holdout``—is evaluated
    strictly out-of-sample against the exact same fixed reference profile ``q_fit``.
    Directly implements Part I's Claim V1 "reference-split MSE" reversal check.
    """
    if not 0 < epsilon < 0.5:
        raise ValueError('epsilon must lie in (0, 0.5)')
    n_samples, n_probes = beta.shape
    cleaned = _validate_stage_indices(stage_indices, stage_order, ref_stage, n_samples)
    ref_idx = cleaned[ref_stage]
    if ref_idx.size < 4:
        raise ValueError(f'reference_split_mse requires >= 4 donors in ref_stage {ref_stage!r}, got {ref_idx.size}')
    ref_fit = ref_idx[0::2]
    ref_holdout = ref_idx[1::2]
    n_fit = int(ref_fit.size)

    eval_indices = {s: (ref_holdout if s == ref_stage else cleaned[s]) for s in stage_order}
    metric_keys = ('D', 'B', 'N', 'Bc', 's2', 'KL_obs', 'KL_mu', 'I_exact')
    sums = {s: {k: 0.0 for k in metric_keys} for s in stage_order}

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        P_fit = np.asarray(beta[ref_fit, start:end], dtype=np.float64)
        _check_unit_probs(P_fit, f'reference_split_mse (fit {ref_stage!r})')
        q_fit = P_fit.mean(axis=0)
        s2_fit = P_fit.var(axis=0, ddof=1)
        P_fit_c = np.clip(P_fit, epsilon, 1.0 - epsilon)
        q_fit_c = P_fit_c.mean(axis=0)

        for s in stage_order:
            e_idx = eval_indices[s]
            n_e = int(e_idx.size)
            P_e = np.asarray(beta[e_idx, start:end], dtype=np.float64)
            _check_unit_probs(P_e, f'reference_split_mse ({s!r})')
            m1 = P_e.mean(axis=0)
            m2 = np.mean(P_e * P_e, axis=0)
            N_e = np.maximum(m2 - m1 * m1, 0.0)
            B_e = (m1 - q_fit) ** 2
            D_e = m2 - 2.0 * q_fit * m1 + q_fit * q_fit
            s2_e = N_e * (n_e / (n_e - 1.0))
            Bc_e = B_e - s2_e / n_e - s2_fit / n_fit

            P_ec = np.clip(P_e, epsilon, 1.0 - epsilon)
            mc = P_ec.mean(axis=0)
            hc = _h(P_ec).mean(axis=0)
            H_mu = _h(np.clip(mc, epsilon, 1.0 - epsilon))
            I_e = H_mu - hc
            bce = -(xlogy(mc, q_fit_c) + xlogy(1.0 - mc, 1.0 - q_fit_c)) / LN2
            KL_obs = bce - hc
            KL_mu = bce - H_mu

            sums[s]['D'] += float(D_e.sum())
            sums[s]['B'] += float(B_e.sum())
            sums[s]['N'] += float(N_e.sum())
            sums[s]['Bc'] += float(Bc_e.sum())
            sums[s]['s2'] += float(s2_e.sum())
            sums[s]['KL_obs'] += float(KL_obs.sum())
            sums[s]['KL_mu'] += float(KL_mu.sum())
            sums[s]['I_exact'] += float(I_e.sum())

    rows = []
    for stage_rank, s in enumerate(stage_order):
        m = {k: sums[s][k] / float(n_probes) for k in metric_keys}
        D_bc = m['Bc'] + m['s2']
        rows.append({
            'stage_rank': stage_rank,
            'stage': s,
            'ref_stage': ref_stage,
            'is_reference_holdout': (s == ref_stage),
            'n_ref_fit': n_fit,
            'n_eval': int(eval_indices[s].size),
            'D_refsplit': m['D'],
            'B_refsplit': m['B'],
            'N_refsplit': m['N'],
            'Bc_refsplit': m['Bc'],
            's2_refsplit': m['s2'],
            'systematic_share_raw_refsplit': (m['B'] / m['D']) if m['D'] > 0 else float('nan'),
            'systematic_share_bc_refsplit': (m['Bc'] / D_bc) if D_bc > 0 else float('nan'),
            'KL_obs_refsplit': m['KL_obs'],
            'KL_mu_refsplit': m['KL_mu'],
            'I_exact_refsplit': m['I_exact'],
            'systematic_share_kl_refsplit': (m['KL_mu'] / m['KL_obs']) if m['KL_obs'] > 0 else float('nan'),
        })
    return pd.DataFrame(rows)


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float('nan')
    res = spearmanr(x, y)
    return float(res.statistic)


def reference_reversal_analysis(
    beta: np.ndarray,
    stage_indices: dict[str, np.ndarray],
    developmental_stages: list[str],
    *,
    forward_ref: str | None = None,
    reversed_ref: str | None = None,
    all_stage_order: list[str] | None = None,
    epsilon: float = 1e-6,
    n_boot: int = 500,
    seed: int = 42,
    chunk_size: int = 8192,
) -> dict[str, Any]:
    """Run forward-anchor vs. reversed-anchor trajectories and test Claim V1 trajectory reversal.

    Anchors once at ``forward_ref`` (default: earliest developmental stage) and once at
    ``reversed_ref`` (default: mature developmental endpoint), computing both full-anchor
    bootstrapped curves (with LOO MSE at the anchor) and held-out reference-split curves.
    Reversal correlations are computed strictly over ``developmental_stages`` so optional
    post-developmental adult-aging stages (e.g., GSE288076 Older adults) do not confound the
    developmental reversal statistic while still being tabulated alongside.
    """
    if len(developmental_stages) < 2:
        raise ValueError('reference_reversal_analysis requires >= 2 ordered developmental stages')
    fwd_ref = forward_ref or developmental_stages[0]
    rev_ref = reversed_ref or developmental_stages[-1]
    if fwd_ref == rev_ref:
        raise ValueError('forward_ref and reversed_ref must be distinct stages')
    eval_order = list(all_stage_order) if all_stage_order is not None else list(developmental_stages)
    for s in developmental_stages:
        if s not in eval_order:
            raise ValueError(f'developmental stage {s!r} missing from all_stage_order')

    all_group = {'All': np.arange(beta.shape[1], dtype=np.int64)}
    fwd_boot, fwd_diag = stage_decomposition_bootstrap(
        beta, stage_indices, eval_order, fwd_ref, all_group,
        epsilon=epsilon, n_boot=n_boot, seed=seed, chunk_size=chunk_size,
    )
    rev_boot, rev_diag = stage_decomposition_bootstrap(
        beta, stage_indices, eval_order, rev_ref, all_group,
        epsilon=epsilon, n_boot=n_boot, seed=seed + 1009, chunk_size=chunk_size,
    )
    fwd_split = reference_split_mse(beta, stage_indices, eval_order, fwd_ref, epsilon=epsilon, chunk_size=chunk_size)
    rev_split = reference_split_mse(beta, stage_indices, eval_order, rev_ref, epsilon=epsilon, chunk_size=chunk_size)

    fwd_merged = fwd_boot.merge(
        fwd_split.drop(columns=['stage_rank', 'ref_stage']),
        on='stage', how='left',
    )
    fwd_merged.insert(0, 'direction', 'forward')

    rev_merged = rev_boot.merge(
        rev_split.drop(columns=['stage_rank', 'ref_stage']),
        on='stage', how='left',
    )
    rev_merged.insert(0, 'direction', 'reversed')
    table = pd.concat([fwd_merged, rev_merged], ignore_index=True)

    # Extract ordered developmental stages strictly in developmental_stages order for reversal tests
    f_dev = fwd_merged.set_index('stage').loc[developmental_stages]
    r_dev = rev_merged.set_index('stage').loc[developmental_stages]
    ranks = np.arange(len(developmental_stages), dtype=np.float64)

    d_fwd = f_dev['D'].to_numpy(dtype=np.float64)
    d_rev = r_dev['D'].to_numpy(dtype=np.float64)
    ds_fwd = f_dev['D_refsplit'].to_numpy(dtype=np.float64)
    ds_rev = r_dev['D_refsplit'].to_numpy(dtype=np.float64)
    kl_fwd = f_dev['KL_obs'].to_numpy(dtype=np.float64)
    kl_rev = r_dev['KL_obs'].to_numpy(dtype=np.float64)

    d_end_fwd = float(f_dev.loc[rev_ref, 'D'])
    d_end_rev = float(r_dev.loc[fwd_ref, 'D'])
    d_start_fwd = float(f_dev.loc[fwd_ref, 'D'])
    d_start_rev = float(r_dev.loc[rev_ref, 'D'])

    reversal_testable = len(developmental_stages) >= 3
    if reversal_testable:
        rho_d = _spearman_safe(d_fwd, d_rev)
        rho_ds = _spearman_safe(ds_fwd, ds_rev)
        rho_kl = _spearman_safe(kl_fwd, kl_rev)
        r_fwd_d = _spearman_safe(ranks, d_fwd)
        r_rev_d = _spearman_safe(ranks, d_rev)
        r_fwd_ds = _spearman_safe(ranks, ds_fwd)
        r_rev_ds = _spearman_safe(ranks, ds_rev)
        fwd_mono_d: bool | None = bool(np.all(np.diff(d_fwd) > 0))
        rev_mono_d: bool | None = bool(np.all(np.diff(d_rev) < 0))
        fwd_mono_ds: bool | None = bool(np.all(np.diff(ds_fwd) > 0))
        rev_mono_ds: bool | None = bool(np.all(np.diff(ds_rev) < 0))
        rev_status = 'tested'
        rev_reason = None
    else:
        # With < 3 developmental stages, a 2-point reversal Spearman rank correlation is tautologically -1.0
        # for any two distinct distributions; mark reversal as not_testable rather than reporting a trivial pass.
        rho_d = rho_ds = rho_kl = r_fwd_d = r_rev_d = r_fwd_ds = r_rev_ds = float('nan')
        fwd_mono_d = rev_mono_d = fwd_mono_ds = rev_mono_ds = None
        rev_status = 'not_testable'
        rev_reason = (
            f'fewer than 3 ordered developmental stages (n={len(developmental_stages)}); '
            '2-stage trajectory reversal is tautological and not testable'
        )

    summary = {
        'forward_ref': fwd_ref,
        'reversed_ref': rev_ref,
        'developmental_stages': list(developmental_stages),
        'n_developmental_stages': len(developmental_stages),
        'testable': reversal_testable,
        'status': rev_status,
        'not_testable_reason': rev_reason,
        'spearman_rho_D': rho_d,
        'spearman_rho_D_refsplit': rho_ds,
        'spearman_rho_KL': rho_kl,
        'spearman_rank_forward_D': r_fwd_d,
        'spearman_rank_reversed_D': r_rev_d,
        'spearman_rank_forward_D_refsplit': r_fwd_ds,
        'spearman_rank_reversed_D_refsplit': r_rev_ds,
        'forward_monotone_increasing_D': fwd_mono_d,
        'reversed_monotone_decreasing_D': rev_mono_d,
        'forward_monotone_increasing_D_refsplit': fwd_mono_ds,
        'reversed_monotone_decreasing_D_refsplit': rev_mono_ds,
        'D_endpoint_forward': d_end_fwd,
        'D_endpoint_reversed': d_end_rev,
        'D_anchor_loo_forward': d_start_fwd,
        'D_anchor_loo_reversed': d_start_rev,
        'endpoint_symmetry_ratio': (d_end_fwd / d_end_rev) if d_end_rev > 0 else float('nan'),
        'max_quadratic_residual': max(fwd_diag['max_quadratic_residual'], rev_diag['max_quadratic_residual']),
        'max_kl_residual': max(fwd_diag['max_kl_residual'], rev_diag['max_kl_residual']),
    }
    return {'table': table, 'summary': summary}


def evaluate_v1_verdict(
    stage_df: pd.DataFrame,
    reversal_summary: dict[str, Any],
    *,
    endpoint_stage: str,
    adult_benchmark_D: float = MESA_ADULT_AGING_D_BENCHMARK,
    min_fold_over_adult: float = 5.0,
    min_systematic_share: float = 0.50,
    adult_contrast_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate locked Claim V1 quantitative criteria cleanly without conflating biology with math.

    Criteria (ADR-0007):
    1. ``large_departure``: Endpoint D CI lower bound >= ``min_fold_over_adult * adult_benchmark_D``.
    2. ``systematic_dominance``: Both bias-corrected quadratic share ``Bc / (Bc + s^2)`` and
       KL systematic share ``KL(mu||q) / E[KL]`` have 95% CI lower bounds > ``min_systematic_share``.
    3. ``reference_reversal``: Forward vs. reversed trajectories have negative Spearman rank
       correlation on both full-anchor D and held-out reference-split D, with positive forward
       rank slope and negative reversed rank slope across ordered developmental stages.
    """
    all_rows = stage_df[(stage_df['region'] == 'All') & (stage_df['stage'] == endpoint_stage)]
    if len(all_rows) != 1:
        raise ValueError(f'Expected 1 All-probe row for endpoint_stage {endpoint_stage!r}, found {len(all_rows)}')
    ep = all_rows.iloc[0]

    d_pt = float(ep['D'])
    d_lo = float(ep['D_ci_low'])
    d_hi = float(ep['D_ci_high'])
    bc_pt = float(ep['Bc'])
    s2_pt = float(ep['s2'])
    sh_bc = float(ep['systematic_share_bc'])
    sh_bc_lo = float(ep['systematic_share_bc_ci_low'])
    sh_bc_hi = float(ep['systematic_share_bc_ci_high'])
    sh_raw = float(ep['systematic_share_raw'])
    sh_kl = float(ep['systematic_share_kl'])
    sh_kl_lo = float(ep['systematic_share_kl_ci_low'])
    sh_kl_hi = float(ep['systematic_share_kl_ci_high'])
    kl_obs = float(ep['KL_obs'])
    kl_mu = float(ep['KL_mu'])
    mi = float(ep['I_exact'])

    fold_vs_mesa = d_pt / adult_benchmark_D if adult_benchmark_D > 0 else float('nan')
    fold_ci_low_vs_mesa = d_lo / adult_benchmark_D if adult_benchmark_D > 0 else float('nan')
    fold_vs_mesa_delta = d_pt / MESA_ADULT_AGING_DELTA_D_BENCHMARK

    c_large = bool(np.isfinite(d_lo) and d_lo >= min_fold_over_adult * adult_benchmark_D)
    c_sys = bool(
        np.isfinite(sh_bc_lo) and sh_bc_lo > min_systematic_share
        and np.isfinite(sh_kl_lo) and sh_kl_lo > min_systematic_share
    )
    n_dev_stages = int(reversal_summary.get('n_developmental_stages', 3))
    rev_testable = (
        bool(reversal_summary.get('testable', n_dev_stages >= 3))
        and n_dev_stages >= 3
        and reversal_summary.get('status') != 'not_testable'
    )
    if not rev_testable:
        c_rev: bool | str = 'not_testable'
        n_pass = int(c_large) + int(c_sys)
        status = 'partial' if n_pass >= 1 else 'failed'
    else:
        rho_d = float(reversal_summary['spearman_rho_D'])
        rho_ds = float(reversal_summary['spearman_rho_D_refsplit'])
        r_fwd = float(reversal_summary['spearman_rank_forward_D'])
        r_rev = float(reversal_summary['spearman_rank_reversed_D'])
        c_rev = bool(
            np.isfinite(rho_d) and rho_d < 0
            and np.isfinite(rho_ds) and rho_ds < 0
            and np.isfinite(r_fwd) and r_fwd > 0
            and np.isfinite(r_rev) and r_rev < 0
        )
        n_pass = int(c_large) + int(c_sys) + int(c_rev)
        if n_pass == 3:
            status = 'replicated'
        elif n_pass >= 1:
            status = 'partial'
        else:
            status = 'failed'

    out: dict[str, Any] = {
        'claim_id': 'V1',
        'status': status,
        'endpoint_stage': endpoint_stage,
        'ref_stage': str(ep['ref_stage']),
        'criteria': {
            'large_departure': c_large,
            'systematic_dominance': c_sys,
            'reference_reversal': c_rev,
        },
        'thresholds': {
            'adult_benchmark_D_mesa': adult_benchmark_D,
            'adult_benchmark_delta_D_mesa': MESA_ADULT_AGING_DELTA_D_BENCHMARK,
            'min_fold_over_adult': min_fold_over_adult,
            'min_systematic_share': min_systematic_share,
        },
        'endpoint_metrics': {
            'D': d_pt,
            'D_ci_low': d_lo,
            'D_ci_high': d_hi,
            'fold_D_vs_mesa_adult': fold_vs_mesa,
            'fold_D_ci_low_vs_mesa_adult': fold_ci_low_vs_mesa,
            'fold_D_vs_mesa_adult_delta_D': fold_vs_mesa_delta,
            'Bc': bc_pt,
            's2': s2_pt,
            'systematic_share_raw': sh_raw,
            'systematic_share_bc': sh_bc,
            'systematic_share_bc_ci_low': sh_bc_lo,
            'systematic_share_bc_ci_high': sh_bc_hi,
            'KL_obs': kl_obs,
            'KL_mu': kl_mu,
            'I_exact': mi,
            'systematic_share_kl': sh_kl,
            'systematic_share_kl_ci_low': sh_kl_lo,
            'systematic_share_kl_ci_high': sh_kl_hi,
        },
    }
    if adult_contrast_row is not None:
        ad_d = float(adult_contrast_row['D'])
        ad_bc = float(adult_contrast_row['Bc'])
        ad_s2 = float(adult_contrast_row['s2'])
        ad_sh_bc = float(adult_contrast_row['systematic_share_bc'])
        ad_sh_kl = float(adult_contrast_row['systematic_share_kl'])
        out['embedded_adult_contrast'] = {
            'ref_stage': str(adult_contrast_row['ref_stage']),
            'target_stage': str(adult_contrast_row['stage']),
            'D': ad_d,
            'D_ci_low': float(adult_contrast_row['D_ci_low']),
            'D_ci_high': float(adult_contrast_row['D_ci_high']),
            'Bc': ad_bc,
            's2': ad_s2,
            'systematic_share_bc': ad_sh_bc,
            'systematic_share_bc_ci_low': float(adult_contrast_row['systematic_share_bc_ci_low']),
            'systematic_share_bc_ci_high': float(adult_contrast_row['systematic_share_bc_ci_high']),
            'KL_obs': float(adult_contrast_row['KL_obs']),
            'KL_mu': float(adult_contrast_row['KL_mu']),
            'I_exact': float(adult_contrast_row['I_exact']),
            'systematic_share_kl': ad_sh_kl,
            'dev_to_adult_D_ratio': (d_pt / ad_d) if ad_d > 0 else float('nan'),
            'dev_to_adult_Bc_ratio': (bc_pt / ad_bc) if ad_bc > 0 else float('nan'),
        }
    return out
