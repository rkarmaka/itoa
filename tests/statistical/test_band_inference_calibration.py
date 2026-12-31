"""Monte Carlo coverage calibration harness for band contrasts and matched category excesses (ADR-0011 Round 3).

Evaluates empirical SE ratio (mean reported SE / empirical Monte Carlo SD), 95% CI coverage of the exact
Gauss-Hermite infinite-population truth (``coverage_95``), and 95% CI coverage of the finite-sample estimator
expectation (``cov_sampling``, isolating CI calibration from finite-sample plug-in bias) across:
  - Sample sizes: 5, 10, and 30 donors per band (ref, young, old)
  - Covariate designs (random design — covariates redrawn every replicate):
      * none (0 covariates)
      * cont_cat (1 continuous + 1 binary categorical, imbalanced across bands)
      * chip_like (multi-level BeadChip-like batch factor, imbalanced across bands with more chips in old)
  - Correlated CpGs (shared donor latent factor rho = 0.20, both unadjusted and cont_cat)
  - Null truth (true delta = 0) and non-null aging truth (positive delta_D, delta_Bc, delta_s2, delta_I, C3 excess)
  - Estimands: delta_D, delta_Bc, delta_s2, delta_I, and C3 PRC2 delta_s2 excess vs. 1:k matched controls
  - Methods: delete-one-donor jackknife (refitting theta_hat + shrinkage kappa_g, normal CI),
    conditional-on-theta_hat bootstrap (original), and refit-theta_hat bootstrap.

Run the full calibration harness explicitly via::

    pytest -m slow -s tests/test_band_inference_calibration.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from itoa.statistics.balancing import expit, logit
from itoa.statistics.framework import _h
from itoa.statistics.study_contrasts import _Z_975, band_contrast_bootstrap
from itoa.statistics.tier2_claims import matched_category_contrasts

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(32)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_P = _GH_W / np.sqrt(np.pi)

HARNESS_SCENARIOS: tuple[dict[str, object], ...] = (
    # Non-null aging scenarios: 5 / 10 / 30 donors per band x 0 / cont+cat / chip-like covariates
    {'name': 'n5_nocov', 'n_per_band': 5, 'cov_mode': 'none', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n5_cont_cat', 'n_per_band': 5, 'cov_mode': 'cont_cat', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n5_chip_like', 'n_per_band': 5, 'cov_mode': 'chip_like', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n10_nocov', 'n_per_band': 10, 'cov_mode': 'none', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n10_cont_cat', 'n_per_band': 10, 'cov_mode': 'cont_cat', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n10_chip_like', 'n_per_band': 10, 'cov_mode': 'chip_like', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n30_nocov', 'n_per_band': 30, 'cov_mode': 'none', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n30_cont_cat', 'n_per_band': 30, 'cov_mode': 'cont_cat', 'cpg_corr': 0.0, 'null_truth': False},
    {'name': 'n30_chip_like', 'n_per_band': 30, 'cov_mode': 'chip_like', 'cpg_corr': 0.0, 'null_truth': False},
    # Correlated CpGs (shared donor latent factor rho = 0.20)
    {'name': 'n10_corr_nocov', 'n_per_band': 10, 'cov_mode': 'none', 'cpg_corr': 0.20, 'null_truth': False},
    {'name': 'n10_corr_cont_cat', 'n_per_band': 10, 'cov_mode': 'cont_cat', 'cpg_corr': 0.20, 'null_truth': False},
    # Exact null truth (delta = 0 across all estimands; isolates Type-I error / null coverage without plug-in bias)
    {'name': 'n5_null_nocov', 'n_per_band': 5, 'cov_mode': 'none', 'cpg_corr': 0.0, 'null_truth': True},
    {'name': 'n10_null_nocov', 'n_per_band': 10, 'cov_mode': 'none', 'cpg_corr': 0.0, 'null_truth': True},
    {'name': 'n10_null_cont_cat', 'n_per_band': 10, 'cov_mode': 'cont_cat', 'cpg_corr': 0.0, 'null_truth': True},
)

TARGET_ESTIMANDS = ('delta_D', 'delta_Bc', 'delta_s2', 'delta_I', 'C3_PRC2_delta_s2')


def _exact_population_truth(
    L_ref: np.ndarray,
    L_young: np.ndarray,
    L_old: np.ndarray,
    sd_ref: np.ndarray,
    sd_young: np.ndarray,
    sd_old: np.ndarray,
    prc2_mask: np.ndarray,
    *,
    epsilon: float = 1e-6,
) -> dict[str, float]:
    """Compute exact population band estimands via 32-point Gauss-Hermite quadrature on logit-normal marginals."""
    def _moments(mu: np.ndarray, sd: np.ndarray):
        pts = expit(mu[:, None] + sd[:, None] * _GH_Z[None, :])  # (J, 32)
        m1 = pts @ _GH_P
        m2 = (pts * pts) @ _GH_P
        var = np.maximum(m2 - m1 * m1, 0.0)
        pc = np.clip(pts, epsilon, 1.0 - epsilon)
        m1c = pc @ _GH_P
        hw = _h(pc) @ _GH_P
        hm = _h(np.clip(m1c, epsilon, 1.0 - epsilon))
        return m1, m2, var, m1c, hw, hm

    q, _, _, _, _, _ = _moments(L_ref, sd_ref)
    my, _, s2y, _, hwy, hmy = _moments(L_young, sd_young)
    mo, _, s2o, _, hwo, hmo = _moments(L_old, sd_old)

    By = (my - q) ** 2
    Bo = (mo - q) ** 2
    Dy = By + s2y
    Do = Bo + s2o
    Iy = hmy - hwy
    Io = hmo - hwo

    ds2_j = s2o - s2y
    c3_truth = float(ds2_j[prc2_mask].mean() - ds2_j[~prc2_mask].mean())
    return {
        'delta_D': float((Do - Dy).mean()),
        'delta_Bc': float((Bo - By).mean()),
        'delta_s2': float(ds2_j.mean()),
        'delta_I': float((Io - Iy).mean()),
        'C3_PRC2_delta_s2': c3_truth,
    }


def _draw_random_covariates(
    rng: np.random.Generator,
    n_per_band: int,
    cov_mode: str,
) -> tuple[pd.DataFrame | None, list[str], list[str], np.ndarray]:
    """Draw random imbalanced covariates across (ref, young, old) and return (samples_df, covs, cats, Z_effect_design)."""
    n_tot = 3 * n_per_band
    if cov_mode == 'none':
        return None, [], [], np.zeros((n_tot, 0), dtype=np.float64)

    if cov_mode == 'cont_cat':
        z_cont = np.concatenate([
            rng.normal(-0.5, 1.0, n_per_band),
            rng.normal(-0.3, 1.0, n_per_band),
            rng.normal(+0.8, 1.0, n_per_band),
        ])
        for _ in range(20):
            b_r = rng.binomial(1, 0.30, n_per_band)
            b_y = rng.binomial(1, 0.35, n_per_band)
            b_o = rng.binomial(1, 0.70, n_per_band)
            b_all = np.concatenate([b_r, b_y, b_o])
            if 2 <= int(b_all.sum()) <= n_tot - 2:
                break
        batch = np.where(b_all == 1, 'B1', 'B0')
        z_eff = np.column_stack([z_cont, b_all.astype(np.float64) - 0.45])
        return pd.DataFrame({'z_cont': z_cont, 'batch': batch}), ['z_cont', 'batch'], ['batch'], z_eff

    if cov_mode == 'chip_like':
        if n_per_band <= 5:
            probs_r = np.array([0.50, 0.40, 0.10])
            probs_y = np.array([0.45, 0.45, 0.10])
            probs_o = np.array([0.20, 0.30, 0.50])
            n_chips = 3
        elif n_per_band <= 10:
            probs_r = np.array([0.45, 0.40, 0.10, 0.05])
            probs_y = np.array([0.45, 0.40, 0.10, 0.05])
            probs_o = np.array([0.15, 0.20, 0.35, 0.30])
            n_chips = 4
        else:
            probs_r = np.array([0.40, 0.35, 0.10, 0.05, 0.05, 0.05])
            probs_y = np.array([0.40, 0.35, 0.10, 0.05, 0.05, 0.05])
            probs_o = np.array([0.10, 0.10, 0.20, 0.20, 0.20, 0.20])
            n_chips = 6

        labels = [f'C{k}' for k in range(n_chips)]
        c_r = rng.choice(n_chips, size=n_per_band, p=probs_r)
        c_y = rng.choice(n_chips, size=n_per_band, p=probs_y)
        c_o = rng.choice(n_chips, size=n_per_band, p=probs_o)
        c_all = np.concatenate([c_r, c_y, c_o])
        chip_names = [labels[k] for k in c_all]
        mean_probs = (probs_r + probs_y + probs_o) / 3.0
        z_eff = np.zeros((n_tot, n_chips), dtype=np.float64)
        z_eff[np.arange(n_tot), c_all] = 1.0
        z_eff -= mean_probs[None, :]
        return pd.DataFrame({'chip': chip_names}), ['chip'], ['chip'], z_eff

    raise ValueError(f'Unknown cov_mode {cov_mode!r}')


def run_calibration_harness(
    *,
    scenarios: tuple[dict[str, object], ...] = HARNESS_SCENARIOS,
    n_sim: int = 120,
    n_cpg: int = 400,
    n_prc2: int = 60,
    n_boot: int = 150,
    seed: int = 20261217,
) -> pd.DataFrame:
    """Execute Monte Carlo coverage calibration across designs, estimands, and inference methods."""
    rng_param = np.random.default_rng(seed)

    prc2_mask = np.zeros(n_cpg, dtype=bool)
    prc2_mask[:n_prc2] = True
    q0 = rng_param.uniform(0.15, 0.85, size=n_cpg)
    L_ref = logit(q0, 1e-6)
    drift = rng_param.normal(0.0, 0.12, size=n_cpg)
    L_young_alt = L_ref + 0.15 * drift
    L_old_alt = L_ref + 1.00 * drift

    sd_ref_alt = np.full(n_cpg, 0.25, dtype=np.float64)
    sd_young_alt = np.full(n_cpg, 0.27, dtype=np.float64)
    sd_old_alt = np.where(prc2_mask, 0.42, 0.34).astype(np.float64)
    sd_null = np.full(n_cpg, 0.30, dtype=np.float64)

    truth_alt = _exact_population_truth(L_ref, L_young_alt, L_old_alt, sd_ref_alt, sd_young_alt, sd_old_alt, prc2_mask)
    truth_null = {k: 0.0 for k in TARGET_ESTIMANDS}

    theta_cont_cat = np.vstack([
        rng_param.normal(0.0, 0.25, size=n_cpg),
        rng_param.normal(0.0, 0.30, size=n_cpg),
    ])
    theta_chips = rng_param.normal(0.0, 0.25, size=(6, n_cpg))

    groups = {'All': np.arange(n_cpg, dtype=np.int64)}
    categories = {'PC_PRC2_ESC': {'mask': prc2_mask, 'family': 'polycomb', 'claim': 'C3'}}

    summary_rows: list[dict[str, object]] = []
    for sc_idx, sc in enumerate(scenarios):
        sc_name = str(sc['name'])
        n_b = int(sc['n_per_band'])
        cov_mode = str(sc['cov_mode'])
        cpg_corr = float(sc['cpg_corr'])
        is_null = bool(sc.get('null_truth', False))
        truth = truth_null if is_null else truth_alt
        n_tot = 3 * n_b
        ref_i = np.arange(0, n_b, dtype=np.int64)
        y_i = np.arange(n_b, 2 * n_b, dtype=np.int64)
        o_i = np.arange(2 * n_b, 3 * n_b, dtype=np.int64)

        run_methods = ['jackknife', 'bootstrap_cond'] if cov_mode == 'none' else ['jackknife', 'bootstrap_cond', 'bootstrap_refit']
        all_methods = ['jackknife', 'jackknife_plugin', 'bootstrap_cond'] if cov_mode == 'none' else ['jackknife', 'jackknife_plugin', 'bootstrap_cond', 'bootstrap_refit']
        store: dict[tuple[str, str], dict[str, list[float]]] = {
            (m, est): {'est': [], 'se': [], 'lo': [], 'hi': []}
            for m in all_methods
            for est in TARGET_ESTIMANDS
        }

        if is_null:
            L_band = np.repeat(L_ref[None, :], n_tot, axis=0)
            sd_band = np.repeat(sd_null[None, :], n_tot, axis=0)
        else:
            L_band = np.vstack([
                np.repeat(L_ref[None, :], n_b, axis=0),
                np.repeat(L_young_alt[None, :], n_b, axis=0),
                np.repeat(L_old_alt[None, :], n_b, axis=0),
            ])
            sd_band = np.vstack([
                np.repeat(sd_ref_alt[None, :], n_b, axis=0),
                np.repeat(sd_young_alt[None, :], n_b, axis=0),
                np.repeat(sd_old_alt[None, :], n_b, axis=0),
            ])

        for rep in range(n_sim):
            rng = np.random.default_rng(seed + sc_idx * 100_000 + rep)
            samples, covs, cats, z_eff = _draw_random_covariates(rng, n_b, cov_mode)

            if cpg_corr > 0.0:
                u_donor = rng.normal(0.0, 1.0, size=(n_tot, 1))
                eps = np.sqrt(cpg_corr) * u_donor + np.sqrt(1.0 - cpg_corr) * rng.normal(0.0, 1.0, size=(n_tot, n_cpg))
            else:
                eps = rng.normal(0.0, 1.0, size=(n_tot, n_cpg))

            if cov_mode == 'cont_cat':
                cov_shift = z_eff @ theta_cont_cat
            elif cov_mode == 'chip_like':
                cov_shift = z_eff @ theta_chips[:z_eff.shape[1]]
            else:
                cov_shift = 0.0

            beta = expit(L_band + cov_shift + sd_band * eps)

            for m_label in run_methods:
                if m_label == 'jackknife':
                    inf_m, refit_b = 'jackknife', False
                elif m_label == 'bootstrap_cond':
                    inf_m, refit_b = 'bootstrap', False
                else:
                    inf_m, refit_b = 'bootstrap', True

                bc_df, _ = band_contrast_bootstrap(
                    beta, ref_i, y_i, o_i, groups,
                    samples=samples, covariates=covs, categorical=cats,
                    inference_method=inf_m,
                    refit_covariates_in_bootstrap=refit_b,
                    correct_dispersion_shrinkage=True,
                    n_boot=n_boot, seed=1000 + rep,
                )
                bc_sub = bc_df[bc_df['region'] == 'All'].set_index('metric')
                for est_name in ('delta_D', 'delta_Bc', 'delta_s2', 'delta_I'):
                    r = bc_sub.loc[est_name]
                    est_v, se_v, lo_v, hi_v = float(r['estimate']), float(r['boot_se']), float(r['ci_low']), float(r['ci_high'])
                    if np.isfinite(se_v) and np.isfinite(lo_v) and np.isfinite(hi_v):
                        store[(m_label, est_name)]['est'].append(est_v)
                        store[(m_label, est_name)]['se'].append(se_v)
                        store[(m_label, est_name)]['lo'].append(lo_v)
                        store[(m_label, est_name)]['hi'].append(hi_v)
                    if m_label == 'jackknife':
                        pl_v = float(r['estimate_plugin'])
                        if np.isfinite(pl_v) and np.isfinite(se_v):
                            store[('jackknife_plugin', est_name)]['est'].append(pl_v)
                            store[('jackknife_plugin', est_name)]['se'].append(se_v)
                            store[('jackknife_plugin', est_name)]['lo'].append(pl_v - _Z_975 * se_v)
                            store[('jackknife_plugin', est_name)]['hi'].append(pl_v + _Z_975 * se_v)

                cat_df, _, _, _ = matched_category_contrasts(
                    beta, ref_i, y_i, o_i, categories,
                    samples=samples, covariates=covs, categorical=cats,
                    inference_method=inf_m,
                    refit_covariates_in_bootstrap=refit_b,
                    correct_dispersion_shrinkage=True,
                    n_boot=n_boot, seed=1000 + rep,
                    match_seed=2000 + rep,
                )
                c3_sub = cat_df[(cat_df['category'] == 'PC_PRC2_ESC') & (cat_df['metric'] == 'delta_s2')]
                if not c3_sub.empty:
                    r = c3_sub.iloc[0]
                    est_v, se_v, lo_v, hi_v = float(r['excess_estimate']), float(r['boot_se']), float(r['ci_low']), float(r['ci_high'])
                    if np.isfinite(se_v) and np.isfinite(lo_v) and np.isfinite(hi_v):
                        store[(m_label, 'C3_PRC2_delta_s2')]['est'].append(est_v)
                        store[(m_label, 'C3_PRC2_delta_s2')]['se'].append(se_v)
                        store[(m_label, 'C3_PRC2_delta_s2')]['lo'].append(lo_v)
                        store[(m_label, 'C3_PRC2_delta_s2')]['hi'].append(hi_v)
                    if m_label == 'jackknife':
                        pl_v = float(r['estimate_plugin'])
                        if np.isfinite(pl_v) and np.isfinite(se_v):
                            store[('jackknife_plugin', 'C3_PRC2_delta_s2')]['est'].append(pl_v)
                            store[('jackknife_plugin', 'C3_PRC2_delta_s2')]['se'].append(se_v)
                            store[('jackknife_plugin', 'C3_PRC2_delta_s2')]['lo'].append(pl_v - _Z_975 * se_v)
                            store[('jackknife_plugin', 'C3_PRC2_delta_s2')]['hi'].append(pl_v + _Z_975 * se_v)

        for m_label in all_methods:
            for est_name in TARGET_ESTIMANDS:
                d = store[(m_label, est_name)]
                n_ok = len(d['est'])
                est_arr = np.asarray(d['est'], dtype=np.float64)
                se_arr = np.asarray(d['se'], dtype=np.float64)
                lo_arr = np.asarray(d['lo'], dtype=np.float64)
                hi_arr = np.asarray(d['hi'], dtype=np.float64)
                emp_mean = float(np.mean(est_arr)) if n_ok >= 1 else float('nan')
                emp_sd = float(np.std(est_arr, ddof=1)) if n_ok >= 2 else float('nan')
                mean_se = float(np.mean(se_arr)) if n_ok >= 1 else float('nan')
                se_ratio = (mean_se / emp_sd) if (np.isfinite(emp_sd) and emp_sd > 0) else float('nan')
                cov95 = float(np.mean((lo_arr <= truth[est_name]) & (truth[est_name] <= hi_arr))) if n_ok >= 1 else float('nan')
                cov_samp = float(np.mean((lo_arr <= emp_mean) & (emp_mean <= hi_arr))) if n_ok >= 1 else float('nan')
                bias = (emp_mean - truth[est_name]) if n_ok >= 1 else float('nan')
                bias_over_sd = (bias / emp_sd) if (np.isfinite(bias) and np.isfinite(emp_sd) and emp_sd > 0) else float('nan')
                summary_rows.append({
                    'scenario': sc_name,
                    'n_per_band': n_b,
                    'cov_mode': cov_mode,
                    'cpg_corr': cpg_corr,
                    'null_truth': is_null,
                    'method': m_label,
                    'estimand': est_name,
                    'n_valid': n_ok,
                    'truth': truth[est_name],
                    'bias': bias,
                    'bias_over_sd': bias_over_sd,
                    'emp_sd': emp_sd,
                    'mean_se': mean_se,
                    'se_ratio': se_ratio,
                    'coverage_95': cov95,
                    'cov_sampling': cov_samp,
                })

    return pd.DataFrame(summary_rows)


@pytest.mark.slow
def test_band_inference_monte_carlo_coverage_calibration():
    """Verify bias-corrected delete-one-donor jackknife achieves >= 0.90 truth coverage and |bias|/SD <= 0.5."""
    df = run_calibration_harness(n_sim=120, n_cpg=400, n_prc2=60, n_boot=150)

    piv = df.pivot_table(
        index=['scenario', 'estimand'],
        columns='method',
        values=['bias_over_sd', 'coverage_95', 'cov_sampling', 'se_ratio'],
    )
    print('\n' + piv.to_string(float_format=lambda v: f'{v:.3f}'))

    cmp = df[df['method'].isin(['jackknife_plugin', 'jackknife'])].pivot_table(
        index=['scenario', 'estimand'],
        columns='method',
        values=['bias_over_sd', 'coverage_95', 'se_ratio'],
    )
    print('\n--- PLUG-IN vs BIAS-CORRECTED JACKKNIFE ---\n' + cmp.to_string(float_format=lambda v: f'{v:.3f}'))

    jk = df[df['method'] == 'jackknife']
    # Default method (bias-corrected jackknife): verify truth coverage >= 0.90, |bias|/SD <= 0.5,
    # sampling-distribution coverage, and SE calibration across all 5 estimands.
    for est_name, grp in jk.groupby('estimand'):
        mean_truth_cov = float(grp['coverage_95'].mean())
        mean_abs_bias_sd = float(grp['bias_over_sd'].abs().mean())
        mean_samp_cov = float(grp['cov_sampling'].mean())
        mean_sr = float(grp['se_ratio'].mean())
        assert mean_truth_cov >= 0.90, f'Jackknife mean truth coverage < 0.90 for {est_name}: {mean_truth_cov:.3f}'
        assert mean_abs_bias_sd <= 0.50, f'Jackknife mean |bias|/SD > 0.50 for {est_name}: {mean_abs_bias_sd:.3f}'
        assert 0.91 <= mean_samp_cov <= 0.99, f'Jackknife mean sampling coverage out of range for {est_name}: {mean_samp_cov:.3f}'
        assert 0.85 <= mean_sr <= 1.55, f'Jackknife mean SE ratio out of range for {est_name}: {mean_sr:.2f}x'

    # Motivating biased scenarios from Round 3: verify JBC removes plug-in bias on n10_cont_cat (delta_s2, delta_I)
    # and cuts raw bias substantially on n10_null_cont_cat (delta_D, delta_Bc)
    for sc_check, est_check in (('n10_cont_cat', 'delta_s2'), ('n10_cont_cat', 'delta_I')):
        r_jbc = df[(df['scenario'] == sc_check) & (df['estimand'] == est_check) & (df['method'] == 'jackknife')].iloc[0]
        r_plg = df[(df['scenario'] == sc_check) & (df['estimand'] == est_check) & (df['method'] == 'jackknife_plugin')].iloc[0]
        assert float(r_jbc['coverage_95']) >= 0.90, f'{sc_check} {est_check} truth cov {r_jbc["coverage_95"]:.3f} < 0.90'
        assert abs(float(r_jbc['bias_over_sd'])) <= 0.50, f'{sc_check} {est_check} |bias|/SD {abs(r_jbc["bias_over_sd"]):.3f} > 0.50'
        assert abs(float(r_jbc['bias'])) < 0.25 * abs(float(r_plg['bias']))
    for est_check in ('delta_D', 'delta_Bc'):
        r_jbc = df[(df['scenario'] == 'n10_null_cont_cat') & (df['estimand'] == est_check) & (df['method'] == 'jackknife')].iloc[0]
        r_plg = df[(df['scenario'] == 'n10_null_cont_cat') & (df['estimand'] == est_check) & (df['method'] == 'jackknife_plugin')].iloc[0]
        assert float(r_jbc['coverage_95']) >= 0.90
        assert abs(float(r_jbc['bias'])) < 0.35 * abs(float(r_plg['bias']))

    # Under null truth without covariates (n=10), jackknife eliminates bootstrap SE inflation on delta_Bc, delta_s2, delta_I
    n10_null = df[df['scenario'] == 'n10_null_nocov']
    for est_name in ('delta_Bc', 'delta_s2', 'delta_I'):
        sr_jk = float(n10_null[(n10_null['method'] == 'jackknife') & (n10_null['estimand'] == est_name)]['se_ratio'].iloc[0])
        sr_bt = float(n10_null[(n10_null['method'] == 'bootstrap_cond') & (n10_null['estimand'] == est_name)]['se_ratio'].iloc[0])
        assert sr_jk < sr_bt, f'Expected jackknife SE ratio ({sr_jk:.2f}) < bootstrap ({sr_bt:.2f}) on {est_name}'
        assert 0.90 <= sr_jk <= 1.45, f'Expected jackknife SE ratio near 1 on {est_name}, got {sr_jk:.2f}'
