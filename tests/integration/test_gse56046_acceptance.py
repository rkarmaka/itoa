"""Post-rerun acceptance test specification for the GSE56046 MESA CD14+ benchmark (ADR-0011).

DO NOT run until the PI approves and executes a re-run of ``gse56046_cd14_benchmark``::

    itoa study run gse56046_cd14_benchmark --overwrite
    pytest -m acceptance tests/test_gse56046_acceptance.py

Verifies that after re-running with ADR-0011 Round-2 covariate standardization (per-band dispersion-shrinkage
correction + refit-theta_hat donor bootstrap), ``results/studies/gse56046_cd14_benchmark/primary/band_contrasts.csv``
matches the locked ``final_robustness`` R3 values (``results/itoa_framework_final/final_robustness/EXECUTIVE_SUMMARY.md``)
within stated tolerances and satisfies exact ITOA mathematical identities.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / 'results' / 'discovery' / 'gse56046_cd14_benchmark'
PRIMARY_BC = BENCH_DIR / 'primary' / 'band_contrasts.csv'
MASK_SENS_BC = BENCH_DIR / 'primary__mask_sensitivity' / 'band_contrasts.csv'
SENS_BC = BENCH_DIR / 'demographics_and_well_only' / 'band_contrasts.csv'
PRIMARY_MANIFEST = BENCH_DIR / 'primary' / 'run_manifest.json'

# Locked final_robustness R3 headline targets (65-74 vs 45-54, MESA CD14+ monocytes):
# Source: results/itoa_framework_final/final_robustness/EXECUTIVE_SUMMARY.md
R3_DELTA_D = 4.73e-4               # 4.73 x 10^-4 beta^2 (R3 95% CI: [3.60, 5.65] x 10^-4)
R3_DISPERSION_SHARE = 0.940        # 94.0% (R3 95% CI: [92.2%, 95.6%]; REG sensitivity: 92.6%)
R3_L_D_DB = 1.77                   # +1.77 dB (R3 95% CI: [+1.38, +2.10] dB; REG: +1.77 dB)

# Stated acceptance tolerances accounting for known probe-universe (484K vs 360K), reference split
# (198 vs 197 held-out 45-54 donors), and estimator (logit-regression standardization vs R3 entropy balancing) differences:
TOL_DELTA_D = 0.60e-4              # +/- 0.60 x 10^-4 beta^2 (~12.7% relative; R3 CI half-width is ~1.0e-4)
TOL_DISPERSION_SHARE = 0.030       # +/- 3.0 percentage points (spans REG 92.6% through R3 94.0% + CI margin)
TOL_L_D_DB = 0.25                  # +/- 0.25 dB
TOL_IDENTITY_RESIDUAL = 1e-12      # Exact quadratic and KL/MI mathematical identities


def _load_mesa_band_all(path: Path) -> pd.DataFrame:
    if not path.is_file():
        pytest.skip(f'Missing benchmark band contrasts table: {path}')
    df = pd.read_csv(path)
    sub = df[(df['contrast'] == 'mesa_band') & (df['region'] == 'All')].set_index('metric')
    assert not sub.empty, f'No mesa_band All rows found in {path}'
    return sub


@pytest.mark.integration
@pytest.mark.acceptance
def test_gse56046_post_rerun_matches_locked_r3_delta_d_and_dispersion_share():
    """Verify re-run GSE56046 primary mesa_band matches locked final_robustness R3 targets within tolerance."""
    sub = _load_mesa_band_all(PRIMARY_BC)
    manifest = json.loads(PRIMARY_MANIFEST.read_text(encoding='utf-8'))

    # 1. Confirm ADR-0011 Round-2/3 method provenance (shrinkage-corrected + refit-theta_hat jackknife + unconfounded)
    assert 'dispersion_shrinkage_corrected' in sub.columns, 'Stored band_contrasts.csv predates ADR-0011 Round-2; re-run required'
    assert 'inference_method' in sub.columns, 'Stored band_contrasts.csv predates ADR-0011 Round-3; re-run required'
    assert 'estimate_plugin' in sub.columns, 'Stored band_contrasts.csv predates ADR-0011 Round-4 (JBC); re-run required'
    assert str(sub.loc['delta_D', 'inference_method']) == 'jackknife'
    assert bool(sub.loc['delta_D', 'dispersion_shrinkage_corrected']) is True
    assert bool(sub.loc['delta_D', 'band_adjusted']) is True
    assert bool(sub.loc['delta_D', 'covariate_confounded_with_band']) is False
    assert 'refit-theta_hat' in str(sub.loc['delta_D', 'uncertainty'])

    # 2. Exact mathematical identity residuals (< 1e-12) on both plug-in and jackknife bias-corrected estimates
    bc_diag = manifest['study']['band_contrast_residuals']['mesa_band']
    assert float(bc_diag['max_quadratic_residual']) < TOL_IDENTITY_RESIDUAL
    assert float(bc_diag['max_kl_residual']) < TOL_IDENTITY_RESIDUAL
    assert float(bc_diag['max_jbc_quadratic_residual']) < TOL_IDENTITY_RESIDUAL
    assert float(bc_diag['max_jbc_kl_residual']) < TOL_IDENTITY_RESIDUAL

    # 3. Delta D matches locked R3 (4.73e-4 within +/- 0.60e-4, and R3 target lies within 95% CI)
    dD = float(sub.loc['delta_D', 'estimate'])
    dD_lo = float(sub.loc['delta_D', 'ci_low'])
    dD_hi = float(sub.loc['delta_D', 'ci_high'])
    assert abs(dD - R3_DELTA_D) <= TOL_DELTA_D, (
        f'GSE56046 primary delta_D={dD*1e4:.3f}e-4 differs from locked R3 {R3_DELTA_D*1e4:.2f}e-4 '
        f'by more than tolerance {TOL_DELTA_D*1e4:.2f}e-4'
    )
    assert dD_lo <= R3_DELTA_D <= dD_hi, (
        f'Locked R3 delta_D={R3_DELTA_D*1e4:.2f}e-4 lies outside re-run 95% CI '
        f'[{dD_lo*1e4:.3f}, {dD_hi*1e4:.3f}]e-4'
    )

    # 4. Dispersion share matches locked R3 (94.0% within +/- 3.0 percentage points)
    disp_share = float(sub.loc['dispersion_share_delta', 'estimate'])
    assert abs(disp_share - R3_DISPERSION_SHARE) <= TOL_DISPERSION_SHARE, (
        f'GSE56046 primary dispersion_share_delta={disp_share*100:.2f}% differs from locked R3 '
        f'{R3_DISPERSION_SHARE*100:.1f}% by more than +/-{TOL_DISPERSION_SHARE*100:.1f} pp'
    )

    # 5. Relative departure L_D matches locked R3 (+1.77 dB within +/- 0.25 dB) on the
    #    probe-masked primary__mask_sensitivity run (R3 used a filtered probe set, whereas
    #    unmasked SNP/masked probes inflate baseline D_young and shift L_D downward).
    mask_sub = _load_mesa_band_all(MASK_SENS_BC)
    l_d = float(mask_sub.loc['L_D_db', 'estimate'])
    assert abs(l_d - R3_L_D_DB) <= TOL_L_D_DB, (
        f'GSE56046 primary__mask_sensitivity L_D_db={l_d:+.3f} dB differs from locked R3 {R3_L_D_DB:+.2f} dB '
        f'by more than +/-{TOL_L_D_DB:.2f} dB'
    )

    # 6. Exact additivity on the point estimates: delta_D == delta_Bc + delta_s2 and shares sum to 1
    dBc = float(sub.loc['delta_Bc', 'estimate'])
    ds2 = float(sub.loc['delta_s2', 'estimate'])
    drift_share = float(sub.loc['drift_share_delta', 'estimate'])
    assert np.isclose(dD, dBc + ds2, rtol=0.0, atol=1e-12)
    assert np.isclose(disp_share + drift_share, 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.integration
@pytest.mark.acceptance
def test_gse56046_post_rerun_primary_differs_from_demographics_only_sensitivity():
    """Verify primary (with purity covariates) and demographics_and_well_only produce distinct band contrasts."""
    prim = _load_mesa_band_all(PRIMARY_BC)
    sens = _load_mesa_band_all(SENS_BC)
    assert str(prim.loc['delta_D', 'covariates_adjusted']) != str(sens.loc['delta_D', 'covariates_adjusted'])
    assert not np.isclose(
        float(prim.loc['delta_D', 'estimate']),
        float(sens.loc['delta_D', 'estimate']),
        rtol=0.0,
        atol=1e-9,
    )
