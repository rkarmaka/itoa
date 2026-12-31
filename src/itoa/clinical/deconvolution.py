"""Reference-based blood cell-type deconvolution via constrained simplex quadratic programming.

Implements Houseman / Salas (EPIC 6-cell, 12-cell) and Reinius (450K 6-cell) projection:
    min_w  0.5 * || R w - y ||_2^2   subject to  w >= 0,  sum(w) = 1
solved per sample in float64 with analytic gradient via scipy SLSQP.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def solve_simplex_qp(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve min_w ||R w - y||_2^2 s.t. w >= 0, sum(w) = 1 in float64."""
    R = np.asarray(R, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    k = R.shape[1]
    RtR = R.T @ R
    Rty = R.T @ y

    def fun_and_jac(w: np.ndarray) -> tuple[float, np.ndarray]:
        diff = R @ w - y
        val = 0.5 * float(diff @ diff)
        grad = RtR @ w - Rty
        return val, grad

    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    res = minimize(
        fun_and_jac,
        w0,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(w.sum())
    return (w / s) if s > 0 else w0


def deconvolve_blood(
    betas: pd.DataFrame,
    reference_csv: Path,
) -> tuple[pd.DataFrame, dict]:
    """Estimate leukocyte cell-type proportions for a (probes x samples) beta DataFrame.

    Drops reference probes that are absent or contain any non-finite value across the sample;
    handles sporadic per-sample missingness by solving each sample on its finite shared probes.
    """
    ref = pd.read_csv(reference_csv, index_col=0).astype(np.float64)
    shared = ref.index.intersection(betas.index)
    if len(shared) < 50:
        raise ValueError(f"Too few shared deconvolution probes ({len(shared)}) for {reference_csv.name}")

    R_full = ref.loc[shared].to_numpy(dtype=np.float64)
    Y_full = betas.loc[shared].to_numpy(dtype=np.float64)
    cell_types = list(ref.columns)

    n_samples = Y_full.shape[1]
    props = np.empty((n_samples, len(cell_types)), dtype=np.float64)
    rmses = np.empty(n_samples, dtype=np.float64)
    finite_all = np.isfinite(Y_full)

    for i in range(n_samples):
        ok = finite_all[:, i]
        if int(ok.sum()) < 30:
            props[i] = np.nan
            rmses[i] = np.nan
            continue
        Ri = R_full[ok]
        yi = Y_full[ok, i]
        w = solve_simplex_qp(Ri, yi)
        props[i] = w
        rmses[i] = float(np.sqrt(np.mean((Ri @ w - yi) ** 2)))

    out = pd.DataFrame(props, index=betas.columns, columns=cell_types)
    out["deconv_rmse"] = rmses
    info = {
        "reference_panel": reference_csv.name,
        "n_panel_probes": int(len(ref)),
        "n_shared_probes": int(len(shared)),
        "mean_fit_rmse": float(np.nanmean(rmses)),
        "cell_types": cell_types,
    }
    return out, info


def standardize_cell_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map biolearn/GEO cell-type column names onto canonical 6-cell names:
    ['Neu', 'CD4T', 'CD8T', 'NK', 'Bcell', 'Mono']."""
    mapping = {
        "neutrophil": "Neu",
        "neu": "Neu",
        "cd4_t_cell": "CD4T",
        "cd4t": "CD4T",
        "cd8_t_cell": "CD8T",
        "cd8t": "CD8T",
        "nk_cell": "NK",
        "nk": "NK",
        "b_cell": "Bcell",
        "bcell": "Bcell",
        "monocyte": "Mono",
        "mono": "Mono",
    }
    out = {}
    for col in df.columns:
        key = col.strip().lower()
        if key in mapping:
            out[mapping[key]] = df[col].to_numpy(dtype=np.float64)
    res = pd.DataFrame(out, index=df.index)
    if "deconv_rmse" in df.columns:
        res["deconv_rmse"] = df["deconv_rmse"].to_numpy(dtype=np.float64)
    return res
