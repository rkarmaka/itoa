"""Published epigenetic clocks and competing methylome-wide aging metrics (float64).

Every clock uses exact published coefficients and transformations verified against
biolearn (https://github.com/bio-learn/biolearn) and methylCIPHER. Never trains
replacement clocks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CLOCK_SPECS: dict[str, dict] = {
    "Horvath1": {
        "file": "Horvath1.csv",
        "offset": 0.696,
        "anti_trafo": True,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
    "Hannum": {
        "file": "Hannum.csv",
        "offset": 0.0,
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
    "Horvath2": {
        "file": "Horvath2.csv",
        "offset": -0.447119319,
        "anti_trafo": True,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
    "PhenoAge": {
        "file": "PhenoAge.csv",
        "offset": 0.0,  # intercept (60.664) is inside PhenoAge.csv
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
    "DunedinPoAm38": {
        "file": "DunedinPoAm38.csv",
        "offset": 0.0,
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years/year",
    },
    "DNAmTL": {
        "file": "DNAmTL.csv",
        "offset": 0.0,
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "kb",
    },
    "YingCausAge": {
        "file": "YingCausAge.csv",
        "offset": 0.0,
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
    "YingDamAge": {
        "file": "YingDamAge.csv",
        "offset": 0.0,
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
    "YingAdaptAge": {
        "file": "YingAdaptAge.csv",
        "offset": 0.0,
        "anti_trafo": False,
        "imputation": "sesame_450k",
        "requires_age_sex": False,
        "unit": "years",
    },
}


def anti_trafo(x: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Horvath (2013/2018) piecewise inverse age transformation."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x < 0.0, (1.0 + adult_age) * np.exp(x) - 1.0, (1.0 + adult_age) * x + adult_age)


def hybrid_impute_matrix(
    betas: pd.DataFrame,
    reference_series: pd.Series,
    required_probes: list[str],
) -> tuple[np.ndarray, dict]:
    """Build (len(required_probes), n_samples) float64 array using biolearn hybrid imputation:
    - Present probes with partial NaNs: fill NaNs with row mean across dataset samples
      (falling back to reference value if all samples NaN).
    - Completely absent probes: fill with reference_series value (or 0.5 fallback if absent).
    Returns array and exact coverage audit dict.
    """
    n_samples = betas.shape[1]
    n_req = len(required_probes)
    out = np.empty((n_req, n_samples), dtype=np.float64)
    idx_set = set(betas.index.tolist())
    present_mask = np.array([p in idx_set for p in required_probes], dtype=bool)
    n_present = int(present_mask.sum())

    # Fast reindex of present probes
    present_probes = [p for p, ok in zip(required_probes, present_mask) if ok]
    sub = betas.loc[present_probes].to_numpy(dtype=np.float64, copy=True) if present_probes else np.empty((0, n_samples))

    # Row-mean impute sporadic NaNs among present probes
    n_imputed_cells = 0
    if sub.size:
        nan_mask = ~np.isfinite(sub)
        if nan_mask.any():
            n_imputed_cells = int(nan_mask.sum())
            row_means = np.nanmean(sub, axis=1)
            for row_i, probe in enumerate(present_probes):
                if nan_mask[row_i].any():
                    fill = row_means[row_i]
                    if not np.isfinite(fill):
                        fill = float(reference_series.get(probe, 0.5))
                    sub[row_i, nan_mask[row_i]] = fill

    present_pos = np.flatnonzero(present_mask)
    absent_pos = np.flatnonzero(~present_mask)
    if present_pos.size:
        out[present_pos] = sub
    for idx in absent_pos:
        probe = required_probes[idx]
        val = reference_series.get(probe, np.nan)
        out[idx] = float(val) if np.isfinite(val) else 0.5

    coverage = {
        "n_required": n_req,
        "n_present": n_present,
        "coverage_frac": n_present / float(n_req) if n_req else 1.0,
        "n_imputed_cells": n_imputed_cells,
    }
    return out, coverage


def quantile_normalize_using_target(data: np.ndarray, target_values: np.ndarray) -> np.ndarray:
    """Exact biolearn / Belsky DunedinPACE target quantile normalization (float64)."""
    arr = np.array(data, dtype=np.float64, copy=True)
    sorted_target = np.sort(np.asarray(target_values, dtype=np.float64))
    n_rows = len(sorted_target)
    for col_i in range(arr.shape[1]):
        ranks = rankdata(arr[:, col_i])
        floor_r = np.floor(ranks).astype(np.int64)
        mid = (ranks - floor_r) > 0.4
        lo = np.clip(floor_r - 1, 0, n_rows - 1)
        hi = np.clip(floor_r, 0, n_rows - 1)
        col_out = sorted_target[lo]
        col_out[mid] = 0.5 * (sorted_target[lo[mid]] + sorted_target[hi[mid]])
        arr[:, col_i] = col_out
    return arr


def load_clock_table(path: Path) -> tuple[list[str], np.ndarray, float]:
    """Read two-column biolearn linear clock CSV -> (probes, weights, intercept)."""
    df = pd.read_csv(path)
    c_id, c_w = df.columns[0], df.columns[1]
    is_int = df[c_id].astype(str).str.lower().isin({"intercept", "(intercept)"})
    intercept = float(df.loc[is_int, c_w].sum()) if is_int.any() else 0.0
    sub = df.loc[~is_int].copy()
    probes = sub[c_id].astype(str).tolist()
    weights = sub[c_w].to_numpy(dtype=np.float64)
    return probes, weights, intercept


def predict_linear_clock(
    betas: pd.DataFrame,
    clock_csv: Path,
    ref_medians: pd.Series,
    *,
    offset: float = 0.0,
    use_anti_trafo: bool = False,
) -> tuple[np.ndarray, dict]:
    """Predict a published linear methylation clock (probes x samples DataFrame)."""
    probes, weights, intercept = load_clock_table(clock_csv)
    mat, cov = hybrid_impute_matrix(betas, ref_medians, probes)
    score = (weights @ mat) + intercept + offset
    if use_anti_trafo:
        score = anti_trafo(score, adult_age=20.0)
    return score.astype(np.float64), cov


def predict_dunedin_pace(
    betas: pd.DataFrame,
    coef_csv: Path,
    gold_means_csv: Path,
) -> tuple[np.ndarray, dict]:
    """Exact published DunedinPACE (Belsky 2022) with 20,000-probe Gold Means quantile normalization."""
    gold_df = pd.read_csv(gold_means_csv, index_col=0)
    gold_series = gold_df["mean"].astype(np.float64)
    gold_probes = gold_series.index.astype(str).tolist()

    probes, weights, intercept = load_clock_table(coef_csv)
    idx_set = set(betas.index.tolist())
    model_cov_n = sum(1 for p in probes if p in idx_set)

    # Step 1: Hybrid-impute onto the 20,000 Gold Standard background probes
    bg_mat, bg_cov = hybrid_impute_matrix(betas, gold_series, gold_probes)
    # Step 2: Quantile-normalize every sample against sorted Gold Means
    norm_mat = quantile_normalize_using_target(bg_mat, gold_series.to_numpy(dtype=np.float64))
    # Step 3: Project onto the 173 DunedinPACE CpGs
    probe_to_row = {p: i for i, p in enumerate(gold_probes)}
    row_idx = np.array([probe_to_row[p] for p in probes], dtype=np.int64)
    scores = (weights @ norm_mat[row_idx]) + intercept
    cov = {
        "n_required": len(probes),
        "n_present": model_cov_n,
        "coverage_frac": model_cov_n / float(len(probes)),
        "bg_coverage_frac": bg_cov["coverage_frac"],
        "n_imputed_cells": bg_cov["n_imputed_cells"],
    }
    return scores.astype(np.float64), cov


def predict_grimage(
    betas: pd.DataFrame,
    grimage_csv: Path,
    ref_medians: pd.Series,
    ages: np.ndarray,
    is_female: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict]:
    """Exact published GrimAgeV1 / GrimAgeV2 (Lu 2019 / Lu 2022).

    Parameters
    ----------
    betas : DataFrame (probes x samples)
    grimage_csv : Path to biolearn GrimAgeV1.csv or GrimAgeV2.csv
    ref_medians : Series of sesame_450k_median imputation values
    ages : (n_samples,) float64 chronological ages in years
    is_female : (n_samples,) float64 indicator (1.0 for female, 0.0 for male)
    """
    ages = np.asarray(ages, dtype=np.float64)
    is_female = np.asarray(is_female, dtype=np.float64)
    n_samples = betas.shape[1]
    if ages.shape != (n_samples,) or is_female.shape != (n_samples,):
        raise ValueError("ages and is_female must align with betas columns")

    coef_df = pd.read_csv(grimage_csv)
    cpg_rows = coef_df[~coef_df["Y.pred"].isin(["COX", "transform"])]
    req_cpgs = sorted(set(cpg_rows["var"].astype(str)) - {"Intercept", "Age", "Female"})
    mat, cov = hybrid_impute_matrix(betas, ref_medians, req_cpgs)
    cpg_to_idx = {p: i for i, p in enumerate(req_cpgs)}

    sub_scores: dict[str, np.ndarray] = {"Age": ages, "Female": is_female}
    cox_weights: dict[str, float] = {}
    transform: dict[str, float] = {}

    for y_pred, grp in coef_df.groupby("Y.pred"):
        if y_pred == "COX":
            cox_weights = dict(zip(grp["var"].astype(str), grp["beta"].astype(float)))
        elif y_pred == "transform":
            transform = dict(zip(grp["var"].astype(str), grp["beta"].astype(float)))
        else:
            acc = np.zeros(n_samples, dtype=np.float64)
            vars_list = grp["var"].astype(str).tolist()
            betas_list = grp["beta"].to_numpy(dtype=np.float64)
            cpg_i = []
            cpg_w = []
            for v, w in zip(vars_list, betas_list):
                if v == "Intercept":
                    acc += w
                elif v == "Age":
                    acc += w * ages
                elif v == "Female":
                    acc += w * is_female
                elif v in cpg_to_idx:
                    cpg_i.append(cpg_to_idx[v])
                    cpg_w.append(w)
            if cpg_i:
                acc += np.asarray(cpg_w, dtype=np.float64) @ mat[np.asarray(cpg_i, dtype=np.int64)]
            sub_scores[str(y_pred)] = acc

    cox = np.zeros(n_samples, dtype=np.float64)
    for k, w in cox_weights.items():
        cox += w * sub_scores[k]
    y_std = (cox - transform["m_cox"]) / transform["sd_cox"]
    grimage = y_std * transform["sd_age"] + transform["m_age"]
    out = {"DNAmGrimAge": grimage, **sub_scores}
    return out, cov


def compute_all_clocks(
    betas: pd.DataFrame,
    biolearn_data_dir: Path,
    *,
    ages: np.ndarray | None = None,
    is_female: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Compute the full benchmark suite of published clocks on a (probes x samples) beta DataFrame."""
    sesame_df = pd.read_csv(biolearn_data_dir / "sesame_450k_median.csv", index_col=0)
    ref_med = sesame_df["median"].astype(np.float64)

    cols: dict[str, np.ndarray] = {}
    covs: dict[str, dict] = {}

    for name, spec in CLOCK_SPECS.items():
        vals, cov = predict_linear_clock(
            betas,
            biolearn_data_dir / spec["file"],
            ref_med,
            offset=spec["offset"],
            use_anti_trafo=spec["anti_trafo"],
        )
        cols[name] = vals
        covs[name] = cov

    # DunedinPACE
    pace_vals, pace_cov = predict_dunedin_pace(
        betas,
        biolearn_data_dir / "DunedinPACE.csv",
        biolearn_data_dir / "DunedinPACE_Gold_Means.csv",
    )
    cols["DunedinPACE"] = pace_vals
    covs["DunedinPACE"] = pace_cov

    # GrimAgeV1 & GrimAgeV2 (computed per-sample wherever chronological age & sex are finite; NaN otherwise)
    valid_as = (
        ages is not None
        and is_female is not None
        and np.any(np.isfinite(ages) & np.isfinite(is_female))
    )
    for gname, fname in [("GrimAgeV1", "GrimAgeV1.csv"), ("GrimAgeV2", "GrimAgeV2.csv")]:
        if valid_as:
            ok_m = np.isfinite(ages) & np.isfinite(is_female)
            safe_age = np.where(ok_m, ages, 50.0)
            safe_fem = np.where(ok_m, is_female, 0.0)
            res, gcov = predict_grimage(betas, biolearn_data_dir / fname, ref_med, safe_age, safe_fem)
            cols[gname] = np.where(ok_m, res["DNAmGrimAge"], np.nan)
            gcov["n_valid_age_sex"] = int(ok_m.sum())
            covs[gname] = gcov
            if gname == "GrimAgeV2":
                # Keep key GrimAge2 surrogate components for diagnostic comparison
                for comp in ("DNAmPACKYRS", "DNAmGDF15", "DNAmPAI1", "DNAmlogCRP", "DNAmlogA1C"):
                    if comp in res:
                        cols[f"Grim2_{comp}"] = np.where(ok_m, res[comp], np.nan)
        else:
            cols[gname] = np.full(betas.shape[1], np.nan, dtype=np.float64)
            covs[gname] = {"n_required": 1030, "n_present": 0, "coverage_frac": 0.0, "note": "age_or_sex_missing"}

    return pd.DataFrame(cols, index=betas.columns), covs


def clock_cpg_sets(biolearn_data_dir: Path) -> dict[str, set[str]]:
    """Return exact CpG probe sets for each primary benchmark clock and their union."""
    sets: dict[str, set[str]] = {}
    for name in ("Horvath1", "Hannum", "Horvath2", "PhenoAge", "DunedinPACE", "DunedinPoAm38"):
        fname = "DunedinPACE.csv" if name == "DunedinPACE" else CLOCK_SPECS[name]["file"]
        probes, _, _ = load_clock_table(biolearn_data_dir / fname)
        sets[name] = set(probes)
    for gname, fname in [("GrimAgeV1", "GrimAgeV1.csv"), ("GrimAgeV2", "GrimAgeV2.csv")]:
        df = pd.read_csv(biolearn_data_dir / fname)
        sub = df[~df["Y.pred"].isin(["COX", "transform"])]
        sets[gname] = set(sub["var"].astype(str)) - {"Intercept", "Age", "Female"}
    union: set[str] = set()
    for s in sets.values():
        union |= s
    sets["Clock_Union"] = union
    return sets


def epigenetic_mutation_load(
    P: np.ndarray,
    ref_q1: np.ndarray,
    ref_q3: np.ndarray,
) -> np.ndarray:
    """Gentilini (2015) Epigenetic Mutation Load (EML) relative to independent reference IQR bounds.

    P: (n_samples, n_cpgs) float64; ref_q1, ref_q3: (n_cpgs,) reference quartiles.
    Returns fraction of CpGs outside [Q1 - 3*IQR, Q3 + 3*IQR] per sample.
    """
    P = np.asarray(P, dtype=np.float64)
    iqr = np.asarray(ref_q3, dtype=np.float64) - np.asarray(ref_q1, dtype=np.float64)
    lo = np.asarray(ref_q1, dtype=np.float64) - 3.0 * iqr
    hi = np.asarray(ref_q3, dtype=np.float64) + 3.0 * iqr
    outliers = (P < lo[None, :]) | (P > hi[None, :])
    return outliers.mean(axis=1, dtype=np.float64)


def epigenetic_instability_score(
    P: np.ndarray,
    ref_mean: np.ndarray,
    ref_sd: np.ndarray,
    *,
    sd_floor: float = 0.01,
) -> np.ndarray:
    """Mean absolute standardized z-deviation from an independent youthful reference."""
    P = np.asarray(P, dtype=np.float64)
    denom = np.maximum(np.asarray(ref_sd, dtype=np.float64), float(sd_floor))
    return np.mean(np.abs(P - np.asarray(ref_mean, dtype=np.float64)[None, :]) / denom[None, :], axis=1, dtype=np.float64)
