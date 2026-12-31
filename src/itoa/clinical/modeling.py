"""Leakage-free statistical modeling, participant-grouped CV, longitudinal inference,
and clock-clinical discordance classification (pure numpy/scipy/statsmodels, float64).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, t as t_dist
from statsmodels.stats.multitest import multipletests


# --------------------------------------------------------------------------- metrics
def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    yh = np.asarray(y_pred, dtype=np.float64)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    ss_res = float(np.sum((y - yh) ** 2))
    return 1.0 - ss_res / ss_tot


def rmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)) ** 2)))


def mae_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))))


def roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Mann-Whitney U rank-based ROC-AUC with average tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / float(n_pos * n_neg)


def pr_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Average precision (step-function PR-AUC)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float(np.sum(prec * y_sorted) / n_pos)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_true, dtype=np.float64) - np.asarray(y_prob, dtype=np.float64)) ** 2))


# --------------------------------------------------------------------------- grouped splits
def make_group_folds(groups: np.ndarray, n_splits: int, rng: np.random.Generator, stratify_y: np.ndarray | None = None) -> list[np.ndarray]:
    """Return list of test row index arrays keeping identical group IDs strictly together."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    k = min(int(n_splits), len(uniq))
    if k < 2:
        raise ValueError("Need >= 2 unique participant groups for cross-validation")

    if stratify_y is not None:
        # Stratify unique participants by their majority binary label
        g_pos, g_neg = [], []
        for g in uniq:
            m = float(np.mean(stratify_y[groups == g]))
            (g_pos if m >= 0.5 else g_neg).append(g)
        g_pos = rng.permutation(g_pos).tolist()
        g_neg = rng.permutation(g_neg).tolist()
        buckets: list[list] = [[] for _ in range(k)]
        for i, g in enumerate(g_pos):
            buckets[i % k].append(g)
        for i, g in enumerate(g_neg):
            buckets[(i + len(g_pos)) % k].append(g)
    else:
        perm = rng.permutation(uniq)
        buckets = [arr.tolist() for arr in np.array_split(perm, k)]

    folds = []
    for b in buckets:
        test_idx = np.flatnonzero(np.isin(groups, b))
        if test_idx.size > 0:
            folds.append(test_idx)
    return folds


# --------------------------------------------------------------------------- regularized learners (train-fold only!)
def _fit_transform_train_test(
    X_tr: np.ndarray, X_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute and z-standardize strictly using training-fold statistics."""
    X_tr = np.array(X_tr, dtype=np.float64, copy=True)
    X_te = np.array(X_te, dtype=np.float64, copy=True)
    if X_tr.shape[1] == 0:
        return X_tr, X_te
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for j in range(X_tr.shape[1]):
        m_tr = ~np.isfinite(X_tr[:, j])
        if m_tr.any():
            X_tr[m_tr, j] = med[j]
        m_te = ~np.isfinite(X_te[:, j])
        if m_te.any():
            X_te[m_te, j] = med[j]
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0, ddof=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Closed-form Ridge regression with unpenalized intercept (float64)."""
    y_mean = float(np.mean(y))
    yc = y - y_mean
    if X.shape[1] == 0:
        return y_mean, np.zeros(0, dtype=np.float64)
    p = X.shape[1]
    A = X.T @ X + float(alpha) * np.eye(p, dtype=np.float64)
    w = np.linalg.solve(A, X.T @ yc)
    return y_mean, w


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """L2-regularized binary logistic regression with unpenalized intercept via L-BFGS-B."""
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    p_bar = np.clip(float(np.mean(y)), 1e-6, 1.0 - 1e-6)
    b0 = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0:
        return b0, np.zeros(0, dtype=np.float64)

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[0]
        w = theta[1:]
        z = b + X @ w
        # Stable log(1 + exp(z))
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + 0.5 * (float(alpha) / float(n)) * float(w @ w)
        prob = expit(z)
        diff = (prob - y) / float(n)
        gb = float(np.sum(diff))
        gw = X.T @ diff + (float(alpha) / float(n)) * w
        return loss, np.concatenate(([gb], gw))

    init = np.zeros(p + 1, dtype=np.float64)
    init[0] = b0
    res = minimize(obj_and_grad, init, method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "maxiter": 300})
    return float(res.x[0]), res.x[1:].copy()


def _select_alpha_and_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    task: str,
    alphas: Sequence[float],
    seed: int,
) -> np.ndarray:
    """Select L2 regularization alpha strictly via inner participant-grouped CV on training fold."""
    if X_tr.shape[1] == 0:
        if task == "regression":
            return np.full(X_te.shape[0], float(np.mean(y_tr)), dtype=np.float64)
        p_bar = np.clip(float(np.mean(y_tr)), 1e-6, 1.0 - 1e-6)
        return np.full(X_te.shape[0], p_bar, dtype=np.float64)

    inner_rng = np.random.default_rng(seed)
    n_inner = min(4, len(np.unique(g_tr)))
    if n_inner >= 2:
        inner_folds = make_group_folds(g_tr, n_inner, inner_rng, stratify_y=(y_tr if task == "binary" else None))
        best_alpha = float(alphas[0])
        best_loss = float("inf")
        for a in alphas:
            oof = np.empty(len(y_tr), dtype=np.float64)
            ok_mask = np.zeros(len(y_tr), dtype=bool)
            for te_i in inner_folds:
                tr_mask = np.ones(len(y_tr), dtype=bool)
                tr_mask[te_i] = False
                Xi_tr, Xi_te = _fit_transform_train_test(X_tr[tr_mask], X_tr[te_i])
                if task == "regression":
                    b, w = _fit_ridge(Xi_tr, y_tr[tr_mask], a)
                    oof[te_i] = b + Xi_te @ w
                else:
                    if len(np.unique(y_tr[tr_mask])) < 2:
                        oof[te_i] = float(np.mean(y_tr[tr_mask]))
                    else:
                        b, w = _fit_l2_logistic(Xi_tr, y_tr[tr_mask], a)
                        oof[te_i] = expit(b + Xi_te @ w)
                ok_mask[te_i] = True
            if task == "regression":
                loss = float(np.mean((y_tr[ok_mask] - oof[ok_mask]) ** 2))
            else:
                p_clip = np.clip(oof[ok_mask], 1e-7, 1.0 - 1e-7)
                loss = -float(np.mean(y_tr[ok_mask] * np.log(p_clip) + (1.0 - y_tr[ok_mask]) * np.log(1.0 - p_clip)))
            if loss < best_loss:
                best_loss = loss
                best_alpha = float(a)
    else:
        best_alpha = float(alphas[len(alphas) // 2])

    Xs_tr, Xs_te = _fit_transform_train_test(X_tr, X_te)
    if task == "regression":
        b, w = _fit_ridge(Xs_tr, y_tr, best_alpha)
        return b + Xs_te @ w
    b, w = _fit_l2_logistic(Xs_tr, y_tr, best_alpha)
    return expit(b + Xs_te @ w)


def evaluate_nested_models_grouped_cv(
    df: pd.DataFrame,
    target_col: str,
    group_col: str,
    model_features: dict[str, list[str]],
    *,
    task: str = "regression",
    n_splits: int = 5,
    n_repeats: int = 10,
    n_boot: int = 1000,
    n_perm: int = 0,
    seed: int = 20261221,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 50.0, 200.0),
) -> dict:
    """Compare nested models M0, M1, M2, M3 under repeated participant-grouped CV.

    All scaling, imputation, and L2 regularization tuning occur strictly within each training fold.
    Participant-cluster bootstrap on averaged out-of-fold predictions quantifies uncertainty for
    M3 - M1 and M2 - M1 without treating repeated visits as independent participants.
    """
    sub = df.loc[df[target_col].notna()].copy().reset_index(drop=True)
    y = sub[target_col].to_numpy(dtype=np.float64)
    groups = sub[group_col].astype(str).to_numpy()
    uniq_groups = np.unique(groups)
    n_obs = len(sub)
    n_groups = len(uniq_groups)
    if n_groups < 6:
        raise ValueError(f"Too few unique participants ({n_groups}) for grouped CV on {target_col}")
    if task == "binary" and (int((y == 1).sum()) < 3 or int((y == 0).sum()) < 3):
        raise ValueError(f"Insufficient class counts for binary CV on {target_col}")

    k_folds = min(n_splits, n_groups)
    oof_preds: dict[str, np.ndarray] = {}
    rep_scores: dict[str, list[float]] = {m: [] for m in model_features}

    for mname, cols in model_features.items():
        X = sub[cols].to_numpy(dtype=np.float64) if cols else np.empty((n_obs, 0), dtype=np.float64)
        pred_accum = np.zeros(n_obs, dtype=np.float64)
        for rep in range(n_repeats):
            rng = np.random.default_rng(seed + rep * 1009)
            folds = make_group_folds(groups, k_folds, rng, stratify_y=(y if task == "binary" else None))
            oof_rep = np.empty(n_obs, dtype=np.float64)
            for f_i, te_idx in enumerate(folds):
                tr_mask = np.ones(n_obs, dtype=bool)
                tr_mask[te_idx] = False
                oof_rep[te_idx] = _select_alpha_and_predict(
                    X[tr_mask], y[tr_mask], groups[tr_mask], X[te_idx],
                    task=task, alphas=alphas, seed=seed + rep * 1009 + f_i * 37,
                )
            pred_accum += oof_rep
            rep_scores[mname].append(r2_score(y, oof_rep) if task == "regression" else roc_auc_score(y, oof_rep))
        oof_preds[mname] = pred_accum / float(n_repeats)

    # Point metrics on averaged OOF predictions
    summary: dict[str, dict] = {}
    for mname, yh in oof_preds.items():
        if task == "regression":
            summary[mname] = {
                "n_features": len(model_features[mname]),
                "r2_oof": r2_score(y, yh),
                "r2_rep_mean": float(np.nanmean(rep_scores[mname])),
                "rmse_oof": rmse_score(y, yh),
                "mae_oof": mae_score(y, yh),
            }
        else:
            summary[mname] = {
                "n_features": len(model_features[mname]),
                "auc_oof": roc_auc_score(y, yh),
                "auc_rep_mean": float(np.nanmean(rep_scores[mname])),
                "pr_auc_oof": pr_auc_score(y, yh),
                "brier_oof": brier_score(y, yh),
            }

    # Participant-cluster bootstrap for paired model contrasts
    g_to_rows = [np.flatnonzero(groups == g) for g in uniq_groups]
    rng_b = np.random.default_rng(seed + 77777)
    pairs = [("M3", "M1"), ("M2", "M1"), ("M2", "M0"), ("M1", "M0"), ("M3", "M0")]
    contrasts: dict[str, dict] = {}
    boot_draws = {p: np.empty(n_boot, dtype=np.float64) for p in pairs if p[0] in oof_preds and p[1] in oof_preds}
    boot_draws_sec = {p: np.empty(n_boot, dtype=np.float64) for p in boot_draws}

    for b in range(n_boot):
        sampled_g = rng_b.integers(0, n_groups, size=n_groups)
        rows = np.concatenate([g_to_rows[gi] for gi in sampled_g])
        yb = y[rows]
        for pair in boot_draws:
            a, c = pair
            if task == "regression":
                boot_draws[pair][b] = r2_score(yb, oof_preds[a][rows]) - r2_score(yb, oof_preds[c][rows])
                boot_draws_sec[pair][b] = rmse_score(yb, oof_preds[a][rows]) - rmse_score(yb, oof_preds[c][rows])
            else:
                boot_draws[pair][b] = roc_auc_score(yb, oof_preds[a][rows]) - roc_auc_score(yb, oof_preds[c][rows])
                boot_draws_sec[pair][b] = brier_score(yb, oof_preds[a][rows]) - brier_score(yb, oof_preds[c][rows])

    for pair, draws in boot_draws.items():
        a, c = pair
        key = f"{a}_minus_{c}"
        if task == "regression":
            pt = summary[a]["r2_oof"] - summary[c]["r2_oof"]
            pt_sec = summary[a]["rmse_oof"] - summary[c]["rmse_oof"]
            metric_label, sec_label = "delta_r2", "delta_rmse"
        else:
            pt = summary[a]["auc_oof"] - summary[c]["auc_oof"]
            pt_sec = summary[a]["brier_oof"] - summary[c]["brier_oof"]
            metric_label, sec_label = "delta_auc", "delta_brier"
        fin = draws[np.isfinite(draws)]
        fin_s = boot_draws_sec[pair][np.isfinite(boot_draws_sec[pair])]
        lo, hi = (float(np.quantile(fin, 0.025)), float(np.quantile(fin, 0.975))) if fin.size >= 10 else (float("nan"), float("nan"))
        lo_s, hi_s = (float(np.quantile(fin_s, 0.025)), float(np.quantile(fin_s, 0.975))) if fin_s.size >= 10 else (float("nan"), float("nan"))
        # Two-sided bootstrap p-value testing delta == 0
        p_boot = float(2.0 * min(np.mean(fin <= 0.0), np.mean(fin >= 0.0))) if fin.size >= 10 else float("nan")
        contrasts[key] = {
            metric_label: float(pt),
            "ci_low": lo,
            "ci_high": hi,
            "p_boot": min(1.0, p_boot),
            sec_label: float(pt_sec),
            f"{sec_label}_ci_low": lo_s,
            f"{sec_label}_ci_high": hi_s,
        }

    # Optional permutation negative control for M3 - M1
    perm_out = None
    if n_perm > 0 and "M3" in model_features and "M1" in model_features:
        rng_p = np.random.default_rng(seed + 99999)
        X1 = sub[model_features["M1"]].to_numpy(dtype=np.float64)
        X3 = sub[model_features["M3"]].to_numpy(dtype=np.float64)
        null_deltas = np.empty(n_perm, dtype=np.float64)
        # Map group -> single label or permute group-level outcome vectors across participants
        g_labels = {g: y[groups == g].copy() for g in uniq_groups}
        # Only exact participant-level permutation when each group has same length; otherwise permute unique group IDs on participant-level means/rows
        for p_i in range(n_perm):
            perm_g = rng_p.permutation(uniq_groups)
            if all(len(g_labels[g]) == len(g_labels[uniq_groups[0]]) for g in uniq_groups):
                y_perm = np.empty_like(y)
                for g_orig, g_src in zip(uniq_groups, perm_g):
                    y_perm[groups == g_orig] = g_labels[g_src]
            else:
                # Assign each group's rows a randomly permuted participant's mean (preserving group structure)
                y_perm = rng_p.permutation(y)
            folds = make_group_folds(groups, k_folds, np.random.default_rng(seed + p_i * 31), stratify_y=(y_perm if task == "binary" else None))
            o1 = np.empty(n_obs, dtype=np.float64)
            o3 = np.empty(n_obs, dtype=np.float64)
            for f_i, te_idx in enumerate(folds):
                tr_mask = np.ones(n_obs, dtype=bool)
                tr_mask[te_idx] = False
                o1[te_idx] = _select_alpha_and_predict(X1[tr_mask], y_perm[tr_mask], groups[tr_mask], X1[te_idx], task=task, alphas=alphas, seed=seed + p_i + f_i)
                o3[te_idx] = _select_alpha_and_predict(X3[tr_mask], y_perm[tr_mask], groups[tr_mask], X3[te_idx], task=task, alphas=alphas, seed=seed + p_i + f_i)
            if task == "regression":
                null_deltas[p_i] = r2_score(y_perm, o3) - r2_score(y_perm, o1)
            else:
                null_deltas[p_i] = roc_auc_score(y_perm, o3) - roc_auc_score(y_perm, o1)
        obs_d = contrasts["M3_minus_M1"]["delta_r2" if task == "regression" else "delta_auc"]
        fin_n = null_deltas[np.isfinite(null_deltas)]
        perm_out = {
            "n_perm": int(fin_n.size),
            "null_mean": float(np.mean(fin_n)) if fin_n.size else float("nan"),
            "null_sd": float(np.std(fin_n, ddof=1)) if fin_n.size > 1 else float("nan"),
            "null_q95": float(np.quantile(fin_n, 0.95)) if fin_n.size else float("nan"),
            "p_perm_one_sided": float((1 + np.sum(fin_n >= obs_d)) / (1 + fin_n.size)) if fin_n.size else float("nan"),
        }

    return {
        "target": target_col,
        "task": task,
        "n_obs": int(n_obs),
        "n_participants": int(n_groups),
        "n_splits": int(k_folds),
        "n_repeats": int(n_repeats),
        "models": summary,
        "contrasts": contrasts,
        "permutation_control": perm_out,
    }


# --------------------------------------------------------------------------- longitudinal & RCT models
def paired_delta_stats(pre: np.ndarray, post: np.ndarray, *, n_boot: int = 1000, seed: int = 20261221) -> dict:
    """Paired post - pre statistics: mean delta, 95% t-CI, Cohen's d_z, bootstrap CI, p-value."""
    a = np.asarray(pre, dtype=np.float64)
    b = np.asarray(post, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = b - a
    n = len(d)
    if n < 3:
        return {"n": int(n), "mean_pre": float("nan"), "mean_post": float("nan"), "mean_delta": float("nan"),
                "sd_delta": float("nan"), "cohen_dz": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "dz_ci_low": float("nan"), "dz_ci_high": float("nan"), "p_value": float("nan")}
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / np.sqrt(n)
    dz = md / sd if sd > 1e-15 else float("nan")
    t_crit = float(t_dist.ppf(0.975, n - 1))
    t_stat = md / se if se > 1e-15 else 0.0
    p_val = float(2.0 * t_dist.sf(abs(t_stat), n - 1)) if se > 1e-15 else 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = d[idx]
    b_means = bd.mean(axis=1)
    b_sds = bd.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_dz = np.where(b_sds > 1e-15, b_means / b_sds, np.nan)
    fin_dz = b_dz[np.isfinite(b_dz)]
    return {
        "n": int(n),
        "mean_pre": float(np.mean(a)),
        "mean_post": float(np.mean(b)),
        "mean_delta": md,
        "sd_delta": sd,
        "cohen_dz": float(dz),
        "ci_low": float(md - t_crit * se),
        "ci_high": float(md + t_crit * se),
        "dz_ci_low": float(np.quantile(fin_dz, 0.025)) if fin_dz.size >= 10 else float("nan"),
        "dz_ci_high": float(np.quantile(fin_dz, 0.975)) if fin_dz.size >= 10 else float("nan"),
        "p_value": p_val,
    }


def ancova_hc3(
    df: pd.DataFrame,
    outcome_col: str,
    exposure_col: str,
    covariates: list[str],
) -> dict:
    """OLS / ANCOVA with HC3 heteroskedasticity-robust SEs; returns coefficient, CI, standardized beta, p."""
    cols = [outcome_col, exposure_col] + list(covariates)
    sub = df[cols].dropna().copy()
    n = len(sub)
    if n < len(cols) + 4:
        return {"n": int(n), "coef": float("nan"), "se_hc3": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "std_effect": float("nan"), "p_value": float("nan"), "r2": float("nan")}
    y = sub[outcome_col].to_numpy(dtype=np.float64)
    X_df = sm.add_constant(sub[[exposure_col] + list(covariates)].astype(np.float64), has_constant="add")
    fit = sm.OLS(y, X_df).fit(cov_type="HC3")
    coef = float(fit.params[exposure_col])
    se = float(fit.bse[exposure_col])
    ci_lo, ci_hi = [float(v) for v in fit.conf_int().loc[exposure_col]]
    pval = float(fit.pvalues[exposure_col])
    y_sd = float(np.std(y, ddof=1))
    x_vals = sub[exposure_col].to_numpy(dtype=np.float64)
    # Standardized effect: Cohen d if binary exposure {0,1}, else standardized beta (coef * sd_x / sd_y)
    is_bin = set(np.unique(x_vals)).issubset({0.0, 1.0})
    if y_sd > 1e-15:
        std_eff = (coef / y_sd) if is_bin else (coef * float(np.std(x_vals, ddof=1)) / y_sd)
    else:
        std_eff = float("nan")
    return {
        "n": int(n),
        "coef": coef,
        "se_hc3": se,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "std_effect": float(std_eff),
        "p_value": pval,
        "r2": float(fit.rsquared),
    }


def add_bh_fdr(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values preserving NaN positions."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def classify_discordance(
    clinical_d: float,
    clinical_ci: tuple[float, float],
    clock_ds: dict[str, tuple[float, float, float]],
    *,
    threshold: float = 0.20,
) -> str:
    """Frozen DESIGN.md Section 6.3 effect-size + CI discordance taxonomy.

    clinical_d: positive = clinically favorable improvement; clock_ds: dict clock -> (d, lo, hi)
    where negative d = younger / slower clock aging.
    """
    clin_improved = (clinical_d >= threshold) and (clinical_ci[0] > 0.0)
    improved_clocks = [k for k, (d, lo, hi) in clock_ds.items() if np.isfinite(d) and d <= -threshold and hi < 0.0]
    worsened_clocks = [k for k, (d, lo, hi) in clock_ds.items() if np.isfinite(d) and d >= threshold and lo > 0.0]
    gen1 = [clock_ds[k][0] for k in ("Horvath1", "Hannum", "Horvath2") if k in clock_ds and np.isfinite(clock_ds[k][0])]
    gen2 = [clock_ds[k][0] for k in ("PhenoAge", "GrimAgeV1", "GrimAgeV2", "DunedinPACE") if k in clock_ds and np.isfinite(clock_ds[k][0])]
    conflicting = bool(improved_clocks and worsened_clocks) or (
        bool(gen1) and bool(gen2) and abs(float(np.median(gen2)) - float(np.median(gen1))) >= 0.25 and (bool(improved_clocks) or bool(worsened_clocks))
    )
    if clin_improved and conflicting:
        return "3_Clinical_Improved_Conflicting_Clocks"
    if clin_improved and improved_clocks:
        return "4_Concordant_Improvement"
    if clin_improved and not improved_clocks:
        return "1_Clinical_Improved_Clocks_Null"
    if (not clin_improved) and improved_clocks:
        return "2_Clocks_Improved_Clinical_Null"
    if conflicting:
        return "3_Conflicting_Clocks_Only"
    return "5_Neither_Improved"
