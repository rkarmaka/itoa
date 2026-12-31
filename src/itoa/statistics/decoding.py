"""Group-held-out (e.g. donor-held-out) decoding of class labels from methylation profiles.

Mathematical definitions
  * Classifier: multinomial logistic regression with an L2 penalty on the weights (intercepts unpenalised),
    minimising  sum_i w_i * CE_i / sum_i w_i + (lambda / 2) * ||W||^2  with class-balanced sample weights
    w_i = 1 / (C * n_{y_i}). Probabilities are computed as log-softmax scores (no clipping is needed).
  * Feature selection: one-way ANOVA F statistic of each feature across classes, computed from per-class
    sums and sums of squares of the training samples only; the top k features are kept (ties: lower index).
  * Standardisation: training mean and population SD; a held-out value that failed QC is set to the
    training mean (z = 0) and counted.
  * Held-out log loss in bits: -log2 p(true class); the class-balanced mean averages within each class first.
    A uniform guess over C classes scores log2 C bits (2 bits for four classes).
  * Balanced accuracy: mean over classes of the held-out recall.

All data-dependent steps (feature selection, standardisation, imputation values, penalty choice) use the
training samples of the current split only. The penalty is chosen by an inner leave-one-group-out loop on
the training groups, scoring the class-balanced held-out log loss.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

LN2 = float(np.log(2.0))


# ----------------------------------------------------------------------------- metrics
def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    out = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(out, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return out


def balanced_accuracy(y_true, y_pred, n_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    support = cm.sum(axis=1)
    present = support > 0
    return float(np.mean(np.diag(cm)[present] / support[present]))


def log_loss_bits(log_proba: np.ndarray, y_true) -> np.ndarray:
    """Per-sample -log2 p(true class) from natural-log probabilities."""
    y_true = np.asarray(y_true)
    return -log_proba[np.arange(y_true.size), y_true] / LN2


def class_balanced_mean(values, y, n_classes: int) -> float:
    values, y = np.asarray(values, dtype=np.float64), np.asarray(y)
    means = [values[y == c].mean() for c in range(n_classes) if np.any(y == c)]
    return float(np.mean(means))


def class_balanced_weights(y, n_classes: int) -> np.ndarray:
    y = np.asarray(y)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    present = int(np.sum(counts > 0))
    return 1.0 / (present * counts[y])


# ----------------------------------------------------------------------------- classifier
def ridge_objective(theta, X, onehot, w, lam):
    """Penalised weighted cross-entropy and its gradient; theta = [W (p x C) row-major, b (C)]."""
    p, n_classes = X.shape[1], onehot.shape[1]
    W = theta[:p * n_classes].reshape(p, n_classes)
    b = theta[p * n_classes:]
    log_p = log_softmax(X @ W + b, axis=1)
    loss = -np.sum(w[:, None] * onehot * log_p) + 0.5 * lam * np.sum(W * W)
    g = w[:, None] * (np.exp(log_p) - onehot)
    return loss, np.concatenate([(X.T @ g + lam * W).ravel(), g.sum(axis=0)])


def fit_multinomial_ridge(X, y, n_classes: int, lam: float, *, sample_weight=None, init=None,
                          max_iter: int = 2000, gtol: float = 1e-8) -> dict:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n, p = X.shape
    if lam <= 0:
        raise ValueError("lambda must be positive")
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w = w / w.sum()
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), y] = 1.0
    theta0 = np.zeros(p * n_classes + n_classes) if init is None else np.asarray(init, dtype=np.float64)
    res = minimize(ridge_objective, theta0, args=(X, onehot, w, lam), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "gtol": gtol})
    W = res.x[:p * n_classes].reshape(p, n_classes)
    b = res.x[p * n_classes:] - res.x[p * n_classes:].mean()
    return {"W": W, "b": b, "theta": res.x, "converged": bool(res.success), "n_iter": int(res.nit),
            "objective": float(res.fun)}


def predict_log_proba(model: dict, X) -> np.ndarray:
    return log_softmax(np.asarray(X, dtype=np.float64) @ model["W"] + model["b"], axis=1)


# ----------------------------------------------------------------------------- feature statistics
def anova_f(s1: np.ndarray, s2: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """One-way ANOVA F per feature from per-class sums s1 and sums of squares s2 (features x classes)."""
    counts = np.asarray(counts, dtype=np.float64)
    keep = counts > 0
    s1, s2, counts = s1[:, keep], s2[:, keep], counts[keep]
    n_total, k = counts.sum(), counts.size
    if k < 2 or n_total <= k:
        raise ValueError("Need at least two classes and more samples than classes")
    class_term = np.sum(s1 * s1 / counts, axis=1)
    between = class_term - s1.sum(axis=1) ** 2 / n_total
    within = np.maximum(s2.sum(axis=1) - class_term, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (between / (k - 1)) / (within / (n_total - k))
    f[np.isnan(f)] = 0.0
    return f


def top_k(scores: np.ndarray, eligible: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest eligible scores, ordered by score then index (deterministic ties)."""
    idx = np.flatnonzero(eligible & ~np.isnan(scores))
    s = scores[idx]
    if idx.size > k:
        kth = np.partition(s, idx.size - k)[idx.size - k]
        above, tied = idx[s > kth], idx[s == kth]
        idx = np.concatenate([above, np.sort(tied)[:k - above.size]])
        s = scores[idx]
    return idx[np.lexsort((idx, -s))]


class ClassMoments:
    """Per-class feature sums over all samples, from which any subset's moments follow by subtraction."""

    def __init__(self, X, valid, y, n_classes: int, chunk: int = 100_000):
        X = np.asarray(X)
        valid = np.asarray(valid, dtype=bool)
        if X.shape != valid.shape:
            raise ValueError("X and valid must have the same shape (features x samples)")
        self.Xz = np.where(valid, X, 0).astype(np.float32)
        self.valid = valid
        self.y = np.asarray(y)
        self.n_classes = n_classes
        self.onehot = np.zeros((self.y.size, n_classes))
        self.onehot[np.arange(self.y.size), self.y] = 1.0
        n_feat = X.shape[0]
        self.s1 = np.empty((n_feat, n_classes))
        self.s2 = np.empty((n_feat, n_classes))
        for start in range(0, n_feat, chunk):
            block = self.Xz[start:start + chunk].astype(np.float64)
            self.s1[start:start + chunk] = block @ self.onehot
            self.s2[start:start + chunk] = (block * block) @ self.onehot
        self.invalid = (~valid).sum(axis=1).astype(np.int64)
        self.counts = self.onehot.sum(axis=0)

    def without(self, removed) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        removed = np.asarray(removed, dtype=np.int64)
        if removed.size == 0:
            return self.s1, self.s2, self.counts, self.invalid
        block = self.Xz[:, removed].astype(np.float64)
        oh = self.onehot[removed]
        return (self.s1 - block @ oh, self.s2 - (block * block) @ oh, self.counts - oh.sum(axis=0),
                self.invalid - (~self.valid[:, removed]).sum(axis=1))


# ----------------------------------------------------------------------------- nested decoding
def _design(moments: ClassMoments, X, valid, train, test, feature_mask, n_features):
    everything = np.arange(moments.y.size)
    removed = np.setdiff1d(everything, train)
    s1, s2, counts, invalid = moments.without(removed)
    eligible = feature_mask & (invalid == 0)
    selected = top_k(anova_f(s1, s2, counts), eligible, n_features)
    x_train = X[selected][:, train].T.astype(np.float64)
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd == 0] = 1.0
    x_test = X[selected][:, test].T.astype(np.float64)
    bad = ~valid[selected][:, test].T
    x_test[bad] = np.broadcast_to(mu, x_test.shape)[bad]
    return (x_train - mu) / sd, (x_test - mu) / sd, selected, int(eligible.sum()), int(bad.sum())


def nested_group_decode(X, valid, y, groups, outer_splits, *, n_classes: int, feature_mask, n_features: int,
                        lambdas, max_iter: int = 2000) -> list[dict]:
    """Decode classes for each (train, test) split; tune lambda by inner leave-one-group-out on train.

    X, valid: features x samples; y: class codes 0..C-1; groups: group label per sample (e.g. donor).
    Samples in neither train nor test are ignored for that split.
    """
    X = np.asarray(X)
    valid = np.asarray(valid, dtype=bool)
    y, groups = np.asarray(y), np.asarray(groups)
    feature_mask = np.asarray(feature_mask, dtype=bool)
    lambdas = sorted(float(v) for v in lambdas)[::-1]  # strongest penalty first (warm starts, tie rule)
    moments = ClassMoments(X, valid, y, n_classes)
    results = []
    for train, test in outer_splits:
        train, test = np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("A group appears in both training and test samples")
        inner_loss = {lam: np.full(train.size, np.nan) for lam in lambdas}
        position = {s: i for i, s in enumerate(train)}
        for g in np.unique(groups[train]):
            inner_val = train[groups[train] == g]
            inner_train = train[groups[train] != g]
            xt, xv, _, _, _ = _design(moments, X, valid, inner_train, inner_val, feature_mask, n_features)
            weights = class_balanced_weights(y[inner_train], n_classes)
            init = None
            for lam in lambdas:
                model = fit_multinomial_ridge(xt, y[inner_train], n_classes, lam, sample_weight=weights,
                                              init=init, max_iter=max_iter)
                init = model["theta"]
                bits = log_loss_bits(predict_log_proba(model, xv), y[inner_val])
                for s, value in zip(inner_val, bits):
                    inner_loss[lam][position[s]] = value
        scores = {lam: class_balanced_mean(inner_loss[lam], y[train], n_classes) for lam in lambdas}
        best = lambdas[0]
        for lam in lambdas[1:]:
            if scores[lam] < scores[best] - 1e-12:
                best = lam
        xt, xs, selected, n_eligible, n_imputed = _design(moments, X, valid, train, test, feature_mask, n_features)
        model = fit_multinomial_ridge(xt, y[train], n_classes, best,
                                      sample_weight=class_balanced_weights(y[train], n_classes), max_iter=max_iter)
        results.append({"train": train, "test": test, "log_proba": predict_log_proba(model, xs), "lambda": best,
                        "inner_scores": scores, "selected": selected, "n_eligible_features": n_eligible,
                        "n_imputed_test_values": n_imputed, "converged": model["converged"], "n_iter": model["n_iter"]})
    return results
