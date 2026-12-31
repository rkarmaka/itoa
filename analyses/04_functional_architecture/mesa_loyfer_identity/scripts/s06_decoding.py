"""Stage 06: cellular-identity decoding (complementary to per-CpG MI).

(i) Loyfer-fixed atlas-axis decoder: t_i = sum_j (beta_ij - qC_j)(qM_j - qC_j) / sum_j (qM_j - qC_j)^2
    (t = 1 at the Loyfer monocyte reference, 0 at the CD4 reference); rule t > 1/2 -> monocyte. A 2-parameter
    logistic calibration of t is fitted on training folds only (participant-grouped CV) for log loss.
(ii) MESA-trained ridge logistic decoder on the locked panel, 10-fold participant-grouped CV; standardization
    and the penalty (inner 5-fold grouped CV on class-balanced log loss) use training participants only.
(iii) Younger-trained decoder: trained on recorded age <= 59, evaluated on held-out younger participants and on >= 60.
(iv) Technical control: the same MESA decoder on a size-matched Loyfer-invariant panel.
Margins are log2 odds of the true class. Information bound: 1 + class-balanced mean log2 q(true class).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data_access as A  # noqa: E402

from itoa.statistics import decoding as dec  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402

LN2 = np.log(2)


def auroc(score, y):
    s1, s0 = score[y == 1], score[y == 0]
    r = pd.Series(np.concatenate([s1, s0])).rank().to_numpy()
    return float((r[: len(s1)].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s1) * len(s0)))


def grouped_folds(groups, k, rng):
    u = np.unique(groups); rng.shuffle(u)
    f = {g: i % k for i, g in enumerate(u)}
    return np.array([f[g] for g in groups])


def fit_ridge(Xtr, ytr, gtr, rng, lambdas=C.DECODER_LAMBDAS, inner=5):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    Z = (Xtr - mu) / sd
    fi = grouped_folds(gtr, inner, rng)
    best, best_loss = None, np.inf
    for lam in lambdas:
        losses = []
        for f in range(inner):
            tr, te = fi != f, fi == f
            m = dec.fit_multinomial_ridge(Z[tr], ytr[tr], 2, lam, sample_weight=dec.class_balanced_weights(ytr[tr], 2))
            lp = dec.predict_log_proba(m, Z[te])
            losses.append(dec.class_balanced_mean(dec.log_loss_bits(lp, ytr[te]), ytr[te], 2))
        if np.mean(losses) < best_loss:
            best, best_loss = lam, np.mean(losses)
    m = dec.fit_multinomial_ridge(Z, ytr, 2, best, sample_weight=dec.class_balanced_weights(ytr, 2))
    return dict(model=m, mu=mu, sd=sd, lam=best, inner_loss=best_loss)


def predict(fit, X):
    return dec.predict_log_proba(fit["model"], (X - fit["mu"]) / fit["sd"])


def summarize(lp, y, label, extra=None):
    """lp: natural-log class probabilities (n x 2); y: 0 = CD4, 1 = Monocyte."""
    ll = dec.log_loss_bits(lp, y)
    pred = lp.argmax(1)
    p1 = np.exp(lp[:, 1])
    margin = (lp[np.arange(len(y)), y] - lp[np.arange(len(y)), 1 - y]) / LN2
    bins = np.clip((p1 * 10).astype(int), 0, 9)
    ece = sum(np.abs(p1[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    row = dict(decoder=label, n_profiles=len(y), n_monocyte=int((y == 1).sum()), n_cd4=int((y == 0).sum()),
               balanced_accuracy=dec.balanced_accuracy(y, pred, 2), auroc=auroc(lp[:, 1] - lp[:, 0], y),
               log_loss_bits=dec.class_balanced_mean(ll, y, 2), max_log_loss_bits=float(ll.max()),
               info_lower_bound_bits=ii.decoder_information_bound(-ll, y, 2), ece=float(ece),
               median_margin_log2odds=float(np.median(margin)), min_margin_log2odds=float(margin.min()),
               confusion_cd4_as_mono=int(((y == 0) & (pred == 1)).sum()), confusion_mono_as_cd4=int(((y == 1) & (pred == 0)).sum()))
    row.update(extra or {})
    return row, margin, ll


def slope(age, fem, y):
    X = ii.age_design(age, C.REF_AGE, 1, fem)
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; r = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X); se = np.sqrt(((XtXi @ X.T)[1] ** 2) @ ((r / (1 - h)) ** 2))
    return b[1], se


def main() -> int:
    C.verify_lock()
    rng = np.random.default_rng(C.DECODER_SEED)
    pairs = A.matched(); n = len(pairs)
    P = A.panels(); panel = P["identity_primary"]
    ref = pd.read_csv(C.RES / "loyfer_identity_reference.csv", index_col=0).loc[panel]
    bm = A.betas("mono", pairs.participant, panel); bc = A.betas("cd4", pairs.participant, panel)
    X = np.vstack([bm, bc]); y = np.r_[np.ones(n, int), np.zeros(n, int)]
    g = np.r_[pairs.donor_code, pairs.donor_code]; age = np.r_[pairs.age, pairs.age].astype(float)
    fem = np.r_[pairs.female, pairs.female].astype(float)
    rows, prof = [], []

    # ---- (i) Loyfer-fixed atlas axis
    qm, qc = ref.q_Monocyte.to_numpy(), ref.q_CD4_total.to_numpy(); ax = qm - qc
    t = (X - qc) @ ax / (ax @ ax)
    pred = (t > 0.5).astype(int)
    folds = grouped_folds(g, C.DECODER_FOLDS, rng)
    lp_t = np.zeros((len(y), 2))
    for f in range(C.DECODER_FOLDS):
        tr, te = folds != f, folds == f
        m = dec.fit_multinomial_ridge(t[tr, None], y[tr], 2, 1e-6, sample_weight=dec.class_balanced_weights(y[tr], 2))
        lp_t[te] = dec.predict_log_proba(m, t[te, None])
    r_, mg_t, ll_t = summarize(lp_t, y, "Loyfer-fixed atlas axis (CV logistic calibration of t)",
                               dict(rule_t_gt_half_balanced_accuracy=dec.balanced_accuracy(y, pred, 2)))
    rows.append(r_)

    # ---- (ii) MESA-trained ridge decoder, grouped CV
    lp = np.zeros((len(y), 2)); lams = []
    for f in range(C.DECODER_FOLDS):
        tr, te = folds != f, folds == f
        fit = fit_ridge(X[tr], y[tr], g[tr], rng); lams.append(fit["lam"])
        lp[te] = predict(fit, X[te])
        print("fold", f, "lambda", fit["lam"], flush=True)
    r_, mg_r, ll_r = summarize(lp, y, "MESA-trained ridge logistic (10-fold participant-grouped CV)",
                               dict(lambdas_chosen=";".join(map(str, lams))))
    rows.append(r_)
    # by age band
    band = np.r_[pairs.age_band, pairs.age_band]
    for lab_, lpp, mg in (("Loyfer-fixed atlas axis", lp_t, mg_t), ("MESA-trained ridge", lp, mg_r)):
        for b in sorted(pd.unique(band)):
            s = band == b
            rr, _, _ = summarize(lpp[s], y[s], f"{lab_} | band {b}")
            rows.append(rr)

    # ---- (iii) younger-trained decoder
    young = pairs.age.to_numpy() <= C.YOUNG_TRAIN_MAX_AGE
    yfold = grouped_folds(pairs.donor_code[young].to_numpy(), 5, rng)
    yfold_full = np.full(n, -1); yfold_full[np.flatnonzero(young)] = yfold
    lp_y = np.zeros((len(y), 2)); lp_old = np.zeros((len(y), 2)); cnt_old = 0
    yf2 = np.r_[yfold_full, yfold_full]; young2 = np.r_[young, young]
    for f in range(5):
        tr = young2 & (yf2 != f); te = young2 & (yf2 == f)
        fit = fit_ridge(X[tr], y[tr], g[tr], rng)
        lp_y[te] = predict(fit, X[te])
        lp_old[~young2] += predict(fit, X[~young2]); cnt_old += 1
    lp_old[~young2] /= cnt_old
    lp_old[~young2] -= np.logaddexp(lp_old[~young2, 0], lp_old[~young2, 1])[:, None]   # renormalize averaged log-probs
    ry, mg_y, _ = summarize(lp_y[young2], y[young2], f"Younger-trained (<= {C.YOUNG_TRAIN_MAX_AGE}) | held-out younger")
    ro, mg_o, _ = summarize(lp_old[~young2], y[~young2], f"Younger-trained (<= {C.YOUNG_TRAIN_MAX_AGE}) | older (>= 60)")
    rows += [ry, ro]

    # ---- (iv) technical control: invariant panel
    inv = P["loyfer_invariant_sizematched"]
    Xi = np.vstack([A.betas("mono", pairs.participant, inv), A.betas("cd4", pairs.participant, inv)])
    lpi = np.zeros((len(y), 2))
    for f in range(C.DECODER_FOLDS):
        tr, te = folds != f, folds == f
        fit = fit_ridge(Xi[tr], y[tr], g[tr], rng)
        lpi[te] = predict(fit, Xi[te])
    ri_, mg_i, _ = summarize(lpi, y, "MESA-trained ridge on Loyfer-invariant CpGs (technical/MESA-specific control)")
    rows.append(ri_)
    perf = pd.DataFrame(rows)
    perf["panel_id"] = "identity_primary (8,577 CpGs)"; perf.loc[perf.decoder.str.contains("invariant"), "panel_id"] = f"loyfer_invariant_sizematched ({len(inv)})"
    perf["cohort"] = f"matched ({n} participants x 2 profiles)"
    perf.to_csv(C.RES / "decoder_performance.csv", index=False)

    # ---- per-profile margins and age slopes
    prof = pd.DataFrame(dict(donor_code=g, cell_type=np.where(y == 1, "Monocyte", "CD4"), age=age, female=fem, band=band,
                             atlas_axis_t=t, margin_atlas_log2odds=mg_t, margin_ridge_log2odds=mg_r, logloss_ridge_bits=ll_r,
                             margin_invariant_log2odds=mg_i))
    prof.to_csv(C.RES / "decoder_profiles.csv", index=False)
    srows = []
    for cell in ["Monocyte", "CD4"]:
        s = prof.cell_type == cell
        for m in ["atlas_axis_t", "margin_atlas_log2odds", "margin_ridge_log2odds", "margin_invariant_log2odds"]:
            b, se = slope(prof.age[s].to_numpy(), prof.female[s].to_numpy(), prof[m][s].to_numpy())
            srows.append(dict(cell_type=cell, metric=m, estimate_per_decade=b, hc3_ci_low=b - 1.96 * se, hc3_ci_high=b + 1.96 * se,
                              mean_value=float(prof[m][s].mean()), n=int(s.sum())))
    # paired separation on the atlas axis: t_mono - t_cd4 per participant
    sep = prof[prof.cell_type == "Monocyte"].atlas_axis_t.to_numpy() - prof[prof.cell_type == "CD4"].atlas_axis_t.to_numpy()
    b, se = slope(pairs.age.to_numpy(float), pairs.female.to_numpy(float), sep)
    srows.append(dict(cell_type="paired (Monocyte t - CD4 t)", metric="atlas_axis_separation", estimate_per_decade=b,
                      hc3_ci_low=b - 1.96 * se, hc3_ci_high=b + 1.96 * se, mean_value=float(sep.mean()), n=n))
    pd.DataFrame(srows).to_csv(C.RES / "decoder_age_slopes.csv", index=False)
    print(perf[["decoder", "n_profiles", "balanced_accuracy", "auroc", "log_loss_bits", "info_lower_bound_bits", "median_margin_log2odds"]].to_string())
    print(pd.DataFrame(srows).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
