#!/usr/bin/env python3
"""Stage 3: directional analysis and minimal predictive model comparison (MESA monocytes; I/O + orchestration).

Part A (all 360,284 CpGs). q_j = mean of the 197 held-out 45-54 reference donors (independent of the outcome donors);
b_j = A2 per-CpG OLS age slope (beta per decade; age + sex; 1,003 outcome donors). Per 0.05-wide q bin: mean slope,
noise-corrected mean square, FDR-significant hyper/hypo fractions, movement toward / away from 1/2, stable CpGs.
Bin-mean slopes equal the OLS slope of donor-level bin-mean methylation (exact linearity), so their uncertainty comes
from a donor bootstrap of donor-level means (B = 1,000), which keeps the correlation between CpGs. Also: category
minus matched-control signed slope within q strata; probe type I vs II; a regression-to-the-mean demonstration
(stratifying on the same donors' 45-54 mean instead of the independent reference); the zero crossing of the mean
slope as a function of q (an empirical, model-free "equilibrium").

Part B (held-out prediction). 5-fold donor cross-validation (folds stratified by age band) on (i) a stratified subset
of up to 1,000 CpGs per q bin and (ii) donor-level means of category x q-stratum groups. Models (tau = (age-50)/10,
sex removed with the training-fold coefficient of the linear model):
  A0 p = q (reference only)            A  p = a (age-independent)          B  p = a + b tau (conventional linear)
  B0 p = q + b tau                     C0 symmetric toward 1/2 from q       C  symmetric, free start
  D0 asymmetric to p_inf in [0,1] from q   D  asymmetric, free start and p_inf
Effective rates are reported where identifiable (bounded interior optimum and curvature F test).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as C
from itoa.plotting.figure_components import INK, MM, SECONDARY, style
from itoa.statistics import framework as fw
from itoa.statistics.category_aging import bh, bootstrap_summary

TAG = "primary"
N_BOOT_DONOR = 1000
SEED = 20261214
MODELS = ["A0", "A", "B", "B0", "C0", "C", "D0", "D"]
NPAR = dict(A0=0, A=1, B=2, B0=1, C0=1, C=2, D0=2, D=3)


def design_matrix(age, female):
    tau = (np.asarray(age, float) - C.REF_AGE) / C.DECADE
    return tau, np.column_stack([np.ones_like(tau), tau, np.asarray(female, float)])


def boot_slopes(Y, age, female, n_boot, seed):
    """OLS age slope (per decade, age + sex) of each column of Y (donors x groups): point and donor bootstrap."""
    tau, X = design_matrix(age, female)
    pinv = np.linalg.pinv(X)
    pt = (pinv @ Y)[1]
    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot, Y.shape[1]))
    for b in range(n_boot):
        i = rng.integers(0, len(Y), len(Y))
        reps[b] = (np.linalg.pinv(X[i]) @ Y[i])[1]
    return pt, reps


# ----------------------------------------------------------------------------------------------- Part A
def part_a():
    eff = pd.read_csv(C.A2 / "results/monocyte_normalized_primary/cpg_effects.csv.gz")
    cpg = pd.read_parquet(C.TAB / f"stage1_per_cpg_metrics_{TAG}.parquet", columns=["probe_id", "q", "probe_class", f"mu|{C.YOUNG}"])
    d = eff.merge(cpg, on="probe_id", validate="1:1")
    b, v, q = d.slope_per_decade.to_numpy(), d.se_hc3.to_numpy() ** 2, d.q.to_numpy()
    sig = d.q_bh.to_numpy() < 0.05
    toward = -np.sign(q - 0.5) * b                    # > 0: moving toward 1/2
    edges = C.Q_BIN_EDGES
    kb = np.clip(np.digitize(q, edges[1:-1]), 0, len(edges) - 2)
    gm = pd.read_parquet(C.CACHE / f"stage3_group_means_{TAG}.parquet")
    out = gm[gm.role == "outcome"].reset_index(drop=True)
    gcols = [c for c in gm.columns if "|" in c]
    pt, reps = boot_slopes(out[gcols].to_numpy(), out.age, out.female, N_BOOT_DONOR, SEED)
    gs = pd.DataFrame({"group": gcols, "slope": pt})
    gs_reps = pd.DataFrame(reps, columns=gcols)
    rows = []
    for k in range(len(edges) - 1):
        s = kb == k
        if not s.any():
            continue
        col = f"qbin{k:02d}|ALL"
        sm = bootstrap_summary(float(gs.set_index("group").slope[col]), gs_reps[col].to_numpy())
        side = "below 0.5" if edges[k + 1] <= 0.5 else "above 0.5"
        rows.append(dict(q_lo=edges[k], q_hi=edges[k + 1], side=side, n_cpg=int(s.sum()), mean_slope=b[s].mean(),
                         mean_slope_from_donor_means=sm["estimate"], lo=sm["basic_lo"], hi=sm["basic_hi"],
                         median_slope=np.median(b[s]), S2=np.mean(b[s] ** 2 - v[s]),
                         rms_true=np.sqrt(max(np.mean(b[s] ** 2 - v[s]), 0)),
                         frac_sig=sig[s].mean(), frac_sig_hyper=np.mean(sig[s] & (b[s] > 0)),
                         frac_sig_hypo=np.mean(sig[s] & (b[s] < 0)),
                         frac_sig_toward_half=np.mean(sig[s] & (toward[s] > 0)),
                         frac_sig_away_half=np.mean(sig[s] & (toward[s] < 0)),
                         frac_stable=np.mean((np.abs(b[s]) < C.STABLE_SLOPE) & ~sig[s]),
                         mean_toward_velocity=toward[s].mean()))
    bins = pd.DataFrame(rows)
    bins["linearity_check_abs_diff"] = (bins.mean_slope - bins.mean_slope_from_donor_means).abs()
    # overall
    ov = dict(n_cpg=len(b), frac_sig=sig.mean(), frac_sig_toward=np.mean(sig & (toward > 0)),
              frac_sig_away=np.mean(sig & (toward < 0)), frac_stable=np.mean((np.abs(b) < C.STABLE_SLOPE) & ~sig),
              mean_toward_velocity=toward.mean(), share_toward_among_sig=np.mean(toward[sig] > 0),
              share_toward_among_sig_q_below_half=np.mean(toward[sig & (q < 0.5)] > 0),
              share_toward_among_sig_q_above_half=np.mean(toward[sig & (q >= 0.5)] > 0),
              share_toward_among_sig_q_02_05=np.mean(toward[sig & (q >= 0.2) & (q < 0.5)] > 0),
              n_sig_q_below_half=int(np.sum(sig & (q < 0.5))), n_sig_q_above_half=int(np.sum(sig & (q >= 0.5))))
    # zero crossing of the mean slope vs q (linear interpolation between bin centres, per bootstrap replicate)
    centers = (bins.q_lo + bins.q_hi).to_numpy() / 2
    cols = [f"qbin{int(round(lo / 0.05)):02d}|ALL" for lo in bins.q_lo]
    def crossing(y):
        y = np.asarray(y); idx = np.flatnonzero(np.sign(y[:-1]) != np.sign(y[1:]))
        return [centers[i] - y[i] * (centers[i + 1] - centers[i]) / (y[i + 1] - y[i]) for i in idx]
    zc_pt = crossing(bins.mean_slope_from_donor_means)
    zc_reps = [crossing(gs_reps.loc[r, cols].to_numpy()) for r in range(N_BOOT_DONOR)]
    main_zc = zc_pt[:1]                                   # the (single) point-estimate crossing
    zc_main_reps = np.array([min(z, key=lambda t: abs(t - main_zc[0])) if (z and main_zc) else np.nan for z in zc_reps])
    ov.update(zero_crossings_point=zc_pt, zero_crossing_main=main_zc[0] if main_zc else np.nan,
              zero_crossing_ci=list(np.nanquantile(zc_main_reps, [0.025, 0.975])) if main_zc else None,
              n_reps_with_crossing=int(np.isfinite(zc_main_reps).sum()))
    # category minus matched control, within q strata
    cat_rows = []
    for cat in C.primary_categories():
        for lab in [s[2] for s in C.Q_STRATA]:
            t, c = f"{cat}|treated|{lab}", f"{cat}|control|{lab}"
            if t not in gs_reps or c not in gs_reps:
                continue
            g = gs.set_index("group").slope
            sm = bootstrap_summary(g[t] - g[c], (gs_reps[t] - gs_reps[c]).to_numpy())
            st = bootstrap_summary(g[t], gs_reps[t].to_numpy())
            cat_rows.append(dict(category=cat, q_stratum=lab, treated_slope=g[t], control_slope=g[c], treated_lo=st["basic_lo"],
                                 treated_hi=st["basic_hi"], contrast=sm["estimate"], lo=sm["basic_lo"], hi=sm["basic_hi"], p=sm["p"]))
    cats = pd.DataFrame(cat_rows); cats["p_bh"] = bh(cats.p.to_numpy())
    sizes = pd.read_csv(C.TAB / f"stage3_group_sizes_{TAG}.csv").set_index("group").n_cpg_weight
    cats["n_treated"] = [sizes.get(f"{r.category}|treated|{r.q_stratum}", np.nan) for r in cats.itertuples()]
    # probe type check
    pty = []
    for k in range(len(edges) - 1):
        for t in ("I", "II"):
            col = f"qbin{k:02d}|type{t}"
            if col in gs_reps:
                sm = bootstrap_summary(float(gs.set_index("group").slope[col]), gs_reps[col].to_numpy())
                pty.append(dict(q_lo=edges[k], probe_type=t, n=int(sizes.get(col, 0)), slope=sm["estimate"],
                                lo=sm["basic_lo"], hi=sm["basic_hi"]))
    pty = pd.DataFrame(pty)
    # regression-to-the-mean demonstration: stratify on the outcome donors' own 45-54 mean
    q_same = d[f"mu|{C.YOUNG}"].to_numpy()
    ks = np.clip(np.digitize(q_same, edges[1:-1]), 0, len(edges) - 2)
    rtm = pd.DataFrame([dict(q_lo=edges[k], n_indep=int((kb == k).sum()), mean_slope_indep_ref=b[kb == k].mean() if (kb == k).any() else np.nan,
                             n_same=int((ks == k).sum()), mean_slope_same_donor_strat=b[ks == k].mean() if (ks == k).any() else np.nan)
                        for k in range(len(edges) - 1)])
    cgi = pd.read_parquet(C.TAB / f"stage1_per_cpg_metrics_{TAG}.parquet", columns=["probe_id", "cgi_class"]).set_index("probe_id").cgi_class
    isl = (cgi.reindex(d.probe_id).to_numpy() == "Island")
    ctx = []
    for k in range(len(edges) - 1):
        for lab, msk in (("Island", isl), ("non-island", ~isl)):
            s_ = (kb == k) & msk
            if s_.sum() >= 100:
                ctx.append(dict(q_lo=edges[k], context=lab, n=int(s_.sum()), mean_slope=b[s_].mean(),
                                frac_sig_gain=np.mean(sig[s_] & (b[s_] > 0)), frac_sig_loss=np.mean(sig[s_] & (b[s_] < 0))))
    pd.DataFrame(ctx).to_csv(C.TAB / "stage3_directional_by_q_cgi.csv", index=False)
    bins.to_csv(C.TAB / "stage3_directional_by_q.csv", index=False)
    cats.to_csv(C.TAB / "stage3_directional_category_vs_control.csv", index=False)
    pty.to_csv(C.TAB / "stage3_directional_probe_type.csv", index=False)
    rtm.to_csv(C.TAB / "stage3_regression_to_mean_check.csv", index=False)
    return bins, ov, cats, pty, rtm


# ----------------------------------------------------------------------------------------------- Part B
def fit_predict(Ytr, tau_tr, fem_tr, Yte, tau_te, fem_te, q):
    """Fit all models on the training donors (sex removed with the training linear model) and predict the test donors."""
    Xtr = np.column_stack([np.ones_like(tau_tr), tau_tr, fem_tr])
    coef = fw.fit_linear(Xtr, Ytr)                        # (3, m)
    fbar = fem_tr.mean()
    adj_tr = Ytr - np.outer(fem_tr - fbar, coef[2]); adj_te = Yte - np.outer(fem_te - fbar, coef[2])
    pred = {}
    pred["A0"] = np.broadcast_to(q, adj_te.shape)
    pred["A"] = np.broadcast_to(adj_tr.mean(0), adj_te.shape)
    Xl = np.column_stack([np.ones_like(tau_tr), tau_tr]); cl = fw.fit_linear(Xl, adj_tr)
    pred["B"] = cl[0][None, :] + np.outer(tau_te, cl[1])
    b0 = ((adj_tr - q[None, :]) * tau_tr[:, None]).sum(0) / np.sum(tau_tr ** 2)
    pred["B0"] = q[None, :] + np.outer(tau_te, b0)
    c0 = fw.fit_symmetric(adj_tr, tau_tr, q, C.RATE_GRID); pred["C0"] = fw.predict_symmetric(tau_te, c0["start"], c0["rate"])
    c1 = fw.fit_symmetric(adj_tr, tau_tr, None, C.RATE_GRID); pred["C"] = fw.predict_symmetric(tau_te, c1["start"], c1["rate"])
    kgrid = C.RATE_GRID[1:]
    d0 = fw.fit_asymmetric(adj_tr, tau_tr, q, kgrid); pred["D0"] = fw.predict_asymmetric(tau_te, d0["start"], d0["equilibrium"], d0["rate"])
    d1 = fw.fit_asymmetric(adj_tr, tau_tr, None, kgrid); pred["D"] = fw.predict_asymmetric(tau_te, d1["start"], d1["equilibrium"], d1["rate"])
    return {m: ((adj_te - p) ** 2).mean(0) for m, p in pred.items()}


def cross_validate(Y, age, female, band, q):
    tau = (np.asarray(age, float) - C.REF_AGE) / C.DECADE
    rng = np.random.default_rng(C.CV_SEED)
    fold = np.empty(len(Y), dtype=int)
    for b in np.unique(band):
        ix = np.flatnonzero(band == b); rng.shuffle(ix)
        fold[ix] = np.arange(len(ix)) % C.CV_FOLDS
    mse = {m: np.zeros(Y.shape[1]) for m in MODELS}
    for f in range(C.CV_FOLDS):
        tr, te = fold != f, fold == f
        r = fit_predict(Y[tr], tau[tr], female[tr], Y[te], tau[te], female[te], q)
        for m in MODELS:
            mse[m] += r[m] * te.sum() / len(Y)
    return pd.DataFrame(mse)


def full_fits(Y, age, female, q):
    """Full-data fits with identifiability diagnostics."""
    tau = (np.asarray(age, float) - C.REF_AGE) / C.DECADE
    X = np.column_stack([np.ones_like(tau), tau, female]); coef = fw.fit_linear(X, Y)
    adj = Y - np.outer(female - female.mean(), coef[2])
    n = len(Y)
    lin = fw.fit_linear(np.column_stack([np.ones_like(tau), tau]), adj)
    sse_B = ((adj - lin[0] - np.outer(tau, lin[1])) ** 2).sum(0)
    c1 = fw.fit_symmetric(adj, tau, None, C.RATE_GRID)
    d1 = fw.fit_asymmetric(adj, tau, None, C.RATE_GRID[1:])
    F = (sse_B - d1["sse"]) / (d1["sse"] / (n - 3))
    p_curv = stats.f.sf(np.maximum(F, 0), 1, n - 3)
    k_edge = (d1["index"] == 0) | (d1["index"] == len(C.RATE_GRID) - 2)
    toward = np.sign(lin[1]) == -np.sign(lin[0] + lin[1] * 0 - 0.5)
    return pd.DataFrame(dict(linear_intercept50=lin[0], linear_slope=lin[1], sse_B=sse_B,
                             C_rate=c1["rate"], C_start=c1["start"], C_rate_at_zero=c1["rate"] == 0, sse_C=c1["sse"],
                             D_rate=d1["rate"], D_start=d1["start"], D_equilibrium=d1["equilibrium"], sse_D=d1["sse"],
                             D_rate_on_grid_edge=k_edge, curvature_F=F, curvature_p=p_curv, moving_toward_half=toward,
                             C_half_life_decades=np.where(c1["rate"] > 0, np.log(2) / (2 * np.maximum(c1["rate"], 1e-300)), np.inf)))


def part_b():
    z = np.load(C.CACHE / f"stage3_subset_{TAG}.npz", allow_pickle=True)
    role = z["role"]; o = role == "outcome"
    Y = z["beta"][o].astype(np.float64); age = z["age"][o].astype(float); fem = z["female"][o].astype(float); band = z["age_band"][o]
    qsub = z["beta"][~o].astype(np.float64).mean(0)            # held-out reference mean (R_mono)
    cv = cross_validate(Y, age, fem, band, qsub)
    cv.insert(0, "probe_id", z["probe_id"]); cv.insert(1, "q", qsub)
    ff = full_fits(Y, age, fem, qsub); ff.insert(0, "probe_id", z["probe_id"]); ff.insert(1, "q", qsub)
    # category x stratum group means
    gm = pd.read_parquet(C.CACHE / f"stage3_group_means_{TAG}.parquet")
    sizes = pd.read_csv(C.TAB / f"stage3_group_sizes_{TAG}.csv").set_index("group").n_cpg_weight
    gcols = [c for c in gm.columns if "|all|" in c and sizes.get(c, 0) >= 50] + [c for c in gm.columns if c.endswith("|ALL") and sizes.get(c, 0) >= 50]
    go = gm[gm.role == "outcome"]; gr = gm[gm.role == "reference"]
    Yg = go[gcols].to_numpy(); qg = gr[gcols].to_numpy().mean(0)
    cvg = cross_validate(Yg, go.age.to_numpy(), go.female.to_numpy(), go.age_band.to_numpy(), qg)
    cvg.insert(0, "group", gcols); cvg.insert(1, "q", qg)
    ffg = full_fits(Yg, go.age.to_numpy(), go.female.to_numpy(), qg); ffg.insert(0, "group", gcols); ffg.insert(1, "q", qg)
    # bootstrap of group-level symmetric / asymmetric rates (identifiability)
    rng = np.random.default_rng(SEED + 1)
    reps_C, reps_k, reps_pinf = [], [], []
    for b in range(200):
        i = rng.integers(0, len(go), len(go))
        f = full_fits(Yg[i], go.age.to_numpy()[i], go.female.to_numpy()[i], qg)
        reps_C.append(f.C_rate.to_numpy()); reps_k.append(f.D_rate.to_numpy()); reps_pinf.append(f.D_equilibrium.to_numpy())
    reps_C, reps_k, reps_pinf = map(np.array, (reps_C, reps_k, reps_pinf))
    ffg["C_rate_lo"], ffg["C_rate_hi"] = np.quantile(reps_C, [0.025, 0.975], axis=0)
    ffg["D_rate_lo"], ffg["D_rate_hi"] = np.quantile(reps_k, [0.025, 0.975], axis=0)
    ffg["D_equilibrium_lo"], ffg["D_equilibrium_hi"] = np.quantile(reps_pinf, [0.025, 0.975], axis=0)
    ffg["D_rate_rep_on_grid_edge_frac"] = np.mean((reps_k <= C.RATE_GRID[1] * 1.0001) | (reps_k >= C.RATE_GRID[-1] * 0.9999), axis=0)
    # summaries
    def summarize(cvdf, key):
        M = cvdf[MODELS].to_numpy()
        best = np.array(MODELS)[M.argmin(1)]
        rows = []
        for j, m in enumerate(MODELS):
            d_vs_B = cvdf[m] - cvdf["B"]; d_vs_A = cvdf[m] - cvdf["A"]
            rows.append(dict(set=key, model=m, n_params=NPAR[m], mean_cv_mse=cvdf[m].mean(), mean_delta_vs_B=d_vs_B.mean(),
                             median_delta_vs_B=d_vs_B.median(), frac_better_than_B=np.mean(d_vs_B < 0),
                             mean_delta_vs_A=d_vs_A.mean(), frac_better_than_A=np.mean(d_vs_A < 0),
                             frac_best=np.mean(best == m)))
        return pd.DataFrame(rows)
    summ = pd.concat([summarize(cv, "cpg_subset"), summarize(cvg, "category_x_stratum_means")], ignore_index=True)
    # by q bin for the subset
    kb = np.clip(np.digitize(qsub, C.Q_BIN_EDGES[1:-1]), 0, len(C.Q_BIN_EDGES) - 2)
    byq = []
    for k in np.unique(kb):
        s = kb == k
        r = dict(q_lo=C.Q_BIN_EDGES[k], n=int(s.sum()))
        for m in MODELS:
            r[f"delta_{m}_vs_B_x1e6"] = (cv[m][s] - cv["B"][s]).mean() * 1e6
            r[f"frac_{m}_better_than_B"] = np.mean(cv[m][s] < cv["B"][s])
        r["frac_curvature_bh05"] = np.mean(bh(ff.curvature_p.to_numpy())[s] < 0.05)
        r["frac_C_rate_zero"] = ff.C_rate_at_zero[s].mean()
        byq.append(r)
    byq = pd.DataFrame(byq)
    ident = dict(cpg_frac_curvature_bh05=float(np.mean(bh(ff.curvature_p.to_numpy()) < 0.05)),
                 cpg_frac_C_rate_zero=float(ff.C_rate_at_zero.mean()),
                 cpg_frac_D_rate_on_grid_edge=float(ff.D_rate_on_grid_edge.mean()),
                 group_frac_curvature_bh05=float(np.mean(bh(ffg.curvature_p.to_numpy()) < 0.05)),
                 group_frac_D_rate_rep_edge_gt50=float(np.mean(ffg.D_rate_rep_on_grid_edge_frac > 0.5)))
    cv.to_csv(C.TAB / "stage3_cv_mse_cpg_subset.csv.gz", index=False)
    cvg.to_csv(C.TAB / "stage3_cv_mse_groups.csv", index=False)
    ff.to_csv(C.TAB / "stage3_full_fits_cpg_subset.csv.gz", index=False)
    ffg.to_csv(C.TAB / "stage3_full_fits_groups.csv", index=False)
    summ.to_csv(C.TAB / "stage3_model_comparison_summary.csv", index=False)
    byq.to_csv(C.TAB / "stage3_model_comparison_by_q.csv", index=False)
    return dict(Y=Y, age=age, fem=fem, q=qsub, probe=z["probe_id"]), cv, ff, cvg, ffg, summ, byq, ident


def figure(bins, cats, pty, rtm, data, ff, summ, byq):
    style()
    LAB = {"ID_published": "Identity (published)", "ID_locked": "Identity (locked)", "PC_PRC2_ESC_bound": "ESC PRC2",
           "PC_H3K27me3_own": "H3K27me3", "PC_ReprPC_own": "ReprPC", "BIV_ESC": "Bivalent (ESC)", "BIV_own": "Bivalent (mono)",
           "CLK_Horvath2013": "Horvath", "CLK_Hannum2013": "Hannum", "CLK_PhenoAge2018": "PhenoAge", "REG_TssA_own": "Active TSS",
           "REG_Enh_own": "Enhancer", "REG_Tx_own": "Transcribed", "REG_Het_own": "Heterochromatin", "REG_Quies_own": "Quiescent",
           "REG_CTCF_own": "CTCF"}
    fig = plt.figure(figsize=(200 * MM, 190 * MM))
    gs = fig.add_gridspec(3, 3, hspace=0.75, wspace=0.65, height_ratios=[1, 1.15, 1])
    mid = (bins.q_lo + bins.q_hi) / 2
    ax = fig.add_subplot(gs[0, 0:2])
    ax.errorbar(mid, bins.mean_slope_from_donor_means * 1e3, yerr=[(bins.mean_slope_from_donor_means - bins.lo) * 1e3,
                (bins.hi - bins.mean_slope_from_donor_means) * 1e3], color=INK, marker="o", ms=3, lw=0.9, capsize=1.2,
                label="all CpGs (donor-bootstrap 95% CI)")
    ctx = pd.read_csv(C.TAB / "stage3_directional_by_q_cgi.csv")
    for lab, col, ls in (("Island", "#257de0", "--"), ("non-island", "#d28e05", ":")):
        g = ctx[ctx.context == lab]
        ax.plot(g.q_lo + 0.025, g.mean_slope * 1e3, color=col, ls=ls, lw=1, marker="s", ms=2, label=f"{lab} CpGs")
    ax.axhline(0, color=SECONDARY, lw=0.5); ax.axvline(0.5, color=SECONDARY, lw=0.4, ls="--")
    ax.set_xlabel("Youthful reference methylation q (held-out donors)"); ax.set_ylabel("Mean age slope (×10⁻³ β/decade)")
    ax.set_title("a  Direction by youthful methylation", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(mid, bins.frac_sig_toward_half * 100, width=0.045, color="#257de0", label="toward ½")
    ax.bar(mid, -bins.frac_sig_away_half * 100, width=0.045, color="#d28e05", label="away from ½")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlabel("q"); ax.set_ylabel("% of CpGs, BH q < 0.05")
    ax.set_title("b  Significant movers", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=5.5)
    ax = fig.add_subplot(gs[1, 0:2])
    strata = ["low", "mid", "high"]; cl = list(LAB)
    Z = np.full((len(cl), 3), np.nan); S = np.zeros_like(Z, dtype=bool)
    for r in cats.itertuples():
        if r.n_treated >= 50:
            i, j = cl.index(r.category), strata.index(r.q_stratum)
            Z[i, j] = r.contrast * 1e3; S[i, j] = (r.lo > 0) or (r.hi < 0)
    im = ax.imshow(Z.T, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    for i in range(len(cl)):
        for j in range(3):
            if np.isfinite(Z[i, j]):
                ax.text(i, j, f"{Z[i, j]:+.1f}" + ("*" if S[i, j] else ""), ha="center", va="center", fontsize=4.6)
    ax.set_yticks(range(3)); ax.set_yticklabels(["q < 0.2", "0.2–0.8", "q > 0.8"])
    ax.set_xticks(range(len(cl))); ax.set_xticklabels([LAB[c] for c in cl], rotation=45, ha="right", fontsize=5.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label("×10⁻³ β/decade", fontsize=5.5)
    ax.set_title("c  Signed slope, category − matched control", loc="left", fontweight="bold")
    ax.set_xlabel("* donor-bootstrap 95% CI excludes 0; blank: < 50 CpGs in stratum", fontsize=5.5)
    ax = fig.add_subplot(gs[1, 2])
    for m, col, ls in (("A", "#666666", ":"), ("B0", "#257de0", "--"), ("C0", "#ec4647", "-"), ("C", "#ec4647", ":"),
                       ("D0", "#008a17", "-"), ("D", "#008a17", ":")):
        ax.plot(byq.q_lo + 0.025, byq[f"delta_{m}_vs_B_x1e6"], color=col, ls=ls, lw=0.9, label=m)
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlabel("q"); ax.set_ylabel("CV MSE − linear B (×10⁻⁶)")
    ax.set_title("d  Held-out fit vs linear", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=5, ncol=2)
    # representative trajectories
    Y, age, q = data["Y"], data["age"], data["q"]
    picks = []
    for cond in ((q > 0.85) & (ff.linear_slope.to_numpy() < -0.004), (q < 0.15) & (ff.linear_slope.to_numpy() > 0.004),
                 (q > 0.6) & (q < 0.85) & (ff.linear_slope.to_numpy() > 0.004)):
        ix = np.flatnonzero(cond)
        if ix.size:
            picks.append(ix[np.argmax(np.abs(ff.linear_slope.to_numpy()[ix]) / np.sqrt(ff.sse_B.to_numpy()[ix]))])
    tg = np.linspace(age.min(), age.max(), 100); tau_g = (tg - C.REF_AGE) / C.DECADE
    names = ["high q, losing", "low q, gaining", "mid-high q, moving away from ½"]
    for p_i, (ix, nm) in enumerate(zip(picks, names)):
        ax = fig.add_subplot(gs[2, p_i])
        ax.scatter(age, Y[:, ix], s=1.2, color="#bbbbbb", lw=0)
        r = ff.iloc[ix]
        ax.plot(tg, r.linear_intercept50 + r.linear_slope * tau_g, color="#257de0", lw=1, label="B linear")
        ax.plot(tg, 0.5 + (r.C_start - 0.5) * np.exp(-2 * r.C_rate * tau_g), color="#ec4647", lw=1, label="C symmetric")
        ax.plot(tg, r.D_equilibrium + (r.D_start - r.D_equilibrium) * np.exp(-r.D_rate * tau_g), color="#008a17", lw=1, ls="--",
                label="D asymmetric")
        ax.axhline(q[ix], color=INK, lw=0.5, ls=":")
        ax.set_title(f"{'efg'[p_i]}  {data['probe'][ix]} ({nm})", loc="left", fontsize=6, fontweight="bold")
        ax.set_xlabel("Recorded age (years)"); ax.set_ylabel("β")
        lo_, hi_ = np.quantile(Y[:, ix], [0.01, 0.99]); ax.set_ylim(lo_ - 0.02, hi_ + 0.02)
        if p_i == 0:
            ax.legend(frameon=False, fontsize=5)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"Fig3_stage3_directional_models.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    bins, ov, cats, pty, rtm = part_a()
    data, cv, ff, cvg, ffg, summ, byq, ident = part_b()
    figure(bins, cats, pty, rtm, data, ff, summ, byq)
    key = dict(overall=ov, identifiability=ident, max_linearity_check=float(bins.linearity_check_abs_diff.max()))
    (C.TAB / "stage3_key_numbers.json").write_text(json.dumps(key, indent=2, default=float))
    C.log_run("s03_directional_models", key)
    pd.set_option("display.width", 250)
    print(json.dumps(key, indent=2, default=float))
    print(bins.to_string()); print(cats.to_string()); print(summ.to_string()); print(byq.round(3).to_string())
    print(ffg[["group", "q", "linear_slope", "C_rate", "C_rate_lo", "C_rate_hi", "D_rate", "D_rate_lo", "D_rate_hi",
               "D_equilibrium", "D_equilibrium_lo", "D_equilibrium_hi", "curvature_p"]].round(4).to_string())


if __name__ == "__main__":
    main()
