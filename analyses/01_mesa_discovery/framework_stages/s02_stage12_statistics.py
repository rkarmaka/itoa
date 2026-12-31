#!/usr/bin/env python3
"""Stages 1-2 statistics, tables and figures from the s01 outputs (no new pass over the beta cache except to fetch
donor betas of a few representative CpGs).

Stage 1 tables
  stage1_category_values.csv      value per column x band x metric (donor and donor x block basic 95% intervals)
  stage1_changes.csv              change from the 45-54 band per column x band x metric
  stage1_category_contrasts.csv   category minus matched-control change (and dB contrasts), Holm within metric
  stage1_shares.csv               Delta B / Delta D and Delta N / Delta D (raw exact identity) per column
Stage 2 tables
  stage2_kl_decomposition.csv     E KL(P_s||Q) = KL(P||Q) + I(M;S) and E KL(Q||P_s) = KL(Q||P) + G per column x band
  stage2_variance_vs_mi.csv       per-band CpG-level correlations, approximation accuracy, ranking overlap
  stage2_approx_by_mu.csv         approximation error by mean-methylation bin
  stage2_category_rankings.csv    category ranks by variance and by MI (levels and changes)
  stage2_representative_cpgs.csv  real CpGs with similar variance but different MI
Figures: Fig1_stage1_error_architecture, Fig2_stage2_variance_vs_information (PDF + PNG).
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
from itoa.statistics.category_aging import bh, bootstrap_summary, holm

TAG = "primary"
PRIMARY_METRICS = ["D", "Bc", "s2", "I_exact"]
ALL_METRICS = ["D", "B", "N", "Bc", "s2", "H_mu", "H_within", "I_exact", "I_approx",
               "KL_obs_ref", "KL_mu_ref", "KL_ref_obs", "KL_ref_mu", "G_ref"]
DB_METRICS = ["D", "s2", "I_exact", "KL_obs_ref"]
COL = dict(drift="#d28e05", dispersion="#ec4647", total=INK, kl="#257de0", entropy="#008a17", mi="#6a4ce2")
LABEL = {"ID_published": "Identity (published 42)", "ID_locked": "Identity (locked 8,577)",
         "PC_PRC2_ESC_bound": "ESC PRC2 (EZH2/SUZ12)", "PC_H3K27me3_own": "H3K27me3 (monocyte)",
         "PC_ReprPC_own": "ReprPC (E029)", "BIV_ESC": "Bivalent (ESC)", "BIV_own": "Bivalent (monocyte)",
         "CLK_Horvath2013": "Horvath clock", "CLK_Hannum2013": "Hannum clock", "CLK_PhenoAge2018": "PhenoAge clock",
         "REG_TssA_own": "Active TSS", "REG_Enh_own": "Enhancer (H3K4me1)", "REG_Tx_own": "Transcribed",
         "REG_Het_own": "Heterochromatin", "REG_Quies_own": "Quiescent", "REG_CTCF_own": "CTCF"}


def load():
    z = np.load(C.CACHE / f"stage1_category_replicates_{TAG}.npz", allow_pickle=False)
    cn = list(z["cnames"]); mets = list(z["metrics"]); bands = list(z["bands"])
    X = z["acc"] / z["den0"][None, None, None, :]
    XB = z["accB"] / z["denB"][None, None, :, :]
    hq = z["acc_hq"] / z["den0"][None, :]
    return cn, mets, bands, X, XB, hq


def summ(est, rd, rb):
    s = bootstrap_summary(est, rd); sb = bootstrap_summary(est, rb)
    return dict(estimate=est, se=s["se"], lo=s["basic_lo"], hi=s["basic_hi"], p=s["p"],
                se_block=sb["se"], lo_block=sb["basic_lo"], hi_block=sb["basic_hi"], p_block=sb["p"])


def db(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(a / b)


def stage1(cn, mets, bands, X, XB, hq):
    mi = {m: i for i, m in enumerate(mets)}; bi = {b: i for i, b in enumerate(bands)}; ci = {c: i for i, c in enumerate(cn)}
    y = bi[C.YOUNG]
    vals, chg, con = [], [], []
    for c in cn:
        j = ci[c]
        for m in ALL_METRICS:
            for b in bands:
                v = X[mi[m], bi[b], :, j]; vb = XB[mi[m], bi[b], :, j]
                vals.append(dict(column=c, band=b, metric=m, **summ(v[0], v[1:], vb[1:])))
                if b == C.YOUNG:
                    continue
                d = X[mi[m], bi[b], :, j] - X[mi[m], y, :, j]; dbk = XB[mi[m], bi[b], :, j] - XB[mi[m], y, :, j]
                chg.append(dict(column=c, band=b, metric=m, kind="difference", **summ(d[0], d[1:], dbk[1:])))
                if m in DB_METRICS:
                    d = db(X[mi[m], bi[b], :, j], X[mi[m], y, :, j]); dbk = db(XB[mi[m], bi[b], :, j], XB[mi[m], y, :, j])
                    chg.append(dict(column=c, band=b, metric=m, kind="dB", **summ(d[0], d[1:], dbk[1:])))
    for cat in C.primary_categories():
        t, k = ci[f"{cat}|treated"], ci[f"{cat}|control"]
        for m in ALL_METRICS:
            # baseline (45-54) level contrast
            d = X[mi[m], y, :, t] - X[mi[m], y, :, k]; dbk = XB[mi[m], y, :, t] - XB[mi[m], y, :, k]
            con.append(dict(category=cat, band=C.YOUNG, metric=m, kind="level", **summ(d[0], d[1:], dbk[1:])))
            for b in bands:
                if b == C.YOUNG:
                    continue
                dt = X[mi[m], bi[b], :, t] - X[mi[m], y, :, t]; dk = X[mi[m], bi[b], :, k] - X[mi[m], y, :, k]
                dtb = XB[mi[m], bi[b], :, t] - XB[mi[m], y, :, t]; dkb = XB[mi[m], bi[b], :, k] - XB[mi[m], y, :, k]
                con.append(dict(category=cat, band=b, metric=m, kind="change", treated_change=dt[0], control_change=dk[0],
                                **summ(dt[0] - dk[0], (dt - dk)[1:], (dtb - dkb)[1:])))
                if m in DB_METRICS:
                    dt = db(X[mi[m], bi[b], :, t], X[mi[m], y, :, t]); dk = db(X[mi[m], bi[b], :, k], X[mi[m], y, :, k])
                    dtb = db(XB[mi[m], bi[b], :, t], XB[mi[m], y, :, t]); dkb = db(XB[mi[m], bi[b], :, k], XB[mi[m], y, :, k])
                    con.append(dict(category=cat, band=b, metric=m, kind="dB_change", treated_change=dt[0],
                                    control_change=dk[0], **summ(dt[0] - dk[0], (dt - dk)[1:], (dtb - dkb)[1:])))
    vals, chg, con = pd.DataFrame(vals), pd.DataFrame(chg), pd.DataFrame(con)
    con["p_holm"] = np.nan; con["p_bh"] = np.nan
    for (b, m, kd), g in con.groupby(["band", "metric", "kind"]):
        con.loc[g.index, "p_holm"] = holm(g.p.to_numpy()); con.loc[g.index, "p_bh"] = bh(g.p.to_numpy())
    con["resolved"] = (np.sign(con.lo) == np.sign(con.hi)) & (con.lo != 0) & (con.p_holm < 0.05)
    con["generalizes"] = con.resolved & (np.sign(con.lo_block) == np.sign(con.hi_block))
    con["primary"] = (con.band == C.PRIMARY_OLD) & con.metric.isin(PRIMARY_METRICS) & (con.kind == "change")
    # exact-identity shares of change (raw)
    sh = []
    for c in cn:
        j = ci[c]
        for b in bands:
            if b == C.YOUNG:
                continue
            dD = X[mi["D"], bi[b], 0, j] - X[mi["D"], y, 0, j]
            dB = X[mi["B"], bi[b], 0, j] - X[mi["B"], y, 0, j]; dN = X[mi["N"], bi[b], 0, j] - X[mi["N"], y, 0, j]
            dBc = X[mi["Bc"], bi[b], 0, j] - X[mi["Bc"], y, 0, j]; ds2 = X[mi["s2"], bi[b], 0, j] - X[mi["s2"], y, 0, j]
            sh.append(dict(column=c, band=b, dD=dD, dB_raw=dB, dN_raw=dN, identity_residual=dD - dB - dN,
                           share_dB_of_dD=dB / dD, share_dN_of_dD=dN / dD, dBc=dBc, ds2=ds2,
                           D_young=X[mi["D"], y, 0, j], dB_dB_db=db(X[mi["D"], bi[b], 0, j], X[mi["D"], y, 0, j])))
    sh = pd.DataFrame(sh)
    vals.to_csv(C.TAB / "stage1_category_values.csv", index=False)
    chg.to_csv(C.TAB / "stage1_changes.csv", index=False)
    con.to_csv(C.TAB / "stage1_category_contrasts.csv", index=False)
    sh.to_csv(C.TAB / "stage1_shares.csv", index=False)
    return vals, chg, con, sh


def stage2_kl(cn, mets, bands, X, XB):
    mi = {m: i for i, m in enumerate(mets)}; bi = {b: i for i, b in enumerate(bands)}
    rows = []
    for j, c in enumerate(cn):
        if not (c == "ALL|all" or c.endswith("|all")) or c.startswith("qbin"):
            continue
        for b in bands:
            g = lambda m: X[mi[m], bi[b], 0, j]
            rows.append(dict(column=c, band=b, E_KL_obs_ref=g("KL_obs_ref"), KL_mix_ref=g("KL_mu_ref"), I_MS=g("I_exact"),
                             identity_residual=g("KL_obs_ref") - g("KL_mu_ref") - g("I_exact"),
                             share_I_of_E_KL=g("I_exact") / g("KL_obs_ref"),
                             E_KL_ref_obs=g("KL_ref_obs"), KL_ref_mix=g("KL_ref_mu"), G_ref=g("G_ref"),
                             G_ref_minus_I=g("G_ref") - g("I_exact"), I_approx=g("I_approx"), s2=g("s2"), N=g("N")))
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB / "stage2_kl_decomposition.csv", index=False)
    return out


def stage2_cpg(con):
    cpg = pd.read_parquet(C.TAB / f"stage1_per_cpg_metrics_{TAG}.parquet")
    rows, byk = [], []
    mu_edges = np.linspace(0, 1, 21)
    for b in C.BANDS:
        mu = cpg[f"mu|{b}"].to_numpy(); N = cpg[f"N|{b}"].to_numpy(); I = cpg[f"I_exact|{b}"].to_numpy()
        Ia = cpg[f"I_approx|{b}"].to_numpy(); nv = N / (mu * (1 - mu))
        err = Ia - I
        ok = I > 1e-4
        rel = err[ok] / I[ok]
        top = lambda v: set(np.argsort(-v)[: int(0.05 * len(v))])
        tN, tI, tV = top(N), top(I), top(nv)
        rows.append(dict(band=b, n_cpg=len(cpg), spearman_N_I=stats.spearmanr(N, I)[0], pearson_N_I=np.corrcoef(N, I)[0, 1],
                         spearman_normvar_I=stats.spearmanr(nv, I)[0], pearson_logIapprox_logI=np.corrcoef(np.log(Ia), np.log(I))[0, 1],
                         median_abs_err_bits=np.median(np.abs(err)), p99_abs_err_bits=np.quantile(np.abs(err), 0.99),
                         frac_I_gt_1e4=ok.mean(), median_rel_err=np.median(rel), p05_rel_err=np.quantile(rel, 0.05),
                         p95_rel_err=np.quantile(rel, 0.95), frac_abs_rel_err_gt_10pct=np.mean(np.abs(rel) > 0.10),
                         mean_I_exact=I.mean(), mean_I_approx=Ia.mean(), ratio_means=Ia.mean() / I.mean(),
                         jaccard_top5_N_vs_I=len(tN & tI) / len(tN | tI), jaccard_top5_normvar_vs_I=len(tV & tI) / len(tV | tI)))
        k = np.clip(np.digitize(mu, mu_edges[1:-1]), 0, 19)
        for kk in range(20):
            s = k == kk
            if s.sum() < 20:
                continue
            okk = s & ok
            byk.append(dict(band=b, mu_lo=mu_edges[kk], mu_hi=mu_edges[kk + 1], n=int(s.sum()), median_N=np.median(N[s]),
                            median_I=np.median(I[s]), median_I_over_N=np.median(I[s] / N[s]),
                            median_rel_err=np.median(err[okk] / I[okk]) if okk.sum() else np.nan,
                            q25_rel_err=np.quantile(err[okk] / I[okk], 0.25) if okk.sum() else np.nan,
                            q75_rel_err=np.quantile(err[okk] / I[okk], 0.75) if okk.sum() else np.nan,
                            median_abs_err=np.median(np.abs(err[s]))))
    # age changes, per CpG (65-74 minus 45-54)
    dI = cpg[f"I_exact|{C.PRIMARY_OLD}"] - cpg[f"I_exact|{C.YOUNG}"]; dN = cpg[f"s2|{C.PRIMARY_OLD}"] - cpg[f"s2|{C.YOUNG}"]
    mu0 = cpg[f"mu|{C.YOUNG}"]
    rows.append(dict(band=f"change {C.PRIMARY_OLD} - {C.YOUNG}", n_cpg=len(cpg), spearman_N_I=stats.spearmanr(dN, dI)[0],
                     pearson_N_I=np.corrcoef(dN, dI)[0, 1],
                     spearman_normvar_I=stats.spearmanr(dN / (mu0 * (1 - mu0)), dI)[0]))
    res = pd.DataFrame(rows); byk = pd.DataFrame(byk)
    res.to_csv(C.TAB / "stage2_variance_vs_mi.csv", index=False); byk.to_csv(C.TAB / "stage2_approx_by_mu.csv", index=False)

    # representative CpGs: similar between-donor variance (young band), different MI (interior vs near boundary)
    b = C.YOUNG
    df = pd.DataFrame({"probe_id": cpg.probe_id, "mu": cpg[f"mu|{b}"], "N": cpg[f"N|{b}"], "I": cpg[f"I_exact|{b}"],
                       "Ia": cpg[f"I_approx|{b}"], "q": cpg.q})
    edge = df[(df.mu < 0.06)]; mid = df[(df.mu > 0.45) & (df.mu < 0.55)]
    target = float(np.quantile(edge.N, 0.9))          # a clearly variable near-boundary CpG
    e = edge.iloc[(edge.N - target).abs().argsort()[:1]]
    mm = mid.iloc[(mid.N - e.N.iloc[0]).abs().argsort()[:1]]
    hi = df[(df.mu > 0.94)]; h = hi.iloc[(hi.N - e.N.iloc[0]).abs().argsort()[:1]]
    rep = pd.concat([mm.assign(role="interior"), e.assign(role="low boundary"), h.assign(role="high boundary")])
    rep["I_over_interior"] = rep.I / mm.I.iloc[0]
    rep.to_csv(C.TAB / "stage2_representative_cpgs.csv", index=False)

    # category rankings by variance vs by MI
    vals = pd.read_csv(C.TAB / "stage1_category_values.csv")
    chg = pd.read_csv(C.TAB / "stage1_changes.csv")
    cats = C.primary_categories()
    lv = vals[(vals.band == C.YOUNG) & vals.column.isin([f"{c}|all" for c in cats])].pivot(index="column", columns="metric", values="estimate")
    ch = chg[(chg.band == C.PRIMARY_OLD) & (chg.kind == "difference") & chg.column.isin([f"{c}|all" for c in cats])].pivot(
        index="column", columns="metric", values="estimate")
    rk = pd.DataFrame({"level_s2": lv.s2, "level_I": lv.I_exact, "level_mu_proxy_Iapprox": lv.I_approx,
                       "change_s2": ch.s2, "change_I": ch.I_exact})
    for c in list(rk.columns):
        rk[f"rank_{c}"] = rk[c].rank(ascending=False)
    rk.to_csv(C.TAB / "stage2_category_rankings.csv")
    tau_level = stats.kendalltau(rk.level_s2, rk.level_I)[0]; tau_change = stats.kendalltau(rk.change_s2, rk.change_I)[0]
    return cpg, res, byk, rep, rk, dict(kendall_tau_levels=tau_level, kendall_tau_changes=tau_change)


def fetch_betas(probes):
    coh = pd.read_csv(C.A2 / "metadata/cohorts_with_ids.csv", dtype={"participant": str})
    coh = coh[(coh.cohort == "monocyte") & (coh.role == "outcome") & (coh.age_band == C.YOUNG)]
    pid = np.load(C.BETA_CACHE / "probe_ids.npy").astype(str); smp = np.load(C.BETA_CACHE / "samples.npy").astype(str)
    beta = np.load(C.BETA_CACHE / "beta.npy", mmap_mode="r")
    r = {p: i for i, p in enumerate(pid)}; s = {x: i for i, x in enumerate(smp)}
    cols = np.array([s[p] for p in coh.participant])
    return {p: np.asarray(beta[r[p]], dtype=np.float64)[cols] for p in probes}


def figures(sh, con, cpg, byk, rep, rk):
    style()
    # ---------------- Figure 1: Stage 1
    fig = plt.figure(figsize=(200 * MM, 175 * MM))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    chg = pd.read_csv(C.TAB / "stage1_changes.csv")
    ages = {"45-54": 49.6, "55-64": 59.4, "65-74": 68.8, "75+": 77.7}
    for m, lab, col, mk in (("D", "ΔD total", COL["total"], "D"), ("N", "ΔN raw dispersion", COL["dispersion"], "o"),
                            ("B", "ΔB raw squared mean shift", COL["drift"], "^"), ("Bc", "ΔB_c corrected drift", COL["drift"], "v")):
        g = chg[(chg.column == "ALL|all") & (chg.metric == m) & (chg.kind == "difference")].set_index("band")
        x = [ages[C.YOUNG]] + [ages[b] for b in g.index]; yv = [0] + list(g.estimate * 1e4)
        lo = [0] + list(g.lo * 1e4); hi = [0] + list(g.hi * 1e4)
        ax.errorbar(x, yv, yerr=[np.subtract(yv, lo), np.subtract(hi, yv)], color=col, marker=mk, ms=3.5, lw=1,
                    capsize=1.5, label=lab, ls="--" if m == "Bc" else "-", mfc="white" if m == "Bc" else col)
    ax.axhline(0, color=SECONDARY, lw=0.5)
    ax.set_xlabel("Mean recorded age of band (years)"); ax.set_ylabel("Change from 45–54 (×10⁻⁴ β²)")
    ax.set_title("a  All 360,284 CpGs", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=6)
    # panel b: q-stratified D trajectories (dB)
    ax = fig.add_subplot(gs[0, 1])
    qb = chg[chg.column.str.startswith("qbin") & (chg.metric == "D") & (chg.kind == "dB") & (chg.band == C.PRIMARY_OLD)].copy()
    qb["q_mid"] = qb.column.str[4:6].astype(int) * 0.05 + 0.025
    qn = chg[chg.column.str.startswith("qbin") & (chg.metric == "s2") & (chg.kind == "dB") & (chg.band == C.PRIMARY_OLD)].copy()
    qn["q_mid"] = qn.column.str[4:6].astype(int) * 0.05 + 0.025
    vals = pd.read_csv(C.TAB / "stage1_category_values.csv")
    for d, lab, col, mk in ((qb, "D (total)", COL["total"], "D"), (qn, "s² (between-donor variance)", COL["dispersion"], "o")):
        ax.errorbar(d.q_mid, d.estimate, yerr=[d.estimate - d.lo, d.hi - d.estimate], color=col, marker=mk, ms=3, lw=0.8,
                    capsize=1.2, label=lab, mfc="white" if mk == "D" else col)
    ax.axhline(0, color=SECONDARY, lw=0.5)
    ax.set_xlabel("Youthful reference methylation q (0.05 bins)"); ax.set_ylabel("65–74 vs 45–54 (dB)")
    ax.set_title("b  By youthful methylation q", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=6)
    # panel c: systematic vs dispersion contrasts per category
    ax = fig.add_subplot(gs[1, 0])
    pr = con[(con.band == C.PRIMARY_OLD) & (con.kind == "change")]
    x = pr[pr.metric == "Bc"].set_index("category"); y = pr[pr.metric == "s2"].set_index("category")
    fam_col = {"ID": "#257de0", "PC": "#ec4647", "BI": "#d28e05", "CL": "#6a4ce2", "RE": "#008a17"}
    for cat in x.index:
        c = fam_col[cat[:2]]
        ax.errorbar(x.loc[cat, "estimate"] * 1e5, y.loc[cat, "estimate"] * 1e5,
                    xerr=[[(x.loc[cat, "estimate"] - x.loc[cat, "lo"]) * 1e5], [(x.loc[cat, "hi"] - x.loc[cat, "estimate"]) * 1e5]],
                    yerr=[[(y.loc[cat, "estimate"] - y.loc[cat, "lo"]) * 1e5], [(y.loc[cat, "hi"] - y.loc[cat, "estimate"]) * 1e5]],
                    color=c, marker="o", ms=3, lw=0.6, capsize=0)
        ax.annotate(LABEL[cat], (x.loc[cat, "estimate"] * 1e5, y.loc[cat, "estimate"] * 1e5), fontsize=4.6, color=c,
                    xytext=(2, 2), textcoords="offset points")
    ax.axhline(0, color=SECONDARY, lw=0.5); ax.axvline(0, color=SECONDARY, lw=0.5)
    ax.set_xlabel("Excess ΔB_c (×10⁻⁵ β², symlog)"); ax.set_ylabel("Excess Δs² (×10⁻⁵ β²)")
    ax.set_title("c  Drift vs dispersion excess", loc="left", fontweight="bold")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([-10, 0, 10, 100]); ax.set_xticklabels(["−10", "0", "10", "100"])
    # panel d: heatmap of standardized contrasts
    ax = fig.add_subplot(gs[1, 1])
    hm_metrics = [("D", "change", "ΔD"), ("Bc", "change", "ΔB_c"), ("s2", "change", "Δs²"), ("I_exact", "change", "ΔI(M;S)"),
                  ("KL_obs_ref", "change", "ΔE KL(P‖Q)"), ("H_mu", "change", "ΔH(μ)"), ("I_exact", "level", "I(M;S) at 45–54")]
    cats = C.primary_categories()
    Z = np.full((len(cats), len(hm_metrics)), np.nan); S = np.zeros_like(Z, dtype=bool)
    for jj, (m, kd, _) in enumerate(hm_metrics):
        band = C.YOUNG if kd == "level" else C.PRIMARY_OLD
        g = con[(con.metric == m) & (con.kind == kd) & (con.band == band)].set_index("category")
        Z[:, jj] = (g.estimate / g.se).reindex(cats).to_numpy(); S[:, jj] = g.resolved.reindex(cats).to_numpy()
    lim = 8
    im = ax.imshow(np.clip(Z, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(cats)):
        for jj in range(len(hm_metrics)):
            if S[i, jj]:
                ax.text(jj, i, "•", ha="center", va="center", fontsize=6, color=INK)
    ax.set_xticks(range(len(hm_metrics))); ax.set_xticklabels([h[2] for h in hm_metrics], rotation=40, ha="right", fontsize=5.5)
    ax.set_yticks(range(len(cats))); ax.set_yticklabels([LABEL[c] for c in cats], fontsize=5.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Contrast / bootstrap SE (clipped ±8)", fontsize=5.5)
    ax.set_title("d  Contrast / SE (65–74 vs 45–54)", loc="left", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"Fig1_stage1_error_architecture.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 2: Stage 2
    fig = plt.figure(figsize=(210 * MM, 165 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.85)
    b = C.YOUNG
    mu = cpg[f"mu|{b}"].to_numpy(); N = cpg[f"N|{b}"].to_numpy(); I = cpg[f"I_exact|{b}"].to_numpy(); Ia = cpg[f"I_approx|{b}"].to_numpy()
    ax = fig.add_subplot(gs[0, 0])
    hb = ax.hexbin(np.log10(N), np.log10(I), C=mu, reduce_C_function=np.mean, gridsize=60, cmap="viridis", mincnt=3, linewidths=0)
    cb = fig.colorbar(hb, ax=ax, fraction=0.05, pad=0.02); cb.set_label("μ", fontsize=6)
    ax.set_xlabel("log₁₀ variance N"); ax.set_ylabel("log₁₀ I(M;S) (bits)")
    ax.set_title("a  Variance vs MI", loc="left", fontweight="bold")
    for _, r in rep.iterrows():
        ax.plot(np.log10(r.N), np.log10(r.I), marker="*", color="#ec4647", ms=6, mec=INK, mew=0.3)
    ax = fig.add_subplot(gs[0, 1])
    ax.hexbin(np.log10(Ia), np.log10(I), gridsize=60, cmap="Greys", bins="log", mincnt=1, linewidths=0)
    lo_, hi_ = np.log10(I).min(), np.log10(I).max()
    ax.plot([lo_, hi_], [lo_, hi_], color="#ec4647", lw=0.6)
    ax.set_xlabel("log₁₀ I_approx"); ax.set_ylabel("log₁₀ I(M;S)")
    ax.set_title("b  Exact vs approx.", loc="left", fontweight="bold")
    ax = fig.add_subplot(gs[0, 2])
    g = byk[byk.band == b]
    mid = (g.mu_lo + g.mu_hi) / 2
    ax.fill_between(mid, g.q25_rel_err * 100, g.q75_rel_err * 100, color="#9dc8f7", lw=0)
    ax.plot(mid, g.median_rel_err * 100, color="#1757ac", marker="o", ms=2.5, lw=0.8)
    ax.axhline(0, color=SECONDARY, lw=0.5)
    ax.set_xlabel("mean methylation μ"); ax.set_ylabel("(I_approx − I) / I (%)")
    ax.set_title("c  Approx. error", loc="left", fontweight="bold")
    # representative CpGs
    ax = fig.add_subplot(gs[1, 0:2])
    betas = fetch_betas(rep.probe_id.tolist())
    cols = {"interior": "#257de0", "low boundary": "#ec4647", "high boundary": "#d28e05"}
    for _, r in rep.iterrows():
        v = betas[r.probe_id]
        ax.hist(v, bins=np.linspace(0, 1, 101), color=cols[r.role], alpha=0.65,
                label=f"{r.probe_id} ({r.role}): μ={r.mu:.3f}, N={r.N * 1e4:.2f}×10⁻⁴, I={r.I * 1e3:.2f} mbit")
    ax.set_xlabel("Donor methylation fraction β (45–54 outcome band, n = 200)"); ax.set_ylabel("donors")
    ax.set_title("d  Equal between-donor variance, different MI", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=5.5, loc="upper center")
    ax = fig.add_subplot(gs[1, 2])
    r_ = rk.copy(); r_.index = [LABEL[i.split("|")[0]] for i in r_.index]
    for nm, row in r_.iterrows():
        ax.plot([0, 1], [row.rank_level_s2, row.rank_level_I], color=SECONDARY, lw=0.6, marker="o", ms=2)
        ax.text(1.04, row.rank_level_I, nm, fontsize=4.6, va="center")
    ax.set_xlim(-0.2, 1.9); ax.invert_yaxis(); ax.set_xticks([0, 1]); ax.set_xticklabels(["rank by\nvariance", "rank by\nI(M;S)"])
    ax.set_ylabel("rank, 45–54 band"); ax.set_yticks([1, 5, 10, 15])
    ax.set_title("e  Category ranks", loc="left", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"Fig2_stage2_variance_vs_information.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    cn, mets, bands, X, XB, hq = load()
    vals, chg, con, sh = stage1(cn, mets, bands, X, XB, hq)
    kl = stage2_kl(cn, mets, bands, X, XB)
    cpg, res, byk, rep, rk, taus = stage2_cpg(con)
    figures(sh, con, cpg, byk, rep, rk)
    key = dict(taus=taus, max_identity_residual_shares=float(sh.identity_residual.abs().max()),
               max_kl_identity_residual=float(kl.identity_residual.abs().max()))
    (C.TAB / "stage12_key_numbers.json").write_text(json.dumps(key, indent=2))
    C.log_run("s02_stage12_statistics", key)
    pd.set_option("display.width", 250)
    print(json.dumps(key, indent=2))
    print(sh[sh.column == "ALL|all"].to_string())
    p = con[con.primary].sort_values(["metric", "category"])
    print(p[["category", "metric", "estimate", "lo", "hi", "lo_block", "hi_block", "p_holm", "resolved", "generalizes"]].to_string())
    print(res.to_string()); print(rep.to_string()); print(rk.to_string())


if __name__ == "__main__":
    main()
