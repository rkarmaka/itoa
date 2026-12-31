#!/usr/bin/env python3
"""Stage r03: statistics and tables from the r02 replicate cache (no pass over the beta cache).

Tables (results/itoa_framework_final/final_robustness/tables/):
  reproduction_vs_s01_replicates.csv   R0 replicate sums vs the saved s01 cache (every replicate, column, metric, band)
  reproduction_vs_saved_tables.csv     R0 estimates/intervals vs stage1_*/stage2_* tables (full precision)
  benchmark_check.csv                  R0 headline numbers vs the brief's rounded benchmarks
  genomewide_values.csv                spec x band x metric (all CpGs): estimate, donor and donor x block intervals
  genomewide_changes.csv               spec x older band x metric: difference, dB and % change vs 45-54
  genomewide_shares.csv                exact-identity shares of the change (quadratic and KL), with intervals
  adjustment_effects_genomewide.csv    spec minus R0 for every genome-wide change and share (paired replicates)
  headline_before_after.csv            compact before/after table (65-74 vs 45-54)
  category_contrasts.csv               category minus matched-control change, spec x band x metric; Holm; block
  category_comparison.csv              spec vs R0 per metric: sign agreement, Spearman, ratios, changed conclusions
  category_adjustment_effects.csv      spec minus R0 category contrast, paired intervals
  matching_balance_by_spec.csv         matched treated vs control balance on q_w and log SD_w under each spec
Stability: 75+ is standardized unstably under R1-R3 (r01 criteria); those rows carry weights_stable = False and are
excluded from headline statements.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r03_statistics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

import common as FC  # noqa: E402
from itoa.statistics.category_aging import bh, bootstrap_summary, holm  # noqa: E402

SPECS = ["R0", "R1", "R2", "R3", "REG"]
DB_METRICS = ["D", "N", "s2", "I_exact", "KL_obs_ref"]
PRIMARY_CAT_METRICS = ["D", "B", "N", "Bc", "s2", "KL_mu_ref", "I_exact", "KL_obs_ref"]
SHARED_WITH_S01 = ["D", "B", "N", "Bc", "s2", "H_mu", "H_within", "I_exact", "KL_obs_ref", "KL_mu_ref"]


def load():
    z = np.load(R.CACHE / "r02_replicates_primary.npz", allow_pickle=False)
    cn = list(z["cnames"]); mets = list(z["metrics"]); bands = list(z["bands"]); specs = list(z["specs"])
    with np.errstate(invalid="ignore"):
        X = z["acc"] / z["den0"][None, None, None, None, :]
        XB = z["accB"] / z["denB"][None, None, None, :, :]
    return cn, mets, bands, specs, X, XB, z


def summ(est, rd, rb):
    s = bootstrap_summary(est, rd); sb = bootstrap_summary(est, rb)
    return dict(estimate=est, se=s["se"], lo=s["basic_lo"], hi=s["basic_hi"], pct_lo=s["ci_lo"], pct_hi=s["ci_hi"], p=s["p"],
                n_rep=s["n_rep"], se_block=sb["se"], lo_block=sb["basic_lo"], hi_block=sb["basic_hi"], p_block=sb["p"],
                n_rep_block=sb["n_rep"])


def db(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(a / b)


def stable_map() -> dict:
    w = pd.read_csv(R.TAB / "weights_summary.csv")
    m = {(r.spec, r.group): bool(r.stable) for r in w.itertuples()}
    for g in R.GROUPS:
        m[("REG", g)] = True
    return m


def band_stable(st, spec, band):
    return st[(spec, band)] and st[(spec, "REF")] and st[(spec, R.YOUNG)]


def main() -> int:
    R.verify_lock()
    cn, mets, bands, specs, X, XB, z = load()
    assert specs == SPECS
    si = {s: i for i, s in enumerate(specs)}; mi = {m: i for i, m in enumerate(mets)}
    bi = {b: i for i, b in enumerate(bands)}; ci = {c: i for i, c in enumerate(cn)}
    y = bi[R.YOUNG]
    st = stable_map()
    out = {}

    # ================================================= reproduction of the original (R0) analysis
    s01 = np.load(R.FW_CACHE / "stage1_category_replicates_primary.npz", allow_pickle=False)
    s01m = list(s01["metrics"]); assert list(s01["cnames"]) == cn and list(s01["bands"]) == bands
    rep = []
    for m in SHARED_WITH_S01:
        a0 = s01["acc"][s01m.index(m)]; aB = s01["accB"][s01m.index(m)]
        r0 = z["acc"][si["R0"], mi[m]]; rB = z["accB"][si["R0"], mi[m]]
        scale = np.maximum(np.abs(a0), 1e-300)
        rep.append(dict(metric=m, max_abs_diff_donor=float(np.max(np.abs(r0 - a0))), max_rel_diff_donor=float(np.max(np.abs(r0 - a0) / scale)),
                        max_abs_diff_block=float(np.max(np.abs(rB - aB))),
                        n_values=int(r0.size), identical=bool(np.array_equal(r0, a0) and np.array_equal(rB, aB))))
    rep.append(dict(metric="den0/denB", max_abs_diff_donor=float(np.max(np.abs(z["den0"] - s01["den0"]))),
                    max_abs_diff_block=float(np.max(np.abs(z["denB"] - s01["denB"]))), n_values=int(z["denB"].size),
                    identical=bool(np.array_equal(z["den0"], s01["den0"]) and np.array_equal(z["denB"], s01["denB"]))))
    rep = pd.DataFrame(rep)
    rep.to_csv(R.TAB / "reproduction_vs_s01_replicates.csv", index=False)

    # ================================================= genome-wide values, changes, shares
    j = ci["ALL|all"]
    vals, chg, shr, eff = [], [], [], []
    for s in specs:
        for m in mets:
            for b in bands:
                v = X[si[s], mi[m], bi[b], :, j]; vb = XB[si[s], mi[m], bi[b], :, j]
                vals.append(dict(spec=s, band=b, metric=m, weights_stable=st[(s, b)] and st[(s, "REF")], **summ(v[0], v[1:], vb[1:])))
        for b in bands[1:]:
            stab = band_stable(st, s, b)
            for m in mets:
                d = X[si[s], mi[m], bi[b], :, j] - X[si[s], mi[m], y, :, j]
                dbk = XB[si[s], mi[m], bi[b], :, j] - XB[si[s], mi[m], y, :, j]
                chg.append(dict(spec=s, band=b, metric=m, kind="difference", weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
                if m in DB_METRICS:
                    d = db(X[si[s], mi[m], bi[b], :, j], X[si[s], mi[m], y, :, j])
                    dbk = db(XB[si[s], mi[m], bi[b], :, j], XB[si[s], mi[m], y, :, j])
                    chg.append(dict(spec=s, band=b, metric=m, kind="dB", weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
                    d = 100 * (X[si[s], mi[m], bi[b], :, j] / X[si[s], mi[m], y, :, j] - 1)
                    dbk = 100 * (XB[si[s], mi[m], bi[b], :, j] / XB[si[s], mi[m], y, :, j] - 1)
                    chg.append(dict(spec=s, band=b, metric=m, kind="percent", weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
            g = lambda m, A=X: A[si[s], mi[m], bi[b], :, j] - A[si[s], mi[m], y, :, j]  # noqa: E731
            for name, num, den in (("share_B_of_dD", "B", "D"), ("share_N_of_dD", "N", "D"),
                                   ("share_KLsys_of_dKL", "KL_mu_ref", "KL_obs_ref"), ("share_I_of_dKL", "I_exact", "KL_obs_ref"),
                                   ("share_I_of_dHmu", "I_exact", "H_mu"), ("share_Hwithin_of_dHmu", "H_within", "H_mu")):
                with np.errstate(divide="ignore", invalid="ignore"):
                    r_ = g(num) / g(den); rb_ = g(num, XB) / g(den, XB)
                shr.append(dict(spec=s, band=b, share=name, weights_stable=stab, **summ(r_[0], r_[1:], rb_[1:])))
            # Explicit finite-sample bias-corrected quadratic shares: delta_Bc / (delta_Bc + delta_s2) and delta_s2 / (delta_Bc + delta_s2)
            for name, num in (("share_Bc_of_dDbc", "Bc"), ("share_s2_of_dDbc", "s2")):
                with np.errstate(divide="ignore", invalid="ignore"):
                    r_ = g(num) / (g("Bc") + g("s2"))
                    rb_ = g(num, XB) / (g("Bc", XB) + g("s2", XB))
                shr.append(dict(spec=s, band=b, share=name, weights_stable=stab, **summ(r_[0], r_[1:], rb_[1:])))
            ids = dict(quadratic=float(np.max(np.abs(g("D") - g("B") - g("N")))),
                       kl=float(np.max(np.abs(g("KL_obs_ref") - g("KL_mu_ref") - g("I_exact")))),
                       entropy=float(np.max(np.abs(g("H_mu") - g("H_within") - g("I_exact")))))
            shr.append(dict(spec=s, band=b, share="identity_residuals_all_replicates", estimate=max(ids.values()), **{f"resid_{k}": v for k, v in ids.items()}))
    vals, chg, shr = pd.DataFrame(vals), pd.DataFrame(chg), pd.DataFrame(shr)

    # spec minus R0 (paired replicates), genome-wide
    for s in specs[1:]:
        for b in bands[1:]:
            stab = band_stable(st, s, b)
            for m in mets:
                f = lambda sp, A: A[si[sp], mi[m], bi[b], :, j] - A[si[sp], mi[m], y, :, j]  # noqa: E731
                d = f(s, X) - f("R0", X); dbk = f(s, XB) - f("R0", XB)
                eff.append(dict(spec=s, band=b, quantity=f"Delta {m}", weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
                if m in DB_METRICS:
                    f = lambda sp, A: db(A[si[sp], mi[m], bi[b], :, j], A[si[sp], mi[m], y, :, j])  # noqa: E731
                    d = f(s, X) - f("R0", X); dbk = f(s, XB) - f("R0", XB)
                    eff.append(dict(spec=s, band=b, quantity=f"dB {m}", weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
            for name, num, den in (("share_B_of_dD", "B", "D"), ("share_N_of_dD", "N", "D"),
                                   ("share_KLsys_of_dKL", "KL_mu_ref", "KL_obs_ref"), ("share_I_of_dKL", "I_exact", "KL_obs_ref")):
                def sh(sp, A):
                    gg = lambda m_: A[si[sp], mi[m_], bi[b], :, j] - A[si[sp], mi[m_], y, :, j]  # noqa: E731
                    with np.errstate(divide="ignore", invalid="ignore"):
                        return gg(num) / gg(den)
                d = sh(s, X) - sh("R0", X); dbk = sh(s, XB) - sh("R0", XB)
                eff.append(dict(spec=s, band=b, quantity=name, weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
    eff = pd.DataFrame(eff)
    vals.to_csv(R.TAB / "genomewide_values.csv", index=False)
    chg.to_csv(R.TAB / "genomewide_changes.csv", index=False)
    shr.to_csv(R.TAB / "genomewide_shares.csv", index=False)
    eff.to_csv(R.TAB / "adjustment_effects_genomewide.csv", index=False)

    # ================================================= category contrasts
    cats = FC.primary_categories()
    assert len(cats) == 16
    con = []
    for s in specs:
        for cat in cats:
            t, k = ci[f"{cat}|treated"], ci[f"{cat}|control"]
            for m in mets:
                d = X[si[s], mi[m], y, :, t] - X[si[s], mi[m], y, :, k]; dbk = XB[si[s], mi[m], y, :, t] - XB[si[s], mi[m], y, :, k]
                con.append(dict(spec=s, category=cat, band=R.YOUNG, metric=m, kind="level", weights_stable=st[(s, R.YOUNG)] and st[(s, "REF")],
                                **summ(d[0], d[1:], dbk[1:])))
                for b in bands[1:]:
                    stab = band_stable(st, s, b)
                    dt = X[si[s], mi[m], bi[b], :, t] - X[si[s], mi[m], y, :, t]; dk = X[si[s], mi[m], bi[b], :, k] - X[si[s], mi[m], y, :, k]
                    dtb = XB[si[s], mi[m], bi[b], :, t] - XB[si[s], mi[m], y, :, t]; dkb = XB[si[s], mi[m], bi[b], :, k] - XB[si[s], mi[m], y, :, k]
                    con.append(dict(spec=s, category=cat, band=b, metric=m, kind="change", weights_stable=stab, treated_change=dt[0],
                                    control_change=dk[0], **summ(dt[0] - dk[0], (dt - dk)[1:], (dtb - dkb)[1:])))
                    if m in DB_METRICS:
                        dt = db(X[si[s], mi[m], bi[b], :, t], X[si[s], mi[m], y, :, t]); dk = db(X[si[s], mi[m], bi[b], :, k], X[si[s], mi[m], y, :, k])
                        dtb = db(XB[si[s], mi[m], bi[b], :, t], XB[si[s], mi[m], y, :, t]); dkb = db(XB[si[s], mi[m], bi[b], :, k], XB[si[s], mi[m], y, :, k])
                        con.append(dict(spec=s, category=cat, band=b, metric=m, kind="dB_change", weights_stable=stab, treated_change=dt[0],
                                        control_change=dk[0], **summ(dt[0] - dk[0], (dt - dk)[1:], (dtb - dkb)[1:])))
    con = pd.DataFrame(con)
    con["p_holm"] = np.nan; con["p_bh"] = np.nan
    for _, gg in con.groupby(["spec", "band", "metric", "kind"]):
        con.loc[gg.index, "p_holm"] = holm(gg.p.to_numpy()); con.loc[gg.index, "p_bh"] = bh(gg.p.to_numpy())
    con["resolved"] = (np.sign(con.lo) == np.sign(con.hi)) & (con.lo != 0) & (con.p_holm < 0.05)
    con["generalizes"] = con.resolved & (np.sign(con.lo_block) == np.sign(con.hi_block))
    con.to_csv(R.TAB / "category_contrasts.csv", index=False)

    # spec minus R0 category contrasts (paired)
    ce = []
    for s in specs[1:]:
        for cat in cats:
            t, k = ci[f"{cat}|treated"], ci[f"{cat}|control"]
            for b in bands[1:]:
                stab = band_stable(st, s, b)
                for m in PRIMARY_CAT_METRICS:
                    f = lambda sp, A: (A[si[sp], mi[m], bi[b], :, t] - A[si[sp], mi[m], y, :, t]) - (A[si[sp], mi[m], bi[b], :, k] - A[si[sp], mi[m], y, :, k])  # noqa: E731
                    d = f(s, X) - f("R0", X); dbk = f(s, XB) - f("R0", XB)
                    ce.append(dict(spec=s, category=cat, band=b, metric=m, weights_stable=stab, **summ(d[0], d[1:], dbk[1:])))
    ce = pd.DataFrame(ce)
    ce.to_csv(R.TAB / "category_adjustment_effects.csv", index=False)

    # agreement statistics, spec vs R0
    cmp_rows = []
    for s in specs[1:]:
        for b in bands[1:]:
            for m in PRIMARY_CAT_METRICS + ["H_mu", "H_within"]:
                for kd in ("change", "dB_change"):
                    a0 = con[(con.spec == "R0") & (con.band == b) & (con.metric == m) & (con.kind == kd)].set_index("category").reindex(cats)
                    a1 = con[(con.spec == s) & (con.band == b) & (con.metric == m) & (con.kind == kd)].set_index("category").reindex(cats)
                    if a0.estimate.isna().all():
                        continue
                    ok0 = a0.resolved & a0.generalizes; ok1 = a1.resolved & a1.generalizes
                    changed = [c for c in cats if (ok0[c], np.sign(a0.estimate[c]) if ok0[c] else 0) != (ok1[c], np.sign(a1.estimate[c]) if ok1[c] else 0)]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = (a1.estimate / a0.estimate).replace([np.inf, -np.inf], np.nan)
                    cmp_rows.append(dict(spec=s, band=b, metric=m, kind=kd, weights_stable=band_stable(st, s, b),
                                         sign_agreement=int((np.sign(a0.estimate) == np.sign(a1.estimate)).sum()), n_categories=len(cats),
                                         sign_agreement_among_R0_resolved=f"{int(((np.sign(a0.estimate) == np.sign(a1.estimate)) & ok0).sum())}/{int(ok0.sum())}",
                                         spearman=float(stats.spearmanr(a0.estimate, a1.estimate)[0]),
                                         pearson=float(np.corrcoef(a0.estimate, a1.estimate)[0, 1]),
                                         median_ratio=float(np.nanmedian(ratio)), ratio_min=float(np.nanmin(ratio)), ratio_max=float(np.nanmax(ratio)),
                                         n_resolved_generalizing_R0=int(ok0.sum()), n_resolved_generalizing_spec=int(ok1.sum()),
                                         n_changed_conclusion=len(changed), changed_categories=";".join(changed),
                                         max_abs_difference=float(np.max(np.abs(a1.estimate - a0.estimate)))))
    cmp_ = pd.DataFrame(cmp_rows)
    cmp_.to_csv(R.TAB / "category_comparison.csv", index=False)

    # ================================================= reproduction vs saved tables (R0)
    rt = []
    sv = pd.read_csv(R.FW_TAB / "stage1_category_values.csv")
    mine = vals[vals.spec == "R0"].set_index(["band", "metric"])
    for r in sv[(sv.column == "ALL|all") & sv.metric.isin(mets)].itertuples():
        q = mine.loc[(r.band, r.metric)]
        rt.append(dict(table="stage1_category_values (ALL|all)", key=f"{r.metric} {r.band}", saved=r.estimate, recomputed=q.estimate,
                       abs_diff=abs(r.estimate - q.estimate), abs_diff_lo=abs(r.lo - q.lo), abs_diff_hi=abs(r.hi - q.hi)))
    sc = pd.read_csv(R.FW_TAB / "stage1_changes.csv")
    mine = chg[chg.spec == "R0"].set_index(["band", "metric", "kind"])
    for r in sc[(sc.column == "ALL|all") & sc.metric.isin(mets)].itertuples():
        if (r.band, r.metric, r.kind) not in mine.index:
            continue
        q = mine.loc[(r.band, r.metric, r.kind)]
        rt.append(dict(table="stage1_changes (ALL|all)", key=f"{r.metric} {r.kind} {r.band}", saved=r.estimate, recomputed=q.estimate,
                       abs_diff=abs(r.estimate - q.estimate), abs_diff_lo=abs(r.lo - q.lo), abs_diff_hi=abs(r.hi - q.hi)))
    scc = pd.read_csv(R.FW_TAB / "stage1_category_contrasts.csv")
    mine = con[con.spec == "R0"].set_index(["category", "band", "metric", "kind"])
    mx = dict(est=0.0, lo=0.0, hi=0.0, lo_block=0.0, holm=0.0, flags=0, n=0)
    for r in scc[scc.metric.isin(mets)].itertuples():
        key = (r.category, r.band, r.metric, r.kind)
        if key not in mine.index:
            continue
        q = mine.loc[key]
        mx["est"] = max(mx["est"], abs(r.estimate - q.estimate)); mx["lo"] = max(mx["lo"], abs(r.lo - q.lo))
        mx["hi"] = max(mx["hi"], abs(r.hi - q.hi)); mx["lo_block"] = max(mx["lo_block"], abs(r.lo_block - q.lo_block))
        mx["holm"] = max(mx["holm"], abs(r.p_holm - q.p_holm)); mx["flags"] += int((r.resolved != q.resolved) or (r.generalizes != q.generalizes))
        mx["n"] += 1
    rt.append(dict(table="stage1_category_contrasts (all categories, bands, metrics, kinds)", key=f"{mx['n']} rows",
                   abs_diff=mx["est"], abs_diff_lo=mx["lo"], abs_diff_hi=mx["hi"], abs_diff_lo_block=mx["lo_block"],
                   abs_diff_p_holm=mx["holm"], n_flag_mismatches=mx["flags"]))
    ssh = pd.read_csv(R.FW_TAB / "stage1_shares.csv")
    mine = shr[shr.spec == "R0"].set_index(["band", "share"])
    for r in ssh[ssh.column == "ALL|all"].itertuples():
        for nm, saved in (("share_B_of_dD", r.share_dB_of_dD), ("share_N_of_dD", r.share_dN_of_dD)):
            q = mine.loc[(r.band, nm)]
            rt.append(dict(table="stage1_shares (ALL|all)", key=f"{nm} {r.band}", saved=saved, recomputed=q.estimate, abs_diff=abs(saved - q.estimate)))
    skl = pd.read_csv(R.FW_TAB / "stage2_kl_decomposition.csv")
    mine = vals[vals.spec == "R0"].set_index(["band", "metric"])
    for r in skl[skl.column == "ALL|all"].itertuples():
        for nm, saved in (("KL_obs_ref", r.E_KL_obs_ref), ("KL_mu_ref", r.KL_mix_ref), ("I_exact", r.I_MS)):
            q = mine.loc[(r.band, nm)]
            rt.append(dict(table="stage2_kl_decomposition (ALL|all)", key=f"{nm} {r.band}", saved=saved, recomputed=q.estimate,
                           abs_diff=abs(saved - q.estimate)))
    rt = pd.DataFrame(rt)
    rt.to_csv(R.TAB / "reproduction_vs_saved_tables.csv", index=False)

    # benchmark (brief, rounded)
    gc = chg[(chg.spec == "R0") & (chg.band == R.PRIMARY_OLD)].set_index(["metric", "kind"])
    gv = vals[(vals.spec == "R0")].set_index(["band", "metric"])
    gs = shr[(shr.spec == "R0") & (shr.band == R.PRIMARY_OLD)].set_index("share")
    bench = [("Baseline D (x1e-4)", gv.loc[(R.YOUNG, "D"), "estimate"] * 1e4, 9.54, 0.005),
             ("D at 65-74 (x1e-4)", gv.loc[(R.PRIMARY_OLD, "D"), "estimate"] * 1e4, 14.36, 0.005),
             ("Relative departure (dB)", gc.loc[("D", "dB"), "estimate"], 1.78, 0.005),
             ("Systematic share of increase (%)", gs.loc["share_B_of_dD", "estimate"] * 100, 7.3, 0.05),
             ("Dispersion share of increase (%)", gs.loc["share_N_of_dD", "estimate"] * 100, 92.7, 0.05),
             ("KL increase (x1e-3 bits/CpG)", gc.loc[("KL_obs_ref", "difference"), "estimate"] * 1e3, 1.78, 0.005),
             ("Sample-associated MI share of KL increase (%)", gs.loc["share_I_of_dKL", "estimate"] * 100, 92.3, 0.05)]
    bench = pd.DataFrame([dict(item=a, recomputed_full_precision=b, brief_rounded=c, tolerance=t, matches=bool(abs(round(b, 2 if t < 0.01 else 1) - c) <= t + 1e-9))
                          for a, b, c, t in bench])
    bench.to_csv(R.TAB / "benchmark_check.csv", index=False)

    # ================================================= headline before/after (65-74 vs 45-54)
    hl = []
    for s in specs:
        c_ = chg[(chg.spec == s) & (chg.band == R.PRIMARY_OLD)].set_index(["metric", "kind"])
        v_ = vals[(vals.spec == s)].set_index(["band", "metric"])
        s_ = shr[(shr.spec == s) & (shr.band == R.PRIMARY_OLD)].set_index("share")
        row = dict(spec=s, D_45_54=v_.loc[(R.YOUNG, "D"), "estimate"], D_65_74=v_.loc[(R.PRIMARY_OLD, "D"), "estimate"])
        for m in ("D", "B", "N", "Bc", "s2", "KL_obs_ref", "KL_mu_ref", "I_exact", "H_mu", "H_within"):
            r_ = c_.loc[(m, "difference")]
            row[f"d{m}"] = r_.estimate; row[f"d{m}_lo"] = r_.lo; row[f"d{m}_hi"] = r_.hi
        for m in ("D", "N", "KL_obs_ref", "I_exact"):
            r_ = c_.loc[(m, "dB")]
            row[f"dB_{m}"] = r_.estimate; row[f"dB_{m}_lo"] = r_.lo; row[f"dB_{m}_hi"] = r_.hi
        for nm in ("share_B_of_dD", "share_N_of_dD", "share_KLsys_of_dKL", "share_I_of_dKL"):
            r_ = s_.loc[nm]
            row[nm] = r_.estimate; row[f"{nm}_lo"] = r_.lo; row[f"{nm}_hi"] = r_.hi
        hl.append(row)
    hl = pd.DataFrame(hl)
    hl.to_csv(R.TAB / "headline_before_after.csv", index=False)

    # ================================================= matched-control balance after donor standardization
    qz = np.load(R.CACHE / "r02_reference_q_sd_primary.npz", allow_pickle=False)
    pid = qz["probe_id"]
    pos = pd.Series(np.arange(len(pid)), index=pid)
    mc = pd.read_csv(R.A2 / "reference/matched_controls.csv.gz")
    mc = mc[(mc.cell_type == "Monocyte") & (mc.spec == "primary")]
    mb = []
    for cat in cats:
        mm = mc[mc.category == cat]
        tr = pos.reindex(mm.treated.unique()).to_numpy(); co = pos.reindex(mm.control.to_numpy()).to_numpy()
        kw = 1.0 / mm.groupby("treated").control.transform("size").to_numpy()
        for s in specs:
            for var, arr in (("q_w", qz[f"q_{s}"]), ("log_sd_w", np.log(np.maximum(qz[f"sd_{s}"], 1e-6)))):
                a, b = arr[tr], arr[co]
                mb_ = np.average(b, weights=kw)
                sd_p = np.sqrt((a.var() + np.average((b - mb_) ** 2, weights=kw)) / 2)
                mb.append(dict(category=cat, spec=s, variable=var, treated_mean=a.mean(), control_mean=mb_, smd=(a.mean() - mb_) / sd_p))
    mb = pd.DataFrame(mb)
    piv = mb.pivot_table(index=["category", "variable"], columns="spec", values="smd")
    piv.to_csv(R.TAB / "matching_balance_by_spec.csv")

    # ================================================= key numbers
    out = dict(reproduction_max_abs_replicate_diff=float(rep.max_abs_diff_donor.max()),
               reproduction_identical_replicates=bool(rep.identical.all()),
               reproduction_saved_tables_max_abs_diff=float(np.nanmax(rt[["abs_diff", "abs_diff_lo", "abs_diff_hi"]].to_numpy())),
               benchmark_all_match=bool(bench.matches.all()),
               max_identity_residual_change_all_replicates=float(shr[shr.share == "identity_residuals_all_replicates"].estimate.max()),
               matching_max_abs_smd={s: float(mb[mb.spec == s].smd.abs().max()) for s in specs})
    (R.TAB / "r03_key_numbers.json").write_text(json.dumps(out, indent=2))
    R.log_run("r03_statistics", out)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(json.dumps(out, indent=2)); print(bench.to_string())
    print(hl.T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
