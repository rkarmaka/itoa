#!/usr/bin/env python3
"""Stage r04: cross-cell-type validation within MESA (paired monocyte and CD4+ T-cell arrays of the same donors).

Cohort (A2 locked): 211 genotype-verified pairs = 39 held-out 45-54 reference donors (R_pair) + 172 evaluation donors
(45-54: 40, 55-64: 71, 65-74: 54, 75+: 7). The 75+ band (7 donors) is below CD4_MIN_BAND_N and is not analysed.
For BOTH cell types the reference is R_pair (39 donors), so the two cell types are compared on identical donors.
Primary: unadjusted (equal weights; the cohort is too small for the R1-R3 balancing designs). Amendment A1
(reference/plan_amendments.md, before any CD4 statistic): a sex-balanced sensitivity scheme ("SEX"), entropy balancing
of the array-inferred female indicator in every group to the pooled proportion of the 211 donors, refitted in every
replicate and applied identically to both cell types.

Per cell type, the same exact decompositions as the monocyte cohort (D = B + N; E KL(P_s||Q) = KL(Pbar||Q) + I;
H(mu) = E H(p_s) + I), category minus matched-control contrasts with each cell type's own locked categories and
matched controls (CD4: E043 chromatin, CD4 matched controls; monocytes: the s01 columns). The donor bootstrap uses the
SAME multiplicities for both cell types (pairs resampled jointly), so monocyte-CD4 differences keep the donor pairing.

Outputs: tables/cd4_*.csv, tables/cd4_key_numbers.json, _cache/r04_replicates.npz.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r04_cd4_paired.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

import common as FC  # noqa: E402
import s01_compute_moments as S01  # noqa: E402
from itoa.core.metrics import entropy  # noqa: E402
from itoa.statistics import balancing as bal  # noqa: E402
from itoa.statistics import framework as fw  # noqa: E402
from itoa.statistics.category_aging import bh, block_count_matrix, bootstrap_summary, holm  # noqa: E402

METRICS = ["D", "B", "N", "Bc", "s2", "H_mu", "H_within", "I_exact", "KL_obs_ref", "KL_mu_ref"]
CELLS = {"CD4": R.CD4_CACHE, "Monocyte": R.MONO_CACHE}
DB_METRICS = ["D", "N", "s2", "I_exact", "KL_obs_ref"]


def build_columns_cell(feats, cats, mc, primary, cell):
    """s01 column definitions for one cell type (universe, categories: all / treated / controls 1/k, q bins)."""
    if cell == "Monocyte":
        S, names, _ = S01.build_columns(feats, cats, mc, primary)
        return S, names
    idx = {p: i for i, p in enumerate(feats.probe_id)}
    mcc = mc[(mc.cell_type == cell) & (mc.spec == "primary")]
    assert len(mcc), f"no locked primary matched controls for {cell}"
    rows, cols, vals, names = [], [], [], []

    def add(name, members, weights=None):
        j = len(names); names.append(name)
        r = np.array([idx[m] for m in members], dtype=np.int64)
        rows.append(r); cols.append(np.full(len(r), j)); vals.append(np.ones(len(r)) if weights is None else np.asarray(weights, float))
    add("ALL|all", feats.probe_id)
    for cat in primary:
        add(f"{cat}|all", cats[cat][cell])
        m = mcc[mcc.category == cat]
        k = m.groupby("treated").control.transform("size")
        add(f"{cat}|treated", m.treated.unique())
        add(f"{cat}|control", m.control.to_numpy(), 1.0 / k.to_numpy())
    q = feats[f"{cell}_young_mean"].to_numpy()
    qb = np.clip(np.digitize(q, FC.Q_BIN_EDGES[1:-1]), 0, len(FC.Q_BIN_EDGES) - 2)
    for b in range(len(FC.Q_BIN_EDGES) - 1):
        add(f"qbin{b:02d}|all", feats.probe_id[qb == b])
    S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(feats), len(names)))
    S.sum_duplicates()
    return S, names


def summ(est, rd, rb):
    s = bootstrap_summary(est, rd); sb = bootstrap_summary(est, rb)
    return dict(estimate=est, se=s["se"], lo=s["basic_lo"], hi=s["basic_hi"], p=s["p"], n_rep=s["n_rep"],
                se_block=sb["se"], lo_block=sb["basic_lo"], hi_block=sb["basic_hi"])


def db(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(a / b)


def weight_sets(donors, groups, counts):
    """R0 (equal) and SEX (entropy balancing of the female indicator to the pooled 211-donor proportion) per group."""
    fem = donors.female.to_numpy(float)[:, None]
    t = fem.mean(axis=0)
    out, fails = {}, {}
    for scheme in ("R0", "SEX"):
        W, W2, nf = {}, {}, {}
        for g, ix in groups.items():
            c = counts[:, ix]
            if scheme == "R0":
                w = c / c.sum(axis=1, keepdims=True)
                nf[g] = 0
            else:
                w = np.full(c.shape, np.nan); nf[g] = 0
                for r in range(c.shape[0]):
                    res = bal.entropy_balance(fem[ix], t, base=c[r], scale=np.array([fem.std()]), tol=R.EB_TOL, max_iter=R.EB_MAX_ITER)
                    if res["converged"]:
                        w[r] = res["weights"]
                    else:
                        nf[g] += 1
            W[g] = w; W2[g] = bal.draw_level_w2(w, c)
        out[scheme] = (W, W2); fails[scheme] = nf
    return out, fails


def compute(feats, cols, donors, bands_used, counts, Cblk, bdense, wsets):
    probe = feats.probe_id.to_numpy()
    caches = {}
    for cell, path in CELLS.items():
        pid = np.load(path / "probe_ids.npy").astype(str); smp = np.load(path / "samples.npy").astype(str)
        rmap = {p: i for i, p in enumerate(pid)}; smap = {s: i for i, s in enumerate(smp)}
        crow = np.array([rmap[p] for p in probe]); dcol = np.array([smap[str(p)] for p in donors.participant])
        assert (pid[crow] == probe).all() and len(set(dcol)) == len(dcol)
        caches[cell] = (np.load(path / "beta.npy", mmap_mode="r"), crow, dcol)
    order = np.argsort(caches["Monocyte"][1])
    gix = {g: np.flatnonzero(donors.group.to_numpy() == g) for g in ["REF", *bands_used]}
    Bp1 = counts.shape[0]
    acc = {sc: {c: {m: {b: np.zeros((Bp1, len(cols[c][1]))) for b in bands_used} for m in METRICS} for c in CELLS} for sc in wsets}
    accB = {sc: {c: {m: {b: np.zeros((Bp1, len(cols[c][1]))) for b in bands_used} for m in METRICS} for c in CELLS} for sc in wsets}
    denB = {c: np.zeros((Bp1, len(cols[c][1]))) for c in CELLS}
    ver, rng_ = [], {c: [1.0, 0.0] for c in CELLS}
    t0 = time.time()
    chunks = [order[i:i + R.CHUNK] for i in range(0, len(order), R.CHUNK)]
    for ci, ch in enumerate(chunks):
        Cb = Cblk[:, bdense[ch]].astype(np.float64)
        for cell in CELLS:
            beta, crow, dcol = caches[cell]
            rows = crow[ch]; o = np.argsort(rows)
            blk = np.asarray(beta[rows[o]], dtype=np.float64)[:, dcol]
            Xc = np.empty_like(blk); Xc[o] = blk
            P = np.ascontiguousarray(Xc.T)
            if not np.isfinite(P).all() or P.min() <= 0 or P.max() >= 1:
                raise ValueError(f"{cell}: non-finite or boundary beta in chunk {ci}")
            rng_[cell] = [min(rng_[cell][0], P.min()), max(rng_[cell][1], P.max())]
            H = entropy(P); P2 = P * P
            ScT = cols[cell][0][ch].T.tocsr()
            denB[cell] += (ScT @ Cb.T).T
            ir = gix["REF"]
            for sc, (W, W2) in wsets.items():
                q = W["REF"] @ P[ir]; q2 = W["REF"] @ P2[ir]; Nref = np.maximum(q2 - q * q, 0.0)
                for b in bands_used:
                    ix = gix[b]
                    m1 = W[b] @ P[ix]; m2 = W[b] @ P2[ix]; mh = W[b] @ H[ix]
                    dd = fw.decomposition_from_moments(m1, m2, mh, q)
                    cc = bal.corrected_components(dd["N"], dd["B"], W2[b][:, None], Nref, W2["REF"][:, None])
                    dd["Bc"], dd["s2"] = cc["Bc"], cc["s2"]
                    if ci == 0 and sc == "R0":                  # equal-weight correction equals the s01 formula exactly
                        ref_bc = fw.corrected_drift(m1, m2, len(ix), q, q2, len(ir))
                        assert np.max(np.abs(ref_bc - dd["Bc"])) < 1e-15
                    for m in METRICS:
                        v = dd[m]
                        acc[sc][cell][m][b] += (ScT @ v.T).T
                        accB[sc][cell][m][b] += (ScT @ (v * Cb).T).T
                    x = bal.weighted_direct_decomposition(P[ix], W[b][0], P[ir], W["REF"][0])
                    ver.append(dict(scheme=sc, cell=cell, chunk=ci, band=b,
                                    max_abs_D_minus_B_plus_N=float(np.max(np.abs(x["D"] - x["B"] - x["N"]))),
                                    max_abs_KL_identity=float(np.max(np.abs(x["KL_obs_ref"] - x["KL_mu_ref"] - x["I_exact"]))),
                                    max_abs_moment_vs_direct=float(max(np.max(np.abs(dd[k][0] - x[k])) for k in
                                                                       ("D", "B", "N", "I_exact", "KL_obs_ref", "KL_mu_ref")))))
        if ci % 10 == 0:
            print(f"chunk {ci + 1}/{len(chunks)}  {time.time() - t0:.0f}s", flush=True)
    return acc, accB, denB, pd.DataFrame(ver), rng_


def main() -> int:
    R.verify_lock()
    t0 = time.time()
    feats, cats, mc, _ = S01.design()
    bf = pd.read_csv(R.A2 / "reference/baseline_features.csv.gz", usecols=["probe_id", "CD4_young_mean"])
    feats = feats.merge(bf, on="probe_id", how="left", validate="1:1")
    primary = FC.primary_categories()
    co = pd.read_csv(R.A2 / "metadata/cohorts_with_ids.csv", dtype={"participant": str})
    pc = co[co.cohort == "paired"].copy()
    pc["group"] = np.where(pc.role == "reference", "REF", pc.age_band)
    counts_by_group = pc.group.value_counts().to_dict()
    assert len(pc) == 211 and counts_by_group["REF"] == 39 and (pc.role == "outcome").sum() == 172
    bands_used = [b for b in R.BANDS if counts_by_group.get(b, 0) >= R.CD4_MIN_BAND_N]
    out = pc[pc.role == "outcome"].reset_index(drop=True); ref = pc[pc.role == "reference"].reset_index(drop=True)
    donors = pd.concat([out, ref], ignore_index=True)
    cnt = np.hstack([fw.stratified_bootstrap_counts(out.age_band.to_numpy(), R.CD4_N_BOOT, R.CD4_SEED_OUTCOME),
                     fw.stratified_bootstrap_counts(np.zeros(len(ref)), R.CD4_N_BOOT, R.CD4_SEED_REF)]).astype(np.float64)
    _, bdense = np.unique(feats.block_1mb.to_numpy(), return_inverse=True)
    nb = bdense.max() + 1
    Cblk = np.vstack([np.ones((1, nb), dtype=np.int32), block_count_matrix(nb, R.CD4_N_BOOT, R.CD4_SEED_BLOCK)])
    mc_all = pd.read_csv(R.A2 / "reference/matched_controls.csv.gz")      # S01.design() keeps monocyte rows only
    cols = {c: build_columns_cell(feats, cats, mc if c == "Monocyte" else mc_all, primary, c) for c in CELLS}
    for c in CELLS:
        den = np.asarray(cols[c][0].sum(axis=0)).ravel()
        assert (den > 0).all(), f"{c}: empty weight columns {[n for n, v in zip(cols[c][1], den) if v <= 0]}"
    groups = {g: np.flatnonzero(donors.group.to_numpy() == g) for g in ["REF", *bands_used]}
    wsets, fails = weight_sets(donors, groups, cnt)
    wdiag = []
    for sc, (W, _) in wsets.items():
        for g, ix in groups.items():
            w0 = W[g][0]
            wdiag.append(dict(scheme=sc, group=g, n=len(ix), female_unweighted=float(donors.female.to_numpy()[ix].mean()),
                              female_weighted=float(w0 @ donors.female.to_numpy()[ix]), ess=float(1 / np.sum(w0 ** 2)),
                              max_weight_ratio=float(w0.max() * len(ix)), boot_failed=int(fails[sc][g])))
    pd.DataFrame(wdiag).to_csv(R.TAB / "cd4_weights_summary.csv", index=False)
    acc, accB, denB, ver, rng_ = compute(feats, cols, donors, bands_used, cnt, Cblk, bdense, wsets)
    schemes = list(wsets)
    np.savez_compressed(R.CACHE / "r04_replicates.npz", bands=np.array(bands_used), metrics=np.array(METRICS), schemes=np.array(schemes),
                        **{f"cnames_{c}": np.array(cols[c][1]) for c in CELLS},
                        **{f"den0_{c}": np.asarray(cols[c][0].sum(axis=0)).ravel() for c in CELLS},
                        **{f"denB_{c}": denB[c] for c in CELLS},
                        **{f"acc_{sc}_{c}": np.stack([[acc[sc][c][m][b] for b in bands_used] for m in METRICS]) for sc in schemes for c in CELLS},
                        **{f"accB_{sc}_{c}": np.stack([[accB[sc][c][m][b] for b in bands_used] for m in METRICS]) for sc in schemes for c in CELLS})
    ver.to_csv(R.TAB / "cd4_identity_verification.csv", index=False)

    # ------------------------------------------------ statistics
    mi = {m: i for i, m in enumerate(METRICS)}; bi = {b: i for i, b in enumerate(bands_used)}; y = bi[R.YOUNG]
    ci = {c: {n: i for i, n in enumerate(cols[c][1])} for c in CELLS}
    gw, sh, con, diff, agr = [], [], [], [], []
    full_all = pd.read_csv(R.TAB / "category_contrasts.csv")
    for sc in schemes:
        X, XB = {}, {}
        for c in CELLS:
            den0 = np.asarray(cols[c][0].sum(axis=0)).ravel()
            X[c] = np.stack([[acc[sc][c][m][b] for b in bands_used] for m in METRICS]) / den0
            with np.errstate(invalid="ignore"):
                XB[c] = np.stack([[accB[sc][c][m][b] for b in bands_used] for m in METRICS]) / denB[c][None, None]
        for c in CELLS:
            j = ci[c]["ALL|all"]
            for b in bands_used:
                for m in METRICS:
                    v = X[c][mi[m], bi[b], :, j]; vb = XB[c][mi[m], bi[b], :, j]
                    gw.append(dict(scheme=sc, cell=c, band=b, metric=m, kind="value", **summ(v[0], v[1:], vb[1:])))
                    if b == R.YOUNG:
                        continue
                    d = v - X[c][mi[m], y, :, j]; dbk = vb - XB[c][mi[m], y, :, j]
                    gw.append(dict(scheme=sc, cell=c, band=b, metric=m, kind="difference", **summ(d[0], d[1:], dbk[1:])))
                    if m in DB_METRICS:
                        d = db(v, X[c][mi[m], y, :, j]); dbk = db(vb, XB[c][mi[m], y, :, j])
                        gw.append(dict(scheme=sc, cell=c, band=b, metric=m, kind="dB", **summ(d[0], d[1:], dbk[1:])))
                if b == R.YOUNG:
                    continue
                g = lambda m, A=X: A[c][mi[m], bi[b], :, j] - A[c][mi[m], y, :, j]  # noqa: E731
                for nm, num, den in (("share_B_of_dD", "B", "D"), ("share_N_of_dD", "N", "D"),
                                     ("share_KLsys_of_dKL", "KL_mu_ref", "KL_obs_ref"), ("share_I_of_dKL", "I_exact", "KL_obs_ref")):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r_ = g(num) / g(den); rb_ = g(num, XB) / g(den, XB)
                    sh.append(dict(scheme=sc, cell=c, band=b, share=nm, **summ(r_[0], r_[1:], rb_[1:])))
            for cat in primary:
                t, k = ci[c][f"{cat}|treated"], ci[c][f"{cat}|control"]
                for b in bands_used[1:]:
                    for m in METRICS:
                        f = lambda A: (A[c][mi[m], bi[b], :, t] - A[c][mi[m], y, :, t]) - (A[c][mi[m], bi[b], :, k] - A[c][mi[m], y, :, k])  # noqa: E731
                        d = f(X); dbk = f(XB)
                        con.append(dict(scheme=sc, cell=c, category=cat, band=b, metric=m, kind="change", **summ(d[0], d[1:], dbk[1:])))
                        if m in DB_METRICS:
                            f2 = lambda A: db(A[c][mi[m], bi[b], :, t], A[c][mi[m], y, :, t]) - db(A[c][mi[m], bi[b], :, k], A[c][mi[m], y, :, k])  # noqa: E731
                            d = f2(X); dbk = f2(XB)
                            con.append(dict(scheme=sc, cell=c, category=cat, band=b, metric=m, kind="dB_change", **summ(d[0], d[1:], dbk[1:])))
        # paired CD4 - monocyte differences (same donor multiplicities)
        b = R.PRIMARY_OLD
        jm, jc = ci["Monocyte"]["ALL|all"], ci["CD4"]["ALL|all"]
        for nm, fun in (("dB D", lambda c, A, jj: db(A[c][mi["D"], bi[b], :, jj], A[c][mi["D"], y, :, jj])),
                        ("share_N_of_dD", lambda c, A, jj: (A[c][mi["N"], bi[b], :, jj] - A[c][mi["N"], y, :, jj]) / (A[c][mi["D"], bi[b], :, jj] - A[c][mi["D"], y, :, jj])),
                        ("share_I_of_dKL", lambda c, A, jj: (A[c][mi["I_exact"], bi[b], :, jj] - A[c][mi["I_exact"], y, :, jj]) / (A[c][mi["KL_obs_ref"], bi[b], :, jj] - A[c][mi["KL_obs_ref"], y, :, jj])),
                        ("Delta D", lambda c, A, jj: A[c][mi["D"], bi[b], :, jj] - A[c][mi["D"], y, :, jj])):
            with np.errstate(divide="ignore", invalid="ignore"):
                d = fun("CD4", X, jc) - fun("Monocyte", X, jm); dbk = fun("CD4", XB, jc) - fun("Monocyte", XB, jm)
            diff.append(dict(scheme=sc, quantity=nm, band=b, comparison="CD4 minus paired monocytes", **summ(d[0], d[1:], dbk[1:])))
        for cat in primary:
            for m in ("B", "N", "Bc", "s2", "KL_mu_ref", "I_exact"):
                f = lambda c, A: (A[c][mi[m], bi[b], :, ci[c][f"{cat}|treated"]] - A[c][mi[m], y, :, ci[c][f"{cat}|treated"]]) - \
                    (A[c][mi[m], bi[b], :, ci[c][f"{cat}|control"]] - A[c][mi[m], y, :, ci[c][f"{cat}|control"]])  # noqa: E731
                d = f("CD4", X) - f("Monocyte", X); dbk = f("CD4", XB) - f("Monocyte", XB)
                diff.append(dict(scheme=sc, quantity=f"category excess {m}", category=cat, band=b, comparison="CD4 minus paired monocytes",
                                 **summ(d[0], d[1:], dbk[1:])))
    gw, sh, con, diff = pd.DataFrame(gw), pd.DataFrame(sh), pd.DataFrame(con), pd.DataFrame(diff)
    con["p_holm"] = np.nan; con["p_bh"] = np.nan
    for _, gg in con.groupby(["scheme", "cell", "band", "metric", "kind"]):
        con.loc[gg.index, "p_holm"] = holm(gg.p.to_numpy()); con.loc[gg.index, "p_bh"] = bh(gg.p.to_numpy())
    con["resolved"] = (np.sign(con.lo) == np.sign(con.hi)) & (con.lo != 0) & (con.p_holm < 0.05)
    con["generalizes"] = con.resolved & (np.sign(con.lo_block) == np.sign(con.hi_block))

    # agreement of category patterns: full monocytes (r03, R0 and R3), paired monocytes, paired CD4
    b = R.PRIMARY_OLD
    for sc in schemes:
        for full_spec in ("R0", "R3"):
            full = full_all[(full_all.spec == full_spec) & (full_all.kind == "change") & (full_all.band == b)]
            for m in ("B", "N", "Bc", "s2", "KL_mu_ref", "I_exact", "D"):
                A_ = full[full.metric == m].set_index("category").reindex(primary)
                Pm = con[(con.scheme == sc) & (con.cell == "Monocyte") & (con.metric == m) & (con.kind == "change") & (con.band == b)].set_index("category").reindex(primary)
                Pc = con[(con.scheme == sc) & (con.cell == "CD4") & (con.metric == m) & (con.kind == "change") & (con.band == b)].set_index("category").reindex(primary)
                pairs_ = [(f"full monocytes ({full_spec}) vs paired monocytes", A_, Pm), (f"full monocytes ({full_spec}) vs paired CD4", A_, Pc)]
                if full_spec == "R0":
                    pairs_.append(("paired monocytes vs paired CD4", Pm, Pc))
                for nm, u, v in pairs_:
                    ru = u.resolved & u.generalizes; rv = v.resolved & v.generalizes
                    agr.append(dict(scheme=sc, metric=m, comparison=nm, sign_agreement=int((np.sign(u.estimate) == np.sign(v.estimate)).sum()), n=16,
                                    spearman=float(stats.spearmanr(u.estimate, v.estimate)[0]),
                                    n_resolved_first=int(ru.sum()), n_resolved_second=int(rv.sum()),
                                    resolved_in_both_same_sign=int((ru & rv & (np.sign(u.estimate) == np.sign(v.estimate))).sum()),
                                    resolved_opposite_sign=int((ru & rv & (np.sign(u.estimate) != np.sign(v.estimate))).sum()),
                                    first_resolved_second_same_sign=int((ru & (np.sign(u.estimate) == np.sign(v.estimate))).sum())))
    agr = pd.DataFrame(agr)
    gw.to_csv(R.TAB / "cd4_genomewide.csv", index=False); sh.to_csv(R.TAB / "cd4_shares.csv", index=False)
    con.to_csv(R.TAB / "cd4_category_contrasts.csv", index=False); diff.to_csv(R.TAB / "cd4_minus_monocyte_paired.csv", index=False)
    agr.to_csv(R.TAB / "cd4_pattern_agreement.csv", index=False)
    key = dict(n_pairs=int(len(pc)), n_by_group=counts_by_group, bands_analysed=bands_used, reference="R_pair (39) for both cell types",
               schemes=schemes, sex_weight_fit_failures=fails["SEX"], beta_range=rng_,
               max_identity_residual=float(ver[["max_abs_D_minus_B_plus_N", "max_abs_KL_identity"]].max().max()),
               max_moment_vs_direct=float(ver.max_abs_moment_vs_direct.max()), seconds=round(time.time() - t0))
    (R.TAB / "cd4_key_numbers.json").write_text(json.dumps(key, indent=2, default=str))
    R.log_run("r04_cd4_paired", key)
    pd.set_option("display.width", 250)
    print(json.dumps(key, indent=2, default=str))
    print(sh[sh.band == b].to_string()); print(agr.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
