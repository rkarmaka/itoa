"""Stage p03: per-CpG age effects, donor-level metrics and the shared paired donor bootstrap, for every panel.

Usage: p03_compute.py --beta normalized|raw

Cohort: the 211 matched participants of the base analysis (order = base donor_code order, so the bootstrap draws
equal base s04). Design X = [1, (age - 50)/10, female] for both cell types (paired, same covariates).

Per CpG (all eligible CpGs + the 8 technically excluded published markers):
  OLS slope b (beta per decade) and HC3 SE, fitted mean at 50 and 75 (sex at the cohort mean)
Per participant and panel (weighted CpG means; matched controls weigh 1/k per matched set):
  BCE vs Loyfer, cross-lineage BCE, lineage margin, excess BCE (KL) vs the younger MESA reference (leave-one-out),
  methylation entropy, residual power N and L_N (dB), mean beta; monocyte KL vs an independent younger reference
  (unmatched participants); paired JSD between a participant's monocyte and CD4 profiles (two-lineage panels)
Bootstrap (B = 2000 paired donor resamples, counts reproduce base s04 draws; models refitted per replicate):
  per-panel mean |b|, mean b, mean toward-other-lineage drift; per-replicate slopes of the published markers and
  their controls (for matched-set resampling); identity MI at 50 and 75 (all panels) and on a 2.5-year grid
  (two-lineage panels other than all_eligible); donor-level metric slopes (metrics fixed, regression refitted)

Outputs: results/<source>/... and results/_cache/<source>_*.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

from itoa.core.metrics import bce, entropy  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402
from itoa.statistics import panel_contrast as pc  # noqa: E402

BC, BA = P.BC, P.BA
BOOT_GRID = np.arange(45.0, 75.01, 2.5)
CELL_KEYS = {"normalized": {"Monocyte": "mono", "CD4": "cd4"}, "raw": {"Monocyte": "mono_raw", "CD4": "cd4_raw"}}
QCOL = {"Monocyte": ("q_Monocyte", "q_CD4_total"), "CD4": ("q_CD4_total", "q_Monocyte")}


def load(key: str, participants, probes, chunk: int = 20000) -> np.ndarray:
    """participants x probes float64, read row-chunk-wise from the cache (avoids full-width float64 copies)."""
    c = BA.caches()[key]
    col = {s: i for i, s in enumerate(c["samples"].astype(str))}
    cols = np.array([col[str(p)] for p in participants])
    ri = BA.row_index(key)
    rows = np.array([ri[p] for p in probes])
    out = np.empty((len(cols), len(rows)), dtype=np.float64)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]; o = np.argsort(r)
        blk = np.asarray(c["beta"][r[o]])[:, cols].astype(np.float64)
        tmp = np.empty_like(blk); tmp[o] = blk
        out[:, s:s + chunk] = tmp.T
    return out


def weights(n: int, members: dict[int, float]) -> np.ndarray:
    w = np.zeros(n)
    for j, v in members.items():
        w[j] += v
    return w / w.sum() if w.sum() > 0 else w


def build_weights(S: np.ndarray, pan: dict, mc: pd.DataFrame, refall: pd.DataFrame, ver: pd.DataFrame):
    """Panel weight vectors over S per cell type, toward-sign weight vectors, joint (two-lineage) weights."""
    pos = {p: i for i, p in enumerate(S)}
    n = len(S)
    uni = lambda ids: weights(n, {pos[p]: 1.0 for p in ids})          # noqa: E731
    # toward-other-lineage sign of each identity CpG: q-based in the universe, group-based for extras
    grp = ver.set_index("probe_id").group
    def sign_of(p, cell):
        if p in refall.index:
            qo, qt = refall.at[p, QCOL[cell][0]], refall.at[p, QCOL[cell][1]]
            return float(np.sign(qt - qo))
        g = grp[p]
        return {("Blood-Mono+Macro", "Monocyte"): 1.0, ("Blood-Mono+Macro", "CD4"): -1.0,
                ("Blood-T", "Monocyte"): -1.0, ("Blood-T", "CD4"): 1.0}[(g, cell)]
    W, WT, info = {}, {}, {}
    for cell in ("Monocyte", "CD4"):
        Wc, WTc = {}, {}
        for name in ["published_all", "published_mono", "published_T", "published_discriminating",
                     "published_all50_technical_sensitivity", "locked_8577", "all_eligible"]:
            Wc[name] = uni(pan[name])
            if name != "all_eligible":
                s = np.zeros(n); s[[pos[p] for p in pan[name]]] = [sign_of(p, cell) for p in pan[name]]
                WTc[name] = Wc[name] * s
        for tgt, short in (("published_all", "published"), ("locked_8577", "locked")):
            m = mc[(mc.target_panel == tgt) & (mc.cell_type == cell)]
            k = m.groupby("identity_cpg").size()
            ids = k.index.tolist()
            Wc[f"{short}_matched_identity"] = uni(ids)
            cw = {}
            for t, g in m.groupby("identity_cpg"):
                for cpg in g.control_cpg:
                    cw[pos[cpg]] = cw.get(pos[cpg], 0.0) + 1.0 / len(g)
            Wc[f"bg_{short}"] = weights(n, cw)
            s_id = np.zeros(n); s_id[[pos[p] for p in ids]] = [sign_of(p, cell) for p in ids]
            WTc[f"{short}_matched_identity"] = Wc[f"{short}_matched_identity"] * s_id
            s_bg = np.zeros(n)
            for t, g in m.groupby("identity_cpg"):
                s_bg[[pos[c] for c in g.control_cpg]] = sign_of(t, cell)
            WTc[f"bg_{short}"] = Wc[f"bg_{short}"] * s_bg
            info[(cell, short)] = dict(n_identity=len(pan[tgt]), n_identity_matched=len(ids),
                                       n_controls=int(len(m)), k_min=int(k.min()), k_max=int(k.max()))
        W[cell], WT[cell] = Wc, WTc
    J = {name: uni(pan[name]) for name in ["published_all", "published_mono", "published_T", "published_discriminating",
                                           "published_all50_technical_sensitivity", "locked_8577", "all_eligible"]}
    for short in ("published", "locked"):
        J[f"bg_{short}"] = weights(n, {})
        acc = {}
        for p in pan[f"bg_{short}_joint"]:
            acc[pos[p]] = acc.get(pos[p], 0.0) + 1.0
        J[f"bg_{short}"] = weights(n, acc)
    return W, WT, J, info


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--beta", choices=["normalized", "raw"], default="normalized")
    args = ap.parse_args(); src = args.beta
    lock = P.verify_lock()
    t0 = time.time()
    out_dir = P.RES / src; out_dir.mkdir(parents=True, exist_ok=True); P.CACHE.mkdir(parents=True, exist_ok=True)
    pan = P.panels()
    mc = pd.read_csv(P.REF / "matched_controls.csv")
    ver = pd.read_csv(P.REF / "published_markers_verified.csv")
    refall = pd.read_csv(BC.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    extras = [p for p in pan["published_all50_technical_sensitivity"] if p not in refall.index]
    S = np.array(list(refall.index) + extras)
    n_s = len(S)
    pos = {p: i for i, p in enumerate(S)}
    W, WT, J, winfo = build_weights(S, pan, mc, refall, ver)
    pnames = list(W["Monocyte"].keys())
    tnames = list(WT["Monocyte"].keys())
    jnames = list(J.keys())
    q = {c: (np.r_[refall[QCOL[c][0]].to_numpy(float), np.full(len(extras), np.nan)],
             np.r_[refall[QCOL[c][1]].to_numpy(float), np.full(len(extras), np.nan)]) for c in QCOL}
    has_q = np.isfinite(q["Monocyte"][0])

    pairs = BA.matched(); n = len(pairs)
    age = pairs.age.to_numpy(float); fem = pairs.female.to_numpy(float)
    X = np.column_stack([np.ones(n), (age - P.REF_AGE) / P.DECADE, fem])
    young = (age >= P.YOUNG_BAND[0]) & (age <= P.YOUNG_BAND[1])
    print(f"[{src}] loading {n} x {n_s} for both cell types", flush=True)
    Y = {c: load(k, pairs.participant, S) for c, k in CELL_KEYS[src].items()}
    for c in Y:
        if not np.isfinite(Y[c]).all():
            raise SystemExit(f"non-finite beta in {c} ({src})")
    clip_counts = {c: int(((Y[c] <= 0) | (Y[c] >= 1)).sum()) for c in Y}
    eps = P.KL_EPS
    Yl = {c: np.clip(Y[c], eps, 1 - eps) for c in Y}                    # for log-based metrics only
    clip_counts_eps = {c: int(((Y[c] < eps) | (Y[c] > 1 - eps)).sum()) for c in Y}
    print("boundary values:", clip_counts, "clipped at eps:", clip_counts_eps, flush=True)

    # ------------------------------------------------------------ per-CpG point estimates
    per_cpg = []
    point = {}
    for c in Y:
        b, se = pc.hc3_columns(X, Y[c], 1)
        coef = ii.ols(ii.age_design(age, P.REF_AGE, 1, fem), Y[c])             # centred sex: intercept = mean at 50
        p50 = coef[0]; p75 = coef[0] + coef[1] * (P.OLD_AGE - P.REF_AGE) / P.DECADE
        point[c] = dict(b=b, se=se, p50=p50, p75=p75)
        d = pd.DataFrame(dict(probe_id=S, cell_type=c, slope_per_decade=b, se_hc3=se, fitted_50=p50, fitted_75=p75,
                              q_own=q[c][0], q_other=q[c][1]))
        per_cpg.append(d)
    per_cpg = pd.concat(per_cpg, ignore_index=True)
    memb = {name: set(pan[name]) for name in ["published_all", "published_mono", "published_T", "locked_8577",
                                               "bg_published_monocyte", "bg_published_cd4", "bg_locked_monocyte",
                                               "bg_locked_cd4", "published_all50_technical_sensitivity"]}
    for name, s in memb.items():
        per_cpg[f"in_{name}"] = per_cpg.probe_id.isin(s)
    per_cpg["in_all_eligible"] = per_cpg.probe_id.isin(set(refall.index))
    per_cpg.to_csv(out_dir / "cpg_age_effects_all.csv.gz", index=False, float_format="%.6g")
    small = per_cpg[per_cpg[[c for c in per_cpg.columns if c.startswith("in_") and c != "in_all_eligible"]].any(axis=1)]
    small.to_csv(out_dir / "cpg_age_effects_panels.csv", index=False)
    print(f"per-CpG done {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------ donor-level metrics (weighted CpG means)
    rows = []
    def add(cell, metric, M, wdict, names=None, mask=None):
        """M: n x n_s per-donor per-CpG values; weighted means for every panel in wdict."""
        for name in (names or wdict):
            w = wdict[name]
            if mask is not None and np.any(w[~mask] != 0):
                continue                                                      # metric undefined for some CpGs
            rows.append(pd.DataFrame(dict(donor_code=pairs.donor_code, age=age, female=fem, cell_type=cell, panel=name,
                                          metric=metric, value=M @ w)))
    for c in Y:
        qo, qt = q[c]
        with np.errstate(invalid="ignore"):
            ce_own = bce(np.broadcast_to(np.nan_to_num(qo), Yl[c].shape), Yl[c])
            ce_oth = bce(np.broadcast_to(np.nan_to_num(qt), Yl[c].shape), Yl[c])
        add(c, "bce_loyfer_bits", ce_own, W[c], mask=has_q)
        add(c, "kl_loyfer_bits", ce_own - entropy(np.nan_to_num(qo))[None, :], W[c], mask=has_q)
        add(c, "cross_lineage_bce_bits", ce_oth, W[c], mask=has_q)
        add(c, "lineage_margin_bits", ce_oth - ce_own, W[c], mask=has_q)
        del ce_own, ce_oth
        sy = Y[c][young].sum(axis=0); ny = young.sum()
        mref = np.where(young[:, None], (sy[None, :] - Y[c]) / (ny - 1), (sy / ny)[None, :])
        kl = bce(np.clip(mref, eps, 1 - eps), Yl[c]) - entropy(np.clip(mref, eps, 1 - eps))
        add(c, "excess_bce_kl_young_bits", kl, W[c]); del mref, kl
        add(c, "entropy_bits", entropy(Y[c]), W[c])
        add(c, "mean_beta", Y[c], W[c])
        R2 = ii.loo_residuals(X, Y[c]) ** 2
        for name, w in W[c].items():
            N = R2 @ w
            rows.append(pd.DataFrame(dict(donor_code=pairs.donor_code, age=age, female=fem, cell_type=c, panel=name,
                                          metric="residual_power", value=N)))
            rows.append(pd.DataFrame(dict(donor_code=pairs.donor_code, age=age, female=fem, cell_type=c, panel=name,
                                          metric="L_N_dB", value=ii.db(N, N[young].mean()))))
        del R2
    # monocyte KL against a younger reference from participants outside the matched cohort (independent donors)
    mono_all = BA.monocytes()
    indep = mono_all[~mono_all.participant.isin(set(pairs.participant)) & (mono_all.age >= P.YOUNG_BAND[0]) &
                     (mono_all.age <= P.YOUNG_BAND[1])]
    if src == "normalized":
        m_ind = load("mono", indep.participant, S).mean(axis=0)
        mi_c = np.clip(m_ind, eps, 1 - eps)
        kl_ind = bce(np.broadcast_to(mi_c, Yl["Monocyte"].shape), Yl["Monocyte"]) - entropy(mi_c)[None, :]
        add("Monocyte", "excess_bce_kl_young_independent_bits", kl_ind, W["Monocyte"]); del kl_ind
    # two-lineage: paired JSD per participant
    jsd = ii.identity_mi(Y["Monocyte"], Y["CD4"])
    add("Monocyte+CD4", "paired_jsd_bits", jsd, J); del jsd
    donors = pd.concat(rows, ignore_index=True)
    donors["beta_source"] = src
    donors.to_csv(out_dir / "donor_metrics.csv.gz", index=False, float_format="%.8g")
    print(f"donor metrics done {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------ shared paired bootstrap
    counts = pc.bootstrap_counts(n, P.N_BOOT, P.BOOT_SEED)
    Ginv = pc.replicate_inverse(X, counts)
    zbar = (counts @ fem) / n                                                 # weighted sex mean per replicate
    # donor-level metric slopes (metric fixed, regression refitted)
    keys = donors[["cell_type", "panel", "metric"]].drop_duplicates().reset_index(drop=True)
    D = np.column_stack([donors.value[(donors.cell_type == r.cell_type) & (donors.panel == r.panel) &
                                      (donors.metric == r.metric)].to_numpy() for r in keys.itertuples()])
    bcoef = pc.replicate_coefficients(X, D, counts, Ginv)                     # B x 3 x series
    b_pt, se_pt = pc.hc3_columns(X, D, 1)
    a_pt = np.linalg.lstsq(ii.age_design(age, P.REF_AGE, 1, fem), D, rcond=None)[0][0]
    keys["estimate_per_decade"] = b_pt; keys["hc3_se"] = se_pt; keys["value_at_50"] = a_pt
    np.savez_compressed(P.CACHE / f"{src}_donor_slope_boot.npz", slopes=bcoef[:, 1, :], keys=keys.to_numpy().astype(str))
    keys.to_csv(out_dir / "donor_metric_series.csv", index=False)

    # per-CpG replicate fits
    small_ids = sorted(set(pan["published_all50_technical_sensitivity"]) | set(pan["bg_published_joint"]))
    small_idx = np.array([pos[p] for p in small_ids])
    grid_union = sorted(set(small_ids) | set(pan["locked_8577"]) | set(pan["bg_locked_joint"]))
    grid_idx = np.array([pos[p] for p in grid_union])
    x50, x75 = 0.0, (P.OLD_AGE - P.REF_AGE) / P.DECADE
    absacc = {c: np.zeros((P.N_BOOT, len(pnames))) for c in Y}
    sgnacc = {c: np.zeros((P.N_BOOT, len(pnames))) for c in Y}
    towacc = {c: np.zeros((P.N_BOOT, len(tnames))) for c in Y}
    mi2 = np.zeros((P.N_BOOT, 2, len(jnames)))
    small_slopes = {c: np.zeros((P.N_BOOT, len(small_idx))) for c in Y}
    Wm = {c: np.column_stack([W[c][k] for k in pnames]) for c in Y}
    WTm = {c: np.column_stack([WT[c][k] for k in tnames]) for c in Y}
    Jm = np.column_stack([J[k] for k in jnames])

    def fitted(coef, xa):
        return np.clip(coef[:, 0, :] + coef[:, 2, :] * zbar[:, None] + coef[:, 1, :] * xa, 0.0, 1.0)

    small_pos = {j: i for i, j in enumerate(small_idx)}
    for s in range(0, n_s, P.CHUNK):
        sl = slice(s, min(s + P.CHUNK, n_s))
        cf = {c: pc.replicate_coefficients(X, Y[c][:, sl], counts, Ginv) for c in Y}
        for c in Y:
            bsl = cf[c][:, 1, :]
            absacc[c] += np.abs(bsl) @ Wm[c][sl]
            sgnacc[c] += bsl @ Wm[c][sl]
            towacc[c] += bsl @ WTm[c][sl]
            inside = [(j - s, small_pos[j]) for j in range(sl.start, sl.stop) if j in small_pos]
            if inside:
                a_, b_ = zip(*inside)
                small_slopes[c][:, list(b_)] = bsl[:, list(a_)]
        for ai, xa in enumerate((x50, x75)):
            Ijs = ii.identity_mi(fitted(cf["Monocyte"], xa), fitted(cf["CD4"], xa))
            mi2[:, ai, :] += Ijs @ Jm[sl]
        if (s // P.CHUNK) % 15 == 0:
            print(f"  chunk {s // P.CHUNK + 1}/{-(-n_s // P.CHUNK)}  {time.time() - t0:.0f}s", flush=True)
    # grid MI for two-lineage panels other than all_eligible
    gnames = [k for k in jnames if k != "all_eligible"]
    Jg = np.column_stack([J[k][grid_idx] for k in gnames])
    Jg = Jg / Jg.sum(axis=0, keepdims=True)
    mig = np.zeros((P.N_BOOT, len(BOOT_GRID), len(gnames)))
    for s in range(0, len(grid_idx), P.CHUNK):
        ix = grid_idx[s:s + P.CHUNK]
        cf = {c: pc.replicate_coefficients(X, Y[c][:, ix], counts, Ginv) for c in Y}
        for ai, a in enumerate(BOOT_GRID):
            xa = (a - P.REF_AGE) / P.DECADE
            mig[:, ai, :] += ii.identity_mi(fitted(cf["Monocyte"], xa), fitted(cf["CD4"], xa)) @ Jg[s:s + P.CHUNK]
    # point-estimate MI curves (1-year grid) for every two-lineage panel
    grid1 = np.arange(P.GRID[0], P.GRID[1] + 1.0)
    pm, _ = ii.fitted_type_means(Y["Monocyte"], age, grid1, P.REF_AGE, 1, fem)
    pcd, _ = ii.fitted_type_means(Y["CD4"], age, grid1, P.REF_AGE, 1, fem)
    Ipt = ii.identity_mi(pm, pcd) @ Jm                                         # grid x panels
    del pm, pcd
    np.savez_compressed(P.CACHE / f"{src}_cpg_boot.npz", absacc_mono=absacc["Monocyte"], absacc_cd4=absacc["CD4"],
                        sgnacc_mono=sgnacc["Monocyte"], sgnacc_cd4=sgnacc["CD4"], towacc_mono=towacc["Monocyte"],
                        towacc_cd4=towacc["CD4"], pnames=np.array(pnames), tnames=np.array(tnames), jnames=np.array(jnames),
                        mi2=mi2, mig=mig, gnames=np.array(gnames), boot_grid=BOOT_GRID, Ipt=Ipt, grid1=grid1,
                        small_ids=np.array(small_ids), small_mono=small_slopes["Monocyte"], small_cd4=small_slopes["CD4"])
    # point estimates of panel summaries
    pt = []
    for c in Y:
        b = point[c]["b"]; se = point[c]["se"]
        for k in pnames:
            w = W[c][k]
            pt.append(dict(cell_type=c, panel=k, n_cpgs=int((w > 0).sum()), mean_abs_slope=float(np.abs(b) @ w),
                           mean_slope=float(b @ w), rms_slope=float(np.sqrt((b ** 2) @ w)),
                           mean_sq_slope_minus_se2=float((b ** 2 - se ** 2) @ w), mean_se_hc3=float(se @ w),
                           toward_drift=float(b @ WT[c][k]) if k in WT[c] else np.nan))
    pt = pd.DataFrame(pt); pt["beta_source"] = src
    pt.to_csv(out_dir / "panel_slope_point_estimates.csv", index=False)
    info = dict(beta_source=src, n_donors=n, n_cpgs=n_s, extras=extras, boundary_values=clip_counts,
                clipped_at_eps=clip_counts_eps, eps=eps, n_independent_young_monocytes=int(len(indep)),
                weight_info={f"{k[0]}|{k[1]}": v for k, v in winfo.items()}, seconds=time.time() - t0,
                lock_written=lock["written_utc"])
    (out_dir / "p03_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str))
    P.log_run(f"p03_compute_{src}", dict(seconds=round(time.time() - t0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
