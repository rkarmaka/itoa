"""Stage f05: per-CpG age effects, category statistics and the shared donor bootstrap.

Usage: f05_compute.py --cohort paired|monocyte [--beta normalized|raw] [--variant primary|adjusted|batch|quadratic|
       no_oldest|samesample] [--nboot N]

Per cell type, on outcome donors (fcommon / analysis_plan.md):
  per CpG: average slope per decade between ages 50 and 75 (= OLS age coefficient for linear designs), HC3 SE, fitted
           means at 50 and 75, LOO residuals, relative dispersion slope (slope of r^2 on age / mean r^2)
  per weight column (category, matched-treated subset, matched controls): mean signed slope, sum w b^2, sum w v, mean |b|,
           per-donor mean beta, entropy, BCE vs Loyfer (own and other lineage), residual power, excess BCE (KL) vs the
           held-out younger reference
  bootstrap (B donor resamples; reference donors resampled independently; models refitted; reference refitted by the
           exact KL decomposition): sums of b*, b*^2, |b*|, donor x 1-Mb block two-way sums, relative dispersion slopes,
           population entropy at 50/75, identity MI at 50/75 (paired), donor-metric slopes, KL slopes, Q7 projections.
Outputs: results/<tag>/cpg_effects.csv.gz, category_point.csv, donor_metrics.csv.gz, info.json; results/_cache/<tag>.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

from itoa.core.metrics import bce, entropy  # noqa: E402
from itoa.statistics import category_aging as ca  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402
from itoa.statistics import panel_contrast as pc  # noqa: E402

BA = F.BA
KEYS = {"normalized": {"Monocyte": "mono", "CD4": "cd4"}, "raw": {"Monocyte": "mono_raw", "CD4": "cd4_raw"}}
QOWN = {"Monocyte": ("q_Monocyte", "q_CD4_total"), "CD4": ("q_CD4_total", "q_Monocyte")}
CONTAM = {"Monocyte": F.BC.CONTAM_MONO, "CD4": F.BC.CONTAM_CD4}
Q7_IND = ["PC_PRC2_ESC_bound", "PC_H3K27me3_own", "PC_ReprPC_own", "BIV_ESC", "BIV_own", "CLK_union3"]


def load(key, participants, probes, chunk=20000) -> np.ndarray:
    """participants x probes float32 (storage); converted to float64 chunk-wise for computation."""
    c = BA.caches()[key]
    col = {s: i for i, s in enumerate(c["samples"].astype(str))}
    cols = np.array([col[str(p)] for p in participants])
    ri = BA.row_index(key); rows = np.array([ri[p] for p in probes])
    out = np.empty((len(cols), len(rows)), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]; o = np.argsort(r)
        blk = np.asarray(c["beta"][r[o]])[:, cols]
        tmp = np.empty_like(blk); tmp[o] = blk; out[:, s:s + chunk] = tmp.T
    if not np.isfinite(out).all():
        raise SystemExit(f"non-finite beta in {key}")
    return out


def design(df: pd.DataFrame, cell: str, variant: str, quad: bool):
    """Design matrix, the per-decade 50->75 contrast vector, prediction builder and whether a pseudo-inverse is needed."""
    x = (df.age.to_numpy(float) - F.REF_AGE) / F.DECADE
    cols = [np.ones(len(df)), x]
    names = ["intercept", "x"]
    if quad:
        cols.append(x ** 2); names.append("x2")
    cols.append(df.female.to_numpy(float)); names.append("female")
    pseudo = False
    if variant == "adjusted":
        for cname in CONTAM[cell]:
            pref = f"{'mono' if cell == 'Monocyte' else 'cd4'}_{cname}"
            cols.append(df[pref if pref in df else cname].to_numpy(float)); names.append(cname)
        rgs = df.racegendersite.astype(int).to_numpy().copy()
        fem = df.female.to_numpy(float)
        lv_counts = pd.Series(rgs).value_counts()
        lv_sex = pd.Series(fem).groupby(rgs).mean().round()
        for lv in [v for v in lv_counts.index if lv_counts[v] < 5]:   # pool rare levels with the largest same-sex level
            same = [v for v in lv_counts.index if lv_counts[v] >= 5 and lv_sex[v] == lv_sex[lv]]
            rgs[rgs == lv] = max(same, key=lambda v: lv_counts[v])
        for lv in sorted(set(rgs))[1:]:
            cols.append((rgs == lv).astype(float)); names.append(f"rgs{lv}")
        pseudo = True
    if variant == "batch_rows":
        rows = df[f"row_{cell}"].to_numpy()
        for lv in sorted(set(rows))[1:]:
            cols.append((rows == lv).astype(float)); names.append(f"row{lv}")
    X = np.column_stack(cols)
    c = np.zeros(X.shape[1]); c[1] = 1.0
    if quad:
        c[2] = (F.OLD_AGE - F.REF_AGE) / F.DECADE              # (f(75) - f(50)) / 2.5 = b1 + 2.5 b2
    return X, c, names, pseudo


def prediction_rows(X: np.ndarray, names: list, counts: np.ndarray | None, x_age: float) -> np.ndarray:
    """(B, k) or (1, k) design rows at a given age with non-age covariates at their (replicate-weighted) means."""
    W = np.ones((1, X.shape[0])) if counts is None else np.asarray(counts, dtype=np.float64)
    mean = (W @ X) / W.sum(axis=1, keepdims=True)
    rows = mean.copy()
    rows[:, 0] = 1.0; rows[:, 1] = x_age
    if "x2" in names:
        rows[:, names.index("x2")] = x_age ** 2
    return rows


def build_weights(S, cats, mc, cell, feats, n_kl_max, tow_spec="primary"):
    """Sparse (p x K) column weights for one cell type, column names, KL subset and toward-sign columns."""
    pos = {p: i for i, p in enumerate(S)}
    cols, names = [], []
    rng = np.random.default_rng(F.SUBSAMPLE_SEED)

    def add(name, idx, w=None):
        idx = np.asarray(idx, dtype=np.int64)
        w = np.ones(len(idx)) if w is None else np.asarray(w, dtype=np.float64)
        v = np.zeros(len(S)); np.add.at(v, idx, w)
        if v.sum() <= 0:
            return
        cols.append(sparse.csr_matrix(v / v.sum()).T); names.append(name)
    kl_cols = []
    for cat, lists in cats.items():
        ids = lists[cell]
        if not ids:
            continue
        idx = np.array([pos[p] for p in ids])
        add(f"cat::{cat}", idx)
        kl_idx = idx if len(idx) <= n_kl_max else np.sort(rng.choice(idx, n_kl_max, replace=False))
        add(f"klcat::{cat}", kl_idx); kl_cols.append(f"klcat::{cat}")
    add("cat::ALL", np.arange(len(S)))
    add("klcat::ALL", np.sort(rng.choice(len(S), n_kl_max, replace=False))); kl_cols.append("klcat::ALL")
    m = mc[mc.cell_type == cell]
    for (cat, spec), g in m.groupby(["category", "spec"], sort=False):
        k = g.groupby("treated").size()
        add(f"mt::{cat}::{spec}", [pos[t] for t in k.index])
        add(f"ctl::{cat}::{spec}", [pos[c] for c in g.control], 1.0 / k.reindex(g.treated).to_numpy())
        if spec in ("primary", "samesample"):
            kl_cols += [f"mt::{cat}::{spec}", f"ctl::{cat}::{spec}"]
    W = sparse.hstack(cols).tocsr()
    # toward-other-lineage signed weights for identity panels (secondary)
    qo, qt = feats[QOWN[cell][0]].to_numpy(float), feats[QOWN[cell][1]].to_numpy(float)
    sgn = np.sign(qt - qo)
    tcols, tnames = [], []
    for cat in ("ID_published", "ID_locked"):
        g = m[(m.category == cat) & (m.spec == tow_spec)]
        k = g.groupby("treated").size()
        ti = np.array([pos[t] for t in k.index], dtype=np.int64); v = np.zeros(len(S)); v[ti] = sgn[ti] / len(ti)
        tcols.append(sparse.csr_matrix(v).T); tnames.append(f"tow::{cat}")
        ci = np.array([pos[c] for c in g.control]); wt = 1.0 / k.reindex(g.treated).to_numpy() / len(k)
        v = np.zeros(len(S)); np.add.at(v, ci, wt * sgn[np.array([pos[t] for t in g.treated])])
        tcols.append(sparse.csr_matrix(v).T); tnames.append(f"towctl::{cat}")
    WT = sparse.hstack(tcols).tocsr()
    kl_sel = [names.index(c) for c in kl_cols if c in names]
    return W, names, kl_sel, WT, tnames


def joint_weights(S, cats, mc):
    """Two-lineage (MI) columns: categories identical in both cell types, and the union of their primary controls."""
    pos = {p: i for i, p in enumerate(S)}
    cols, names = [], []
    for cat, lists in cats.items():
        if lists["Monocyte"] != lists["CD4"] or not lists["Monocyte"]:
            continue
        v = np.zeros(len(S)); v[[pos[p] for p in lists["Monocyte"]]] = 1.0
        cols.append(sparse.csr_matrix(v / v.sum()).T); names.append(f"cat::{cat}")
        g = mc[(mc.category == cat) & (mc.spec == "primary")]
        if len(g):
            v = np.zeros(len(S))
            for cell, gg in g.groupby("cell_type"):
                k = gg.groupby("treated").size()
                np.add.at(v, [pos[c] for c in gg.control], 0.5 / k.reindex(gg.treated).to_numpy() / len(k))
            cols.append(sparse.csr_matrix(v / v.sum()).T); names.append(f"ctlj::{cat}")
    v = np.ones(len(S)); cols.append(sparse.csr_matrix(v / v.sum()).T); names.append("cat::ALL")
    return sparse.hstack(cols).tocsr(), names


def q7_rows(feats, bf, cats, cell, S):
    """Rows of (Z'Z)^-1 Z' for the lineage-information coefficient (and M3 indicator coefficients)."""
    pos = {p: i for i, p in enumerate(S)}
    li = feats.lineage_info_bits.to_numpy(float)
    ym = bf[f"{cell}_young_mean"].to_numpy(float)
    knots = np.quantile(ym, np.linspace(0.05, 0.95, F.Q7_SPLINE_KNOTS))
    base = [np.ones(len(S)), li]
    m2 = base + list(ca.natural_spline_basis(ym, knots).T) + [bf[f"{cell}_young_log_sd"].to_numpy(float),
                                                               feats.log2_density.to_numpy(float)]
    for col, ref in (("probe_class", "II"), ("cgi_class", "OpenSea")):
        for lv in sorted(set(feats[col]) - {ref}):
            m2.append((feats[col] == lv).to_numpy(float))
    m3 = list(m2); ind_names = []
    for cat in Q7_IND:
        v = np.zeros(len(S)); v[[pos[p] for p in cats[cat][cell]]] = 1.0; m3.append(v); ind_names.append(cat)
    st = feats[f"chmm15_{F.OWN_EPIGENOME[cell]}"].fillna("NA").astype(str).to_numpy()
    for lv in sorted(set(st) - {"15_Quies", "NA", "10_TssBiv", "11_BivFlnk", "13_ReprPC"}):   # those are indicators
        m3.append((st == lv).astype(float))
    out, labels = [], []
    for mname, cols in (("M1", base), ("M2", m2), ("M3", m3)):
        Z = np.column_stack(cols)
        P = np.linalg.solve(Z.T @ Z, Z.T)
        out.append(P[1] * 0.1); labels.append(f"{mname}:lineage_info_per_0.1bit")
        if mname == "M3":
            for j, nm in enumerate(ind_names):
                out.append(P[len(m2) + j]); labels.append(f"M3:{nm}")
    return np.vstack(out), labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["paired", "monocyte"], required=True)
    ap.add_argument("--beta", choices=["normalized", "raw"], default="normalized")
    ap.add_argument("--variant", default="primary",
                    choices=["primary", "adjusted", "batch_rows", "batch_chip", "quadratic", "no_oldest", "samesample"])
    ap.add_argument("--nboot", type=int, default=F.N_BOOT)
    a = ap.parse_args()
    if a.cohort == "monocyte" and (a.beta == "raw" or a.variant in ("samesample", "batch_rows")):
        raise SystemExit("variant not available for the monocyte cohort")
    if a.cohort == "paired" and a.variant == "batch_chip":
        raise SystemExit("chip fixed effects not estimable in the paired cohort (use batch_rows)")
    lock = F.verify_lock()
    t0 = time.time()
    tag = f"{a.cohort}_{a.beta}_{a.variant}"
    out_dir = F.RES / tag; out_dir.mkdir(parents=True, exist_ok=True); F.CACHE.mkdir(parents=True, exist_ok=True)
    quad = a.variant == "quadratic"
    cells = ["Monocyte", "CD4"] if a.cohort == "paired" else ["Monocyte"]

    feats = pd.read_csv(F.REF / "cpg_features.csv.gz", low_memory=False)
    bf = pd.read_csv(F.REF / "baseline_features.csv.gz")
    S = feats.probe_id.to_numpy(); p = len(S)
    cats = json.loads((F.REF / "categories.json").read_text())
    mc = pd.read_csv(F.REF / "matched_controls.csv.gz")
    keep_specs = {"samesample"} if a.variant == "samesample" else {"primary", "minimal", "context", "tight"}
    mc = mc[mc.spec.isin(keep_specs)]
    co = pd.read_csv(F.ROOT / "metadata/cohorts_with_ids.csv", dtype={"participant": str})

    # ---------------------------------------------------------------- donors
    if a.cohort == "paired":
        base = BA.matched().set_index("participant")
        sel = co[co.cohort == "paired"]
    else:
        base = BA.monocytes().set_index("participant")
        sel = co[co.cohort == "monocyte"]
    out_ids = sel[sel.role == "outcome"].participant if a.variant != "samesample" else sel.participant
    if a.variant == "no_oldest":
        out_ids = sel[(sel.role == "outcome") & (sel.age < F.OLDEST_EXCLUSION_AGE)].participant
    D = base.loc[out_ids.to_numpy()].reset_index()
    if a.variant == "batch_rows":
        meta = BA.metadata()
        for cell in cells:
            w = meta[meta.cell_type == cell].set_index("participant").well
            D[f"row_{cell}"] = w.reindex(D.participant).str[:3].to_numpy()
    n = len(D)
    age = D.age.to_numpy(float)
    young_out = (age >= F.YOUNG_BAND[0]) & (age <= F.YOUNG_BAND[1])
    r_pair = co[(co.cohort == "paired") & (co.role == "reference")].participant.to_numpy()
    r_mono = co[(co.cohort == "monocyte") & (co.role == "reference")].participant.to_numpy()
    r_mono_other = np.array([x for x in r_mono if x not in set(r_pair)])
    if a.beta == "raw":
        ref_ids = {"Monocyte": r_pair, "CD4": r_pair}
    else:
        ref_ids = {"Monocyte": np.r_[r_pair, r_mono_other], "CD4": r_pair}
    print(f"[{tag}] outcome n={n}, reference n={ {c: len(ref_ids[c]) for c in cells} }", flush=True)

    # ---------------------------------------------------------------- data
    Y = {c: load(KEYS[a.beta][c], D.participant, S) for c in cells}
    Yref = {c: load(KEYS[a.beta][c], ref_ids[c], S) for c in cells} if a.variant != "samesample" else {}
    if a.variant == "primary" and a.cohort == "paired" and a.beta == "normalized":
        Yref_indep = load("mono", r_mono_other, S)              # independent unmatched younger monocytes (descriptive)
    eps = F.KL_EPS
    if a.variant == "batch_chip":                              # Frisch-Waugh: within-chip demeaning (outcome donors)
        chip = BA.metadata().set_index("participant")
        chip = chip[chip.cell_type == "Monocyte"].chip.reindex(D.participant).to_numpy()
        for c in cells:
            Yc = Y[c].astype(np.float64)
            g = pd.DataFrame(Yc).groupby(chip).transform("mean").to_numpy()
            Y[c] = (Yc - g + Yc.mean(axis=0, keepdims=True)).astype(np.float32)   # keep the overall level
        for col in ("age", "female"):
            v = D[col].to_numpy(float)
            D[col] = v - pd.Series(v).groupby(chip).transform("mean").to_numpy() + v.mean()
        age = D.age.to_numpy(float)

    # ---------------------------------------------------------------- weights
    Wc, names, kl_sel, WTc, tnames = {}, {}, {}, {}, {}
    for c in cells:
        Wc[c], names[c], kl_sel[c], WTc[c], tnames[c] = build_weights(
            S, cats, mc, c, feats, F.LARGE_CATEGORY_SUBSAMPLE, "samesample" if a.variant == "samesample" else "primary")
    if a.cohort == "paired":
        Wj, jnames = joint_weights(S, cats, mc)
    P7 = {c: q7_rows(feats, bf, cats, c, S) for c in cells}
    block = feats.block_1mb.to_numpy()
    n_blocks = int(block.max()) + 1

    # ---------------------------------------------------------------- designs and resampling
    X, cvec, dnames, pseudo = {}, {}, {}, {}
    for c in cells:
        X[c], cvec[c], dnames[c], pseudo[c] = design(D, c, a.variant, quad)
    B = a.nboot
    counts = pc.bootstrap_counts(n, B, F.BOOT_SEED)
    Ginv = {c: pc.replicate_inverse(X[c], counts, pseudo[c]) for c in cells}
    rng_ref = np.random.default_rng(F.REF_BOOT_SEED)
    if a.variant != "samesample":
        cp = np.vstack([np.bincount(rng_ref.integers(0, len(r_pair), len(r_pair)), minlength=len(r_pair)) for _ in range(B)])
        if a.beta == "raw":
            cref = {"Monocyte": cp, "CD4": cp}
        else:
            co_ = np.vstack([np.bincount(rng_ref.integers(0, len(r_mono_other), len(r_mono_other)),
                                         minlength=len(r_mono_other)) for _ in range(B)])
            cref = {"Monocyte": np.hstack([cp, co_]), "CD4": cp}
    bcounts = ca.block_count_matrix(n_blocks, B, F.BLOCK_BOOT_SEED).astype(np.float64)
    x50 = 0.0; x75 = (F.OLD_AGE - F.REF_AGE) / F.DECADE
    rows_pt = {c: (prediction_rows(X[c], dnames[c], None, x50), prediction_rows(X[c], dnames[c], None, x75)) for c in cells}
    rows_bt = {c: (prediction_rows(X[c], dnames[c], counts, x50), prediction_rows(X[c], dnames[c], counts, x75)) for c in cells}
    # contrast vector applied to replicate coefficients: slope50_75 = c . coef

    # ---------------------------------------------------------------- accumulators
    def z(c, k, shape=None):
        return np.zeros((B, len(names[c])) if shape is None else shape)
    acc = {c: dict(sb=z(c, 0), sb2=z(c, 0), sab=z(c, 0), den2=z(c, 0), tb=z(c, 0), tb2=z(c, 0), pb=z(c, 0), pb2=z(c, 0),
                   pv=z(c, 0), g=z(c, 0), h50=z(c, 0), h75=z(c, 0), Hm=np.zeros((B, len(kl_sel[c]))),
                   tow=np.zeros((B, len(tnames[c]))), q7b=np.zeros((B, P7[c][0].shape[0])),
                   q7g=np.zeros((B, P7[c][0].shape[0])), pp=np.zeros((B // 2, len(names[c]))),
                   pp2=np.zeros((B // 2, len(names[c]))), q7pp=np.zeros((B // 2, P7[c][0].shape[0]))) for c in cells}
    if a.cohort == "paired":
        mi = np.zeros((B, 2, len(jnames))); mi_pt = np.zeros((2, len(jnames)))
    pt_cols = {c: {} for c in cells}
    per_cpg = {c: dict(b=np.empty(p), se=np.empty(p), p50=np.empty(p), p75=np.empty(p), gamma=np.empty(p), rbar=np.empty(p),
                       bvar_boot=np.empty(p)) for c in cells}
    dm = {c: {k: np.zeros((n, len(names[c]))) for k in ("mean_beta", "entropy", "bce_own", "bce_other", "N")} for c in cells}
    hpop_pt = {c: np.zeros((2, len(names[c]))) for c in cells}
    klA = {c: np.zeros((len(kl_sel[c]), Yref[c].shape[0] if Yref else 0, n)) for c in cells}
    klG = {c: np.zeros((n, len(kl_sel[c]))) for c in cells}
    klHpt = {c: np.zeros(len(kl_sel[c])) for c in cells}
    kl_ss = {c: np.zeros((n, len(kl_sel[c]))) for c in cells}          # same-sample (LOO band) KL point (samesample only)
    kl_ind = np.zeros((n, len(kl_sel["Monocyte"])))
    Wkl = {c: Wc[c][:, kl_sel[c]].tocsr() for c in cells}
    qown = {c: feats[QOWN[c][0]].to_numpy(float) for c in cells}
    qoth = {c: feats[QOWN[c][1]].to_numpy(float) for c in cells}
    Xr = X  # dispersion regression design (same covariates)

    def dense_mul(M, Wsp):
        """(B x J) dense @ (J x K) sparse -> (B x K) float64."""
        return np.asarray((Wsp.T @ M.T).T)

    n_chunks = -(-p // F.CHUNK)
    for ci, s in enumerate(range(0, p, F.CHUNK)):
        J = slice(s, min(s + F.CHUNK, p))
        fit = {}
        for c in cells:
            Yj = Y[c][:, J].astype(np.float64)
            Wj_ = Wc[c][J]; WT_ = WTc[c][J]; Wk_ = Wkl[c][J]
            # point estimates
            b, se = ca.hc3_contrast(X[c], Yj, cvec[c])
            coef = np.linalg.pinv(X[c].T @ X[c]) @ (X[c].T @ Yj)
            p50 = np.clip(rows_pt[c][0] @ coef, 0, 1)[0]; p75 = np.clip(rows_pt[c][1] @ coef, 0, 1)[0]
            R = ii.loo_residuals(X[c], Yj) if not pseudo[c] else (Yj - X[c] @ coef) / (1 - np.einsum(
                "ij,jk,ik->i", X[c], np.linalg.pinv(X[c].T @ X[c]), X[c]))[:, None]
            R2 = R ** 2
            rbar = R2.mean(axis=0)
            gcoef = np.linalg.pinv(Xr[c].T @ Xr[c]) @ (Xr[c].T @ R2)
            gamma = gcoef[1] / rbar
            pc_ = per_cpg[c]
            pc_["b"][J], pc_["se"][J], pc_["p50"][J], pc_["p75"][J], pc_["gamma"][J], pc_["rbar"][J] = b, se, p50, p75, gamma, rbar
            hpop_pt[c][0] += Wj_.T @ entropy(p50); hpop_pt[c][1] += Wj_.T @ entropy(p75)
            Yl = np.clip(Yj, eps, 1 - eps)
            dmc = dm[c]
            dmc["mean_beta"] += dense_mul(Yj, Wj_)
            dmc["entropy"] += dense_mul(entropy(Yl), Wj_)
            dmc["bce_own"] += dense_mul(bce(np.broadcast_to(qown[c][J], Yl.shape), Yl), Wj_)
            dmc["bce_other"] += dense_mul(bce(np.broadcast_to(qoth[c][J], Yl.shape), Yl), Wj_)
            dmc["N"] += dense_mul(R2, Wj_)
            # KL terms
            L = np.log2(Yl) - np.log2(1 - Yl); G = np.log2(1 - Yl)
            klG[c] += dense_mul(G, Wk_)
            Wk_csc = Wk_.tocsc()
            if Yref:
                Rj = np.clip(Yref[c][:, J].astype(np.float64), eps, 1 - eps)
                m = Rj.mean(axis=0)
                klHpt[c] += Wk_.T @ entropy(m)
                for k in range(Wk_csc.shape[1]):
                    lo, hi = Wk_csc.indptr[k], Wk_csc.indptr[k + 1]
                    if hi > lo:
                        nz = Wk_csc.indices[lo:hi]; wv = Wk_csc.data[lo:hi]
                        klA[c][k] += (Rj[:, nz] * wv) @ L[:, nz].T
                mstar = (cref[c] @ Rj) / cref[c].sum(axis=1, keepdims=True)
                acc[c]["Hm"] += dense_mul(entropy(np.clip(mstar, eps, 1 - eps)), Wk_)
                if c == "Monocyte" and a.variant == "primary" and a.cohort == "paired" and a.beta == "normalized":
                    mi_ = np.clip(Yref_indep[:, J].astype(np.float64).mean(axis=0), eps, 1 - eps)
                    kl_ind[:] += dense_mul(bce(np.broadcast_to(mi_, Yl.shape), Yl) - entropy(mi_)[None, :], Wk_)
            else:                                                   # same-sample LOO reference (45-54 outcome donors)
                sy = Yj[young_out].sum(axis=0); ny = young_out.sum()
                mref = np.where(young_out[:, None], (sy[None, :] - Yj) / (ny - 1), (sy / ny)[None, :])
                mref = np.clip(mref, eps, 1 - eps)
                kl_ss[c] += dense_mul(bce(mref, Yl) - entropy(mref), Wk_)
            # bootstrap
            cf = pc.replicate_coefficients(X[c], Yj, counts, Ginv[c], pseudo[c])
            bs = np.einsum("k,bkj->bj", cvec[c], cf)
            pc_["bvar_boot"][J] = bs.var(axis=0, ddof=1)
            A_ = acc[c]
            A_["sb"] += dense_mul(bs, Wj_); A_["sb2"] += dense_mul(bs ** 2, Wj_); A_["sab"] += dense_mul(np.abs(bs), Wj_)
            A_["tow"] += dense_mul(bs, WT_)
            Gb = bcounts[:, block[J]]
            A_["den2"] += dense_mul(Gb, Wj_); A_["tb"] += dense_mul(Gb * bs, Wj_); A_["tb2"] += dense_mul(Gb * bs ** 2, Wj_)
            A_["pb"] += dense_mul(Gb * b, Wj_); A_["pb2"] += dense_mul(Gb * b ** 2, Wj_); A_["pv"] += dense_mul(Gb * se ** 2, Wj_)
            A_["q7b"] += (bs ** 2) @ P7[c][0][:, J].T
            # products of two independent replicate deviations: Var(sum w d d') estimates the noise-product variance
            # by which the bootstrap variance of sum w b*^2 exceeds the sampling variance of sum w (b^2 - v) (x 4)
            dd = (bs[0:2 * (B // 2):2] - b) * (bs[1:2 * (B // 2):2] - b)
            A_["pp"] += dense_mul(dd, Wj_); A_["pp2"] += dense_mul(Gb[0:2 * (B // 2):2] * dd, Wj_)
            A_["q7pp"] += dd @ P7[c][0][:, J].T
            del dd
            cfr = pc.replicate_coefficients(Xr[c], R2, counts, Ginv[c], pseudo[c])
            gs = cfr[:, 1, :] / rbar[None, :]
            A_["g"] += dense_mul(gs, Wj_); A_["q7g"] += gs @ P7[c][0][:, J].T
            f50 = np.clip(np.einsum("bk,bkj->bj", rows_bt[c][0], cf), 0, 1)
            f75 = np.clip(np.einsum("bk,bkj->bj", rows_bt[c][1], cf), 0, 1)
            A_["h50"] += dense_mul(entropy(f50), Wj_); A_["h75"] += dense_mul(entropy(f75), Wj_)
            fit[c] = (f50, f75, p50, p75)
            del cf, cfr, Yj, R, R2, L, G
        if a.cohort == "paired":
            Wjj = Wj[J]
            for ai in range(2):
                mi[:, ai, :] += dense_mul(ii.identity_mi(fit["Monocyte"][ai], fit["CD4"][ai]), Wjj)
                mi_pt[ai] += Wjj.T @ ii.identity_mi(fit["Monocyte"][2 + ai], fit["CD4"][2 + ai])
        if ci % 10 == 0:
            print(f"  chunk {ci + 1}/{n_chunks}  {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- per-CpG table
    rows = []
    from itoa.statistics.category_aging import bh
    from scipy import stats as st
    for c in cells:
        q = per_cpg[c]
        pval = 2 * st.norm.sf(np.abs(q["b"] / q["se"]))
        rows.append(pd.DataFrame(dict(probe_id=S, cell_type=c, slope_per_decade=q["b"], se_hc3=q["se"],
                                      se_boot=np.sqrt(q["bvar_boot"]), p=pval, q_bh=bh(pval), fitted_50=q["p50"],
                                      fitted_75=q["p75"], rel_dispersion_slope=q["gamma"], mean_loo_r2=q["rbar"])))
    cpg = pd.concat(rows, ignore_index=True)
    cpg.to_csv(out_dir / "cpg_effects.csv.gz", index=False, float_format="%.6g")

    # ---------------------------------------------------------------- category point estimates
    prow = []
    for c in cells:
        q = per_cpg[c]; W = Wc[c]
        sig = cpg[cpg.cell_type == c].q_bh.to_numpy() < F.FDR_CPG
        b = q["b"]
        for j, nm in enumerate(names[c]):
            w = W[:, j].toarray().ravel(); nzz = w > 0
            prow.append(dict(cell_type=c, column=nm, n_cpg=int(nzz.sum()), mean_slope=float(w @ b),
                             mean_sq_slope=float(w @ b ** 2), mean_v=float(w @ q["se"] ** 2),
                             S2=float(w @ (b ** 2 - q["se"] ** 2)), mean_abs_slope=float(w @ np.abs(b)),
                             mean_se=float(w @ q["se"]), frac_hyper_fdr=float(w @ (sig & (b > 0))),
                             frac_hypo_fdr=float(w @ (sig & (b < 0))), frac_positive=float(w @ (b > 0)),
                             mean_rel_dispersion_slope=float(w @ q["gamma"]), hpop50=hpop_pt[c][0, j], hpop75=hpop_pt[c][1, j],
                             mean_fitted_50=float(w @ q["p50"]), mean_fitted_75=float(w @ q["p75"])))
    pt = pd.DataFrame(prow)

    # ---------------------------------------------------------------- donor-level metrics and slopes
    series_vals, series_keys = [], []
    dfrows = []
    for c in cells:
        Nn = dm[c]["N"]
        LN = 10 * np.log10(Nn / Nn[young_out].mean(axis=0, keepdims=True))
        mets = dict(mean_beta=dm[c]["mean_beta"], entropy=dm[c]["entropy"], bce_loyfer_own=dm[c]["bce_own"],
                    bce_loyfer_other=dm[c]["bce_other"], lineage_margin=dm[c]["bce_other"] - dm[c]["bce_own"], L_N_dB=LN)
        if a.variant == "samesample":
            mets["kl_young_samesample"] = None
        for mname, M in mets.items():
            if M is None:
                continue
            series_vals.append(M); series_keys += [(c, mname, nm) for nm in names[c]]
        if a.variant == "samesample":
            series_vals.append(kl_ss[c]); series_keys += [(c, "kl_young", names[c][k]) for k in kl_sel[c]]
        if c == "Monocyte" and a.variant == "primary" and a.cohort == "paired" and a.beta == "normalized":
            series_vals.append(kl_ind); series_keys += [(c, "kl_young_independent", names[c][k]) for k in kl_sel[c]]
    Dmat = np.column_stack(series_vals)
    keys = pd.DataFrame(series_keys, columns=["cell_type", "metric", "column"])
    slope_bt, slope_pt = {}, {}
    for c in cells:
        sel_ = (keys.cell_type == c).to_numpy()
        cfd = pc.replicate_coefficients(X[c], Dmat[:, sel_], counts, Ginv[c], pseudo[c])
        slope_bt[c] = np.einsum("k,bkj->bj", cvec[c], cfd)
        coefp = np.linalg.pinv(X[c].T @ X[c]) @ (X[c].T @ Dmat[:, sel_])
        slope_pt[c] = cvec[c] @ coefp
        lev = (prediction_rows(X[c], dnames[c], None, x50) @ coefp)[0]
        keys.loc[sel_, "slope_per_decade"] = slope_pt[c]; keys.loc[sel_, "value_at_50"] = lev
        keys.loc[sel_, "hc3_se"] = ca.hc3_contrast(X[c], Dmat[:, sel_], cvec[c])[1]
    # KL with replicate references (primary design)
    kl_keys, kl_bt, kl_pt, kl_vals = [], [], [], []
    if a.variant != "samesample":
        for c in cells:
            nref = Yref[c].shape[0]
            for kk, j in enumerate(kl_sel[c]):
                A_k = klA[c][kk]
                kl_point = -klHpt[c][kk] - A_k.mean(axis=0) - klG[c][:, kk]
                klb = ca.kl_from_terms(acc[c]["Hm"][:, kk], A_k, klG[c][:, kk], cref[c])
                XtWy = np.einsum("bn,nk,bn->bk", counts.astype(np.float64), X[c], klb)
                sl_b = np.einsum("bkl,bl->bk", Ginv[c], XtWy) @ cvec[c]
                coefp = np.linalg.pinv(X[c].T @ X[c]) @ (X[c].T @ kl_point)
                lev = float((prediction_rows(X[c], dnames[c], None, x50) @ coefp)[0])
                kl_keys.append(dict(cell_type=c, metric="kl_young", column=names[c][j], slope_per_decade=float(cvec[c] @ coefp),
                                    value_at_50=lev, hc3_se=float(ca.hc3_contrast(X[c], kl_point[:, None], cvec[c])[1][0]),
                                    n_reference=nref))
                kl_bt.append(sl_b); kl_vals.append(kl_point)
    kl_keys = pd.DataFrame(kl_keys)
    # donor metric file (point; primary columns only, to keep size manageable)
    keep = keys.column.str.match(r"^(cat::|mt::.*::primary|ctl::.*::primary|mt::.*::samesample|ctl::.*::samesample)")
    long = []
    for i in np.flatnonzero(keep.to_numpy()):
        long.append(pd.DataFrame(dict(donor_code=D.donor_code, age=age, female=D.female, cell_type=keys.cell_type[i],
                                      metric=keys.metric[i], column=keys.column[i], value=Dmat[:, i])))
    for i, r in kl_keys.iterrows():
        long.append(pd.DataFrame(dict(donor_code=D.donor_code, age=age, female=D.female, cell_type=r.cell_type,
                                      metric="kl_young", column=r.column, value=kl_vals[i])))
    pd.concat(long, ignore_index=True).to_csv(out_dir / "donor_metrics.csv.gz", index=False, float_format="%.7g")
    allkeys = pd.concat([keys, kl_keys], ignore_index=True)
    allkeys.to_csv(out_dir / "donor_metric_slopes_point.csv", index=False)
    pt.to_csv(out_dir / "category_point.csv", index=False)

    # ---------------------------------------------------------------- save replicates
    save = dict(names_json=json.dumps(names), tnames_json=json.dumps(tnames), q7_labels_json=json.dumps({c: P7[c][1] for c in cells}))
    for c in cells:
        q = per_cpg[c]
        for k_, v in acc[c].items():
            save[f"{c}|{k_}"] = v
        save[f"{c}|pt_tow"] = np.asarray(WTc[c].T @ q["b"]).ravel()
        save[f"{c}|q7b_pt"] = P7[c][0] @ (q["b"] ** 2 - q["se"] ** 2)
        save[f"{c}|q7b_dev_center"] = P7[c][0] @ (q["b"] ** 2 + q["se"] ** 2)       # E*[b*^2] ~ b^2 + v
        save[f"{c}|q7g_pt"] = P7[c][0] @ q["gamma"]
        sel_ = (keys.cell_type == c).to_numpy()
        save[f"{c}|metric_slopes"] = slope_bt[c].astype(np.float32)
    save["metric_keys_json"] = keys[["cell_type", "metric", "column"]].to_json(orient="values")
    if len(kl_keys):
        save["kl_slopes"] = np.column_stack(kl_bt).astype(np.float64)
        save["kl_keys_json"] = kl_keys[["cell_type", "metric", "column"]].to_json(orient="values")
    if a.cohort == "paired":
        save["mi"] = mi; save["mi_pt"] = mi_pt; save["jnames_json"] = json.dumps(jnames)
    np.savez_compressed(F.CACHE / f"{tag}.npz", **save)
    info = dict(tag=tag, n_outcome=n, n_reference={c: (len(ref_ids[c]) if Yref else 0) for c in cells}, n_boot=B,
                n_cpg=p, n_blocks=n_blocks, design={c: dnames[c] for c in cells}, pseudo_inverse=pseudo,
                seconds=round(time.time() - t0), lock_written=lock["written_utc"],
                boundary_values={c: int(((Y[c] <= 0) | (Y[c] >= 1)).sum()) for c in cells}, eps=eps,
                n_young_outcome=int(young_out.sum()))
    (out_dir / "info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str))
    F.log_run(f"f05_compute_{tag}", dict(seconds=info["seconds"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
