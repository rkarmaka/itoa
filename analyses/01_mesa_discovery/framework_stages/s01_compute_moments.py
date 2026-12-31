#!/usr/bin/env python3
"""Stage 1-2 compute (one pass over the MESA monocyte beta cache; I/O and orchestration only).

For every CpG of the locked 360,284-CpG universe and every outcome age band t, with q_j the mean of the 197 held-out
45-54 reference donors (R_mono), compute from weighted moments (itoa.statistics.framework):
    D, B, N (exact D = B + N, population divisor), B_c, s^2, H(mu), E H(p), I(M;S), I_approx,
    E KL(p_s||q), KL(mu||q), E KL(q||p_s), KL(q||mu)
for the point estimate (row 0) and B = 500 replicates (outcome donors resampled within band, reference donors
resampled independently). Category means (16 primary categories: all members, matched treated, matched controls
weighted 1/k; universe; 20 q bins) are accumulated per replicate with and without 1 Mb genomic-block weights.

Also writes: per-CpG point table; direct-vs-moment verification; KL regularization sensitivity (point estimates);
donor-level mean beta per (q bin / category x q stratum / probe type x q bin) group for Stage 3; a stratified CpG
subset of donor betas for the Stage 3 model comparison.

    .venv/bin/python -I analyses/itoa_framework_final/s01_compute_moments.py [--n-boot 500] [--limit-chunks K]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse

import common as C
from itoa.core.metrics import entropy
from itoa.statistics import framework as fw
from itoa.statistics.category_aging import block_count_matrix

METRICS = ["D", "B", "N", "Bc", "s2", "H_mu", "H_within", "I_exact", "I_approx",
           "KL_obs_ref", "KL_mu_ref", "KL_ref_obs", "KL_ref_mu", "G_ref"]


def design():
    feats = pd.read_csv(C.A2 / "reference/cpg_features.csv.gz",
                        usecols=["probe_id", "chrom", "pos_hg38", "probe_class", "cgi_class", "block_1mb"])
    base = pd.read_csv(C.A2 / "reference/baseline_features.csv.gz",
                       usecols=["probe_id", "Monocyte_young_mean", "Monocyte_young_log_sd", "Monocyte_young_n"])
    feats = feats.merge(base, on="probe_id", how="left", validate="1:1")
    cats = json.loads((C.A2 / "reference/categories.json").read_text())
    mc = pd.read_csv(C.A2 / "reference/matched_controls.csv.gz")
    mc = mc[(mc.cell_type == C.CELL) & (mc.spec == "primary")]
    coh = pd.read_csv(C.A2 / "metadata/cohorts_with_ids.csv", dtype={"participant": str})
    coh = coh[coh.cohort == "monocyte"].reset_index(drop=True)
    return feats, cats, mc, coh


def build_columns(feats, cats, mc, primary):
    """Sparse CpG x column weight matrix (universe, categories, matched sets, q bins) and its column names."""
    idx = {p: i for i, p in enumerate(feats.probe_id)}
    n = len(feats)
    rows, cols, vals, names = [], [], [], []

    def add(name, members, weights=None):
        j = len(names); names.append(name)
        r = np.array([idx[m] for m in members], dtype=np.int64)
        w = np.ones(len(r)) if weights is None else np.asarray(weights, dtype=np.float64)
        rows.append(r); cols.append(np.full(len(r), j)); vals.append(w)

    add("ALL|all", feats.probe_id)
    for cat in primary:
        add(f"{cat}|all", cats[cat][C.CELL])
        m = mc[mc.category == cat]
        k = m.groupby("treated").control.transform("size")
        add(f"{cat}|treated", m.treated.unique())
        add(f"{cat}|control", m.control.to_numpy(), 1.0 / k.to_numpy())
    q = feats.Monocyte_young_mean.to_numpy()
    qb = np.clip(np.digitize(q, C.Q_BIN_EDGES[1:-1]), 0, len(C.Q_BIN_EDGES) - 2)
    for b in range(len(C.Q_BIN_EDGES) - 1):
        add(f"qbin{b:02d}|all", feats.probe_id[qb == b])
    S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, len(names)))
    S.sum_duplicates()
    return S, names, qb


def build_groups(feats, cats, mc, primary, qb):
    """Sparse CpG x group weights for donor-level group means (Stage 3)."""
    idx = {p: i for i, p in enumerate(feats.probe_id)}
    q = feats.Monocyte_young_mean.to_numpy()
    strat = np.select([q < 0.2, q < 0.8], [0, 1], 2)
    ptype = np.where(feats.probe_class.astype(str).str.startswith("I_"), "I", "II")
    rows, cols, vals, names = [], [], [], []

    def add(name, r, w=None):
        if len(r) == 0:
            return
        j = len(names); names.append(name)
        rows.append(np.asarray(r, dtype=np.int64)); cols.append(np.full(len(r), j))
        vals.append(np.ones(len(r)) if w is None else np.asarray(w, dtype=np.float64))

    for b in range(len(C.Q_BIN_EDGES) - 1):
        add(f"qbin{b:02d}|ALL", np.flatnonzero(qb == b))
        for t in ("I", "II"):
            add(f"qbin{b:02d}|type{t}", np.flatnonzero((qb == b) & (ptype == t)))
    labels = [s[2] for s in C.Q_STRATA]
    for cat in primary:
        m = mc[mc.category == cat]
        tr = np.array([idx[p] for p in m.treated.unique()])
        co = np.array([idx[p] for p in m.control]); k = m.groupby("treated").control.transform("size").to_numpy()
        al = np.array([idx[p] for p in cats[cat][C.CELL]])
        for s, lab in enumerate(labels):
            add(f"{cat}|all|{lab}", al[strat[al] == s])
            add(f"{cat}|treated|{lab}", tr[strat[tr] == s])
            add(f"{cat}|control|{lab}", co[strat[co] == s], (1.0 / k)[strat[co] == s])
    G = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(feats), len(names)))
    G.sum_duplicates()
    return G, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    ap.add_argument("--limit-chunks", type=int, default=0, help="validation run on the first K chunks only")
    ap.add_argument("--tag", default="primary")
    a = ap.parse_args()
    t0 = time.time()
    for d in (C.TAB, C.FIG, C.LOG, C.CACHE):
        d.mkdir(parents=True, exist_ok=True)

    feats, cats, mc, coh = design()
    primary = C.primary_categories()
    S, cnames, qb = build_columns(feats, cats, mc, primary)
    G, gnames = build_groups(feats, cats, mc, primary, qb)

    # cache rows / columns
    probe_ids = np.load(C.BETA_CACHE / "probe_ids.npy").astype(str)
    samples = np.load(C.BETA_CACHE / "samples.npy").astype(str)
    beta = np.load(C.BETA_CACHE / "beta.npy", mmap_mode="r")
    rmap = {p: i for i, p in enumerate(probe_ids)}
    crow = np.array([rmap[p] for p in feats.probe_id])
    order = np.argsort(crow)                        # process CpGs in cache order (sequential reads)
    smap = {s: i for i, s in enumerate(samples)}
    out_df = coh[coh.role == "outcome"].reset_index(drop=True)
    ref_df = coh[coh.role == "reference"].reset_index(drop=True)
    donors = pd.concat([out_df, ref_df], ignore_index=True)
    dcol = np.array([smap[str(p)] for p in donors.participant])
    n_out, n_ref = len(out_df), len(ref_df)
    band_idx = {b: np.flatnonzero(out_df.age_band.to_numpy() == b) for b in C.BANDS}
    ref_idx = np.arange(n_out, n_out + n_ref)

    # bootstrap multiplicities (row 0 = point estimate)
    cnt_out = fw.stratified_bootstrap_counts(out_df.age_band.to_numpy(), a.n_boot, C.SEED_OUTCOME)
    cnt_ref = fw.stratified_bootstrap_counts(np.zeros(n_ref), a.n_boot, C.SEED_REF)
    W = {b: cnt_out[:, ix].astype(np.float64) / len(ix) for b, ix in band_idx.items()}
    Wr = cnt_ref.astype(np.float64) / n_ref
    blocks = feats.block_1mb.to_numpy()
    _, bdense = np.unique(blocks, return_inverse=True)
    n_blocks = bdense.max() + 1
    Cblk = np.vstack([np.ones((1, n_blocks), dtype=np.int32), block_count_matrix(n_blocks, a.n_boot, C.SEED_BLOCK)])

    R = a.n_boot + 1
    ncol = len(cnames)
    acc = {m: {b: np.zeros((R, ncol)) for b in C.BANDS} for m in METRICS}
    accB = {m: {b: np.zeros((R, ncol)) for b in C.BANDS} for m in METRICS}
    acc_hq = np.zeros((R, ncol)); acc_hqB = np.zeros((R, ncol)); denB = np.zeros((R, ncol))
    den0 = np.asarray(S.sum(axis=0)).ravel()
    gsum = np.zeros((len(donors), len(gnames)))
    point = {f"{m}|{b}": np.full(len(feats), np.nan) for m in METRICS + ["mu"] for b in C.BANDS}
    point["q"] = np.full(len(feats), np.nan); point["q_sd"] = np.full(len(feats), np.nan)
    verify = []
    reg_rows = {}
    bmin, bmax = 1.0, 0.0

    # Stage 3 stratified subset (seeded, by q bin)
    rng = np.random.default_rng(C.SUBSET_SEED)
    sub = []
    for b in range(len(C.Q_BIN_EDGES) - 1):
        ix = np.flatnonzero(qb == b)
        sub.append(rng.choice(ix, size=min(C.SUBSET_PER_QBIN, ix.size), replace=False) if ix.size else ix)
    sub = np.sort(np.concatenate(sub))
    sub_pos = {j: k for k, j in enumerate(sub)}
    sub_beta = np.full((len(donors), len(sub)), np.nan, dtype=np.float32)

    chunks = [order[i:i + C.CHUNK] for i in range(0, len(order), C.CHUNK)]
    if a.limit_chunks:
        chunks = chunks[: a.limit_chunks]
    for ci, ch in enumerate(chunks):
        X = np.asarray(beta[crow[ch]], dtype=np.float64)[:, dcol]           # (chunk, donors)
        P = np.ascontiguousarray(X.T)                                        # (donors, chunk)
        if not np.isfinite(P).all() or P.min() <= 0 or P.max() >= 1:
            raise ValueError("non-finite or boundary beta in chunk %d" % ci)
        bmin, bmax = min(bmin, P.min()), max(bmax, P.max())
        H = entropy(P); L1 = np.log2(P); L0 = np.log2(1 - P)
        Sc = S[ch]; ScT = Sc.T.tocsr()
        Cb = Cblk[:, bdense[ch]].astype(np.float64)                          # (R, chunk)
        denB += (ScT @ Cb.T).T
        Pr = P[ref_idx]
        q = Wr @ Pr; q2 = Wr @ (Pr * Pr)
        point["q"][ch] = q[0]; point["q_sd"][ch] = np.sqrt(np.maximum(q2[0] - q[0] ** 2, 0) * n_ref / (n_ref - 1))
        hq = entropy(np.clip(q, 0, 1))
        acc_hq += (ScT @ hq.T).T; acc_hqB += (ScT @ (hq * Cb).T).T
        gsum += np.asarray((G[ch].T @ P.T).T)
        hit = [j for j in ch if j in sub_pos]
        if hit:
            loc = {j: k for k, j in enumerate(ch)}
            sub_beta[:, [sub_pos[j] for j in hit]] = P[:, [loc[j] for j in hit]].astype(np.float32)
        for b in C.BANDS:
            ix = band_idx[b]; Pt = P[ix]; Wt = W[b]; n_t = len(ix)
            m1 = Wt @ Pt; m2 = Wt @ (Pt * Pt)
            d = fw.decomposition_from_moments(m1, m2, Wt @ H[ix], q, Wt @ L1[ix], Wt @ L0[ix])
            d["Bc"] = fw.corrected_drift(m1, m2, n_t, q, q2, n_ref)
            d["s2"] = d["N"] * n_t / (n_t - 1)
            for m in METRICS:
                v = d[m]
                acc[m][b] += (ScT @ v.T).T
                accB[m][b] += (ScT @ (v * Cb).T).T
                point[f"{m}|{b}"][ch] = v[0]
            point[f"mu|{b}"][ch] = m1[0]
            # direct verification on the point estimate
            x = fw.direct_decomposition(Pt, q[0])
            verify.append(dict(chunk=ci, band=b,
                               max_abs_D_minus_B_plus_N=float(np.max(np.abs(x["D"] - x["B"] - x["N"]))),
                               max_rel_D_minus_B_plus_N=float(np.max(np.abs(x["D"] - x["B"] - x["N"]) / x["D"])),
                               max_abs_KLid=float(np.max(np.abs(x["KL_obs_ref"] - x["KL_mu_ref"] - x["I_exact"]))),
                               max_abs_moment_vs_direct=float(max(np.max(np.abs(d[k][0] - x[k])) for k in
                                                                  ("D", "B", "N", "I_exact", "KL_obs_ref", "KL_mu_ref",
                                                                   "KL_ref_obs", "KL_ref_mu"))),
                               min_G_ref_minus_I=float(np.min(d["G_ref"][0] - d["I_exact"][0])),
                               max_G_ref_minus_I=float(np.max(d["G_ref"][0] - d["I_exact"][0]))))
            # KL regularization sensitivity (point estimates; consistent clipping of donors and reference)
            if b in (C.YOUNG, C.PRIMARY_OLD, "75+"):
                for eps in C.KL_EPS_GRID[1:]:
                    Pc = np.clip(Pt, eps, 1 - eps); qc = np.clip(q[0], eps, 1 - eps)
                    y = fw.direct_decomposition(Pc, qc)
                    key = (b, eps)
                    r = reg_rows.setdefault(key, dict(KL_obs_ref=np.zeros(ncol), KL_mu_ref=np.zeros(ncol),
                                                      I_exact=np.zeros(ncol), KL_ref_obs=np.zeros(ncol), resid=0.0))
                    for k in ("KL_obs_ref", "KL_mu_ref", "I_exact", "KL_ref_obs"):
                        r[k] += ScT @ y[k]
                    r["resid"] = max(r["resid"], float(np.max(np.abs(y["KL_obs_ref"] - y["KL_mu_ref"] - y["I_exact"]))))
        if ci % 10 == 0:
            print(f"chunk {ci + 1}/{len(chunks)}  {time.time() - t0:.0f}s", flush=True)

    # ---- save
    tag = a.tag
    cpg = pd.DataFrame({"probe_id": feats.probe_id, "q_baseline_features": feats.Monocyte_young_mean,
                        "probe_class": feats.probe_class, "cgi_class": feats.cgi_class, **point})
    done = np.isfinite(cpg["q"])
    cpg = cpg[done]
    qdiff = float(np.max(np.abs(cpg.q - cpg.q_baseline_features)))
    cpg.to_parquet(C.TAB / f"stage1_per_cpg_metrics_{tag}.parquet", index=False)
    np.savez_compressed(C.CACHE / f"stage1_category_replicates_{tag}.npz",
                        cnames=np.array(cnames), metrics=np.array(METRICS), bands=np.array(C.BANDS), den0=den0, denB=denB,
                        acc=np.stack([[acc[m][b] for b in C.BANDS] for m in METRICS]),
                        accB=np.stack([[accB[m][b] for b in C.BANDS] for m in METRICS]),
                        acc_hq=acc_hq, acc_hqB=acc_hqB)
    gcount = np.asarray(G.sum(axis=0)).ravel()
    gm = pd.DataFrame(gsum / gcount[None, :], columns=gnames)
    gm.insert(0, "donor_code", donors.donor_code.to_numpy()); gm.insert(1, "age", donors.age.to_numpy())
    gm.insert(2, "female", donors.female.to_numpy()); gm.insert(3, "role", donors.role.to_numpy())
    gm.insert(4, "age_band", donors.age_band.to_numpy())
    gm.to_parquet(C.CACHE / f"stage3_group_means_{tag}.parquet", index=False)
    pd.DataFrame({"group": gnames, "n_cpg_weight": gcount}).to_csv(C.TAB / f"stage3_group_sizes_{tag}.csv", index=False)
    np.savez_compressed(C.CACHE / f"stage3_subset_{tag}.npz", beta=sub_beta, probe_id=feats.probe_id.to_numpy()[sub],
                        donor_code=donors.donor_code.to_numpy(), age=donors.age.to_numpy(), female=donors.female.to_numpy(),
                        role=donors.role.to_numpy(), age_band=donors.age_band.to_numpy())
    pd.DataFrame(verify).to_csv(C.TAB / f"stage1_verification_{tag}.csv", index=False)
    reg = []
    for (b, eps), r in reg_rows.items():
        for j, nm in enumerate(cnames):
            reg.append(dict(band=b, eps=eps, column=nm, KL_obs_ref=r["KL_obs_ref"][j] / den0[j],
                            KL_mu_ref=r["KL_mu_ref"][j] / den0[j], I_exact=r["I_exact"][j] / den0[j],
                            KL_ref_obs=r["KL_ref_obs"][j] / den0[j], max_identity_residual=r["resid"]))
    pd.DataFrame(reg).to_csv(C.TAB / f"stage2_kl_regularization_{tag}.csv", index=False)
    info = dict(tag=tag, n_cpg=int(done.sum()), n_outcome=n_out, n_reference=n_ref,
                band_n={b: int(len(v)) for b, v in band_idx.items()}, n_boot=a.n_boot, n_blocks=int(n_blocks),
                n_columns=ncol, n_groups=len(gnames), subset_cpgs=int(len(sub)), beta_min=bmin, beta_max=bmax,
                max_abs_q_vs_A2_baseline=qdiff, seconds=round(time.time() - t0))
    (C.TAB / f"stage1_run_info_{tag}.json").write_text(json.dumps(info, indent=2))
    C.log_run("s01_compute_moments", info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
