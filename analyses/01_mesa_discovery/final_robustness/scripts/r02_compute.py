#!/usr/bin/env python3
"""Stage r02: one pass over the MESA monocyte beta cache, weighted exact decompositions for R0-R3 and REG.

For every CpG of the locked 360,284-CpG universe, each specification s and each evaluation band t:
    q_w = sum w_ref p_ref (weighted held-out reference), mu_w = sum w p,
    D_w, B_w, N_w (D_w = B_w + N_w), E_w KL(P_i||Q_w), KL(Pbar_w||Q_w), I_w(M;S), H(mu_w), E_w H(p_i),
    corrected B_cw and s2_w (fixed-weight correction; sensitivity),
for the point estimate (row 0) and B = 500 donor-bootstrap replicates (weights refitted per replicate in r01).
Category means use exactly the s01 columns (universe; 16 primary categories: all members, matched treated, matched
controls weighted 1/k; 20 q bins), with and without the s01 1 Mb genomic-block multiplicities (same seed).

REG (secondary): logit-scale covariate standardization (r01 matrix A, fixed): p~ = expit(A logit(p)), then the R0
equal-weight computation; the bootstrap resamples donors with the covariate coefficients held at their full-sample
values (conditional on theta_hat).

Also writes: per-chunk direct verification of the identities (R0, R3, REG; point estimate, all CpGs); per-CpG point
q_w and SD_w (matching-balance check); a seeded 2,000-CpG point table for independent recomputation (r05).
No donor-level adjusted matrix is written.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r02_compute.py [--limit-chunks K]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

import common as FC  # noqa: E402  (analyses/itoa_framework_final/common.py)
import s01_compute_moments as S01  # noqa: E402
from itoa.core.metrics import entropy  # noqa: E402
from itoa.statistics import balancing as bal  # noqa: E402
from itoa.statistics import framework as fw  # noqa: E402
from itoa.statistics.category_aging import block_count_matrix  # noqa: E402

METRICS = ["D", "B", "N", "Bc", "s2", "H_mu", "H_within", "I_exact", "KL_obs_ref", "KL_mu_ref"]
SPECS = ["R0", "R1", "R2", "R3", "REG"]
VERIFY_SPECS = ["R0", "R3", "REG"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-chunks", type=int, default=0)
    ap.add_argument("--tag", default="primary")
    args = ap.parse_args()
    lock = R.verify_lock()
    t0 = time.time()
    for p in (R.TAB, R.CACHE):
        p.mkdir(parents=True, exist_ok=True)
    assert (FC.SEED_OUTCOME, FC.SEED_REF, FC.SEED_BLOCK, FC.N_BOOT, FC.CHUNK) == \
        (R.SEED_OUTCOME, R.SEED_REF, R.SEED_BLOCK, R.N_BOOT, R.CHUNK), "seeds or chunking differ from s01"

    feats, cats, mc, coh = S01.design()
    primary = FC.primary_categories()
    S, cnames, qb = S01.build_columns(feats, cats, mc, primary)
    assert len(feats) == R.N_CPG_EXPECTED and feats.probe_id.is_unique

    probe_ids = np.load(R.MONO_CACHE / "probe_ids.npy").astype(str)
    samples = np.load(R.MONO_CACHE / "samples.npy").astype(str)
    beta = np.load(R.MONO_CACHE / "beta.npy", mmap_mode="r")
    assert beta.shape == (len(probe_ids), len(samples))
    rmap = {p: i for i, p in enumerate(probe_ids)}
    crow = np.array([rmap[p] for p in feats.probe_id])
    assert (probe_ids[crow] == feats.probe_id.to_numpy()).all()
    order = np.argsort(crow)
    smap = {s: i for i, s in enumerate(samples)}
    out_df = coh[coh.role == "outcome"].reset_index(drop=True)
    ref_df = coh[coh.role == "reference"].reset_index(drop=True)
    donors = pd.concat([out_df, ref_df], ignore_index=True)
    dcol = np.array([smap[str(p)] for p in donors.participant])
    assert len(set(dcol)) == len(dcol) == 1200

    # ------------------------------------------------ locked weights (r01)
    z = np.load(R.CACHE / "weights_v1.npz", allow_pickle=False)
    assert (z["donor_code"] == donors.donor_code.to_numpy().astype(str)).all(), "donor order differs from the weight cache"
    grp = z["group"]
    gix = {g: np.flatnonzero(grp == g) for g in R.GROUPS}
    assert set(gix["REF"]) == set(range(len(out_df), len(donors))), "reference / evaluation separation"
    assert all(set(donors.role.to_numpy()[gix[b]]) == {"outcome"} for b in R.BANDS)
    assert set(donors.participant.iloc[gix["REF"]]).isdisjoint(set(donors.participant.iloc[np.concatenate([gix[b] for b in R.BANDS])]))
    Wsp = {s: z[f"W_{s}"] for s in R.SPECS}
    W2sp = {s: {g: z[f"W2_{s}_{g}"] for g in R.GROUPS} for s in R.SPECS}
    Wsp["REG"] = Wsp["R0"]; W2sp["REG"] = W2sp["R0"]
    for s in R.SPECS:                                           # normalized weights wherever a fit succeeded
        for g in R.GROUPS:
            sm = np.nansum(Wsp[s][:, gix[g]], axis=1)
            okr = z[f"ok_{s}_{g}"]
            assert np.allclose(sm[okr], 1.0, atol=1e-12) and np.all(Wsp[s][okr][:, gix[g]] >= 0)
    A = z["reg_A"]
    Bp1 = Wsp["R0"].shape[0]

    blocks = feats.block_1mb.to_numpy()
    _, bdense = np.unique(blocks, return_inverse=True)
    n_blocks = bdense.max() + 1
    Cblk = np.vstack([np.ones((1, n_blocks), dtype=np.int32), block_count_matrix(n_blocks, R.N_BOOT, R.SEED_BLOCK)])

    ncol = len(cnames)
    acc = {s: {m: {b: np.zeros((Bp1, ncol)) for b in R.BANDS} for m in METRICS} for s in SPECS}
    accB = {s: {m: {b: np.zeros((Bp1, ncol)) for b in R.BANDS} for m in METRICS} for s in SPECS}
    den0 = np.asarray(S.sum(axis=0)).ravel()
    denB = np.zeros((Bp1, ncol))
    qpt = {s: np.full(len(feats), np.nan) for s in SPECS}
    sdpt = {s: np.full(len(feats), np.nan) for s in SPECS}
    rng = np.random.default_rng(R.VALIDATION_SEED)
    vsub = np.sort(rng.choice(len(feats), R.VALIDATION_CPGS, replace=False))
    vset = set(vsub.tolist())
    vrows = []
    verify = []
    rng_min, rng_max = {"beta": 1.0, "reg": 1.0}, {"beta": 0.0, "reg": 0.0}

    chunks = [order[i:i + R.CHUNK] for i in range(0, len(order), R.CHUNK)]
    if args.limit_chunks:
        chunks = chunks[: args.limit_chunks]
    for ci, ch in enumerate(chunks):
        Xb = np.asarray(beta[crow[ch]], dtype=np.float64)[:, dcol]
        P = np.ascontiguousarray(Xb.T)                                          # (1200, m)
        if not np.isfinite(P).all() or P.min() <= 0 or P.max() >= 1:
            raise ValueError(f"non-finite or boundary beta in chunk {ci}")
        rng_min["beta"] = min(rng_min["beta"], P.min()); rng_max["beta"] = max(rng_max["beta"], P.max())
        Preg = bal.expit(A @ bal.logit(P, R.LOGIT_EPS))
        if not np.isfinite(Preg).all() or Preg.min() <= 0 or Preg.max() >= 1:
            raise ValueError(f"REG probabilities outside (0, 1) in chunk {ci}")
        rng_min["reg"] = min(rng_min["reg"], Preg.min()); rng_max["reg"] = max(rng_max["reg"], Preg.max())
        data = {"beta": (P, P * P, entropy(P)), "reg": (Preg, Preg * Preg, entropy(Preg))}
        Sc = S[ch]; ScT = Sc.T.tocsr()
        Cb = Cblk[:, bdense[ch]].astype(np.float64)
        denB += (ScT @ Cb.T).T
        vloc = [k for k, j in enumerate(ch) if j in vset]
        for s in SPECS:
            Pm, P2m, Hm = data["reg" if s == "REG" else "beta"]
            Wf = Wsp[s]
            ir = gix["REF"]; Wr = Wf[:, ir]
            q = Wr @ Pm[ir]; q2 = Wr @ P2m[ir]
            Nref = np.maximum(q2 - q * q, 0.0)
            W2r = W2sp[s]["REF"][:, None]
            qpt[s][ch] = q[0]; sdpt[s][ch] = np.sqrt(Nref[0] / (1 - W2r[0, 0]))
            for b in R.BANDS:
                ix = gix[b]; Wt = Wf[:, ix]
                m1 = Wt @ Pm[ix]; m2 = Wt @ P2m[ix]; mh = Wt @ Hm[ix]
                dd = fw.decomposition_from_moments(m1, m2, mh, q)
                cc = bal.corrected_components(dd["N"], dd["B"], W2sp[s][b][:, None], Nref, W2r)
                dd["Bc"], dd["s2"] = cc["Bc"], cc["s2"]
                for m in METRICS:
                    v = dd[m]
                    acc[s][m][b] += (ScT @ v.T).T
                    accB[s][m][b] += (ScT @ (v * Cb).T).T
                if s in VERIFY_SPECS:
                    w0 = Wt[0]; wr0 = Wr[0]
                    x = bal.weighted_direct_decomposition(Pm[ix], w0, Pm[ir], wr0)
                    # independent definition of I(M;S): mean divergence of donors from the weighted mixture
                    Pt = Pm[ix]; mu0 = x["mu"]
                    I_joint = w0 @ ((xlogy(Pt, Pt) - xlogy(Pt, mu0) + xlogy(1 - Pt, 1 - Pt) - xlogy(1 - Pt, 1 - mu0)) / np.log(2))
                    verify.append(dict(chunk=ci, spec=s, band=b,
                                       max_abs_D_minus_B_plus_N=float(np.max(np.abs(x["D"] - x["B"] - x["N"]))),
                                       max_rel_D_minus_B_plus_N=float(np.max(np.abs(x["D"] - x["B"] - x["N"]) / x["D"])),
                                       max_abs_KL_identity=float(np.max(np.abs(x["KL_obs_ref"] - x["KL_mu_ref"] - x["I_exact"]))),
                                       max_abs_entropy_chain=float(np.max(np.abs(x["H_mu"] - x["H_within"] - I_joint))),
                                       max_abs_I_vs_mixture_KL=float(np.max(np.abs(x["I_exact"] - I_joint))),
                                       max_abs_moment_vs_direct=float(max(np.max(np.abs(dd[k][0] - x[k])) for k in
                                                                          ("D", "B", "N", "I_exact", "KL_obs_ref", "KL_mu_ref",
                                                                           "H_mu", "H_within"))),
                                       max_abs_q_moment_vs_direct=float(np.max(np.abs(q[0] - x["q"]))),
                                       min_prob=float(min(Pm[ix].min(), Pm[ir].min())), max_prob=float(max(Pm[ix].max(), Pm[ir].max()))))
                if vloc and s in VERIFY_SPECS:
                    for k in vloc:
                        vrows.append(dict(probe_id=feats.probe_id.iat[ch[k]], spec=s, band=b, q=q[0, k], mu=m1[0, k],
                                          **{m: dd[m][0, k] for m in METRICS}))
        if ci % 5 == 0:
            print(f"chunk {ci + 1}/{len(chunks)}  {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------ save
    tag = args.tag
    np.savez_compressed(R.CACHE / f"r02_replicates_{tag}.npz", cnames=np.array(cnames), metrics=np.array(METRICS),
                        bands=np.array(R.BANDS), specs=np.array(SPECS), den0=den0, denB=denB,
                        acc=np.stack([[[acc[s][m][b] for b in R.BANDS] for m in METRICS] for s in SPECS]),
                        accB=np.stack([[[accB[s][m][b] for b in R.BANDS] for m in METRICS] for s in SPECS]))
    done = np.isfinite(qpt["R0"])
    np.savez_compressed(R.CACHE / f"r02_reference_q_sd_{tag}.npz", probe_id=feats.probe_id.to_numpy()[done].astype(str),
                        **{f"q_{s}": qpt[s][done] for s in SPECS}, **{f"sd_{s}": sdpt[s][done] for s in SPECS})
    pd.DataFrame(verify).to_csv(R.TAB / f"r02_identity_verification_{tag}.csv", index=False)
    pd.DataFrame(vrows).to_csv(R.CACHE / f"r02_validation_points_{tag}.csv.gz", index=False)
    info = dict(tag=tag, n_cpg=int(done.sum()), n_chunks=len(chunks), n_columns=ncol, n_boot=R.N_BOOT,
                n_blocks=int(n_blocks), beta_min=rng_min["beta"], beta_max=rng_max["beta"], reg_prob_min=rng_min["reg"],
                reg_prob_max=rng_max["reg"], lock_written_utc=lock["written_utc"], seconds=round(time.time() - t0))
    (R.TAB / f"r02_run_info_{tag}.json").write_text(json.dumps(info, indent=2))
    R.log_run("r02_compute", info)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
