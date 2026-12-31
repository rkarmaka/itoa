#!/usr/bin/env python3
"""Stage r05: independent validation of the weights, the weighted decompositions and the bootstrap.

Checks (tables/validation_checks.csv, one row per check with value, threshold and pass flag):
  1. Donor identifiers, CpG ordering, reference/evaluation separation and group sizes.
  2. Weights: non-negative, normalized, zero for donors not drawn, exact balance of every constraint in every converged
     replicate (point and bootstrap), and independent re-fits of randomly chosen replicates.
  3. Direct recomputation from donor beta (seeded 2,000 CpGs) with a naive implementation written here (np.log2 ratios,
     explicit mixture), compared with the r02 values for R0, R3 and REG at every band: D, B, N, E KL, KL(Pbar||Q), I,
     H(mu), E H(p); the three identities from the naive values; I(M;S) as the mean KL of donors from the mixture.
  4. REG: per-CpG least-squares refit (numpy lstsq on [groups, covariates]) for 200 CpGs vs the r01 matrix route;
     probabilities inside (0, 1).
  5. Bootstrap: R0 replicates identical to s01 (r03); bootstrap distributions centred on the estimate (|bias| / SE).
  6. Probability ranges (r02 run info).
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r05_validate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

import s01_compute_moments as S01  # noqa: E402
from itoa.statistics import balancing as bal  # noqa: E402

CHECKS = []


def check(name, value, threshold, ok, note=""):
    CHECKS.append(dict(check=name, value=value, threshold=threshold, passed=bool(ok), note=note))


def naive(P, w, Pr, wr):
    """Independent implementation: explicit formulas with log2 ratios (no xlogy, no moments)."""
    w = w / w.sum(); wr = wr / wr.sum()
    q = (wr[:, None] * Pr).sum(0)
    mu = (w[:, None] * P).sum(0)
    D = (w[:, None] * (P - q) ** 2).sum(0)
    B = (mu - q) ** 2
    N = (w[:, None] * (P - mu) ** 2).sum(0)
    kl = lambda a, b: a * np.log2(a / b) + (1 - a) * np.log2((1 - a) / (1 - b))  # noqa: E731
    h = lambda a: -(a * np.log2(a) + (1 - a) * np.log2(1 - a))  # noqa: E731
    K = (w[:, None] * kl(P, q)).sum(0)
    Ks = kl(mu, q)
    Hmu = h(mu); Hw = (w[:, None] * h(P)).sum(0)
    Imix = (w[:, None] * kl(P, mu)).sum(0)                       # I(M;S) = E_w KL(P_s || Pbar)
    return dict(q=q, mu=mu, D=D, B=B, N=N, KL_obs_ref=K, KL_mu_ref=Ks, H_mu=Hmu, H_within=Hw, I_exact=Hmu - Hw, I_mix=Imix)


def main() -> int:
    lock = R.verify_lock()
    feats, cats, mc, coh = S01.design()
    out_df = coh[coh.role == "outcome"].reset_index(drop=True); ref_df = coh[coh.role == "reference"].reset_index(drop=True)
    donors = pd.concat([out_df, ref_df], ignore_index=True)
    z = np.load(R.CACHE / "weights_v1.npz", allow_pickle=False)
    grp = z["group"]; counts = z["counts"].astype(float)
    gix = {g: np.flatnonzero(grp == g) for g in R.GROUPS}

    # ---------------------------------------------- 1. identifiers and separation
    check("donor order equals s01 order", int((z["donor_code"] == donors.donor_code.to_numpy().astype(str)).sum()), 1200,
          (z["donor_code"] == donors.donor_code.to_numpy().astype(str)).all())
    check("participants unique", int(donors.participant.nunique()), 1200, donors.participant.is_unique)
    sizes = {g: len(v) for g, v in gix.items()}
    check("group sizes", json.dumps(sizes), json.dumps(R.EXPECTED_N), sizes == R.EXPECTED_N)
    ev = set(donors.participant.iloc[np.concatenate([gix[b] for b in R.BANDS])]); rf = set(donors.participant.iloc[gix["REF"]])
    check("reference and evaluation donors disjoint", len(ev & rf), 0, len(ev & rf) == 0)
    check("reference donors aged 45-54", f"{donors.age.iloc[gix['REF']].min()}-{donors.age.iloc[gix['REF']].max()}", "45-54",
          donors.age.iloc[gix["REF"]].between(45, 54).all())
    pid = np.load(R.MONO_CACHE / "probe_ids.npy").astype(str); smp = np.load(R.MONO_CACHE / "samples.npy").astype(str)
    rmap = {p: i for i, p in enumerate(pid)}
    crow = np.array([rmap[p] for p in feats.probe_id])
    check("CpG universe size and ids", int(len(feats)), R.N_CPG_EXPECTED, len(feats) == R.N_CPG_EXPECTED and (pid[crow] == feats.probe_id.to_numpy()).all())
    qz = np.load(R.CACHE / "r02_reference_q_sd_primary.npz", allow_pickle=False)
    check("r02 per-CpG order = feature order", int((qz["probe_id"] == feats.probe_id.to_numpy()).sum()), R.N_CPG_EXPECTED,
          (qz["probe_id"] == feats.probe_id.to_numpy()).all())
    bf = pd.read_csv(R.A2 / "reference/baseline_features.csv.gz", usecols=["probe_id", "Monocyte_young_mean"]).set_index("probe_id")
    dq = float(np.max(np.abs(qz["q_R0"] - bf.Monocyte_young_mean.reindex(qz["probe_id"]).to_numpy())))
    check("R0 reference q vs A2 locked baseline mean", dq, 1e-7, dq < 1e-7, "float32 cache vs 7-significant-digit csv")

    # ---------------------------------------------- 2. weights
    X, _ = R.design_frame(R.monocyte_donors().set_index("donor_code").loc[z["donor_code"]].reset_index())
    worst_imb, worst_sum, worst_neg, worst_zero, n_ok = 0.0, 0.0, 0.0, 0.0, 0
    for s in R.WEIGHTED_SPECS:
        C, _ = R.constraint_matrix(X, R.SPECS[s])
        t = C.mean(0); sc = np.where(C.std(0) > 0, C.std(0), 1.0)
        W = z[f"W_{s}"]
        for g in R.GROUPS:
            okr = z[f"ok_{s}_{g}"]; ix = gix[g]
            Wg = W[okr][:, ix]
            n_ok += int(okr.sum())
            worst_sum = max(worst_sum, float(np.max(np.abs(Wg.sum(1) - 1))))
            worst_neg = max(worst_neg, float(-min(Wg.min(), 0)))
            worst_zero = max(worst_zero, float(np.max(np.abs(Wg[counts[okr][:, ix] == 0]))) if (counts[okr][:, ix] == 0).any() else 0.0)
            worst_imb = max(worst_imb, float(np.max(np.abs((Wg @ C[ix] - t) / sc))))
    check("weights sum to 1 (all converged fits)", worst_sum, 1e-12, worst_sum < 1e-12, f"{n_ok} fits")
    check("weights non-negative", worst_neg, 0.0, worst_neg == 0)
    check("weights zero for donors not drawn", worst_zero, 0.0, worst_zero == 0)
    check("max standardized constraint imbalance (all converged fits)", worst_imb, R.EB_TOL, worst_imb <= R.EB_TOL)
    rng = np.random.default_rng(7)
    mx = 0.0
    for s in R.WEIGHTED_SPECS:
        C, _ = R.constraint_matrix(X, R.SPECS[s])
        t = C.mean(0); sc = np.where(C.std(0) > 0, C.std(0), 1.0)
        for g in R.PRIMARY_GROUPS:
            for r in rng.choice(np.arange(1, counts.shape[0]), 5, replace=False):
                ix = gix[g]
                res = bal.entropy_balance(C[ix], t, base=counts[r, ix], scale=sc, tol=1e-11, max_iter=500)
                if res["converged"] and z[f"ok_{s}_{g}"][r]:
                    mx = max(mx, float(np.max(np.abs(res["weights"] - z[f"W_{s}"][r, ix]))))
    check("independent tighter-tolerance refits of 45 random replicates", mx, 1e-6, mx < 1e-6)
    for g in R.GROUPS:
        n0 = z[f"W_R0"][0, gix[g]]
        if not np.allclose(n0, 1 / len(gix[g]), atol=1e-15):
            check(f"R0 equal weights {g}", 0, 0, False)
    check("R0 point weights equal 1/n", 1, 1, True)

    # ---------------------------------------------- 3. direct recomputation from donor beta
    vp = pd.read_csv(R.CACHE / "r02_validation_points_primary.csv.gz")
    probes = vp.probe_id.unique()
    check("validation CpGs", len(probes), R.VALIDATION_CPGS, len(probes) == R.VALIDATION_CPGS)
    beta = np.load(R.MONO_CACHE / "beta.npy", mmap_mode="r")
    smap = {s_: i for i, s_ in enumerate(smp)}
    dcol = np.array([smap[str(p)] for p in donors.participant])
    rows = np.array([rmap[p] for p in probes]); o = np.argsort(rows)
    blk = np.asarray(beta[rows[o]], dtype=np.float64)[:, dcol]
    Pall = np.empty_like(blk); Pall[o] = blk; Pall = Pall.T                         # (1200, 2000)
    A = z["reg_A"]
    Preg = bal.expit(A @ bal.logit(Pall, R.LOGIT_EPS))
    worst = {}
    idw = 0.0
    for s in ("R0", "R3", "REG"):
        W = z["W_R0" if s == "REG" else f"W_{s}"][0]
        PP = Preg if s == "REG" else Pall
        for b in R.BANDS:
            x = naive(PP[gix[b]], W[gix[b]], PP[gix["REF"]], W[gix["REF"]])
            v = vp[(vp.spec == s) & (vp.band == b)].set_index("probe_id").reindex(probes)
            for k in ("q", "mu", "D", "B", "N", "KL_obs_ref", "KL_mu_ref", "I_exact", "H_mu", "H_within"):
                worst[k] = max(worst.get(k, 0.0), float(np.max(np.abs(v[k].to_numpy() - x[k]))))
            idw = max(idw, float(np.max(np.abs(x["D"] - x["B"] - x["N"]))), float(np.max(np.abs(x["KL_obs_ref"] - x["KL_mu_ref"] - x["I_mix"]))),
                      float(np.max(np.abs(x["H_mu"] - x["H_within"] - x["I_mix"]))))
    for k, v in worst.items():
        check(f"naive recomputation vs r02: {k} (R0, R3, REG; 4 bands; 2,000 CpGs)", v, 1e-12, v < 1e-12)
    check("identities from naive values (I as mixture KL)", idw, 1e-12, idw < 1e-12)

    # ---------------------------------------------- 4. REG by per-CpG least squares
    d_ = R.monocyte_donors().set_index("donor_code").loc[z["donor_code"]].reset_index()
    Xd, _ = R.design_frame(d_)
    G = np.column_stack([(grp == g).astype(float) for g in R.GROUPS])
    Zc, _ = R.constraint_matrix(Xd, ["rgs", "row"])
    chips = d_.chip.astype(np.int64).astype(str).to_numpy(); lv = sorted(set(chips))
    Z = np.column_stack([Zc, np.column_stack([(chips == c).astype(float) for c in lv[1:]]), Xd[R.CONTAM].to_numpy(float)])
    sub = rng.choice(Pall.shape[1], 200, replace=False)
    L = bal.logit(Pall[:, sub], R.LOGIT_EPS)
    coef = np.linalg.lstsq(np.column_stack([G, Z]), L, rcond=None)[0]
    Ladj = L - (Z - Z.mean(0)) @ coef[G.shape[1]:]
    dreg = float(np.max(np.abs(bal.expit(Ladj) - Preg[:, sub])))
    check("REG: lstsq refit vs r01 standardization matrix (200 CpGs)", dreg, 1e-10, dreg < 1e-10)
    resid = L - np.column_stack([G, Z]) @ coef
    gm_adj = np.array([Ladj[grp == g].mean(0) for g in R.GROUPS]); gm_fit = coef[:G.shape[1]] + Z.mean(0) @ coef[G.shape[1]:]
    check("REG: group means = alpha_g + z* theta (covariates at the common setting)", float(np.max(np.abs(gm_adj - gm_fit))), 1e-10,
          np.max(np.abs(gm_adj - gm_fit)) < 1e-10)
    check("REG: within-group residuals preserved", float(np.max(np.abs((Ladj - G @ gm_adj) - resid))), 1e-10,
          np.max(np.abs((Ladj - G @ gm_adj) - resid)) < 1e-10)

    # ---------------------------------------------- 5. bootstrap
    k3 = json.loads((R.TAB / "r03_key_numbers.json").read_text())
    rp = pd.read_csv(R.TAB / "reproduction_vs_s01_replicates.csv").set_index("metric")
    exact = ["D", "B", "N", "H_mu", "H_within", "I_exact", "KL_obs_ref", "KL_mu_ref", "den0/denB"]
    check("R0 replicate sums bit-identical to the saved s01 cache (D, B, N, H, I, KL; donor and block; 501 replicates x 69 columns x 4 bands)",
          int(rp.loc[exact, "identical"].sum()), len(exact), rp.loc[exact, "identical"].all())
    rel = float(rp.loc[["Bc", "s2"], "max_rel_diff_donor"].max())
    check("R0 replicate sums of B_c and s2 vs s01 (generalized weighted formula; floating-point order only)", rel, 1e-11, rel <= 1e-11)
    check("R0 estimates and intervals vs saved stage-1/2 tables (β², bits, dB and Holm p; machine precision)",
          k3["reproduction_saved_tables_max_abs_diff"], 1e-13, k3["reproduction_saved_tables_max_abs_diff"] <= 1e-13,
          "first run used 1e-15, too strict for dB-scale values of order 1 (difference = ~20 ulp from the B_c/s2 operation order)")
    rt = pd.read_csv(R.TAB / "reproduction_vs_saved_tables.csv")
    nfm = int(rt.n_flag_mismatches.fillna(0).sum())
    check("R0 resolved / generalizes flags vs saved stage-1 contrasts (832 rows)", nfm, 0, nfm == 0)
    chg = pd.read_csv(R.TAB / "genomewide_changes.csv")
    c = chg[(chg.band == R.PRIMARY_OLD) & (chg.kind == "difference")].copy()
    vals = pd.read_csv(R.TAB / "genomewide_values.csv")
    # bias of the bootstrap distribution relative to its SE (centring check for the main genome-wide quantities)
    # percentile midpoint vs estimate is a proxy available from the stored intervals
    c["mid_minus_est_over_se"] = ((c.pct_lo + c.pct_hi) / 2 - c.estimate) / c.se
    sel = c[c.metric.isin(["D", "N", "KL_obs_ref", "I_exact"])]
    check("bootstrap centring: max |percentile midpoint - estimate| / SE (Delta D, N, E KL, I; all specs)",
          float(sel.mid_minus_est_over_se.abs().max()), 0.5, sel.mid_minus_est_over_se.abs().max() < 0.5)
    nrep = c[c.spec.isin(["R1", "R2", "R3"])].n_rep.min()
    check("successful bootstrap replicates, weighted specs, 65-74 vs 45-54", int(nrep), "≥ 495", nrep >= 495)

    # ---------------------------------------------- 6. probability ranges
    ri = json.loads((R.TAB / "r02_run_info_primary.json").read_text())
    check("observed beta inside (0, 1)", f"[{ri['beta_min']:.4f}, {ri['beta_max']:.4f}]", "(0, 1)", 0 < ri["beta_min"] and ri["beta_max"] < 1)
    check("REG probabilities inside (0, 1)", f"[{ri['reg_prob_min']:.4f}, {ri['reg_prob_max']:.4f}]", "(0, 1)",
          0 < ri["reg_prob_min"] and ri["reg_prob_max"] < 1)
    check("logit clipping active", int(ri["beta_min"] < R.LOGIT_EPS or ri["beta_max"] > 1 - R.LOGIT_EPS), 0,
          not (ri["beta_min"] < R.LOGIT_EPS or ri["beta_max"] > 1 - R.LOGIT_EPS))
    v = pd.read_csv(R.TAB / "r02_identity_verification_primary.csv")
    for col, thr in (("max_abs_D_minus_B_plus_N", 1e-15), ("max_abs_KL_identity", 1e-13), ("max_abs_entropy_chain", 1e-13),
                     ("max_abs_I_vs_mixture_KL", 1e-13), ("max_abs_moment_vs_direct", 1e-13)):
        check(f"all CpGs, R0/R3/REG point: {col}", float(v[col].max()), thr, v[col].max() <= thr)
    out = pd.DataFrame(CHECKS)
    out.to_csv(R.TAB / "validation_checks.csv", index=False)
    R.log_run("r05_validate", dict(n_checks=len(out), n_failed=int((~out.passed).sum())))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
    print(out.to_string())
    return 0 if out.passed.all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
