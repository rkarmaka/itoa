"""Stage 04: primary cellular-identity MI across age (matched cohort, locked primary panel).

Outputs (results/):
  identity_mi_by_age.csv          I(a), Delta I(a) = I(a) - I(50), R(a), bootstrap CIs, n donors, panel id
  identity_retention_by_age.csv   R(a) and percentage change with CIs
  identity_mi_by_age_group.csv    band plug-in MI (all donors, bootstrap CI) and balanced subsamples
  identity_mi_per_cpg.csv         per-CpG I_j(50), I_j(75), Delta, fitted cell-type means and age slopes (HC3)
  bootstrap_summary.csv           estimate, bootstrap mean/SD/bias, percentile CI, convergence (B/2 vs B)
  permutation_results.csv         age permutation and within-participant label-swap nulls
  results/_cache/primary_bootstrap_curves.npy
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data_access as A  # noqa: E402

from itoa.statistics import identity_information as ii  # noqa: E402

GRID = None


def curve(bm, bc, age, Zm, Zc, grid, degree=1, w=None):
    p1, n1 = ii.fitted_type_means(bm, age, grid, C.REF_AGE, degree, Zm, w)
    p2, n2 = ii.fitted_type_means(bc, age, grid, C.REF_AGE, degree, Zc, w)
    return ii.identity_mi(p1, p2), p1, p2, n1 + n2


def boot_curves(bm, bc, age, Zm, Zc, grid, B, seed, degree=1):
    rng = np.random.default_rng(seed)
    n = len(age); out = np.empty((B, len(grid))); clipped = 0
    for b in range(B):
        i = rng.integers(0, n, n)
        I, _, _, k = curve(bm[i], bc[i], age[i], None if Zm is None else Zm[i], None if Zc is None else Zc[i], grid, degree)
        out[b] = I.mean(axis=1); clipped += k
    return out, clipped


def pct(x, q=(2.5, 97.5)):
    return np.percentile(x, q, axis=0)


def main() -> int:
    lock = C.verify_lock()
    t0 = time.time()
    pairs = A.matched(); age = pairs.age.to_numpy(float)
    panel = A.panels()["identity_primary"]
    bm = A.betas("mono", pairs.participant, panel); bc = A.betas("cd4", pairs.participant, panel)
    Zm = A.covariates(pairs, "Monocyte", "sex"); Zc = A.covariates(pairs, "CD4", "sex")
    grid = np.arange(lock["cohorts"]["grid"][0], lock["cohorts"]["grid"][1] + 1)
    iref = int(np.flatnonzero(grid == C.REF_AGE)[0]); iold = int(np.flatnonzero(grid == C.OLD_AGE)[0])
    I_site, p1, p2, nclip = curve(bm, bc, age, Zm, Zc, grid)
    I = I_site.mean(axis=1)
    print(f"I(50)={I[iref]:.4f}  I(75)={I[iold]:.4f}  clipped={nclip}", flush=True)
    assert np.all((I >= 0) & (I <= 1))

    # ---- paired bootstrap
    Bc, bclip = boot_curves(bm, bc, age, Zm, Zc, grid, C.N_BOOT, C.BOOT_SEED)
    C.RES.joinpath("_cache").mkdir(exist_ok=True)
    np.save(C.RES / "_cache/primary_bootstrap_curves.npy", Bc)
    dB = Bc - Bc[:, [iref]]; rB = Bc / Bc[:, [iref]]
    lo, hi = pct(Bc); dlo, dhi = pct(dB); rlo, rhi = pct(rB)
    n_in_window = [int((np.abs(age - a) <= 2.5).sum()) for a in grid]
    out = pd.DataFrame(dict(age=grid, identity_mi_bits_per_cpg=I, ci_low=lo, ci_high=hi, boot_se=Bc.std(axis=0, ddof=1),
                            delta_from_ref=I - I[iref], delta_ci_low=dlo, delta_ci_high=dhi,
                            retention=I / I[iref], retention_ci_low=rlo, retention_ci_high=rhi,
                            n_donors_within_2p5y=n_in_window))
    meta = dict(panel_id=lock["primary_panel"]["label"], panel_sha256=lock["primary_panel"]["sha256"], n_cpgs=len(panel),
                n_donors=len(age), cohort="matched (genotype-verified pairs)", model="OLS beta~age+sex per CpG per cell type",
                ref_age=C.REF_AGE, units="bits per CpG", interval="95% paired donor-bootstrap percentile", n_boot=C.N_BOOT,
                boot_seed=C.BOOT_SEED)
    for k, v in meta.items():
        out[k] = v
    out.to_csv(C.RES / "identity_mi_by_age.csv", index=False)
    ret = out[["age", "retention", "retention_ci_low", "retention_ci_high", "n_donors_within_2p5y"]].copy()
    ret["percent_change"] = 100 * (ret.retention - 1); ret["percent_change_ci_low"] = 100 * (ret.retention_ci_low - 1)
    ret["percent_change_ci_high"] = 100 * (ret.retention_ci_high - 1)
    for k, v in meta.items():
        ret[k] = v
    ret.to_csv(C.RES / "identity_retention_by_age.csv", index=False)

    # ---- bootstrap summary (primary contrast)
    delta = I[iold] - I[iref]; per_dec = delta / ((C.OLD_AGE - C.REF_AGE) / C.DECADE)
    bd = dB[:, iold]; bpd = bd / ((C.OLD_AGE - C.REF_AGE) / C.DECADE)
    half = C.N_BOOT // 2
    rows = []
    for name, est, bs in (("I(50)", I[iref], Bc[:, iref]), ("I(75)", I[iold], Bc[:, iold]), ("Delta I(75)-I(50)", delta, bd),
                          ("Delta I per decade", per_dec, bpd), ("R(75)", I[iold] / I[iref], rB[:, iold]),
                          ("percent change 50->75", 100 * (I[iold] / I[iref] - 1), 100 * (rB[:, iold] - 1))):
        l, h = np.percentile(bs, [2.5, 97.5]); l1, h1 = np.percentile(bs[:half], [2.5, 97.5])
        rows.append(dict(analysis="primary", quantity=name, estimate=est, boot_mean=bs.mean(), boot_sd=bs.std(ddof=1),
                         boot_bias=bs.mean() - est, bias_corrected=2 * est - bs.mean(), ci_low=l, ci_high=h,
                         ci_low_first_half=l1, ci_high_first_half=h1, n_boot=C.N_BOOT, seed=C.BOOT_SEED,
                         n_donors=len(age), n_cpgs=len(panel), units="bits/CpG" if "R(" not in name and "percent" not in name else "ratio/%"))
    bsum = pd.DataFrame(rows)
    bsum.to_csv(C.RES / "bootstrap_summary.csv", index=False)
    print(bsum[["quantity", "estimate", "ci_low", "ci_high", "boot_bias"]].to_string(), flush=True)

    # ---- per-CpG table (fitted means, slopes, HC3)
    X = ii.age_design(age, C.REF_AGE, 1, Zm); Xc = ii.age_design(age, C.REF_AGE, 1, Zc)
    def hc3_slope(Xd, Y):
        XtXi = np.linalg.inv(Xd.T @ Xd); coef = XtXi @ Xd.T @ Y
        R = Y - Xd @ coef; hdiag = np.einsum("ij,jk,ik->i", Xd, XtXi, Xd)
        W = (R / (1 - hdiag)[:, None]) ** 2
        A_ = XtXi @ Xd.T                                         # k x n
        var = (A_[1] ** 2) @ W
        return coef[1], np.sqrt(var)
    sm, sem = hc3_slope(X, bm); sc, sec = hc3_slope(Xc, bc)
    ref = pd.read_csv(C.RES / "locked_mesa_identity_cpgs.csv", index_col=0)
    per = pd.DataFrame(dict(cpg_id=panel, direction=ref.loc[panel, "direction"].to_numpy(),
                            stable_margin=ref.loc[panel, "stable_margin"].to_numpy(),
                            q_mono_loyfer=ref.loc[panel, "q_Monocyte"].to_numpy(), q_cd4_loyfer=ref.loc[panel, "q_CD4_total"].to_numpy(),
                            p_mono_50=p1[iref], p_cd4_50=p2[iref], p_mono_75=p1[iold], p_cd4_75=p2[iold],
                            mi_50=I_site[iref], mi_75=I_site[iold], delta_mi=I_site[iold] - I_site[iref],
                            slope_mono_per_decade=sm, slope_mono_se_hc3=sem, slope_cd4_per_decade=sc, slope_cd4_se_hc3=sec))
    per["mesa_diff_50"] = per.p_mono_50 - per.p_cd4_50
    per["separation_change"] = np.abs(per.p_mono_75 - per.p_cd4_75) - np.abs(per.mesa_diff_50)
    per["panel_id"] = meta["panel_id"]; per["n_donors"] = len(age)
    per.to_csv(C.RES / "identity_mi_per_cpg.csv", index=False)

    # ---- age bands (plug-in, all donors, bootstrap) and balanced subsampling
    bands = pairs.age_band.to_numpy(); labels = [b for b in lock["cohorts"]["bands"]]
    labels = sorted(pd.unique(bands), key=lambda s: int(s.split("-")[0].rstrip("+")))
    rng = np.random.default_rng(C.BALANCED_SEED)
    nmin = min((bands == b).sum() for b in labels)
    brow = []; bal_draws = {}
    for b in labels:
        idx = np.flatnonzero(bands == b)
        est = ii.band_identity_mi(bm[idx], bc[idx]).mean()
        bs = np.array([ii.band_identity_mi(bm[r], bc[r]).mean() for r in
                       (rng.choice(idx, len(idx), replace=True) for _ in range(C.N_BOOT // 2))])
        bal = np.array([ii.band_identity_mi(bm[r], bc[r]).mean() for r in
                        (rng.choice(idx, nmin, replace=False) for _ in range(C.N_BALANCED))])
        bal_draws[b] = bal
        null = []
        for _ in range(200):                                    # within-participant label swap in this band
            s = rng.random(len(idx)) < 0.5
            m_ = np.where(s[:, None], bc[idx], bm[idx]); c_ = np.where(s[:, None], bm[idx], bc[idx])
            null.append(ii.band_identity_mi(m_, c_).mean())
        brow.append(dict(age_band=b, n_donors=len(idx), mean_age=float(age[idx].mean()), identity_mi_bits_per_cpg=est,
                         ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), boot_bias=bs.mean() - est,
                         balanced_n=int(nmin), balanced_mean=bal.mean(), balanced_p2_5=np.percentile(bal, 2.5),
                         balanced_p97_5=np.percentile(bal, 97.5), label_swap_null_mean=float(np.mean(null)),
                         label_swap_null_p97_5=float(np.percentile(null, 97.5)), panel_id=meta["panel_id"],
                         n_cpgs=len(panel), units="bits per CpG"))
    bt = pd.DataFrame(brow)
    b0 = labels[0]
    for b in labels[1:]:
        d = bal_draws[b] - bal_draws[b0]
        bt.loc[bt.age_band == b, "balanced_diff_vs_youngest"] = d.mean()
        bt.loc[bt.age_band == b, "balanced_diff_p2_5"] = np.percentile(d, 2.5)
        bt.loc[bt.age_band == b, "balanced_diff_p97_5"] = np.percentile(d, 97.5)
    bt.to_csv(C.RES / "identity_mi_by_age_group.csv", index=False)
    print(bt[["age_band", "n_donors", "identity_mi_bits_per_cpg", "ci_low", "ci_high", "balanced_mean"]].to_string(), flush=True)

    # ---- permutation nulls (primary contrast)
    rng = np.random.default_rng(C.PERM_SEED)
    perm_age, perm_lab = [], []
    for _ in range(C.N_PERM):
        a = rng.permutation(age)
        Ip, *_ = curve(bm, bc, a, Zm, Zc, np.array([C.REF_AGE, C.OLD_AGE]))
        perm_age.append(Ip.mean(axis=1)[1] - Ip.mean(axis=1)[0])
        s = rng.random(len(age)) < 0.5
        m_ = np.where(s[:, None], bc, bm); c_ = np.where(s[:, None], bm, bc)
        Il, *_ = curve(m_, c_, age, Zm, Zc, np.array([C.REF_AGE, C.OLD_AGE]))
        perm_lab.append((Il.mean(axis=1)[0], Il.mean(axis=1)[1] - Il.mean(axis=1)[0]))
    perm_age = np.array(perm_age); perm_lab = np.array(perm_lab)
    p_two = (1 + np.sum(np.abs(perm_age) >= abs(delta))) / (C.N_PERM + 1)
    prow = [dict(test="age permutation (participants keep paired profiles; ages shuffled)", statistic="Delta I(75)-I(50)",
                 observed=delta, null_mean=perm_age.mean(), null_sd=perm_age.std(ddof=1), null_p2_5=np.percentile(perm_age, 2.5),
                 null_p97_5=np.percentile(perm_age, 97.5), p_two_sided=p_two, n_perm=C.N_PERM, seed=C.PERM_SEED,
                 assumption="exchangeability of recorded age across participants under no age association"),
            dict(test="within-participant identity-label swap (p=1/2 per participant)", statistic="I(50)",
                 observed=I[iref], null_mean=perm_lab[:, 0].mean(), null_sd=perm_lab[:, 0].std(ddof=1),
                 null_p2_5=np.percentile(perm_lab[:, 0], 2.5), null_p97_5=np.percentile(perm_lab[:, 0], 97.5),
                 p_two_sided=(1 + np.sum(perm_lab[:, 0] >= I[iref])) / (C.N_PERM + 1), n_perm=C.N_PERM, seed=C.PERM_SEED,
                 assumption="under no identity difference the two profiles of a participant are exchangeable"),
            dict(test="within-participant identity-label swap", statistic="Delta I(75)-I(50)", observed=delta,
                 null_mean=perm_lab[:, 1].mean(), null_sd=perm_lab[:, 1].std(ddof=1), null_p2_5=np.percentile(perm_lab[:, 1], 2.5),
                 null_p97_5=np.percentile(perm_lab[:, 1], 97.5), p_two_sided=np.nan, n_perm=C.N_PERM, seed=C.PERM_SEED,
                 assumption="null-floor Delta when identity is uninformative (bias diagnostic)")]
    pd.DataFrame(prow).to_csv(C.RES / "permutation_results.csv", index=False)
    np.save(C.RES / "_cache/perm_age_delta.npy", perm_age)
    info = dict(I50=I[iref], I75=I[iold], delta=delta, per_decade=per_dec, clipped_point=nclip, clipped_boot=bclip,
                p_age_perm=p_two, seconds=time.time() - t0)
    (C.RES / "_cache/s04_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(json.dumps(info, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
