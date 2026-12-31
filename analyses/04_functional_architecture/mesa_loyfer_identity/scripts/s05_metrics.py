"""Stage 05: residual dispersion ('noise'), reference mismatch, entropy and cross-entropy across age.

Cohorts: matched monocytes and matched CD4 (211 participants), all eligible monocytes (1,200).
Panels: locked identity panel and the fixed random background panel (20,000 CpGs).
All donor-level slopes: OLS metric ~ (age - 50)/10 + inferred sex; HC3 95% CI and donor-bootstrap
95% percentile CI. Paired monocyte-minus-CD4 slope differences use the paired bootstrap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data_access as A  # noqa: E402

from itoa.core.metrics import entropy  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402

UNITS = dict(residual_power="squared beta", L_N_dB="dB re 45-54 mean", D_loyfer="squared beta", D_young="squared beta",
             entropy_bits="bits/CpG", ce_forward_bits="bits/CpG", kl_forward_bits="bits/CpG", kl_reverse_bits="bits/CpG",
             binary_error="probability", binary_ce_bits="bits/CpG", mean_beta="beta")


def hc3(X, y):
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y
    r = y - X @ b; h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    A_ = XtXi @ X.T
    se = np.sqrt((A_ ** 2) @ ((r / (1 - h)) ** 2))
    return b, se


def slope_table(df, metrics, label, rng, n_boot=C.N_BOOT):
    X = ii.age_design(df.age.to_numpy(float), C.REF_AGE, 1, df.female.to_numpy(float))
    rows = []
    n = len(df)
    idx_b = [rng.integers(0, n, n) for _ in range(n_boot)]
    for m in metrics:
        y = df[m].to_numpy(float)
        if not np.isfinite(y).all():
            continue
        b, se = hc3(X, y)
        bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0][1] for i in idx_b])
        rows.append(dict(**label, metric=m, units=UNITS.get(m, ""), estimate_per_decade=b[1], hc3_se=se[1],
                         hc3_ci_low=b[1] - 1.96 * se[1], hc3_ci_high=b[1] + 1.96 * se[1],
                         boot_ci_low=np.percentile(bs, 2.5), boot_ci_high=np.percentile(bs, 97.5), n_donors=n,
                         value_at_50=b[0], relative_change_per_decade=b[1] / b[0] if b[0] != 0 else np.nan,
                         model="OLS metric ~ (age-50)/10 + inferred sex", n_boot=n_boot))
    return rows


def main() -> int:
    lock = C.verify_lock()
    P = A.panels()
    refall = pd.read_csv(C.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    pairs = A.matched(); mono = A.monocytes()
    cohorts = [("matched", "Monocyte", "mono", pairs), ("matched", "CD4", "cd4", pairs), ("all_monocytes", "Monocyte", "mono", mono)]
    rng = np.random.default_rng(C.BOOT_SEED + 1)
    donor_rows, slope_rows, decomp_rows, band_rows, clip_rows, info_rows = [], [], [], [], [], []
    for panel in ["identity_primary", "background"]:
        probes = P[panel]
        for cohort, cell, key, df in cohorts:
            print(panel, cohort, cell, flush=True)
            b = A.betas(key, df.participant, probes)
            age = df.age.to_numpy(float); fem = df.female.to_numpy(float)
            q = refall.loc[probes, "q_Monocyte" if cell == "Monocyte" else "q_CD4_total"].to_numpy(float)
            band = df.age_band.to_numpy() if "age_band" in df else df["age_band"].to_numpy()
            X = ii.age_design(age, C.REF_AGE, 1, fem)
            N = ii.residual_power(ii.loo_residuals(X, b))
            refm = (age >= C.REF_BAND[0]) & (age <= C.REF_BAND[1])
            LN = ii.db(N, N[refm].mean())
            # same-platform young reference (leave-one-out for reference-band donors)
            s_ref = b[refm].sum(axis=0); n_ref = refm.sum()
            Dy = np.empty(len(age))
            for i in range(len(age)):
                m_ref = (s_ref - b[i]) / (n_ref - 1) if refm[i] else s_ref / n_ref
                Dy[i] = np.mean((b[i] - m_ref) ** 2)
            ce = ii.cross_entropy_terms(q, b, eps=None)
            ce_r = ii.cross_entropy_terms(q, b, eps=C.CLIP_EPS)
            near = (q <= 0.15) | (q >= 0.85)
            y = (q[near] >= 0.5).astype(float)
            be, bce_ = ii.binary_reference_ce(b[:, near], y)
            d = pd.DataFrame(dict(donor_code=df.donor_code, cohort=cohort, cell_type=cell, panel=panel, n_cpgs=len(probes),
                                  age=age, female=fem, age_band=band, residual_power=N, L_N_dB=LN,
                                  D_loyfer=ii.mismatch(b, q), D_young=Dy, entropy_bits=ii.donor_entropy(b),
                                  ce_forward_bits=ce["ce"], kl_forward_bits=ce["kl_forward"], kl_reverse_bits=ce_r["kl_reverse"],
                                  binary_error=be, binary_ce_bits=bce_, n_binary_cpgs=int(near.sum()), mean_beta=b.mean(axis=1)))
            donor_rows.append(d)
            info_rows.append(dict(panel=panel, cohort=cohort, cell_type=cell, reference_entropy_bits=ce["reference_entropy"],
                                  ce_identity_max_err=ce["max_abs_identity_error"], clipped_beta_forward=ce["clipped_beta"],
                                  clipped_reference_reverse=ce_r["clipped_reference"], n_binary_cpgs=int(near.sum()),
                                  N_ref_mean=float(N[refm].mean()), n_ref_band=int(refm.sum())))
            label = dict(panel=panel, cohort=cohort, cell_type=cell, n_cpgs=len(probes))
            slope_rows += slope_table(d, ["residual_power", "L_N_dB", "D_loyfer", "D_young", "entropy_bits", "ce_forward_bits",
                                          "kl_forward_bits", "kl_reverse_bits", "binary_error", "binary_ce_bits", "mean_beta"],
                                      label, rng)
            # fitted residual-power curve and L_N(a) on the grid
            coefN = np.linalg.lstsq(X, N, rcond=None)[0]
            for a in np.arange(45, 76, 5):
                Na = coefN[0] + coefN[1] * (a - C.REF_AGE) / 10
                band_rows.append(dict(**label, kind="fitted residual power", age=a, value=Na,
                                      L_N_dB_fitted=10 * np.log10(Na / coefN[0]) if Na > 0 else np.nan))
            # clip sensitivity for reverse KL
            for eps in C.CLIP_SENSITIVITY:
                kr = ii.cross_entropy_terms(q, b, eps=eps)
                yv = kr["kl_reverse"]; bb, se = hc3(X, yv)
                clip_rows.append(dict(**label, eps=eps, clipped_reference_values=kr["clipped_reference"],
                                      kl_reverse_mean=float(yv.mean()), slope_per_decade=bb[1], hc3_ci_low=bb[1] - 1.96 * se[1],
                                      hc3_ci_high=bb[1] + 1.96 * se[1]))
            # band decomposition and within-band entropy/sample information
            labels = sorted(pd.unique(band), key=lambda s: int(str(s).split("-")[0].rstrip("+")))
            nmin = min((band == l).sum() for l in labels)
            for l in labels:
                ix = np.flatnonzero(band == l)
                for refname, qq in (("Loyfer", q), ("MESA 45-54 mean", b[refm].mean(axis=0))):
                    dec = ii.mismatch_decomposition(b[ix], qq)
                    decomp_rows.append(dict(**label, age_band=l, n_donors=len(ix), reference=refname, total=dec["total"].mean(),
                                            systematic=dec["systematic"].mean(), dispersion=dec["dispersion"].mean(),
                                            dispersion_share=dec["dispersion"].mean() / dec["total"].mean(),
                                            identity_max_abs_error=dec["max_abs_identity_error"], units="squared beta"))
                si = ii.sample_information(b[ix])
                bal = [ii.sample_information(b[rng.choice(ix, nmin, replace=False)]) for _ in range(C.N_BALANCED // 4)]
                band_rows.append(dict(**label, kind="band entropy", age=l, n_donors=len(ix), mean_age=float(age[ix].mean()),
                                      donor_entropy_mean=float(ii.donor_entropy(b[ix]).mean()),
                                      pooled_entropy=si["pooled_entropy"], sample_information_bits=si["sample_information"],
                                      balanced_n=int(nmin), balanced_sample_information=float(np.mean([x["sample_information"] for x in bal])),
                                      balanced_pooled_entropy=float(np.mean([x["pooled_entropy"] for x in bal])),
                                      residual_power_mean=float(N[ix].mean()), L_N_dB_mean=float(LN[ix].mean()),
                                      D_loyfer_mean=float(d.D_loyfer.to_numpy()[ix].mean()),
                                      D_young_mean=float(Dy[ix].mean())))
    donors = pd.concat(donor_rows, ignore_index=True)
    # paired monocyte - CD4 slope differences (matched cohort)
    diff_rows = []
    for panel in ["identity_primary", "background"]:
        dm = donors[(donors.panel == panel) & (donors.cohort == "matched")]
        a = dm[dm.cell_type == "Monocyte"].set_index("donor_code"); c = dm[dm.cell_type == "CD4"].set_index("donor_code").loc[a.index]
        X = ii.age_design(a.age.to_numpy(float), C.REF_AGE, 1, a.female.to_numpy(float))
        n = len(a); idx_b = [rng.integers(0, n, n) for _ in range(C.N_BOOT)]
        for m in ["residual_power", "L_N_dB", "D_loyfer", "D_young", "entropy_bits", "ce_forward_bits", "kl_forward_bits"]:
            y = a[m].to_numpy(float) - c[m].to_numpy(float)
            bb, se = hc3(X, y)
            bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0][1] for i in idx_b])
            diff_rows.append(dict(panel=panel, cohort="matched", cell_type="Monocyte minus CD4 (paired)", n_cpgs=len(P[panel]),
                                  metric=m, units=UNITS.get(m, ""), estimate_per_decade=bb[1], hc3_se=se[1],
                                  hc3_ci_low=bb[1] - 1.96 * se[1], hc3_ci_high=bb[1] + 1.96 * se[1],
                                  boot_ci_low=np.percentile(bs, 2.5), boot_ci_high=np.percentile(bs, 97.5), n_donors=n,
                                  value_at_50=bb[0], model="paired difference ~ (age-50)/10 + sex", n_boot=C.N_BOOT))
    slopes = pd.DataFrame(slope_rows + diff_rows)
    donors.to_csv(C.RES / "donor_metrics.csv", index=False)
    bands = pd.DataFrame(band_rows)
    noise = pd.concat([slopes[slopes.metric.isin(["residual_power", "L_N_dB"])].assign(kind="slope"),
                       bands[bands.kind == "fitted residual power"],
                       bands[bands.kind == "band entropy"][["panel", "cohort", "cell_type", "n_cpgs", "kind", "age", "n_donors",
                                                            "mean_age", "residual_power_mean", "L_N_dB_mean"]]], ignore_index=True)
    noise["definition"] = ("N_i = mean_j r_ij^2, r = leave-one-out OLS residual of beta ~ age + sex within cell type and cohort; "
                           "L_N = 10 log10(N / mean N of recorded age 45-54). Between-donor residual dispersion, not intracellular noise.")
    noise.to_csv(C.RES / "noise_by_age.csv", index=False)
    ent = pd.concat([slopes[slopes.metric.isin(["entropy_bits"])].assign(kind="slope"),
                     bands[bands.kind == "band entropy"][["panel", "cohort", "cell_type", "n_cpgs", "kind", "age", "n_donors", "mean_age",
                                                         "donor_entropy_mean", "pooled_entropy", "sample_information_bits", "balanced_n",
                                                         "balanced_sample_information", "balanced_pooled_entropy"]]], ignore_index=True)
    ent.to_csv(C.RES / "entropy_by_age.csv", index=False)
    cex = pd.concat([slopes[slopes.metric.isin(["ce_forward_bits", "kl_forward_bits", "kl_reverse_bits", "binary_error", "binary_ce_bits"])]
                     .assign(kind="slope"), pd.DataFrame(clip_rows).assign(kind="reverse KL clip sensitivity"),
                     pd.DataFrame(info_rows).assign(kind="reference entropy and clipping")], ignore_index=True)
    cex["direction"] = "CE(q, beta) = H(q) + KL(q || beta); q = Loyfer reference of the donor's cell type; reverse = KL(beta || clip(q))"
    cex.to_csv(C.RES / "cross_entropy_by_age.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(C.RES / "mismatch_decomposition.csv", index=False)
    slopes.to_csv(C.RES / "_cache/metric_slopes.csv", index=False)
    # platform transfer (age-blind): MESA cell-type difference at reference band vs Loyfer direction
    pr = P["identity_primary"]; ref = refall.loc[pr]
    refm = (pairs.age >= C.REF_BAND[0]) & (pairs.age <= C.REF_BAND[1])
    bm = A.betas("mono", pairs.participant[refm], pr).mean(0); bc = A.betas("cd4", pairs.participant[refm], pr).mean(0)
    dl = (ref.q_Monocyte - ref.q_CD4_total).to_numpy(); dmz = bm - bc
    pt = dict(n_cpgs=len(pr), sign_agreement=float(np.mean(np.sign(dl) == np.sign(dmz))), pearson_r=float(np.corrcoef(dl, dmz)[0, 1]),
              mean_abs_diff_loyfer=float(np.abs(dl).mean()), mean_abs_diff_mesa=float(np.abs(dmz).mean()),
              slope_mesa_on_loyfer=float(np.polyfit(dl, dmz, 1)[0]), mesa_mono_minus_loyfer_mean=float((bm - ref.q_Monocyte).mean()),
              mesa_cd4_minus_loyfer_mean=float((bc - ref.q_CD4_total).mean()), n_donors_ref_band=int(refm.sum()))
    inv = P["loyfer_invariant_all"]; ri = refall.loc[inv]
    bmi = A.betas("mono", pairs.participant[refm], inv).mean(0); bci = A.betas("cd4", pairs.participant[refm], inv).mean(0)
    pt.update(invariant_n=len(inv), invariant_mean_abs_mesa_diff=float(np.abs(bmi - bci).mean()),
              invariant_mesa_mi_bits=float(ii.identity_mi(bmi, bci).mean()),
              invariant_loyfer_mi_bits=float(ii.identity_mi(ri.q_Monocyte, ri.q_CD4_total).mean()))
    pd.DataFrame([pt]).to_csv(C.RES / "platform_transfer.csv", index=False)
    print(json.dumps(pt, indent=2))
    key = slopes[(slopes.metric.isin(["residual_power", "L_N_dB", "D_loyfer", "D_young", "entropy_bits", "kl_forward_bits"]))]
    print(key[["panel", "cohort", "cell_type", "metric", "estimate_per_decade", "boot_ci_low", "boot_ci_high"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
