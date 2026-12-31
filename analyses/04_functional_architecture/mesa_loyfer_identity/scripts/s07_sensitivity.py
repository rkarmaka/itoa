"""Stage 07: prespecified sensitivity analyses of the identity-MI age contrast (all are reported).

Every row: Delta = I(75) - I(50) (unless stated), per-decade change, R(75), 95% bootstrap percentile CI
(B = 1000; paired participants resampled jointly unless the analysis is unpaired). No analysis here
replaces the primary estimate; none is selected by its result.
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

from itoa.core.metrics import entropy  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402

B_SENS = 1000


def design(age, Z, degree):
    return ii.age_design(age, C.REF_AGE, degree, Z)


def means(beta, age, Z, ages, degree, w=None, eps=0.0):
    X = design(age, Z, degree)
    if w is None:
        coef = np.linalg.pinv(X) @ beta
    else:
        sw = np.sqrt(w)[:, None]; coef = np.linalg.pinv(X * sw) @ (beta * sw)
    x = (np.asarray(ages, float) - C.REF_AGE) / 10
    G = np.column_stack([np.ones_like(x)] + [x ** d for d in range(1, degree + 1)])
    return np.clip(G @ coef[: degree + 1], eps, 1 - eps)


def mi_at(bm, am, Zm, bc, ac, Zc, ages, degree=1, wm=None, wc=None, eps=0.0):
    return ii.identity_mi(means(bm, am, Zm, ages, degree, wm, eps), means(bc, ac, Zc, ages, degree, wc, eps)).mean(axis=1)


def run(name, category, bm, am, Zm, bc, ac, Zc, *, paired=True, ages=(C.REF_AGE, C.OLD_AGE), degree=1, wm=None, wc=None,
        eps=0.0, B=B_SENS, seed=C.BOOT_SEED + 100, note="", panel="identity_primary", cohort="matched"):
    t0 = time.time()
    est = mi_at(bm, am, Zm, bc, ac, Zc, ages, degree, wm, wc, eps)
    rng = np.random.default_rng(seed)
    boots = np.empty((B, len(ages)))
    nm, nc = len(am), len(ac)
    sub = lambda Z, i: None if Z is None else Z[i]
    sw = lambda w, i: None if w is None else w[i]
    for b in range(B):
        im = rng.integers(0, nm, nm)
        ic = im if paired else rng.integers(0, nc, nc)
        boots[b] = mi_at(bm[im], am[im], sub(Zm, im), bc[ic], ac[ic], sub(Zc, ic), ages, degree, sw(wm, im), sw(wc, ic), eps)
    d = est[-1] - est[0]; bd = boots[:, -1] - boots[:, 0]
    span = (ages[-1] - ages[0]) / C.DECADE
    row = dict(category=category, analysis=name, cohort=cohort, panel=panel, paired=paired, n_monocyte=nm, n_cd4=nc,
               n_cpgs=bm.shape[1], degree=degree, ref_age=ages[0], contrast_age=ages[-1], I_ref=est[0], I_contrast=est[-1],
               delta=d, delta_ci_low=np.percentile(bd, 2.5), delta_ci_high=np.percentile(bd, 97.5),
               per_decade=d / span, per_decade_ci_low=np.percentile(bd, 2.5) / span, per_decade_ci_high=np.percentile(bd, 97.5) / span,
               retention=est[-1] / est[0], retention_ci_low=np.percentile(boots[:, -1] / boots[:, 0], 2.5),
               retention_ci_high=np.percentile(boots[:, -1] / boots[:, 0], 97.5), I_ref_ci_low=np.percentile(boots[:, 0], 2.5),
               I_ref_ci_high=np.percentile(boots[:, 0], 97.5), boot_bias_delta=bd.mean() - d, n_boot=B, seed=seed,
               units="bits/CpG", note=note)
    print(f"{name:60s} I50={est[0]:.4f} d={d:+.4f} [{row['delta_ci_low']:+.4f},{row['delta_ci_high']:+.4f}] ({time.time()-t0:.0f}s)", flush=True)
    return row


def chip_dummies(chips):
    c = pd.Series(chips).astype(str)
    lv = sorted(c.unique())[1:]
    return np.column_stack([(c == l).to_numpy(float) for l in lv])


def main() -> int:
    C.verify_lock()
    P = A.panels()
    pairs = A.matched(); age = pairs.age.to_numpy(float)
    Zs_m = A.covariates(pairs, "Monocyte", "sex"); Zs_c = A.covariates(pairs, "CD4", "sex")
    rows = []
    def load(panel, frame=pairs, mk="mono", ck="cd4"):
        return A.betas(mk, frame.participant, P[panel]), A.betas(ck, frame.participant, P[panel])
    bm, bc = load("identity_primary")

    # 0. primary reproduced at B = 1000 with the sensitivity machinery
    rows.append(run("primary (reproduced, B=1000)", "reference", bm, age, Zs_m, bc, age, Zs_c))
    # 1. model / covariates
    rows.append(run("age only (unadjusted)", "covariates", bm, age, None, bc, age, None))
    rows.append(run("fully adjusted (sex + contamination scores + racegendersite)", "covariates", bm, age,
                    A.covariates(pairs, "Monocyte", "full"), bc, age, A.covariates(pairs, "CD4", "full")))
    rows.append(run("chip fixed effects within series (batch-adjusted)", "batch", bm, age,
                    np.column_stack([Zs_m, chip_dummies(pairs.chip_mono)]), bc, age, np.column_stack([Zs_c, chip_dummies(pairs.chip_cd4)])))
    rows.append(run("quadratic age model", "age model", bm, age, Zs_m, bc, age, Zs_c, degree=2))
    # 2. reference / contrast ages and sparse ages
    for a0 in C.ALT_REF_AGES:
        rows.append(run(f"reference age {a0}", "reference age", bm, age, Zs_m, bc, age, Zs_c, ages=(a0, C.OLD_AGE)))
    rows.append(run("contrast 50 -> 70", "sparse ages", bm, age, Zs_m, bc, age, Zs_c, ages=(C.REF_AGE, 70.0)))
    keep = age <= 74
    rows.append(run("exclude recorded age >= 75; contrast 50 -> 70", "sparse ages", bm[keep], age[keep], Zs_m[keep], bc[keep],
                    age[keep], Zs_c[keep], ages=(C.REF_AGE, 70.0)))
    # 3. equal band weights (age-balanced reweighting)
    band = pairs.age_band.to_numpy(); w = np.array([1.0 / (band == b).sum() for b in band])
    rows.append(run("equal total weight per age band (weighted OLS)", "balanced sizes", bm, age, Zs_m, bc, age, Zs_c, wm=w, wc=w))
    # 4. sex-stratified
    for sx, lab in ((1.0, "female"), (0.0, "male")):
        s = pairs.female.to_numpy() == sx
        rows.append(run(f"{lab} only", "sex-stratified", bm[s], age[s], None, bc[s], age[s], None, cohort=f"matched {lab}"))
    # 5. composition / purity
    s = (pairs.cd4_mono <= pairs.cd4_mono.quantile(0.9)) & (pairs.mono_tcell <= pairs.mono_tcell.quantile(0.9))
    s = s.to_numpy()
    rows.append(run("exclude top-decile contamination (CD4 'mono' or monocyte 'tcell' score)", "purity", bm[s], age[s], Zs_m[s],
                    bc[s], age[s], Zs_c[s]))
    # 6. clipping of fitted probabilities
    for eps in C.CLIP_SENSITIVITY:
        rows.append(run(f"fitted probabilities clipped to [{eps:g}, 1-{eps:g}]", "clipping", bm, age, Zs_m, bc, age, Zs_c, eps=eps, B=200))
    # 7. panels
    for pn, cat in [("identity_top100", "panel size"), ("identity_top500", "panel size"), ("identity_top1000", "panel size"),
                    ("identity_top5000", "panel size"), ("identity_high_confidence_margin050", "high-confidence"),
                    ("identity_total_cd4_only_rule", "CD4 reference"), ("identity_ref_CD4_naive", "CD4 reference"),
                    ("identity_ref_CD4_central_memory", "CD4 reference"), ("identity_ref_CD4_effector_memory", "CD4 reference"),
                    ("identity_ref_CD4_pooled_subtypes", "CD4 reference"), ("subtype_variable_identity", "CD4 subtype-variable CpGs"),
                    ("existing_locked_monocyte_panel", "existing panel"), ("identity_relaxed_coverage5", "platform coverage"),
                    ("identity_primary_on_EPIC", "platform coverage"), ("loyfer_invariant_sizematched", "control panel"),
                    ("loyfer_invariant_all", "control panel")]:
        m_, c_ = load(pn)
        rows.append(run(pn, cat, m_, age, Zs_m, c_, age, Zs_c, panel=pn))
    for r in range(C.N_RANDOM_PANELS):
        m_, c_ = load(f"random_{r:02d}")
        rows.append(run(f"random_{r:02d}", "random control panel", m_, age, Zs_m, c_, age, Zs_c, panel=f"random_{r:02d}", B=200))
    # 8. all claimed pairs (matching rule not applied)
    ap = A.all_pairs()
    m_, c_ = load("identity_primary", ap)
    rows.append(run("all 214 claimed pairs (no genotype/sex rule)", "matching", m_, ap.age.to_numpy(float), ap.female.to_numpy(float)[:, None],
                    c_, ap.age.to_numpy(float), ap.female.to_numpy(float)[:, None], cohort="all claimed pairs"))
    # 9. unpaired: all eligible monocytes (age 45-79) vs all CD4
    mono = A.monocytes(); mono = mono[mono.age <= 79].reset_index(drop=True); cd4 = A.cd4_all()
    m_ = A.betas("mono", mono.participant, P["identity_primary"]); c_ = A.betas("cd4", cd4.participant, P["identity_primary"])
    rows.append(run("unpaired: all eligible monocytes (45-79) vs all CD4", "unpaired", m_, mono.age.to_numpy(float),
                    mono.female.to_numpy(float)[:, None], c_, cd4.age.to_numpy(float), cd4.female.to_numpy(float)[:, None],
                    paired=False, cohort="unpaired"))
    # 10. normalization: raw-intensity betas (no quantile normalization), matched cohort
    try:
        m_ = A.betas("mono_raw", pairs.participant, P["identity_primary"]); c_ = A.betas("cd4_raw", pairs.participant, P["identity_primary"])
        rows.append(run("raw-intensity beta M/(M+U+100), no normalization", "normalization", m_, age, Zs_m, c_, age, Zs_c,
                        cohort="matched (raw intensities)"))
    except ValueError as e:
        rows.append(dict(category="normalization", analysis="raw-intensity beta", note=f"not run: {e}"))
    sens = pd.DataFrame(rows)
    sens.to_csv(C.RES / "sensitivity_analysis.csv", index=False)

    # ---- influence and finite-sample diagnostics
    est = mi_at(bm, age, Zs_m, bc, age, Zs_c, (C.REF_AGE, C.OLD_AGE)); d0 = est[1] - est[0]
    loo = []
    for i in range(len(age)):
        k = np.arange(len(age)) != i
        e = mi_at(bm[k], age[k], Zs_m[k], bc[k], age[k], Zs_c[k], (C.REF_AGE, C.OLD_AGE))
        loo.append(dict(donor_code=pairs.donor_code[i], age=age[i], delta_without=e[1] - e[0], change=(e[1] - e[0]) - d0))
    loo = pd.DataFrame(loo)
    n = len(loo); jk_se = np.sqrt((n - 1) / n * ((loo.delta_without - loo.delta_without.mean()) ** 2).sum())
    loo.to_csv(C.RES / "influence_leave_one_out.csv", index=False)
    rng = np.random.default_rng(C.BALANCED_SEED + 1)
    nd = []
    for m in (25, 50, 100, 150, len(age)):
        vals = []
        for _ in range(100 if m < len(age) else 1):
            s = rng.choice(len(age), m, replace=False)
            vals.append(mi_at(bm[s], age[s], Zs_m[s], bc[s], age[s], Zs_c[s], (C.REF_AGE, C.OLD_AGE)))
        vals = np.array(vals)
        nd.append(dict(n_participants=m, mean_I50=vals[:, 0].mean(), sd_I50=vals[:, 0].std(), mean_delta=(vals[:, 1] - vals[:, 0]).mean(),
                       sd_delta=(vals[:, 1] - vals[:, 0]).std(), draws=len(vals)))
    nd = pd.DataFrame(nd); nd.to_csv(C.RES / "finite_sample_subsampling.csv", index=False)
    diag = dict(jackknife_se_delta=float(jk_se), max_abs_loo_change=float(loo.change.abs().max()),
                most_influential=loo.loc[loo.change.abs().idxmax()].to_dict())
    (C.RES / "_cache/s07_diag.json").write_text(json.dumps(diag, indent=2, default=str))
    print(json.dumps(diag, indent=2, default=str)); print(nd.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
