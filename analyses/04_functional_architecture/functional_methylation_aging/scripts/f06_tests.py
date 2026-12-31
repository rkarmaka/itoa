"""Stage f06: contrasts, intervals, multiplicity, power, identity information, Q7 and Q9 from the f05 caches.

Usage: f06_tests.py [--tags tag1 tag2 ...]   (default: every results/<tag>/info.json present)

Per tag (cohort_beta_variant), per cell type:
  contrasts.csv       category (matched-treated subset) minus matched controls, per matching specification and metric:
                      S2 (noise-corrected mean squared age effect; pivot intervals), signed slope, mean |b| (descriptive),
                      relative dispersion slope, donor-level slopes (L_N dB, KL vs younger reference, BCE vs Loyfer,
                      entropy, population entropy, Jensen gap, lineage margin), toward-other-lineage drift (identity)
  categories.csv      each category's own statistics (unmatched) with intervals
  identity_mi.csv     I(50), I(75), dI, relative change, category minus joint controls (paired cohort)
  q7.csv              lineage-information coefficients (models M1-M3) for S2 and relative dispersion slope; M3 partials
  interactions.csv    monocyte minus CD4 contrast (paired cohort; same donor draws)
results/statistical_tests.csv: every test of the primary tags with family, Holm and BH adjustment, MDD.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

from itoa.statistics import category_aging as ca  # noqa: E402

PRIMARY_TAGS = ["paired_normalized_primary", "monocyte_normalized_primary"]
DONOR_METRICS = ["L_N_dB", "kl_young", "bce_loyfer_own", "entropy", "lineage_margin", "mean_beta"]
Z975 = stats.norm.ppf(0.975)


def pct(est, reps):
    """Percentile summary for statistics whose replicates are centred on the estimate."""
    s = ca.bootstrap_summary(est, reps)
    return dict(estimate=est, se=s["se"], ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], p=s["p"], bias=s["bias"])


def pivot(est, dev, pp=None):
    """Pivot summary from deviations D* (bootstrap-world estimate minus bootstrap-world truth).

    For noise-corrected squared slopes the bootstrap variance exceeds the sampling variance by 4 Var(sum w d d') (d, d'
    two independent replicate deviations; Gaussian approximation). When ``pp`` (values of sum w d d' over replicate
    pairs) is given, the deviations are rescaled by sqrt(1 - 4 Var(pp) / Var(D*)) before the quantiles are taken
    (uncorrected if the correction would remove >= 90% of the variance). se_uncorrected is reported alongside.
    """
    d = np.asarray(dev, dtype=np.float64); d = d[np.isfinite(d)]
    v = float(d.var(ddof=1)); factor = 1.0
    if pp is not None:
        infl = 4 * float(np.var(np.asarray(pp, dtype=np.float64), ddof=1))
        if v > 0 and infl < 0.9 * v:
            factor = float(np.sqrt(1 - infl / v))
    dc = d.mean() + (d - d.mean()) * factor
    lo, hi = np.quantile(dc, [0.025, 0.975]); se = float(np.sqrt(v) * factor)
    return dict(estimate=est, se=se, ci_lo=float(est - hi), ci_hi=float(est - lo),
                p=float(2 * stats.norm.sf(abs(est) / se)) if se > 0 else np.nan, bias=float(d.mean()),
                se_uncorrected=float(np.sqrt(v)), variance_factor=factor ** 2)


def load(tag):
    z = np.load(F.CACHE / f"{tag}.npz", allow_pickle=False)
    names = json.loads(str(z["names_json"]))
    pt = pd.read_csv(F.RES / tag / "category_point.csv")
    sl = pd.read_csv(F.RES / tag / "donor_metric_slopes_point.csv")
    info = json.loads((F.RES / tag / "info.json").read_text())
    return z, names, pt, sl, info


def metric_reps(z, sl):
    """dict (cell, metric, column) -> (point slope, replicate slopes)."""
    out = {}
    keys = pd.DataFrame(json.loads(str(z["metric_keys_json"])), columns=["cell_type", "metric", "column"])
    pts = sl.set_index(["cell_type", "metric", "column"]).slope_per_decade
    for c in keys.cell_type.unique():
        M = z[f"{c}|metric_slopes"].astype(np.float64)
        sub = keys[keys.cell_type == c].reset_index(drop=True)
        for i, r in sub.iterrows():
            out[(c, r.metric, r.column)] = (float(pts.loc[(c, r.metric, r.column)]), M[:, i])
    if "kl_slopes" in z.files:
        kk = pd.DataFrame(json.loads(str(z["kl_keys_json"])), columns=["cell_type", "metric", "column"])
        for i, r in kk.iterrows():
            key = (r.cell_type, "kl_young", r.column.replace("klcat::", "cat::"))
            out[key] = (float(pts.loc[(r.cell_type, "kl_young", r.column)]), z["kl_slopes"][:, i])
    return out


def analyze(tag: str) -> dict:
    z, names, pt, sl, info = load(tag)
    cells = list(names)
    P = pt.set_index(["cell_type", "column"])
    MR = metric_reps(z, sl)
    con, cats_rows, inter_rows, q7_rows, dev_store = [], [], [], [], {}
    for c in cells:
        ix = {nm: i for i, nm in enumerate(names[c])}
        A = {k: z[f"{c}|{k}"] for k in ("sb", "sb2", "sab", "den2", "tb", "tb2", "pb", "pb2", "pv", "g", "h50", "h75",
                                         "pp", "pp2")}
        half = A["pp"].shape[0]

        def col_stats(nm):
            i = ix[nm]; r = P.loc[(c, nm)]
            s2dev = A["sb2"][:, i] - 2 * r.mean_v - r.S2
            s2dev2 = (A["tb2"][:, i] - 2 * A["pv"][:, i]) / A["den2"][:, i] - r.S2
            sgn2 = A["tb"][:, i] / A["den2"][:, i]
            pp = A["pp"][:, i]; pp2 = A["pp2"][:, i] / A["den2"][0:2 * half:2, i]
            hslope = (A["h75"][:, i] - A["h50"][:, i]) / ((F.OLD_AGE - F.REF_AGE) / F.DECADE)
            return dict(r=r, s2dev=s2dev, s2dev2=s2dev2, pp=pp, pp2=pp2, sgn=A["sb"][:, i], sgn2=sgn2, ab=A["sab"][:, i], g=A["g"][:, i],
                        hslope=hslope, hslope_pt=(r.hpop75 - r.hpop50) / 2.5)
        # ---- each category's own statistics (unmatched)
        for nm in names[c]:
            if not nm.startswith("cat::"):
                continue
            s = col_stats(nm); r = s["r"]
            row = dict(cell_type=c, category=nm[5:], n_cpg=int(r.n_cpg), frac_hyper_fdr=r.frac_hyper_fdr,
                       frac_hypo_fdr=r.frac_hypo_fdr, frac_positive=r.frac_positive, mean_fitted_50=r.mean_fitted_50,
                       mean_fitted_75=r.mean_fitted_75, mean_se=r.mean_se)
            for lab, d in (("signed", pct(r.mean_slope, s["sgn"])), ("S2", pivot(r.S2, s["s2dev"], s["pp"])),
                           ("abs", pct(r.mean_abs_slope, s["ab"])), ("reldisp", pct(r.mean_rel_dispersion_slope, s["g"])),
                           ("hpop_slope", pct(s["hslope_pt"], s["hslope"]))):
                row.update({f"{lab}_{k}": v for k, v in d.items() if k in ("estimate", "ci_lo", "ci_hi", "se")})
            row["rms_true"] = float(ca.rms_from_mean_square(r.S2))
            row["rms_ci_lo"] = float(ca.rms_from_mean_square(row["S2_ci_lo"])); row["rms_ci_hi"] = float(ca.rms_from_mean_square(row["S2_ci_hi"]))
            row["change_50_75"] = 2.5 * r.mean_slope
            for met in DONOR_METRICS:
                key = (c, met, nm)
                if key in MR:
                    d = pct(*MR[key])
                    row.update({f"{met}_slope": d["estimate"], f"{met}_ci_lo": d["ci_lo"], f"{met}_ci_hi": d["ci_hi"]})
                    lev = sl[(sl.cell_type == c) & (sl.metric == met) & (sl.column == (nm if met != "kl_young" else "kl" + nm))]
                    if len(lev):
                        row[f"{met}_at_50"] = float(lev.value_at_50.iloc[0])
            if (c, "entropy", nm) in MR:
                pe, re_ = MR[(c, "entropy", nm)]
                d = pct(s["hslope_pt"] - pe, s["hslope"] - re_)
                row.update(jensen_gap_slope=d["estimate"], jensen_gap_ci_lo=d["ci_lo"], jensen_gap_ci_hi=d["ci_hi"])
            cats_rows.append(row)
        # ---- matched contrasts
        for nm in names[c]:
            if not nm.startswith("mt::"):
                continue
            _, cat, spec = nm.split("::")
            cn = f"ctl::{cat}::{spec}"
            if cn not in ix:
                continue
            a, b = col_stats(nm), col_stats(cn)
            base = dict(cell_type=c, category=cat, spec=spec, n_matched=int(a["r"].n_cpg), n_controls=int(b["r"].n_cpg))
            ests = {
                "S2": (pivot(a["r"].S2 - b["r"].S2, a["s2dev"] - b["s2dev"], a["pp"] - b["pp"]),
                       pivot(a["r"].S2 - b["r"].S2, a["s2dev2"] - b["s2dev2"], a["pp2"] - b["pp2"]), a["r"].S2, b["r"].S2),
                "signed_slope": (pct(a["r"].mean_slope - b["r"].mean_slope, a["sgn"] - b["sgn"]),
                                 pct(a["r"].mean_slope - b["r"].mean_slope, a["sgn2"] - b["sgn2"]), a["r"].mean_slope, b["r"].mean_slope),
                "abs_slope": (pct(a["r"].mean_abs_slope - b["r"].mean_abs_slope, a["ab"] - b["ab"]), None,
                              a["r"].mean_abs_slope, b["r"].mean_abs_slope),
                "rel_dispersion_slope": (pct(a["r"].mean_rel_dispersion_slope - b["r"].mean_rel_dispersion_slope, a["g"] - b["g"]),
                                         None, a["r"].mean_rel_dispersion_slope, b["r"].mean_rel_dispersion_slope),
                "hpop_slope": (pct(a["hslope_pt"] - b["hslope_pt"], a["hslope"] - b["hslope"]), None, a["hslope_pt"], b["hslope_pt"]),
            }
            if spec in ("primary", "samesample"):
                dev_store[(c, cat, "S2")] = (a["r"].S2 - b["r"].S2, a["s2dev"] - b["s2dev"], a["pp"] - b["pp"])
            for met in DONOR_METRICS:
                ka, kb = (c, met, nm), (c, met, cn)
                if met == "kl_young":
                    ka, kb = (c, met, nm), (c, met, cn)
                if ka in MR and kb in MR:
                    ests[met] = (pct(MR[ka][0] - MR[kb][0], MR[ka][1] - MR[kb][1]), None, MR[ka][0], MR[kb][0])
                    if spec in ("primary", "samesample"):
                        dev_store[(c, cat, met)] = (MR[ka][0] - MR[kb][0], MR[ka][1] - MR[kb][1], None)
            if (c, "entropy", nm) in MR and (c, "entropy", cn) in MR:
                ja = a["hslope"] - MR[(c, "entropy", nm)][1]; jb = b["hslope"] - MR[(c, "entropy", cn)][1]
                jpa = a["hslope_pt"] - MR[(c, "entropy", nm)][0]; jpb = b["hslope_pt"] - MR[(c, "entropy", cn)][0]
                ests["jensen_gap_slope"] = (pct(jpa - jpb, ja - jb), None, jpa, jpb)
            if spec in ("primary", "samesample"):
                dev_store[(c, cat, "signed_slope")] = (a["r"].mean_slope - b["r"].mean_slope, a["sgn"] - b["sgn"], None)
            for met, (d, d2, va, vb) in ests.items():
                row = dict(base, metric=met, estimate=d["estimate"], se=d["se"], ci_lo=d["ci_lo"], ci_hi=d["ci_hi"], p=d["p"],
                           se_uncorrected=d.get("se_uncorrected", np.nan),
                           bias=d["bias"], category_value=va, control_value=vb,
                           ci2_lo=d2["ci_lo"] if d2 else np.nan, ci2_hi=d2["ci_hi"] if d2 else np.nan,
                           mdd80=float(ca.minimum_detectable_difference(d["se"])))
                con.append(row)
        # toward-other-lineage drift (identity, primary matching)
        tn = json.loads(str(z["tnames_json"]))[c]
        tw = z[f"{c}|tow"]; twp = z[f"{c}|pt_tow"]
        tow_spec = "samesample" if tag.endswith("samesample") else "primary"
        for cat in ("ID_published", "ID_locked"):
            i, j = tn.index(f"tow::{cat}"), tn.index(f"towctl::{cat}")
            d = pct(twp[i] - twp[j], tw[:, i] - tw[:, j])
            con.append(dict(cell_type=c, category=cat, spec=tow_spec, metric="toward_other_lineage", estimate=d["estimate"],
                            se=d["se"], ci_lo=d["ci_lo"], ci_hi=d["ci_hi"], p=d["p"], bias=d["bias"], category_value=twp[i],
                            control_value=twp[j], mdd80=float(ca.minimum_detectable_difference(d["se"]))))
        # Q7
        labels = json.loads(str(z["q7_labels_json"]))[c]
        q7b, q7bp, q7c, q7pp = z[f"{c}|q7b"], z[f"{c}|q7b_pt"], z[f"{c}|q7b_dev_center"], z[f"{c}|q7pp"]
        q7g, q7gp = z[f"{c}|q7g"], z[f"{c}|q7g_pt"]
        for k, lab in enumerate(labels):
            d = pivot(float(q7bp[k]), q7b[:, k] - q7c[k], q7pp[:, k])
            q7_rows.append(dict(cell_type=c, term=lab, response="S2 (b^2 - v)", **d))
            d = pct(float(q7gp[k]), q7g[:, k])
            q7_rows.append(dict(cell_type=c, term=lab, response="relative dispersion slope", **d))
    con = pd.DataFrame(con)
    # ---- category x cell-type interaction (paired; same donor draws)
    if len(cells) == 2:
        for (c, cat, met), (est, dev, pp) in dev_store.items():
            if c != "Monocyte" or ("CD4", cat, met) not in dev_store:
                continue
            e2, d2, pp2_ = dev_store[("CD4", cat, met)]
            d = pivot(est - e2, dev - d2, pp - pp2_) if met == "S2" else pct(est - e2, dev - d2)
            inter_rows.append(dict(category=cat, metric=met, monocyte=est, cd4=e2, **d))
    out = F.RES / tag
    con.to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(cats_rows).to_csv(out / "categories.csv", index=False)
    pd.DataFrame(q7_rows).to_csv(out / "q7.csv", index=False)
    if inter_rows:
        pd.DataFrame(inter_rows).to_csv(out / "interactions.csv", index=False)
    # ---- identity information (paired)
    mi_rows = []
    if "mi" in z.files:
        jn = json.loads(str(z["jnames_json"])); mi = z["mi"]; mp = z["mi_pt"]
        jx = {k: i for i, k in enumerate(jn)}
        for k, i in jx.items():
            if not k.startswith("cat::"):
                continue
            d = pct(float(mp[1, i] - mp[0, i]), mi[:, 1, i] - mi[:, 0, i])
            rel = pct(float((mp[1, i] - mp[0, i]) / mp[0, i]), (mi[:, 1, i] - mi[:, 0, i]) / mi[:, 0, i])
            i50 = pct(float(mp[0, i]), mi[:, 0, i])
            row = dict(category=k[5:], I50=mp[0, i], I50_lo=i50["ci_lo"], I50_hi=i50["ci_hi"], I75=mp[1, i], dI=d["estimate"],
                       dI_se=d["se"], dI_lo=d["ci_lo"], dI_hi=d["ci_hi"], dI_p=d["p"],
                       rel=rel["estimate"] if mp[0, i] >= F.MI_MIN_BASELINE else np.nan,
                       rel_lo=rel["ci_lo"] if mp[0, i] >= F.MI_MIN_BASELINE else np.nan,
                       rel_hi=rel["ci_hi"] if mp[0, i] >= F.MI_MIN_BASELINE else np.nan)
            cj = f"ctlj::{k[5:]}"
            if cj in jx:
                j = jx[cj]
                dc = pct(float((mp[1, i] - mp[0, i]) - (mp[1, j] - mp[0, j])),
                         (mi[:, 1, i] - mi[:, 0, i]) - (mi[:, 1, j] - mi[:, 0, j]))
                row.update(ctl_I50=mp[0, j], ctl_dI=mp[1, j] - mp[0, j], dI_minus_ctl=dc["estimate"], dI_minus_ctl_lo=dc["ci_lo"],
                           dI_minus_ctl_hi=dc["ci_hi"], dI_minus_ctl_p=dc["p"])
            row["maintained_rule"] = bool(np.isfinite(row["rel_lo"]) and row["rel_lo"] >= -F.MAINTAINED_BOUND and
                                          row["rel_hi"] <= F.MAINTAINED_BOUND)
            mi_rows.append(row)
        pd.DataFrame(mi_rows).to_csv(out / "identity_mi.csv", index=False)
    return dict(contrasts=con, mi=pd.DataFrame(mi_rows), q7=pd.DataFrame(q7_rows),
                inter=pd.DataFrame(inter_rows), info=info)


def families(results: dict) -> pd.DataFrame:
    """Primary hypothesis families with Holm and BH adjustment (fcommon / analysis_plan section 6)."""
    defs = pd.read_csv(F.REF / "category_definitions.csv")
    prim = set(defs.category[defs.tier == "primary"])
    rows = []
    for tag in PRIMARY_TAGS:
        if tag not in results:
            continue
        R = results[tag]
        c = R["contrasts"]
        c = c[(c.spec == "primary") & c.category.isin(prim)]
        for fam, met in (("F1_S2", "S2"), ("F2_L_N", "L_N_dB"), ("F3_signed", "signed_slope"), ("F4_KL", "kl_young")):
            sub = c[c.metric == met].copy()
            sub["family"] = f"{fam}|{tag}"; rows.append(sub)
        if len(R["mi"]):
            m = R["mi"][R["mi"].category.isin(["ID_published", "ID_locked"])]
            rows.append(pd.DataFrame(dict(family=f"F5_dI|{tag}", cell_type="Monocyte+CD4", category=m.category, spec="primary",
                                          metric="identity_dI_50_75", estimate=m.dI, se=m.dI_se, ci_lo=m.dI_lo, ci_hi=m.dI_hi,
                                          p=m.dI_p)))
        q = R["q7"]
        q = q[(q.term == "M2:lineage_info_per_0.1bit") & (q.response == "S2 (b^2 - v)")]
        rows.append(pd.DataFrame(dict(family=f"F6_Q7|{tag}", cell_type=q.cell_type, category="lineage_information", spec="M2",
                                      metric="Q7_S2_per_0.1bit", estimate=q.estimate, se=q.se, ci_lo=q.ci_lo, ci_hi=q.ci_hi, p=q.p)))
        if len(R["inter"]):
            it = R["inter"][R["inter"].category.isin(prim) & R["inter"].metric.isin(["S2", "L_N_dB"])]
            for met in ("S2", "L_N_dB"):
                s = it[it.metric == met]
                rows.append(pd.DataFrame(dict(family=f"F7_interaction_{met}|{tag}", cell_type="Monocyte-CD4", category=s.category,
                                              spec="primary", metric=f"interaction_{met}", estimate=s.estimate, se=s.se,
                                              ci_lo=s.ci_lo, ci_hi=s.ci_hi, p=s.p)))
    T = pd.concat(rows, ignore_index=True)
    T["p_holm"] = np.nan; T["p_bh"] = np.nan; T["family_size"] = 0; T["mdd80_holm"] = np.nan
    for fam, g in T.groupby("family"):
        T.loc[g.index, "p_holm"] = ca.holm(g.p.to_numpy()); T.loc[g.index, "p_bh"] = ca.bh(g.p.to_numpy())
        m = len(g); T.loc[g.index, "family_size"] = m
        T.loc[g.index, "mdd80_holm"] = (stats.norm.isf(F.ALPHA / (2 * m)) + stats.norm.ppf(F.POWER)) * g.se
    T["mdd80"] = ca.minimum_detectable_difference(T.se)
    ex0 = (T.ci_lo > 0) | (T.ci_hi < 0)
    T["resolved"] = ex0 & (T.p_holm < F.ALPHA)
    has2 = T.ci2_lo.notna() & T.ci2_hi.notna()
    two = (T.ci2_lo > 0) | (T.ci2_hi < 0)
    T["generalizes"] = np.where(has2, T.resolved & two, np.nan)       # donor x block interval only for S2 and signed
    T["verdict"] = np.where(T.resolved, np.where(T.estimate > 0, "category higher", "category lower"), "unresolved")
    return T


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="*")
    a = ap.parse_args()
    tags = a.tags or sorted(p.parent.name for p in F.RES.glob("*/info.json") if (F.CACHE / f"{p.parent.name}.npz").exists())
    F.verify_lock()
    results = {}
    for tag in tags:
        print("analyzing", tag, flush=True)
        results[tag] = analyze(tag)
    if any(t in results for t in PRIMARY_TAGS):
        T = families(results)
        T.to_csv(F.RES / "statistical_tests.csv", index=False)
        print(T.groupby("family").agg(n=("p", "size"), resolved=("resolved", "sum")).to_string())
    F.log_run("f06_tests", dict(tags=tags))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
