#!/usr/bin/env python3
"""Targeted sensitivity analyses for Stages 1-2 (point estimates; category means are linear in per-CpG values, so
they are exact from the per-CpG table).

1. Matched-control specification: primary vs minimal (mean only), context (+ gene region, PMD/HMD), tight (half
   calipers) — A2's nested specifications, unchanged.
2. Mutually exclusive subsets (EXCL_*: identity only, clock only, Polycomb only, bivalent only, overlaps) against
   their A2 matched controls, to address category overlap.
3. Age contrast: 65-74 (primary) vs 75+ (n = 90) and 55-64.
Outputs: tables/sensitivity_matching_and_overlap.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as C

METRICS = ["D", "Bc", "s2", "I_exact", "KL_obs_ref", "B", "N"]


def main():
    cpg = pd.read_parquet(C.TAB / "stage1_per_cpg_metrics_primary.parquet").set_index("probe_id")
    mc = pd.read_csv(C.A2 / "reference/matched_controls.csv.gz")
    mc = mc[mc.cell_type == C.CELL]
    cats = C.primary_categories()
    excl = [c for c in json.loads((C.A2 / "reference/categories.json").read_text()) if c.startswith("EXCL_")]
    rows = []
    for spec in sorted(mc.spec.unique()):
        for cat in cats + excl:
            m = mc[(mc.spec == spec) & (mc.category == cat)]
            if m.empty:
                continue
            k = m.groupby("treated").control.transform("size").to_numpy()
            tr = m.treated.unique()
            for b in C.BANDS[1:]:
                r = dict(spec=spec, category=cat, band=b, n_treated=len(tr), n_controls=len(m))
                for met in METRICS:
                    d = cpg[f"{met}|{b}"] - cpg[f"{met}|{C.YOUNG}"]
                    t = d.loc[tr].mean()
                    c = np.sum(d.loc[m.control].to_numpy() / k) / len(tr)
                    r[f"{met}_contrast"] = t - c
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB / "sensitivity_matching_and_overlap.csv", index=False)
    # agreement of signs with the primary specification (65-74)
    p = out[(out.band == C.PRIMARY_OLD)]
    prim = p[p.spec == "primary"].set_index("category")
    agree = []
    for spec in sorted(p.spec.unique()):
        if spec == "primary":
            continue
        s = p[p.spec == spec].set_index("category")
        common = prim.index.intersection(s.index).intersection(cats)
        for met in ("D", "Bc", "s2", "I_exact"):
            a = prim.loc[common, f"{met}_contrast"]; b = s.loc[common, f"{met}_contrast"]
            agree.append(dict(spec=spec, metric=met, n_categories=len(common), sign_agreement=float(np.mean(np.sign(a) == np.sign(b))),
                              spearman=float(a.rank().corr(b.rank())), median_ratio=float(np.median(b / a))))
    agree = pd.DataFrame(agree)
    agree.to_csv(C.TAB / "sensitivity_matching_agreement.csv", index=False)
    # 4. direction of age slopes by youthful methylation within probe type x CGI class (point estimates, A2 slopes)
    eff = pd.read_csv(C.A2 / "results/monocyte_normalized_primary/cpg_effects.csv.gz", usecols=["probe_id", "slope_per_decade", "q_bh"])
    d = eff.merge(cpg[["q", "probe_class", "cgi_class"]].reset_index(), on="probe_id")
    d["ptype"] = np.where(d.probe_class.str.startswith("I_"), "I", "II")
    d["qbin"] = pd.cut(d.q, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
    dirtab = (d.groupby(["ptype", "cgi_class", "qbin"], observed=True)
                .agg(n=("slope_per_decade", "size"), mean_slope=("slope_per_decade", "mean"),
                     frac_sig_gain=("q_bh", lambda x: np.nan), frac_sig_loss=("q_bh", lambda x: np.nan)).reset_index())
    sig = d.q_bh < 0.05
    g = d.assign(sg=sig & (d.slope_per_decade > 0), sl=sig & (d.slope_per_decade < 0)).groupby(["ptype", "cgi_class", "qbin"], observed=True)
    dirtab["frac_sig_gain"] = g.sg.mean().to_numpy(); dirtab["frac_sig_loss"] = g.sl.mean().to_numpy()
    dirtab["qbin"] = dirtab.qbin.astype(str)
    dirtab.to_csv(C.TAB / "sensitivity_direction_by_probe_type_cgi.csv", index=False)
    print(dirtab[dirtab.n >= 200].pivot_table(index="qbin", columns=["ptype", "cgi_class"], values="mean_slope").mul(1e3).round(2).to_string())
    C.log_run("s06_sensitivity", dict(n_rows=len(out)))
    pd.set_option("display.width", 250)
    print(agree.round(3).to_string())
    e = out[(out.spec == "primary") & out.category.str.startswith("EXCL_") & (out.band == C.PRIMARY_OLD)]
    print(e[["category", "n_treated", "D_contrast", "Bc_contrast", "s2_contrast", "I_exact_contrast"]].to_string())


if __name__ == "__main__":
    main()
