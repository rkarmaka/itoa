"""Stage p04: direct panel contrasts and the central-hypothesis test.

Usage: p04_tests.py --beta normalized|raw

Reads the p03 caches. All intervals are 95% percentile intervals over the shared paired donor bootstrap
(B = 2000) unless stated; bootstrap two-sided p = 2 min(P*(<= 0), P*(>= 0)) with floor 1/B (descriptive).

Primary (prespecified in reference/analysis_plan.md): Delta = mean over matched sets of
[ |b_identity| - mean |b_controls| ] (beta per decade), published markers, averaged over monocytes and CD4.

Outputs (results/<source>/): primary_test.csv, panel_contrasts.csv, panel_age_effects.csv, donor_metric_slopes.csv,
identity_mi_by_age.csv, identity_mi_change.csv, matched_set_effects.csv, cpg_age_effect_distribution.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

CELLS = ["Monocyte", "CD4"]
CK = {"Monocyte": "mono", "CD4": "cd4"}


def ci(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def p_boot(x):
    x = np.asarray(x, dtype=np.float64)
    return float(max(min(1.0, 2 * min(np.mean(x <= 0), np.mean(x >= 0))), 1.0 / len(x)))


def bh(p):
    p = np.asarray(p, dtype=np.float64); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--beta", choices=["normalized", "raw"], default="normalized")
    src = ap.parse_args().beta
    P.verify_lock()
    od = P.RES / src
    z = np.load(P.CACHE / f"{src}_cpg_boot.npz", allow_pickle=False)
    pnames = list(z["pnames"]); tnames = list(z["tnames"]); jnames = list(z["jnames"]); gnames = list(z["gnames"])
    pt = pd.read_csv(od / "panel_slope_point_estimates.csv")
    cpg = pd.read_csv(od / "cpg_age_effects_panels.csv")
    mc = pd.read_csv(P.REF / "matched_controls.csv")
    pan = P.panels()
    ver = pd.read_csv(P.REF / "published_markers_verified.csv").set_index("probe_id")
    rows = []

    def contrast(family, metric, cell, a, b, est, boot, units, note="", extra=None):
        lo, hi = ci(boot)
        bm_ = float(np.mean(boot))
        r = dict(family=family, metric=metric, cell_type=cell, panel_a=a, panel_b=b, estimate=est, ci_low=lo, ci_high=hi,
                 p_boot=p_boot(boot), boot_sd=float(np.std(boot, ddof=1)), boot_mean=bm_, boot_bias=bm_ - est,
                 bias_corrected=2 * est - bm_, basic_ci_low=2 * est - hi, basic_ci_high=2 * est - lo,
                 units=units, beta_source=src, note=note)
        if family.startswith("per-CpG |age") and b == "all_eligible":
            r["note"] = (note + "; ").lstrip("; ") + "noise floors differ (all-eligible CpGs have smaller SE): not a biological contrast"
        r.update(extra or {})
        rows.append(r)

    # ------------------------------------------------------------ per-CpG |b| / b / toward panel summaries
    acc = {c: dict(abs=z[f"absacc_{CK[c]}"], sgn=z[f"sgnacc_{CK[c]}"], tow=z[f"towacc_{CK[c]}"]) for c in CELLS}
    eff = []
    for c in CELLS:
        for i, k in enumerate(pnames):
            r = pt[(pt.cell_type == c) & (pt.panel == k)].iloc[0]
            lo, hi = ci(acc[c]["abs"][:, i]); slo, shi = ci(acc[c]["sgn"][:, i])
            d = dict(cell_type=c, panel=k, n_cpgs=int(r.n_cpgs), mean_abs_slope=r.mean_abs_slope, abs_ci_low=lo, abs_ci_high=hi,
                     mean_slope=r.mean_slope, slope_ci_low=slo, slope_ci_high=shi, rms_slope=r.rms_slope,
                     noise_corrected_mean_sq_slope=r.mean_sq_slope_minus_se2, mean_se_hc3=r.mean_se_hc3)
            if k in tnames:
                t = tnames.index(k); tlo, thi = ci(acc[c]["tow"][:, t])
                d.update(toward_other_lineage_drift=r.toward_drift, toward_ci_low=tlo, toward_ci_high=thi)
            eff.append(d)
    eff = pd.DataFrame(eff); eff["units"] = "beta per decade"; eff["beta_source"] = src
    # BH-FDR proportions (descriptive): FDR over all eligible CpGs within cell type
    allc = pd.read_csv(od / "cpg_age_effects_all.csv.gz", usecols=["probe_id", "cell_type", "slope_per_decade", "se_hc3",
                                                                    "in_all_eligible"])
    from scipy.stats import norm
    fdr = {}
    for c in CELLS:
        a = allc[(allc.cell_type == c)].copy()
        pz = 2 * norm.sf(np.abs(a.slope_per_decade / a.se_hc3))
        a["q"] = np.nan
        m = a.in_all_eligible.to_numpy()
        a.loc[m, "q"] = bh(pz[m]); a.loc[~m, "q"] = np.nan
        fdr[c] = a.set_index("probe_id").q
    def frac_fdr(c, ids):
        qv = fdr[c].reindex(list(ids)).dropna()
        return float((qv < 0.05).mean()) if len(qv) else np.nan
    pan_sets = {"published_all": pan["published_all"], "published_mono": pan["published_mono"], "published_T": pan["published_T"],
                "locked_8577": pan["locked_8577"], "all_eligible": pan["all_eligible"]}
    for c in CELLS:
        pan_sets_c = dict(pan_sets, bg_published=pan[f"bg_published_{c.lower()}"], bg_locked=pan[f"bg_locked_{c.lower()}"])
        for k, ids in pan_sets_c.items():
            eff.loc[(eff.cell_type == c) & (eff.panel == k), "fraction_fdr_lt_0.05"] = frac_fdr(c, ids)
    eff.to_csv(od / "panel_age_effects.csv", index=False)

    def pooled(f):
        return (f("Monocyte") + f("CD4")) / 2

    pairs_ = [("published_matched_identity", "bg_published", "identity vs matched background"),
              ("locked_matched_identity", "bg_locked", "identity vs matched background"),
              ("published_all", "locked_8577", "published vs locked identity"),
              ("published_all", "all_eligible", "vs all eligible"), ("locked_8577", "all_eligible", "vs all eligible"),
              ("bg_published", "all_eligible", "background vs all eligible"),
              ("bg_locked", "all_eligible", "background vs all eligible")]
    for stat, key, fam in (("mean_abs_slope", "abs", "per-CpG |age effect|"), ("mean_slope", "sgn", "per-CpG signed age effect")):
        for a, b, note in pairs_:
            ia, ib = pnames.index(a), pnames.index(b)
            ests = {c: pt[(pt.cell_type == c) & (pt.panel == a)][stat].iloc[0] - pt[(pt.cell_type == c) & (pt.panel == b)][stat].iloc[0]
                    for c in CELLS}
            for c in CELLS:
                contrast(fam, stat, c, a, b, ests[c], acc[c][key][:, ia] - acc[c][key][:, ib], "beta per decade", note)
            contrast(fam, stat, "pooled (mean of cell types)", a, b, (ests["Monocyte"] + ests["CD4"]) / 2,
                     pooled(lambda c: acc[c][key][:, ia] - acc[c][key][:, ib]), "beta per decade", note)
    for a, b in (("published_matched_identity", "bg_published"), ("locked_matched_identity", "bg_locked")):
        ia, ib = tnames.index(a), tnames.index(b)
        for c in CELLS:
            e = pt[(pt.cell_type == c) & (pt.panel == a)].toward_drift.iloc[0] - pt[(pt.cell_type == c) & (pt.panel == b)].toward_drift.iloc[0]
            contrast("toward-other-lineage drift", "toward_drift", c, a, b, e, acc[c]["tow"][:, ia] - acc[c]["tow"][:, ib],
                     "beta per decade", "controls inherit their identity CpG's direction")

    # ------------------------------------------------------------ primary: matched sets of the published markers
    small = list(z["small_ids"]); sp = {p: i for i, p in enumerate(small)}
    SL = {"Monocyte": z["small_mono"], "CD4": z["small_cd4"]}
    bpt = cpg.set_index(["probe_id", "cell_type"]).slope_per_decade
    m = mc[mc.target_panel == "published_all"]
    markers = list(pan["published_all"])
    sets = {c: {t: [sp[x] for x in g.control_cpg] for t, g in m[m.cell_type == c].groupby("identity_cpg")} for c in CELLS}

    def delta_sets(c, b_vec, sel):
        """mean over the selected markers with >= 1 control of |b_id| - mean |b_ctl|; b_vec indexed like small_ids."""
        vals = [np.abs(b_vec[..., sp[t]]) - np.abs(b_vec[..., sets[c][t]]).mean(axis=-1) for t in sel if t in sets[c]]
        return np.mean(vals, axis=0)

    def point_vec(c):
        return np.array([bpt[(p, c)] for p in small])

    ptv = {c: point_vec(c) for c in CELLS}
    groups = {"published_all": markers, "published_mono": pan["published_mono"], "published_T": pan["published_T"],
              "published_discriminating": pan["published_discriminating"]}
    rng = np.random.default_rng(P.SET_BOOT_SEED)
    set_draws = [rng.integers(0, len(markers), len(markers)) for _ in range(P.N_SET_BOOT)]
    prim_rows = []
    for gname, sel in groups.items():
        est = {c: float(delta_sets(c, ptv[c], sel)) for c in CELLS}
        boot = {c: delta_sets(c, SL[c], sel) for c in CELLS}
        sel_arr = np.array(sel)
        # donor x matched-set bootstrap (replicate r: donor resample r and marker resample r)
        two = {c: np.empty(P.N_SET_BOOT) for c in CELLS}
        for r, d in enumerate(set_draws if gname == "published_all" else
                              [np.random.default_rng(P.SET_BOOT_SEED + 1 + i).integers(0, len(sel), len(sel)) for i in range(P.N_SET_BOOT)]):
            chosen = sel_arr[d] if gname != "published_all" else np.array(markers)[d]
            for c in CELLS:
                two[c][r] = delta_sets(c, SL[c][r % P.N_BOOT], chosen)
        # within-matched-set label permutation (point estimates)
        prng = np.random.default_rng(P.PERM_SEED)
        null = {c: np.empty(P.N_PERM) for c in CELLS}
        for c in CELLS:
            mats = [(np.abs(ptv[c][[sp[t]] + sets[c][t]])) for t in sel if t in sets[c]]
            for i in range(P.N_PERM):
                v = []
                for a in mats:
                    j = prng.integers(len(a)); v.append(a[j] - np.delete(a, j).mean())
                null[c][i] = np.mean(v)
        for c in CELLS + ["pooled (mean of cell types)"]:
            if c in CELLS:
                e, bt, tw, nl = est[c], boot[c], two[c], null[c]
            else:
                e = (est["Monocyte"] + est["CD4"]) / 2; bt = (boot["Monocyte"] + boot["CD4"]) / 2
                tw = (two["Monocyte"] + two["CD4"]) / 2; nl = (null["Monocyte"] + null["CD4"]) / 2
            lo, hi = ci(bt); lo2, hi2 = ci(tw)
            bias = float(np.mean(bt)) - e
            p_perm = (1 + np.sum(np.abs(nl) >= abs(e))) / (P.N_PERM + 1)
            n_sets = {cc: sum(t in sets[cc] for t in sel) for cc in CELLS}
            if hi < 0 and hi2 < 0:
                verdict = "resistant (both intervals < 0)"
            elif hi < 0:
                verdict = "smaller change on these CpGs (donor interval < 0 only; not generalizable)"
            elif lo > 0 and lo2 > 0:
                verdict = "greater change than matched background (both intervals > 0)"
            elif lo > 0:
                verdict = "greater change on these CpGs (donor interval > 0 only)"
            else:
                verdict = "unresolved (interval includes 0)"
            prim_rows.append(dict(panel=gname, cell_type=c, statistic="mean over matched sets of |b_id| - mean |b_ctl|",
                                  estimate=e, donor_boot_ci_low=lo, donor_boot_ci_high=hi, p_boot=p_boot(bt),
                                  boot_bias=bias, bias_corrected=e - bias, basic_ci_low=2 * e - hi, basic_ci_high=2 * e - lo,
                                  verdict_unchanged_with_basic_interval=bool((2 * e - lo < 0) == (hi < 0) and (2 * e - hi > 0) == (lo > 0)),
                                  donor_x_set_ci_low=lo2, donor_x_set_ci_high=hi2, label_perm_p=p_perm,
                                  label_perm_null_p2_5=float(np.percentile(nl, 2.5)), label_perm_null_p97_5=float(np.percentile(nl, 97.5)),
                                  n_matched_sets=n_sets.get(c, min(n_sets.values())) if c in CELLS else f"{n_sets['Monocyte']}/{n_sets['CD4']}",
                                  identity_mean_abs=float(np.mean([abs(ptv[cc][sp[t]]) for cc in ([c] if c in CELLS else CELLS)
                                                                   for t in sel if t in sets[cc]])),
                                  is_primary=(gname == "published_all" and c.startswith("pooled")), verdict=verdict,
                                  units="beta per decade", beta_source=src))
    prim = pd.DataFrame(prim_rows)
    prim.to_csv(od / "primary_test.csv", index=False)
    print(prim[["panel", "cell_type", "estimate", "donor_boot_ci_low", "donor_boot_ci_high", "donor_x_set_ci_low",
                "donor_x_set_ci_high", "label_perm_p", "verdict"]].to_string(), flush=True)
    # consistency check: matched-set statistic equals the weighted-panel contrast
    chk = {c: float(delta_sets(c, ptv[c], markers)) for c in CELLS}
    for c in CELLS:
        w = pt[(pt.cell_type == c)].set_index("panel").mean_abs_slope
        assert abs(chk[c] - (w["published_matched_identity"] - w["bg_published"])) < 1e-10, "matched-set identity failed"

    # matched-set-level table (per marker, point estimates)
    ms = []
    for c in CELLS:
        for t in markers:
            if t not in sets[c]:
                ms.append(dict(probe_id=t, cell_type=c, group=ver.at[t, "group"], n_controls=0)); continue
            ctl = ptv[c][sets[c][t]]
            ms.append(dict(probe_id=t, cell_type=c, group=ver.at[t, "group"], gene=ver.at[t, "s12_gene"], n_controls=len(ctl),
                           slope_identity=ptv[c][sp[t]], mean_slope_controls=float(ctl.mean()),
                           abs_identity=abs(ptv[c][sp[t]]), mean_abs_controls=float(np.abs(ctl).mean()),
                           set_delta_abs=abs(ptv[c][sp[t]]) - float(np.abs(ctl).mean()),
                           mono_vs_cd4_discriminating=bool(ver.at[t, "mono_vs_cd4_discriminating"])))
    pd.DataFrame(ms).to_csv(od / "matched_set_effects.csv", index=False)

    # subgroup matched-set contrasts into the contrast table (already in primary_test) + mono vs T difference
    bm = {c: delta_sets(c, SL[c], pan["published_mono"]) - delta_sets(c, SL[c], pan["published_T"]) for c in CELLS}
    for c in CELLS:
        contrast("per-CpG |age effect|", "matched-set delta: Mono+Macro minus broad T", c, "published_mono", "published_T",
                 float(delta_sets(c, ptv[c], pan["published_mono"]) - delta_sets(c, ptv[c], pan["published_T"])), bm[c],
                 "beta per decade", "difference of matched-set deltas")

    # ------------------------------------------------------------ donor-level metric slopes and contrasts
    dz = np.load(P.CACHE / f"{src}_donor_slope_boot.npz", allow_pickle=False)
    keys = pd.read_csv(od / "donor_metric_series.csv")
    Bs = dz["slopes"]
    sl = keys.copy()
    sl["boot_ci_low"] = np.percentile(Bs, 2.5, axis=0); sl["boot_ci_high"] = np.percentile(Bs, 97.5, axis=0)
    sl["hc3_ci_low"] = sl.estimate_per_decade - 1.96 * sl.hc3_se; sl["hc3_ci_high"] = sl.estimate_per_decade + 1.96 * sl.hc3_se
    sl["relative_change_per_decade"] = sl.estimate_per_decade / sl.value_at_50
    sl["model"] = "OLS metric ~ (age-50)/10 + sex; matched cohort n=211"; sl["beta_source"] = src
    sl.to_csv(od / "donor_metric_slopes.csv", index=False)
    idx = {(r.cell_type, r.panel, r.metric): i for i, r in enumerate(keys.itertuples())}
    metrics = ["excess_bce_kl_young_bits", "bce_loyfer_bits", "kl_loyfer_bits", "cross_lineage_bce_bits", "lineage_margin_bits",
               "L_N_dB", "entropy_bits", "mean_beta", "excess_bce_kl_young_independent_bits"]
    for met in metrics:
        for a, b, note in pairs_:
            for c in CELLS:
                if (c, a, met) not in idx or (c, b, met) not in idx:
                    continue
                ia, ib = idx[(c, a, met)], idx[(c, b, met)]
                contrast("donor-level metric slope", met, c, a, b, keys.estimate_per_decade[ia] - keys.estimate_per_decade[ib],
                         Bs[:, ia] - Bs[:, ib], "per decade (metric units)", note)
    for a, b in (("published_all", "bg_published"), ("locked_8577", "bg_locked"), ("published_all", "locked_8577"),
                 ("published_all", "all_eligible"), ("locked_8577", "all_eligible"), ("published_mono", "published_T")):
        ia, ib = idx[("Monocyte+CD4", a, "paired_jsd_bits")], idx[("Monocyte+CD4", b, "paired_jsd_bits")]
        contrast("donor-level metric slope", "paired_jsd_bits", "Monocyte+CD4", a, b,
                 keys.estimate_per_decade[ia] - keys.estimate_per_decade[ib], Bs[:, ia] - Bs[:, ib], "bits/CpG per decade",
                 "two-lineage background = union of both cell-type control sets")
        ra = Bs[:, ia] / keys.value_at_50[ia]; rb = Bs[:, ib] / keys.value_at_50[ib]
        contrast("donor-level metric slope (relative)", "paired_jsd_relative", "Monocyte+CD4", a, b,
                 keys.estimate_per_decade[ia] / keys.value_at_50[ia] - keys.estimate_per_decade[ib] / keys.value_at_50[ib],
                 ra - rb, "fraction of value at 50 per decade", "value at 50 held fixed")

    # ------------------------------------------------------------ identity MI
    mi2 = z["mi2"]; Ipt = z["Ipt"]; grid1 = z["grid1"]; mig = z["mig"]; bg = z["boot_grid"]
    i50, i75 = int(np.flatnonzero(grid1 == P.REF_AGE)[0]), int(np.flatnonzero(grid1 == P.OLD_AGE)[0])
    curve = []
    for j, k in enumerate(jnames):
        for gi, a in enumerate(grid1):
            r = dict(panel=k, age=a, identity_mi_bits_per_cpg=Ipt[gi, j], delta_from_50=Ipt[gi, j] - Ipt[i50, j])
            if k in gnames and a in bg:
                g = gnames.index(k); bi = int(np.flatnonzero(bg == a)[0])
                r.update(ci_low=np.percentile(mig[:, bi, g], 2.5), ci_high=np.percentile(mig[:, bi, g], 97.5))
                d = mig[:, bi, g] - mig[:, int(np.flatnonzero(bg == P.REF_AGE)[0]), g]
                r.update(delta_ci_low=np.percentile(d, 2.5), delta_ci_high=np.percentile(d, 97.5))
            curve.append(r)
    curve = pd.DataFrame(curve); curve["beta_source"] = src; curve.to_csv(od / "identity_mi_by_age.csv", index=False)
    chg = []
    for j, k in enumerate(jnames):
        d = mi2[:, 1, j] - mi2[:, 0, j]; rel = mi2[:, 1, j] / mi2[:, 0, j] - 1
        lo, hi = ci(d); rlo, rhi = ci(rel)
        chg.append(dict(panel=k, I50=Ipt[i50, j], I75=Ipt[i75, j], I50_ci_low=ci(mi2[:, 0, j])[0], I50_ci_high=ci(mi2[:, 0, j])[1],
                        delta=Ipt[i75, j] - Ipt[i50, j], delta_ci_low=lo, delta_ci_high=hi, p_boot=p_boot(d),
                        relative_change=Ipt[i75, j] / Ipt[i50, j] - 1, relative_ci_low=rlo, relative_ci_high=rhi,
                        n_cpgs=len(set(pan.get(k, pan.get(f"{k}_joint", []))))))
    chg = pd.DataFrame(chg); chg["units"] = "bits per CpG"; chg["beta_source"] = src
    chg.to_csv(od / "identity_mi_change.csv", index=False)
    for a, b in (("published_all", "locked_8577"), ("published_mono", "published_T"), ("published_all", "bg_published"),
                 ("locked_8577", "bg_locked"), ("published_all", "all_eligible")):
        ja, jb = jnames.index(a), jnames.index(b)
        da = mi2[:, 1, ja] - mi2[:, 0, ja]; db_ = mi2[:, 1, jb] - mi2[:, 0, jb]
        contrast("identity MI change 50->75", "delta_I", "Monocyte+CD4", a, b,
                 (Ipt[i75, ja] - Ipt[i50, ja]) - (Ipt[i75, jb] - Ipt[i50, jb]), da - db_, "bits per CpG",
                 "background MI is near zero by construction" if b.startswith("bg") or b == "all_eligible" else "")
        ra = mi2[:, 1, ja] / mi2[:, 0, ja] - 1; rb = mi2[:, 1, jb] / mi2[:, 0, jb] - 1
        contrast("identity MI change 50->75 (relative)", "relative_delta_I", "Monocyte+CD4", a, b,
                 (Ipt[i75, ja] / Ipt[i50, ja]) - (Ipt[i75, jb] / Ipt[i50, jb]), ra - rb, "fraction of I(50)",
                 "ratio unstable when I(50) near zero" if b.startswith("bg") or b == "all_eligible" else "")

    con = pd.DataFrame(rows)
    con.to_csv(od / "panel_contrasts.csv", index=False)
    # distribution of per-CpG age effects (quantiles) per panel and cell type
    dist = []
    for c in CELLS:
        a = allc[allc.cell_type == c].set_index("probe_id").slope_per_decade
        sets_c = dict(pan_sets, bg_published=pan[f"bg_published_{c.lower()}"], bg_locked=pan[f"bg_locked_{c.lower()}"])
        for k, ids in sets_c.items():
            v = a.reindex(list(ids)).dropna().to_numpy()
            qs = np.percentile(v, [2.5, 10, 25, 50, 75, 90, 97.5])
            dist.append(dict(cell_type=c, panel=k, n=len(v), mean=v.mean(), sd=v.std(ddof=1), mean_abs=np.abs(v).mean(),
                             median_abs=np.median(np.abs(v)), frac_positive=(v > 0).mean(),
                             **{f"q{p}": x for p, x in zip([2.5, 10, 25, 50, 75, 90, 97.5], qs)}))
    pd.DataFrame(dist).assign(units="beta per decade", beta_source=src).to_csv(od / "cpg_age_effect_distribution.csv", index=False)
    summary = dict(beta_source=src, primary=prim[prim.is_primary].iloc[0].to_dict(),
                   locked_vs_bg_abs=con[(con.metric == "mean_abs_slope") & (con.panel_a == "locked_matched_identity") &
                                        (con.cell_type.str.startswith("pooled"))].iloc[0].to_dict())
    (od / "p04_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(con[con.family.isin(["per-CpG |age effect|"]) & con.cell_type.str.startswith("pooled")][
        ["panel_a", "panel_b", "estimate", "ci_low", "ci_high"]].to_string())
    print(chg[["panel", "I50", "I75", "delta", "delta_ci_low", "delta_ci_high", "relative_change"]].to_string())
    P.log_run(f"p04_tests_{src}", dict(primary_estimate=float(prim[prim.is_primary].estimate.iloc[0])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
