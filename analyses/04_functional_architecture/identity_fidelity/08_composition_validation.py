"""Identity-fidelity study, stage 08: validate the composition estimate (no age, no fitted outcome model).

Runs only if the stage-07 lock verifies. Gates (fixed in the lock):
  1. Roy EPIC simulated mixtures: donor's own monocyte profile mixed with its naive B, naive CD4 T
     or NK profile; reference = mean of the other donors' monocytes.
  2. Loyfer atlas, one donor held out: estimator and reference from the other two donors; mixtures
     of the held-out donor's monocyte with each of the five comparator lineages.
  3. MESA evaluation donors: Spearman agreement with the expression contamination scores.
Descriptive: position of the 38 donors with D_id > 3x the median in the distribution of T.
Writes results/identity_fidelity/08_composition_validation/ and the per-donor MESA estimates.
Usage: .venv/bin/python -I analyses/identity_fidelity/08_composition_validation.py [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import sensitivity_common as S  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from itoa.io.mesa import load_beta_cache  # noqa: E402
from itoa.statistics import marker_fidelity as mf  # noqa: E402

ROY_MIX = {"Naive_B": "B", "Naive_CD4_T": "CD4_T", "NK": "NK"}


def verify() -> dict:
    lock = json.loads((S.COMP_LOCK / "lock.json").read_text())
    if lock["constants_sha256"] != S.constants_hash():
        raise SystemExit("Sensitivity constants changed after the lock.")
    bad = [f for f, h in lock["files"].items() if C.sha256(C.REPO / f) != h]
    if bad:
        raise SystemExit(f"Locked files changed: {bad}")
    return lock


def recovery(sim: pd.DataFrame, label: str) -> dict:
    """Gate metrics on a long table with columns series, mix_lineage, f, T and est_<lineage>."""
    rho = spearmanr(sim.f, sim["T"]).statistic
    slopes = sim.groupby("series").apply(lambda g: np.polyfit(g.f, g["T"], 1)[0], include_groups=False)
    means = sim.groupby(["mix_lineage", "f"])["T"].mean().unstack()
    mono = bool((np.diff(means.to_numpy(), axis=1) > 0).all())
    attrib = {}
    for lin, g in sim.groupby("mix_lineage"):
        attrib[lin] = {x: float(np.polyfit(g.f, g[f"est_{x}"], 1)[0]) for x in S.DECONV_LINEAGES}
    base = sim[sim.f == 0]["T"]
    res = dict(simulation=label, n_series=int(sim.series.nunique()), spearman=float(rho),
               mean_within_series_slope=float(slopes.mean()), min_within_series_slope=float(slopes.min()),
               monotone_means=mono, baseline_T_sd=float(base.std(ddof=1)), baseline_T_mean=float(base.mean()),
               mean_T_by_lineage_and_f=means.round(5).to_dict(), attribution_slopes=attrib)
    res["passed"] = bool(rho >= S.VALID["sim_spearman_min"] and slopes.mean() >= S.VALID["sim_slope_min"] and mono)
    return res


def roy_simulation(panel: pd.DataFrame, A: np.ndarray) -> pd.DataFrame:
    ids = np.load(C.ROY_CACHE / "probe_ids.npy").astype(str); cand = np.load(C.ROY_CACHE / "cand.npy").astype(str)
    beta = np.load(C.ROY_CACHE / "beta.npy", mmap_mode="r"); valid = np.load(C.ROY_CACHE / "valid.npy", mmap_mode="r")
    use = pd.read_csv(C.AUDIT / "roy_reuse.csv")
    row = pd.Series(np.arange(len(ids)), index=ids).reindex(panel.index)
    if row.isna().any():
        raise ValueError("Panel sites missing from the EPIC cache")
    col = {g: i for i, g in enumerate(cand)}
    rr = row.to_numpy(int); cc = np.array([col[g] for g in use.gsm])
    X = np.asarray(beta[rr][:, cc], dtype=np.float64); X[~np.asarray(valid[rr][:, cc])] = np.nan
    prof = {(d, t): X[:, i] for i, (d, t) in enumerate(zip(use.donor, use.true_cell_type))}
    rows = []
    for d in sorted(use.donor.unique()):
        if (d, "Monocyte") not in prof:
            continue
        others = [prof[(e, "Monocyte")] for e in use.donor.unique() if e != d and (e, "Monocyte") in prof]
        ref = np.nanmean(np.vstack(others), axis=0); mono = prof[(d, "Monocyte")]
        for t, lin in ROY_MIX.items():
            if (d, t) not in prof:
                continue
            mix = np.vstack([(1 - f) * mono + f * prof[(d, t)] for f in S.SIM_FRACTIONS])
            est = mf.contrast_contributions(mix - ref, A)
            for f, e in zip(S.SIM_FRACTIONS, est):
                rows.append(dict(series=f"{d}:{lin}", donor=d, mix_lineage=lin, f=f, T=e.sum(),
                                 **{f"est_{x}": v for x, v in zip(S.DECONV_LINEAGES, e)}))
    return pd.DataFrame(rows)


def atlas_simulation(panel: pd.DataFrame) -> pd.DataFrame:
    z = np.load(C.LOYFER_DERIVED / "counts.npz", allow_pickle=True)   # our own stage-02 file; probe_ids is an object array
    pos = pd.Series(np.arange(len(z["probe_ids"])), index=z["probe_ids"].astype(str)).reindex(panel.index).to_numpy(int)
    P = mf.fractions(z["meth"][:, :, pos], z["cov"][:, :, pos], C.MIN_COV)     # lineages x donors x sites
    lin = list(z["lineages"].astype(str)); t = lin.index(C.TARGET); rows = []
    for h in range(P.shape[1]):
        tr = [k for k in range(P.shape[1]) if k != h]
        mu = P[:, tr].mean(axis=1)
        A = np.column_stack([mu[lin.index(x)] - mu[t] for x in S.DECONV_LINEAGES])
        for x in S.DECONV_LINEAGES:
            mix = np.vstack([(1 - f) * P[t, h] + f * P[lin.index(x), h] for f in S.SIM_FRACTIONS])
            est = mf.contrast_contributions(mix - mu[t], A)
            for f, e in zip(S.SIM_FRACTIONS, est):
                rows.append(dict(series=f"{z['donors'][h]}:{x}", donor=str(z["donors"][h]), mix_lineage=x, f=f, T=e.sum(),
                                 **{f"est_{k}": v for k, v in zip(S.DECONV_LINEAGES, e)}))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    lock = verify()
    out = C.prepare(S.COMP_VALID, a.overwrite)
    panel = pd.read_csv(S.COMP_LOCK / "deconvolution_panel.csv", index_col=0)
    A = panel[[f"contrast_{x}" for x in S.DECONV_LINEAGES]].to_numpy()

    roy = roy_simulation(panel, A); roy.to_csv(out / "sim_roy_epic.csv", index=False)
    atl = atlas_simulation(panel); atl.to_csv(out / "sim_atlas_heldout.csv", index=False)
    g1, g2 = recovery(roy, "Roy EPIC mixtures"), recovery(atl, "Loyfer held-out-donor mixtures")

    # MESA estimates (all eligible donors; reference = frozen 45-49 donors)
    donors = pd.read_csv(C.AUDIT / "mesa_donors.csv", dtype={"DonorID": str})
    donors = donors[donors.Role.isin(["reference", "evaluation"])].reset_index(drop=True)
    cache = load_beta_cache(C.MESA_CACHE)
    row = pd.Series(np.arange(len(cache["probe_ids"])), index=cache["probe_ids"].astype(str)).reindex(panel.index).to_numpy(int)
    col = {s: i for i, s in enumerate(cache["samples"].astype(str))}; cc = np.array([col[d] for d in donors.DonorID])
    o = np.argsort(row); B = np.empty((len(row), len(cc)))
    B[o] = np.asarray(cache["beta"][row[o]], dtype=np.float64)[:, cc]
    B = B.T                                                    # donors x sites
    ref = donors.Role.eq("reference").to_numpy()
    q = B[ref].mean(axis=0)
    est = mf.contrast_contributions(B - q, A)
    E = pd.DataFrame(est, columns=[f"est_{x}" for x in S.DECONV_LINEAGES])
    E.insert(0, "DonorID", donors.DonorID); E.insert(1, "Role", donors.Role)
    E["est_T_cells"] = E.est_CD4_T + E.est_CD8_T
    E["est_total"] = E[[f"est_{x}" for x in S.DECONV_LINEAGES]].sum(axis=1)
    resid = (B - q) - est @ A.T
    E["fit_r2"] = 1 - (resid ** 2).sum(1) / ((B - q - (B - q).mean(1, keepdims=True)) ** 2).sum(1)
    E.to_csv(out / "mesa_composition_estimates.csv", index=False)

    ev = E[E.Role == "evaluation"].merge(donors[["DonorID"] + C.CONTAMINATION], on="DonorID")
    pairs = [("B", "est_B", "bcell"), ("T (CD4+CD8)", "est_T_cells", "tcell"), ("NK", "est_NK", "nkcell"),
             ("Granulocyte", "est_Granulocyte", "neutro")]
    agree = []
    for lab, e, s in pairs:
        r = spearmanr(ev[e], ev[s])
        agree.append(dict(pair=f"{lab} vs {s}", rho=float(r.statistic), p=float(r.pvalue), passes=bool(r.statistic >= S.VALID["score_rho_min"])))
    agree = pd.DataFrame(agree); agree.to_csv(out / "mesa_score_agreement.csv", index=False)
    cross = ev[[e for _, e, _ in pairs] + ["est_total"] + C.CONTAMINATION].corr(method="spearman").loc[
        [e for _, e, _ in pairs] + ["est_total"], C.CONTAMINATION]
    cross.to_csv(out / "mesa_score_crosscorrelation.csv")
    g3 = dict(n_pairs_passing=int(agree.passes.sum()), passed=bool(agree.passes.sum() >= S.VALID["score_pairs_min"]))

    # descriptive: the 38 unusual profiles
    unusual = pd.read_csv(C.AGE / "posthoc_outlier_donors.csv", dtype={"DonorID": str}).DonorID
    ev["pct_total"] = ev.est_total.rank(pct=True)
    u = ev[ev.DonorID.isin(unusual)]
    flag = dict(n=len(u), share_top_decile=float((u.pct_total > 0.9).mean()), median_percentile=float(u.pct_total.median()),
                share_top_quartile=float((u.pct_total > 0.75).mean()),
                median_components_unusual={c: float(u[c].median()) for c in [f"est_{x}" for x in S.DECONV_LINEAGES] + ["est_total"]},
                median_components_others={c: float(ev.loc[~ev.DonorID.isin(unusual), c].median())
                                          for c in [f"est_{x}" for x in S.DECONV_LINEAGES] + ["est_total"]},
                median_fit_r2_unusual=float(u.fit_r2.median()), median_fit_r2_others=float(ev.loc[~ev.DonorID.isin(unusual), "fit_r2"].median()))
    u[["DonorID", "est_total", "pct_total", "fit_r2"] + [f"est_{x}" for x in S.DECONV_LINEAGES]].to_csv(out / "unusual_profiles.csv", index=False)

    passed = g1["passed"] and g2["passed"] and g3["passed"]
    res = dict(lock_written=lock["written_utc"], decision="adjust" if passed else "do not adjust",
               gate_roy=g1, gate_atlas=g2, gate_scores=g3, score_agreement=agree.to_dict("records"), unusual_profiles=flag,
               mesa=dict(n_eval=len(ev), est_total_eval_median=float(ev.est_total.median()),
                         est_total_eval_iqr=[float(ev.est_total.quantile(.25)), float(ev.est_total.quantile(.75))],
                         est_total_reference_mean=float(E.loc[E.Role == "reference", "est_total"].mean()),
                         median_fit_r2=float(ev.fit_r2.median())))
    (out / "validation.json").write_text(json.dumps(res, indent=2, default=float))
    write_summary(out, res, agree, cross)
    print(json.dumps({k: v for k, v in res.items() if k not in ("gate_roy", "gate_atlas")}, indent=1, default=float))
    for g in (g1, g2):
        print({k: v for k, v in g.items() if k not in ("mean_T_by_lineage_and_f", "attribution_slopes")})
        print(pd.DataFrame(g["mean_T_by_lineage_and_f"]).round(4).to_string())
        print(pd.DataFrame(g["attribution_slopes"]).round(3).to_string())
    return 0


def write_summary(out, res, agree, cross):
    def gate_lines(g):
        return [f"- {g['simulation']}: {g['n_series']} mixture series; Spearman(T, f) = {g['spearman']:.3f}; mean within-series "
                f"recovery slope {g['mean_within_series_slope']:.3f} (min {g['min_within_series_slope']:.3f}); mean T increasing "
                f"over the grid for every lineage: {g['monotone_means']}; T at f = 0: mean {g['baseline_T_mean']:+.4f}, SD "
                f"{g['baseline_T_sd']:.4f}. **{'Pass' if g['passed'] else 'Fail'}.**",
                "", C.md_table(["mixed lineage"] + [f"f={f}" for f in S.SIM_FRACTIONS],
                               [[k] + [v[f] for f in S.SIM_FRACTIONS] for k, v in
                                pd.DataFrame(g["mean_T_by_lineage_and_f"]).to_dict("index").items()]),
                "", "Attribution (slope of each estimated lineage on f, by mixed lineage):", "",
                C.md_table(["mixed lineage"] + S.DECONV_LINEAGES,
                           [[k] + [v[x] for x in S.DECONV_LINEAGES] for k, v in g["attribution_slopes"].items()]), ""]
    fl = res["unusual_profiles"]
    L = ["# Composition estimate — validation (stage 08)", "",
         "No age and no fitted outcome model were used. The estimate is called the **estimated non-monocyte contribution** "
         "(relative to the 45–49 reference donors): absolute fractions were not validated on the MESA platform.", "",
         "## Gate 1 and 2: simulated mixtures", ""] + gate_lines(res["gate_roy"]) + gate_lines(res["gate_atlas"]) + [
         "## Gate 3: agreement with MESA expression contamination scores (evaluation donors)", "",
         C.md_table(["pair", "Spearman rho", "p", "rho >= threshold"], agree[["pair", "rho", "p", "passes"]].values.tolist()), "",
         f"{res['gate_scores']['n_pairs_passing']} of 4 pairs pass. **{'Pass' if res['gate_scores']['passed'] else 'Fail'}.** "
         "Full cross-correlation in `mesa_score_crosscorrelation.csv`.", "",
         "## Descriptive: the 38 donors with D_id > 3x the median", "",
         f"- Median percentile of T among evaluation donors {fl['median_percentile']:.2f}; in the top decile {fl['share_top_decile']:.0%}; "
         f"in the top quartile {fl['share_top_quartile']:.0%}.",
         f"- Median T: unusual {fl['median_components_unusual']['est_total']:+.4f}, others {fl['median_components_others']['est_total']:+.4f}; "
         f"median fit R² unusual {fl['median_fit_r2_unusual']:.3f}, others {fl['median_fit_r2_others']:.3f}.",
         "- Median components (unusual vs others): " + ", ".join(
             f"{k.replace('est_', '')} {fl['median_components_unusual'][k]:+.4f} vs {fl['median_components_others'][k]:+.4f}"
             for k in fl["median_components_unusual"] if k != "est_total") + ".", "",
         f"## Decision\n\n**{res['decision'].capitalize()}.** MESA evaluation T: median {res['mesa']['est_total_eval_median']:+.4f} "
         f"(IQR {res['mesa']['est_total_eval_iqr'][0]:+.4f} to {res['mesa']['est_total_eval_iqr'][1]:+.4f}); median fit R² "
         f"{res['mesa']['median_fit_r2']:.3f}."]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
