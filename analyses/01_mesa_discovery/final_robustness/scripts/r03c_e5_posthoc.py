#!/usr/bin/env python3
"""Stage r03c (POST HOC, outside the design lock): claim E5 under covariate adjustment.

E5 (claims register) says that divergence from the 45-54 reference can rise without within-donor marginal entropy rising:
lineage markers (entropy falls while divergence rises), bivalent chromatin (divergence rises, entropy unresolved) and
interior reference-methylation strata. Those numbers were unadjusted. Design and decision rule were fixed before any
adjusted E5 statistic was computed: results/itoa_framework_final/final_robustness/posthoc_e5/DESIGN.md.

No pass over the beta cache:
  band level   cached r02 weighted sums (R0-R3, REG; B = 500 with weights refitted per replicate; donor x 1 Mb block)
               -> 65-74 (and 55-64) minus 45-54 change of H(M|S), E KL(P_s||Q), I(M;S), H(M) per column
  donor level  m01 per-donor H_i and K_i regressed on age (per decade) + sex + covariates, the r03b designs and the s01
               bootstrap multiplicities
Gates: R0 band changes must equal mathematical_representation/tables/band_changes.csv, and base donor slopes must equal
donor_level_slopes.csv. Writes tables + verdicts to final_robustness/posthoc_e5/ only.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r03c_e5_posthoc.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402
import r03_statistics as R03  # noqa: E402  (load, summ, stable_map, band_stable)

import common as FC  # noqa: E402
from itoa.statistics import framework as fw  # noqa: E402

MR = R.REPO / "results/itoa_framework_final/mathematical_representation"
OUTD = R.OUT / "posthoc_e5"
COLS = ["ID_locked|all", "ID_published|all", "BIV_own|all", "BIV_ESC|all"]
QCOLS = [f"qbin{b:02d}|all" for b in range(len(FC.Q_BIN_EDGES) - 1)]
METRICS = ["H_within", "KL_obs_ref", "I_exact", "H_mu"]
SPECS = ["R0", "R1", "R2", "R3", "REG"]
DONOR_Q = ["H_i", "K_i"]


def band_level() -> pd.DataFrame:
    cn, mets, bands, specs, X, XB, _ = R03.load()
    st = R03.stable_map()
    ci, mi, bi, si = ({v: i for i, v in enumerate(a)} for a in (cn, mets, bands, specs))
    rows = []
    for s in SPECS:
        for b in ("55-64", "65-74"):
            for col in COLS + QCOLS:
                for m in METRICS:
                    d = X[si[s], mi[m], bi[b], :, ci[col]] - X[si[s], mi[m], bi[R.YOUNG], :, ci[col]]
                    dbk = XB[si[s], mi[m], bi[b], :, ci[col]] - XB[si[s], mi[m], bi[R.YOUNG], :, ci[col]]
                    rows.append(dict(spec=s, band=b, column=col, metric=m, weights_stable=R03.band_stable(st, s, b),
                                     **R03.summ(d[0], d[1:], dbk[1:])))
    out = pd.DataFrame(rows)
    out["resolved"] = (out.lo > 0) | (out.hi < 0)
    out["resolved_block"] = (out.lo_block > 0) | (out.hi_block < 0)
    return out


def donor_level() -> pd.DataFrame:
    dl = pd.read_parquet(MR / "_cache/m01_donor_level_primary.parquet")
    dl = dl[dl.role == "outcome"]
    base = dl[dl.quantity == "D_i"].reset_index(drop=True)
    cnt = fw.stratified_bootstrap_counts(base.age_band.to_numpy(), R.N_BOOT, R.SEED_OUTCOME).astype(np.float64)
    d = R.monocyte_donors()
    X, _ = R.design_frame(d)
    d = pd.concat([d, X.add_prefix("x_")], axis=1).set_index("donor_code").loc[base.donor_code].reset_index()
    tau = (base.age.to_numpy() - 50.0) / 10.0
    core = [np.ones(len(base)), tau, base.female.to_numpy(float)]

    def cats(col):                                  # identical to r03b
        v = d[f"x_{col}"].astype(str)
        lv = sorted(v.unique())
        return [(v == u).to_numpy(float) for u in lv[1:]]

    contam = [d[f"x_{c}"].to_numpy(float) for c in R.CONTAM] + [d[f"x_{c}"].to_numpy(float) ** 2 for c in R.CONTAM]
    chips = d.chip.astype(np.int64).astype(str).to_numpy(); clv = sorted(set(chips))
    chipfe = [(chips == c).astype(float) for c in clv[1:]]
    designs = {"base (age + sex)": core, "R1 covariates": core + cats("rgs"),
               "R2 covariates": core + cats("rgs") + cats("row") + cats("lot"),
               "R3 covariates": core + cats("rgs") + cats("row") + cats("lot") + contam,
               "chip fixed effects + R3 covariates": core + cats("rgs") + cats("row") + chipfe + contam[:4]}
    rows = []
    for qn in DONOR_Q:
        Y = dl[dl.quantity == qn].reset_index(drop=True)
        assert (Y.donor_code.to_numpy() == base.donor_code.to_numpy()).all()
        for col in ["ALL|all"] + COLS:
            y = Y[col].to_numpy(np.float64)
            for nm, cols in designs.items():
                Xd = np.column_stack(cols)
                b = np.empty(cnt.shape[0])
                for r in range(cnt.shape[0]):
                    XtW = Xd.T * cnt[r]
                    b[r] = np.linalg.lstsq(XtW @ Xd, XtW @ y, rcond=None)[0][1]
                s = R03.bootstrap_summary(b[0], b[1:])
                rows.append(dict(quantity=qn, column=col, design=nm, n_columns=Xd.shape[1],
                                 rank=int(np.linalg.matrix_rank(Xd)), slope_per_decade=b[0], se=s["se"],
                                 lo=s["basic_lo"], hi=s["basic_hi"], p=s["p"],
                                 resolved=bool(s["basic_lo"] > 0 or s["basic_hi"] < 0)))
    return pd.DataFrame(rows)


def gates(band: pd.DataFrame, donor: pd.DataFrame) -> dict:
    ref = pd.read_csv(MR / "tables/band_changes.csv")
    ref = ref[(ref.kind == "difference") & ref.band.isin(["55-64", "65-74"])]
    r0 = band[band.spec == "R0"].merge(ref, on=["column", "metric", "band"], suffixes=("", "_saved"))
    band_diff = float(np.max(np.abs(r0.estimate - r0.estimate_saved)))
    band_ci = float(np.max(np.abs(np.r_[r0.lo - r0.lo_saved, r0.hi - r0.hi_saved])))
    sl = pd.read_csv(MR / "tables/donor_level_slopes.csv")
    sl = sl[sl.kind == "slope_per_decade"].rename(columns={"group": "column"})
    b0 = donor[donor.design == "base (age + sex)"].merge(sl, on=["quantity", "column"], suffixes=("", "_saved"))
    donor_diff = float(np.max(np.abs(b0.slope_per_decade - b0.estimate)))
    g = dict(band_rows_compared=len(r0), band_max_abs_diff_estimate=band_diff, band_max_abs_diff_interval=band_ci,
             donor_rows_compared=len(b0), donor_max_abs_diff_slope=donor_diff)
    assert len(r0) == 2 * (len(COLS) + len(QCOLS)) * len(METRICS), f"band rows compared {len(r0)}"
    assert len(b0) == len(DONOR_Q) * (1 + len(COLS)), f"donor rows compared {len(b0)}"
    assert band_diff < 1e-12 and band_ci < 1e-12, g
    assert donor_diff < 1e-12, g
    return g


def verdicts(band: pd.DataFrame, donor: pd.DataFrame) -> pd.DataFrame:
    B = band[band.band == "65-74"].set_index(["spec", "column", "metric"])
    D = donor.set_index(["quantity", "column", "design"])

    def bres(s, c, m, sign):
        r = B.loc[(s, c, m)]
        return dict(est=r.estimate, lo=r.lo, hi=r.hi, ok=bool(r.resolved and np.sign(r.estimate) == sign),
                    flip=bool(r.resolved and np.sign(r.estimate) == -sign))

    def dres(q, c, dsg, sign):
        r = D.loc[(q, c, dsg)]
        return dict(est=r.slope_per_decade, lo=r.lo, hi=r.hi, ok=bool(r.resolved and np.sign(r.slope_per_decade) == sign),
                    flip=bool(r.resolved and np.sign(r.slope_per_decade) == -sign))

    rows = []
    for s, dsg in (("R0", "base (age + sex)"), ("R3", "R3 covariates"), ("REG", "chip fixed effects + R3 covariates")):
        for col in ("ID_locked|all", "ID_published|all"):
            e = [bres(s, col, "H_within", -1), dres("H_i", col, dsg, -1)]
            k = [bres(s, col, "KL_obs_ref", +1), dres("K_i", col, dsg, +1)]
            if any(x["flip"] for x in e + k):
                v = "reversed"
            elif all(x["ok"] for x in e + k):
                v = "holds"
            elif any(x["ok"] for x in e) and any(x["ok"] for x in k):
                v = "partially holds"
            else:
                v = "weakened"
            rows.append(dict(statement="E5.1 lineage: entropy falls, divergence rises", column=col, band_spec=s,
                             donor_design=dsg, verdict=v,
                             dH_within=e[0]["est"], dH_within_ci=f"{e[0]['lo']:.2e} to {e[0]['hi']:.2e}",
                             H_i_slope=e[1]["est"], H_i_ci=f"{e[1]['lo']:.2e} to {e[1]['hi']:.2e}",
                             dEKL=k[0]["est"], dEKL_ci=f"{k[0]['lo']:.2e} to {k[0]['hi']:.2e}",
                             K_i_slope=k[1]["est"], K_i_ci=f"{k[1]['lo']:.2e} to {k[1]['hi']:.2e}"))
        for col in ("BIV_own|all", "BIV_ESC|all"):
            k = [bres(s, col, "KL_obs_ref", +1), dres("K_i", col, dsg, +1)]
            e_up = [bres(s, col, "H_within", +1), dres("H_i", col, dsg, +1)]
            if any(x["ok"] for x in e_up):
                v = "fails (within-donor entropy resolved positive)"
            elif all(x["ok"] for x in k):
                v = "holds"
            else:
                v = "weakened (divergence rise not resolved at both levels)"
            rows.append(dict(statement="E5.2 bivalent: divergence rises, entropy not rising", column=col, band_spec=s,
                             donor_design=dsg, verdict=v,
                             dH_within=e_up[0]["est"], dH_within_ci=f"{e_up[0]['lo']:.2e} to {e_up[0]['hi']:.2e}",
                             H_i_slope=e_up[1]["est"], H_i_ci=f"{e_up[1]['lo']:.2e} to {e_up[1]['hi']:.2e}",
                             dEKL=k[0]["est"], dEKL_ci=f"{k[0]['lo']:.2e} to {k[0]['hi']:.2e}",
                             K_i_slope=k[1]["est"], K_i_ci=f"{k[1]['lo']:.2e} to {k[1]['hi']:.2e}"))
    # E5.3: interior q bins
    lo_e = np.asarray(FC.Q_BIN_EDGES[:-1]); interior = [c for c, e in zip(QCOLS, lo_e) if 0.15 - 1e-9 <= e < 0.65 - 1e-9]
    r0neg = [c for c in interior if B.loc[("R0", c, "H_within")].resolved and B.loc[("R0", c, "H_within")].estimate < 0]
    for s in ("R3", "REG"):
        kept = [c for c in r0neg if B.loc[(s, c, "H_within")].resolved and B.loc[(s, c, "H_within")].estimate < 0]
        kl_ok = [c for c in r0neg if B.loc[(s, c, "KL_obs_ref")].resolved and B.loc[(s, c, "KL_obs_ref")].estimate > 0]
        v = "holds" if (len(kept) == len(r0neg) and len(kl_ok) == len(r0neg)) else \
            f"changed: {len(kept)}/{len(r0neg)} entropy-fall bins and {len(kl_ok)}/{len(r0neg)} divergence-rise bins kept"
        rows.append(dict(statement="E5.3 context: interior-q entropy falls while divergence rises", column="interior q bins",
                         band_spec=s, donor_design="(band level only)", verdict=v,
                         r0_resolved_negative_bins=",".join(r0neg), kept_bins=",".join(kept)))
    return pd.DataFrame(rows)


def main() -> int:
    R.verify_lock()
    OUTD.mkdir(parents=True, exist_ok=True)
    band = band_level()
    donor = donor_level()
    g = gates(band, donor)
    edges = np.asarray(FC.Q_BIN_EDGES)
    qlab = {c: f"{edges[i]:.2f}-{edges[i + 1]:.2f}" for i, c in enumerate(QCOLS)}
    band["q_bin"] = band.column.map(qlab)
    band.to_csv(OUTD / "band_level_changes.csv", index=False)
    donor.to_csv(OUTD / "donor_level_slopes.csv", index=False)
    ver = verdicts(band, donor)
    ver.to_csv(OUTD / "verdicts.csv", index=False)
    (OUTD / "reproduction_gates.json").write_text(json.dumps(g, indent=2))
    R.log_run("r03c_e5_posthoc", dict(band_rows=len(band), donor_rows=len(donor), **g))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    print(json.dumps(g, indent=2))
    print(ver.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
