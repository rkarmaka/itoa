"""Identity-fidelity study, stage 05: monocyte marker-fidelity age test in MESA GSE56046.

Runs only if results/identity_fidelity/04_lock/lock.json records 'proceed' and every hashed file
and the constants still match. Primary outcome per evaluation donor:
    E_i = D_id,i - D_control,i,  D = mean over panel sites of (beta_ij - q_j)^2,
q = mean of the 94 frozen 45-49 reference donors (same array, same preprocessing). Age is the
recorded age (per decade), cross-sectional. Writes results/identity_fidelity/05_monocyte_age/.
Usage: .venv/bin/python -I analyses/identity_fidelity/05_monocyte_age.py [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itoa.core.metrics import cohort  # noqa: E402
from itoa.io.mesa import load_beta_cache  # noqa: E402
from itoa.statistics import marker_fidelity as mf  # noqa: E402


def verify_lock() -> dict:
    lock = json.loads((C.LOCK / "lock.json").read_text())
    if lock["decision"] != "proceed":
        raise SystemExit(f"Lock decision is {lock['decision']}; the age test is not run.")
    if lock["constants_sha256"] != C.constants_hash():
        raise SystemExit("Constants changed after the lock.")
    bad = [f for f, h in lock["files"].items() if C.sha256(C.REPO / f) != h]
    if bad:
        raise SystemExit(f"Locked files changed: {bad}")
    return lock


def design(df: pd.DataFrame, kind: str) -> np.ndarray:
    cols = [np.ones(len(df)), df.ExactAge.to_numpy(float) / C.DECADE]
    if kind in ("full", "nochip"):
        cols += [pd.get_dummies(df.racegendersite.astype(str), drop_first=True, dtype=float).to_numpy().T]
        cols += [df[c].to_numpy(float) for c in C.CONTAMINATION]
    if kind == "full":
        cols += [pd.get_dummies(df.chip.astype(str), drop_first=True, dtype=float).to_numpy().T]
    return np.column_stack([np.atleast_2d(c).T if np.ndim(c) == 1 else c.T for c in cols])


def hc3_safe(X, y, term=1):
    """HC3 after dropping leverage-1 rows (singleton categories), which do not move the estimate."""
    xtx = np.linalg.pinv(X.T @ X); h = np.einsum("ij,jk,ik->i", X, xtx, X)
    keep = h < 1 - 1e-8
    Xk = X[keep]; Xk = Xk[:, np.abs(Xk).sum(0) > 0]
    # remove columns made redundant by the dropped rows
    q, r = np.linalg.qr(Xk); ind = np.abs(np.diag(r)) > 1e-10 * np.abs(np.diag(r)).max()
    return mf.hc3(Xk[:, ind], y[keep], term)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    lock = verify_lock()
    out = C.prepare(C.AGE, a.overwrite)
    ident = pd.read_csv(C.PANEL / "identity_panel.csv", index_col=0)
    draws = pd.read_csv(C.PANEL / "control_draws.csv", dtype={"draw": str})
    donors = pd.read_csv(C.AUDIT / "mesa_donors.csv", dtype={"DonorID": str, "chip": str, "racegendersite": str})
    donors = donors[donors.Role.isin(["reference", "evaluation"])].reset_index(drop=True)
    chips = pd.read_csv(C.AUDIT / "mesa_chip_support.csv", dtype={"chip": str}).set_index("chip")

    # ---- methylation at every site any analysis needs
    need = pd.Index(ident.index).append(pd.Index(draws.control_probe)).unique()
    cache = load_beta_cache(C.MESA_CACHE)
    row = pd.Series(np.arange(len(cache["probe_ids"])), index=cache["probe_ids"].astype(str))
    col = {s: i for i, s in enumerate(cache["samples"].astype(str))}
    rr = row.reindex(need).to_numpy(); order = np.argsort(rr)
    cc = np.array([col[d] for d in donors.DonorID])
    B = np.empty((len(need), len(donors)))
    B[order] = np.asarray(cache["beta"][rr[order]], dtype=np.float64)[:, cc]
    beta = pd.DataFrame(B.T, index=donors.DonorID, columns=need)      # donors x sites
    if not np.isfinite(beta.to_numpy()).all():
        raise ValueError("Missing values at locked sites")
    ref = donors.Role.eq("reference").to_numpy(); ev = ~ref
    q = beta[ref].mean(axis=0)                                           # float64 reference
    E = donors[ev].reset_index(drop=True)
    bev = beta[ev]

    # ---- donor outcomes
    sign = ident.sign
    prim = draws[draws.draw == "0"].set_index("identity_probe")
    ctrl0 = prim.loc[ident.index, "control_probe"].to_numpy()
    outc = pd.DataFrame(index=E.DonorID)
    D = lambda sites: mf.mean_squared_distance(bev[sites].to_numpy(), q[sites].to_numpy())
    outc["D_id"] = D(ident.index); outc["D_control"] = D(ctrl0); outc["E"] = outc.D_id - outc.D_control
    outc["S_id"] = mf.signed_score(bev[ident.index].to_numpy(), sign.to_numpy())
    outc["S_control"] = mf.signed_score(bev[ctrl0].to_numpy(), sign.to_numpy())
    outc["S_diff"] = outc.S_id - outc.S_control
    hypo = ident.index[ident.direction == "hypo"]; hypo_c = prim.loc[hypo, "control_probe"].to_numpy()
    outc["S_id_hypo"] = mf.signed_score(bev[hypo].to_numpy(), sign[hypo].to_numpy())
    outc["S_control_hypo"] = mf.signed_score(bev[hypo_c].to_numpy(), sign[hypo].to_numpy())
    outc["S_diff_hypo"] = outc.S_id_hypo - outc.S_control_hypo
    outc["mean_beta_id"] = bev[ident.index].mean(axis=1).to_numpy(); outc["mean_beta_control"] = bev[ctrl0].mean(axis=1).to_numpy()
    for k in range(1, C.N_CONTROL_DRAWS):
        g = draws[draws.draw == str(k)]
        outc[f"E_draw{k}"] = D(g.identity_probe) - D(g.control_probe)
    g = draws[draws.draw == "chromatin"]
    outc["D_id_chromatin"] = D(g.identity_probe); outc["D_control_chromatin"] = D(g.control_probe)
    outc["E_chromatin"] = outc.D_id_chromatin - outc.D_control_chromatin
    outc.insert(0, "ExactAge", E.ExactAge.to_numpy())
    outc.to_csv(out / "donor_outcomes.csv")

    # ---- models
    usable = E.chip.map(chips.usable_age_coverage).fillna(False).to_numpy(bool)
    models = {"primary_full": (E, "full"), "no_chip": (E, "nochip"), "unadjusted": (E, "unadj"),
              "usable_chips_full": (E[usable].reset_index(drop=True), "full")}
    ycols = [c for c in outc.columns if c != "ExactAge"]
    rows, boot_store = [], {}
    for name, (df, kind) in models.items():
        X = design(df, kind); Y = outc.loc[df.DonorID, ycols].to_numpy(float)
        est = mf.ols(X, Y)[1]
        rng = np.random.default_rng(C.BOOT_SEED)
        bt = mf.bootstrap_term(X, Y, 1, C.N_BOOT, rng); boot_store[name] = bt
        lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
        for j, y in enumerate(ycols):
            r = dict(model=name, outcome=y, n_donors=len(df), n_params=X.shape[1], rank=int(np.linalg.matrix_rank(X)),
                     estimate_per_decade=est[j], boot_ci_low=lo[j], boot_ci_high=hi[j], boot_se=bt[:, j].std(ddof=1))
            if y in ("E", "D_id", "D_control", "S_id", "S_control", "S_diff", "E_chromatin"):
                e3, se3 = hc3_safe(X, Y[:, j]); r.update(hc3_estimate=e3, hc3_se=se3)
            rows.append(r)
    slopes = pd.DataFrame(rows)

    # ---- reference re-estimation bootstrap (primary model)
    X = design(E, "full"); rng = np.random.default_rng(C.BOOT_SEED + 1)
    ref_b = beta[ref].to_numpy(); ev_id = bev[ident.index].to_numpy(); ev_c = bev[ctrl0].to_numpy()
    cols_id = [beta.columns.get_loc(s) for s in ident.index]; cols_c = [beta.columns.get_loc(s) for s in ctrl0]
    rb = np.empty((C.N_BOOT, 3))
    for b in range(C.N_BOOT):
        qr = ref_b[rng.integers(0, ref_b.shape[0], ref_b.shape[0])].mean(axis=0)
        i = rng.integers(0, len(E), len(E))
        did = ((ev_id[i] - qr[cols_id]) ** 2).mean(axis=1); dc = ((ev_c[i] - qr[cols_c]) ** 2).mean(axis=1)
        rb[b] = np.linalg.pinv(X[i])[1] @ np.column_stack([did, dc, did - dc])
    for j, y in enumerate(["D_id", "D_control", "E"]):
        lo, hi = np.percentile(rb[:, j], [2.5, 97.5])
        base = slopes[(slopes.model == "primary_full") & (slopes.outcome == y)].iloc[0]
        slopes.loc[len(slopes)] = dict(model="primary_full_reference_resampled", outcome=y, n_donors=len(E),
                                       n_params=X.shape[1], rank=int(np.linalg.matrix_rank(X)),
                                       estimate_per_decade=base.estimate_per_decade, boot_ci_low=lo, boot_ci_high=hi,
                                       boot_se=rb[:, j].std(ddof=1))
    slopes.to_csv(out / "slopes.csv", index=False)

    # ---- per-site adjusted slopes (descriptive)
    Xf = design(E, "full")
    ps = pd.DataFrame({"probe": list(ident.index) + list(ctrl0),
                       "panel": ["identity"] * len(ident) + ["control"] * len(ctrl0),
                       "sign": list(sign) + list(sign),
                       "slope_per_decade": mf.ols(Xf, bev[list(ident.index) + list(ctrl0)].to_numpy())[1]})
    ps["signed_slope"] = ps.sign * ps.slope_per_decade
    ps.to_csv(out / "per_site_slopes.csv", index=False)

    # ---- descriptive band decomposition (exact identity; evaluation donors; reference donors in-sample)
    bands = []
    bandv = (np.floor(E.ExactAge / 5) * 5).astype(int).to_numpy()
    for panel, sites in [("identity", ident.index), ("control", ctrl0)]:
        qq = q[sites].to_numpy()
        sets = [("reference (in-sample)", beta[ref][sites].to_numpy())] + \
               [(f"{b}-{b + 4}" if b < 80 else "80-83", bev[sites].to_numpy()[bandv == b]) for b in sorted(set(bandv))]
        for lab, p in sets:
            c = cohort(p, qq)
            bands.append(dict(panel=panel, band=lab, n_donors=len(p), total=c["total_distortion"], mean_shift=c["drift"],
                              dispersion=c["individual_dispersion"], dispersion_share=c["individual_dispersion"] / c["total_distortion"]))
    bands = pd.DataFrame(bands); bands.to_csv(out / "band_decomposition.csv", index=False)

    # ---- meaningful-effect classification
    me = lock["meaningful_effects"]
    def classify(r, delta):
        half = (r.boot_ci_high - r.boot_ci_low) / 2
        return dict(meaningful_effect=delta, ci_half_width=half, resolved=bool(half <= delta / 2),
                    ci_excludes_zero=bool(r.boot_ci_low > 0 or r.boot_ci_high < 0),
                    ci_within_plus_minus_delta=bool(r.boot_ci_low > -delta and r.boot_ci_high < delta),
                    ci_excludes_plus_delta=bool(r.boot_ci_high < delta), ci_excludes_minus_delta=bool(r.boot_ci_low > -delta))
    key = []
    for model in ["primary_full", "primary_full_reference_resampled", "no_chip", "unadjusted", "usable_chips_full"]:
        for y, delta in [("E", me["excess_per_decade"]), ("D_id", me["excess_per_decade"]), ("D_control", me["excess_per_decade"]),
                         ("E_chromatin", me["excess_per_decade"]), ("S_id", me["signed_per_decade"]),
                         ("S_control", me["signed_per_decade"]), ("S_diff", me["signed_per_decade"])]:
            s = slopes[(slopes.model == model) & (slopes.outcome == y)]
            if len(s):
                r = s.iloc[0]; key.append(dict(model=model, outcome=y, estimate=r.estimate_per_decade,
                                               ci_low=r.boot_ci_low, ci_high=r.boot_ci_high, **classify(r, delta)))
    key = pd.DataFrame(key); key.to_csv(out / "key_results.csv", index=False)
    draw_rows = slopes[(slopes.model == "primary_full") & slopes.outcome.str.match(r"^E(_draw\d+)?$")]
    res = dict(lock_written=lock["written_utc"], n_evaluation=len(E), n_reference=int(ref.sum()),
               n_identity_sites=len(ident), n_hypo=len(hypo), n_usable_chip_donors=int(usable.sum()),
               reference_mean_D_id=float(mf.mean_squared_distance(beta[ref][ident.index].to_numpy(), q[ident.index].to_numpy()).mean()),
               evaluation_mean=outc[["D_id", "D_control", "E", "S_id", "S_control"]].mean().to_dict(),
               control_draw_E_slopes=dict(min=float(draw_rows.estimate_per_decade.min()), max=float(draw_rows.estimate_per_decade.max()),
                                          n_ci_excluding_zero=int(((draw_rows.boot_ci_low > 0) | (draw_rows.boot_ci_high < 0)).sum()),
                                          n=len(draw_rows)),
               key=key.to_dict("records"))
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print(key.round(6).to_string())
    print(bands.round(6).to_string())
    print(json.dumps({k: v for k, v in res.items() if k != "key"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
