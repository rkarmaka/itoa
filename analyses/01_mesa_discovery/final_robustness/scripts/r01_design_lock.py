#!/usr/bin/env python3
"""Stage r01: balancing target, weights, bootstrap refits, balance diagnostics and the design lock.

Covariates only: no methylation value is read. For each specification (R0-R3) and each group (REF, 45-54, 55-64,
65-74, 75+), entropy-balancing weights standardize the group to the fixed target (pooled distribution of all 1,200
donors; categorical indicators and the first two moments of the contamination scores). The same weights are refitted
in every bootstrap replicate on the resampled donors (base weights = s01 multiplicities, same seeds), with the target
held fixed. The logit-scale regression standardization matrix (REG) is built here as well.

Writes the weight cache, balance and weight diagnostics, and reference/design_lock.json (hashes of this design and of
the locked inputs). Later stages refuse to run if any hashed file changes.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r01_design_lock.py
"""
from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

from itoa.statistics import balancing as bal  # noqa: E402
from itoa.statistics import framework as fw  # noqa: E402

PAIRS = [("65-74", "45-54"), ("45-54", "REF"), ("65-74", "REF"), ("55-64", "REF"), ("75+", "REF")]


def donors_in_s01_order() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Outcome donors then reference donors, in the order used by s01 (needed for identical multiplicities)."""
    d = R.monocyte_donors()
    out = d[d.role == "outcome"].reset_index(drop=True)
    ref = d[d.role == "reference"].reset_index(drop=True)
    dd = pd.concat([out, ref], ignore_index=True)
    cnt_out = fw.stratified_bootstrap_counts(out.age_band.to_numpy(), R.N_BOOT, R.SEED_OUTCOME)
    cnt_ref = fw.stratified_bootstrap_counts(np.zeros(len(ref)), R.N_BOOT, R.SEED_REF)
    counts = np.hstack([cnt_out, cnt_ref]).astype(np.float64)        # (B + 1, 1200); row 0 = point estimate
    return dd, counts, np.r_[np.zeros(len(out), bool), np.ones(len(ref), bool)]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="fit and diagnose weights without writing the lock")
    args = ap.parse_args()
    t0 = time.time()
    if R.LOCK_FILE.exists() and not args.dry_run:
        raise SystemExit(f"{R.LOCK_FILE} exists: the design is locked (write a new dated lock to change it)")
    for p in (R.TAB, R.CACHE, R.LOCK_FILE.parent):
        p.mkdir(parents=True, exist_ok=True)
    d, counts, is_ref = donors_in_s01_order()
    X, maps = R.design_frame(d)
    groups = d.group.to_numpy()
    gidx = {g: np.flatnonzero(groups == g) for g in R.GROUPS}
    assert {g: len(v) for g, v in gidx.items()} == R.EXPECTED_N

    # ------------------------------------------------ target (fixed) and constraint scales
    cons, target, scale = {}, {}, {}
    for s, blocks in R.SPECS.items():
        C, names = R.constraint_matrix(X, blocks)
        cons[s] = (C, names)
        target[s] = C.mean(axis=0) if C.shape[1] else np.zeros(0)
        sd = C.std(axis=0) if C.shape[1] else np.zeros(0)
        scale[s] = np.where(sd > 0, sd, 1.0)
    Dg, dnames, dkinds = R.diagnostic_matrix(d, X)
    d_target = Dg.mean(axis=0); d_sd = Dg.std(axis=0)

    # ------------------------------------------------ weights: point (row 0) and bootstrap refits
    Bp1 = counts.shape[0]
    W = {s: np.full((Bp1, len(d)), np.nan) for s in R.SPECS}
    W2 = {s: {g: np.full(Bp1, np.nan) for g in R.GROUPS} for s in R.SPECS}
    ok = {s: {g: np.zeros(Bp1, bool) for g in R.GROUPS} for s in R.SPECS}
    ess = {s: {g: np.full(Bp1, np.nan) for g in R.GROUPS} for s in R.SPECS}
    mwr = {s: {g: np.full(Bp1, np.nan) for g in R.GROUPS} for s in R.SPECS}
    fit_rows = []
    for s in R.SPECS:
        C, names = cons[s]
        for g in R.GROUPS:
            ix = gidx[g]; n_g = len(ix)
            for r in range(Bp1):
                c = counts[r, ix]
                if C.shape[1] == 0:
                    w = c / c.sum(); conv = True; it = 0; imb = 0.0; reason = "equal weights"
                else:
                    res = bal.entropy_balance(C[ix], target[s], base=c, scale=scale[s], tol=R.EB_TOL, max_iter=R.EB_MAX_ITER)
                    w, conv, it, imb, reason = res["weights"], res["converged"], res["n_iter"], res["max_std_imbalance"], res["reason"]
                if conv:
                    W[s][r, ix] = w
                    W2[s][g][r] = bal.draw_level_w2(w, c)
                    ok[s][g][r] = True
                    ess[s][g][r] = 1.0 / np.sum(w * w)                    # donor-level Kish ESS
                    mwr[s][g][r] = float(np.max(w / np.where(c > 0, c, np.inf)) * n_g)   # max draw weight x n
                if r == 0:
                    fit_rows.append(dict(spec=s, group=g, n=n_g, n_constraints=C.shape[1], converged=conv, n_iter=it,
                                         max_std_imbalance=imb, reason=reason))
        print(f"{s}: weights fitted ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------ weight summaries and stability flags
    wrows = []
    for s in R.SPECS:
        for g in R.GROUPS:
            ix = gidx[g]; n_g = len(ix)
            w0 = W[s][0, ix]
            fail = int((~ok[s][g][1:]).sum())
            e = ess[s][g][1:][ok[s][g][1:]]
            m = mwr[s][g][1:][ok[s][g][1:]]
            row = dict(spec=s, group=g, n=n_g, converged=bool(ok[s][g][0]),
                       ess=float(1 / np.sum(w0 ** 2)) if ok[s][g][0] else np.nan,
                       ess_frac=float(1 / np.sum(w0 ** 2) / n_g) if ok[s][g][0] else np.nan,
                       max_weight_ratio=float(np.max(w0) * n_g) if ok[s][g][0] else np.nan,
                       min_weight_ratio=float(np.min(w0) * n_g) if ok[s][g][0] else np.nan,
                       weight_cv=float(np.std(w0) / np.mean(w0)) if ok[s][g][0] else np.nan,
                       weight_p99_ratio=float(np.quantile(w0, 0.99) * n_g) if ok[s][g][0] else np.nan,
                       boot_failed=fail, boot_fail_frac=fail / (Bp1 - 1),
                       boot_ess_frac_median=float(np.median(e) / n_g) if e.size else np.nan,
                       boot_ess_frac_p05=float(np.quantile(e, 0.05) / n_g) if e.size else np.nan,
                       boot_max_weight_ratio_p95=float(np.quantile(m, 0.95)) if m.size else np.nan,
                       boot_max_weight_ratio_max=float(np.max(m)) if m.size else np.nan)
            row["stable"] = bool(row["converged"] and row["ess_frac"] >= R.STABLE_MIN_ESS_FRAC
                                 and row["max_weight_ratio"] <= R.STABLE_MAX_WEIGHT_RATIO
                                 and row["boot_fail_frac"] <= R.STABLE_MAX_FAIL_FRAC)
            wrows.append(row)
    wsum = pd.DataFrame(wrows)
    wsum.to_csv(R.TAB / "weights_summary.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(R.TAB / "weights_point_fits.csv", index=False)

    # ------------------------------------------------ balance diagnostics (point weights)
    brow, prow = [], []
    for s in R.SPECS:
        for g in R.GROUPS:
            ix = gidx[g]
            w = W[s][0, ix]
            if not np.isfinite(w).all():
                continue
            for j, (nm, kd) in enumerate(zip(dnames, dkinds)):
                m, v = bal.weighted_mean_var(Dg[ix, j], w)
                brow.append(dict(spec=s, group=g, term=nm, kind=kd, weighted_mean=m, target_mean=d_target[j],
                                 smd_vs_target=bal.standardized_difference(m, d_target[j], d_sd[j]),
                                 var_ratio_vs_target=(v / d_sd[j] ** 2) if kd == "continuous" else np.nan))
        for a, b in PAIRS:
            ia, ib = gidx[a], gidx[b]
            wa, wb = W[s][0, ia], W[s][0, ib]
            if not (np.isfinite(wa).all() and np.isfinite(wb).all()):
                continue
            for j, (nm, kd) in enumerate(zip(dnames, dkinds)):
                ma, va = bal.weighted_mean_var(Dg[ia, j], wa); mb, vb = bal.weighted_mean_var(Dg[ib, j], wb)
                prow.append(dict(spec=s, pair=f"{a} vs {b}", term=nm, kind=kd,
                                 smd=bal.standardized_difference(ma, mb, d_sd[j]),
                                 var_ratio=(va / vb) if kd == "continuous" and vb > 0 else np.nan))
    bal_g = pd.DataFrame(brow); bal_p = pd.DataFrame(prow)
    bal_g.to_csv(R.TAB / "balance_by_group.csv", index=False)
    bal_p.to_csv(R.TAB / "balance_pairwise.csv", index=False)
    # constraint terms actually balanced (pooled levels; contamination moments): check point imbalance
    cons_chk = []
    for s in R.WEIGHTED_SPECS:
        C, names = cons[s]
        for g in R.GROUPS:
            w = W[s][0, gidx[g]]
            if np.isfinite(w).all():
                cons_chk.append(dict(spec=s, group=g, max_abs_std_imbalance=float(np.max(np.abs((w @ C[gidx[g]] - target[s]) / scale[s])))))
    pd.DataFrame(cons_chk).to_csv(R.TAB / "balance_constraint_check.csv", index=False)

    # summary: max |SMD| over the primary pairs, by term family and spec
    prim = bal_p[bal_p.pair.isin(["65-74 vs 45-54", "45-54 vs REF", "65-74 vs REF"])]
    fam = np.select([prim.term.str.startswith("rgs code"), prim.term.str.startswith("rgs pooled"),
                     prim.term.str.startswith("chip lot pooled"), prim.term.str.startswith("chip lot"),
                     prim.term.str.startswith("row")],
                    ["race/gender/site, original 18 codes", "race/gender/site, pooled (balanced) levels",
                     "chip lot, pooled (balanced) levels", "chip lot, original 17 prefixes", "array row"],
                    prim.term.to_numpy())
    summ_bal = prim.assign(abs_smd=prim.smd.abs(), family=fam).groupby(["spec", "family"]).abs_smd.max().unstack(0)
    summ_bal.to_csv(R.TAB / "balance_max_abs_smd_primary_pairs.csv")

    # ------------------------------------------------ REG: logit-scale covariate standardization (secondary)
    G = np.column_stack([(groups == g).astype(float) for g in R.GROUPS])
    Zc, zn = R.constraint_matrix(X, ["rgs", "row"])
    chips = d.chip.astype(np.int64).astype(str).to_numpy()
    ch_lv = sorted(set(chips))
    Zchip = np.column_stack([(chips == c).astype(float) for c in ch_lv[1:]])
    Zcont = X[R.CONTAM].to_numpy(float)
    Z = np.column_stack([Zc, Zchip, Zcont])
    z_star = Z.mean(axis=0)
    st = bal.covariate_standardizer(G, Z, z_star)
    shrink = []
    for g in R.GROUPS:
        ix = gidx[g]
        shrink.append(dict(group=g, n=len(ix), sum_hZ=float(st["h_Z"][ix].sum()),
                           expected_null_fraction_of_N_removed=float(st["h_Z"][ix].sum() / (len(ix) - 1))))
    reg_info = dict(n_covariate_columns=int(Z.shape[1]), n_rgs_row=len(zn), n_chip=int(Zchip.shape[1]),
                    n_contam=len(R.CONTAM), design_rank=st["rank"], design_columns=st["p"], z_star="mean over 1,200 donors")
    pd.DataFrame(shrink).to_csv(R.TAB / "reg_null_shrinkage.csv", index=False)

    # ------------------------------------------------ cache and lock
    cache = R.CACHE / "weights_v1.npz"
    np.savez_compressed(cache, donor_code=d.donor_code.to_numpy().astype(str), group=groups.astype(str),
                        is_ref=is_ref, counts=counts.astype(np.int32), specs=np.array(list(R.SPECS)),
                        **{f"W_{s}": W[s] for s in R.SPECS},
                        **{f"W2_{s}_{g}": W2[s][g] for s in R.SPECS for g in R.GROUPS},
                        **{f"ok_{s}_{g}": ok[s][g] for s in R.SPECS for g in R.GROUPS},
                        reg_A=st["A"], reg_hZ=st["h_Z"])
    rel = lambda p: str(Path(p).resolve().relative_to(R.REPO))  # noqa: E731
    hashed = [R.HERE / "rcommon.py", Path(__file__), cache, R.A2 / "reference/lock.json", R.A2 / "metadata/cohorts_with_ids.csv",
              R.A2 / "reference/categories.json", R.A2 / "reference/matched_controls.csv.gz",
              R.A2 / "reference/cpg_features.csv.gz", R.A2 / "reference/baseline_features.csv.gz",
              R.A2 / "reference/category_definitions.csv", R.BASE_META, R.BASE_PAIRS,
              R.FW_DIR / "s01_compute_moments.py", R.FW_DIR / "common.py",
              R.FW_CACHE / "stage1_category_replicates_primary.npz", R.REPO / "src/itoa/statistics/balancing.py",
              R.REPO / "src/itoa/statistics/framework.py"]
    lock = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                statement=("Written before any covariate-adjusted methylation statistic was computed. Only covariates "
                           "(GEO characteristics) were examined. Unadjusted results were already known from the "
                           "manuscript."),
                target=R.TARGET, specs=R.SPECS, final_spec=R.FINAL_SPEC, pool_rule=dict(min=R.POOL_MIN, groups=R.POOL_GROUPS),
                stability_criteria=dict(min_ess_frac=R.STABLE_MIN_ESS_FRAC, max_weight_ratio=R.STABLE_MAX_WEIGHT_RATIO,
                                        max_boot_fail_frac=R.STABLE_MAX_FAIL_FRAC),
                stability=wsum[["spec", "group", "stable"]].to_dict("records"),
                constraint_names={s: cons[s][1] for s in R.SPECS}, reg=reg_info,
                n_boot=R.N_BOOT, seeds=dict(outcome=R.SEED_OUTCOME, reference=R.SEED_REF, block=R.SEED_BLOCK),
                hashes={rel(p): R.sha256(p) for p in hashed})
    if not args.dry_run:
        R.LOCK_FILE.write_text(json.dumps(lock, indent=2, default=str))
    R.log_run("r01_design_lock", dict(seconds=round(time.time() - t0), reg=reg_info))
    pd.set_option("display.width", 250)
    print(wsum.to_string()); print(summ_bal.round(3).to_string()); print(pd.DataFrame(shrink).to_string())
    print(json.dumps(reg_info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
