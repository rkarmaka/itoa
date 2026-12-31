#!/usr/bin/env python3
"""Stage r03d (POST HOC, outside the design lock): direct category-versus-category contrasts (synthesis claim S1).

Each functional category was previously compared only with its own matched controls (r03 category_contrasts.csv). This
stage contrasts the categories with each other: Delta(A, B, m) = E(A, m) - E(B, m), where E is the category-minus-matched-
control change (older band minus 45-54). All columns of the r02 cache share donor-bootstrap replicates (weights refitted
per replicate) and donor x 1 Mb block replicates, so every contrast is bootstrapped jointly. No pass over the beta cache.

Design, decision rule and expected patterns were written before any contrast was computed:
results/itoa_framework_final/final_robustness/posthoc_category_contrasts/DESIGN.md
Gates: recomputed per-category excesses equal tables/category_contrasts.csv; exact identities hold for every pair and
replicate. Writes only to final_robustness/posthoc_category_contrasts/.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r03d_category_direct_contrasts.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402
import r03_statistics as R03  # noqa: E402  (load, summ, db, stable_map, band_stable)

import common as FC  # noqa: E402
from itoa.statistics.category_aging import holm  # noqa: E402

OUTD = R.OUT / "posthoc_category_contrasts"
SPECS = ["R0", "R1", "R2", "R3", "REG"]
BANDS_OUT = ["55-64", "65-74"]
PRIMARY_SPEC, PRIMARY_BAND = "R3", "65-74"
GROUPS = {
    "CLK": ["CLK_Horvath2013", "CLK_Hannum2013", "CLK_PhenoAge2018"],
    "PCB": ["PC_PRC2_ESC_bound", "PC_H3K27me3_own", "PC_ReprPC_own", "BIV_ESC", "BIV_own"],
    "ID": ["ID_locked", "ID_published"],
}
GROUP_PAIRS = [("CLK", "PCB"), ("CLK", "ID"), ("PCB", "ID")]
METRICS = ["D", "B", "N", "Bc", "s2", "KL_obs_ref", "KL_mu_ref", "I_exact", "H_within", "H_mu"]
DB_EXTRA = ["s2"]                                     # relative (dB) contrast, dispersion only (Bc has no dB form)
# component pairs: (name, first, second, total used for the hides/reverses flags, labels for first/second)
COMPONENTS = [
    ("quadratic", "Bc", "s2", "D", ("systematic", "dispersion")),
    ("quadratic_raw", "B", "N", "D", ("systematic", "dispersion")),
    ("information", "KL_mu_ref", "I_exact", "KL_obs_ref", ("systematic", "heterogeneity")),
    ("entropy_vs_divergence", "H_within", "KL_obs_ref", None, ("within-donor entropy", "divergence")),
]


def pattern(r1: bool, s1: float, r2: bool, s2: float, labels) -> str:
    if r1 and r2:
        return "crossover" if np.sign(s1) != np.sign(s2) else "same-direction"
    if r1:
        return f"{labels[0]}-only"
    if r2:
        return f"{labels[1]}-only"
    return "none"


def main() -> int:
    R.verify_lock()
    OUTD.mkdir(parents=True, exist_ok=True)
    cn, mets, bands, specs, X, XB, _ = R03.load()
    assert specs == SPECS
    si, mi, bi, ci = ({v: i for i, v in enumerate(a)} for a in (specs, mets, bands, cn))
    y = bi[R.YOUNG]
    st = R03.stable_map()
    cats = FC.primary_categories()
    assert len(cats) == 16 and all(c in cats for g in GROUPS.values() for c in g)

    def excess(A, s, m, b, cat, kind="difference"):
        t, k = ci[f"{cat}|treated"], ci[f"{cat}|control"]
        if kind == "dB":
            return R03.db(A[si[s], mi[m], bi[b], :, t], A[si[s], mi[m], y, :, t]) - R03.db(A[si[s], mi[m], bi[b], :, k], A[si[s], mi[m], y, :, k])
        return (A[si[s], mi[m], bi[b], :, t] - A[si[s], mi[m], y, :, t]) - (A[si[s], mi[m], bi[b], :, k] - A[si[s], mi[m], y, :, k])

    # ============================================ gate 1: per-category excesses reproduce r03 category_contrasts.csv
    saved = pd.read_csv(R.TAB / "category_contrasts.csv")
    saved = saved[saved.kind == "change"].set_index(["spec", "category", "band", "metric"])
    g1 = dict(n=0, est=0.0, lo=0.0, hi=0.0, lo_block=0.0, hi_block=0.0)
    for s in SPECS:
        for cat in cats:
            for b in bands[1:]:
                for m in mets:
                    e, eb = excess(X, s, m, b, cat), excess(XB, s, m, b, cat)
                    q = R03.summ(e[0], e[1:], eb[1:]); r = saved.loc[(s, cat, b, m)]
                    for key, qk in (("est", "estimate"), ("lo", "lo"), ("hi", "hi"), ("lo_block", "lo_block"), ("hi_block", "hi_block")):
                        g1[key] = max(g1[key], float(abs(q[qk] - getattr(r, qk))))
                    g1["n"] += 1
    g1["pass"] = bool(g1["n"] == len(saved) and max(g1[k] for k in ("est", "lo", "hi", "lo_block", "hi_block")) < 1e-12)
    assert g1["pass"], g1

    # ============================================ pairs
    primary = [(a, b_, ga, gb) for ga, gb in GROUP_PAIRS for a in GROUPS[ga] for b_ in GROUPS[gb]]
    assert len(primary) == 31
    allpairs = list(itertools.combinations(cats, 2))
    assert len(allpairs) == 120

    rows, idres = [], dict(quadratic=0.0, kl=0.0, entropy=0.0)
    for fam, plist in (("primary", primary), ("all_pairs", [(a, b_, None, None) for a, b_ in allpairs])):
        for s in SPECS:
            for b in BANDS_OUT:
                stab = R03.band_stable(st, s, b)
                cache = {}
                for a, b_, ga, gb in plist:
                    for m in METRICS:
                        d = excess(X, s, m, b, a) - excess(X, s, m, b, b_)
                        dbk = excess(XB, s, m, b, a) - excess(XB, s, m, b, b_)
                        cache[(a, b_, m)] = (d, dbk)
                        rows.append(dict(family=fam, spec=s, band=b, group_A=ga, group_B=gb, A=a, B=b_, metric=m, kind="difference",
                                         weights_stable=stab, **R03.summ(d[0], d[1:], dbk[1:])))
                    for m in DB_EXTRA:
                        d = excess(X, s, m, b, a, "dB") - excess(X, s, m, b, b_, "dB")
                        dbk = excess(XB, s, m, b, a, "dB") - excess(XB, s, m, b, b_, "dB")
                        rows.append(dict(family=fam, spec=s, band=b, group_A=ga, group_B=gb, A=a, B=b_, metric=m, kind="dB",
                                         weights_stable=stab, **R03.summ(d[0], d[1:], dbk[1:])))
                    # gate 2: exact identities on every replicate (donor and block)
                    for k_ in (0, 1):
                        c = lambda m_: cache[(a, b_, m_)][k_]  # noqa: E731
                        idres["quadratic"] = max(idres["quadratic"], float(np.nanmax(np.abs(c("D") - c("B") - c("N")))))
                        idres["kl"] = max(idres["kl"], float(np.nanmax(np.abs(c("KL_obs_ref") - c("KL_mu_ref") - c("I_exact")))))
                        idres["entropy"] = max(idres["entropy"], float(np.nanmax(np.abs(c("H_mu") - c("H_within") - c("I_exact")))))
    con = pd.DataFrame(rows)
    con["p_holm"] = np.nan
    for _, gg in con.groupby(["family", "spec", "band", "metric", "kind"]):
        con.loc[gg.index, "p_holm"] = holm(gg.p.to_numpy())
    con["resolved"] = (np.sign(con.lo) == np.sign(con.hi)) & (con.lo != 0) & (con.p_holm < 0.05)
    con["generalizes"] = con.resolved & (np.sign(con.lo_block) == np.sign(con.hi_block)) & (np.sign(con.lo_block) == np.sign(con.estimate))
    g2 = dict(max_abs_resid_quadratic=idres["quadratic"], max_abs_resid_kl=idres["kl"], max_abs_resid_entropy=idres["entropy"])
    g2["pass"] = bool(max(idres.values()) < 1e-12)
    assert g2["pass"], g2

    # ============================================ patterns
    key = ["family", "spec", "band", "A", "B"]
    cd = con[con.kind == "difference"].set_index(key + ["metric"])
    pat = []
    for (fam, s, b, a, b_), _ in con[con.kind == "difference"].groupby(key, sort=False):
        base = cd.loc[(fam, s, b, a, b_)]
        row = dict(family=fam, spec=s, band=b, group_A=base.group_A.iloc[0], group_B=base.group_B.iloc[0], A=a, B=b_,
                   weights_stable=bool(base.weights_stable.iloc[0]))
        for name, m1, m2, tot, labels in COMPONENTS:
            r1, r2 = base.loc[m1], base.loc[m2]
            row[f"{name}_pattern"] = pattern(r1.resolved, r1.estimate, r2.resolved, r2.estimate, labels)
            row[f"{name}_first_est"], row[f"{name}_second_est"] = r1.estimate, r2.estimate
            row[f"{name}_first_gen"], row[f"{name}_second_gen"] = bool(r1.generalizes), bool(r2.generalizes)
            if tot is not None:
                rt = base.loc[tot]
                comp_res = [(r1.resolved, r1.estimate), (r2.resolved, r2.estimate)]
                row[f"{name}_total_resolved"] = bool(rt.resolved)
                row[f"{name}_total_hides"] = bool((not rt.resolved) and any(rr for rr, _ in comp_res))
                row[f"{name}_total_reverses"] = bool(rt.resolved and any(rr and np.sign(e) != np.sign(rt.estimate) for rr, e in comp_res))
        pat.append(row)
    pat = pd.DataFrame(pat)

    # ============================================ group-pair verdicts (primary family)
    def direction(sub: pd.DataFrame) -> str:
        n = len(sub); pos = int((sub.resolved & (sub.estimate > 0)).sum()); neg = int((sub.resolved & (sub.estimate < 0)).sum())
        if pos >= n / 2 and neg == 0:
            return "+"
        if neg >= n / 2 and pos == 0:
            return "-"
        return "0"

    ver = []
    prim = con[(con.family == "primary") & (con.kind == "difference")]
    for s in SPECS:
        for b in BANDS_OUT:
            for ga, gb in GROUP_PAIRS:
                sub = prim[(prim.spec == s) & (prim.band == b) & (prim.group_A == ga) & (prim.group_B == gb)]
                for name, m1, m2, _tot, labels in COMPONENTS:
                    s1, s2 = sub[sub.metric == m1].set_index(["A", "B"]), sub[sub.metric == m2].set_index(["A", "B"])
                    d1, d2 = direction(s1), direction(s2)
                    if d1 != "0" and d2 != "0":
                        v = "differ in which part changes (crossover)" if d1 != d2 else "differ in amount (one group exceeds in both)"
                    elif d1 != "0":
                        v = f"differ in {labels[0]} only"
                    elif d2 != "0":
                        v = f"differ in {labels[1]} only"
                    else:
                        v = "not distinguished"
                    n = len(s1); ok = 0
                    for idx in s1.index:
                        good = True
                        for dd, ss in ((d1, s1), (d2, s2)):
                            if dd != "0":
                                r = ss.loc[idx]
                                good &= bool(r.generalizes and np.sign(r.estimate) == (1 if dd == "+" else -1))
                        ok += int(good)
                    pp = pat[(pat.family == "primary") & (pat.spec == s) & (pat.band == b) & (pat.group_A == ga) & (pat.group_B == gb)][f"{name}_pattern"]
                    ver.append(dict(spec=s, band=b, group_pair=f"{ga} - {gb}", components=name, first=m1, second=m2,
                                    n_pairs=n, first_direction=d1, second_direction=d2, verdict=v,
                                    first_resolved_pos=int((s1.resolved & (s1.estimate > 0)).sum()), first_resolved_neg=int((s1.resolved & (s1.estimate < 0)).sum()),
                                    second_resolved_pos=int((s2.resolved & (s2.estimate > 0)).sum()), second_resolved_neg=int((s2.resolved & (s2.estimate < 0)).sum()),
                                    n_pairs_generalizing=ok, strong=bool(v != "not distinguished" and ok >= n / 2),
                                    pattern_counts="; ".join(f"{k}: {c}" for k, c in pp.value_counts().items()),
                                    weights_stable=bool(R03.band_stable(st, s, b))))
    ver = pd.DataFrame(ver)

    # ============================================ overlap
    ov = pd.read_csv(R.A2 / "reference/category_overlap.csv")
    ov = ov[ov.cell_type == "Monocyte"].set_index(["row", "col"])
    ovr = []
    for a, b_, ga, gb in primary:
        ovr.append(dict(group_A=ga, group_B=gb, A=a, B=b_, n_A=int(ov.loc[(a, a), "n_row"]), n_B=int(ov.loc[(b_, b_), "n_row"]),
                        n_both=int(ov.loc[(a, b_), "n_both"]), frac_of_A=float(ov.loc[(a, b_), "frac_of_row"]),
                        frac_of_B=float(ov.loc[(b_, a), "frac_of_row"]), jaccard=float(ov.loc[(a, b_), "jaccard"])))
    ovr = pd.DataFrame(ovr)

    con.to_csv(OUTD / "pair_contrasts.csv", index=False)
    pat.to_csv(OUTD / "pair_patterns.csv", index=False)
    ver.to_csv(OUTD / "group_verdicts.csv", index=False)
    ovr.to_csv(OUTD / "overlap.csv", index=False)
    gates = dict(gate1_category_excess_reproduction=g1, gate2_exact_identities=g2)
    (OUTD / "reproduction_gates.json").write_text(json.dumps(gates, indent=2))
    R.log_run("r03d_category_direct_contrasts_posthoc", dict(gates=gates, n_rows=len(con), outputs=str(OUTD)))

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
    print(json.dumps(gates, indent=2))
    v = ver[(ver.spec == PRIMARY_SPEC) & (ver.band == PRIMARY_BAND)]
    print(v[["group_pair", "components", "first_direction", "second_direction", "verdict", "n_pairs_generalizing", "strong", "pattern_counts"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
