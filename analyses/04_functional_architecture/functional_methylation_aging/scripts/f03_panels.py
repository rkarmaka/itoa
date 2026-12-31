"""Stage f03: CpG categories, overlaps, mutually exclusive subsets and matched non-category controls (age-blind).

Categories are defined only from external annotations (Roadmap, ENCODE, EpiMap, Loyfer, published clocks); MESA enters
only through the held-out reference subsets' baseline features used for matching. Categories are cell-type-specific
where the annotation is ('own' = E029 / ENCODE monocyte files for monocyte analyses, E043 / ENCODE CD4 files for CD4).

Matching (per cell type, category, specification): treated = category CpGs (seeded subsample of 20,000 when larger),
pool = CpGs outside the category's family exclusion set; exact strata and box calipers from fcommon.MATCH_SPECS;
k controls per treated CpG by category size (fcommon.K_RULE); nearest-first, without replacement, round-robin
(itoa.statistics.panel_contrast.knn_match). Treated CpGs without any in-caliper control are excluded from contrasts.
Outputs: reference/categories.json, category_definitions.csv, category_overlap.csv, matched_controls.csv.gz,
results/matching_balance.csv, results/matching_summary.csv.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

from itoa.statistics import category_aging as ca  # noqa: E402
from itoa.statistics import panel_contrast as pc  # noqa: E402

CELLS = ("Monocyte", "CD4")
BIV_STATES = {"10_TssBiv", "11_BivFlnk"}
PCG_STATES15 = {"10_TssBiv", "11_BivFlnk", "12_EnhBiv", "13_ReprPC", "14_ReprPCWk"}
PCG_STATES18 = {"TssBiv", "EnhBiv", "ReprPC", "ReprPCWk"}
ALL_CLOCKS = list(F.CLOCKS_PRIMARY) + list(F.CLOCKS_SECONDARY)

# name, family, tier, evidence, definition (text), function(u, cell) -> bool array
DEFS = []


def d(name, family, tier, evidence, text, fn):
    DEFS.append(dict(category=name, family=family, tier=tier, evidence=evidence, definition=text, fn=fn))


own = lambda c: F.OWN_EPIGENOME[c]  # noqa: E731
d("ID_published", "identity", "primary", "published atlas markers (Loyfer 2023 Table S12)",
  "Table S12 Blood-Mono+Macro and Blood-T markers passing base QC (42)", lambda u, c: u.id_published_all)
d("ID_published_mono", "identity", "secondary", "published atlas markers", "Table S12 Blood-Mono+Macro (23)",
  lambda u, c: u.id_published_mono)
d("ID_published_T", "identity", "secondary", "published atlas markers", "Table S12 Blood-T (broad T; 19)",
  lambda u, c: u.id_published_T)
d("ID_locked", "identity", "primary", "atlas-derived custom panel (Loyfer WGBS, donor-robust)",
  "base locked lineage-identity panel (8,577)", lambda u, c: u.id_locked)
d("ID_LI_top5", "identity", "secondary", "atlas-derived continuous score (no donor-robustness requirement)",
  "top 5% of Loyfer monocyte-vs-CD4 lineage information JSD(q_mono, q_CD4)", lambda u, c: u.li_top5)
d("PC_PRC2_ESC_bound", "polycomb", "primary", "experimental binding (ChIP-seq, ESC)",
  "EZH2 (ENCFF414CAB) or SUZ12 (ENCFF671SZQ, ENCFF938PCI) peak in H1 hESC",
  lambda u, c: u.peak_EZH2_H1 | u.peak_SUZ12_H1 | u.peak_SUZ12_H1_USC)
d("PC_PRC2_lymphoid_bound", "polycomb", "secondary", "experimental binding (ChIP-seq, lymphoid lines/B cells)",
  "EZH2 peak in GM12878, primary B cells or DND-41, or SUZ12 peak in GM12878",
  lambda u, c: u.peak_EZH2_GM12878 | u["peak_EZH2_B_cell"] | u["peak_EZH2_DND-41"] | u.peak_SUZ12_GM12878)
d("PC_H3K27me3_own", "polycomb", "primary", "direct histone ChIP-seq (own cell type)",
  "H3K27me3 replicated peak in the own cell type (ENCODE CD14 monocytes / CD4 T cells)",
  lambda u, c: u[f"peak_H3K27me3_{c}"])
d("PC_ReprPC_own", "polycomb", "primary", "inferred chromatin state (Roadmap 15-state)",
  "13_ReprPC in the own Roadmap epigenome (E029 / E043)", lambda u, c: u[f"chmm15_{own(c)}"] == "13_ReprPC")
d("PC_ReprPCWk_own", "polycomb", "secondary", "inferred chromatin state", "14_ReprPCWk in the own epigenome",
  lambda u, c: u[f"chmm15_{own(c)}"] == "14_ReprPCWk")
d("PC_ReprPC_ESC", "polycomb", "secondary", "inferred chromatin state (ESC)", "13_ReprPC in E003 (H1)",
  lambda u, c: u[f"chmm15_{F.ESC_EPIGENOME}"] == "13_ReprPC")
d("BIV_ESC", "bivalent", "primary", "inferred chromatin state (ESC; developmental bivalency)",
  "10_TssBiv or 11_BivFlnk in E003 (H1)", lambda u, c: u[f"chmm15_{F.ESC_EPIGENOME}"].isin(BIV_STATES))
d("BIV_own", "bivalent", "primary", "inferred chromatin state (adult own cell type)",
  "10_TssBiv or 11_BivFlnk in the own epigenome", lambda u, c: u[f"chmm15_{own(c)}"].isin(BIV_STATES))
d("BIV_K4K27_ESC", "bivalent", "secondary", "direct histone ChIP-seq co-occupancy (ESC; population level)",
  "H3K4me3 and H3K27me3 replicated peaks both overlapping the CpG in H1", lambda u, c: u.peak_H3K4me3_H1 & u.peak_H3K27me3_H1)
d("BIV_K4K27_own", "bivalent", "secondary", "direct histone ChIP-seq co-occupancy (own cell type)",
  "H3K4me3 and H3K27me3 peaks both overlapping the CpG in the own cell type",
  lambda u, c: u[f"peak_H3K4me3_{c}"] & u[f"peak_H3K27me3_{c}"])
d("BIV_ESC_persistent", "bivalent", "secondary", "inferred states (ESC and adult)",
  "bivalent in E003 and in the own epigenome",
  lambda u, c: u[f"chmm15_{F.ESC_EPIGENOME}"].isin(BIV_STATES) & u[f"chmm15_{own(c)}"].isin(BIV_STATES))
d("BIV_ESC_resolved_active", "bivalent", "secondary", "inferred states (ESC and adult)",
  "bivalent in E003; 1_TssA or 2_TssAFlnk in the own epigenome",
  lambda u, c: u[f"chmm15_{F.ESC_EPIGENOME}"].isin(BIV_STATES) & u[f"chmm15_{own(c)}"].isin({"1_TssA", "2_TssAFlnk"}))
d("BIV_ESC_resolved_repressed", "bivalent", "secondary", "inferred states (ESC and adult)",
  "bivalent in E003; 13_ReprPC, 14_ReprPCWk or 15_Quies in the own epigenome",
  lambda u, c: u[f"chmm15_{F.ESC_EPIGENOME}"].isin(BIV_STATES) &
  u[f"chmm15_{own(c)}"].isin({"13_ReprPC", "14_ReprPCWk", "15_Quies"}))
d("BIV_adult_specific", "bivalent", "secondary", "inferred states (ESC and adult)",
  "bivalent in the own epigenome; no bivalent state (10-12) in E003",
  lambda u, c: u[f"chmm15_{own(c)}"].isin(BIV_STATES) & ~u[f"chmm15_{F.ESC_EPIGENOME}"].isin(
      {"10_TssBiv", "11_BivFlnk", "12_EnhBiv"}))
for name in ALL_CLOCKS:
    d(f"CLK_{name}", "clock", "primary" if name in F.CLOCKS_PRIMARY else "secondary",
      "age-predictive selection (published clock)", f"{name} clock CpGs (cg probes)", lambda u, c, n=name: u[f"clk_{n}"])
d("CLK_union3", "clock", "secondary", "age-predictive selection", "union of Horvath 2013, Hannum 2013, PhenoAge 2018",
  lambda u, c: u.clk_Horvath2013 | u.clk_Hannum2013 | u.clk_PhenoAge2018)


def _sign3(u):
    s = np.column_stack([np.sign(u[f"coef_{n}"].fillna(0).to_numpy()) for n in F.CLOCKS_PRIMARY])
    return (s > 0).any(axis=1) & ~(s < 0).any(axis=1), (s < 0).any(axis=1) & ~(s > 0).any(axis=1)


d("CLK_union3_poscoef", "clock", "secondary", "age-predictive selection",
  "union-3 CpGs with only positive published coefficients", lambda u, c: _sign3(u)[0])
d("CLK_union3_negcoef", "clock", "secondary", "age-predictive selection",
  "union-3 CpGs with only negative published coefficients", lambda u, c: _sign3(u)[1])
d("REG_TssA_own", "regulatory", "primary", "inferred chromatin state", "1_TssA in the own epigenome",
  lambda u, c: u[f"chmm15_{own(c)}"] == "1_TssA")
d("REG_TssFlnk_own", "regulatory", "secondary", "inferred chromatin state", "2_TssAFlnk in the own epigenome",
  lambda u, c: u[f"chmm15_{own(c)}"] == "2_TssAFlnk")
d("REG_Enh_own", "regulatory", "primary", "inferred chromatin state (H3K4me1-defined; activity not resolved)",
  "6_EnhG or 7_Enh in the own epigenome", lambda u, c: u[f"chmm15_{own(c)}"].isin({"6_EnhG", "7_Enh"}))
d("REG_EnhActive_own", "regulatory", "secondary", "inferred chromatin state (H3K27ac-defined, EpiMap 18-state)",
  "EnhA1 or EnhA2 in the EpiMap 18-state model of the own cell type (different donors)",
  lambda u, c: u[f"epimap18_{c}"].isin({"EnhA1", "EnhA2"}))
d("REG_Tx_own", "regulatory", "primary", "inferred chromatin state", "4_Tx or 5_TxWk (transcribed gene body)",
  lambda u, c: u[f"chmm15_{own(c)}"].isin({"4_Tx", "5_TxWk"}))
d("REG_Het_own", "regulatory", "primary", "inferred chromatin state", "9_Het (H3K9me3 constitutive heterochromatin)",
  lambda u, c: u[f"chmm15_{own(c)}"] == "9_Het")
d("REG_ZNF_own", "regulatory", "secondary", "inferred chromatin state", "8_ZNF/Rpts",
  lambda u, c: u[f"chmm15_{own(c)}"] == "8_ZNF/Rpts")
d("REG_Quies_own", "regulatory", "primary", "inferred chromatin state", "15_Quies (quiescent)",
  lambda u, c: u[f"chmm15_{own(c)}"] == "15_Quies")
d("REG_CTCF_own", "regulatory", "primary", "experimental binding (CTCF ChIP-seq, own cell type)",
  "CTCF IDR peak in the own cell type (ENCODE4)", lambda u, c: u[f"peak_CTCF_{c}"])


# ---- alternative chromatin annotations (sensitivity): EpiMap 18-state (different donors) and H9 (E008) bivalency
for nm, fam, states, txt in [("ALT18_ReprPC_own", "polycomb", {"ReprPC"}, "ReprPC"), ("ALT18_Biv_own", "bivalent", {"TssBiv"}, "TssBiv"),
                             ("ALT18_TssA_own", "regulatory", {"TssA"}, "TssA"),
                             ("ALT18_Enh_own", "regulatory", {"EnhG1", "EnhG2", "EnhA1", "EnhA2", "EnhWk"}, "EnhG1/EnhG2/EnhA1/EnhA2/EnhWk"),
                             ("ALT18_Tx_own", "regulatory", {"Tx", "TxWk"}, "Tx/TxWk"), ("ALT18_Het_own", "regulatory", {"Het"}, "Het"),
                             ("ALT18_Quies_own", "regulatory", {"Quies"}, "Quies")]:
    d(nm, fam, "sensitivity", "inferred chromatin state (EpiMap 18-state; alternative annotation)",
      f"{txt} in the EpiMap 18-state model of the own cell type", lambda u, c, st=states: u[f"epimap18_{c}"].isin(st))
d("ALT_BIV_ESC_E008", "bivalent", "sensitivity", "inferred chromatin state (H9 ESC; alternative annotation)",
  "10_TssBiv or 11_BivFlnk in E008 (H9)", lambda u, c: u[f"chmm15_{F.ALT_ESC_EPIGENOME}"].isin(BIV_STATES))


def family_exclusion(u: pd.DataFrame, cell: str, family: str, member: np.ndarray) -> np.ndarray:
    """CpGs that may not serve as controls for a category of this family (the category itself always excluded)."""
    if family == "identity":
        return ~u.nonidentity_pool.to_numpy() | member
    if family in ("polycomb", "bivalent"):
        pcg = (u[f"chmm15_{own(cell)}"].isin(PCG_STATES15) | u[f"chmm15_{F.ESC_EPIGENOME}"].isin(PCG_STATES15) |
               u[f"epimap18_{cell}"].isin(PCG_STATES18) | u[f"peak_H3K27me3_{cell}"] | u.peak_H3K27me3_H1 |
               u.peak_EZH2_H1 | u.peak_SUZ12_H1 | u.peak_SUZ12_H1_USC | u.peak_EZH2_GM12878 | u["peak_EZH2_B_cell"] |
               u["peak_EZH2_DND-41"] | u.peak_SUZ12_GM12878)
        return pcg.to_numpy() | member
    if family == "clock":
        return np.column_stack([u[f"clk_{n}"].to_numpy() for n in ALL_CLOCKS]).any(axis=1) | member
    if family == "regulatory":
        return member
    if family == "neutral":                       # none of the four primary families (for exclusive subsets)
        fam4 = (u.id_locked | u.id_published_all).to_numpy() | family_exclusion(u, cell, "clock", member) | \
            family_exclusion(u, cell, "polycomb", member)
        return fam4 | ~u.nonidentity_pool.to_numpy() | member
    raise ValueError(family)


def seed_of(*parts) -> int:
    """Deterministic per-matching seed (Python's str hash is salted per process)."""
    import hashlib
    return F.MATCH_SEED + int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16) % 100000


def exclusive_sets(u, cell, mem):
    fam = dict(identity=mem["ID_locked"] | mem["ID_published"],
               clock=mem["CLK_union3"],
               bivalent=mem["BIV_ESC"] | mem["BIV_own"],
               polycomb=mem["PC_PRC2_ESC_bound"] | mem["PC_H3K27me3_own"] | mem["PC_ReprPC_own"])
    out = {}
    for k, v in fam.items():
        others = np.column_stack([w for j, w in fam.items() if j != k]).any(axis=1)
        out[f"EXCL_{k}_only"] = v & ~others
    out["EXCL_clock_and_pcgbiv"] = fam["clock"] & (fam["polycomb"] | fam["bivalent"])
    out["EXCL_identity_and_pcgbiv"] = fam["identity"] & (fam["polycomb"] | fam["bivalent"])
    out["EXCL_none_of_four"] = ~np.column_stack(list(fam.values())).any(axis=1)
    return out


def main() -> int:
    t0 = time.time()
    u = pd.read_csv(F.REF / "cpg_features.csv.gz", low_memory=False)
    bf = pd.read_csv(F.REF / "baseline_features.csv.gz")
    if not (bf.probe_id.to_numpy() == u.probe_id.to_numpy()).all():
        raise SystemExit("feature tables out of order")
    for col in [c for c in u.columns if c.startswith(("peak_", "clk_", "id_", "li_top5", "nonidentity_pool"))]:
        u[col] = u[col].astype(bool)
    n = len(u)
    S = u.probe_id.to_numpy()
    cats, defs, overlap_rows, members = {}, [], [], {}
    rng = np.random.default_rng(F.SUBSAMPLE_SEED)
    for cell in CELLS:
        mem = {}
        for dd in DEFS:
            mem[dd["category"]] = np.asarray(dd["fn"](u, cell), dtype=bool)
        mem.update(exclusive_sets(u, cell, mem))
        for b in range(1, F.N_LI_BINS + 1):
            mem[f"LI_decile_{b:02d}"] = (u.li_decile == b).to_numpy()
        members[cell] = mem
        for k, v in mem.items():
            cats.setdefault(k, {})[cell] = S[v].tolist()
    # definitions table
    meta = {dd["category"]: dd for dd in DEFS}
    for k in cats:
        dd = meta.get(k, dict(family="exclusive" if k.startswith("EXCL") else "lineage_information",
                               tier="sensitivity" if k.startswith("EXCL") else "secondary",
                               evidence="derived", definition=("mutually exclusive subset" if k.startswith("EXCL") else
                                                               "decile of Loyfer lineage information")))
        defs.append(dict(category=k, family=dd["family"], tier=dd["tier"], evidence=dd["evidence"], definition=dd["definition"],
                         n_monocyte=len(cats[k]["Monocyte"]), n_cd4=len(cats[k]["CD4"]),
                         cell_specific=cats[k]["Monocyte"] != cats[k]["CD4"]))
    defs = pd.DataFrame(defs)
    defs.to_csv(F.REF / "category_definitions.csv", index=False)
    print(defs[["category", "tier", "n_monocyte", "n_cd4"]].to_string())
    # overlap matrix (primary categories), per cell type: |A & B| / |A|
    prim = defs.category[defs.tier == "primary"].tolist()
    for cell in CELLS:
        for a in prim:
            A = members[cell][a]
            for b in prim:
                B = members[cell][b]
                overlap_rows.append(dict(cell_type=cell, row=a, col=b, n_row=int(A.sum()), n_both=int((A & B).sum()),
                                         frac_of_row=float((A & B).sum() / max(A.sum(), 1)),
                                         jaccard=float((A & B).sum() / max((A | B).sum(), 1))))
    pd.DataFrame(overlap_rows).to_csv(F.REF / "category_overlap.csv", index=False)

    # ---------------------------------------------------------------- matching
    mc_rows, bal_rows, summ_rows = [], [], []
    match_cats = [k for k in defs.category if not k.startswith("LI_decile")]
    for cell in CELLS:
        feat = pd.DataFrame(dict(young_mean=bf[f"{cell}_young_mean"], young_log_sd=bf[f"{cell}_young_log_sd"],
                                 log2_density=u.log2_density))
        feat_same = pd.DataFrame(dict(young_mean=bf[f"samesample_{cell}_young_mean"],
                                      young_log_sd=bf[f"samesample_{cell}_young_log_sd"], log2_density=u.log2_density))
        strat_cols = dict(probe_class=u.probe_class.to_numpy(), cgi_class=u.cgi_class.to_numpy(),
                          gene_region=u.gene_region.to_numpy(), pmd=u.pmd.to_numpy())
        for cat in match_cats:
            row = defs.set_index("category").loc[cat]
            member = members[cell][cat]
            fam = row.family if row.family in ("identity", "polycomb", "bivalent", "clock", "regulatory") else None
            if fam is None:                      # exclusive subsets: controls from CpGs in none of the four families
                if cat == "EXCL_none_of_four":
                    continue
                fam = "neutral"
            excl = family_exclusion(u, cell, fam, member)
            pool = np.flatnonzero(~excl)
            treated = np.flatnonzero(member)
            if len(treated) == 0:
                continue
            if len(treated) > F.LARGE_CATEGORY_SUBSAMPLE:
                treated = np.sort(rng.choice(treated, F.LARGE_CATEGORY_SUBSAMPLE, replace=False))
            k = ca.matching_k(int(member.sum()), F.K_RULE)
            specs = ["primary", "minimal", "context", "tight"] if row.tier == "primary" else ["primary"]
            if row.tier == "primary":
                specs = specs + ["samesample"]
            for spec in specs:
                strata_names, fnames, cal = F.MATCH_SPECS["primary" if spec == "samesample" else spec]
                fe = feat_same if spec == "samesample" else feat
                st = np.array(["|".join(t) for t in zip(*[strat_cols[s] for s in strata_names])])
                X = fe[fnames].to_numpy(float)
                m = pc.knn_match(X[treated], X[pool], st[treated], st[pool], k, cal,
                                 np.random.default_rng(seed_of(cell, cat, spec)))
                got = m >= 0
                n_with = int(got.any(axis=1).sum())
                summ_rows.append(dict(cell_type=cell, category=cat, spec=spec, n_category=int(member.sum()),
                                      n_treated=len(treated), k=k, n_matched_treated=n_with,
                                      frac_unmatched=1 - n_with / len(treated), n_controls=int(got.sum()),
                                      n_full_k=int(got.all(axis=1).sum()), pool_size=len(pool)))
                ti, ri = np.nonzero(got)
                mc_rows.append(pd.DataFrame(dict(cell_type=cell, category=cat, spec=spec, treated=S[treated[ti]],
                                                 round=ri + 1, control=S[pool[m[ti, ri]]])))
                if n_with:
                    tw = treated[got.any(axis=1)]
                    cw = pool[m[got]]
                    wts = 1.0 / got.sum(axis=1)[ti]
                    allf = pd.DataFrame(dict(young_mean=fe.young_mean, young_log_sd=fe.young_log_sd,
                                             log2_density=u.log2_density, q_own=u[f"q_{'Monocyte' if cell == 'Monocyte' else 'CD4_total'}"],
                                             lineage_info=u.lineage_info_bits,
                                             type_II=(u.type == "II").astype(float),
                                             island=(u.cgi_class == "Island").astype(float),
                                             promoter=(u.gene_region == "promoter").astype(float),
                                             commonPMD=(u.pmd == "commonPMD").astype(float)))
                    for r in pc.balance_table(allf.to_numpy(float)[tw], allf.to_numpy(float)[cw], list(allf.columns), wts):
                        bal_rows.append(dict(cell_type=cell, category=cat, spec=spec, **r))
            print(f"  {cell} {cat}: n={member.sum()} k={k} pool={len(pool)}  {time.time() - t0:.0f}s", flush=True)
    mc = pd.concat(mc_rows, ignore_index=True)
    mc.to_csv(F.REF / "matched_controls.csv.gz", index=False)
    pd.DataFrame(summ_rows).to_csv(F.RES / "matching_summary.csv", index=False)
    pd.DataFrame(bal_rows).to_csv(F.RES / "matching_balance.csv", index=False)
    # category membership (cell-specific lists) for the lock
    (F.REF / "categories.json").write_text(json.dumps(cats))
    F.log_run("f03_panels", dict(seconds=round(time.time() - t0), n_categories=len(cats), n_matched_rows=len(mc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
