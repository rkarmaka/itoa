"""Stage 01: harmonize MESA metadata, verify donor matching, and audit joint-analysis feasibility.

Uses metadata and age-blind array quantities only (missingness, chrX CpG-island methylation for
array-inferred sex, the 65 SNP 'rs' probes for genotype concordance). No identity or age-effect
statistic is computed here.

Prespecified rules (also in common.py / this docstring, fixed before any outcome):
  * eligible array: recorded age >= 45 and <= 5% missing beta values over all probes
  * array-inferred sex: two-cluster split of mean beta over chrX CpG-island probes (unmasked)
  * verified pair: the claimed monocyte array is the best rs-probe genotype match of the CD4 array,
    with Pearson r >= 0.90 and a margin >= 0.20 over the next-best monocyte array, and the two
    arrays have the same inferred sex
  * age bands: provisional 45-54, 55-64, 65-74, 75+; bands with < 20 verified matched donors merge
    into the adjacent younger band
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

from itoa.io.geo import metadata, read_annotation_table  # noqa: E402
from itoa.io.mesa import load_beta_cache  # noqa: E402

MAX_MISSING_FRAC = 0.05
GENO_R_MIN, GENO_MARGIN = 0.90, 0.20


def series(path: Path, cell: str) -> pd.DataFrame:
    m = metadata(path)
    m = m.rename(columns={"chip id": "chip", "well id": "well"})
    m["cell_type"] = cell
    m["participant"] = m.DonorID.astype(str)
    for c in ["bcell", "tcell", "nkcell", "neutro", "mono", "racegendersite"]:
        if c in m:
            m[c] = pd.to_numeric(m[c], errors="coerce")
    return m


def per_sample_missing(beta) -> np.ndarray:
    n = np.zeros(beta.shape[1])
    for k in range(0, beta.shape[0], 50000):
        n += np.isnan(np.asarray(beta[k:k + 50000])).sum(axis=0)
    return n / beta.shape[0]


def chrx_island_mean(beta, ids: np.ndarray) -> np.ndarray:
    a = read_annotation_table(C.HM450_ILLUMINA, {"probe_id": ("IlmnID",), "chrom19": ("CHR",),
                                                 "relation": ("Relation_to_UCSC_CpG_Island",)})
    mask = set(pd.read_csv(C.HM450_MASK, sep="\t", usecols=["Probe_ID"]).Probe_ID)
    x = set(a.probe_id[(a.chrom19.astype(str) == "X") & (a.relation == "Island")]) - mask
    rows = np.flatnonzero(np.isin(ids, list(x)))
    b = np.asarray(beta[np.sort(rows)], dtype=np.float64)
    return np.nanmean(b, axis=0), len(rows)


def two_cluster(x: np.ndarray, iters: int = 100) -> tuple[np.ndarray, float]:
    c = np.quantile(x, [0.1, 0.9])
    for _ in range(iters):
        lab = np.abs(x[:, None] - c[None, :]).argmin(axis=1)
        new = np.array([x[lab == k].mean() for k in (0, 1)])
        if np.allclose(new, c):
            break
        c = new
    return lab, float(c.mean())


def main() -> int:
    C.META.mkdir(parents=True, exist_ok=True)
    mono = series(C.MONO_SERIES, "Monocyte"); cd4 = series(C.CD4_SERIES, "CD4")
    mc = load_beta_cache(C.MONO_CACHE); cc = load_beta_cache(C.CD4_CACHE)
    assert (mc["probe_ids"] == cc["probe_ids"]).all()
    ids = mc["probe_ids"]
    for m, cache in ((mono, mc), (cd4, cc)):
        col = {s: i for i, s in enumerate(cache["samples"])}
        m["matrix_column"] = m.participant.map(col)
    print("missingness", flush=True)
    mono["missing_frac"] = per_sample_missing(mc["beta"])[mono.matrix_column.astype(int)]
    cd4["missing_frac"] = per_sample_missing(cc["beta"])[cd4.matrix_column.astype(int)]

    # ---- array-inferred sex
    print("sex", flush=True)
    xm, nx = chrx_island_mean(mc["beta"], ids); xc, _ = chrx_island_mean(cc["beta"], ids)
    allx = np.concatenate([xm, xc]); lab, thr = two_cluster(allx)
    female_cluster = int(np.argmax([allx[lab == k].mean() for k in (0, 1)]))
    mono["chrx_island_mean"] = xm[mono.matrix_column.astype(int)]
    cd4["chrx_island_mean"] = xc[cd4.matrix_column.astype(int)]
    for m in (mono, cd4):
        m["sex_inferred"] = np.where(m.chrx_island_mean > thr, "F", "M")
    gap = (np.sort(allx[allx > thr])[0] - np.sort(allx[allx <= thr])[-1])

    # ---- genotype concordance (rs probes)
    print("genotype", flush=True)
    rs = np.flatnonzero(np.char.startswith(ids.astype(str), "rs"))
    gm = np.asarray(mc["beta"][rs], dtype=np.float64); gc = np.asarray(cc["beta"][rs], dtype=np.float64)
    ok = np.isfinite(gm).all(axis=1) & np.isfinite(gc).all(axis=1)
    gm, gc = gm[ok], gc[ok]
    zm = (gm - gm.mean(0)) / gm.std(0); zc = (gc - gc.mean(0)) / gc.std(0)
    R = zc.T @ zm / len(gm)                                       # CD4 arrays x monocyte arrays
    mono_col_to_part = {i: s for i, s in enumerate(mc["samples"])}
    rows = []
    for r in cd4.itertuples():
        k_claim = np.flatnonzero(mc["samples"] == r.participant)
        rr = R[int(r.matrix_column)]
        order = np.argsort(rr)[::-1]
        best, second = order[0], order[1]
        r_claim = float(rr[k_claim[0]]) if len(k_claim) else np.nan
        r_other = float(rr[order[0]] if (not len(k_claim) or order[0] != k_claim[0]) else rr[order[1]])
        rows.append(dict(participant=r.participant, claimed_mono_present=bool(len(k_claim)), r_claimed=r_claim,
                         best_match=mono_col_to_part[int(best)], r_best=float(rr[best]), r_next_other=r_other,
                         n_rs_probes=int(ok.sum())))
    geno = pd.DataFrame(rows)
    geno["best_is_claimed"] = geno.best_match == geno.participant
    geno["margin"] = geno.r_claimed - geno.r_next_other

    # ---- harmonized table
    keep_cols = ["GSM", "participant", "cell_type", "ExactAge", "chip", "well", "racegendersite", "bcell", "tcell",
                 "nkcell", "neutro", "mono", "missing_frac", "chrx_island_mean", "sex_inferred", "matrix_column"]
    h = pd.concat([mono.reindex(columns=keep_cols), cd4.reindex(columns=keep_cols)], ignore_index=True)
    h = h.rename(columns={"ExactAge": "age_recorded"})
    h["has_other_type"] = h.participant.isin(set(mono.participant) & set(cd4.participant))
    excl = []
    def flag(mask, reason):
        for r in h[mask & ~h.index.isin([e["row"] for e in excl])].itertuples():
            excl.append(dict(row=r.Index, GSM=r.GSM, cell_type=r.cell_type, reason=reason))
    flag(h.age_recorded.isna(), "missing recorded age")
    flag(h.age_recorded < C.MIN_AGE, f"recorded age < {C.MIN_AGE}")
    flag(h.missing_frac > MAX_MISSING_FRAC, f"> {MAX_MISSING_FRAC:.0%} missing beta values")
    h["eligible"] = ~h.index.isin([e["row"] for e in excl])
    # pairs
    g = geno.set_index("participant")
    pm = h[h.cell_type == "Monocyte"].set_index("participant"); pc = h[h.cell_type == "CD4"].set_index("participant")
    pairs = pd.DataFrame(index=pc.index)
    pairs["mono_GSM"] = pm.GSM.reindex(pairs.index); pairs["cd4_GSM"] = pc.GSM
    pairs["age_mono"] = pm.age_recorded.reindex(pairs.index); pairs["age_cd4"] = pc.age_recorded
    pairs["chip_mono"] = pm.chip.reindex(pairs.index); pairs["chip_cd4"] = pc.chip
    pairs["sex_mono"] = pm.sex_inferred.reindex(pairs.index); pairs["sex_cd4"] = pc.sex_inferred
    pairs["racegendersite_mono"] = pm.racegendersite.reindex(pairs.index); pairs["racegendersite_cd4"] = pc.racegendersite
    pairs = pairs.join(g[["r_claimed", "r_next_other", "margin", "best_is_claimed"]])
    pairs["eligible_both"] = pm.eligible.reindex(pairs.index).fillna(False).astype(bool) & pc.eligible.reindex(pairs.index).astype(bool)
    pairs["same_age"] = pairs.age_mono == pairs.age_cd4
    pairs["same_sex"] = pairs.sex_mono == pairs.sex_cd4
    pairs["same_chip"] = pairs.chip_mono == pairs.chip_cd4
    pairs["genotype_verified"] = pairs.best_is_claimed & (pairs.r_claimed >= GENO_R_MIN) & (pairs.margin >= GENO_MARGIN)
    pairs["matched"] = pairs.eligible_both & pairs.same_age & pairs.same_sex & pairs.genotype_verified
    for r in pairs[~pairs.matched & pairs.eligible_both].itertuples():
        why = [w for w, ok_ in (("recorded ages differ", r.same_age), ("inferred sex differs", r.same_sex),
                                ("genotype not verified", r.genotype_verified)) if not ok_]
        excl.append(dict(row=-1, GSM=r.cd4_GSM, cell_type="CD4 pair", reason="excluded from matched cohort: " + "; ".join(why)))
    pairs = pairs.reset_index().rename(columns={"index": "participant"})
    pairs = pairs.sort_values("participant").reset_index(drop=True)
    pairs["donor_code"] = [f"P{i + 1:03d}" for i in range(len(pairs))]
    # analysis codes for every participant (review packet uses codes, not GEO participant ids)
    allp = sorted(set(h.participant))
    code = {p: (pairs.set_index("participant").donor_code.get(p) or None) for p in allp}
    k = 0
    for p in allp:
        if code[p] is None:
            k += 1; code[p] = f"M{k:04d}"
    h["donor_code"] = h.participant.map(code)
    h["matched_pair"] = h.participant.isin(set(pairs.participant[pairs.matched]))

    # ---- age bands (matched donors; rule fixed before any outcome)
    m_ages = pairs.loc[pairs.matched, "age_cd4"].to_numpy()
    bands = [list(b) for b in C.AGE_BANDS_PROVISIONAL]
    def cnt(b):
        return int(((m_ages >= b[0]) & (m_ages <= b[1])).sum())
    changed = True
    while changed:
        changed = False
        for i in range(len(bands) - 1, 0, -1):
            if cnt(bands[i]) < C.MIN_DONORS_PER_BAND:
                bands[i - 1][1] = bands[i][1]; del bands[i]; changed = True; break
    band_label = lambda a: next(((f"{b[0]}-{b[1]}" if b[1] < 120 else f"{b[0]}+") for b in bands if b[0] <= a <= b[1]), "out")
    h["age_band"] = [band_label(a) if np.isfinite(a) else "NA" for a in h.age_recorded]
    grid_lo, grid_hi = np.quantile(m_ages, C.GRID_QUANTILES)
    grid = np.arange(np.ceil(grid_lo), np.floor(grid_hi) + 1)

    # ---- write core tables
    h.drop(columns=["matrix_column"]).to_csv(C.META / "sample_metadata_harmonized_with_ids.csv", index=False)
    h.drop(columns=["participant", "matrix_column"]).to_csv(C.RES / "sample_metadata_harmonized.csv", index=False)
    h[["participant", "donor_code", "cell_type", "GSM", "matrix_column"]].to_csv(C.META / "participant_codes.csv", index=False)
    pairs.to_csv(C.META / "matched_donors_with_ids.csv", index=False)
    pairs.drop(columns=["participant"]).to_csv(C.RES / "matched_donors.csv", index=False)
    pd.DataFrame(excl).drop(columns=["row"]).to_csv(C.RES / "sample_exclusions.csv", index=False)
    geno.to_csv(C.META / "genotype_concordance_with_ids.csv", index=False)

    # ---- feasibility tables
    t = []
    for cell, m in (("Monocyte", h[h.cell_type == "Monocyte"]), ("CD4", h[h.cell_type == "CD4"])):
        t.append(dict(step="GEO series samples", cell_type=cell, n=len(m)))
        t.append(dict(step="eligible arrays (age >= 45, missingness <= 5%)", cell_type=cell, n=int(m.eligible.sum())))
        t.append(dict(step="participant has an array of the other cell type", cell_type=cell, n=int(m.has_other_type.sum())))
    t.append(dict(step="pairs: both arrays eligible", cell_type="pair", n=int(pairs.eligible_both.sum())))
    t.append(dict(step="pairs: same recorded age", cell_type="pair", n=int((pairs.eligible_both & pairs.same_age).sum())))
    t.append(dict(step="pairs: same array-inferred sex", cell_type="pair", n=int((pairs.eligible_both & pairs.same_age & pairs.same_sex).sum())))
    t.append(dict(step="pairs: genotype verified (rs probes)", cell_type="pair", n=int(pairs.matched.sum())))
    pd.DataFrame(t).to_csv(C.RES / "sample_counts_by_step.csv", index=False)

    rows = []
    for lab_, d in (("Monocyte (all eligible)", h[(h.cell_type == "Monocyte") & h.eligible]),
                    ("CD4 (all eligible)", h[(h.cell_type == "CD4") & h.eligible]),
                    ("Matched donors", h[(h.cell_type == "CD4") & h.matched_pair])):
        for b, n in d.groupby("age_band").size().items():
            rows.append(dict(cohort=lab_, age_band=b, n_donors=int(n)))
        for b5, n in d.groupby((d.age_recorded // 5 * 5).astype(int)).size().items():
            rows.append(dict(cohort=lab_, age_band=f"5y:{b5}-{b5 + 4}", n_donors=int(n)))
    pd.DataFrame(rows).to_csv(C.RES / "age_group_counts.csv", index=False)

    md = h[(h.cell_type == "CD4") & h.matched_pair]
    pd.crosstab(md.age_band, md.sex_inferred).to_csv(C.RES / "age_by_sex_matched.csv")
    me = h[(h.cell_type == "Monocyte") & h.eligible]
    pd.crosstab(me.age_band, me.sex_inferred).to_csv(C.RES / "age_by_sex_monocyte_all.csv")
    # batch
    chips_m, chips_c = set(h.chip[h.cell_type == "Monocyte"]), set(h.chip[h.cell_type == "CD4"])
    btab = []
    for cell, d in (("Monocyte all eligible", me), ("Monocyte matched", h[(h.cell_type == "Monocyte") & h.matched_pair]), ("CD4 matched", md),
                    ("CD4 all eligible", h[(h.cell_type == "CD4") & h.eligible])):
        a = d.age_recorded.to_numpy(float); chip = d.chip.astype(str).to_numpy()
        u, inv = np.unique(chip, return_inverse=True)
        fitted = np.array([a[inv == k].mean() for k in range(len(u))])[inv]
        ss_t = ((a - a.mean()) ** 2).sum(); ss_r = ((a - fitted) ** 2).sum()
        r2 = 1 - ss_r / ss_t; n, k = len(a), len(u)
        adj = 1 - (1 - r2) * (n - 1) / (n - k) if n > k else np.nan
        per = d.groupby("chip").age_recorded.agg(["size", lambda x: (x < 55).sum(), lambda x: (x >= 65).sum()])
        per.columns = ["n", "lt55", "ge65"]
        btab.append(dict(cohort=cell, n_arrays=n, n_chips=k, median_arrays_per_chip=float(per.n.median()),
                         chip_r2_for_age=r2, chip_adj_r2_for_age=adj,
                         chips_with_lt55_and_ge65=int(((per.lt55 >= 1) & (per.ge65 >= 1)).sum()),
                         arrays_on_such_chips=int(per.n[(per.lt55 >= 1) & (per.ge65 >= 1)].sum())))
    btab = pd.DataFrame(btab)
    btab["chips_shared_between_series"] = len(chips_m & chips_c)
    btab.to_csv(C.RES / "batch_by_age.csv", index=False)
    pd.DataFrame([dict(cell_type="Monocyte", n_chips=len(chips_m), shared_with_other_series=len(chips_m & chips_c)),
                  dict(cell_type="CD4", n_chips=len(chips_c), shared_with_other_series=len(chips_m & chips_c))]
                 ).to_csv(C.RES / "batch_by_cell_type.csv", index=False)
    # chip serial ranges (processing order proxy)
    cs = h.groupby("cell_type").chip.agg(["min", "max", "nunique"])
    cs.to_csv(C.RES / "chip_id_ranges.csv")
    # missing metadata
    miss = []
    for cell, d in h.groupby("cell_type"):
        for c in ["age_recorded", "chip", "well", "racegendersite", "bcell", "tcell", "nkcell", "neutro", "mono"]:
            miss.append(dict(cell_type=cell, field=c, n_missing=int(d[c].isna().sum()), n=len(d),
                             note="not provided by this series" if d[c].isna().all() else ""))
    for c in ["sex (recorded)", "race (separate)", "study site (separate)", "smoking", "date of processing", "exact age at blood draw",
              "flow-cytometric purity"]:
        miss.append(dict(cell_type="both", field=c, n_missing=-1, n=-1, note="not in GEO records"))
    pd.DataFrame(miss).to_csv(C.RES / "missing_metadata_report.csv", index=False)
    # purity / contamination
    pur = []
    for cell, d, cols in (("Monocyte all eligible", me, C.CONTAM_MONO), ("Monocyte matched", h[(h.cell_type == "Monocyte") & h.matched_pair], C.CONTAM_MONO),
                          ("CD4 matched", md, C.CONTAM_CD4)):
        for c in cols:
            v = d[c].astype(float)
            rho = pd.Series(v).corr(d.age_recorded.astype(float), method="spearman")
            pur.append(dict(cohort=cell, score=c, n=int(v.notna().sum()), mean=v.mean(), sd=v.std(), median=v.median(),
                            spearman_with_age=rho))
    pd.DataFrame(pur).to_csv(C.RES / "purity_contamination_summary.csv", index=False)
    # racegendersite vs inferred sex
    pd.crosstab(h.racegendersite, [h.cell_type, h.sex_inferred]).to_csv(C.RES / "racegendersite_by_inferred_sex.csv")

    summary = dict(
        n_mono_series=int((h.cell_type == "Monocyte").sum()), n_cd4_series=int((h.cell_type == "CD4").sum()),
        n_mono_eligible=int(me.shape[0]), n_cd4_eligible=int(((h.cell_type == "CD4") & h.eligible).sum()),
        n_pairs_claimed=int(len(pairs)), n_pairs_matched=int(pairs.matched.sum()),
        genotype=dict(n_rs=int(ok.sum()), median_r_claimed=float(geno.r_claimed.median()), min_r_claimed=float(geno.r_claimed.min()),
                      max_r_other=float(geno.r_next_other.max()), n_best_is_claimed=int(geno.best_is_claimed.sum())),
        sex=dict(n_chrx_island_probes=int(nx), threshold=thr, cluster_gap=float(gap),
                 n_pairs_sex_discordant=int((~pairs.same_sex).sum())),
        chips_shared=len(chips_m & chips_c), final_bands=[f"{b[0]}-{b[1]}" for b in bands],
        grid=[float(grid[0]), float(grid[-1])], matched_age_range=[float(m_ages.min()), float(m_ages.max())],
        matched_age_quantiles=dict(zip(["q025", "q975"], [float(grid_lo), float(grid_hi)])))
    (C.META / "feasibility_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
