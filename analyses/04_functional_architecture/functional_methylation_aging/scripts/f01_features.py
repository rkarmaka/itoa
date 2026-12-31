"""Stage f01: per-CpG feature table for the eligible universe (age-blind; external annotations and Loyfer only).

Universe: the 360,284 CpGs of the base analysis harmonization (autosomal, unique hg38 mapping at a reference CpG, no Zhou
mask, complete and detected in both MESA series, Loyfer coverage >= 10 in all 13 monocyte/CD4 profiles).

Columns (reference/cpg_features.csv.gz):
  coordinates (hg38 chrom/pos 1-based, hg19 chrom/pos), probe design (type, colour channel -> probe_class), CGI class,
  gene region (Illumina UCSC_RefGene_Group: promoter = TSS1500/TSS200/5'UTR/1stExon; body = Body/3'UTR; else
  intergenic), local CpG density (+/- 500 bp, hg38 reference CpGs), KYCG nFlankCG, common PMD/HMD (Zhou 2018),
  A/B compartment, Loyfer monocyte/CD4 means and lineage information I_L = JSD(q_mono, q_CD4) (bits), identity-panel
  memberships, Roadmap 15-state states (E029, E043, E003, E008, E038, E040), EpiMap 18-state (CD14 monocyte, CD4),
  ENCODE peak overlaps (H3K27me3, H3K4me3, EZH2, SUZ12, CTCF), clock memberships and coefficients, 1-Mb block id.
Also writes reference/clock_verification.csv and reference/annotation_crosscheck.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

from itoa.core.metrics import jsd  # noqa: E402
from itoa.io.loyfer import CpGIndex  # noqa: E402
from itoa.preprocessing import intervals as iv  # noqa: E402
from itoa.statistics import category_aging as ca  # noqa: E402

EPIGENOMES = ["E029", "E043", "E003", "E008", "E038", "E040"]


def read_bed(path: Path, state: bool = False):
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, 3] if state else [0, 1, 2], comment="#",
                     dtype={0: str})
    df.columns = ["chrom", "start", "end"] + (["state"] if state else [])
    return df


def merged_intervals(df: pd.DataFrame) -> dict:
    return {c: iv.merge(g.start.to_numpy(), g.end.to_numpy()) for c, g in df.groupby("chrom")}


def state_at(seg: pd.DataFrame, chrom, pos0) -> np.ndarray:
    """State of non-overlapping segments containing each 0-based position ('' if none)."""
    out = np.full(len(pos0), "", dtype=object)
    chrom = np.asarray(chrom).astype(str); pos0 = np.asarray(pos0, dtype=np.int64)
    for c, g in seg.groupby("chrom"):
        g = g.sort_values("start"); s = g.start.to_numpy(); e = g.end.to_numpy(); st = g.state.to_numpy()
        if np.any(s[1:] < e[:-1]):
            raise ValueError(f"overlapping segments on {c}")
        ix = np.flatnonzero(chrom == c)
        k = np.searchsorted(s, pos0[ix], side="right") - 1
        ok = (k >= 0) & (pos0[ix] < e[np.maximum(k, 0)])
        out[ix[ok]] = st[k[ok]]
    return out


KYCG_DUPLICATES = {}


def kycg(name: str) -> pd.Series:
    """Probe -> value; duplicated probe IDs (rare) keep the first row and are counted in the cross-check file."""
    d = pd.read_csv(F.KYCG / name, sep="\t", dtype=str)
    dup = d.Probe_ID.duplicated(keep=False)
    KYCG_DUPLICATES[name] = dict(rows=int(len(d)), duplicated_ids=int(d.Probe_ID[dup].nunique()),
                                 conflicting_values=int(d[dup].groupby("Probe_ID").Knowledgebase.nunique().gt(1).sum()))
    return d.drop_duplicates("Probe_ID").set_index("Probe_ID")["Knowledgebase"]


def read_clock(stem: str) -> pd.DataFrame:
    d = pd.read_csv(F.CLOCK_DIR / f"{stem}.csv", encoding="utf-8-sig", dtype={"CpGmarker": str})
    d["CpGmarker"] = d.CpGmarker.str.strip()
    return d


def main() -> int:
    refall = pd.read_csv(F.BC.REF / "loyfer_reference_all_eligible.csv.gz")
    u = refall[["probe_id", "CpG_chrm", "pos", "chrom19", "pos19", "type", "cgi_relation", "gene", "q_Monocyte", "q_CD4_total",
                "q_CD4_naive", "q_CD4_central_memory", "q_CD4_effector_memory", "lineage_identity"]].copy()
    u = u.rename(columns={"CpG_chrm": "chrom", "pos": "pos_hg38", "chrom19": "chrom_hg19", "pos19": "pos_hg19"})
    n = len(u); print("universe", n, flush=True)
    pid = u.probe_id.to_numpy()
    xc = {}

    # ---- Illumina manifest: colour channel and gene region
    ill = pd.read_csv(F.ILLUMINA_MANIFEST, skiprows=7, usecols=["IlmnID", "Infinium_Design_Type", "Color_Channel",
                                                                 "UCSC_RefGene_Group", "Relation_to_UCSC_CpG_Island"],
                      dtype=str, low_memory=False).dropna(subset=["IlmnID"]).set_index("IlmnID")
    ill = ill.reindex(pid)
    if ill.Infinium_Design_Type.isna().any():
        raise SystemExit("probe missing from Illumina manifest")
    if not (ill.Infinium_Design_Type.to_numpy() == u.type.to_numpy()).all():
        xc["design_type_mismatch_zhou_vs_illumina"] = int((ill.Infinium_Design_Type.to_numpy() != u.type.to_numpy()).sum())
    u["channel"] = ill.Color_Channel.fillna("").to_numpy()
    u["probe_class"] = np.where(u.type == "II", "II", "I_" + u.channel)
    u["cgi_class"] = u.cgi_relation.map({"Island": "Island", "N_Shore": "Shore", "S_Shore": "Shore", "N_Shelf": "Shelf",
                                         "S_Shelf": "Shelf", "OpenSea": "OpenSea"})
    if u.cgi_class.isna().any():
        raise SystemExit("unmapped CGI relation")
    grp = ill.UCSC_RefGene_Group.fillna("")
    prom = grp.str.contains("TSS1500|TSS200|5'UTR|1stExon", regex=True)
    body = grp.str.contains("Body|3'UTR", regex=True)
    u["gene_region"] = np.where(prom, "promoter", np.where(body, "body", "intergenic"))

    # ---- local CpG density (hg38 reference CpGs within +/- 500 bp, self excluded)
    idx = CpGIndex(F.CPG_INDEX)
    dens = np.zeros(n, dtype=np.int64)
    for c, g in u.groupby("chrom"):
        dens[g.index.to_numpy()] = iv.window_count(idx.positions(c), g.pos_hg38.to_numpy(), F.DENSITY_HALF_WINDOW)
    u["cpg_density_1kb"] = dens
    u["log2_density"] = np.log2(dens + 1.0)
    nf = kycg("nFlankCG.20220321.gz").reindex(pid)
    u["kycg_nflank"] = pd.to_numeric(nf.str.split(";").str[1], errors="coerce").to_numpy()
    pmd = kycg("PMD.20220911.gz").reindex(pid)
    u["pmd"] = pmd.str.split(";").str[1].fillna("none").to_numpy()
    ab = kycg("ABCompartment.20220911.gz").reindex(pid)
    u["ab_compartment"] = ab.str.split(";").str[1].fillna("NA").to_numpy()
    xc["density_vs_nflank_spearman"] = float(pd.Series(dens).corr(u.kycg_nflank, method="spearman"))

    # ---- Loyfer lineage information
    qm = u.q_Monocyte.to_numpy(float); qc = u.q_CD4_total.to_numpy(float)
    u["lineage_info_bits"] = jsd(qm, qc)
    u["li_decile"] = pd.qcut(u.lineage_info_bits.rank(method="first"), F.N_LI_BINS, labels=False).astype(int) + 1
    thr = float(np.quantile(u.lineage_info_bits, F.LI_TOP_QUANTILE))
    u["li_top5"] = u.lineage_info_bits >= thr
    xc["li_top5_threshold_bits"] = thr
    sub = np.column_stack([u[f"q_CD4_{s}"].to_numpy(float) for s in ("naive", "central_memory", "effector_memory")])
    u["nonidentity_pool"] = (np.abs(qm - qc) <= F.NONID_MAX_DIFF) & np.all(np.abs(sub - qm[:, None]) <= F.NONID_MAX_SUBTYPE_DIFF,
                                                                          axis=1)
    base_p = json.loads((F.BC.REF / "panels.json").read_text())
    pub_p = json.loads((F.PUB / "reference/panels.json").read_text())
    u["id_locked"] = u.probe_id.isin(set(base_p["identity_primary"]))
    for k in ("published_all", "published_mono", "published_T"):
        u[f"id_{k}"] = u.probe_id.isin(set(pub_p[k]))
    xc["published_markers_in_universe"] = int(u.id_published_all.sum())

    # ---- Roadmap 15-state per probe (Zhou table, hg19)
    remc = pd.read_csv(F.REMC_15, sep="\t", usecols=["probeID", "CpG_chrm", "CpG_beg"] + EPIGENOMES, dtype=str)
    remc = remc.drop_duplicates("probeID").set_index("probeID").reindex(pid)
    for e in EPIGENOMES:
        u[f"chmm15_{e}"] = remc[e].fillna("NA").to_numpy()
    xc["remc_missing_probes"] = int(remc[EPIGENOMES[0]].isna().sum())
    # cross-check E029 against the local Roadmap BED (hg19, 0-based half-open; probe C at pos19 1-based)
    e029 = read_bed(F.E029_BED_LOCAL, state=True)
    s029 = state_at(e029, "chr" + u.chrom_hg19.astype(str), u.pos_hg19.to_numpy(np.int64) - 1)
    ok = remc["E029"].notna().to_numpy()
    xc["E029_zhou_vs_local_bed_agreement"] = float(np.mean(s029[ok] == remc["E029"].to_numpy()[ok]))

    # ---- EpiMap 18-state (GRCh38 BED) and ENCODE peaks (GRCh38)
    pos0 = u.pos_hg38.to_numpy(np.int64) - 1
    for acc, (mark, cell) in F.ENCODE_FILES.items():
        path = F.ENCODE_DIR / f"{acc}.bed.gz"
        if mark == "EpiMap18":
            u[f"epimap18_{cell}"] = state_at(read_bed(path, state=True), u.chrom, pos0)
        else:
            col = f"peak_{mark}_{cell}"
            u[col] = iv.contains(merged_intervals(read_bed(path)), u.chrom, pos0)
            xc[f"n_{col}"] = int(u[col].sum())

    # ---- clocks
    ver = []
    allclocks = {**F.CLOCKS_PRIMARY, **F.CLOCKS_SECONDARY}
    for name, stem in allclocks.items():
        d = read_clock(stem)
        cg = d[d.CpGmarker.str.startswith("cg")]
        coef = cg.set_index("CpGmarker").CoefficientTraining.astype(float)
        u[f"clk_{name}"] = u.probe_id.isin(set(coef.index))
        u[f"coef_{name}"] = u.probe_id.map(coef).astype(float)
        ver.append(dict(clock=name, source_file=f"{stem}.csv", n_markers=len(d[~d.CpGmarker.str.lower().eq("intercept")]),
                        n_cg=len(cg), n_non_cg=int((~d.CpGmarker.str.startswith("cg") &
                                                     ~d.CpGmarker.str.lower().eq("intercept")).sum()),
                        n_in_universe=int(u[f"clk_{name}"].sum()), intercept_listed=bool(d.CpGmarker.str.lower().eq("intercept").any())))
    # cross-checks against independent copies
    orig = pd.read_csv(F.HORVATH_ORIGINAL, skiprows=2)
    orig = orig[orig.CpGmarker.astype(str).str.startswith("cg")].set_index("CpGmarker").CoefficientTraining.astype(float)
    h1 = read_clock("Horvath1").set_index("CpGmarker").CoefficientTraining.astype(float)
    xc["horvath_biolearn_vs_original"] = dict(n_original=int(len(orig)), n_biolearn=int(len(h1)),
                                              same_set=bool(set(orig.index) == set(h1.index)),
                                              max_abs_coef_diff=float(np.max(np.abs(orig - h1.reindex(orig.index)))))
    for name, kfile in [("Hannum2013", "HM450_HannumClock.20230203.gz"), ("PhenoAge2018", "HM27_PhenoAge.20230203.gz"),
                        ("Horvath2013", "HM27_Horvath1Clock.20230203.gz"), ("SkinBlood2018", "HM450_Horvath2Clock.20230203.gz"),
                        ("DunedinPACE2022", "HM450_DunedinPACEClock.20230203.gz"), ("EpiTOC2016", "HM450_EpiTOC.20230329.gz")]:
        k = set(kycg(kfile).index)
        b = set(read_clock(allclocks[name]).CpGmarker) - {"intercept"}
        xc[f"{name}_biolearn_vs_kycg"] = dict(n_biolearn=len(b), n_kycg=len(k), n_common=len(b & k),
                                              only_biolearn=sorted(b - k)[:10], only_kycg=sorted(k - b)[:10])
    pd.DataFrame(ver).to_csv(F.REF / "clock_verification.csv", index=False)
    xc["kycg_duplicates"] = KYCG_DUPLICATES

    # ---- resampling blocks
    u["block_1mb"] = ca.genomic_blocks(u.chrom, u.pos_hg38, F.BLOCK_SIZE)
    u.to_csv(F.REF / "cpg_features.csv.gz", index=False, float_format="%.6g")
    (F.REF / "annotation_crosscheck.json").write_text(json.dumps(xc, indent=2, default=str))
    print(json.dumps(xc, indent=2, default=str))
    F.log_run("f01_features", dict(n=n, n_columns=u.shape[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
