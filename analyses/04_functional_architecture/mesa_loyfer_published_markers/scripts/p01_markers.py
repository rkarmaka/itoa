"""Stage p01: verify the published Table S12 blood markers (identifiers, Loyfer specificity, MESA overlap).

No MESA age information is used. MESA enters only through (i) presence and technical QC in the base probe
harmonization and (ii) the all-ages pooled monocyte and CD4 means (platform-transfer check, age-blind).

Checks per published marker (Blood-Mono+Macro and Blood-T are the analysed groups; B, NK and granulocyte
markers are verified for context only):
  identifiers  probe id format; present in the Illumina GPL13534 manifest; hg19 CHR:MAPINFO equals the published
               'CpG position'; the published hg19 block contains it; Zhou HM450.hg38 unique mapping; the hg38 position
               is a reference CpG in the wgbstools index; whether the published startCpG..endCpG (wgbstools indices)
               contain the probe's hg38 index (tells which genome the published indices refer to)
  specificity  single-CpG Loyfer methylation at the probe's CpG (>= SPEC_MIN_COV reads) in core blood profiles
               (3 paired donors each: monocytes, CD4, CD8, NK, B, granulocytes) and 7 CD4 subtype profiles;
               margins versus every other blood type; broad-T versus CD4-specific classification; monocyte-versus-CD4
               discrimination in every paired donor and against every CD4 subtype
  MESA         present in both GEO matrices; first failing base harmonization step; member of the 360,284-probe
               universe and of the locked 8,577-CpG panel; pooled all-ages MESA monocyte and CD4 means

Outputs: reference/published_markers_verified.csv, results/marker_exclusions.csv,
         results/marker_specificity_summary.csv, results/loyfer_blood_profiles_at_markers.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

from itoa.io.geo import read_annotation_table  # noqa: E402
from itoa.io.loyfer import CpGIndex, read_beta  # noqa: E402

BC, BA = P.BC, P.BA
CORE_TYPES = ["Monocyte", "CD4", "CD8", "NK", "B", "Granulocyte"]
SUBTYPES = ["CD4_naive", "CD4_central_memory", "CD4_effector_memory"]


def loyfer_profiles() -> pd.DataFrame:
    rows = []
    core = pd.read_csv(BC.REPO / "results/identity_fidelity/01_audit/loyfer_core_samples.csv", dtype=str)
    donor_of = dict(zip(core.gsm, core.donor))
    for d in (BC.LOYFER_RAW, BC.LOYFER_SUBTYPE_DIR):
        for f in sorted(d.glob("GSM*.hg38.beta")):
            gsm, title = f.name.split("_", 1)
            title = title.replace(".hg38.beta", "")
            group = title.rsplit("-", 1)[0]
            label = next((k for k, v in P.LOYFER_PROFILES.items() if v == group), None)
            if label is None:
                continue
            rows.append(dict(label=label, gsm=gsm, title=title, donor=donor_of.get(gsm, "other"), path=str(f)))
    return pd.DataFrame(rows)


def main() -> int:
    s12 = pd.read_csv(P.REF / "loyfer_table_s12_blood.csv", dtype=str)
    s12["group"] = s12.Type
    s12["analysed"] = s12.Type.isin(P.TARGET_GROUPS)
    s12["panel"] = s12.Type.map(P.TARGET_GROUPS).fillna("context_only")
    s12["probe_id"] = s12["CpG accession"].str.strip()
    out = s12[["s12_row", "group", "panel", "analysed", "probe_id", "CpG position", "start", "end", "startCpG", "endCpG",
               "Number of CpGs", "Target meth.", "Background meth.", "Diff", "Genomic class", "Gene"]].copy()
    out.columns = ["s12_row", "group", "panel", "analysed", "probe_id", "s12_cpg_position_hg19", "s12_block_start_hg19",
                   "s12_block_end_hg19", "s12_startCpG", "s12_endCpG", "s12_n_cpgs_block", "s12_target_meth",
                   "s12_background_meth", "s12_diff", "s12_genomic_class", "s12_gene"]
    out["id_format_ok"] = out.probe_id.str.fullmatch(r"cg\d{8}")
    out["duplicated_in_s12_blood"] = out.probe_id.duplicated(keep=False)

    # ---- Illumina hg19 manifest
    ann = read_annotation_table(BC.HM450_ILLUMINA, {"probe_id": ("IlmnID",), "chr19": ("CHR",), "pos19": ("MAPINFO",),
                                                    "design": ("Infinium_Design_Type",),
                                                    "relation": ("Relation_to_UCSC_CpG_Island",),
                                                    "refgene": ("UCSC_RefGene_Name",)}).set_index("probe_id")
    out["in_illumina_manifest"] = out.probe_id.isin(ann.index)
    a = ann.reindex(out.probe_id)
    out["illumina_chr_hg19"] = "chr" + a.chr19.astype(str).to_numpy()
    out["illumina_mapinfo_hg19"] = pd.to_numeric(a.pos19, errors="coerce").to_numpy()
    out["illumina_design"] = a.design.to_numpy()
    out["illumina_cgi_relation"] = a.relation.fillna("").replace({"": "OpenSea"}).to_numpy()
    s_chr = out.s12_cpg_position_hg19.str.split(":").str[0]
    s_pos = pd.to_numeric(out.s12_cpg_position_hg19.str.split(":").str[1], errors="coerce")
    out["hg19_position_offset"] = s_pos.to_numpy() - out.illumina_mapinfo_hg19.to_numpy()
    out["hg19_chr_match"] = (s_chr.to_numpy() == out.illumina_chr_hg19.to_numpy())
    out["hg19_position_exact"] = out.hg19_chr_match & (out.hg19_position_offset == 0)
    # S12 'CpG position' is the 0-based (BED) coordinate of the probe CpG (MAPINFO - 1), except where the probe CpG
    # is the first CpG of the block, where it equals the block start; both are accepted as an identifier match.
    out["hg19_position_match_0or1based"] = out.hg19_chr_match & out.hg19_position_offset.isin([0, -1])
    out["hg19_in_published_block"] = out.hg19_chr_match & (out.illumina_mapinfo_hg19 >= pd.to_numeric(out.s12_block_start_hg19)) & \
        (out.illumina_mapinfo_hg19 <= pd.to_numeric(out.s12_block_end_hg19) + 1)

    # ---- Zhou hg38 manifest and wgbstools index
    hm = pd.read_csv(BC.HM450_HG38, sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID", "type"], dtype={"CpG_chrm": str})
    hm = hm[hm.Probe_ID.isin(set(out.probe_id))]
    nmap = hm.groupby("Probe_ID").size()
    hm = hm.drop_duplicates("Probe_ID").set_index("Probe_ID")
    out["zhou_n_mappings"] = nmap.reindex(out.probe_id).fillna(0).astype(int).to_numpy()
    out["chr_hg38"] = hm.CpG_chrm.reindex(out.probe_id).to_numpy()
    out["pos_hg38"] = (hm.CpG_beg.reindex(out.probe_id) + 1).to_numpy()
    out["probe_type"] = hm.type.reindex(out.probe_id).to_numpy()
    idx = CpGIndex(BC.CPG_INDEX)
    ci = np.zeros(len(out), dtype=np.int64)
    for c in out.chr_hg38.dropna().unique():
        m = (out.chr_hg38 == c).to_numpy()
        if c in idx.first:
            ci[m] = idx.lookup(c, out.pos_hg38[m].astype(np.int64).to_numpy())
    out["cpg_index_hg38"] = ci
    out["hg38_is_reference_cpg"] = ci > 0
    sc, ec = pd.to_numeric(out.s12_startCpG), pd.to_numeric(out.s12_endCpG)
    out["s12_cpg_indices_contain_hg38_index"] = (ci >= sc) & (ci < ec + 1)
    mask = pd.read_csv(BC.HM450_MASK, sep="\t", usecols=["Probe_ID", "maskUniq"], dtype=str).set_index("Probe_ID")
    out["zhou_maskUniq"] = mask.maskUniq.reindex(out.probe_id).fillna("").to_numpy()

    # ---- MESA presence and base harmonization
    reasons = pd.read_csv(BC.REF / "probe_exclusion_reasons.csv.gz", index_col=0).first_failing_step
    out["in_mesa_matrices"] = out.probe_id.isin(reasons.index)
    out["base_first_failing_step"] = reasons.reindex(out.probe_id).fillna("absent from both GEO matrices").to_numpy()
    out["in_base_universe"] = out.base_first_failing_step == "retained"
    refall = pd.read_csv(BC.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    locked = set(BA.panels()["identity_primary"])
    out["in_locked_8577"] = out.probe_id.isin(locked)
    for col in ["lineage_identity", "subtype_variable_identity", "direction", "stable_margin", "cgi_relation"]:
        out[f"base_{col}"] = refall[col].reindex(out.probe_id).to_numpy()
    # detection-failure counts (technical) for transparency
    mc = BA.caches()["mono"]; cc = BA.caches()["cd4"]
    ri = BA.row_index("mono")
    rows = np.array([ri.get(p, -1) for p in out.probe_id])
    out["det_fail_arrays_mono"] = np.where(rows >= 0, mc["det_fail"][np.maximum(rows, 0)].astype(np.int64), -1)
    out["det_fail_arrays_cd4"] = np.where(rows >= 0, cc["det_fail"][np.maximum(rows, 0)].astype(np.int64), -1)

    # ---- Loyfer single-CpG profiles
    prof = loyfer_profiles()
    prof.drop(columns="path").to_csv(P.RES / "loyfer_blood_profiles_used.csv", index=False)
    ok_idx = out.cpg_index_hg38.to_numpy()
    vals = {}
    covs = {}
    for _, r in prof.iterrows():
        Mv, Nv = read_beta(r.path, np.maximum(ok_idx, 1), n_cpg=idx.total)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where((Nv >= P.SPEC_MIN_COV) & (ok_idx > 0), Mv / np.maximum(Nv, 1), np.nan)
        key = f"{r.label}|{r.donor if r.donor != 'other' else r.title.rsplit('-', 1)[1]}"
        vals[key] = f; covs[key] = np.where(ok_idx > 0, Nv, 0)
    V = pd.DataFrame(vals, index=out.probe_id); N = pd.DataFrame(covs, index=out.probe_id)
    long = V.reset_index().melt(id_vars="probe_id", var_name="profile", value_name="meth")
    long["coverage"] = N.reset_index().melt(id_vars="probe_id", value_name="cov")["cov"].to_numpy()
    long["cell_type"] = long.profile.str.split("|").str[0]; long["donor"] = long.profile.str.split("|").str[1]
    long = long.merge(out[["probe_id", "group"]].drop_duplicates("probe_id"), on="probe_id")
    long.to_csv(P.RES / "loyfer_blood_profiles_at_markers.csv", index=False)
    for t in CORE_TYPES + SUBTYPES:
        cols = [c for c in V.columns if c.split("|")[0] == t]
        out[f"loyfer_{t}_mean"] = V[cols].mean(axis=1, skipna=True).to_numpy()
        out[f"loyfer_{t}_n_profiles"] = V[cols].notna().sum(axis=1).to_numpy()
        out[f"loyfer_{t}_min_cov"] = N[cols].min(axis=1).to_numpy()
    core_donors = ["49", "51", "54"]
    dm = np.column_stack([V.get(f"CD4|{d}") - V.get(f"Monocyte|{d}") for d in core_donors])   # CD4 - mono per paired donor
    sub_cols = [c for c in V.columns if c.split("|")[0] in SUBTYPES]
    mono_mean = out.loyfer_Monocyte_mean.to_numpy()

    def classify(r_i):
        r = out.iloc[r_i]
        g = r.group
        m = {t: r[f"loyfer_{t}_mean"] for t in CORE_TYPES}
        if g == "Blood-Mono+Macro":
            target = m["Monocyte"]; others = {t: m[t] - target for t in CORE_TYPES if t != "Monocyte"}
        elif g == "Blood-T":
            target = max(m["CD4"], m["CD8"]); others = {t: m[t] - target for t in ["Monocyte", "NK", "B", "Granulocyte"]}
        else:
            key = {"Blood-B": "B", "Blood-NK": "NK", "Blood-Granul": "Granulocyte"}[g]
            target = m[key]; others = {t: m[t] - target for t in CORE_TYPES if t != key}
        shared = [t for t, v in others.items() if np.isfinite(v) and v < P.SPEC_TAU]
        missing = [t for t, v in others.items() if not np.isfinite(v)]
        return target, min([v for v in others.values() if np.isfinite(v)], default=np.nan), ";".join(shared), ";".join(missing)

    res = [classify(i) for i in range(len(out))]
    out["loyfer_target_mean"] = [x[0] for x in res]
    out["loyfer_min_margin_vs_other_blood"] = [x[1] for x in res]
    out["loyfer_low_also_in"] = [x[2] for x in res]
    out["loyfer_blood_types_missing"] = [x[3] for x in res]
    # broad T versus CD4-specific (Blood-T markers): CD8 - CD4 and CD4 - CD8 margins
    d84 = out.loyfer_CD8_mean - out.loyfer_CD4_mean
    out["cd8_minus_cd4"] = d84
    tclass = np.where(out.group != "Blood-T", "",
                      np.where(d84 >= P.SPEC_TAU, "CD4-biased (CD8 methylated)",
                               np.where(-d84 >= P.SPEC_TAU, "CD8-biased (CD4 methylated)",
                                        np.where((out.loyfer_CD4_mean <= out.loyfer_Monocyte_mean - P.SPEC_TAU) &
                                                 (out.loyfer_CD8_mean <= out.loyfer_Monocyte_mean - P.SPEC_TAU),
                                                 "broad T (CD4 and CD8 unmethylated)", "T, weak vs monocytes"))))
    tclass = np.where((out.group == "Blood-T") & (out.loyfer_CD4_mean.isna() | out.loyfer_CD8_mean.isna()),
                      "not evaluable (coverage)", tclass)
    out["t_marker_class"] = tclass
    # monocyte-versus-CD4 discrimination (the contrast measured in MESA)
    expected = np.where(out.group == "Blood-Mono+Macro", 1.0, np.where(out.group == "Blood-T", -1.0, np.nan))  # sign of CD4 - mono
    with np.errstate(invalid="ignore"):
        sub_d = np.column_stack([V[c].to_numpy() - mono_mean for c in sub_cols])
        paired_ok = np.all(np.sign(dm) == expected[:, None], axis=1) & np.all(np.abs(dm) >= P.SPEC_TAU, axis=1)
        sub_ok = np.all(np.sign(sub_d) == expected[:, None], axis=1) & np.all(np.abs(sub_d) >= P.SPEC_TAU, axis=1)
    out["loyfer_cd4_minus_mono_paired_min_abs"] = np.nanmin(np.abs(dm), axis=1)
    out["loyfer_cd4_minus_mono_mean"] = out.loyfer_CD4_mean - out.loyfer_Monocyte_mean
    out["mono_vs_cd4_paired_ok"] = paired_ok & np.isfinite(dm).all(axis=1)
    out["mono_vs_cd4_subtype_ok"] = sub_ok & np.isfinite(sub_d).all(axis=1)
    out["mono_vs_cd4_discriminating"] = out.mono_vs_cd4_paired_ok & out.mono_vs_cd4_subtype_ok

    # ---- MESA pooled (all ages, age-blind) platform check, matched cohort
    pairs = BA.matched()
    present = out.probe_id[out.in_mesa_matrices].unique().tolist()
    fin = []
    for key in ("mono", "cd4"):
        c = BA.caches()[key]; col = {s: i for i, s in enumerate(c["samples"].astype(str))}
        rr = np.array([BA.row_index(key)[p] for p in present]); cc_ = np.array([col[str(p)] for p in pairs.participant])
        blk = np.asarray(c["beta"][np.sort(rr)], dtype=np.float64)[:, cc_]
        blk = blk[np.argsort(np.argsort(rr))]
        fin.append(pd.DataFrame(dict(probe_id=present, **{f"mesa_{key}_pooled_mean": np.nanmean(blk, axis=1),
                                                          f"mesa_{key}_n_finite": np.isfinite(blk).sum(axis=1)})))
    mm = fin[0].merge(fin[1], on="probe_id")
    out = out.merge(mm, on="probe_id", how="left")
    out["mesa_cd4_minus_mono"] = out.mesa_cd4_pooled_mean - out.mesa_mono_pooled_mean
    out["mesa_direction_agrees_with_loyfer"] = np.sign(out.mesa_cd4_minus_mono) == np.sign(out.loyfer_cd4_minus_mono_mean)

    # ---- panel eligibility (technical only; no specificity or age filtering for the primary panel)
    out["primary_panel_member"] = out.analysed & out.in_base_universe
    out["exclusion_reason"] = np.where(~out.analysed, "context group (not analysed)",
                                       np.where(out.in_base_universe, "", out.base_first_failing_step))
    out.to_csv(P.REF / "published_markers_verified.csv", index=False)

    an = out[out.analysed]
    excl = an[~an.primary_panel_member][["group", "probe_id", "s12_gene", "base_first_failing_step", "zhou_maskUniq",
                                         "det_fail_arrays_mono", "det_fail_arrays_cd4", "loyfer_Monocyte_min_cov",
                                         "loyfer_CD4_min_cov", "mono_vs_cd4_discriminating"]]
    excl.to_csv(P.RES / "marker_exclusions.csv", index=False)
    summ = []
    for g, d in out.groupby("group"):
        summ.append(dict(group=g, analysed=bool(d.analysed.iloc[0]), n_published=len(d), id_format_ok=int(d.id_format_ok.sum()),
                         in_illumina_manifest=int(d.in_illumina_manifest.sum()), hg19_position_exact=int(d.hg19_position_exact.sum()), hg19_position_match_0or1based=int(d.hg19_position_match_0or1based.sum()),
                         hg19_in_published_block=int(d.hg19_in_published_block.sum()),
                         hg38_unique_reference_cpg=int((d.hg38_is_reference_cpg & (d.zhou_n_mappings == 1)).sum()),
                         s12_indices_contain_hg38_index=int(d.s12_cpg_indices_contain_hg38_index.sum()),
                         in_mesa_matrices=int(d.in_mesa_matrices.sum()), in_base_universe=int(d.in_base_universe.sum()),
                         in_locked_8577=int(d.in_locked_8577.sum()),
                         mono_vs_cd4_discriminating_loyfer=int(d.mono_vs_cd4_discriminating.sum()),
                         mesa_direction_agrees=int(d.mesa_direction_agrees_with_loyfer.sum()),
                         loyfer_target_mean=float(d.loyfer_target_mean.mean()),
                         median_min_margin_vs_other_blood=float(d.loyfer_min_margin_vs_other_blood.median()),
                         n_low_also_in_other_blood=int((d.loyfer_low_also_in != "").sum()),
                         t_classes=json.dumps(d.t_marker_class[d.t_marker_class != ""].value_counts().to_dict())))
    summ = pd.DataFrame(summ)
    summ.to_csv(P.RES / "marker_specificity_summary.csv", index=False)
    print(summ.T.to_string())
    print(excl.to_string())
    print(an[["group", "probe_id", "loyfer_Monocyte_mean", "loyfer_CD4_mean", "loyfer_CD8_mean", "loyfer_NK_mean",
              "loyfer_B_mean", "loyfer_Granulocyte_mean", "t_marker_class", "loyfer_low_also_in", "mono_vs_cd4_discriminating",
              "mesa_cd4_minus_mono", "in_locked_8577"]].round(3).to_string())
    P.log_run("p01_markers", dict(n_analysed=int(an.shape[0]), n_primary=int(an.primary_panel_member.sum())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
