#!/usr/bin/env python3
"""Stage 4: Build fixed autosomal masked CpG universe with genomic annotations,
construct independent youthful whole-blood references (GSE87571, GSE40279, GSE149318),
validate blood deconvolution & synthetic mixture sensitivity on GSE110554, and run
lifespan clock + ITOA positive-control calibration on held-out GSE87571 adults.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from itoa.clinical import clocks, deconvolution, itoa_metrics
from itoa.io import annotations as anno
from itoa.io.xlsx import read_sheet, sheet_names

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "clinical_validation" / "cache"
REF_CACHE = CACHE / "references"
REF_CACHE.mkdir(parents=True, exist_ok=True)
BIOLEARN = ROOT / "data" / "clinical_validation" / "clocks" / "biolearn" / "biolearn" / "data"
OUT_RES = ROOT / "results" / "clinical_validation"
OUT_RES.mkdir(parents=True, exist_ok=True)


def parse_series_matrix_meta(path: Path) -> pd.DataFrame:
    """Parse GEO series_matrix header into a clean per-sample metadata DataFrame indexed by GSM."""
    gsms: list[str] = []
    titles: list[str] = []
    sources: list[str] = []
    char_lines: list[list[str]] = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                sources = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_lines.append([x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]])
    n = len(gsms)
    recs = [{"gsm": gsms[i], "title": titles[i] if i < len(titles) else "", "source": sources[i] if i < len(sources) else ""} for i in range(n)]
    for vals in char_lines:
        for i in range(min(n, len(vals))):
            v = vals[i].strip()
            if ":" in v:
                k, val = v.split(":", 1)
                k_clean = k.strip().lower()
                if k_clean not in recs[i] or not recs[i][k_clean]:
                    recs[i][k_clean] = val.strip()
    return pd.DataFrame(recs).set_index("gsm")


def build_cpg_universe() -> pd.DataFrame:
    """Build fixed autosomal, Zhou-unmasked 450K intersect EPIC CpG table with ChromHMM, CGI, clock, and lineage tags."""
    out_pq = REF_CACHE / "cpg_universe_450k_epic.parquet"
    if out_pq.exists():
        print(f"Loaded cached CpG universe: {out_pq}", flush=True)
        return pd.read_parquet(out_pq)

    print("Building fixed 450K intersect EPIC autosomal masked CpG universe...", flush=True)
    m450 = anno.illumina(ROOT / "data/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz", autosomal_cg_only=True)
    mepic = anno.zhou_manifest(ROOT / "data/annotations/infinium_hg19/EPIC.hg19.manifest.tsv.gz", autosomal_cg_only=True, expected_build="hg19")
    mask450 = anno.zhou_mask(ROOT / "data/annotations/infinium/HM450.hg38.mask.tsv.gz")
    maskepic = anno.zhou_mask(ROOT / "data/annotations/infinium/EPIC.hg38.mask.tsv.gz")

    shared = m450.index.intersection(mepic.index)
    df = m450.loc[shared, ["chrom", "position"]].copy()
    df["probe_type"] = m450.loc[shared, "probe_type"].astype(str) if "probe_type" in m450.columns else mepic.loc[shared, "probe_type"].astype(str)
    df["mask_450k"] = mask450["mask_general"].reindex(shared).fillna(False).astype(bool)
    df["mask_epic"] = maskepic["mask_general"].reindex(shared).fillna(False).astype(bool)
    df["mask_any"] = df["mask_450k"] | df["mask_epic"]

    # Map Roadmap E062 (PBMC) and E003 (hESC) ChromHMM 15-state segmentations (hg19, 1-based MAPINFO)
    e062_bed = anno.chromhmm_bed(ROOT / "data/E062_15_coreMarks_mnemonics.bed.gz")
    e003_bed = anno.chromhmm_bed(ROOT / "data/annotations/roadmap_hg19/E003_15_coreMarks_mnemonics.bed.gz")
    df["state_e062"] = anno.map_intervals(df, e062_bed, position_base=1, probe_assembly="hg19", interval_assembly="hg19").fillna("Other")
    df["state_e003"] = anno.map_intervals(df, e003_bed, position_base=1, probe_assembly="hg19", interval_assembly="hg19").fillna("Other")

    # Map UCSC CpG islands (Island / Shore / Shelf / OpenSea)
    cgi_df = anno.ucsc_cpg_islands(ROOT / "data/annotations/ucsc_hg19/cpgIslandExt.txt.gz")
    df["cgi_context"] = anno.assign_cgi_class(df, cgi_df, position_base=1, probe_assembly="hg19", island_assembly="hg19")

    # Simplify E062 compartments
    def map_e062_comp(s: str) -> str:
        num = int(s.split("_")[0]) if "_" in s and s.split("_")[0].isdigit() else -1
        if num in (1, 2):
            return "Active_TSS"
        if num in (3, 4, 5):
            return "Transcribed"
        if num in (6, 7):
            return "Enhancer"
        if num in (9, 15):
            return "Het_Quies"
        if num in (10, 11, 12):
            return "Bivalent"
        if num == 13:
            return "PRC2_Strong"
        return "Other"

    def is_e003_prc2_biv(s: str) -> bool:
        num = int(s.split("_")[0]) if "_" in s and s.split("_")[0].isdigit() else -1
        return num in (10, 11, 12, 13)

    df["comp_e062"] = [map_e062_comp(str(s)) for s in df["state_e062"]]
    df["is_prc2_biv_e003"] = [is_e003_prc2_biv(str(s)) for s in df["state_e003"]]

    # Clock CpG tags
    csets = clocks.clock_cpg_sets(BIOLEARN)
    df["is_clock_union"] = df.index.isin(csets["Clock_Union"])
    for cname in ("Horvath1", "Hannum", "Horvath2", "PhenoAge", "GrimAgeV1", "GrimAgeV2", "DunedinPACE"):
        df[f"is_{cname}"] = df.index.isin(csets[cname])

    # Leukocyte lineage markers (Salas EPIC 600 + Reinius 450K 600)
    salas = set(pd.read_csv(BIOLEARN / "EPIC_salas_18_reference.csv", index_col=0).index)
    reinius = set(pd.read_csv(BIOLEARN / "450K_reinius_12_reference.csv", index_col=0).index)
    df["is_leukocyte_lineage"] = df.index.isin(salas | reinius)

    # 1 Mb genomic blocks for block bootstrap
    df["block_1mb"] = df["chrom"].astype(str) + ":" + (df["position"].astype(np.int64) // 1_000_000).astype(str)

    # Keep unmasked autosomal shared probes (plus save mask stats)
    n_total = len(df)
    df_clean = df.loc[~df["mask_any"]].copy()
    print(f"Shared autosomal 450K∩EPIC probes: {n_total:,}; unmasked passing Zhou general mask: {len(df_clean):,}", flush=True)
    print("E062 compartments:", df_clean["comp_e062"].value_counts().to_dict(), flush=True)
    print("Clock_Union in universe:", int(df_clean["is_clock_union"].sum()), "PRC2_Biv_E003:", int(df_clean["is_prc2_biv_e003"].sum()), flush=True)
    df_clean.to_parquet(out_pq)
    return df_clean


def load_selected_rows_tsv_gz(
    path: Path,
    wanted_probes: set[str],
    col_indices: list[int],
    *,
    skip_until: str | None = None,
    sep: str = "\t",
) -> tuple[list[str], np.ndarray]:
    """Stream-read only wanted_probes and col_indices from a large gzipped matrix into float64 (n_probes, n_cols)."""
    probe_ids: list[str] = []
    rows_data: list[np.ndarray] = []
    in_table = skip_until is None
    header_done = False
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if not in_table:
                if line.startswith(skip_until):
                    in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if not header_done:
                header_done = True
                continue
            parts = line.rstrip("\r\n").split(sep)
            pid = parts[0].strip('"')
            if pid not in wanted_probes:
                continue
            vals = np.empty(len(col_indices), dtype=np.float64)
            for k, ci in enumerate(col_indices):
                s = parts[ci].strip('"') if ci < len(parts) else ""
                if s in ("", "NA", "NaN", "nan", "null", "NULL"):
                    vals[k] = np.nan
                else:
                    try:
                        vals[k] = float(s)
                    except ValueError:
                        vals[k] = np.nan
            probe_ids.append(pid)
            rows_data.append(vals)
    mat = np.vstack(rows_data) if rows_data else np.empty((0, len(col_indices)), dtype=np.float64)
    return probe_ids, mat


def build_gse87571_references_and_lifespan(univ: pd.DataFrame) -> dict:
    """Build primary GSE87571 youthful whole-blood references + age-window sensitivities + held-out lifespan benchmark."""
    cache_meta = REF_CACHE / "gse87571_summary.json"
    if cache_meta.exists() and (REF_CACHE / "ref_GSE87571_nonsmoker_20_35.npz").exists():
        print("Loaded cached GSE87571 references.", flush=True)
        return json.loads(cache_meta.read_text())

    print("Reading GSE87571 metadata & smoking annotations...", flush=True)
    meta = parse_series_matrix_meta(ROOT / "data/GSE87571/GSE87571_series_matrix.txt.gz")
    meta["age_num"] = pd.to_numeric(meta["age"].str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0], errors="coerce")
    meta["is_female"] = meta["gender"].str.lower().str.startswith("f").astype(float)
    meta["sample_key"] = meta["title"].str.extract(r"(X\d+)")[0]

    # Smoking status from supplementary xlsx
    sx_path = ROOT / "data/GSE87571/GSE87571_additional_sample_chararcteristics.xlsx"
    sx_rows = read_sheet(sx_path, sheet_names(sx_path)[0])
    hdr_row = next(i for i, r in enumerate(sx_rows) if r and r[0].strip().lower() == "geo accession")
    hdr = sx_rows[hdr_row]
    smoke_col = next(i for i, h in enumerate(hdr) if "smoke" in h.lower())
    smoke_map = {r[0].strip(): r[smoke_col].strip() for r in sx_rows[hdr_row + 1 :] if r and len(r) > smoke_col}
    meta["smoke"] = meta.index.map(smoke_map)
    meta["is_nonsmoker"] = meta["smoke"].astype(str).str.strip().isin({"0", "0.0"})

    # Map matrix1 and matrix2 column indices
    m1_path = ROOT / "data/GSE87571/GSE87571_matrix1of2.txt.gz"
    m2_path = ROOT / "data/GSE87571/GSE87571_matrix2of2.txt.gz"
    with gzip.open(m1_path, "rt") as f:
        h1 = f.readline().rstrip("\r\n").split("\t")
    with gzip.open(m2_path, "rt") as f:
        h2 = f.readline().rstrip("\r\n").split("\t")
    pos1 = {c: i for i, c in enumerate(h1) if not c.endswith(".1") and c != "ID_REF"}
    pos2 = {c: i for i, c in enumerate(h2) if not c.endswith(".1") and c != "ID_REF"}

    # Select reference subsets AND a stratified held-out lifespan evaluation subset (n=150 across ages 15-94, disjoint from 20-35 ref!)
    valid = meta[meta["age_num"].notna() & meta["sample_key"].notna()].copy()
    ref_primary_mask = valid["is_nonsmoker"] & (valid["age_num"] >= 20) & (valid["age_num"] <= 35)
    ref_all_20_35_mask = (valid["age_num"] >= 20) & (valid["age_num"] <= 35)
    ref_18_30_mask = valid["is_nonsmoker"] & (valid["age_num"] >= 18) & (valid["age_num"] <= 30)
    ref_25_40_mask = valid["is_nonsmoker"] & (valid["age_num"] >= 25) & (valid["age_num"] <= 40)

    # Held-out lifespan evaluation: all donors outside [20, 35] plus a 20% held-out slice? No: keep ALL 20-35 non-smokers in ref_primary,
    # and evaluate lifespan calibration on all donors with age > 35 (ages 36-94, n~500, strictly disjoint from 20-35 reference!)
    # Actually let's stream ALL 729 valid samples? 390k x 729 float64 = 2.2 GB RAM — super easy on this Mac, or float32 during read -> float64!
    # Even cleaner: load all probes in universe + all clock/deconv probes for the reference cohorts (~220 samples) + 180 lifespan eval samples!
    rng = np.random.default_rng(20261221)
    eval_pool = valid.loc[~ref_all_20_35_mask & (valid["age_num"] >= 36)].index.tolist()
    eval_idx = sorted(rng.choice(eval_pool, size=min(180, len(eval_pool)), replace=False).tolist())
    # Also include 20 held-out young smokers/non-ref? Keep strictly disjoint!
    needed_gsms = sorted(set(valid.index[ref_all_20_35_mask | ref_18_30_mask | ref_25_40_mask].tolist()) | set(eval_idx))
    needed_keys = [valid.loc[g, "sample_key"] for g in needed_gsms]

    # Collect all probes needed: universe + all clock + deconv + DunedinPACE gold probes
    extra_probes = set(univ.index)
    for s in clocks.clock_cpg_sets(BIOLEARN).values():
        extra_probes |= s
    extra_probes |= set(pd.read_csv(BIOLEARN / "DunedinPACE_Gold_Means.csv", index_col=0).index)
    extra_probes |= set(pd.read_csv(BIOLEARN / "450K_reinius_12_reference.csv", index_col=0).index)
    extra_probes |= set(pd.read_csv(BIOLEARN / "EPIC_salas_18_reference.csv", index_col=0).index)

    k1 = [(g, pos1[k]) for g, k in zip(needed_gsms, needed_keys) if k in pos1]
    k2 = [(g, pos2[k]) for g, k in zip(needed_gsms, needed_keys) if k in pos2]
    print(f"Streaming GSE87571: {len(k1)} samples from part1, {len(k2)} from part2 (~{len(extra_probes):,} probes)...", flush=True)

    p1, m1 = load_selected_rows_tsv_gz(m1_path, extra_probes, [ci for _, ci in k1])
    p2, m2 = load_selected_rows_tsv_gz(m2_path, extra_probes, [ci for _, ci in k2])
    assert p1 == p2, "Probe ordering mismatch between GSE87571 matrix parts!"
    gsms_all = [g for g, _ in k1] + [g for g, _ in k2]
    mat_all = np.hstack([m1, m2])  # (n_probes, n_samples)
    betas_df = pd.DataFrame(mat_all, index=p1, columns=gsms_all)

    # Universe alignment (only finite in >= 98% of primary ref)
    u_probes = [p for p in univ.index if p in betas_df.index]
    u_mat = betas_df.loc[u_probes].to_numpy(dtype=np.float64)  # (J, N)

    # Save each reference profile (impute any <2% sporadic probe NaNs within reference by probe mean across ref donors)
    ref_defs = {
        "ref_GSE87571_nonsmoker_20_35": valid.index[ref_primary_mask].tolist(),
        "ref_GSE87571_all_20_35": valid.index[ref_all_20_35_mask].tolist(),
        "ref_GSE87571_nonsmoker_18_30": valid.index[ref_18_30_mask].tolist(),
        "ref_GSE87571_nonsmoker_25_40": valid.index[ref_25_40_mask].tolist(),
    }
    gsm_to_col = {g: i for i, g in enumerate(gsms_all)}
    summary = {"n_universe_probes_present": len(u_probes), "references": {}}

    # Filter to probes finite in >=98% of primary reference
    prim_cols = [gsm_to_col[g] for g in ref_defs["ref_GSE87571_nonsmoker_20_35"]]
    prim_sub = u_mat[:, prim_cols]
    keep_probe = np.mean(np.isfinite(prim_sub), axis=1) >= 0.98
    u_probes_clean = [p for p, ok in zip(u_probes, keep_probe) if ok]
    u_mat_clean = u_mat[keep_probe]
    print(f"GSE87571 clean universe probes (>=98% complete in primary ref): {len(u_probes_clean):,}", flush=True)

    for rname, rgsms in ref_defs.items():
        cols = [gsm_to_col[g] for g in rgsms]
        P_r = u_mat_clean[:, cols].T.copy()  # (n_ref, J)
        # Fill sporadic <=2% NaNs within reference by probe mean across reference donors
        nan_m = ~np.isfinite(P_r)
        if nan_m.any():
            pm = np.nanmean(P_r, axis=0)
            pm = np.where(np.isfinite(pm), pm, 0.5)
            rows_n, cols_n = np.where(nan_m)
            P_r[rows_n, cols_n] = pm[cols_n]
        P_r = np.clip(P_r, 0.0, 1.0)
        q_mean = P_r.mean(axis=0)
        q_sd = P_r.std(axis=0, ddof=1)
        q_q1 = np.quantile(P_r, 0.25, axis=0)
        q_q3 = np.quantile(P_r, 0.75, axis=0)
        np.savez_compressed(
            REF_CACHE / f"{rname}.npz",
            probes=np.asarray(u_probes_clean),
            sample_ids=np.asarray(rgsms),
            P_ref=P_r.astype(np.float32),  # compact on disk, cast to float64 on load
            q_mean=q_mean,
            q_sd=q_sd,
            q_q1=q_q1,
            q_q3=q_q3,
        )
        ages_r = valid.loc[rgsms, "age_num"].to_numpy(dtype=np.float64)
        fem_r = valid.loc[rgsms, "is_female"].to_numpy(dtype=np.float64)
        summary["references"][rname] = {
            "n_donors": len(rgsms),
            "age_min": float(ages_r.min()),
            "age_max": float(ages_r.max()),
            "age_mean": float(ages_r.mean()),
            "pct_female": float(100.0 * fem_r.mean()),
            "n_probes": len(u_probes_clean),
            "probe_list_sha256": hashlib.sha256("\n".join(u_probes_clean).encode()).hexdigest()[:16],
        }
        print(f"  Saved {rname}: n={len(rgsms)}, age={ages_r.min():.0f}-{ages_r.max():.0f} (mean {ages_r.mean():.1f}), F={100*fem_r.mean():.1f}%", flush=True)

    # Run positive-control lifespan clock + ITOA calibration on held-out GSE87571 adults (ages 36-94, disjoint!)
    eval_df = betas_df[eval_idx]
    eval_meta = valid.loc[eval_idx]
    clk_df, clk_cov = clocks.compute_all_clocks(
        eval_df, BIOLEARN,
        ages=eval_meta["age_num"].to_numpy(dtype=np.float64),
        is_female=eval_meta["is_female"].to_numpy(dtype=np.float64),
    )
    deconv_df, deconv_info = deconvolution.deconvolve_blood(eval_df, BIOLEARN / "450K_reinius_12_reference.csv")
    # Compute sample-level ITOA D_i relative to primary ref
    prim_npz = np.load(REF_CACHE / "ref_GSE87571_nonsmoker_20_35.npz", allow_pickle=True)
    q_prim = prim_npz["q_mean"].astype(np.float64)
    P_ev = u_mat_clean[:, [gsm_to_col[g] for g in eval_idx]].T.copy()
    nan_e = ~np.isfinite(P_ev)
    if nan_e.any():
        r_n, c_n = np.where(nan_e)
        P_ev[r_n, c_n] = q_prim[c_n]
    P_ev = np.clip(P_ev, 0.0, 1.0)
    u_sub = univ.loc[u_probes_clean]
    regs = {
        "All": np.arange(len(u_probes_clean), dtype=np.int64),
        "Clock_Union": np.flatnonzero(u_sub["is_clock_union"].to_numpy()),
        "NonClock_All": np.flatnonzero(~u_sub["is_clock_union"].to_numpy()),
        "PRC2_Biv_E003": np.flatnonzero(u_sub["is_prc2_biv_e003"].to_numpy()),
    }
    itoa_ev = itoa_metrics.sample_level_itoa_metrics(P_ev, q_prim, regs, ref_q1=prim_npz["q_q1"], ref_q3=prim_npz["q_q3"], ref_sd=prim_npz["q_sd"])
    ages_ev = eval_meta["age_num"].to_numpy(dtype=np.float64)

    cal = {}
    for c in ["Horvath1", "Hannum", "Horvath2", "PhenoAge", "GrimAgeV1", "GrimAgeV2", "DunedinPACE", "DunedinPoAm38"]:
        v = clk_df[c].to_numpy(dtype=np.float64)
        r = float(np.corrcoef(ages_ev, v)[0, 1])
        mae_v = float(np.mean(np.abs(v - ages_ev))) if c not in ("DunedinPACE", "DunedinPoAm38") else float("nan")
        cal[c] = {"pearson_r_age": r, "mae_years": mae_v, "coverage": clk_cov[c]["coverage_frac"]}
    for col in ["D__All", "D__Clock_Union", "D__NonClock_All", "D__PRC2_Biv_E003", "KL_rev__All", "JSD__All", "H__All", "EML__All", "EIS__All"]:
        cal[f"ITOA_{col}"] = {"pearson_r_age": float(np.corrcoef(ages_ev, itoa_ev[col].to_numpy())[0, 1])}

    # Also test exact cohort decomposition on young-eval (36-50) vs old-eval (70-94)
    y_m = (ages_ev >= 36) & (ages_ev <= 50)
    o_m = ages_ev >= 70
    P_ref_prim = prim_npz["P_ref"].astype(np.float64)
    dec_y = itoa_metrics.cohort_decomposition(P_ev[y_m], P_ref_prim)
    dec_o = itoa_metrics.cohort_decomposition(P_ev[o_m], P_ref_prim)
    summary["lifespan_positive_control"] = {
        "n_eval": len(eval_idx),
        "age_range": [float(ages_ev.min()), float(ages_ev.max())],
        "calibration": cal,
        "cohort_36_50": dec_y,
        "cohort_70_plus": dec_o,
        "deconv_info": deconv_info,
    }
    print("\n=== GSE87571 LIFESPAN POSITIVE CONTROL (n=180, ages 36-94) ===", flush=True)
    for k, v in cal.items():
        print(f"  {k:26s}: r_age={v['pearson_r_age']:+.3f}" + (f"  MAE={v['mae_years']:.2f}y" if np.isfinite(v.get("mae_years", np.nan)) else ""), flush=True)
    print(f"  Cohort D (36-50 vs 70+): {dec_y['D']*1e4:.2f} -> {dec_o['D']*1e4:.2f} (1e-4 b^2); disp share 70+={dec_o['dispersion_share_unbiased']*100:.1f}%; max_quad_res={dec_o['max_quad_residual']:.1e}", flush=True)

    cache_meta.write_text(json.dumps(summary, indent=2))
    return summary


def build_secondary_references(univ: pd.DataFrame) -> dict:
    """Build Sensitivity Reference 1 (GSE40279 19-39 y) and Reference 2 (GSE149318 EPIC lean 22-35 y)."""
    prim_probes = np.load(REF_CACHE / "ref_GSE87571_nonsmoker_20_35.npz", allow_pickle=True)["probes"].tolist()
    wanted = set(prim_probes)
    out = {}

    # 1. GSE40279 (450K whole blood, 19-39 y)
    p40 = REF_CACHE / "ref_GSE40279_19_39.npz"
    if not p40.exists():
        print("\nBuilding Sensitivity Reference GSE40279 (19-39 y)...", flush=True)
        path40 = ROOT / "data/GSE40279/GSE40279_series_matrix.txt.gz"
        meta40 = parse_series_matrix_meta(path40)
        age_col = next(c for c in meta40.columns if "age" in c)
        meta40["age_num"] = pd.to_numeric(meta40[age_col].str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0], errors="coerce")
        young40 = meta40[(meta40["age_num"] >= 19) & (meta40["age_num"] <= 39)].index.tolist()
        # Get column header inside series_matrix table
        with gzip.open(path40, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith("!series_matrix_table_begin"):
                    hdr = [x.strip('"') for x in f.readline().rstrip("\r\n").split("\t")]
                    break
        col_map = {c: i for i, c in enumerate(hdr)}
        cols = [col_map[g] for g in young40 if g in col_map]
        gsms = [g for g in young40 if g in col_map]
        pids, mat = load_selected_rows_tsv_gz(path40, wanted, cols, skip_until="!series_matrix_table_begin")
        df40 = pd.DataFrame(mat, index=pids, columns=gsms).reindex(prim_probes)
        P_r = df40.to_numpy(dtype=np.float64).T.copy()
        valid_mask = np.mean(np.isfinite(P_r), axis=0) >= 0.90
        nan_m = (~np.isfinite(P_r)) & valid_mask[None, :]
        if nan_m.any():
            pm = np.full(P_r.shape[1], np.nan, dtype=np.float64)
            pm[valid_mask] = np.nanmean(P_r[:, valid_mask], axis=0)
            rn, cn = np.where(nan_m)
            P_r[rn, cn] = pm[cn]
        P_r[:, valid_mask] = np.clip(P_r[:, valid_mask], 0.0, 1.0)
        q_mean = np.full(P_r.shape[1], np.nan, dtype=np.float64)
        q_sd = np.full(P_r.shape[1], np.nan, dtype=np.float64)
        q_q1 = np.full(P_r.shape[1], np.nan, dtype=np.float64)
        q_q3 = np.full(P_r.shape[1], np.nan, dtype=np.float64)
        q_mean[valid_mask] = P_r[:, valid_mask].mean(0)
        q_sd[valid_mask] = P_r[:, valid_mask].std(0, ddof=1)
        q_q1[valid_mask] = np.quantile(P_r[:, valid_mask], 0.25, axis=0)
        q_q3[valid_mask] = np.quantile(P_r[:, valid_mask], 0.75, axis=0)
        np.savez_compressed(
            p40, probes=np.asarray(prim_probes), sample_ids=np.asarray(gsms),
            P_ref=P_r.astype(np.float32), q_mean=q_mean, q_sd=q_sd,
            q_q1=q_q1, q_q3=q_q3, valid_mask=valid_mask,
        )
        out["ref_GSE40279_19_39"] = {"n_donors": len(gsms), "n_probes_present": int(valid_mask.sum()), "age_mean": float(meta40.loc[gsms, "age_num"].mean())}
        print(f"  Saved ref_GSE40279_19_39: n={len(gsms)}, valid={int(valid_mask.sum())}/{len(prim_probes)}", flush=True)
    else:
        z = np.load(p40, allow_pickle=True)
        out["ref_GSE40279_19_39"] = {"n_donors": int(len(z["sample_ids"])), "n_probes_present": int(len(z["probes"]))}

    # 2. GSE149318 (EPIC v1 lean healthy young-adult whole blood, 22-35 y)
    p149 = REF_CACHE / "ref_GSE149318_EPIC_lean_22_35.npz"
    if not p149.exists():
        print("Building EPIC Platform-Matched Reference GSE149318 (lean 22-35 y)...", flush=True)
        sm149 = ROOT / "data/clinical_validation/raw/GSE149318/GSE149318_series_matrix.txt.gz"
        bm149 = ROOT / "data/clinical_validation/raw/GSE149318/GSE149318_beta_values.txt.gz"
        meta149 = parse_series_matrix_meta(sm149)
        meta149["age_num"] = pd.to_numeric(meta149["age"].str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0], errors="coerce")
        is_blood = meta149["tissue"].str.lower().str.contains("blood", na=False)
        is_lean = meta149["bmi group"].str.lower().str.contains("lean", na=False)
        young149 = meta149[is_blood & is_lean & (meta149["age_num"] >= 22) & (meta149["age_num"] <= 35)]
        with gzip.open(bm149, "rt", errors="ignore") as f:
            hdr149 = [x.strip('"') for x in f.readline().rstrip("\r\n").split("\t")]
        # Match columns by title or participant id
        col_idx = []
        matched_ids = []
        for gsm, row in young149.iterrows():
            cand_names = [row["title"], gsm, row.get("participant id", ""), f"{row.get('participant id','')}_blood", f"{row.get('participant id','')}_Blood"]
            found = None
            for i, h in enumerate(hdr149):
                if h in cand_names or any(c and h.lower() == c.lower() for c in cand_names):
                    found = i
                    break
            if found is None:
                # try substring on participant id + blood
                pid_s = str(row.get("participant id", "")).strip()
                if pid_s:
                    for i, h in enumerate(hdr149):
                        if pid_s.lower() in h.lower() and ("blood" in h.lower() or "wb" in h.lower()):
                            found = i
                            break
            if found is not None:
                col_idx.append(found)
                matched_ids.append(gsm)
        print(f"  GSE149318 header sample={hdr149[:6]}; matched {len(col_idx)}/{len(young149)} young lean blood samples", flush=True)
        if len(col_idx) >= 5:
            pids, mat = load_selected_rows_tsv_gz(bm149, wanted, col_idx)
            df149 = pd.DataFrame(mat, index=pids, columns=matched_ids).reindex(prim_probes)
            P_r = df149.to_numpy(dtype=np.float64).T.copy()
            valid_mask = np.mean(np.isfinite(P_r), axis=0) >= 0.90
            nan_m = (~np.isfinite(P_r)) & valid_mask[None, :]
            if nan_m.any():
                pm = np.full(P_r.shape[1], np.nan, dtype=np.float64)
                pm[valid_mask] = np.nanmean(P_r[:, valid_mask], axis=0)
                rn, cn = np.where(nan_m)
                P_r[rn, cn] = pm[cn]
            P_r[:, valid_mask] = np.clip(P_r[:, valid_mask], 0.0, 1.0)
            q_mean = np.full(P_r.shape[1], np.nan, dtype=np.float64)
            q_sd = np.full(P_r.shape[1], np.nan, dtype=np.float64)
            q_q1 = np.full(P_r.shape[1], np.nan, dtype=np.float64)
            q_q3 = np.full(P_r.shape[1], np.nan, dtype=np.float64)
            q_mean[valid_mask] = P_r[:, valid_mask].mean(0)
            q_sd[valid_mask] = P_r[:, valid_mask].std(0, ddof=1)
            q_q1[valid_mask] = np.quantile(P_r[:, valid_mask], 0.25, axis=0)
            q_q3[valid_mask] = np.quantile(P_r[:, valid_mask], 0.75, axis=0)
            np.savez_compressed(
                p149, probes=np.asarray(prim_probes), sample_ids=np.asarray(matched_ids),
                P_ref=P_r.astype(np.float32), q_mean=q_mean, q_sd=q_sd,
                q_q1=q_q1, q_q3=q_q3, valid_mask=valid_mask,
            )
            out["ref_GSE149318_EPIC_lean_22_35"] = {"n_donors": len(matched_ids), "n_probes_present": int(valid_mask.sum()), "age_mean": float(young149.loc[matched_ids, "age_num"].mean())}
            print(f"  Saved ref_GSE149318_EPIC_lean_22_35: n={len(matched_ids)}, valid={int(valid_mask.sum())}/{len(prim_probes)}", flush=True)
        else:
            out["ref_GSE149318_EPIC_lean_22_35"] = {"error": f"column match failed; header[:10]={hdr149[:10]}, titles[:5]={young149['title'].tolist()[:5]}"}
    else:
        z = np.load(p149, allow_pickle=True)
        out["ref_GSE149318_EPIC_lean_22_35"] = {"n_donors": int(len(z["sample_ids"])), "n_probes_present": int(len(z["probes"]))}

    return out


def validate_deconvolution_and_mixture_effects(univ: pd.DataFrame) -> dict:
    """Validate Salas EPIC & Reinius 450K QP deconvolution on GSE110554 12 ground-truth mixtures
    AND quantify how pure cellular composition shifts perturb ITOA vs. clocks!
    """
    print("\n=== GSE110554 DECONVOLUTION & ARTIFICIAL MIXTURE PERTURBATION BENCHMARK ===", flush=True)
    sm_path = ROOT / "data/GSE110554/GSE110554_series_matrix.txt.gz"
    meta = parse_series_matrix_meta(sm_path)
    mix_gsms = meta.index[meta["cell type"].str.upper() == "MIX"].tolist()
    print(f"Found {len(mix_gsms)} artificial ground-truth mixtures in GSE110554", flush=True)

    prim_npz = np.load(REF_CACHE / "ref_GSE87571_nonsmoker_20_35.npz", allow_pickle=True)
    prim_probes = prim_npz["probes"].tolist()
    q_prim = prim_npz["q_mean"].astype(np.float64)

    wanted = set(prim_probes)
    for s in clocks.clock_cpg_sets(BIOLEARN).values():
        wanted |= s
    wanted |= set(pd.read_csv(BIOLEARN / "DunedinPACE_Gold_Means.csv", index_col=0).index)
    wanted |= set(pd.read_csv(BIOLEARN / "EPIC_salas_18_reference.csv", index_col=0).index)
    wanted |= set(pd.read_csv(BIOLEARN / "450K_reinius_12_reference.csv", index_col=0).index)

    with gzip.open(sm_path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                hdr = [x.strip('"') for x in f.readline().rstrip("\r\n").split("\t")]
                break
    col_map = {c: i for i, c in enumerate(hdr)}
    cols = [col_map[g] for g in mix_gsms]
    pids, mat = load_selected_rows_tsv_gz(sm_path, wanted, cols, skip_until="!series_matrix_table_begin")
    mix_df = pd.DataFrame(mat, index=pids, columns=mix_gsms)

    # Ground-truth proportions (stored as 0..100 in GSE110554 metadata)
    truth = pd.DataFrame({
        "Neu": pd.to_numeric(meta.loc[mix_gsms, "neu"]) / 100.0,
        "CD4T": pd.to_numeric(meta.loc[mix_gsms, "cd4t"]) / 100.0,
        "CD8T": pd.to_numeric(meta.loc[mix_gsms, "cd8t"]) / 100.0,
        "NK": pd.to_numeric(meta.loc[mix_gsms, "nk"]) / 100.0,
        "Bcell": pd.to_numeric(meta.loc[mix_gsms, "bcell"]) / 100.0,
        "Mono": pd.to_numeric(meta.loc[mix_gsms, "mono"]) / 100.0,
    }, index=mix_gsms)

    deconv_bench = {}
    for pname, fn in [("Salas_EPIC_6cell", "EPIC_salas_18_reference.csv"), ("Reinius_450K_6cell", "450K_reinius_12_reference.csv")]:
        est_raw, info = deconvolution.deconvolve_blood(mix_df, BIOLEARN / fn)
        est = deconvolution.standardize_cell_columns(est_raw)
        per_cell = {}
        all_t, all_e = [], []
        for ct in ["Neu", "CD4T", "CD8T", "NK", "Bcell", "Mono"]:
            t_v = truth[ct].to_numpy(dtype=np.float64)
            e_v = est[ct].to_numpy(dtype=np.float64)
            all_t.append(t_v); all_e.append(e_v)
            per_cell[ct] = {
                "pearson_r": float(np.corrcoef(t_v, e_v)[0, 1]),
                "mae": float(np.mean(np.abs(t_v - e_v))),
                "rmse": float(np.sqrt(np.mean((t_v - e_v) ** 2))),
            }
        at, ae = np.concatenate(all_t), np.concatenate(all_e)
        overall = {"overall_r": float(np.corrcoef(at, ae)[0, 1]), "overall_mae": float(np.mean(np.abs(at - ae))), "overall_rmse": float(np.sqrt(np.mean((at - ae) ** 2)))}
        deconv_bench[pname] = {"overall": overall, "per_cell": per_cell, "panel_info": info}
        print(f"  {pname}: overall r={overall['overall_r']:.4f}, MAE={overall['overall_mae']*100:.2f} pp, RMSE={overall['overall_rmse']*100:.2f} pp", flush=True)

    # Quantify pure cell-mixture perturbation on ITOA metrics vs clocks across the 12 mixtures!
    u_mix = mix_df.reindex(prim_probes).to_numpy(dtype=np.float64).T.copy()
    nan_m = ~np.isfinite(u_mix)
    if nan_m.any():
        rn, cn = np.where(nan_m)
        u_mix[rn, cn] = q_prim[cn]
    u_mix = np.clip(u_mix, 0.0, 1.0)
    u_sub = univ.loc[prim_probes]
    regs = {
        "All": np.arange(len(prim_probes), dtype=np.int64),
        "Clock_Union": np.flatnonzero(u_sub["is_clock_union"].to_numpy()),
        "NonClock_All": np.flatnonzero(~u_sub["is_clock_union"].to_numpy()),
        "PRC2_Biv_E003": np.flatnonzero(u_sub["is_prc2_biv_e003"].to_numpy()),
        "Leukocyte_Lineage": np.flatnonzero(u_sub["is_leukocyte_lineage"].to_numpy()),
    }
    itoa_mix = itoa_metrics.sample_level_itoa_metrics(u_mix, q_prim, regs)
    clk_mix, _ = clocks.compute_all_clocks(mix_df, BIOLEARN)
    neu_frac = truth["Neu"].to_numpy(dtype=np.float64)

    mix_perturb = {}
    for col in ["D__All", "D__Clock_Union", "D__NonClock_All", "D__PRC2_Biv_E003", "D__Leukocyte_Lineage", "KL_rev__All", "JSD__All", "H__All"]:
        v = itoa_mix[col].to_numpy(dtype=np.float64)
        mix_perturb[f"ITOA_{col}"] = {
            "mean": float(v.mean()), "sd_across_mixtures": float(v.std(ddof=1)),
            "range": [float(v.min()), float(v.max())],
            "r_with_neutrophil_frac": float(np.corrcoef(v, neu_frac)[0, 1]),
        }
    for c in ["Horvath1", "Hannum", "Horvath2", "PhenoAge", "DunedinPACE", "DunedinPoAm38"]:
        v = clk_mix[c].to_numpy(dtype=np.float64)
        mix_perturb[f"Clock_{c}"] = {
            "mean": float(v.mean()), "sd_across_mixtures": float(v.std(ddof=1)),
            "range": [float(v.min()), float(v.max())],
            "r_with_neutrophil_frac": float(np.corrcoef(v, neu_frac)[0, 1]),
        }

    # Also save mixture table for plotting!
    mix_tbl = pd.concat([truth.reset_index(names="gsm"), clk_mix.reset_index(drop=True), itoa_mix.reset_index(drop=True)], axis=1)
    mix_tbl.to_csv(OUT_RES / "tables" / "gse110554_mixture_benchmark.csv", index=False)

    print("  Pure cell-mixture sensitivity across 12 artificial blood mixtures:", flush=True)
    for k in ["ITOA_D__All", "ITOA_D__PRC2_Biv_E003", "ITOA_D__Leukocyte_Lineage", "ITOA_H__All", "Clock_Horvath1", "Clock_Hannum", "Clock_PhenoAge", "Clock_DunedinPACE"]:
        m = mix_perturb[k]
        print(f"    {k:28s}: SD={m['sd_across_mixtures']:.5f}, r(Neu)={m['r_with_neutrophil_frac']:+.3f}", flush=True)

    res = {"deconvolution_validation": deconv_bench, "mixture_perturbation": mix_perturb}
    (OUT_RES / "tables" / "gse110554_deconv_benchmark.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    univ = build_cpg_universe()
    s1 = build_gse87571_references_and_lifespan(univ)
    s2 = build_secondary_references(univ)
    s3 = validate_deconvolution_and_mixture_effects(univ)

    # Build and cache 1:5 matched non-clock controls anchored strictly to primary ref q_mean
    prim_npz = np.load(REF_CACHE / "ref_GSE87571_nonsmoker_20_35.npz", allow_pickle=True)
    prim_probes = prim_npz["probes"]
    u_sub = univ.loc[prim_probes]
    matched_idx = itoa_metrics.build_matched_nonclock_controls(
        prim_probes,
        u_sub["is_clock_union"].to_numpy(),
        prim_npz["q_mean"].astype(np.float64),
        u_sub["cgi_context"].to_numpy(),
        u_sub["probe_type"].to_numpy(),
        ratio=5,
        seed=20261221,
    )
    np.save(REF_CACHE / "matched_nonclock_idx.npy", matched_idx)
    print(f"\nSaved 1:5 matched non-clock control index: n={len(matched_idx)} (for {int(u_sub['is_clock_union'].sum())} clock CpGs)", flush=True)

    out = {"gse87571": s1, "secondary_references": s2, "gse110554_benchmark": s3, "n_matched_nonclock": int(len(matched_idx))}
    (OUT_RES / "tables" / "stage4_references_and_benchmarks.json").write_text(json.dumps(out, indent=2))
    print("\nStage 4 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
