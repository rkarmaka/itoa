#!/usr/bin/env python3
"""Stage 5: Unified, resumable ingestion, QC, clock scoring, leukocyte deconvolution,
sample-level & cohort-level ITOA decompositions, and reference/cell-composition sensitivity
extraction across all 10 verified Tier 1 & Tier 2 clinical intervention cohorts.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from itoa.clinical import clocks, deconvolution, itoa_metrics
from itoa.io.idat import read_epic_manifest_stream, read_idat_bytes
from itoa.preprocessing import epic as epic_prep

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "clinical_validation" / "raw"
CACHE = ROOT / "data" / "clinical_validation" / "cache"
REF_CACHE = CACHE / "references"
COHORT_CACHE = CACHE / "cohorts"
COHORT_CACHE.mkdir(parents=True, exist_ok=True)
BIOLEARN = ROOT / "data" / "clinical_validation" / "clocks" / "biolearn" / "biolearn" / "data"


# --------------------------------------------------------------------------- metadata & matrix readers
def parse_series_matrix_meta(path: Path) -> pd.DataFrame:
    """Parse GEO series_matrix header including titles, descriptions, supplementary files, and all characteristics."""
    gsms: list[str] = []
    titles: list[str] = []
    sources: list[str] = []
    descs: list[str] = []
    supps: list[str] = []
    char_lines: list[list[str]] = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            parts = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            if line.startswith("!Sample_geo_accession"):
                gsms = parts
            elif line.startswith("!Sample_title"):
                titles = parts
            elif line.startswith("!Sample_source_name_ch1"):
                sources = parts
            elif line.startswith("!Sample_description"):
                if not descs:
                    descs = parts
            elif line.startswith("!Sample_supplementary_file"):
                if not supps:
                    supps = parts
            elif line.startswith("!Sample_characteristics_ch1"):
                char_lines.append(parts)
    n = len(gsms)
    recs = [
        {
            "gsm": gsms[i],
            "title": titles[i] if i < len(titles) else "",
            "source": sources[i] if i < len(sources) else "",
            "description": descs[i] if i < len(descs) else "",
            "supp_file": supps[i] if i < len(supps) else "",
        }
        for i in range(n)
    ]
    for vals in char_lines:
        for i in range(min(n, len(vals))):
            v = vals[i].strip()
            if ":" in v:
                k, val = v.split(":", 1)
                kc = k.strip().lower()
                if kc not in recs[i] or not recs[i][kc]:
                    recs[i][kc] = val.strip()
    return pd.DataFrame(recs).set_index("gsm")


def _extract_num(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series.astype(str).str.extract(r"(-?[0-9]+(?:\.[0-9]+)?)")[0], errors="coerce").to_numpy(dtype=np.float64)


def stream_beta_table(
    path: Path,
    wanted_probes: set[str],
    col_map_fn,
    *,
    sep: str = "\t",
    skip_until: str | None = None,
    skip_blank_first: bool = False,
    skip_extra_header_rows: int = 0,
    r_table_no_id_header: bool = False,
) -> pd.DataFrame:
    """Memory-efficient streaming reader returning float64 DataFrame (probes x GSMs)."""
    probe_ids: list[str] = []
    rows_buf: list[np.ndarray] = []
    with gzip.open(path, "rt", encoding="utf-8-sig", errors="ignore") as f:
        if skip_until:
            for line in f:
                if line.startswith(skip_until):
                    break
        header_line = f.readline().rstrip("\r\n")
        if skip_blank_first and not header_line.strip():
            header_line = f.readline().rstrip("\r\n")
        hdr_raw = [x.strip('"').strip() for x in header_line.split(sep)]
        if r_table_no_id_header:
            # First column of data rows is probe ID, header starts at sample column 1
            hdr = ["ID_REF"] + hdr_raw
        else:
            hdr = hdr_raw
        for _ in range(skip_extra_header_rows):
            f.readline()

        gsm_order, col_indices = col_map_fn(hdr)
        if not gsm_order:
            raise ValueError(f"Zero columns matched in {path.name}; header[:8]={hdr[:8]}")
        n_sel = len(col_indices)

        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\r\n").split(sep)
            if not parts:
                continue
            pid = parts[0].strip('"').strip()
            if pid not in wanted_probes:
                continue
            vals = np.empty(n_sel, dtype=np.float64)
            for k, ci in enumerate(col_indices):
                s = parts[ci].strip('"').strip() if ci < len(parts) else ""
                if s in ("", "NA", "NaN", "nan", "NULL", "null", "Inf", "-Inf"):
                    vals[k] = np.nan
                else:
                    try:
                        vals[k] = float(s)
                    except ValueError:
                        vals[k] = np.nan
            probe_ids.append(pid)
            rows_buf.append(vals)

    mat = np.vstack(rows_buf) if rows_buf else np.empty((0, len(gsm_order)), dtype=np.float64)
    df = pd.DataFrame(mat, index=probe_ids, columns=gsm_order)
    if df.index.has_duplicates:
        df = df.loc[~df.index.duplicated(keep="first")]
    return df


def read_epic_raw_tar_betas(tar_path: Path, gsms: list[str], wanted_probes: set[str], *, compute_sex_only: bool = False) -> tuple[pd.DataFrame | None, dict[str, dict]]:
    """Process raw EPIC IDATs inside a GEO *_RAW.tar archive using ITOA's validated pure-Python IDAT pipeline."""
    manifest_tar = tar_path
    with tarfile.open(tar_path, "r") as tf:
        members = tf.getnames()
        man_members = [m for m in members if "GPL21145" in m and m.endswith(".csv.gz")]
    if not man_members:
        # Fallback to repository's verified local EPIC manifest inside GSE201752_RAW.tar (read-only)
        manifest_tar = ROOT / "data/GSE201752/GSE201752_RAW.tar"
        with tarfile.open(manifest_tar, "r") as tf:
            man_members = [m for m in tf.getnames() if "GPL21145" in m and m.endswith(".csv.gz")]
    with tarfile.open(manifest_tar, "r") as tf:
        raw_man = tf.extractfile(man_members[0]).read()
    with gzip.open(io.BytesIO(raw_man), "rt", encoding="utf-8", newline="") as stream:
        manifest = read_epic_manifest_stream(stream)

    neg_addr = manifest["control_address"][manifest["control_type"] == "NEGATIVE"]
    probe_ids = manifest["probe_id"]
    keep_mask = np.array([p in wanted_probes for p in probe_ids], dtype=bool)
    kept_probes = probe_ids[keep_mask].tolist()

    beta_cols: dict[str, np.ndarray] = {}
    qc_info: dict[str, dict] = {}
    with tarfile.open(tar_path, "r") as tf:
        m_by_name = {m.name: m for m in tf.getmembers()}
        for gsm in gsms:
            grn_m = [n for n in m_by_name if n.startswith(gsm + "_") and n.endswith("_Grn.idat.gz")]
            red_m = [n for n in m_by_name if n.startswith(gsm + "_") and n.endswith("_Red.idat.gz")]
            if not grn_m or not red_m:
                continue
            g_bytes = gzip.decompress(tf.extractfile(m_by_name[grn_m[0]]).read())
            r_bytes = gzip.decompress(tf.extractfile(m_by_name[red_m[0]]).read())
            grn = read_idat_bytes(g_bytes, name=grn_m[0])
            red = read_idat_bytes(r_bytes, name=red_m[0])
            sigs = epic_prep.probe_signals(grn, red, manifest)
            sex_st = epic_prep.sex_statistic(sigs["m"], sigs["u"], manifest["chrom"])
            pred_s = epic_prep.predicted_sex(sex_st["y_minus_x"])
            neg = epic_prep.negative_control_stats(grn, red, neg_addr)
            detp = epic_prep.detection_p(sigs, neg)
            fail_frac = float(np.mean(~np.isfinite(detp) | (detp > 0.01)))
            qc_info[gsm] = {
                "predicted_sex": pred_s,
                "sex_y_minus_x": sex_st["y_minus_x"],
                "detp_fail_frac": fail_frac,
            }
            if not compute_sex_only:
                b = epic_prep.beta(sigs["m"], sigs["u"], offset=100.0)
                b = np.where(np.isfinite(detp) & (detp <= 0.01), b, np.nan)
                beta_cols[gsm] = b[keep_mask]

    if compute_sex_only:
        return None, qc_info
    return pd.DataFrame(beta_cols, index=kept_probes), qc_info


# --------------------------------------------------------------------------- cohort loaders
def load_cohort(cohort_id: str, wanted_probes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (betas_df [probes x GSM], clinical_meta_df [indexed by GSM], cohort_spec)."""
    if cohort_id == "GSE74548":
        meta = parse_series_matrix_meta(RAW / "GSE74548/GSE74548_series_matrix.txt.gz")
        meta["participant_id"] = "S" + meta["subject"].astype(str).str.strip()
        meta["timepoint"] = np.where(meta["time point"].str.lower().str.contains("follow"), "POST", "PRE")
        meta["arm"] = np.where(meta["intervention"].str.lower().str.contains("folic"), "Treatment", "Control")
        meta["arm_bin"] = (meta["arm"] == "Treatment").astype(float)
        meta["age"] = _extract_num(meta["age at baseline"]) + np.where(meta["timepoint"] == "POST", 2.0, 0.0)
        meta["age_baseline"] = _extract_num(meta["age at baseline"])
        meta["is_female"] = meta["gender"].str.lower().str.startswith("f").astype(float)
        meta["batch_plate"] = meta["bisulfite plate"].astype(str)
        meta["mthfr_TT"] = (meta["mthfr c677t genotype"].str.upper().str.strip() == "TT").astype(float)
        meta["clin_homocysteine"] = _extract_num(meta["plasma homocysteine levels (µm/l)"])
        meta["clin_folate"] = _extract_num(meta["serum folate levels (nm/l)"])
        meta["clin_b12"] = _extract_num(meta["serum vitamin b12 levels (pm/l)"])

        desc_to_gsm = dict(zip(meta["description"], meta.index))
        def cmap(hdr):
            from collections import Counter
            cnt = Counter(hdr)
            gs, ci = [], []
            for i, h in enumerate(hdr):
                # Exclude ambiguous duplicated column headers in GEO deposit (905BL, 319BL, 436T3M, 681T3M)!
                if h in desc_to_gsm and cnt[h] == 1:
                    gs.append(desc_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE74548/GSE74548_SWAN_norm_betas.txt.gz", wanted_probes, cmap)
        spec = {"tier": "Tier 1", "design": "RCT", "tissue": "blood", "platform": "450K", "deconv_panel": "450K_reinius_12_reference.csv",
                "paired": True, "has_control_arm": True}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE199700":
        meta = parse_series_matrix_meta(RAW / "GSE199700/GSE199700_series_matrix.txt.gz")
        meta["participant_id"] = "P" + meta["title"].str.split(",").str[0].str.strip()
        meta["timepoint"] = meta["time"].str.upper().str.strip()
        meta["arm"] = meta["disease state"].str.upper().str.strip()  # NGG vs PG
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = 1.0
        # Map clinical endpoints; mask physiologically impossible 0.00 entries as NaN per frozen DESIGN.md!
        clin_map = {
            "clin_sbp": "sbp (mmhg)", "clin_dbp": "dbp (mmhg)", "clin_bm": "bm (kg)",
            "clin_wc": "wc (cm)", "clin_hc": "hc (cm)", "clin_bmi": "bmi (kg/m2)",
            "clin_efe": "efe (repetitions)", "clin_sas": "sas (repetitions)",
            "clin_agility": "agility (sec)", "clin_6mwt": "6mwt (m)",
            "clin_uric_acid": "uric acid (mg/dl)", "clin_chol": "cholesterol (mg/dl)",
            "clin_glucose": "glucose (mg/dl)", "clin_hdl": "hdl (mg/dl)",
            "clin_ldl": "ldl (mg/dl)", "clin_tg": "triglycerides (mg/dl)",
            "clin_insulin": "insulin ui/ml",
        }
        for dst, src in clin_map.items():
            v = _extract_num(meta[src]) if src in meta.columns else np.full(len(meta), np.nan)
            v = np.where(v <= 0.0, np.nan, v)
            meta[dst] = v
        meta["clin_homa_ir"] = (meta["clin_glucose"] * meta["clin_insulin"]) / 405.0
        meta["is_prediabetic"] = (meta["arm"] == "PG").astype(float)

        desc_to_gsm = dict(zip(meta["description"], meta.index))
        def cmap(hdr):
            from collections import Counter
            cnt = Counter(hdr)
            gs, ci = [], []
            for i, h in enumerate(hdr):
                # Exclude ambiguous duplicated column headers in GEO deposit (905BL, 319BL, 436T3M, 681T3M)!
                if h in desc_to_gsm and cnt[h] == 1:
                    gs.append(desc_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE199700/GSE199700_Matrix_processed.txt.gz", wanted_probes, cmap, skip_blank_first=True, skip_extra_header_rows=1)
        spec = {"tier": "Tier 1", "design": "Longitudinal_SingleArm", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False,
                "allow_sparse_corrupt_mask": True}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE270856":
        meta = parse_series_matrix_meta(RAW / "GSE270856/GSE270856_series_matrix.txt.gz")
        meta["participant_id"] = "P" + meta["title"].str.extract(r"\[(\d+)\]")[0].astype(str)
        meta["timepoint"] = "POST7"
        meta["arm"] = "POST7_MIDPOINT"
        meta["is_female"] = 1.0
        # Attach age from GSE199700 by participant_id!
        m199 = parse_series_matrix_meta(RAW / "GSE199700/GSE199700_series_matrix.txt.gz")
        m199["pid"] = "P" + m199["title"].str.split(",").str[0].str.strip()
        m199["age_n"] = _extract_num(m199["age"])
        age_map = m199.groupby("pid")["age_n"].median().to_dict()
        meta["age"] = meta["participant_id"].map(age_map)
        clin_map = {
            "clin_sbp": "sbp (mmhg)", "clin_dbp": "dbp (mmhg)", "clin_bm": "bm (kg)",
            "clin_wc": "wc (cm)", "clin_hc": "hc (cm)", "clin_bmi": "bmi (kg/m2)",
            "clin_efe": "efe (repetitions)", "clin_sas": "sas (repetitions)",
            "clin_agility": "agility (sec)", "clin_6mwt": "6mwt (m)",
            "clin_upper_1rm": "upper limb 1rm  (kg)", "clin_lower_1rm": "low limb 1rm (kg)",
            "clin_uric_acid": "uric acid (mg/dl)", "clin_glucose": "glucose (mg/dl)",
            "clin_tg": "triglycerides (mg/dl)", "clin_insulin": "insulin ui/ml",
        }
        for dst, src in clin_map.items():
            v = _extract_num(meta[src]) if src in meta.columns else np.full(len(meta), np.nan)
            v = np.where(v <= 0.0, np.nan, v)
            meta[dst] = v
        meta["clin_homa_ir"] = (meta["clin_glucose"] * meta["clin_insulin"]) / 405.0
        # Row 0 is 'ID_REF\tSAMPLE 1\t...'; Row 1 has the exact numeric participant IDs ('\t233\t287\t226\t...') matching 'POST7 [233]'!
        pid_to_gsm = dict(zip(meta["participant_id"].str.lstrip("P"), meta.index))
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in pid_to_gsm:
                    gs.append(pid_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE270856/GSE270856_Matrix.txt.gz", wanted_probes, cmap, skip_until="ID_REF")
        spec = {"tier": "Tier 1 (Midpoint of GSE199700)", "design": "Midpoint_Subcohort", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": False, "has_control_arm": False,
                "allow_sparse_corrupt_mask": True}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE176168":
        meta = parse_series_matrix_meta(RAW / "GSE176168/GSE176168_series_matrix.txt.gz")
        meta["participant_id"] = meta["patient"].astype(str).str.strip()
        meta["timepoint"] = np.where(meta["week"].str.lower().str.contains("12"), "POST", "PRE")
        meta["arm"] = np.where(meta["response"].str.upper().str.strip() == "R", "Responder", "NonResponder")
        meta["clin_response_bin"] = (meta["response"].str.upper().str.strip() == "R").astype(float)
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = (meta["gender"].str.upper().str.strip() == "F").astype(float)
        title_to_gsm = dict(zip(meta["title"], meta.index))
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in title_to_gsm and "detection" not in h.lower():
                    gs.append(title_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE176168/GSE176168_Norm_Betas.csv.gz", wanted_probes, cmap, sep=",")
        spec = {"tier": "Tier 1", "design": "Longitudinal_TreatmentResponse", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE191297":
        meta = parse_series_matrix_meta(RAW / "GSE191297/GSE191297_series_matrix.txt.gz")
        meta["participant_id"] = "IBD_" + meta["patient"].astype(str).str.strip()
        tp_raw = meta["timepoint"].str.lower().str.strip()
        meta["timepoint"] = np.where(tp_raw == "baseline", "PRE", np.where(tp_raw == "2w", "W2", "POST"))
        meta["arm"] = np.where(meta["remission at week 14"].str.lower().str.startswith("rem"), "Remission", "NonRemission")
        meta["clin_remission_bin"] = (meta["arm"] == "Remission").astype(float)
        meta["clin_diagnosis_uc"] = (meta["diagnosis"].str.upper().str.strip() == "UC").astype(float)
        meta["age"] = np.nan  # absent from GEO SOFT; documented explicitly
        # Infer sex from RAW IDAT chrX/Y intensities using validated itoa.preprocessing.epic
        _, sex_qc = read_epic_raw_tar_betas(RAW / "GSE191297/GSE191297_RAW.tar", meta.index.tolist(), set(), compute_sex_only=True)
        meta["is_female"] = [1.0 if sex_qc.get(g, {}).get("predicted_sex") == "F" else (0.0 if sex_qc.get(g, {}).get("predicted_sex") == "M" else np.nan) for g in meta.index]

        gsm_set = set(meta.index)
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in gsm_set:
                    gs.append(h); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE191297/GSE191297_series_matrix.txt.gz", wanted_probes, cmap, skip_until="!series_matrix_table_begin")
        spec = {"tier": "Tier 1", "design": "Longitudinal_ProspectiveRemission", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE217633":
        meta = parse_series_matrix_meta(RAW / "GSE217633/GSE217633_series_matrix.txt.gz")
        meta["participant_id"] = meta["individual"].astype(str).str.strip()
        t_low = meta["time"].str.lower()
        meta["timepoint"] = np.where(t_low.str.contains("post"), "POST", np.where(t_low.str.contains("control"), "CTRL", "PRE"))
        meta["arm"] = np.where(meta["timepoint"] == "CTRL", "HIV_Neg_Control", "HIV_ART")
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = meta["gender"].str.lower().str.startswith("f").astype(float)
        rna = _extract_num(meta["hiv_rna"])
        meta["clin_hiv_rna"] = rna
        meta["clin_log10_hiv_rna"] = np.where(np.isfinite(rna) & (rna >= 0), np.log10(rna + 1.0), np.nan)
        meta["clin_years_hiv"] = _extract_num(meta["years_hiv"])
        meta["clin_hiv_positive_bin"] = (meta["timepoint"] != "CTRL").astype(float)
        # Column headers in preprocessSheet match suffix after ", " in title (e.g. "PT1-preART")
        key_to_gsm = {}
        for g, t in zip(meta.index, meta["title"]):
            short = t.split(",")[-1].strip()
            key_to_gsm[short] = g
            key_to_gsm[t.strip()] = g
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in key_to_gsm and "detection" not in h.lower():
                    gs.append(key_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE217633/GSE217633_preprocessSheet.tsv.gz", wanted_probes, cmap)
        spec = {"tier": "Tier 1", "design": "Longitudinal_Trial_Plus_Controls", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE328810":
        meta = parse_series_matrix_meta(RAW / "GSE328810/GSE328810_series_matrix.txt.gz")
        meta["participant_id"] = "OB_" + meta["title"].str.extract(r"Patient n\.(\d+)")[0].astype(str)
        meta["timepoint"] = np.where(meta["sample_group"].str.lower().str.contains("after"), "POST", "PRE")
        meta["arm"] = "Exercise"
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = 1.0
        meta["batch_sentrix"] = meta["sentrix_id"].astype(str)
        clin_map = {
            "clin_bmi": "bmi", "clin_weight": "weight", "clin_wc": "wc",
            "clin_fm_pct": "fm_percentage", "clin_ffm_pct": "ffm_percentage",
            "clin_vo2_peak": "vo_2_peak", "clin_rmr": "rmr",
            "clin_chol": "cho", "clin_tmao": "tmao", "clin_tel": "tel",
        }
        for dst, src in clin_map.items():
            v = _extract_num(meta[src]) if src in meta.columns else np.full(len(meta), np.nan)
            # Audit extreme typo in cho (e.g. 5.0 mg/dL vs ~200 mg/dL) -> keep raw & log; only mask <=0
            meta[dst] = np.where(v <= 0.0, np.nan, v)
        # Process RAW EPIC IDATs via itoa.io.idat + itoa.preprocessing.epic so cell composition is UNADJUSTED!
        betas, qc_idats = read_epic_raw_tar_betas(RAW / "GSE328810/GSE328810_RAW.tar", meta.index.tolist(), wanted_probes)
        meta["idat_detp_fail_frac"] = [qc_idats.get(g, {}).get("detp_fail_frac", np.nan) for g in meta.index]
        spec = {"tier": "Tier 1", "design": "Longitudinal_SingleArm_Replication", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False, "source_mode": "raw_idat"}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE328810_cellcorr":
        # Sensitivity cohort: author-provided cell-composition-corrected beta CSV for GSE328810
        meta = parse_series_matrix_meta(RAW / "GSE328810/GSE328810_series_matrix.txt.gz")
        pid_num = meta["title"].str.extract(r"Patient n\.(\d+)")[0].astype(str)
        meta["participant_id"] = "OB_" + pid_num
        meta["timepoint"] = np.where(meta["sample_group"].str.lower().str.contains("after"), "POST", "PRE")
        meta["arm"] = "Exercise"
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = 1.0
        meta["batch_sentrix"] = meta["sentrix_id"].astype(str)
        clin_map = {
            "clin_bmi": "bmi", "clin_weight": "weight", "clin_wc": "wc",
            "clin_fm_pct": "fm_percentage", "clin_ffm_pct": "ffm_percentage",
            "clin_vo2_peak": "vo_2_peak", "clin_rmr": "rmr",
            "clin_chol": "cho", "clin_tmao": "tmao", "clin_tel": "tel",
        }
        for dst, src in clin_map.items():
            v = _extract_num(meta[src]) if src in meta.columns else np.full(len(meta), np.nan)
            meta[dst] = np.where(v <= 0.0, np.nan, v)
        key_to_gsm = {}
        for g, pn, tp in zip(meta.index, pid_num, meta["timepoint"]):
            key_to_gsm[f"{pn}_{'post' if tp == 'POST' else 'pre'}"] = g
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                hc = h.replace('"', "").strip()
                if hc in key_to_gsm:
                    gs.append(key_to_gsm[hc]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(
            RAW / "GSE328810/GSE328810_beta_normalized_cell_corrected.csv.gz",
            wanted_probes, cmap, sep=",",
        )
        spec = {"tier": "Tier 1 (Sensitivity: Author Cell-Corrected)", "design": "Longitudinal_SingleArm_Replication",
                "tissue": "blood", "platform": "EPIC", "deconv_panel": "EPIC_salas_18_reference.csv",
                "paired": True, "has_control_arm": False, "source_mode": "author_cell_corrected"}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE336176":
        meta = parse_series_matrix_meta(RAW / "GSE336176/GSE336176_series_matrix.txt.gz")
        meta["participant_id"] = "IBDX_" + meta["title"].str.extract(r"patient\s+(\S+)")[0].astype(str)
        meta["timepoint"] = "CROSS_SECTIONAL"
        meta["arm"] = meta["treatment"].astype(str).str.strip()
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = meta["sex"].str.lower().str.startswith("f").astype(float)
        meta["is_smoker_now"] = (meta["smokingstatus"].str.lower().str.strip() == "now").astype(float)
        meta["clin_sibdsi"] = _extract_num(meta["sibdsi"])
        meta["clin_active_infl_bin"] = (meta["inflammation"].str.lower().str.strip() == "active").astype(float)
        meta["clin_antitnf_resp_bin"] = np.where(
            meta["arm"] == "Response", 1.0, np.where(meta["arm"] == "Nonresponse", 0.0, np.nan)
        )
        # Keep published cell proportions for external deconvolution benchmark!
        for ct in ("cd4t", "cd8t", "nk", "bcell", "mono", "neu"):
            meta[f"pub_{ct}"] = _extract_num(meta[ct])
        # Map Sentrix ID from supp_file (GSM..._<sentrix>_Grn.idat.gz)
        sentrix_to_gsm = {}
        for g, sf in zip(meta.index, meta["supp_file"]):
            m = re.search(r"(\d{10,}_R\d{2}C\d{2})", str(sf))
            if m:
                sentrix_to_gsm[m.group(1)] = g
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in sentrix_to_gsm:
                    gs.append(sentrix_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(
            RAW / "GSE336176/GSE336176_2026_06_19_betas_forgeo_tabdelim_mj.txt.gz",
            wanted_probes, cmap, r_table_no_id_header=True,
        )
        spec = {"tier": "Tier 1 (Observational)", "design": "CrossSectional_Observational", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": False, "has_control_arm": False}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE149747":
        meta = parse_series_matrix_meta(RAW / "GSE149747/GSE149747_series_matrix.txt.gz")
        # Extract participant ID MDL### from title e.g. 'A-MDL106_v2_5418'
        meta["participant_id"] = meta["title"].str.extract(r"(MDL\d+)")[0].astype(str)
        tp = meta["timepoint (intervention)"].str.lower().str.strip()
        meta["timepoint"] = np.where(tp == "before", "PRE", np.where(tp == "midpoint", "MID", "POST"))
        meta["arm"] = np.where(meta["individual"].str.lower().str.contains("subj"), "Treatment", "Control")
        meta["arm_bin"] = (meta["arm"] == "Treatment").astype(float)
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = 0.0
        title_to_gsm = dict(zip(meta["title"], meta.index))
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in title_to_gsm and "detection" not in h.lower():
                    gs.append(title_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE149747/GSE149747_MDL_Matrix_AverageBetas.csv.gz", wanted_probes, cmap, sep=",")
        spec = {"tier": "Tier 2", "design": "RCT_Saliva", "tissue": "saliva", "platform": "EPIC",
                "deconv_panel": None, "paired": True, "has_control_arm": True}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE240184":
        meta = parse_series_matrix_meta(RAW / "GSE240184/GSE240184_series_matrix.txt.gz")
        meta["participant_id"] = "DRIFT_" + meta["sample id"].astype(str).str.strip()
        meta["timepoint"] = np.where(meta["timepoint"].str.lower().str.contains("3m"), "POST", "PRE")
        meta["arm"] = "CR_IMF"
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = (meta["sex"].str.upper().str.strip() == "F").astype(float)
        meta["batch_plate"] = meta["sample_plate"].astype(str)
        meta["batch_chip"] = meta["chip"].astype(str)
        desc_to_gsm = dict(zip(meta["description"], meta.index))
        def cmap(hdr):
            from collections import Counter
            cnt = Counter(hdr)
            gs, ci = [], []
            for i, h in enumerate(hdr):
                # Exclude ambiguous duplicated column headers in GEO deposit (905BL, 319BL, 436T3M, 681T3M)!
                if h in desc_to_gsm and cnt[h] == 1:
                    gs.append(desc_to_gsm[h]); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE240184/GSE240184_betasGEO.txt.gz", wanted_probes, cmap)
        spec = {"tier": "Tier 2", "design": "Longitudinal_CR_IMF_PooledArms", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False}
        return betas, meta.loc[betas.columns], spec

    if cohort_id == "GSE210245":
        meta = parse_series_matrix_meta(RAW / "GSE210245/GSE210245_series_matrix.txt.gz")
        meta["participant_id"] = meta["sampleid"].astype(str).str.strip()
        meta["timepoint"] = np.where(meta["time"].str.lower().str.contains("second"), "POST", "PRE")
        meta["arm"] = "CordPlasma"
        meta["age"] = _extract_num(meta["age"])
        meta["is_female"] = meta["sex"].str.lower().str.startswith("f").astype(float)
        meta["clin_weight"] = _extract_num(meta["weight"])
        gsm_set = set(meta.index)
        def cmap(hdr):
            gs, ci = [], []
            for i, h in enumerate(hdr):
                if h in gsm_set:
                    gs.append(h); ci.append(i)
            return gs, ci
        betas = stream_beta_table(RAW / "GSE210245/GSE210245_series_matrix.txt.gz", wanted_probes, cmap, skip_until="!series_matrix_table_begin")
        spec = {"tier": "Tier 2", "design": "Longitudinal_SingleArm", "tissue": "blood", "platform": "EPIC",
                "deconv_panel": "EPIC_salas_18_reference.csv", "paired": True, "has_control_arm": False}
        return betas, meta.loc[betas.columns], spec

    raise KeyError(f"Unknown cohort {cohort_id}")


# --------------------------------------------------------------------------- region index & cell-residualization
def build_region_indices(univ_sub: pd.DataFrame, matched_nonclock_probes: set[str]) -> dict[str, np.ndarray]:
    probes = univ_sub.index
    n = len(probes)
    regs = {
        "All": np.arange(n, dtype=np.int64),
        "Clock_Union": np.flatnonzero(univ_sub["is_clock_union"].to_numpy()),
        "NonClock_All": np.flatnonzero(~univ_sub["is_clock_union"].to_numpy()),
        "NonClock_Matched": np.flatnonzero(probes.isin(matched_nonclock_probes)),
        "PRC2_Biv_E003": np.flatnonzero(univ_sub["is_prc2_biv_e003"].to_numpy()),
        "PRC2_Strong_E062": np.flatnonzero(univ_sub["comp_e062"].eq("PRC2_Strong").to_numpy()),
        "Bivalent_E062": np.flatnonzero(univ_sub["comp_e062"].eq("Bivalent").to_numpy()),
        "Active_TSS_E062": np.flatnonzero(univ_sub["comp_e062"].eq("Active_TSS").to_numpy()),
        "Enhancer_E062": np.flatnonzero(univ_sub["comp_e062"].eq("Enhancer").to_numpy()),
        "Transcribed_E062": np.flatnonzero(univ_sub["comp_e062"].eq("Transcribed").to_numpy()),
        "Het_Quies_E062": np.flatnonzero(univ_sub["comp_e062"].eq("Het_Quies").to_numpy()),
        "CGI_Island": np.flatnonzero(univ_sub["cgi_context"].eq("Island").to_numpy()),
        "CGI_OpenSea": np.flatnonzero(univ_sub["cgi_context"].eq("OpenSea").to_numpy()),
        "Leukocyte_Lineage": np.flatnonzero(univ_sub["is_leukocyte_lineage"].to_numpy()),
    }
    return {k: v for k, v in regs.items() if len(v) >= 20}


def cell_residualize_matrix(P: np.ndarray, cell_X: np.ndarray) -> np.ndarray:
    """Regress out 5 linearly independent leukocyte fractions (centered at cohort mean) per CpG
    to produce a cell-composition-residualized methylation matrix clipped to [0, 1]."""
    Xc = cell_X - cell_X.mean(axis=0, keepdims=True)
    # Solve (Xc^T Xc + 1e-8 I) B = Xc^T (P - P.mean(0))
    mu = P.mean(axis=0, keepdims=True)
    Pc = P - mu
    A = Xc.T @ Xc + 1e-8 * np.eye(Xc.shape[1], dtype=np.float64)
    B = np.linalg.solve(A, Xc.T @ Pc)
    return np.clip(P - Xc @ B, 0.0, 1.0)


def process_one_cohort(
    cohort_id: str,
    univ: pd.DataFrame,
    refs: dict[str, dict],
    matched_nonclock_probes: set[str],
    wanted_probes: set[str],
) -> dict:
    out_pq = COHORT_CACHE / f"{cohort_id}_samples.parquet"
    out_dec = COHORT_CACHE / f"{cohort_id}_cohort_decomp.csv"
    out_qc = COHORT_CACHE / f"{cohort_id}_qc.json"
    if out_pq.exists() and out_qc.exists():
        print(f"CACHED {cohort_id}", flush=True)
        return json.loads(out_qc.read_text())

    t0 = time.time()
    print(f"\n==================== PROCESSING {cohort_id} ====================", flush=True)
    betas_df, meta, spec = load_cohort(cohort_id, wanted_probes)
    n_raw_samples = betas_df.shape[1]

    # Verify beta scale [0, 1] and handle documented sparse Excel-locale corruption in GSE199700/GSE270856 (<0.02% cells)
    arr_all = betas_df.to_numpy(dtype=np.float64, copy=True)
    fin_mask = np.isfinite(arr_all)
    if not fin_mask.any():
        raise ValueError(f"{cohort_id}: no finite methylation values loaded")
    corrupt_mask = fin_mask & ((arr_all < -0.05) | (arr_all > 1.05))
    n_corrupt_masked = int(corrupt_mask.sum())
    corrupt_frac = n_corrupt_masked / float(fin_mask.sum())
    if n_corrupt_masked > 0:
        if spec.get("allow_sparse_corrupt_mask") and corrupt_frac < 0.001:
            print(f"  QC masked {n_corrupt_masked:,} sparse Excel-locale corrupt cells ({corrupt_frac*100:.4f}%) as NaN", flush=True)
            arr_all[corrupt_mask] = np.nan
        else:
            raise ValueError(f"{cohort_id}: unexpected methylation scale min={np.nanmin(arr_all)}, max={np.nanmax(arr_all)} ({n_corrupt_masked} out-of-range)")
    # Clip tiny numerical boundary overshoots (<0.05) only if present, record count
    n_overshoot = int(np.sum(np.isfinite(arr_all) & ((arr_all < 0.0) | (arr_all > 1.0))))
    if n_overshoot > 0:
        arr_all = np.clip(arr_all, 0.0, 1.0)
    if n_corrupt_masked > 0 or n_overshoot > 0:
        betas_df = pd.DataFrame(arr_all, index=betas_df.index, columns=betas_df.columns)

    # Drop structurally unmeasured/all-NA rows (>50% missing across cohort, e.g. author-masked rows in GSE240184) before sample QC
    probe_finite_frac = np.mean(np.isfinite(betas_df.to_numpy(dtype=np.float64)), axis=1)
    if np.any(probe_finite_frac < 0.50):
        n_struct_na = int(np.sum(probe_finite_frac < 0.50))
        print(f"  QC dropped {n_struct_na:,} structurally unmeasured probes (>50% NA across cohort) before sample QC", flush=True)
        betas_df = betas_df.loc[probe_finite_frac >= 0.50]

    # Sample QC: exclude samples with >5% missingness across measured probes
    miss_per_sample = np.mean(~np.isfinite(betas_df.to_numpy(dtype=np.float64)), axis=0)
    keep_s = miss_per_sample <= 0.05
    excluded_samples = betas_df.columns[~keep_s].tolist()
    if excluded_samples:
        print(f"  QC excluded {len(excluded_samples)} samples (>5% missing): {excluded_samples[:5]}", flush=True)
        betas_df = betas_df.loc[:, keep_s]
        meta = meta.loc[betas_df.columns].copy()
    meta["sample_missing_frac"] = miss_per_sample[keep_s]

    # 1. Published Epigenetic Clocks
    ages_arr = meta["age"].to_numpy(dtype=np.float64) if "age" in meta.columns else None
    fem_arr = meta["is_female"].to_numpy(dtype=np.float64) if "is_female" in meta.columns else None
    clk_df, clk_cov = clocks.compute_all_clocks(betas_df, BIOLEARN, ages=ages_arr, is_female=fem_arr)
    for c in clk_df.columns:
        meta[f"clock_{c}"] = clk_df[c].to_numpy(dtype=np.float64)

    # 2. Leukocyte Cell-Type Deconvolution (whole blood only!)
    deconv_info = None
    cell_cols_5 = ["cell_CD4T", "cell_CD8T", "cell_NK", "cell_Bcell", "cell_Mono"]
    if spec["deconv_panel"] is not None:
        d6_raw, deconv_info = deconvolution.deconvolve_blood(betas_df, BIOLEARN / spec["deconv_panel"])
        d6 = deconvolution.standardize_cell_columns(d6_raw)
        for ct in ["Neu", "CD4T", "CD8T", "NK", "Bcell", "Mono", "deconv_rmse"]:
            if ct in d6.columns:
                meta[f"cell_{ct}"] = d6[ct].to_numpy(dtype=np.float64)
        # 12-cell extended panel sensitivity for EPIC cohorts
        if spec["platform"] == "EPIC":
            try:
                d12, d12_info = deconvolution.deconvolve_blood(betas_df, BIOLEARN / "twelve_cell_deconv.csv")
                for col in d12.columns:
                    meta[f"cell12_{col}"] = d12[col].to_numpy(dtype=np.float64)
                deconv_info["twelve_cell_mean_rmse"] = d12_info["mean_fit_rmse"]
            except Exception as e:
                deconv_info["twelve_cell_error"] = str(e)

    # 3. Align CpG universe (probes present in cohort with <=2% missingness AND in primary reference!)
    prim_ref = refs["ref_GSE87571_nonsmoker_20_35"]
    prim_probe_to_i = {p: i for i, p in enumerate(prim_ref["probes"])}
    shared_p = [p for p in prim_ref["probes"] if p in betas_df.index]
    sub_mat = betas_df.loc[shared_p].to_numpy(dtype=np.float64)  # (J_shared, N)
    keep_p = np.mean(np.isfinite(sub_mat), axis=1) >= 0.98
    final_probes = [p for p, ok in zip(shared_p, keep_p) if ok]
    P = sub_mat[keep_p].T.copy()  # (N, J_final)
    # Fill tiny sporadic (<2%) NaNs strictly with probe median within cohort (never reference!)
    nan_m = ~np.isfinite(P)
    n_sporadic_imputed = int(nan_m.sum())
    if nan_m.any():
        meds = np.nanmedian(P, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.5)
        rn, cn = np.where(nan_m)
        P[rn, cn] = meds[cn]
    P = np.clip(P, 0.0, 1.0)

    ref_idx_map = np.array([prim_probe_to_i[p] for p in final_probes], dtype=np.int64)
    univ_sub = univ.loc[final_probes]
    regions = build_region_indices(univ_sub, matched_nonclock_probes)

    # 4. Sample-level ITOA metrics
    if spec["tissue"] == "saliva":
        # DESIGN.md rule: NO youthful EPIC saliva reference -> strictly label as adult baseline departure!
        pre_mask = meta["timepoint"].eq("PRE").to_numpy()
        P_ref_use = P[pre_mask]
        q_use = P_ref_use.mean(axis=0)
        q1_use = np.quantile(P_ref_use, 0.25, axis=0)
        q3_use = np.quantile(P_ref_use, 0.75, axis=0)
        sd_use = P_ref_use.std(axis=0, ddof=1)
        ref_label = "adult_saliva_baseline"
    else:
        P_ref_use = prim_ref["P_ref"][:, ref_idx_map].astype(np.float64)
        q_use = prim_ref["q_mean"][ref_idx_map].astype(np.float64)
        q1_use = prim_ref["q_q1"][ref_idx_map].astype(np.float64)
        q3_use = prim_ref["q_q3"][ref_idx_map].astype(np.float64)
        sd_use = prim_ref["q_sd"][ref_idx_map].astype(np.float64)
        ref_label = "ref_GSE87571_nonsmoker_20_35"

    itoa_df = itoa_metrics.sample_level_itoa_metrics(P, q_use, regions, ref_q1=q1_use, ref_q3=q3_use, ref_sd=sd_use)
    itoa_df.index = meta.index
    itoa_df.columns = [f"itoa_{c}" for c in itoa_df.columns]
    extra_blocks = [itoa_df]

    # 5. Alternative reference sensitivities (blood cohorts only)
    if spec["tissue"] == "blood":
        sens_regs = {k: regions[k] for k in ("All", "Clock_Union", "NonClock_All", "PRC2_Biv_E003") if k in regions}
        sref_dict: dict[str, np.ndarray] = {}
        for sref_name in ("ref_GSE40279_19_39", "ref_GSE149318_EPIC_lean_22_35", "ref_GSE87571_nonsmoker_18_30", "ref_GSE87571_nonsmoker_25_40"):
            if sref_name not in refs:
                continue
            sr = refs[sref_name]
            q_s_full = sr["q_mean"][ref_idx_map].astype(np.float64)
            ok_s = np.isfinite(q_s_full)
            if ok_s.all():
                s_df = itoa_metrics.sample_level_itoa_metrics(P, q_s_full, sens_regs)
            else:
                # Restrict strictly to probes genuinely measured in the sensitivity reference (zero 0.5-imputation bias!)
                old_to_new = np.full(len(ok_s), -1, dtype=np.int64)
                old_to_new[ok_s] = np.arange(int(ok_s.sum()), dtype=np.int64)
                s_regs_ok = {}
                for rk, ridx in sens_regs.items():
                    mapped = old_to_new[ridx]
                    mapped = mapped[mapped >= 0]
                    if mapped.size >= 20:
                        s_regs_ok[rk] = mapped
                s_df = itoa_metrics.sample_level_itoa_metrics(P[:, ok_s], q_s_full[ok_s], s_regs_ok)
            short = sref_name.replace("ref_", "")
            for col in ("D__All", "KL_rev__All", "JSD__All", "D__PRC2_Biv_E003", "D__NonClock_All"):
                if col in s_df.columns:
                    sref_dict[f"sref_{short}_{col}"] = s_df[col].to_numpy(dtype=np.float64)

        # CpG-level cell-composition residualized ITOA sensitivity
        cell_X = meta[cell_cols_5].to_numpy(dtype=np.float64)
        if np.isfinite(cell_X).all() and len(meta) >= 12:
            P_cellres = cell_residualize_matrix(P, cell_X)
            cr_df = itoa_metrics.sample_level_itoa_metrics(P_cellres, q_use, sens_regs)
            for col in ("D__All", "KL_rev__All", "JSD__All", "H__All", "D__PRC2_Biv_E003", "D__NonClock_All", "D__Clock_Union"):
                if col in cr_df.columns:
                    sref_dict[f"cellres_{col}"] = cr_df[col].to_numpy(dtype=np.float64)
        if sref_dict:
            extra_blocks.append(pd.DataFrame(sref_dict, index=meta.index))
    meta = pd.concat([meta] + extra_blocks, axis=1)

    # 6. Paired Cohort-Level Exact ITOA Decompositions (D = B + N, Bc, s^2, L_D, L_N, KL, I(M;S))
    decomp_frames = []
    if spec["paired"]:
        # Build list of (stratum_name, paired_participant_ids)
        strata = [("ALL_PAIRED", meta)]
        if cohort_id == "GSE74548":
            strata += [("ARM_Treatment", meta[meta["arm"] == "Treatment"]), ("ARM_Control", meta[meta["arm"] == "Control"])]
        elif cohort_id == "GSE149747":
            strata += [("ARM_Treatment", meta[meta["arm"] == "Treatment"]), ("ARM_Control", meta[meta["arm"] == "Control"])]
        elif cohort_id == "GSE199700":
            strata += [("STRATUM_NGG", meta[meta["arm"] == "NGG"]), ("STRATUM_PG", meta[meta["arm"] == "PG"])]
        elif cohort_id == "GSE176168":
            strata += [("STRATUM_Responder", meta[meta["arm"] == "Responder"]), ("STRATUM_NonResponder", meta[meta["arm"] == "NonResponder"])]
        elif cohort_id == "GSE191297":
            strata += [("STRATUM_Remission", meta[meta["arm"] == "Remission"]), ("STRATUM_NonRemission", meta[meta["arm"] == "NonRemission"])]

        gsm_to_row = {g: i for i, g in enumerate(meta.index)}
        decomp_regs = {k: regions[k] for k in ("All", "Clock_Union", "NonClock_All", "NonClock_Matched", "PRC2_Biv_E003", "Active_TSS_E062", "Enhancer_E062", "Het_Quies_E062", "Leukocyte_Lineage") if k in regions}

        for sname, sdf in strata:
            pre_df = sdf[sdf["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
            post_df = sdf[sdf["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
            common_pids = sorted(pre_df.index.intersection(post_df.index))
            if len(common_pids) < 4:
                continue
            pre_id_to_gsm = dict(zip(sdf.loc[sdf["timepoint"] == "PRE", "participant_id"], sdf.index[sdf["timepoint"] == "PRE"]))
            post_id_to_gsm = dict(zip(sdf.loc[sdf["timepoint"] == "POST", "participant_id"], sdf.index[sdf["timepoint"] == "POST"]))
            i_pre = np.array([gsm_to_row[pre_id_to_gsm[pid]] for pid in common_pids], dtype=np.int64)
            i_post = np.array([gsm_to_row[post_id_to_gsm[pid]] for pid in common_pids], dtype=np.int64)

            # On ALL_PAIRED, compute individual within-participant movement & directional alignment toward reference!
            # Exact algebraic identity: D_post - D_pre = mean((p_post - p_pre)^2) - 2*mean((p_post - p_pre)*(q - p_pre))
            if sname == "ALL_PAIRED":
                for rname in ("All", "Clock_Union", "NonClock_All", "PRC2_Biv_E003"):
                    if rname not in regions:
                        continue
                    idx = regions[rname]
                    dp = P[i_post][:, idx] - P[i_pre][:, idx]
                    to_ref = q_use[idx][None, :] - P[i_pre][:, idx]
                    move_sq = np.mean(dp ** 2, axis=1)
                    proj_ref = np.mean(dp * to_ref, axis=1)
                    denom = np.sqrt(np.mean(dp ** 2, axis=1) * np.mean(to_ref ** 2, axis=1))
                    cos_ref = np.where(denom > 1e-15, proj_ref / denom, np.nan)
                    post_gsms = [post_id_to_gsm[pid] for pid in common_pids]
                    meta.loc[post_gsms, f"itoa_move_sq__{rname}"] = move_sq
                    meta.loc[post_gsms, f"itoa_proj_to_ref__{rname}"] = proj_ref
                    meta.loc[post_gsms, f"itoa_cos_to_ref__{rname}"] = cos_ref

            df_dec, res_chk = itoa_metrics.paired_cohort_decomposition_bootstrap(
                P[i_pre], P[i_post], P_ref_use, decomp_regs, n_boot=500, seed=20261221
            )
            df_dec.insert(0, "cohort", cohort_id)
            df_dec.insert(1, "stratum", sname)
            df_dec["reference"] = ref_label
            df_dec["max_quad_residual"] = res_chk["max_quad_residual"]
            df_dec["max_kl_residual"] = res_chk["max_kl_residual"]
            decomp_frames.append(df_dec)

            # Print headline All-CpG paired summary
            d_all = df_dec[df_dec["region"] == "All"].set_index("metric")
            print(
                f"  [{sname:20s}] n={len(common_pids):3d} | D: {d_all.loc['D_pre','estimate']*1e4:.2f}->{d_all.loc['D_post','estimate']*1e4:.2f} "
                f"(L_D={d_all.loc['L_D_db','estimate']:+.3f} dB [{d_all.loc['L_D_db','ci_low']:+.3f},{d_all.loc['L_D_db','ci_high']:+.3f}]) | "
                f"dBc={d_all.loc['delta_Bc','estimate']*1e4:+.3f} | ds2={d_all.loc['delta_s2','estimate']*1e4:+.3f} | "
                f"res={res_chk['max_quad_residual']:.1e}",
                flush=True,
            )

    if decomp_frames:
        pd.concat(decomp_frames, ignore_index=True).to_csv(out_dec, index=False)

    # 7. Genomic-block (1 Mb) bootstrap uncertainty on regional departure & non-clock share
    block_codes, unique_blocks = pd.factorize(univ_sub["block_1mb"])
    n_blocks = len(unique_blocks)
    d_per_cpg = np.mean((P - q_use[None, :]) ** 2, axis=0)  # (J_final,) cohort mean squared departure per CpG
    is_clk = univ_sub["is_clock_union"].to_numpy(dtype=bool)
    is_mnc = np.zeros(len(final_probes), dtype=bool)
    if "NonClock_Matched" in regions:
        is_mnc[regions["NonClock_Matched"]] = True
    is_prc2 = univ_sub["is_prc2_biv_e003"].to_numpy(dtype=bool)
    is_atss = univ_sub["comp_e062"].eq("Active_TSS").to_numpy(dtype=bool)

    # Pre-aggregate per 1 Mb block for ultra-fast exact block bootstrap (B=1000)
    b_sum_all = np.bincount(block_codes, weights=d_per_cpg, minlength=n_blocks)
    b_cnt_all = np.bincount(block_codes, minlength=n_blocks).astype(np.float64)
    b_sum_nc = np.bincount(block_codes, weights=d_per_cpg * (~is_clk), minlength=n_blocks)
    b_sum_clk = np.bincount(block_codes, weights=d_per_cpg * is_clk, minlength=n_blocks)
    b_cnt_clk = np.bincount(block_codes, weights=is_clk.astype(np.float64), minlength=n_blocks)
    b_sum_mnc = np.bincount(block_codes, weights=d_per_cpg * is_mnc, minlength=n_blocks)
    b_cnt_mnc = np.bincount(block_codes, weights=is_mnc.astype(np.float64), minlength=n_blocks)
    b_sum_prc2 = np.bincount(block_codes, weights=d_per_cpg * is_prc2, minlength=n_blocks)
    b_cnt_prc2 = np.bincount(block_codes, weights=is_prc2.astype(np.float64), minlength=n_blocks)
    b_sum_atss = np.bincount(block_codes, weights=d_per_cpg * is_atss, minlength=n_blocks)
    b_cnt_atss = np.bincount(block_codes, weights=is_atss.astype(np.float64), minlength=n_blocks)

    rng_blk = np.random.default_rng(20261221)
    B_blk = 1000
    b_idx = rng_blk.integers(0, n_blocks, size=(B_blk, n_blocks))
    def _blk_ci(est: float, boot_vals: np.ndarray) -> dict:
        fin = boot_vals[np.isfinite(boot_vals)]
        return {
            "estimate": float(est),
            "se": float(np.std(fin, ddof=1)) if fin.size > 1 else np.nan,
            "ci_low": float(np.percentile(fin, 2.5)) if fin.size > 1 else np.nan,
            "ci_high": float(np.percentile(fin, 97.5)) if fin.size > 1 else np.nan,
        }
    boot_D_all = b_sum_all[b_idx].sum(1) / b_cnt_all[b_idx].sum(1)
    boot_nc_share = b_sum_nc[b_idx].sum(1) / b_sum_all[b_idx].sum(1)
    boot_clk_vs_mnc = (b_sum_clk[b_idx].sum(1) / np.maximum(b_cnt_clk[b_idx].sum(1), 1.0)) - (b_sum_mnc[b_idx].sum(1) / np.maximum(b_cnt_mnc[b_idx].sum(1), 1.0))
    boot_prc2_vs_atss = (b_sum_prc2[b_idx].sum(1) / np.maximum(b_cnt_prc2[b_idx].sum(1), 1.0)) - (b_sum_atss[b_idx].sum(1) / np.maximum(b_cnt_atss[b_idx].sum(1), 1.0))
    block_boot = {
        "cohort": cohort_id,
        "n_1mb_blocks": int(n_blocks),
        "n_boot": B_blk,
        "D_all": _blk_ci(float(b_sum_all.sum() / b_cnt_all.sum()), boot_D_all),
        "nonclock_total_departure_share": _blk_ci(float(b_sum_nc.sum() / b_sum_all.sum()), boot_nc_share),
        "clock_minus_matched_nonclock_D": _blk_ci(
            float(b_sum_clk.sum() / max(b_cnt_clk.sum(), 1.0) - b_sum_mnc.sum() / max(b_cnt_mnc.sum(), 1.0)),
            boot_clk_vs_mnc,
        ),
        "prc2_minus_active_tss_D": _blk_ci(
            float(b_sum_prc2.sum() / max(b_cnt_prc2.sum(), 1.0) - b_sum_atss.sum() / max(b_cnt_atss.sum(), 1.0)),
            boot_prc2_vs_atss,
        ),
    }
    (COHORT_CACHE / f"{cohort_id}_block_boot.json").write_text(json.dumps(block_boot, indent=2))

    # Save sample-level table
    meta_out = meta.reset_index()
    meta_out.to_parquet(out_pq, index=False)

    # QC & summary JSON
    qc = {
        "cohort": cohort_id,
        "spec": spec,
        "reference_primary": ref_label,
        "n_raw_samples": int(n_raw_samples),
        "n_qc_samples": int(len(meta)),
        "n_excluded_samples": int(len(excluded_samples)),
        "excluded_samples": excluded_samples,
        "n_unique_participants": int(meta["participant_id"].nunique()),
        "n_final_cpgs": int(len(final_probes)),
        "n_clock_union_cpgs": int(len(regions.get("Clock_Union", []))),
        "n_nonclock_cpgs": int(len(regions.get("NonClock_All", []))),
        "n_corrupt_masked_cells": int(n_corrupt_masked),
        "n_overshoot_clipped": int(n_overshoot),
        "n_sporadic_imputed_cells": int(n_sporadic_imputed),
        "clock_coverage": clk_cov,
        "deconv_info": deconv_info,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_qc.write_text(json.dumps(qc, indent=2))
    print(f"  DONE {cohort_id} in {qc['elapsed_sec']}s (n={qc['n_qc_samples']}, J={qc['n_final_cpgs']:,})", flush=True)
    return qc


def main() -> None:
    univ = pd.read_parquet(REF_CACHE / "cpg_universe_450k_epic.parquet")
    matched_idx = np.load(REF_CACHE / "matched_nonclock_idx.npy")

    # Load cached references into memory
    refs: dict[str, dict] = {}
    for rname in ("ref_GSE87571_nonsmoker_20_35", "ref_GSE40279_19_39", "ref_GSE149318_EPIC_lean_22_35",
                  "ref_GSE87571_nonsmoker_18_30", "ref_GSE87571_nonsmoker_25_40"):
        p = REF_CACHE / f"{rname}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=True)
            refs[rname] = {k: z[k] for k in z.files}
    prim_probes = refs["ref_GSE87571_nonsmoker_20_35"]["probes"]
    matched_nonclock_probes = set(prim_probes[matched_idx].tolist())

    # Union of all probes needed for streaming (universe + all clocks + DunedinPACE gold + deconvolution panels)
    wanted = set(prim_probes.tolist())
    for s in clocks.clock_cpg_sets(BIOLEARN).values():
        wanted |= s
    wanted |= set(pd.read_csv(BIOLEARN / "DunedinPACE_Gold_Means.csv", index_col=0).index)
    wanted |= set(pd.read_csv(BIOLEARN / "450K_reinius_12_reference.csv", index_col=0).index)
    wanted |= set(pd.read_csv(BIOLEARN / "EPIC_salas_18_reference.csv", index_col=0).index)
    wanted |= set(pd.read_csv(BIOLEARN / "twelve_cell_deconv.csv", index_col=0).index)
    print(f"Loaded {len(refs)} references; streaming probe set size = {len(wanted):,}", flush=True)

    cohorts = [
        "GSE74548",
        "GSE199700",
        "GSE270856",
        "GSE176168",
        "GSE191297",
        "GSE217633",
        "GSE328810",
        "GSE328810_cellcorr",
        "GSE336176",
        "GSE149747",
        "GSE240184",
        "GSE210245",
    ]
    all_qc = {}
    for cid in cohorts:
        all_qc[cid] = process_one_cohort(cid, univ, refs, matched_nonclock_probes, wanted)

    (ROOT / "results" / "clinical_validation" / "tables" / "stage5_cohort_qc_summary.json").write_text(
        json.dumps(all_qc, indent=2)
    )
    print("\nALL 11 COHORTS PROCESSED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
