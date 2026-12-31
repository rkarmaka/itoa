#!/usr/bin/env python3
"""Targeted MESA & Bivalent Entropy Supplement (fixes EPIC 450K overlap, Type I R/G channels,
adds exact f03_panels.py BIV_ESC = {10_TssBiv, 11_BivFlnk} in E003, within-chemistry matched
controls, continuous-age dispersion/entropy regressions, and MESA QC/metadata audit).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ITOA_DATA_ROOT", str(REPO.parent / "itoa" / "data")))
OUT_DIR = REPO / "final_validation/validated_results/mesa_and_bivalent_robustness"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "final_validation"))

import val_01_mesa_and_bivalent_robustness as v1  # noqa: E402
from itoa.statistics.category_aging import bh, holm  # noqa: E402

os.environ["ITOA_REPO_ROOT"] = str(REPO)
os.environ["ITOA_DATA_ROOT"] = str(DATA_ROOT)


def match_1to1_within_type(
    mask_t: np.ndarray,
    pool_mask: np.ndarray,
    q: np.ndarray,
    log_sd: np.ndarray,
    ptype: np.ndarray,
    cal_q: float = 0.02,
    cal_sd: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact chemistry-matched 1:1 nearest-neighbor matching on (q, log_sd) without replacement."""
    from scipy.spatial import cKDTree

    t_idx = np.flatnonzero(mask_t)
    c_idx = np.flatnonzero(pool_mask & ~mask_t)
    matched_t, matched_c = [], []
    for pt in ("I", "II"):
        ti = t_idx[ptype[t_idx] == pt]
        ci = c_idx[ptype[c_idx] == pt]
        if len(ti) == 0 or len(ci) == 0:
            continue
        Xt = np.column_stack([q[ti] / cal_q, log_sd[ti] / cal_sd])
        Xc = np.column_stack([q[ci] / cal_q, log_sd[ci] / cal_sd])
        tree = cKDTree(Xc)
        dists, nbrs = tree.query(Xt, k=min(12, len(ci)), distance_upper_bound=np.sqrt(2.0))
        used = np.zeros(len(ci), dtype=bool)
        order = np.argsort(dists[:, 0])
        for o in order:
            for k in range(dists.shape[1]):
                if not np.isfinite(dists[o, k]):
                    break
                cand = int(nbrs[o, k])
                if cand < len(ci) and not used[cand]:
                    used[cand] = True
                    matched_t.append(int(ti[o]))
                    matched_c.append(int(ci[cand]))
                    break
    return np.asarray(matched_t, dtype=np.int64), np.asarray(matched_c, dtype=np.int64)


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mesa_dir = DATA_ROOT / "mesa/derived/beta_v1"
    beta_mmap = np.load(mesa_dir / "beta.npy", mmap_mode="r")
    probes = np.load(mesa_dir / "probe_ids.npy", allow_pickle=True).astype(str)
    samples = np.load(mesa_dir / "samples.npy", allow_pickle=True).astype(str)
    det_fail = np.load(mesa_dir / "det_fail.npy")

    meta_raw = v1.parse_mesa_series_matrix(DATA_ROOT / "mesa/GSE56046_series_matrix.txt.gz")
    meta = meta_raw.set_index("sample_id").loc[samples].reset_index()
    keep_donor = (meta["age"] >= 45).to_numpy()
    meta = meta[keep_donor].reset_index(drop=True)
    donor_cols = np.flatnonzero(keep_donor)

    # Zhou masks + FULL EPIC manifest (865k)
    z450 = pd.read_csv(DATA_ROOT / "annotations/infinium/HM450.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    bad450 = set(z450.loc[z450["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])
    epic_man = pd.read_csv(DATA_ROOT / "prc2_identity/zhou/EPIC.hg38.manifest.tsv.gz", sep="\t", usecols=["Probe_ID"], dtype=str)
    epic_all = set(epic_man["Probe_ID"])
    zepic = pd.read_csv(DATA_ROOT / "annotations/infinium/EPIC.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    epic_bad = set(zepic.loc[zepic["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])
    epic_clean = epic_all - epic_bad

    man = pd.read_csv(
        DATA_ROOT / "prc2_identity/zhou/HM450.hg38.manifest.tsv.gz",
        sep="\t",
        usecols=["Probe_ID", "CpG_chrm", "channel", "type"],
        dtype=str,
    ).drop_duplicates("Probe_ID").set_index("Probe_ID").reindex(probes)

    remc = pd.read_csv(
        DATA_ROOT / "prc2_identity/zhou/HM450.hg19.REMC.chromHMM.tsv.gz",
        sep="\t",
        usecols=["probeID", "E029", "E003", "E008"],
        dtype=str,
    ).drop_duplicates("probeID").set_index("probeID").reindex(probes)

    autosomes = {f"chr{i}" for i in range(1, 23)}
    is_cg = np.char.startswith(probes, "cg")
    is_auto = man["CpG_chrm"].isin(autosomes).to_numpy()
    no_zhou = np.array([p not in bad450 for p in probes], dtype=bool)
    det_ok = det_fail == 0
    mask_444 = is_cg & is_auto & no_zhou & det_ok

    probe_to_row = {p: i for i, p in enumerate(probes)}
    ahrr_beta = np.asarray(beta_mmap[probe_to_row["cg05575921"], donor_cols], dtype=np.float64)
    smoke_rows = [probe_to_row[p] for p in v1.SMOKING_CPGS if p in probe_to_row]
    smoke_mat = np.asarray(beta_mmap[smoke_rows, :][:, donor_cols], dtype=np.float64)
    smoke_z = np.mean(-(smoke_mat - smoke_mat.mean(axis=1, keepdims=True)) / np.maximum(smoke_mat.std(axis=1, keepdims=True), 1e-6), axis=0)
    meta["ahrr_beta"] = ahrr_beta
    meta["smoke_score"] = smoke_z

    idx_444 = np.flatnonzero(mask_444)
    Y444 = np.asarray(beta_mmap[idx_444, :][:, donor_cols], dtype=np.float32).T  # (1200, 430490)
    probes444 = probes[idx_444]
    type444 = man["type"].to_numpy()[idx_444]
    chan444 = man["channel"].fillna("").to_numpy()[idx_444]
    e029 = remc["E029"].fillna("NA").to_numpy()[idx_444]
    e003 = remc["E003"].fillna("NA").to_numpy()[idx_444]
    e008 = remc["E008"].fillna("NA").to_numpy()[idx_444]

    in_epic_444 = np.array([p in epic_clean for p in probes444], dtype=bool)
    print(f"Corrected masks: 444k={len(probes444):,}, 450k_EPIC_clean={in_epic_444.sum():,}, TypeI_R={((type444=='I')&(chan444=='R')).sum():,}, TypeI_G={((type444=='I')&(chan444=='G')).sum():,}, TypeII={(type444=='II').sum():,}", flush=True)

    ages = meta["age"].to_numpy(float)
    raw_bands = np.where(ages <= 54, "45-54", np.where(ages <= 64, "55-64", np.where(ages <= 74, "65-74", "75+")))
    meta["age_band"] = raw_bands
    rng = np.random.default_rng(20261208)
    g_primary = raw_bands.copy()
    elig = np.flatnonzero(ages <= 54)
    g_primary[rng.choice(elig, size=197, replace=False)] = "REF"

    # 1. Fixed robustness rows (true 450K∩EPIC, Type I Red, Type I Grn, Type I All)
    fix_rows = []
    for sp in ("R0", "R3"):
        r = v1.evaluate_mesa_spec(Y444[:, in_epic_444].astype(np.float64), g_primary, meta, sp)
        r["axis"] = "probe_mask_450k_epic_clean_true"
        fix_rows.append(r)
    for cname, cmask in [
        ("Type_I_All", type444 == "I"),
        ("Type_I_Red", (type444 == "I") & (chan444 == "R")),
        ("Type_I_Grn", (type444 == "I") & (chan444 == "G")),
        ("Type_II", type444 == "II"),
    ]:
        r = v1.evaluate_mesa_spec(Y444[:, cmask].astype(np.float64), g_primary, meta, "R3")
        r["axis"] = f"probe_chemistry_{cname}_R3"
        fix_rows.append(r)

    # Merge into mesa_robustness_battery.csv (replacing the broken 450k_epic & empty Type I rows)
    orig_rob = pd.read_csv(OUT_DIR / "mesa_robustness_battery.csv")
    orig_rob = orig_rob[~orig_rob["axis"].isin(["probe_mask_450k_epic_shared", "probe_chemistry_Type_I_Red_R3", "probe_chemistry_Type_I_Grn_R3", "probe_chemistry_Type_II_R3"])]
    comb_rob = pd.concat([orig_rob, pd.DataFrame(fix_rows)], ignore_index=True)
    comb_rob.to_csv(OUT_DIR / "mesa_robustness_battery.csv", index=False)

    # 2. Continuous-age models on MESA eval donors (n=1,003) & technical heterogeneity checks
    eval_mask = g_primary != "REF"
    q_ref = Y444[g_primary == "REF"].mean(axis=0, dtype=np.float64)
    sd_ref = Y444[g_primary == "REF"].std(axis=0, ddof=1, dtype=np.float64)
    log_sd = np.log(np.maximum(sd_ref, 1e-6))

    D_i = np.mean((Y444.astype(np.float64) - q_ref[None, :]) ** 2, axis=1)
    H_i = np.mean(v1.binary_entropy(Y444.astype(np.float64)), axis=1)
    meta_ev = meta[eval_mask].reset_index(drop=True)
    designs = v1.make_r_designs(meta_ev, smoke_col=meta_ev["smoke_score"].to_numpy(float))

    cont_rows = []
    for metric_name, y_vec in [("D_i_1e4", D_i[eval_mask] * 1e4), ("log10_D_i_dB", 10.0 * np.log10(D_i[eval_mask])), ("H_i_1e3", H_i[eval_mask] * 1e3)]:
        for dname, X in designs.items():
            res = v1.donor_ols_boot(y_vec, X, meta_ev["age_band"].to_numpy(), n_boot=500, seed=20261229)
            cont_rows.append({"metric": metric_name, "design": dname, **res})
    pd.DataFrame(cont_rows).to_csv(OUT_DIR / "mesa_continuous_age_models.csv", index=False)

    # 3. Exact f03_panels.py BIV_ESC = {10_TssBiv, 11_BivFlnk} in E003 + decomposition + within-type matched excess
    BIV_F03 = {"10_TssBiv", "11_BivFlnk"}
    PCG_15 = {"10_TssBiv", "11_BivFlnk", "12_EnhBiv", "13_ReprPC", "14_ReprPCWk"}

    biv_esc_f03 = np.isin(e003, list(BIV_F03))
    biv_own_f03 = np.isin(e029, list(BIV_F03))
    biv_e008_f03 = np.isin(e008, list(BIV_F03))
    biv_pers = biv_esc_f03 & biv_own_f03
    biv_res_act = biv_esc_f03 & np.isin(e029, ["1_TssA", "2_TssAFlnk"])
    biv_res_rep = biv_esc_f03 & np.isin(e029, ["13_ReprPC", "14_ReprPCWk", "15_Quies"])
    non_pcg_pool = ~(np.isin(e029, list(PCG_15)) | np.isin(e003, list(PCG_15)))

    mt_all, mc_all = match_1to1_within_type(biv_esc_f03, non_pcg_pool, q_ref, log_sd, type444)
    mt_t1, mc_t1 = match_1to1_within_type(biv_esc_f03 & (type444 == "I"), non_pcg_pool & (type444 == "I"), q_ref, log_sd, type444)
    mt_t2, mc_t2 = match_1to1_within_type(biv_esc_f03 & (type444 == "II"), non_pcg_pool & (type444 == "II"), q_ref, log_sd, type444)

    print(f"Exact f03 BIV_ESC (E003 10_TssBiv|11_BivFlnk): n={biv_esc_f03.sum():,} (TypeI={(biv_esc_f03&(type444=='I')).sum():,}, TypeII={(biv_esc_f03&(type444=='II')).sum():,})", flush=True)
    print(f"Matched controls: ALL={len(mt_all):,}, TypeI={len(mt_t1):,}, TypeII={len(mt_t2):,}", flush=True)

    # Precompute H_mat for all eval donors once
    H_eval = v1.binary_entropy(Y444[eval_mask].astype(np.float64))  # (1003, 430490)
    # Also compute mean methylation slope (to show WHY entropy moves: q~0.16 moving toward 0.5!)
    Y_eval = Y444[eval_mask].astype(np.float64)

    def cat_vec_H(idx_arr):
        return H_eval[:, idx_arr].mean(axis=1) * 1e3

    def cat_vec_M(idx_arr):
        return Y_eval[:, idx_arr].mean(axis=1) * 1e3

    # Build exact f03 category list for BH/Holm across all primary functional categories
    biv_specs = [
        ("BIV_ESC_f03_exact_E003", np.flatnonzero(biv_esc_f03), None, True),
        ("BIV_ESC_f03_450k_EPIC", np.flatnonzero(biv_esc_f03 & in_epic_444), None, False),
        ("BIV_ESC_f03_TypeI", np.flatnonzero(biv_esc_f03 & (type444 == "I")), None, False),
        ("BIV_ESC_f03_TypeII", np.flatnonzero(biv_esc_f03 & (type444 == "II")), None, False),
        ("BIV_ESC_f03_minus_ctrl_ALL", mt_all, mc_all, False),
        ("BIV_ESC_f03_minus_ctrl_TypeI", mt_t1, mc_t1, False),
        ("BIV_ESC_f03_minus_ctrl_TypeII", mt_t2, mc_t2, False),
        ("BIV_ESC_f03_persistent", np.flatnonzero(biv_pers), None, False),
        ("BIV_ESC_f03_resolved_active", np.flatnonzero(biv_res_act), None, False),
        ("BIV_ESC_f03_resolved_repressed", np.flatnonzero(biv_res_rep), None, False),
        ("BIV_own_f03_exact_E029", np.flatnonzero(biv_own_f03), None, True),
        ("ALT_BIV_ESC_E008_f03", np.flatnonzero(biv_e008_f03), None, False),
    ]

    biv_rows = []
    for cname, t_arr, c_arr, _ in biv_specs:
        y_H = cat_vec_H(t_arr) if c_arr is None else (cat_vec_H(t_arr) - cat_vec_H(c_arr))
        y_M = cat_vec_M(t_arr) if c_arr is None else (cat_vec_M(t_arr) - cat_vec_M(c_arr))
        for dname, X in designs.items():
            rH = v1.donor_ols_boot(y_H, X, meta_ev["age_band"].to_numpy(), n_boot=500, seed=20261229)
            rM = v1.donor_ols_boot(y_M, X, meta_ev["age_band"].to_numpy(), n_boot=200, seed=20261229)
            biv_rows.append({
                "category": cname,
                "n_cpg": int(len(t_arr)),
                "frac_type_I": float((type444[t_arr] == "I").mean()),
                "mean_q_ref": float(q_ref[t_arr].mean()),
                "design": dname,
                "H_slope_1e3_per_dec": rH["slope_per_dec"],
                "H_se_1e3": rH["se"],
                "H_basic_lo": rH["basic_lo"],
                "H_basic_hi": rH["basic_hi"],
                "H_p": rH["p_two_sided"],
                "beta_slope_1e3_per_dec": rM["slope_per_dec"],
                "beta_p": rM["p_two_sided"],
            })

    biv_exact_df = pd.DataFrame(biv_rows)
    biv_exact_df.to_csv(OUT_DIR / "mesa_bivalent_f03_exact_decomposition.csv", index=False)

    # 4. Save QC & metadata audit JSON
    qc_summary = {
        "n_donors_total_gse56046": int(len(samples)),
        "n_donors_age_ge45": int(len(meta)),
        "n_donors_excluded_age44": int((~keep_donor).sum()),
        "age_range_included": [int(meta["age"].min()), int(meta["age"].max())],
        "metadata_available_in_gse56046": ["age (recorded single age; no separate enrollment vs collection age)", "racegendersite (composite 19-level code)", "chip", "well (row/col)", "bcell", "tcell", "nkcell", "neutro", "plaque", "cac"],
        "metadata_unavailable_in_gse56046": ["individual smoking status (proxied via AHRR cg05575921 & 10-CpG Joehanes smoking panel)", "monocyte subtype proportions (CD14++CD16- classical vs intermediate vs non-classical)", "clonal hematopoiesis (CHIP) somatic variant calls", "separate enrollment vs blood-draw age", "longitudinal repeat measures"],
        "n_probes_444k_zhou_detqc": int(len(probes444)),
        "n_probes_450k_epic_clean": int(in_epic_444.sum()),
        "n_probes_typeI_red": int(((type444 == "I") & (chan444 == "R")).sum()),
        "n_probes_typeI_grn": int(((type444 == "I") & (chan444 == "G")).sum()),
        "n_probes_typeII": int((type444 == "II").sum()),
        "ahrr_age_pearson_r": float(stats.pearsonr(meta["age"], meta["ahrr_beta"])[0]),
        "ahrr_age_p": float(stats.pearsonr(meta["age"], meta["ahrr_beta"])[1]),
        "smoke10_age_pearson_r": float(stats.pearsonr(meta["age"], meta["smoke_score"])[0]),
        "smoke10_age_p": float(stats.pearsonr(meta["age"], meta["smoke_score"])[1]),
        "ahrr_Di_pearson_r": float(stats.pearsonr(meta.loc[eval_mask, "ahrr_beta"], D_i[eval_mask])[0]),
        "smoke10_Di_pearson_r": float(stats.pearsonr(meta.loc[eval_mask, "smoke_score"], D_i[eval_mask])[0]),
        "contam_sd_45_54_vs_65_74": {
            c: [float(meta.loc[g_primary == "45-54", c].std()), float(meta.loc[g_primary == "65-74", c].std())]
            for c in ("bcell", "tcell", "nkcell", "neutro")
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "mesa_qc_and_metadata_audit.json").write_text(json.dumps(qc_summary, indent=2))
    print(f"Completed val_01c supplement in {time.time() - t0:.1f}s", flush=True)
    # Print key exact f03 BIV_ESC results
    sub = biv_exact_df[biv_exact_df["design"].isin(["R0_age_only", "R3_contam", "R3_plus_AHRR_smoking"])]
    for _, r in sub.iterrows():
        print(f"  {r['category']:34s} [{r['design']:20s}] n={int(r['n_cpg']):6d} H={r['H_slope_1e3_per_dec']:+.3f} [{r['H_basic_lo']:+.3f},{r['H_basic_hi']:+.3f}] p={r['H_p']:.2e} | dBeta={r['beta_slope_1e3_per_dec']:+.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
