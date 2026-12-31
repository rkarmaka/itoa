#!/usr/bin/env python3
"""Stage 6: Execute the frozen DESIGN.md statistical analysis plan across all Tier 1
(longitudinal + observational) and Tier 2 clinical intervention cohorts.

Produces all machine-readable clinical validation tables, clock comparisons,
discordance audits, external cross-cohort transfer tests, sensitivity tables,
and results.json without modifying DESIGN.md criteria.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from itoa.clinical import modeling
from itoa.io.xlsx import read_sheet

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "clinical_validation" / "cache" / "cohorts"
DISC = ROOT / "data" / "clinical_validation" / "discovery"
OUT = ROOT / "results" / "clinical_validation"
TBL = OUT / "tables"
TBL.mkdir(parents=True, exist_ok=True)

SEED = 20261221
CELL5 = ["cell_CD4T", "cell_CD8T", "cell_NK", "cell_Bcell", "cell_Mono"]
CLOCK_CORE = ["clock_Horvath1", "clock_Hannum", "clock_Horvath2", "clock_PhenoAge", "clock_DunedinPACE", "clock_DunedinPoAm38"]
CLOCK_ALL = CLOCK_CORE + ["clock_GrimAgeV1", "clock_GrimAgeV2"]
ITOA_CORE = [
    "itoa_D__All", "itoa_KL_rev__All", "itoa_JSD__All", "itoa_H__All",
    "itoa_D__NonClock_All", "itoa_D__PRC2_Biv_E003", "itoa_D__Active_TSS_E062",
    "itoa_D__Enhancer_E062", "itoa_D__Het_Quies_E062",
]
COMPETING_NONCLOCK = ["itoa_EML__All", "itoa_EIS__All", "itoa_H__All", "itoa_JSD__All"]


def load_cohort_df(cid: str) -> pd.DataFrame:
    return pd.read_parquet(CACHE / f"{cid}_samples.parquet")


def valid_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Keep columns present with >= 85% finite values and non-zero variance."""
    out = []
    for c in cols:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        fin = v[np.isfinite(v)]
        if fin.size >= max(8, int(0.85 * len(df))) and float(np.std(fin)) > 1e-12:
            out.append(c)
    return out


# --------------------------------------------------------------------------- 1. Benchmark Reproduction
def run_benchmark_reproduction(dfs: dict[str, pd.DataFrame]) -> dict:
    """Compare reproduced clock Cohen's d_z against TranslAGE MOESM4 + Fitzgerald Horvath1 + GSE336176 cells."""
    print("\n=== 1. BENCHMARK REPRODUCTION (TRANSLAGE, FITZGERALD, GSE336176 DECONV) ===", flush=True)
    rows = read_sheet(DISC / "translage_MOESM4_supp_table1_catalog.xlsx", "Effect Sizes")
    hdr = rows[0]
    tl_map = {}
    for r in rows[1:]:
        if len(r) > 2 and r[2].strip() == "Public":
            tl_map[r[1].strip()] = {hdr[i]: r[i] for i in range(min(len(hdr), len(r)))}

    mapping = [
        ("GSE74548", "GSE74548", "Treatment"),  # TranslAGE evaluates active supplementation arm
        ("GSE199700", "GSE199700", None),
        ("GSE176168", "GSE176168", None),
        ("GSE191297", "GSE191297 (6 weeks)", None),
        ("GSE217633", "GSE217633", "HIV_ART"),
        ("GSE240184", "GSE240184", None),
        ("GSE210245", "GSE210245", None),
    ]
    clk_names = ["Horvath1", "Horvath2", "Hannum", "PhenoAge", "DunedinPACE"]
    rep_rows = []
    for cid, tl_key, arm_filter in mapping:
        if cid not in dfs or tl_key not in tl_map:
            continue
        df = dfs[cid]
        if arm_filter is not None:
            df = df[df["arm"] == arm_filter]
        pre = df[df["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
        post = df[df["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
        pids = sorted(pre.index.intersection(post.index))
        for cname in clk_names:
            col = f"clock_{cname}"
            if col not in pre.columns:
                continue
            st = modeling.paired_delta_stats(pre.loc[pids, col].to_numpy(), post.loc[pids, col].to_numpy(), n_boot=200, seed=SEED)
            # Also compute elapsed-time-adjusted EAA delta for multi-year trials (GSE74548 2y, GSE217633 96w) matching TranslAGE
            if cname != "DunedinPACE" and pre.loc[pids, "age"].notna().all() and post.loc[pids, "age"].notna().all():
                dt_age = post.loc[pids, "age"].to_numpy(dtype=np.float64) - pre.loc[pids, "age"].to_numpy(dtype=np.float64)
                if cid == "GSE217633" and float(np.nanmax(np.abs(dt_age))) < 0.01:
                    dt_age = np.full(len(pids), 96.0 / 52.1429, dtype=np.float64)
                st_eaa = modeling.paired_delta_stats(
                    pre.loc[pids, col].to_numpy(dtype=np.float64),
                    post.loc[pids, col].to_numpy(dtype=np.float64) - dt_age,
                    n_boot=200, seed=SEED,
                )
                dz_eaa = st_eaa["cohen_dz"]
            else:
                dz_eaa = st["cohen_dz"]
            tl_raw = tl_map[tl_key].get(cname, "")
            try:
                tl_val = float(tl_raw)
            except Exception:
                tl_val = float("nan")
            rep_rows.append({
                "cohort": cid, "translage_key": tl_key, "clock": cname, "n_pairs": st["n"],
                "itoa_reproduced_dz": st["cohen_dz"], "itoa_reproduced_eaa_dz": dz_eaa,
                "translage_published_es": tl_val,
                "mean_delta": st["mean_delta"], "p_value": st["p_value"],
            })

    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(TBL / "clock_benchmark_reproduction.csv", index=False)
    ok = rep_df[["itoa_reproduced_dz", "itoa_reproduced_eaa_dz", "translage_published_es"]].dropna()
    r_tl = float(np.corrcoef(ok["itoa_reproduced_dz"], ok["translage_published_es"])[0, 1]) if len(ok) >= 3 else float("nan")
    r_tl_eaa = float(np.corrcoef(ok["itoa_reproduced_eaa_dz"], ok["translage_published_es"])[0, 1]) if len(ok) >= 3 else float("nan")
    print(f"  TranslAGE benchmark correlation across {len(ok)} cohort x clock pairs: raw r = {r_tl:+.3f}, elapsed-time EAA r = {r_tl_eaa:+.3f}", flush=True)

    # Fitzgerald GSE149747 Horvath1 ANCOVA reproduction
    f_df = dfs["GSE149747"]
    f_pre = f_df[f_df["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
    f_post = f_df[f_df["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
    fpids = sorted(f_pre.index.intersection(f_post.index))
    f_pair = pd.DataFrame({
        "arm_bin": f_post.loc[fpids, "arm_bin"].to_numpy(),
        "age": f_pre.loc[fpids, "age"].to_numpy(),
        "Horvath1_pre": f_pre.loc[fpids, "clock_Horvath1"].to_numpy(),
        "Horvath1_post": f_post.loc[fpids, "clock_Horvath1"].to_numpy(),
        "Horvath1_delta": f_post.loc[fpids, "clock_Horvath1"].to_numpy() - f_pre.loc[fpids, "clock_Horvath1"].to_numpy(),
    })
    fitz_anc = modeling.ancova_hc3(f_pair, "Horvath1_post", "arm_bin", ["Horvath1_pre", "age"])
    fitz_trt = modeling.paired_delta_stats(
        f_pair.loc[f_pair["arm_bin"] == 1, "Horvath1_pre"],
        f_pair.loc[f_pair["arm_bin"] == 1, "Horvath1_post"], n_boot=500, seed=SEED
    )
    fitz_ctrl = modeling.paired_delta_stats(
        f_pair.loc[f_pair["arm_bin"] == 0, "Horvath1_pre"],
        f_pair.loc[f_pair["arm_bin"] == 0, "Horvath1_post"], n_boot=500, seed=SEED
    )
    fitz_diff = fitz_trt["mean_delta"] - fitz_ctrl["mean_delta"]
    print(
        f"  Fitzgerald GSE149747 Horvath1 reproduction (n={len(fpids)}: Trt={fitz_trt['n']}, Ctrl={fitz_ctrl['n']}): "
        f"Trt delta={fitz_trt['mean_delta']:+.2f}y, Ctrl delta={fitz_ctrl['mean_delta']:+.2f}y, "
        f"Diff={fitz_diff:+.2f}y (published -3.23y); ANCOVA={fitz_anc['coef']:+.2f}y (p={fitz_anc['p_value']:.4f})",
        flush=True,
    )

    # GSE336176 external deconvolution benchmark against published 6-cell leukocyte proportions
    d336 = dfs["GSE336176"]
    cell_bench = {}
    for ct_low, ct_can in [("neu", "Neu"), ("cd4t", "CD4T"), ("cd8t", "CD8T"), ("nk", "NK"), ("bcell", "Bcell"), ("mono", "Mono")]:
        a = d336[f"pub_{ct_low}"].to_numpy(dtype=np.float64)
        b = d336[f"cell_{ct_can}"].to_numpy(dtype=np.float64)
        okm = np.isfinite(a) & np.isfinite(b)
        cell_bench[ct_can] = {
            "n": int(okm.sum()),
            "pearson_r": float(np.corrcoef(a[okm], b[okm])[0, 1]),
            "mae": float(np.mean(np.abs(a[okm] - b[okm]))),
            "rmse": float(np.sqrt(np.mean((a[okm] - b[okm]) ** 2))),
        }
    mean_r = float(np.mean([v["pearson_r"] for v in cell_bench.values()]))
    print(f"  GSE336176 external 6-cell deconvolution benchmark (n=169): mean r = {mean_r:.4f} | " +
          ", ".join(f"{k}:{v['pearson_r']:.3f}" for k, v in cell_bench.items()), flush=True)

    return {
        "translage_reproduction_r": r_tl,
        "translage_reproduction_eaa_r": r_tl_eaa,
        "n_translage_pairs": int(len(ok)),
        "fitzgerald_horvath1": {
            "n_pairs": len(fpids), "trt_delta": fitz_trt["mean_delta"], "ctrl_delta": fitz_ctrl["mean_delta"],
            "raw_did_years": float(fitz_diff), "ancova_years": fitz_anc["coef"], "ancova_p": fitz_anc["p_value"],
            "published_claim_years": -3.23,
        },
        "gse336176_deconv_validation": {"mean_r": mean_r, "per_cell": cell_bench},
    }


# --------------------------------------------------------------------------- 2. Intervention Responses & Discordance
def run_intervention_responses_and_discordance(dfs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute paired pre-post changes & RCT ANCOVA effects across all cohorts, plus discordance audit."""
    print("\n=== 2. INTERVENTION RESPONSES & CLOCK-CLINICAL DISCORDANCE ===", flush=True)
    resp_rows = []

    # Define paired evaluations: (cohort_id, stratum_label, subset_fn, clinical_cols_with_favorable_sign)
    # favorable_sign = +1 if increase is clinically favorable (e.g., 6MWT, VO2peak, HDL, folate), -1 if decrease is favorable (e.g., homocysteine, SBP, BMI, HIV RNA)
    paired_specs = [
        ("GSE74548", "Treatment_FolicB12", lambda d: d[d["arm"] == "Treatment"],
         [("clin_homocysteine", -1), ("clin_folate", +1), ("clin_b12", +1)]),
        ("GSE74548", "Control_Placebo", lambda d: d[d["arm"] == "Control"],
         [("clin_homocysteine", -1), ("clin_folate", +1), ("clin_b12", +1)]),
        ("GSE199700", "Exercise_All", lambda d: d,
         [("clin_6mwt", +1), ("clin_sas", +1), ("clin_efe", +1), ("clin_agility", -1),
          ("clin_sbp", -1), ("clin_dbp", -1), ("clin_bmi", -1), ("clin_wc", -1),
          ("clin_glucose", -1), ("clin_homa_ir", -1), ("clin_tg", -1), ("clin_chol", -1), ("clin_hdl", +1), ("clin_ldl", -1)]),
        ("GSE176168", "AntiTNF_RA_All", lambda d: d, []),
        ("GSE176168", "AntiTNF_RA_Responders", lambda d: d[d["arm"] == "Responder"], []),
        ("GSE176168", "AntiTNF_RA_NonResponders", lambda d: d[d["arm"] == "NonResponder"], []),
        ("GSE191297", "AntiTNF_IBD_All_6w", lambda d: d, []),
        ("GSE191297", "AntiTNF_IBD_Remission_6w", lambda d: d[d["arm"] == "Remission"], []),
        ("GSE191297", "AntiTNF_IBD_NonRemission_6w", lambda d: d[d["arm"] == "NonRemission"], []),
        ("GSE217633", "HIV_ART_96w", lambda d: d[d["arm"] == "HIV_ART"],
         [("clin_log10_hiv_rna", -1)]),
        ("GSE328810", "Exercise_Obesity_8w", lambda d: d,
         [("clin_vo2_peak", +1), ("clin_bmi", -1), ("clin_weight", -1), ("clin_wc", -1), ("clin_fm_pct", -1), ("clin_chol", -1), ("clin_tel", +1)]),
        ("GSE149747", "Fitzgerald_Treatment", lambda d: d[d["arm"] == "Treatment"], []),
        ("GSE149747", "Fitzgerald_Control", lambda d: d[d["arm"] == "Control"], []),
        ("GSE240184", "CR_IMF_WeightLoss_3m", lambda d: d, []),
        ("GSE210245", "CordPlasma_10w", lambda d: d, [("clin_weight", -1)]),
    ]

    biomarker_cols = (
        CLOCK_ALL
        + ["clock_DNAmTL", "clock_YingCausAge", "clock_YingDamAge", "clock_YingAdaptAge"]
        + ITOA_CORE
        + ["itoa_D__Clock_Union", "itoa_D__NonClock_Matched", "itoa_D__Leukocyte_Lineage", "itoa_EML__All", "itoa_EIS__All"]
        + ["cellres_D__All", "cellres_KL_rev__All", "cellres_D__PRC2_Biv_E003", "cellres_D__NonClock_All"]
        + ["cell_Neu", "cell_CD4T", "cell_CD8T", "cell_NK", "cell_Bcell", "cell_Mono"]
    )

    for cid, slabel, sfn, clin_list in paired_specs:
        df = sfn(dfs[cid])
        pre = df[df["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
        post = df[df["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
        pids = sorted(pre.index.intersection(post.index))
        if len(pids) < 4:
            continue
        all_vars = [(c, "clinical", sgn) for c, sgn in clin_list] + [
            (c, "clock" if c.startswith("clock_") else ("cell" if c.startswith("cell_") else ("itoa_cellres" if c.startswith("cellres_") else "itoa")), 0)
            for c in biomarker_cols if c in pre.columns
        ]
        for col, cat, fav_sgn in all_vars:
            a = pd.to_numeric(pre.loc[pids, col], errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(post.loc[pids, col], errors="coerce").to_numpy(dtype=np.float64)
            st = modeling.paired_delta_stats(a, b, n_boot=500, seed=SEED)
            if st["n"] < 4:
                continue
            resp_rows.append({
                "cohort": cid, "stratum": slabel, "analysis_type": "paired_pre_post",
                "category": cat, "variable": col, "favorable_sign": fav_sgn, **st,
            })

    # Randomized Controlled Trial ANCOVA contrasts (Treatment vs Control) for GSE74548 and GSE149747!
    for rct_cid, extra_covs, clin_list in [
        ("GSE74548", ["age_baseline", "is_female"], [("clin_homocysteine", -1), ("clin_folate", +1), ("clin_b12", +1)]),
        ("GSE149747", ["age"], []),
    ]:
        df = dfs[rct_cid].copy()
        pre = df[df["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
        post = df[df["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
        pids = sorted(pre.index.intersection(post.index))
        # Plate dummies for GSE74548
        base_df = pd.DataFrame(index=pids)
        base_df["arm_bin"] = post.loc[pids, "arm_bin"].to_numpy(dtype=np.float64)
        for cov in extra_covs:
            if cov in pre.columns:
                base_df[cov] = pre.loc[pids, cov].to_numpy(dtype=np.float64)
        cov_names = list(extra_covs)
        if rct_cid == "GSE74548" and "batch_plate" in pre.columns:
            for pl in sorted(pre["batch_plate"].unique())[1:]:
                cname = f"plate_{pl}"
                base_df[cname] = (pre.loc[pids, "batch_plate"] == pl).astype(float).to_numpy()
                cov_names.append(cname)
        has_cells = all(c in post.columns for c in CELL5)
        if has_cells:
            for c in CELL5:
                base_df[f"d_{c}"] = post.loc[pids, c].to_numpy(dtype=np.float64) - pre.loc[pids, c].to_numpy(dtype=np.float64)

        all_vars = [(c, "clinical", sgn) for c, sgn in clin_list] + [
            (c, "clock" if c.startswith("clock_") else ("cell" if c.startswith("cell_") else ("itoa_cellres" if c.startswith("cellres_") else "itoa")), 0)
            for c in biomarker_cols if c in pre.columns
        ]
        for adj_mode in (["unadjusted", "cell_adjusted"] if has_cells else ["unadjusted"]):
            for col, cat, fav_sgn in all_vars:
                if adj_mode == "cell_adjusted" and cat == "cell":
                    continue
                tmp = base_df.copy()
                tmp["y_pre"] = pd.to_numeric(pre.loc[pids, col], errors="coerce").to_numpy(dtype=np.float64)
                tmp["y_post"] = pd.to_numeric(post.loc[pids, col], errors="coerce").to_numpy(dtype=np.float64)
                covs_use = ["y_pre"] + cov_names + ([f"d_{c}" for c in CELL5] if adj_mode == "cell_adjusted" else [])
                anc = modeling.ancova_hc3(tmp, "y_post", "arm_bin", covs_use)
                if anc["n"] < 10:
                    continue
                resp_rows.append({
                    "cohort": rct_cid, "stratum": f"RCT_ANCOVA_{adj_mode}", "analysis_type": "rct_ancova",
                    "category": cat, "variable": col, "favorable_sign": fav_sgn,
                    "n": anc["n"], "mean_pre": float(np.nanmean(tmp["y_pre"])), "mean_post": float(np.nanmean(tmp["y_post"])),
                    "mean_delta": anc["coef"], "sd_delta": anc["se_hc3"], "cohen_dz": anc["std_effect"],
                    "ci_low": anc["ci_low"], "ci_high": anc["ci_high"],
                    "dz_ci_low": anc["ci_low"] / max(float(np.nanstd(tmp["y_post"], ddof=1)), 1e-12),
                    "dz_ci_high": anc["ci_high"] / max(float(np.nanstd(tmp["y_post"], ddof=1)), 1e-12),
                    "p_value": anc["p_value"],
                })

    resp_df = pd.DataFrame(resp_rows)
    # Add BH-FDR within each (cohort, stratum, category) family
    resp_df["q_value"] = np.nan
    for _, grp_idx in resp_df.groupby(["cohort", "stratum", "category"]).groups.items():
        resp_df.loc[grp_idx, "q_value"] = modeling.add_bh_fdr(resp_df.loc[grp_idx, "p_value"].to_numpy())
    resp_df.to_csv(TBL / "intervention_responses_all_cohorts.csv", index=False)

    # Clock-Clinical Discordance Classification Table (DESIGN.md Section 6.3)
    disc_specs = [
        ("GSE74548", "RCT_ANCOVA_unadjusted", "clin_homocysteine", -1, "B-PROOF 2y Folic+B12 RCT: Homocysteine"),
        ("GSE199700", "Exercise_All", "clin_6mwt", +1, "14w Exercise: 6-Min Walk Test"),
        ("GSE199700", "Exercise_All", "clin_sas", +1, "14w Exercise: Sit-and-Stand"),
        ("GSE199700", "Exercise_All", "clin_sbp", -1, "14w Exercise: Systolic BP"),
        ("GSE199700", "Exercise_All", "clin_wc", -1, "14w Exercise: Waist Circumference"),
        ("GSE199700", "Exercise_All", "clin_glucose", -1, "14w Exercise: Fasting Glucose"),
        ("GSE199700", "Exercise_All", "clin_tg", -1, "14w Exercise: Triglycerides"),
        ("GSE217633", "HIV_ART_96w", "clin_log10_hiv_rna", -1, "96w ART Trial: Log10 HIV RNA"),
        ("GSE328810", "Exercise_Obesity_8w", "clin_vo2_peak", +1, "8w Obesity Exercise: VO2peak"),
        ("GSE328810", "Exercise_Obesity_8w", "clin_bmi", -1, "8w Obesity Exercise: BMI"),
        ("GSE328810", "Exercise_Obesity_8w", "clin_fm_pct", -1, "8w Obesity Exercise: Fat Mass %"),
    ]
    disc_rows = []
    for cid, strat, clin_col, fav_sgn, label in disc_specs:
        sub = resp_df[(resp_df["cohort"] == cid) & (resp_df["stratum"] == strat)]
        crow = sub[sub["variable"] == clin_col]
        if crow.empty:
            continue
        cr = crow.iloc[0]
        # Orient clinical d so POSITIVE = clinically favorable
        clin_d = float(fav_sgn * cr["cohen_dz"])
        c_lo, c_hi = float(fav_sgn * cr["dz_ci_low"]), float(fav_sgn * cr["dz_ci_high"])
        if c_lo > c_hi:
            c_lo, c_hi = c_hi, c_lo
        clk_ds = {}
        for cname in ["Horvath1", "Hannum", "Horvath2", "PhenoAge", "GrimAgeV1", "GrimAgeV2", "DunedinPACE"]:
            kr = sub[sub["variable"] == f"clock_{cname}"]
            if not kr.empty:
                r0 = kr.iloc[0]
                clk_ds[cname] = (float(r0["cohen_dz"]), float(r0["dz_ci_low"]), float(r0["dz_ci_high"]))
        d_class = modeling.classify_discordance(clin_d, (c_lo, c_hi), clk_ds)
        # ITOA response on same stratum
        it_d = sub[sub["variable"] == "itoa_D__All"].iloc[0] if not sub[sub["variable"] == "itoa_D__All"].empty else None
        it_prc = sub[sub["variable"] == "itoa_D__PRC2_Biv_E003"].iloc[0] if not sub[sub["variable"] == "itoa_D__PRC2_Biv_E003"].empty else None
        it_cr = sub[sub["variable"] == "cellres_D__All"].iloc[0] if not sub[sub["variable"] == "cellres_D__All"].empty else None
        disc_rows.append({
            "label": label, "cohort": cid, "stratum": strat, "clinical_endpoint": clin_col, "n": int(cr["n"]),
            "clinical_favorable_d": clin_d, "clinical_d_ci_low": c_lo, "clinical_d_ci_high": c_hi, "clinical_p": float(cr["p_value"]),
            "Horvath1_d": clk_ds.get("Horvath1", (np.nan,))[0],
            "Hannum_d": clk_ds.get("Hannum", (np.nan,))[0],
            "PhenoAge_d": clk_ds.get("PhenoAge", (np.nan,))[0],
            "GrimAgeV2_d": clk_ds.get("GrimAgeV2", (np.nan,))[0],
            "DunedinPACE_d": clk_ds.get("DunedinPACE", (np.nan,))[0],
            "ITOA_D_all_d": float(it_d["cohen_dz"]) if it_d is not None else np.nan,
            "ITOA_D_all_p": float(it_d["p_value"]) if it_d is not None else np.nan,
            "ITOA_D_PRC2_d": float(it_prc["cohen_dz"]) if it_prc is not None else np.nan,
            "ITOA_D_cellres_d": float(it_cr["cohen_dz"]) if it_cr is not None else np.nan,
            "discordance_class": d_class,
        })
        print(f"  {label:40s} | clin_d={clin_d:+.2f} | PACE={clk_ds.get('DunedinPACE',(np.nan,))[0]:+.2f} | ITOA_D={float(it_d['cohen_dz']) if it_d is not None else np.nan:+.2f} | {d_class}", flush=True)

    disc_df = pd.DataFrame(disc_rows)
    disc_df.to_csv(TBL / "clock_clinical_discordance.csv", index=False)
    return resp_df, disc_df


# --------------------------------------------------------------------------- 3. Clock vs Non-Clock & Regional
def run_clock_vs_nonclock_and_regional() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consolidate cohort decompositions & directly test Clock_Union vs NonClock_All vs NonClock_Matched."""
    print("\n=== 3. CLOCK VS NON-CLOCK & GENOMIC REGIONAL DECOMPOSITIONS ===", flush=True)
    # Consolidate cohort decompositions (exclude sensitivity-only GSE328810_cellcorr from primary summary!)
    frames = []
    for p in sorted(CACHE.glob("*_cohort_decomp.csv")):
        if "cellcorr" in p.name:
            continue
        frames.append(pd.read_csv(p))
    all_dec = pd.concat(frames, ignore_index=True)
    all_dec.to_csv(TBL / "cohort_decompositions_summary.csv", index=False)

    # Consolidate 1 Mb genomic-block bootstrap uncertainty table
    blk_rows = []
    for bp in sorted(CACHE.glob("*_block_boot.json")):
        if "cellcorr" in bp.name:
            continue
        bj = json.loads(bp.read_text())
        blk_rows.append({
            "cohort": bj["cohort"],
            "n_1mb_blocks": bj["n_1mb_blocks"],
            "n_boot": bj["n_boot"],
            "D_all_1e4": bj["D_all"]["estimate"] * 1e4,
            "D_all_ci_low_1e4": bj["D_all"]["ci_low"] * 1e4,
            "D_all_ci_high_1e4": bj["D_all"]["ci_high"] * 1e4,
            "nonclock_share_pct": bj["nonclock_total_departure_share"]["estimate"] * 100.0,
            "nonclock_share_ci_low_pct": bj["nonclock_total_departure_share"]["ci_low"] * 100.0,
            "nonclock_share_ci_high_pct": bj["nonclock_total_departure_share"]["ci_high"] * 100.0,
            "clock_minus_matched_D_1e4": bj["clock_minus_matched_nonclock_D"]["estimate"] * 1e4,
            "clock_minus_matched_ci_low_1e4": bj["clock_minus_matched_nonclock_D"]["ci_low"] * 1e4,
            "clock_minus_matched_ci_high_1e4": bj["clock_minus_matched_nonclock_D"]["ci_high"] * 1e4,
            "prc2_minus_atss_D_1e4": bj["prc2_minus_active_tss_D"]["estimate"] * 1e4,
            "prc2_minus_atss_ci_low_1e4": bj["prc2_minus_active_tss_D"]["ci_low"] * 1e4,
            "prc2_minus_atss_ci_high_1e4": bj["prc2_minus_active_tss_D"]["ci_high"] * 1e4,
        })
    if blk_rows:
        pd.DataFrame(blk_rows).to_csv(TBL / "genomic_block_bootstrap.csv", index=False)

    # Summarize non-clock share of total departure and clock vs matched non-clock contrasts per cohort (ALL_PAIRED)
    rows = []
    for cid, g in all_dec[all_dec["stratum"] == "ALL_PAIRED"].groupby("cohort"):
        piv = g.pivot(index="region", columns="metric", values="estimate")
        cpg_n = g.groupby("region")["n_cpg"].first()
        if not {"All", "Clock_Union", "NonClock_All"}.issubset(piv.index):
            continue
        # Total squared departure sum = mean_D * n_cpg
        tot_sum_pre = float(piv.loc["All", "D_pre"] * cpg_n["All"])
        nc_sum_pre = float(piv.loc["NonClock_All", "D_pre"] * cpg_n["NonClock_All"])
        clk_sum_pre = float(piv.loc["Clock_Union", "D_pre"] * cpg_n["Clock_Union"])
        tot_dD_sum = abs(float(piv.loc["All", "delta_D"] * cpg_n["All"]))
        nc_dD_sum = abs(float(piv.loc["NonClock_All", "delta_D"] * cpg_n["NonClock_All"]))
        clk_dD_sum = abs(float(piv.loc["Clock_Union", "delta_D"] * cpg_n["Clock_Union"]))
        # Exact fraction of total sum-of-squares outside clock CpGs
        share_D_nonclock = nc_sum_pre / tot_sum_pre if tot_sum_pre > 0 else np.nan
        share_dD_nonclock = nc_dD_sum / (nc_dD_sum + clk_dD_sum) if (nc_dD_sum + clk_dD_sum) > 0 else np.nan
        row = {
            "cohort": cid,
            "n_pairs": int(g["n_pairs"].iloc[0]),
            "n_cpg_all": int(cpg_n["All"]),
            "n_cpg_clock": int(cpg_n["Clock_Union"]),
            "n_cpg_nonclock": int(cpg_n["NonClock_All"]),
            "nonclock_share_of_total_D_pct": 100.0 * share_D_nonclock,
            "nonclock_share_of_abs_deltaD_pct": 100.0 * share_dD_nonclock,
            "D_pre_All_1e4": float(piv.loc["All", "D_pre"] * 1e4),
            "D_pre_Clock_1e4": float(piv.loc["Clock_Union", "D_pre"] * 1e4),
            "D_pre_NonClock_Matched_1e4": float(piv.loc["NonClock_Matched", "D_pre"] * 1e4) if "NonClock_Matched" in piv.index else np.nan,
            "D_pre_PRC2_Biv_1e4": float(piv.loc["PRC2_Biv_E003", "D_pre"] * 1e4) if "PRC2_Biv_E003" in piv.index else np.nan,
            "D_pre_Active_TSS_1e4": float(piv.loc["Active_TSS_E062", "D_pre"] * 1e4) if "Active_TSS_E062" in piv.index else np.nan,
            "D_pre_Leukocyte_Lineage_1e4": float(piv.loc["Leukocyte_Lineage", "D_pre"] * 1e4) if "Leukocyte_Lineage" in piv.index else np.nan,
            "L_D_db_All": float(piv.loc["All", "L_D_db"]),
            "L_D_db_Clock": float(piv.loc["Clock_Union", "L_D_db"]),
            "L_D_db_NonClock_Matched": float(piv.loc["NonClock_Matched", "L_D_db"]) if "NonClock_Matched" in piv.index else np.nan,
            "L_D_db_PRC2_Biv": float(piv.loc["PRC2_Biv_E003", "L_D_db"]) if "PRC2_Biv_E003" in piv.index else np.nan,
            "L_D_db_Leukocyte_Lineage": float(piv.loc["Leukocyte_Lineage", "L_D_db"]) if "Leukocyte_Lineage" in piv.index else np.nan,
            "L_N_db_All": float(piv.loc["All", "L_N_db"]),
            "disp_share_pre_pct": 100.0 * float(piv.loc["All", "s2_pre"] / (piv.loc["All", "Bc_pre"] + piv.loc["All", "s2_pre"])),
            "disp_share_Clock_pre_pct": 100.0 * float(piv.loc["Clock_Union", "s2_pre"] / (piv.loc["Clock_Union", "Bc_pre"] + piv.loc["Clock_Union", "s2_pre"])),
            "max_quad_residual": float(g["max_quad_residual"].max()),
            "max_kl_residual": float(g["max_kl_residual"].max()),
        }
        rows.append(row)
        print(
            f"  {cid:10s}: nonclock D share={row['nonclock_share_of_total_D_pct']:.2f}% | "
            f"nonclock |dD| share={row['nonclock_share_of_abs_deltaD_pct']:.2f}% | "
            f"L_D(All)={row['L_D_db_All']:+.3f} dB, L_D(Clock)={row['L_D_db_Clock']:+.3f} dB, "
            f"L_D(Lineage)={row['L_D_db_Leukocyte_Lineage']:+.3f} dB | disp% All={row['disp_share_pre_pct']:.1f}% vs Clock={row['disp_share_Clock_pre_pct']:.1f}%",
            flush=True,
        )
    cnc_df = pd.DataFrame(rows)
    cnc_df.to_csv(TBL / "clock_vs_nonclock_and_regional.csv", index=False)
    return all_dec, cnc_df


# --------------------------------------------------------------------------- 4. Similar Clock Age, Different Methylome States (H2)
def run_similar_clock_age_decoupling(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Test H2: variation in ITOA departure at matched epigenetic age & partial clinical associations."""
    print("\n=== 4. SIMILAR CLOCK AGE, DIFFERENT METHYLOME STATES (H2) ===", flush=True)
    specs = [
        ("GSE74548", "clin_homocysteine", "continuous", ["age", "is_female"]),
        ("GSE74548", "clin_folate", "continuous", ["age", "is_female"]),
        ("GSE199700", "clin_6mwt", "continuous", ["age"]),
        ("GSE199700", "clin_sbp", "continuous", ["age"]),
        ("GSE199700", "clin_bmi", "continuous", ["age"]),
        ("GSE199700", "clin_wc", "continuous", ["age"]),
        ("GSE199700", "clin_glucose", "continuous", ["age"]),
        ("GSE199700", "clin_homa_ir", "continuous", ["age"]),
        ("GSE199700", "clin_tg", "continuous", ["age"]),
        ("GSE176168", "clin_response_bin", "binary", ["age", "is_female"]),
        ("GSE217633", "clin_log10_hiv_rna", "continuous", ["age", "is_female"]),
        ("GSE217633", "clin_hiv_positive_bin", "binary", ["age", "is_female"]),
        ("GSE328810", "clin_vo2_peak", "continuous", ["age"]),
        ("GSE328810", "clin_bmi", "continuous", ["age"]),
        ("GSE336176", "clin_sibdsi", "continuous", ["age", "is_female"]),
        ("GSE336176", "clin_active_infl_bin", "binary", ["age", "is_female"]),
        ("GSE336176", "clin_antitnf_resp_bin", "binary", ["age", "is_female"]),
    ]
    rows = []
    for cid, ycol, kind, base_covs in specs:
        df = dfs[cid].copy()
        if cid == "GSE336176":
            df = df[df["age"] >= 18.0].copy()  # Adults >=18 per DESIGN.md
        # Use one observation per participant (baseline/PRE for longitudinal, or all unique for cross-sectional)
        # Wait: also check POST for GSE74548 where homocysteine shifted! Use all obs with participant-clustered SEs OR baseline + post cleanly:
        # Use participant-mean / cross-sectional unique participant rows so observations are strictly independent!
        if cid in ("GSE74548", "GSE199700", "GSE176168", "GSE328810"):
            sub = df[df["timepoint"] == "POST"].drop_duplicates("participant_id").copy()
        elif cid == "GSE217633":
            sub = df[df["timepoint"].isin(["PRE", "CTRL"])].drop_duplicates("participant_id").copy()
        else:
            sub = df.drop_duplicates("participant_id").copy()

        sub = sub[sub[ycol].notna()].copy()
        clks = valid_cols(sub, ["clock_Horvath1", "clock_Hannum", "clock_PhenoAge", "clock_DunedinPACE", "clock_GrimAgeV2"])
        covs_use = valid_cols(sub, base_covs)
        cells_use = valid_cols(sub, CELL5)

        # Quantify D_all spread within narrow predicted-clock-age bins (quartiles of Horvath1 or GrimAgeV2)
        d_vals = sub["itoa_D__All"].to_numpy(dtype=np.float64)
        # Residual R^2 of D_all explained by age + clocks (1 - R^2 = methylome departure variance NOT captured by clocks!)
        X_clk = sm.add_constant(sub[covs_use + clks].dropna().astype(np.float64), has_constant="add")
        y_d = sub.loc[X_clk.index, "itoa_D__All"].to_numpy(dtype=np.float64)
        r2_d_from_clocks = float(sm.OLS(y_d, X_clk).fit().rsquared) if len(X_clk) > len(X_clk.columns) + 2 else np.nan
        cv_d_all = float(np.std(d_vals, ddof=1) / np.mean(d_vals)) if len(d_vals) > 2 else np.nan

        for it_col in ["itoa_D__All", "itoa_KL_rev__All", "itoa_H__All", "itoa_D__PRC2_Biv_E003", "itoa_D__NonClock_All"]:
            for adj_mode in ("unadjusted", "cell_adjusted"):
                cov_list = covs_use + clks + (cells_use if adj_mode == "cell_adjusted" else [])
                anc = modeling.ancova_hc3(sub, ycol, it_col, cov_list)
                rows.append({
                    "cohort": cid, "clinical_outcome": ycol, "outcome_type": kind,
                    "itoa_feature": it_col, "adjustment": adj_mode, "n_participants": anc["n"],
                    "r2_D_explained_by_clocks": r2_d_from_clocks,
                    "unexplained_D_variance_pct": 100.0 * (1.0 - r2_d_from_clocks) if np.isfinite(r2_d_from_clocks) else np.nan,
                    "cv_D_all": cv_d_all,
                    "partial_std_beta": anc["std_effect"], "ci_low": anc["ci_low"], "ci_high": anc["ci_high"],
                    "p_value": anc["p_value"],
                })
    out_df = pd.DataFrame(rows)
    for adj_m, idx in out_df.groupby("adjustment").groups.items():
        out_df.loc[idx, "q_value"] = modeling.add_bh_fdr(out_df.loc[idx, "p_value"].to_numpy())
    out_df.to_csv(TBL / "similar_clock_age_decoupling.csv", index=False)
    for cid, g in out_df[out_df["itoa_feature"] == "itoa_D__All"].groupby("cohort"):
        print(f"  {cid:10s}: D_all variance NOT explained by age+clocks = {g['unexplained_D_variance_pct'].iloc[0]:.1f}% (CV={g['cv_D_all'].iloc[0]:.2f})", flush=True)
    return out_df


# --------------------------------------------------------------------------- 5. PRIMARY CLINICAL VALIDATION: M0-M3 Grouped CV (H3)
def run_primary_nested_cv(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Execute DESIGN.md Section 6.1: participant-grouped repeated CV comparing M0, M1, M2, M3
    both unadjusted and cell-composition-adjusted across all Tier 1 clinical outcomes.
    """
    print("\n=== 5. PRIMARY CLINICAL VALIDATION: NESTED MODELS M0-M3 (PARTICIPANT-GROUPED CV) ===", flush=True)

    # Build clean cohort-outcome tasks matching frozen DESIGN.md exactly!
    # Each entry: (cohort, tier_label, mode_label, target_col, task_type, df_use, cov_cols, do_perm)
    tasks = []

    # 1) GSE74548 (Tier 1 RCT): longitudinal POST outcome (concurrent) & prospective baseline -> POST homocysteine
    d74 = dfs["GSE74548"].copy()
    plate_cols_74 = []
    for i_pl, pl_val in enumerate(sorted(d74["batch_plate"].dropna().unique())[1:], start=1):
        pc = f"plate_d{i_pl}"
        d74[pc] = (d74["batch_plate"] == pl_val).astype(float)
        plate_cols_74.append(pc)
    cov74 = ["age", "is_female"] + plate_cols_74
    tasks.append(("GSE74548", "Tier 1 (RCT)", "Longitudinal_AllVisits", "clin_homocysteine", "regression", d74, cov74, True))
    tasks.append(("GSE74548", "Tier 1 (RCT)", "Longitudinal_AllVisits", "clin_folate", "regression", d74, cov74, False))
    tasks.append(("GSE74548", "Tier 1 (RCT)", "Longitudinal_AllVisits", "clin_b12", "regression", d74, cov74, False))
    # Prospective baseline -> 24m homocysteine
    pre74 = d74[d74["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
    post74 = d74[d74["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
    p74 = sorted(pre74.index.intersection(post74.index))
    prosp74 = pre74.loc[p74].copy()
    prosp74["participant_id"] = p74
    prosp74["target_hcy_post"] = post74.loc[p74, "clin_homocysteine"].to_numpy()
    prosp74["arm_bin"] = post74.loc[p74, "arm_bin"].to_numpy()
    tasks.append(("GSE74548", "Tier 1 (RCT)", "Prospective_BaselineTo24m", "target_hcy_post", "regression", prosp74.reset_index(drop=True), ["clin_homocysteine", "arm_bin"] + cov74, False))

    # 2) GSE199700 (Tier 1 Exercise, 100 obs across 50 women, strictly grouped by participant_id!)
    d199 = dfs["GSE199700"].copy()
    for ycol, perm_flag in [
        ("clin_6mwt", True), ("clin_sas", False), ("clin_sbp", True), ("clin_bmi", True),
        ("clin_wc", False), ("clin_glucose", False), ("clin_homa_ir", True), ("clin_tg", False),
    ]:
        tasks.append(("GSE199700", "Tier 1 (Longitudinal)", "Longitudinal_AllVisits", ycol, "regression", d199, ["age"], perm_flag))

    # 3) GSE176168 (Tier 1 Anti-TNF RA: Prospective Week 0 & All Visits -> Binary Clinical Response)
    d176 = dfs["GSE176168"].copy()
    d176_pre = d176[d176["timepoint"] == "PRE"].drop_duplicates("participant_id").copy()
    tasks.append(("GSE176168", "Tier 1 (Longitudinal)", "Prospective_Baseline", "clin_response_bin", "binary", d176_pre, ["age", "is_female"], True))
    tasks.append(("GSE176168", "Tier 1 (Longitudinal)", "Longitudinal_AllVisits", "clin_response_bin", "binary", d176, ["age", "is_female"], False))

    # 4) GSE191297 (Tier 1 Anti-TNF IBD: Prospective Baseline & All Visits -> Week-14 Remission!)
    d191 = dfs["GSE191297"].copy()
    d191_pre = d191[d191["timepoint"] == "PRE"].drop_duplicates("participant_id").copy()
    tasks.append(("GSE191297", "Tier 1 (Longitudinal)", "Prospective_Baseline", "clin_remission_bin", "binary", d191_pre, ["is_female", "clin_diagnosis_uc"], True))
    tasks.append(("GSE191297", "Tier 1 (Longitudinal)", "Longitudinal_PreWk2Wk6", "clin_remission_bin", "binary", d191, ["is_female", "clin_diagnosis_uc"], False))

    # 5) GSE217633 (Tier 1 ART HIV + Controls: Viral load, years HIV, HIV status)
    d217 = dfs["GSE217633"].copy()
    d217_hiv = d217[d217["arm"] == "HIV_ART"].copy()
    d217_bl = d217[d217["timepoint"].isin(["PRE", "CTRL"])].drop_duplicates("participant_id").copy()
    tasks.append(("GSE217633", "Tier 1 (Longitudinal)", "Longitudinal_AllVisits", "clin_log10_hiv_rna", "regression", d217_hiv, ["age", "is_female"], True))
    tasks.append(("GSE217633", "Tier 1 (Longitudinal)", "CrossSectional_PreVsCtrl", "clin_hiv_positive_bin", "binary", d217_bl, ["age", "is_female"], True))

    # 6) GSE328810 (Tier 1 Independent Exercise Replication, n=13 paired / 26 obs)
    d328 = dfs["GSE328810"].copy()
    for ycol in ["clin_vo2_peak", "clin_bmi", "clin_wc", "clin_fm_pct"]:
        tasks.append(("GSE328810", "Tier 1 (Longitudinal)", "Longitudinal_AllVisits", ycol, "regression", d328, ["age"], False))

    # 7) GSE336176 (Tier 1 Observational Cross-Sectional, adults >= 18 y — SEPARATELY LABELED!)
    d336 = dfs["GSE336176"].copy()
    d336_ad = d336[d336["age"] >= 18.0].copy()
    tasks.append(("GSE336176", "Tier 1 (Observational)", "CrossSectional_Adults", "clin_sibdsi", "regression", d336_ad, ["age", "is_female", "is_smoker_now"], True))
    tasks.append(("GSE336176", "Tier 1 (Observational)", "CrossSectional_Adults", "clin_active_infl_bin", "binary", d336_ad, ["age", "is_female", "is_smoker_now"], True))
    d336_tnf = d336_ad[d336_ad["clin_antitnf_resp_bin"].notna()].copy()
    tasks.append(("GSE336176", "Tier 1 (Observational)", "CrossSectional_Adults", "clin_antitnf_resp_bin", "binary", d336_tnf, ["age", "is_female", "is_smoker_now"], False))

    cv_rows = []
    for cid, tier_lbl, mode_lbl, ycol, task_type, df_use, cov_cols, do_perm in tasks:
        base_c = valid_cols(df_use, cov_cols)
        clk_c = valid_cols(df_use, CLOCK_ALL)
        itoa_c = valid_cols(df_use, ITOA_CORE)
        cell_c = valid_cols(df_use, CELL5)

        for adj_mode in ("unadjusted", "cell_adjusted"):
            m0 = base_c + (cell_c if adj_mode == "cell_adjusted" else [])
            m1 = m0 + clk_c
            m2 = m0 + itoa_c
            m3 = m0 + clk_c + itoa_c
            n_perm_use = 100 if (do_perm and adj_mode == "unadjusted") else 0
            try:
                res = modeling.evaluate_nested_models_grouped_cv(
                    df_use, ycol, "participant_id",
                    {"M0": m0, "M1": m1, "M2": m2, "M3": m3},
                    task=task_type, n_splits=5, n_repeats=10, n_boot=1000, n_perm=n_perm_use, seed=SEED,
                )
            except Exception as e:
                print(f"  SKIP {cid} {ycol} ({adj_mode}): {e}", flush=True)
                continue

            metric_k = "r2_oof" if task_type == "regression" else "auc_oof"
            sec_k = "rmse_oof" if task_type == "regression" else "brier_oof"
            dk = "delta_r2" if task_type == "regression" else "delta_auc"
            dsk = "delta_rmse" if task_type == "regression" else "delta_brier"
            c31 = res["contrasts"]["M3_minus_M1"]
            c21 = res["contrasts"]["M2_minus_M1"]
            c20 = res["contrasts"]["M2_minus_M0"]
            c10 = res["contrasts"]["M1_minus_M0"]
            perm = res["permutation_control"] or {}

            row = {
                "cohort": cid, "tier": tier_lbl, "eval_mode": mode_lbl, "target": ycol,
                "task": task_type, "adjustment": adj_mode,
                "n_obs": res["n_obs"], "n_participants": res["n_participants"],
                "n_clock_feats": len(clk_c), "n_itoa_feats": len(itoa_c),
                "M0_score": res["models"]["M0"][metric_k],
                "M1_score": res["models"]["M1"][metric_k],
                "M2_score": res["models"]["M2"][metric_k],
                "M3_score": res["models"]["M3"][metric_k],
                "M0_sec": res["models"]["M0"][sec_k],
                "M1_sec": res["models"]["M1"][sec_k],
                "M2_sec": res["models"]["M2"][sec_k],
                "M3_sec": res["models"]["M3"][sec_k],
                "M3_minus_M1": c31[dk], "M3_minus_M1_ci_low": c31["ci_low"], "M3_minus_M1_ci_high": c31["ci_high"],
                "M3_minus_M1_p": c31["p_boot"], "M3_minus_M1_sec_delta": c31[dsk],
                "M2_minus_M1": c21[dk], "M2_minus_M1_ci_low": c21["ci_low"], "M2_minus_M1_ci_high": c21["ci_high"],
                "M2_minus_M1_p": c21["p_boot"],
                "M2_minus_M0": c20[dk], "M2_minus_M0_p": c20["p_boot"],
                "M1_minus_M0": c10[dk], "M1_minus_M0_p": c10["p_boot"],
                "perm_null_mean": perm.get("null_mean", np.nan),
                "perm_p": perm.get("p_perm_one_sided", np.nan),
            }
            cv_rows.append(row)
            print(
                f"  {cid:10s} | {ycol:22s} | {adj_mode:13s} | M0={row['M0_score']:+.3f} M1={row['M1_score']:+.3f} "
                f"M2={row['M2_score']:+.3f} M3={row['M3_score']:+.3f} | M3-M1={row['M3_minus_M1']:+.3f} "
                f"[{row['M3_minus_M1_ci_low']:+.3f},{row['M3_minus_M1_ci_high']:+.3f}] p={row['M3_minus_M1_p']:.3f}",
                flush=True,
            )

    cv_df = pd.DataFrame(cv_rows)
    # BH-FDR within (tier_family, adjustment)
    cv_df["tier_family"] = np.where(cv_df["tier"].str.contains("Observational"), "Observational", "Primary_Longitudinal")
    for _, idx in cv_df.groupby(["tier_family", "adjustment"]).groups.items():
        cv_df.loc[idx, "M3_minus_M1_q"] = modeling.add_bh_fdr(cv_df.loc[idx, "M3_minus_M1_p"].to_numpy())
        cv_df.loc[idx, "M2_minus_M1_q"] = modeling.add_bh_fdr(cv_df.loc[idx, "M2_minus_M1_p"].to_numpy())
    cv_df.to_csv(TBL / "clinical_validation_nested_cv.csv", index=False)
    return cv_df


# --------------------------------------------------------------------------- 6. Longitudinal Delta-Clinical vs Delta-Biomarker Associations
def run_longitudinal_delta_associations(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Baseline-adjusted longitudinal change associations: dClinical ~ dBiomarker + Clinical_pre + Biomarker_pre + Age + [Sex] + [dCells]."""
    print("\n=== 6. LONGITUDINAL CHANGE ASSOCIATIONS (dClinical ~ dBiomarker) ===", flush=True)
    specs = [
        ("GSE74548", ["clin_homocysteine", "clin_folate", "clin_b12"], ["age_baseline", "is_female", "arm_bin"]),
        ("GSE199700", ["clin_6mwt", "clin_sas", "clin_sbp", "clin_bmi", "clin_wc", "clin_glucose", "clin_homa_ir", "clin_tg"], ["age"]),
        ("GSE217633", ["clin_log10_hiv_rna"], ["age", "is_female"]),
        ("GSE328810", ["clin_vo2_peak", "clin_bmi", "clin_wc", "clin_fm_pct"], ["age"]),
    ]
    bio_list = ["clock_Horvath1", "clock_Hannum", "clock_Horvath2", "clock_PhenoAge", "clock_GrimAgeV2", "clock_DunedinPACE",
                "itoa_D__All", "itoa_KL_rev__All", "itoa_JSD__All", "itoa_H__All", "itoa_D__PRC2_Biv_E003", "itoa_D__NonClock_All",
                "itoa_EML__All", "itoa_EIS__All", "cellres_D__All"]
    rows = []
    for cid, clin_cols, cov_cols in specs:
        df = dfs[cid]
        if cid == "GSE217633":
            df = df[df["arm"] == "HIV_ART"]
        pre = df[df["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
        post = df[df["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
        pids = sorted(pre.index.intersection(post.index))
        for ycol in clin_cols:
            y0 = pd.to_numeric(pre.loc[pids, ycol], errors="coerce").to_numpy(dtype=np.float64)
            y1 = pd.to_numeric(post.loc[pids, ycol], errors="coerce").to_numpy(dtype=np.float64)
            dy = y1 - y0
            for bcol in bio_list:
                if bcol not in pre.columns:
                    continue
                b0 = pd.to_numeric(pre.loc[pids, bcol], errors="coerce").to_numpy(dtype=np.float64)
                b1 = pd.to_numeric(post.loc[pids, bcol], errors="coerce").to_numpy(dtype=np.float64)
                db = b1 - b0
                if np.sum(np.isfinite(dy) & np.isfinite(db)) < 10:
                    continue
                tmp = pd.DataFrame({"dy": dy, "y0": y0, "db": db, "b0": b0}, index=pids)
                cov_use = ["y0", "b0"]
                for cc in cov_cols:
                    if cc in pre.columns:
                        tmp[cc] = pd.to_numeric(pre.loc[pids, cc], errors="coerce").to_numpy(dtype=np.float64)
                        if tmp[cc].nunique(dropna=True) > 1:
                            cov_use.append(cc)
                dcells = []
                for cc in CELL5:
                    if cc in pre.columns and cc in post.columns:
                        tmp[f"d_{cc}"] = post.loc[pids, cc].to_numpy(dtype=np.float64) - pre.loc[pids, cc].to_numpy(dtype=np.float64)
                        dcells.append(f"d_{cc}")
                for adj_mode in ("unadjusted", "cell_adjusted"):
                    c_all = cov_use + (dcells if adj_mode == "cell_adjusted" else [])
                    anc = modeling.ancova_hc3(tmp, "dy", "db", c_all)
                    rows.append({
                        "cohort": cid, "clinical_outcome": ycol, "biomarker": bcol,
                        "biomarker_family": "clock" if bcol.startswith("clock_") else "itoa",
                        "adjustment": adj_mode, "n_pairs": anc["n"],
                        "std_beta": anc["std_effect"], "coef": anc["coef"], "se_hc3": anc["se_hc3"],
                        "ci_low": anc["ci_low"], "ci_high": anc["ci_high"], "p_value": anc["p_value"],
                    })
    out_df = pd.DataFrame(rows)
    for _, idx in out_df.groupby(["cohort", "adjustment"]).groups.items():
        out_df.loc[idx, "q_value"] = modeling.add_bh_fdr(out_df.loc[idx, "p_value"].to_numpy())
    out_df.to_csv(TBL / "longitudinal_delta_clinical_associations.csv", index=False)
    return out_df


# --------------------------------------------------------------------------- 7. External Cross-Cohort Validation
def run_external_validation(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """External cross-cohort transfer (fit strictly on cohort A, test on independent cohort B)."""
    print("\n=== 7. EXTERNAL CROSS-COHORT VALIDATION ===", flush=True)
    rows = []

    def transfer_pair(tr_name, tr_df, te_name, te_df, target, task, covs, clk_cols, itoa_cols, adj_mode):
        tr = tr_df[tr_df[target].notna()].copy().reset_index(drop=True)
        te = te_df[te_df[target].notna()].copy().reset_index(drop=True)
        # Standardize outcome within cohort ONLY for cross-cohort scale alignment on regression? No: test raw scale when units identical!
        # BMI (kg/m2) and WC (cm) have IDENTICAL units across GSE199700 and GSE328810!
        y_tr = tr[target].to_numpy(dtype=np.float64)
        y_te = te[target].to_numpy(dtype=np.float64)
        g_tr = tr["participant_id"].astype(str).to_numpy()
        cells = CELL5 if adj_mode == "cell_adjusted" else []
        fsets = {
            "M0": valid_cols(tr, covs + cells),
            "M1": valid_cols(tr, covs + cells + clk_cols),
            "M2": valid_cols(tr, covs + cells + itoa_cols),
            "M3": valid_cols(tr, covs + cells + clk_cols + itoa_cols),
        }
        # Restrict each fset to columns also present in test
        fsets = {k: [c for c in v if c in te.columns and te[c].notna().mean() >= 0.85] for k, v in fsets.items()}
        scores = {}
        preds = {}
        for mname, cols in fsets.items():
            X_tr = tr[cols].to_numpy(dtype=np.float64) if cols else np.empty((len(tr), 0))
            X_te = te[cols].to_numpy(dtype=np.float64) if cols else np.empty((len(te), 0))
            yh = modeling._select_alpha_and_predict(X_tr, y_tr, g_tr, X_te, task=task, alphas=(0.5, 5.0, 25.0, 100.0), seed=SEED)
            preds[mname] = yh
            if task == "regression":
                # Report correlation r (scale-free) AND R^2 / RMSE
                r_ext = float(np.corrcoef(y_te, yh)[0, 1]) if np.std(yh) > 1e-12 else 0.0
                scores[mname] = (modeling.r2_score(y_te, yh), modeling.rmse_score(y_te, yh), r_ext)
            else:
                scores[mname] = (modeling.roc_auc_score(y_te, yh), modeling.brier_score(y_te, yh), modeling.pr_auc_score(y_te, yh))
        rows.append({
            "train_cohort": tr_name, "test_cohort": te_name, "target": target, "task": task, "adjustment": adj_mode,
            "n_train": len(tr), "n_test": len(te),
            "M0_primary": scores["M0"][0], "M1_primary": scores["M1"][0], "M2_primary": scores["M2"][0], "M3_primary": scores["M3"][0],
            "M3_minus_M1": scores["M3"][0] - scores["M1"][0],
            "M2_minus_M1": scores["M2"][0] - scores["M1"][0],
            "M1_aux": scores["M1"][2], "M2_aux": scores["M2"][2], "M3_aux": scores["M3"][2],
        })
        print(
            f"  {tr_name:10s} -> {te_name:10s} | {target:20s} ({adj_mode:13s}) | "
            f"M0={scores['M0'][0]:+.3f} M1={scores['M1'][0]:+.3f} M2={scores['M2'][0]:+.3f} M3={scores['M3'][0]:+.3f} "
            f"(aux r/PR: M1={scores['M1'][2]:+.3f}, M2={scores['M2'][2]:+.3f}, M3={scores['M3'][2]:+.3f})",
            flush=True,
        )

    # A) Exercise external pair: GSE199700 <-> GSE328810 on BMI and Waist Circumference (identical units!)
    for ycol in ["clin_bmi", "clin_wc"]:
        for adj in ("unadjusted", "cell_adjusted"):
            transfer_pair("GSE199700", dfs["GSE199700"], "GSE328810", dfs["GSE328810"], ycol, "regression", ["age"], CLOCK_ALL, ITOA_CORE, adj)
            transfer_pair("GSE328810", dfs["GSE328810"], "GSE199700", dfs["GSE199700"], ycol, "regression", ["age"], CLOCK_ALL, ITOA_CORE, adj)

    # B) Anti-TNF external triplet: GSE176168 (RA response) <-> GSE191297 (IBD remission) <-> GSE336176 (IBD response)
    # Harmonize binary target column name to 'tnf_resp_bin' & use age-free clocks so GSE191297 participates seamlessly!
    t176 = dfs["GSE176168"].copy(); t176["tnf_resp_bin"] = t176["clin_response_bin"]
    t191 = dfs["GSE191297"].copy(); t191["tnf_resp_bin"] = t191["clin_remission_bin"]
    t336 = dfs["GSE336176"].copy(); t336 = t336[(t336["age"] >= 18.0) & t336["clin_antitnf_resp_bin"].notna()].copy()
    t336["tnf_resp_bin"] = t336["clin_antitnf_resp_bin"]
    tnf_pairs = [
        ("GSE176168", t176, "GSE191297", t191),
        ("GSE176168", t176, "GSE336176", t336),
        ("GSE336176", t336, "GSE176168", t176),
        ("GSE336176", t336, "GSE191297", t191),
    ]
    for a_n, a_df, b_n, b_df in tnf_pairs:
        for adj in ("unadjusted", "cell_adjusted"):
            transfer_pair(a_n, a_df, b_n, b_df, "tnf_resp_bin", "binary", ["is_female"], CLOCK_CORE, ITOA_CORE, adj)

    ext_df = pd.DataFrame(rows)
    ext_df.to_csv(TBL / "external_cross_cohort_validation.csv", index=False)
    return ext_df


# --------------------------------------------------------------------------- 8. Sensitivity Analyses
def run_sensitivity_analyses(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Reference-cohort, reference-age-window, 12-cell, CpG-cell-residualized, batch, and 3-timepoint sensitivities."""
    print("\n=== 8. SENSITIVITY ANALYSES ===", flush=True)
    rows = []

    # 8a. Reference cohort & age-window stability of D__All across every whole-blood cohort
    sref_cols = [
        ("GSE40279_19_39", "sref_GSE40279_19_39_D__All"),
        ("GSE149318_EPIC_lean_22_35", "sref_GSE149318_EPIC_lean_22_35_D__All"),
        ("GSE87571_nonsmoker_18_30", "sref_GSE87571_nonsmoker_18_30_D__All"),
        ("GSE87571_nonsmoker_25_40", "sref_GSE87571_nonsmoker_25_40_D__All"),
        ("CpG_cell_residualized", "cellres_D__All"),
    ]
    for cid in ["GSE74548", "GSE199700", "GSE176168", "GSE191297", "GSE217633", "GSE328810", "GSE336176", "GSE240184", "GSE210245"]:
        df = dfs[cid]
        base_d = df["itoa_D__All"].to_numpy(dtype=np.float64)
        for label, scol in sref_cols:
            if scol not in df.columns:
                continue
            alt_d = df[scol].to_numpy(dtype=np.float64)
            ok = np.isfinite(base_d) & np.isfinite(alt_d)
            if ok.sum() < 10:
                continue
            r_p = float(np.corrcoef(base_d[ok], alt_d[ok])[0, 1])
            r_s = float(pd.Series(base_d[ok]).corr(pd.Series(alt_d[ok]), method="spearman"))
            rows.append({
                "sensitivity_type": "reference_or_cellres_correlation",
                "cohort": cid, "variant": label, "n": int(ok.sum()),
                "pearson_r_vs_primary": r_p, "spearman_rho_vs_primary": r_s,
                "mean_primary_1e4": float(np.mean(base_d[ok]) * 1e4),
                "mean_variant_1e4": float(np.mean(alt_d[ok]) * 1e4),
                "notes": "",
            })

    # 8b. Re-run primary M3 - M1 CV on headline endpoints using EACH alternative reference & 12-cell adjustment & competing EML/EIS!
    headline_cv = [
        ("GSE74548", "clin_homocysteine", "regression", ["age", "is_female"]),
        ("GSE199700", "clin_6mwt", "regression", ["age"]),
        ("GSE199700", "clin_sbp", "regression", ["age"]),
        ("GSE176168", "clin_response_bin", "binary", ["age", "is_female"]),
        ("GSE217633", "clin_log10_hiv_rna", "regression", ["age", "is_female"]),
        ("GSE336176", "clin_active_infl_bin", "binary", ["age", "is_female", "is_smoker_now"]),
    ]
    for cid, ycol, task_type, covs in headline_cv:
        df = dfs[cid].copy()
        if cid == "GSE336176":
            df = df[df["age"] >= 18.0].copy()
        if cid == "GSE217633":
            df = df[df["arm"] == "HIV_ART"].copy()
        clk_c = valid_cols(df, CLOCK_ALL)
        cov_c = valid_cols(df, covs)
        c12_cols = valid_cols(df, [c for c in df.columns if c.startswith("cell12_") and c != "cell12_deconv_rmse"][:-1])

        variants = [
            ("Ref_GSE40279_19_39", cov_c, valid_cols(df, [c for c in df.columns if c.startswith("sref_GSE40279_")])),
            ("Ref_GSE149318_EPIC", cov_c, valid_cols(df, [c for c in df.columns if c.startswith("sref_GSE149318_")])),
            ("Ref_Age_18_30", cov_c, valid_cols(df, [c for c in df.columns if c.startswith("sref_GSE87571_nonsmoker_18_30_")])),
            ("Ref_Age_25_40", cov_c, valid_cols(df, [c for c in df.columns if c.startswith("sref_GSE87571_nonsmoker_25_40_")])),
            ("CpG_CellResidualized_ITOA", cov_c + valid_cols(df, CELL5), valid_cols(df, [c for c in df.columns if c.startswith("cellres_")])),
            ("Competing_EML_EIS_H_JSD", cov_c, valid_cols(df, COMPETING_NONCLOCK)),
        ]
        if c12_cols:
            variants.append(("12Cell_Adjusted_ITOA", cov_c + c12_cols, valid_cols(df, ITOA_CORE)))

        for vname, m0_v, itoa_v in variants:
            if not itoa_v:
                continue
            try:
                res = modeling.evaluate_nested_models_grouped_cv(
                    df, ycol, "participant_id",
                    {"M0": m0_v, "M1": m0_v + clk_c, "M2": m0_v + itoa_v, "M3": m0_v + clk_c + itoa_v},
                    task=task_type, n_splits=5, n_repeats=5, n_boot=400, seed=SEED,
                )
                dk = "delta_r2" if task_type == "regression" else "delta_auc"
                mk = "r2_oof" if task_type == "regression" else "auc_oof"
                c31 = res["contrasts"]["M3_minus_M1"]
                rows.append({
                    "sensitivity_type": "nested_cv_sensitivity",
                    "cohort": cid, "variant": f"{ycol}__{vname}", "n": res["n_participants"],
                    "pearson_r_vs_primary": res["models"]["M1"][mk],
                    "spearman_rho_vs_primary": res["models"]["M3"][mk],
                    "mean_primary_1e4": c31[dk],
                    "mean_variant_1e4": c31["p_boot"],
                    "notes": f"M3-M1={c31[dk]:+.4f} [{c31['ci_low']:+.4f},{c31['ci_high']:+.4f}]",
                })
            except Exception as e:
                rows.append({"sensitivity_type": "nested_cv_sensitivity", "cohort": cid, "variant": f"{ycol}__{vname}", "notes": f"err:{e}"})

    # 8c. 3-timepoint GSE199700 + GSE270856 trajectory check (PRE -> POST7 -> POST14 on shared participants!)
    d199 = dfs["GSE199700"]
    d270 = dfs["GSE270856"]
    shared_p = sorted(set(d199["participant_id"]) & set(d270["participant_id"]))
    pre_s = d199[d199["timepoint"] == "PRE"].drop_duplicates("participant_id").set_index("participant_id")
    mid_s = d270.drop_duplicates("participant_id").set_index("participant_id")
    post_s = d199[d199["timepoint"] == "POST"].drop_duplicates("participant_id").set_index("participant_id")
    shared_p = [p for p in shared_p if p in pre_s.index and p in mid_s.index and p in post_s.index]
    for col in ["clin_6mwt", "clin_sbp", "clock_Horvath1", "clock_DunedinPACE", "itoa_D__All", "itoa_H__All", "cell_Neu"]:
        if col in pre_s.columns and col in mid_s.columns and col in post_s.columns:
            m0 = float(np.nanmean(pre_s.loc[shared_p, col]))
            m7 = float(np.nanmean(mid_s.loc[shared_p, col]))
            m14 = float(np.nanmean(post_s.loc[shared_p, col]))
            rows.append({
                "sensitivity_type": "gse199700_gse270856_3timepoint",
                "cohort": "GSE199700+GSE270856", "variant": col, "n": len(shared_p),
                "mean_primary_1e4": m0, "mean_variant_1e4": m14,
                "pearson_r_vs_primary": m7,
                "notes": f"PRE={m0:.5g} -> POST7={m7:.5g} -> POST14={m14:.5g}",
            })

    # 8d. Raw-IDAT vs Author Cell-Corrected beta matrix sensitivity on GSE328810!
    p_cc = CACHE / "GSE328810_cellcorr_samples.parquet"
    if p_cc.exists():
        d_raw = dfs["GSE328810"].set_index("gsm")
        d_cc = pd.read_parquet(p_cc).set_index("gsm")
        shared_g = d_raw.index.intersection(d_cc.index)
        for col in ["itoa_D__All", "itoa_KL_rev__All", "itoa_H__All", "itoa_D__PRC2_Biv_E003", "clock_Horvath1", "clock_Hannum", "clock_PhenoAge", "clock_DunedinPACE", "cell_Neu"]:
            if col in d_raw.columns and col in d_cc.columns:
                a = d_raw.loc[shared_g, col].to_numpy(dtype=np.float64)
                b = d_cc.loc[shared_g, col].to_numpy(dtype=np.float64)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() >= 6:
                    r_p = float(np.corrcoef(a[ok], b[ok])[0, 1]) if (np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12) else np.nan
                    rows.append({
                        "sensitivity_type": "gse328810_raw_idat_vs_author_cellcorr",
                        "cohort": "GSE328810", "variant": col, "n": int(ok.sum()),
                        "pearson_r_vs_primary": r_p,
                        "mean_primary_1e4": float(np.mean(a[ok]) * (1e4 if "D__" in col or "KL_" in col else 1.0)),
                        "mean_variant_1e4": float(np.mean(b[ok]) * (1e4 if "D__" in col or "KL_" in col else 1.0)),
                        "notes": f"SD_raw={np.std(a[ok], ddof=1):.5g}, SD_author_cellcorr={np.std(b[ok], ddof=1):.5g}",
                    })

    # 8e. Directional youth-alignment summary
    dir_rows = []
    for cid in ["GSE74548", "GSE199700", "GSE176168", "GSE191297", "GSE217633", "GSE328810", "GSE149747", "GSE240184", "GSE210245"]:
        df = dfs[cid]
        post = df[df["timepoint"] == "POST"]
        if "itoa_cos_to_ref__All" not in post.columns:
            continue
        strata_list = [("ALL_PAIRED", post)]
        if cid in ("GSE74548", "GSE149747"):
            strata_list += [("Treatment", post[post["arm"] == "Treatment"]), ("Control", post[post["arm"] == "Control"])]
        elif cid == "GSE176168":
            strata_list += [("Responder", post[post["arm"] == "Responder"]), ("NonResponder", post[post["arm"] == "NonResponder"])]
        elif cid == "GSE191297":
            strata_list += [("Remission", post[post["arm"] == "Remission"]), ("NonRemission", post[post["arm"] == "NonRemission"])]
        for slbl, sub in strata_list:
            for reg in ("All", "Clock_Union", "NonClock_All", "PRC2_Biv_E003"):
                ccol = f"itoa_cos_to_ref__{reg}"
                mcol = f"itoa_move_sq__{reg}"
                pcol = f"itoa_proj_to_ref__{reg}"
                if ccol not in sub.columns:
                    continue
                cv = sub[ccol].dropna().to_numpy(dtype=np.float64)
                mv = sub[mcol].dropna().to_numpy(dtype=np.float64)
                pv = sub[pcol].dropna().to_numpy(dtype=np.float64)
                if cv.size < 4:
                    continue
                st_c = modeling.paired_delta_stats(np.zeros_like(cv), cv, n_boot=500, seed=SEED)
                dir_rows.append({
                    "cohort": cid, "stratum": slbl, "region": reg, "n": int(cv.size),
                    "mean_cos_to_ref": float(np.mean(cv)), "cos_ci_low": st_c["ci_low"], "cos_ci_high": st_c["ci_high"],
                    "cos_p": st_c["p_value"], "frac_toward_ref": float(np.mean(cv > 0.0)),
                    "mean_move_sq_1e4": float(np.mean(mv) * 1e4),
                    "mean_proj_to_ref_1e4": float(np.mean(pv) * 1e4),
                })
    if dir_rows:
        pd.DataFrame(dir_rows).to_csv(TBL / "directional_youth_alignment.csv", index=False)

    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(TBL / "sensitivity_analyses.csv", index=False)
    print(f"  Saved {len(sens_df)} sensitivity rows to sensitivity_analyses.csv", flush=True)
    return sens_df


def main() -> None:
    cohorts = ["GSE74548", "GSE199700", "GSE270856", "GSE176168", "GSE191297",
               "GSE217633", "GSE328810", "GSE336176", "GSE149747", "GSE240184", "GSE210245"]
    dfs = {cid: load_cohort_df(cid) for cid in cohorts}
    print(f"Loaded {len(dfs)} processed cohorts.", flush=True)

    bench = run_benchmark_reproduction(dfs)
    resp_df, disc_df = run_intervention_responses_and_discordance(dfs)
    dec_df, cnc_df = run_clock_vs_nonclock_and_regional()
    h2_df = run_similar_clock_age_decoupling(dfs)
    cv_df = run_primary_nested_cv(dfs)
    delta_df = run_longitudinal_delta_associations(dfs)
    ext_df = run_external_validation(dfs)
    sens_df = run_sensitivity_analyses(dfs)

    # Assemble master machine-readable results.json with objective frozen-criteria evaluation!
    prim_unadj = cv_df[(cv_df["tier_family"] == "Primary_Longitudinal") & (cv_df["adjustment"] == "unadjusted")]
    prim_cadj = cv_df[(cv_df["tier_family"] == "Primary_Longitudinal") & (cv_df["adjustment"] == "cell_adjusted")]
    obs_unadj = cv_df[(cv_df["tier_family"] == "Observational") & (cv_df["adjustment"] == "unadjusted")]
    obs_cadj = cv_df[(cv_df["tier_family"] == "Observational") & (cv_df["adjustment"] == "cell_adjusted")]

    sig_unadj = prim_unadj[(prim_unadj["M3_minus_M1"] >= 0.02) & (prim_unadj["M3_minus_M1_ci_low"] > 0.0) & (prim_unadj["M3_minus_M1_q"] < 0.05)]
    sig_cadj = prim_cadj[(prim_cadj["M3_minus_M1"] >= 0.02) & (prim_cadj["M3_minus_M1_ci_low"] > 0.0) & (prim_cadj["M3_minus_M1_q"] < 0.05)]

    _lock_candidates = [
        OUT / "design_lock.json",
        REPO / "results" / "clinical_benchmarking" / "design_lock.json",
        REPO / "results" / "clinical_validation" / "design_lock.json",
    ]
    _lock_path = next((p for p in _lock_candidates if p.exists()), None)
    _lock_sha = (
        json.loads(_lock_path.read_text())["files"]["results/clinical_validation/DESIGN.md"]["sha256"]
        if _lock_path is not None
        else None
    )

    master = {
        "design_lock_sha256": _lock_sha,
        "seed": SEED,
        "cohorts_analyzed": {cid: {"n_samples": int(len(df)), "n_participants": int(df["participant_id"].nunique())} for cid, df in dfs.items()},
        "benchmark_reproduction": bench,
        "molecular_coverage_H1": {
            "median_nonclock_share_of_D_pct": float(cnc_df["nonclock_share_of_total_D_pct"].median()),
            "min_nonclock_share_of_D_pct": float(cnc_df["nonclock_share_of_total_D_pct"].min()),
            "median_nonclock_share_of_abs_dD_pct": float(cnc_df["nonclock_share_of_abs_deltaD_pct"].median()),
            "max_quad_identity_residual": float(cnc_df["max_quad_residual"].max()),
            "max_kl_identity_residual": float(cnc_df["max_kl_residual"].max()),
        },
        "decoupling_H2": {
            "median_D_variance_unexplained_by_clocks_pct": float(h2_df[h2_df["itoa_feature"] == "itoa_D__All"]["unexplained_D_variance_pct"].median()),
            "n_fdr_sig_partial_unadjusted": int((h2_df[h2_df["adjustment"] == "unadjusted"]["q_value"] < 0.05).sum()),
            "n_fdr_sig_partial_cell_adjusted": int((h2_df[h2_df["adjustment"] == "cell_adjusted"]["q_value"] < 0.05).sum()),
        },
        "primary_clinical_validation_H3": {
            "n_primary_endpoints": int(len(prim_unadj)),
            "n_primary_cohorts": int(prim_unadj["cohort"].nunique()),
            "median_M3_minus_M1_unadjusted": float(prim_unadj["M3_minus_M1"].median()),
            "median_M3_minus_M1_cell_adjusted": float(prim_cadj["M3_minus_M1"].median()),
            "median_M2_minus_M1_unadjusted": float(prim_unadj["M2_minus_M1"].median()),
            "median_M2_minus_M1_cell_adjusted": float(prim_cadj["M2_minus_M1"].median()),
            "n_meeting_frozen_criterion_unadjusted": int(len(sig_unadj)),
            "cohorts_meeting_frozen_criterion_unadjusted": sorted(sig_unadj["cohort"].unique().tolist()),
            "n_meeting_frozen_criterion_cell_adjusted": int(len(sig_cadj)),
            "cohorts_meeting_frozen_criterion_cell_adjusted": sorted(sig_cadj["cohort"].unique().tolist()),
            "observational_GSE336176_summary": obs_unadj[["target", "M0_score", "M1_score", "M2_score", "M3_score", "M3_minus_M1", "M3_minus_M1_ci_low", "M3_minus_M1_ci_high", "M3_minus_M1_p"]].to_dict("records"),
            "observational_GSE336176_cell_adjusted": obs_cadj[["target", "M0_score", "M1_score", "M2_score", "M3_score", "M3_minus_M1", "M3_minus_M1_ci_low", "M3_minus_M1_ci_high", "M3_minus_M1_p"]].to_dict("records"),
            "permutation_null_means": prim_unadj["perm_null_mean"].dropna().tolist(),
        },
        "discordance_H4": disc_df.to_dict("records"),
        "external_validation": ext_df.to_dict("records"),
    }
    (OUT / "results.json").write_text(json.dumps(master, indent=2) + "\n")
    print(f"\nStage 6 COMPLETE! Master results written to {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
