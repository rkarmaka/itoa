#!/usr/bin/env python3
"""Stage r00: audit of donor-level covariates (no methylation value is read).

Monocyte cohort (A2 locked: 197 reference + 1,003 evaluation donors) and paired CD4 cohort (39 + 172). Reports
missingness, distributions by group, association with age, overlap across age groups (race/gender/site, array row,
chip, chip barcode-prefix group) and the prespecified pooling of sparse levels. Also lists GEO fields that exist but
are not adjustment covariates (plaque, CAC) and the covariates that are not available.

Outputs (results/itoa_framework_final/final_robustness/tables/audit_*.csv, audit_summary.json).
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r00_covariate_audit.py
"""
from __future__ import annotations

import gzip
import json

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402


def cramers_v(tab: pd.DataFrame) -> tuple[float, float]:
    chi2, p, _, _ = stats.chi2_contingency(tab.to_numpy())
    n = tab.to_numpy().sum(); r, c = tab.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1)))), float(p)


def geo_extra_fields() -> pd.DataFrame:
    """plaque / cac characteristics of GSE56046 (health measures; audited, not used as adjustment covariates)."""
    gsm, fields = None, {}
    with gzip.open(R.REPO / "data/mesa/GSE56046_series_matrix.txt.gz", "rt") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsm = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                key = vals[0].split(":")[0]
                if key in ("plaque", "cac"):
                    fields[key] = [v.split(":", 1)[1].strip() for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                break
    out = pd.DataFrame({"GSM": gsm, **fields})
    for k in ("plaque", "cac"):
        out[k] = pd.to_numeric(out[k].replace("NA", np.nan), errors="coerce")
    return out


def main() -> int:
    R.TAB.mkdir(parents=True, exist_ok=True)
    d = R.monocyte_donors()
    n_by = d.group.value_counts().to_dict()
    assert n_by == R.EXPECTED_N, n_by
    assert (d.age == d.age_recorded).all(), "cohort age differs from GEO recorded age"
    assert d.participant.is_unique and d.GSM.notna().all()
    summ = dict(n_donors=len(d), n_by_group=n_by)

    # ------------------------------------------------ missingness
    cov = ["sex_inferred", "racegendersite", "chip", "well", *R.CONTAM, "age"]
    miss = d.groupby("group")[cov].apply(lambda g: g.isna().sum()).reindex(R.GROUPS)
    miss.to_csv(R.TAB / "audit_missingness.csv")
    summ["missing_values_total"] = int(miss.to_numpy().sum())

    # ------------------------------------------------ categorical distributions and age association
    X, maps = R.design_frame(d)
    cat_rows, assoc = [], []
    for col, label in (("sex_inferred", "sex (array-inferred)"), ("rgs", "race/gender/site code (18 levels)"),
                       ("row", "array row (R01-R06)"), ("lot", "chip barcode-prefix group"),
                       ("chip", "chip (BeadChip)")):
        tab = pd.crosstab(d[col], d.group).reindex(columns=R.GROUPS, fill_value=0)
        prop = tab / tab.sum()
        for lv in tab.index:
            cat_rows.append(dict(covariate=label, level=str(lv), **{f"n_{g}": int(tab.loc[lv, g]) for g in R.GROUPS},
                                 **{f"prop_{g}": float(prop.loc[lv, g]) for g in R.GROUPS}))
        v_all, p_all = cramers_v(tab)
        v_ev, p_ev = cramers_v(tab[R.BANDS].loc[tab[R.BANDS].sum(1) > 0])
        v_pr, p_pr = cramers_v(tab[R.PRIMARY_GROUPS].loc[tab[R.PRIMARY_GROUPS].sum(1) > 0])
        assoc.append(dict(covariate=label, type="categorical", n_levels=int(len(tab)),
                          cramers_v_5groups=v_all, p_chi2_5groups=p_all, cramers_v_4bands=v_ev, p_chi2_4bands=p_ev,
                          cramers_v_primary3=v_pr, p_chi2_primary3=p_pr,
                          levels_absent_in_some_group=int((tab == 0).any(axis=1).sum()),
                          levels_lt10_in_some_primary_group=int((tab[R.PRIMARY_GROUPS] < 10).any(axis=1).sum())))
    for col, label in (("rgs", "race/gender/site, pooled"), ("lot", "chip lot, pooled")):
        tab = pd.crosstab(X[col], d.group).reindex(columns=R.GROUPS, fill_value=0)
        for lv in tab.index:
            cat_rows.append(dict(covariate=label, level=str(lv), **{f"n_{g}": int(tab.loc[lv, g]) for g in R.GROUPS},
                                 **{f"prop_{g}": float(tab.loc[lv, g] / tab[g].sum()) for g in R.GROUPS}))
    pd.DataFrame(cat_rows).to_csv(R.TAB / "audit_categorical_by_group.csv", index=False)

    # ------------------------------------------------ continuous: contamination scores
    cont = []
    for c in R.CONTAM:
        for g in R.GROUPS:
            x = d.loc[d.group == g, c].to_numpy(float)
            cont.append(dict(covariate=c, group=g, n=len(x), mean=x.mean(), sd=x.std(ddof=1), q05=np.quantile(x, 0.05),
                             q25=np.quantile(x, 0.25), median=np.median(x), q75=np.quantile(x, 0.75),
                             q95=np.quantile(x, 0.95), min=x.min(), max=x.max(), frac_gt_0p05=float(np.mean(x > 0.05))))
        ev = d[d.role == "outcome"]
        rho_ev, p_ev = stats.spearmanr(ev[c], ev.age)
        rho_all, p_all = stats.spearmanr(d[c], d.age)
        kw = stats.kruskal(*[d.loc[d.group == g, c] for g in R.GROUPS])
        lev = stats.levene(*[d.loc[d.group == g, c] for g in R.GROUPS], center="median")
        sd_pool = d[c].std(ddof=0)
        smd = (d.loc[d.group == "65-74", c].mean() - d.loc[d.group == "45-54", c].mean()) / sd_pool
        vr = d.loc[d.group == "65-74", c].var() / d.loc[d.group == "45-54", c].var()
        assoc.append(dict(covariate=f"{c} contamination score", type="continuous", spearman_age_evaluation=rho_ev,
                          p_spearman_evaluation=p_ev, spearman_age_all1200=rho_all, p_spearman_all1200=p_all,
                          p_kruskal_5groups=kw.pvalue, p_levene_5groups=lev.pvalue, smd_65_74_vs_45_54=smd,
                          variance_ratio_65_74_vs_45_54=vr))
    pd.DataFrame(cont).to_csv(R.TAB / "audit_contamination_by_group.csv", index=False)
    assoc = pd.DataFrame(assoc)
    assoc.to_csv(R.TAB / "audit_age_association.csv", index=False)

    # ------------------------------------------------ chip overlap
    tab = pd.crosstab(d.chip, d.group).reindex(columns=R.GROUPS, fill_value=0)
    ch = dict(n_chips=int(len(tab)), donors_per_chip_median=float(tab.sum(1).median()),
              chips_with_all_3_primary_groups=int((tab[R.PRIMARY_GROUPS] > 0).all(1).sum()),
              donors_on_chips_with_all_3_primary=int(tab.loc[(tab[R.PRIMARY_GROUPS] > 0).all(1)].sum().sum()),
              chips_with_all_5_groups=int((tab > 0).all(1).sum()),
              chips_without_REF=int((tab.REF == 0).sum()), chips_without_45_54=int((tab["45-54"] == 0).sum()),
              chips_without_65_74=int((tab["65-74"] == 0).sum()), chips_without_75plus=int((tab["75+"] == 0).sum()),
              chips_ge2_in_each_primary=int((tab[R.PRIMARY_GROUPS] >= 2).all(1).sum()),
              expected_REF_per_chip=float(R.EXPECTED_N["REF"] / len(tab)),
              expected_75plus_per_chip=float(R.EXPECTED_N["75+"] / len(tab)))
    tab.to_csv(R.TAB / "audit_chip_by_group.csv")
    summ["chip_overlap"] = ch
    summ["pooling"] = {k: {str(a): b for a, b in v.items()} for k, v in maps.items()}
    pd.DataFrame([dict(variable=k, original_level=str(a), pooled_level=b) for k, v in maps.items() for a, b in v.items()]
                 ).to_csv(R.TAB / "audit_pooling_map.csv", index=False)

    # sex coding consistency of race/gender/site codes
    sx = pd.crosstab(d.rgs, d.sex_inferred)
    summ["rgs_sex_discordant_donors"] = int(sx.min(axis=1).sum())
    summ["rgs_female_codes"] = [int(c) for c in sx.index if sx.loc[c, "F"] > sx.loc[c, "M"]]
    summ["rgs_male_codes"] = [int(c) for c in sx.index if sx.loc[c, "M"] > sx.loc[c, "F"]]

    # ------------------------------------------------ GEO health measures (not adjustment covariates)
    ex = d[["GSM", "group", "age"]].merge(geo_extra_fields(), on="GSM", how="left")
    extra = []
    for k in ("plaque", "cac"):
        for g in R.GROUPS:
            x = ex.loc[ex.group == g, k]
            extra.append(dict(field=k, group=g, n=len(x), n_missing=int(x.isna().sum()), median=float(x.median()),
                              mean=float(x.mean())))
        r_, p_ = stats.spearmanr(ex[k], ex.age, nan_policy="omit")
        extra.append(dict(field=k, group="all (Spearman with age)", n=int(ex[k].notna().sum()), n_missing=int(ex[k].isna().sum()),
                          median=float(r_), mean=float(p_)))
    pd.DataFrame(extra).to_csv(R.TAB / "audit_geo_health_fields_not_used.csv", index=False)

    # ------------------------------------------------ paired CD4 cohort
    co = pd.read_csv(R.A2 / "metadata/cohorts_with_ids.csv", dtype={"participant": str})
    pc = co[co.cohort == "paired"]
    pairs = pd.read_csv(R.BASE_PAIRS, dtype={"participant": str})
    pairs = pairs[pairs.matched]
    h = pd.read_csv(R.BASE_META, dtype={"participant": str})
    c4 = h[h.cell_type == "CD4"].set_index("participant")
    x = pc.merge(pairs[["participant", "genotype_verified", "same_age", "same_sex", "chip_mono", "chip_cd4"]],
                 on="participant", how="left", validate="1:1")
    x["group"] = np.where(x.role == "reference", "REF", x.age_band)
    cd4 = dict(n_pairs=int(len(x)), n_by_group=x.group.value_counts().to_dict(),
               all_genotype_verified=bool(x.genotype_verified.all()), all_same_age=bool(x.same_age.all()),
               all_same_sex=bool(x.same_sex.all()),
               chips_cd4=int(x.chip_cd4.nunique()), chips_mono=int(x.chip_mono.nunique()),
               shared_chips_cd4_mono=int(len(set(x.chip_cd4) & set(h[h.cell_type == "Monocyte"].chip))),
               R_pair_subset_of_R_mono=bool(set(pc[pc.role == "reference"].participant)
                                            <= set(co[(co.cohort == "monocyte") & (co.role == "reference")].participant)),
               paired_outcome_subset_of_monocyte_outcome=bool(set(pc[pc.role == "outcome"].participant)
                                                              <= set(co[(co.cohort == "monocyte") & (co.role == "outcome")].participant)),
               cd4_contamination_missing=int(c4.reindex(x.participant)[["bcell", "mono", "nkcell", "neutro"]].isna().sum().sum()))
    cd4rows = []
    for g in R.GROUPS:
        s = x[x.group == g]
        cc = c4.reindex(s.participant)
        cd4rows.append(dict(group=g, n=len(s), female=float(s.female.mean()) if len(s) else np.nan,
                            age_mean=float(s.age.mean()) if len(s) else np.nan,
                            **{f"cd4_{k}_mean": float(cc[k].mean()) if len(s) else np.nan for k in ("bcell", "mono", "nkcell", "neutro")}))
    pd.DataFrame(cd4rows).to_csv(R.TAB / "audit_cd4_paired_by_group.csv", index=False)
    summ["cd4_paired"] = cd4

    # ------------------------------------------------ monocyte group means of age and sex
    summ["age_by_group"] = d.groupby("group").age.agg(["mean", "min", "max"]).reindex(R.GROUPS).round(2).to_dict("index")
    summ["female_by_group"] = d.groupby("group").sex_inferred.apply(lambda s: float((s == "F").mean())).reindex(R.GROUPS).to_dict()
    summ["not_available"] = ["smoking", "CHIP (clonal haematopoiesis)", "age at blood draw (Exam 5)", "exam dates / Exam 1-5 interval",
                             "measured cell counts or flow-cytometric purity", "documented processing batch / date",
                             "race and site as separate variables (only the combined code)", "medication, BMI, CMV, inflammation"]
    (R.TAB / "audit_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    R.log_run("r00_covariate_audit", dict(n=len(d)))
    pd.set_option("display.width", 220)
    print(json.dumps(summ, indent=1, default=str)[:4000])
    print(assoc.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
