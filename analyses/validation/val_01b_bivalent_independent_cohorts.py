#!/usr/bin/env python3
"""Independent-cohort replication of ESC-bivalent (BIV_ESC) and own-bivalent within-donor entropy slopes."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ITOA_DATA_ROOT", str(REPO.parent / "itoa" / "data")))
OUT_DIR = REPO / "final_validation/validated_results/mesa_and_bivalent_robustness"
sys.path.insert(0, str(REPO / "src"))
os.environ["ITOA_REPO_ROOT"] = str(REPO)
os.environ["ITOA_DATA_ROOT"] = str(DATA_ROOT)

from itoa.data import Dataset  # noqa: E402
from itoa.statistics.category_aging import bh  # noqa: E402


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z450 = pd.read_csv(DATA_ROOT / "annotations/infinium/HM450.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    zepic = pd.read_csv(DATA_ROOT / "annotations/infinium/EPIC.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    all_bad = set(z450.loc[z450["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"]) | \
              set(zepic.loc[zepic["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])

    remc450 = pd.read_csv(DATA_ROOT / "prc2_identity/zhou/HM450.hg19.REMC.chromHMM.tsv.gz", sep="\t", usecols=["probeID", "E003", "E008"], dtype=str).drop_duplicates("probeID").set_index("probeID")
    remcepic = pd.read_csv(DATA_ROOT / "prc2_identity/zhou/EPIC.hg19.REMC.chromHMM.tsv.gz", sep="\t", usecols=["probeID", "E003", "E008"], dtype=str).drop_duplicates("probeID").set_index("probeID")
    biv_states = ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]
    biv_esc = set(remc450.index[remc450["E003"].isin(biv_states) | remc450["E008"].isin(biv_states)]) | \
              set(remcepic.index[remcepic["E003"].isin(biv_states) | remcepic["E008"].isin(biv_states)])

    indep_pops = [
        ("GSE131989", "CD14"), ("GSE131989", "CD4Nv"), ("GSE131989", "CD4Mem"), ("GSE131989", "CD19"),
        ("GSE87640", "CD14"), ("GSE87640", "CD4"), ("GSE87640", "CD8"),
        ("GSE201752", "CD14"), ("GSE59065", "CD4"), ("GSE59065", "CD8"),
        ("GSE137593", "CD4"), ("GSE137594", "CD19"),
        ("GSE279509", "NeuNPos"), ("GSE279509", "Sox10Pos"),
        ("GSE222595", "SubQ_450K"), ("GSE222595", "SubQ_EPIC"), ("GSE222595", "Visc_450K"), ("GSE222595", "Visc_EPIC"),
    ]
    rows = []
    for ds_id, pop in indep_pops:
        ds = Dataset.from_recipe(ds_id, population=pop)
        pr = ds.features.index.astype(str).to_numpy()
        keep_p = np.array([p.startswith("cg") and (p not in all_bad) for p in pr], dtype=bool)
        B = np.asarray(ds.beta[:, keep_p], dtype=np.float64)
        pr_k = pr[keep_p]
        ok_p = np.isfinite(B).all(axis=0)
        B = B[:, ok_p]
        pr_k = pr_k[ok_p]
        is_biv = np.array([p in biv_esc for p in pr_k], dtype=bool)
        age_col = ds.time_variable if ds.time_variable in ds.samples.columns else "age"
        age_v = pd.to_numeric(ds.samples[age_col], errors="coerce").to_numpy(float)
        ok_s = np.isfinite(age_v)
        B = B[ok_s]
        age_v = age_v[ok_s]
        tau = (age_v - age_v.mean()) / 10.0
        H_all = binary_entropy(B).mean(axis=1)
        H_biv = binary_entropy(B[:, is_biv]).mean(axis=1)
        H_exc = H_biv - H_all
        X = sm.add_constant(tau)
        for mname, yv in [("ALL", H_all), ("BIV_ESC", H_biv), ("BIV_ESC_minus_ALL", H_exc)]:
            fit = sm.OLS(yv, X).fit(cov_type="HC3")
            sl = float(fit.params[1]) * 1e3
            se = float(fit.bse[1]) * 1e3
            p = float(fit.pvalues[1])
            rows.append({
                "dataset": ds_id, "population": pop, "n_donors": int(len(age_v)),
                "age_range": f"{age_v.min():.0f}-{age_v.max():.0f}",
                "n_cpg_all": int(len(pr_k)), "n_cpg_biv": int(is_biv.sum()),
                "region": mname, "slope_1e3_per_dec": sl, "se_hc3_1e3": se,
                "ci_lo_1e3": sl - 1.96 * se, "ci_hi_1e3": sl + 1.96 * se, "p_hc3": p,
            })
        print(f"  {ds_id} {pop:10s} (n={len(age_v):3d}): ALL={rows[-3]['slope_1e3_per_dec']:+.2f}, BIV_ESC={rows[-2]['slope_1e3_per_dec']:+.2f}±{rows[-2]['se_hc3_1e3']:.2f} (p={rows[-2]['p_hc3']:.3g}), EXC={rows[-1]['slope_1e3_per_dec']:+.2f} (p={rows[-1]['p_hc3']:.3g})", flush=True)

    df = pd.DataFrame(rows)
    df["p_bh_within_region"] = np.nan
    for reg, grp in df.groupby("region"):
        df.loc[grp.index, "p_bh_within_region"] = bh(grp["p_hc3"].to_numpy())
    df.to_csv(OUT_DIR / "bivalent_entropy_independent_cohorts_verified.csv", index=False)

    biv = df[df["region"] == "BIV_ESC"]
    exc = df[df["region"] == "BIV_ESC_minus_ALL"]
    summ = {
        "n_populations": int(len(biv)),
        "BIV_ESC_raw": {
            "n_pos": int((biv["slope_1e3_per_dec"] > 0).sum()),
            "n_pos_p_lt_005": int(((biv["slope_1e3_per_dec"] > 0) & (biv["p_hc3"] < 0.05)).sum()),
            "n_pos_bh_lt_005": int(((biv["slope_1e3_per_dec"] > 0) & (biv["p_bh_within_region"] < 0.05)).sum()),
            "n_neg_p_lt_005": int(((biv["slope_1e3_per_dec"] < 0) & (biv["p_hc3"] < 0.05)).sum()),
            "median_slope_1e3": float(biv["slope_1e3_per_dec"].median()),
        },
        "BIV_ESC_minus_ALL": {
            "n_pos": int((exc["slope_1e3_per_dec"] > 0).sum()),
            "n_pos_p_lt_005": int(((exc["slope_1e3_per_dec"] > 0) & (exc["p_hc3"] < 0.05)).sum()),
            "n_pos_bh_lt_005": int(((exc["slope_1e3_per_dec"] > 0) & (exc["p_bh_within_region"] < 0.05)).sum()),
            "n_neg_p_lt_005": int(((exc["slope_1e3_per_dec"] < 0) & (exc["p_hc3"] < 0.05)).sum()),
            "median_slope_1e3": float(exc["slope_1e3_per_dec"].median()),
        },
    }
    (OUT_DIR / "bivalent_entropy_independent_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print("\n=== INDEPENDENT BIVALENT ENTROPY SUMMARY ===")
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
