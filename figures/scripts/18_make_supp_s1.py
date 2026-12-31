#!/usr/bin/env python3
"""Supplementary Figure S1 — Complete directional-analysis sensitivity.

Panels:
  a: Reference-size halving invariance (full ref vs half ref across all 23 populations)
  b: Shared-probe and covariate-matching stability in GSE131989 immune subsets
  c: Assay residual noise check (frac_gain_low vs donor residual SD across immune populations)
  d: Paired shared-donor immune contrasts & negative controls (GSE131989, GSE87640),
     independent-cohort 450K-vs-EPIC comparisons (GSE222595; 0 shared donors across arrays),
     and independent cross-study cortex contrasts (GSE279509 vs GSE41826)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


def lineage_of(key: str) -> str:
    k = key.lower()
    if "cd14" in k:
        return "Monocyte"
    if any(x in k for x in ("cd4", "cd8")):
        return "T cell"
    if "cd19" in k:
        return "B cell"
    if any(x in k for x in ("neun", "neuron", "glia", "sox10")):
        return "Brain"
    if "subq" in k or "visc" in k:
        return "Adipocyte"
    return "Other"


def main() -> None:
    ddir = fs.RESULTS / "results" / "directional"
    arm_full = pd.read_csv(ddir / "scratchpad_hyp_e6_arm.csv")
    arm_half = pd.read_csv(ddir / "scratchpad_hyp_e6_arm_qhalf.csv")
    e6_fin = pd.read_csv(ddir / "scratchpad_hyp_e6_final.csv")
    e6_con = pd.read_csv(ddir / "scratchpad_hyp_e6_contrasts.csv")

    merged_q = arm_full[["key", "n_ref", "frac_gain_low", "frac_gain_low_se"]].merge(
        arm_half[["key", "n_ref", "frac_gain_low", "frac_gain_low_se"]],
        on="key", suffixes=("_full", "_half"),
    )
    merged_q["lineage"] = merged_q["key"].map(lineage_of)
    r_q, _ = pearsonr(merged_q["frac_gain_low_full"], merged_q["frac_gain_low_half"])
    max_diff_q = float(np.max(np.abs(merged_q["frac_gain_low_full"] - merged_q["frac_gain_low_half"])))

    # Panel b: GSE131989 full vs matched probes/covariates
    b_keys = [
        ("gse131989_cd14__CD14", None, "CD14+ Mono"),
        ("gse131989_leukocyte_replication__CD4Nv", "gse131989_leukocyte_replication__CD4Nv_MATCH", "CD4+ Naive"),
        ("gse131989_leukocyte_replication__CD4Mem", "gse131989_leukocyte_replication__CD4Mem_MATCH", "CD4+ Memory"),
        ("gse131989_leukocyte_replication__CD19", "gse131989_leukocyte_replication__CD19_MATCH", "CD19+ B cell"),
    ]
    e6_map = e6_fin.set_index("key")
    b_rows = []
    for k_raw, k_mat, lbl in b_keys:
        r0 = e6_map.loc[k_raw]
        row = {"cell": lbl, "fgl_full": float(r0["fgl"]), "se_full": float(r0["fgl_se"]),
               "fgl_match": np.nan, "se_match": np.nan}
        if k_mat is not None:
            r1 = e6_map.loc[k_mat]
            row["fgl_match"] = float(r1["fgl"])
            row["se_match"] = float(r1["fgl_se"])
        b_rows.append(row)
    df_b = pd.DataFrame(b_rows)

    # Panel c: Primary immune rows (non-_MATCH) from e6_final
    df_c = e6_fin[~e6_fin["key"].str.endswith("_MATCH")].copy().reset_index(drop=True)
    df_c["lineage"] = df_c["key"].map(lineage_of)
    rho_c, p_c = spearmanr(df_c["resid_sd"], df_c["fgl"])

    # Panel d: Paired shared-donor contrasts (GSE131989, GSE87640), independent-cohort GSE222595
    # 450K vs EPIC (0 shared donors; common 450K∩EPIC probes), and independent brain cross-study contrasts
    val_dir = fs.REPO / "final_validation" / "validated_results" / "cross_platform_and_directional"
    paired_df = pd.read_csv(val_dir / "directional_shared_donor_and_chemistry.csv")

    def _pget(ds: str, pa: str, pb: str, pset: str) -> pd.Series:
        sub = paired_df[
            (paired_df["dataset"] == ds)
            & (paired_df["pop_a"] == pa)
            & (paired_df["pop_b"] == pb)
            & (paired_df["probe_set"] == pset)
            & (paired_df["metric"] == "fgl")
        ]
        if len(sub) != 1:
            raise ValueError(f"Expected 1 row for {ds} {pa}->{pb} ({pset}), got {len(sub)}")
        return sub.iloc[0]

    d_specs = [
        ("GSE131989: CD4Nv−CD14 (paired)", _pget("GSE131989", "CD14", "CD4Nv", "common_450k_epic"), fs.COLORS["sys"], "paired"),
        ("GSE87640: CD4−CD14 (paired)", _pget("GSE87640", "CD14", "CD4", "common_450k_epic"), fs.COLORS["sys"], "paired"),
        ("GSE131989: CD4Mem−CD14 (paired)", _pget("GSE131989", "CD14", "CD4Mem", "common_450k_epic"), fs.COLORS["ent"], "paired"),
        ("GSE87640: CD8−CD14 (paired)", _pget("GSE87640", "CD14", "CD8", "common_450k_epic"), fs.COLORS["ent"], "paired"),
        ("GSE131989: CD4Nv−Mem (ctrl)", _pget("GSE131989", "CD4Mem", "CD4Nv", "common_450k_epic"), fs.COLORS["ctrl"], "paired"),
        ("GSE87640: CD8−CD4 (ctrl)", _pget("GSE87640", "CD4", "CD8", "common_450k_epic"), fs.COLORS["ctrl"], "paired"),
        ("GSE222595 SubQ: EPIC−450K (indep.)", _pget("GSE222595", "SubQ_450K", "SubQ_EPIC", "common_450k_epic"), fs.COLORS["disp"], "indep"),
        ("GSE222595 Visc: EPIC−450K (indep.)", _pget("GSE222595", "Visc_450K", "Visc_EPIC", "common_450k_epic"), fs.COLORS["disp"], "indep"),
    ]
    d_rows = []
    for lbl, r, col, mode in d_specs:
        d_rows.append({
            "label": lbl,
            "diff": float(r["diff"]),
            "se": float(r["se_primary"]),
            "ci_lo": float(r["ci_low"]),
            "ci_hi": float(r["ci_high"]),
            "z": float(r["z_primary"]),
            "n_shared": int(r["n_shared_slope"]),
            "mode": mode,
            "color": col,
        })
    # Brain independent cross-study disagreements from locked contrasts
    for ridx, lbl in [(9, "Brain Glia: 279509−41826 (indep.)"), (10, "Brain Neuron: 279509−41826 (indep.)")]:
        r = e6_con.loc[ridx]
        est, se = float(r["diff"]), float(r["se"])
        d_rows.append({
            "label": lbl,
            "diff": est,
            "se": se,
            "ci_lo": est - 1.96 * se,
            "ci_hi": est + 1.96 * se,
            "z": float(r["z"]),
            "n_shared": 0,
            "mode": "indep",
            "color": fs.COLORS["old"],
        })
    df_d = pd.DataFrame(d_rows)

    prov = fs.ProvenanceRecorder("Supplementary_Figure_S1")
    prov.save_source_data(merged_q, "a", "directional_ref_halving_23pops")
    prov.save_source_data(df_b, "b", "directional_gse131989_matched_probes")
    prov.save_source_data(df_c, "c", "directional_assay_resid_sd_check")
    prov.save_source_data(df_d.drop(columns=["color"]), "d", "directional_paired_and_independent_contrasts")

    prov.check("a", "n_populations_ref_halving", len(merged_q), 23, 0)
    prov.check("a", "ref_halving_pearson_r", float(r_q), 0.999, 0.002)
    prov.check("c", "resid_sd_spearman_rho", float(rho_c), 0.15, 0.03)
    prov.check("d", "gse222595_subq_common_450k_epic_diff", float(df_d.loc[6, "diff"]), -0.2002, 0.002)
    prov.check("d", "gse222595_visc_common_450k_epic_diff", float(df_d.loc[7, "diff"]), 0.1328, 0.002)

    lin_col = {
        "Monocyte": fs.COLORS["disp"],
        "T cell": fs.COLORS["sys"],
        "B cell": fs.COLORS["reprog"],
        "Brain": fs.COLORS["young"],
        "Adipocyte": fs.COLORS["ctrl"],
    }
    lin_mk = {"Monocyte": "s", "T cell": "o", "B cell": "^", "Brain": "D", "Adipocyte": "v"}

    fig = fs.figure_mm(180.0, 142.0)

    # Panel a: Reference-size halving invariance
    fs.panel_label(fig, "a", 2.0, 2.0, "Reference-size halving invariance (23 populations)")
    ax_a = fs.axes_mm(fig, 14.5, 11.5, 68.0, 50.0)
    fs.finish_axis(ax_a, grid_x=True, grid_y=True)
    ax_a.plot([0.32, 0.80], [0.32, 0.80], color=fs.COLORS["total"], lw=0.8, ls="--", zorder=1)
    for lin in ["Monocyte", "T cell", "B cell", "Brain", "Adipocyte"]:
        sub = merged_q[merged_q["lineage"] == lin]
        ax_a.scatter(sub["frac_gain_low_full"], sub["frac_gain_low_half"], s=24,
                     color=lin_col[lin], marker=lin_mk[lin], alpha=0.88, edgecolors="white",
                     linewidths=0.4, label=lin, zorder=3)
    ax_a.set_xlim(0.32, 0.80)
    ax_a.set_ylim(0.32, 0.80)
    ax_a.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax_a.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax_a.set_xlabel("Low-q gain fraction (full young ref.)", fontsize=6.4)
    ax_a.set_ylabel("Low-q gain fraction (half young ref.)", fontsize=6.4)
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)
    ax_a.text(0.335, 0.78, f"Pearson r = {r_q:.4f}\nMax |Δ| = {max_diff_q:.3f}",
              fontsize=6.1, color=fs.COLORS["ink"], fontweight="bold", ha="left", va="top")

    # Panel b: GSE131989 probe & covariate matching stability
    fs.panel_label(fig, "b", 92.0, 2.0, "Probe & covariate matching stability (GSE131989)")
    ax_b = fs.axes_mm(fig, 116.5, 14.5, 60.5, 47.0)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.50, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    ys_b = np.arange(len(df_b))
    for i, r in df_b.iterrows():
        lo0, hi0 = r["fgl_full"] - 1.96 * r["se_full"], r["fgl_full"] + 1.96 * r["se_full"]
        col = fs.COLORS["disp"] if i == 0 else (fs.COLORS["sys"] if i in (1, 2) else fs.COLORS["reprog"])
        y_off = 0.0 if pd.isna(r["fgl_match"]) else -0.15
        fs.point_ci(ax_b, r["fgl_full"], i + y_off, lo0, hi0, color=col, marker="o", horizontal=True, ms=3.8, filled=True)
        if not pd.isna(r["fgl_match"]):
            lo1, hi1 = r["fgl_match"] - 1.96 * r["se_match"], r["fgl_match"] + 1.96 * r["se_match"]
            fs.point_ci(ax_b, r["fgl_match"], i + 0.16, lo1, hi1, color=col, marker="s", horizontal=True, ms=3.5, filled=False)
    ax_b.plot([], [], "o", color=fs.COLORS["ink"], ms=3.6, label="Full probes")
    ax_b.plot([], [], "s", color=fs.COLORS["ink"], mfc="white", ms=3.5, label="CD14-matched probes/cov.")
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels(df_b["cell"].tolist(), fontsize=6.2)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.34, 0.88)
    ax_b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax_b.set_xlabel("Low-q gain fraction (95% CI)", fontsize=6.4)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.0,
                handletextpad=0.2, columnspacing=0.6, borderaxespad=0.0)

    # Panel c: Assay residual SD vs frac_gain_low
    fs.panel_label(fig, "c", 2.0, 72.0, "Assay residual SD does not explain lineage split")
    ax_c = fs.axes_mm(fig, 14.5, 81.5, 68.0, 50.0)
    fs.finish_axis(ax_c, grid_x=True, grid_y=True)
    ax_c.axhline(0.50, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    for _, r in df_c.iterrows():
        lin = r["lineage"]
        ax_c.errorbar(r["resid_sd"], r["fgl"], yerr=1.96 * r["fgl_se"],
                      fmt=lin_mk[lin], ms=4.2, color=lin_col[lin], ecolor=lin_col[lin],
                      elinewidth=0.85, capsize=1.5, zorder=3)
    ax_c.set_xlim(0.010, 0.036)
    ax_c.set_ylim(0.20, 0.92)
    ax_c.set_xticks([0.012, 0.018, 0.024, 0.030, 0.036])
    ax_c.set_yticks([0.25, 0.50, 0.75])
    ax_c.set_xlabel("Donor-level assay residual SD (β)", fontsize=6.4)
    ax_c.set_ylabel("Low-q gain fraction (95% CI)", fontsize=6.4)
    ax_c.text(0.0352, 0.89, f"n = {len(df_c)} immune pops.\nSpearman ρ = {rho_c:+.2f}\n(P = {p_c:.2f}; null)",
              fontsize=6.1, color=fs.COLORS["ink"], ha="right", va="top",
              bbox=dict(facecolor="white", edgecolor=fs.COLORS["grid"], pad=1.6, alpha=0.92))

    # Panel d: Paired immune contrasts, negative controls, independent 450K-vs-EPIC & brain contrasts
    fs.panel_label(fig, "d", 92.0, 72.0, "Paired immune vs independent platform & study contrasts")
    ax_d = fs.axes_mm(fig, 134.5, 81.5, 43.0, 50.0)
    fs.finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    ys_d = np.array([0.0, 0.85, 1.7, 2.55, 3.7, 4.55, 5.7, 6.55, 7.7, 8.55])
    ax_d.axhline(3.12, color=fs.COLORS["grid"], lw=0.7)
    ax_d.axhline(5.12, color=fs.COLORS["grid"], lw=0.7)
    ax_d.axhline(7.12, color=fs.COLORS["grid"], lw=0.7)

    for yi, r in df_d.iterrows():
        est, lo, hi = float(r["diff"]), float(r["ci_lo"]), float(r["ci_hi"])
        fs.point_ci(ax_d, est, ys_d[yi], lo, hi, color=r["color"], marker="o", horizontal=True, ms=3.3,
                    filled=(lo > 0 or hi < 0))
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels(df_d["label"].tolist(), fontsize=6.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.48, 0.46)
    ax_d.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax_d.set_xlabel("Δ low-q gain fraction (95% CI, 450K∩EPIC)", fontsize=6.2)

    panel_boxes = {
        "a": (0.0, 0.0, 90.0, 70.0),
        "b": (90.0, 0.0, 180.0, 70.0),
        "c": (0.0, 70.0, 90.0, 142.0),
        "d": (90.0, 70.0, 180.0, 142.0),
    }
    prov.panel("a", "Recovered from locked directional sensitivity", "Exploratory directional sensitivity (E6)",
               "23 sorted-cell populations", "results/directional/scratchpad_hyp_e6_arm*.csv",
               "plotting_code/18_make_supp_s1.py", "Low-q gain fraction invariance under 50% reference halving",
               "23 populations", "Populations", "Fraction", f"r={r_q:.4f}, max |diff|={max_diff_q:.3f}")
    prov.panel("b", "Recovered from locked directional sensitivity", "Exploratory directional sensitivity (E6)",
               "GSE131989 immune subsets", "results/directional/scratchpad_hyp_e6_final.csv",
               "plotting_code/18_make_supp_s1.py", "Stability of low-q gain fraction under CD14-matched probes & covariates",
               "4 immune populations (n=72-75)", "Biological donors", "Fraction", "95% bootstrap CI")
    prov.panel("c", "Recovered from locked directional sensitivity", "Exploratory directional sensitivity (E6)",
               "11 immune populations", "results/directional/scratchpad_hyp_e6_final.csv",
               "plotting_code/18_make_supp_s1.py", "Absence of association between assay residual SD and low-q gain fraction",
               "11 immune populations", "Populations", "Beta SD vs fraction", f"Spearman rho={rho_c:.2f}, P={p_c:.2f}")
    prov.panel("d", "Updated (paired cluster bootstrap on common 450K∩EPIC probes; GSE222595 independent cohorts)",
               "Exploratory directional sensitivity (E6 + val_02)",
               "Same-donor immune (GSE131989, GSE87640), independent-cohort 450K vs EPIC (GSE222595; 0 shared donors), and independent cortex cohorts",
               "final_validation/validated_results/cross_platform_and_directional/directional_shared_donor_and_chemistry.csv; results/directional/scratchpad_hyp_e6_contrasts.csv",
               "figures/scripts/18_make_supp_s1.py", "Paired within-study immune contrasts vs independent 450K-vs-EPIC & cross-study brain contrasts",
               "10 contrasts", "Paired donors (immune) / independent cohorts (adipocyte, brain)", "Delta fraction",
               "95% paired donor-cluster bootstrap CI (immune) / independent bootstrap CI (adipocyte, brain)")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Supplementary_Figure_S1"), "Supplementary_Figure_S1", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
