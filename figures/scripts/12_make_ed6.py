#!/usr/bin/env python3
"""Extended Data Figure 6 — Joint molecular organization on single DNA molecules & single cells.

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


def verify_binary_raster_entropy(mat: np.ndarray) -> tuple[float, float, float]:
    """Compute exact plug-in H_joint, S_marg, and TC directly from an (N_cells, k_cpgs) binary matrix."""
    n, k = mat.shape
    p_marg = mat.mean(axis=0)
    s_marg = float(fs.Hb(p_marg).sum())
    pats, cnts = np.unique(mat, axis=0, return_counts=True)
    probs = cnts / float(n)
    h_joint = float(-np.sum(probs * np.log2(probs)))
    tc = s_marg - h_joint
    return h_joint, s_marg, tc


def main() -> None:
    loy = pd.read_csv(fs.RESULTS / "results" / "single_molecule" / "ITOA_Loyfer_v4_Five_CpG_Slopes.csv")
    ex = json.loads((fs.RESULTS / "results" / "single_molecule" / "gse158067_scrrbs_r1" / "r2_exemplar.json").read_text())
    r1 = pd.read_csv(fs.RESULTS / "results" / "single_molecule" / "gse158067_scrrbs_r1" / "r1_contrasts_own.csv")

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_6")

    # Verify exact H_joint & TC of Stream 1 (GSE158067 scRRBS 15x5 rasters) independently!
    mat_act = np.array(ex["active_block_matrix"])
    mat_prc = np.array(ex["polycomb_block_matrix"])
    ab, pb = ex["active_block"], ex["polycomb_block"]
    hj_a, sm_a, tc_a = verify_binary_raster_entropy(mat_act)
    hj_p, sm_p, tc_p = verify_binary_raster_entropy(mat_prc)
    prov.check("a", "scRRBS_active_H_joint_exact", hj_a, float(ab["H_joint_plugin"]), 1e-6)
    prov.check("a", "scRRBS_active_TC_exact", tc_a, float(ab["TC_plugin"]), 1e-6)
    prov.check("a", "scRRBS_polycomb_H_joint_exact", hj_p, float(pb["H_joint_plugin"]), 1e-6)
    prov.check("a", "scRRBS_polycomb_TC_exact", tc_p, float(pb["TC_plugin"]), 1e-6)

    prov.save_source_data(pd.DataFrame([
        {"stream": "1_scRRBS_exemplar", "state": "1_TssA", "n_cells": mat_act.shape[0], "n_cpg": mat_act.shape[1],
         "mean_beta": float(ab["mean_beta"]), "H_joint_plugin": hj_a, "S_marg_plugin": sm_a, "TC_plugin": tc_a},
        {"stream": "1_scRRBS_exemplar", "state": "13_ReprPC", "n_cells": mat_prc.shape[0], "n_cpg": mat_prc.shape[1],
         "mean_beta": float(pb["mean_beta"]), "H_joint_plugin": hj_p, "S_marg_plugin": sm_p, "TC_plugin": tc_p},
    ]), "a", "scrrbs_exemplar_raster_metrics")

    # Stream 2: Loyfer WGBS 5-CpG joint distributions (s04.log)
    loci_rows = [
        {"locus": "SGCE (1_TssA, Y)", "state": "Active", "H_joint": 1.6394, "TC": 3.2415, "S_marg": 4.8808, "null_TC": 0.6931},
        {"locus": "SGCE (1_TssA, O)", "state": "Active", "H_joint": 1.6028, "TC": 3.3830, "S_marg": 4.9859, "null_TC": 0.7214},
        {"locus": "B4GALNT1 (ReprPC, Y)", "state": "Polycomb", "H_joint": 4.0778, "TC": 0.8797, "S_marg": 4.9575, "null_TC": 0.7096},
        {"locus": "B4GALNT1 (ReprPC, O)", "state": "Polycomb", "H_joint": 4.2653, "TC": 0.6092, "S_marg": 4.8745, "null_TC": 0.6956},
        {"locus": "1_TssA (10-lin. mean)", "state": "Active", "H_joint": 2.1108, "TC": 0.9289, "S_marg": 3.0397, "null_TC": np.nan},
        {"locus": "13_ReprPC (10-lin. mean)", "state": "Polycomb", "H_joint": 2.5249, "TC": 0.6236, "S_marg": 3.1485, "null_TC": np.nan},
    ]
    df_b = pd.DataFrame(loci_rows)
    prov.save_source_data(df_b, "b", "loyfer_wgbs_joint_entropy_and_tc")
    prov.save_source_data(loy, "c", "loyfer_wgbs_10lineage_5cpg_slopes")

    depth_rows = [
        {"depth": 32, "SGCE_TC": 3.2415, "SGCE_sd": 0.0000, "B4G_TC": 0.8797, "B4G_sd": 0.0000, "null_TC": 0.6891},
        {"depth": 24, "SGCE_TC": 3.2586, "SGCE_sd": 0.1718, "B4G_TC": 1.0572, "B4G_sd": 0.1207, "null_TC": 0.9172},
        {"depth": 16, "SGCE_TC": 3.2943, "SGCE_sd": 0.2944, "B4G_TC": 1.3303, "B4G_sd": 0.1955, "null_TC": 1.2372},
        {"depth": 8,  "SGCE_TC": 3.2250, "SGCE_sd": 0.5684, "B4G_TC": 1.8195, "B4G_sd": 0.3237, "null_TC": 1.7827},
    ]
    df_d = pd.DataFrame(depth_rows)
    prov.save_source_data(df_d, "d", "loyfer_wgbs_depth_downsampling_TC")
    prov.save_source_data(r1, "d", "scrrbs_gse158067_grassberger_contrasts")

    loy_ver = pd.read_csv(fs.RESULTS / "results" / "single_molecule" / "loyfer_wgb_readlevel_verified_summary.csv")
    sgce_row = df_b[df_b["locus"] == "SGCE (1_TssA, Y)"].iloc[0]
    tssa_row = df_b[df_b["locus"] == "1_TssA (10-lin. mean)"].iloc[0]
    pc_row = df_b[df_b["locus"] == "13_ReprPC (10-lin. mean)"].iloc[0]
    ver_hj = float(loy_ver[(loy_ver["comparison"] == "Polycomb_minus_Active_level_10lineages") & (loy_ver["metric"] == "H_joint")]["estimate"].iloc[0])
    ver_sgce = float(loy_ver[loy_ver["comparison"] == "SGCE_active_promoter_32reads_young"]["estimate"].iloc[0])
    prov.check("b", "SGCE_identity_S_equals_H_plus_TC", float(sgce_row["H_joint"] + sgce_row["TC"]), float(sgce_row["S_marg"]), 0.001)
    prov.check("b", "SGCE_TC_matches_verified_csv", float(sgce_row["TC"]), ver_sgce, 0.001)
    prov.check("b", "ReprPC_minus_TssA_Hjoint_vs_verified_csv", float(pc_row["H_joint"] - tssa_row["H_joint"]), ver_hj, 0.001)
    prov.check("c", "all_10_lineages_positive_contrast", int((loy["polycomb_minus_active_slope_bits_per_block_per_decade"] > 0).sum()), 10, 0)

    fig = fs.figure_mm(180.0, 138.0)

    # Panel a: Stream 1 — Illustrative scRRBS 15x5 rasters
    fs.panel_label(fig, "a", 2.0, 2.0, "Stream 1: Observed 5-CpG single-cell rasters (GSE158067 scRRBS)")
    ax_a1 = fs.axes_mm(fig, 13.0, 13.5, 22.0, 44.0)
    ax_a2 = fs.axes_mm(fig, 52.0, 13.5, 22.0, 44.0)

    for ax, mat, title, sub_txt, edge_col in [
        (ax_a1, mat_act, "Active promoter (1_TssA)", f"μ={ab['mean_beta']:.2f}, H_j={hj_a:.2f}, TC={tc_a:.2f}", fs.COLORS["sys"]),
        (ax_a2, mat_prc, "Polycomb (13_ReprPC)", f"μ={pb['mean_beta']:.2f}, H_j={hj_p:.2f}, TC={tc_p:.2f}", fs.COLORS["disp"]),
    ]:
        ax.set_xlim(-0.7, 4.7)
        ax.set_ylim(-0.7, 14.7)
        for row_i in range(mat.shape[0]):
            ax.plot([0, 4], [row_i, row_i], color="#DDDDDD", lw=0.6, zorder=1)
            for col_j in range(mat.shape[1]):
                st = int(mat[row_i, col_j])
                ax.add_patch(mpatches.Circle((col_j, row_i), 0.34, facecolor=edge_col if st else "white",
                                             edgecolor=edge_col, lw=0.7, zorder=3))
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xticklabels(["C1", "C2", "C3", "C4", "C5"], fontsize=6.0)
        ax.set_yticks([0, 7, 14])
        ax.set_yticklabels(["Cell 1", "Cell 8", "Cell 15"], fontsize=6.0)
        fs.finish_axis(ax)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=6.4, color=edge_col, fontweight="bold", pad=2.5)
        ax.set_xlabel(sub_txt, fontsize=6.0, color=fs.COLORS["muted"], labelpad=2)
    ax_a2.set_yticklabels([])

    # Panel b: Stream 2 — Loyfer WGBS cross-sectional chromatin differences
    fs.panel_label(fig, "b", 93.0, 2.0, r"Stream 2: Loyfer WGBS cross-sectional ($\Sigma H_j = H_j + \mathrm{TC}$)")
    ax_b = fs.axes_mm(fig, 127.0, 13.0, 50.0, 45.5)
    fs.finish_axis(ax_b, grid_x=True)

    ys_b = np.array([0.0, 0.9, 1.9, 2.8, 4.1, 5.0])
    ax_b.axhline(3.45, color=fs.COLORS["grid"], lw=0.8)
    for i, r in df_b.iterrows():
        y = ys_b[i]
        ax_b.barh(y, r["H_joint"], height=0.62, color=fs.COLORS["ent"], label=r"Joint entropy $H_{\mathrm{joint}}$" if i == 0 else None, zorder=3)
        ax_b.barh(y, r["TC"], left=r["H_joint"], height=0.62, color=fs.COLORS["sys"], label="Total correlation TC" if i == 0 else None, zorder=3)
        ax_b.text(r["S_marg"] + 0.08, y, f"{r['S_marg']:.2f}", fontsize=6.0, color=fs.COLORS["total"], va="center")
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels(df_b["locus"].tolist(), fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 5.75)
    ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_xlabel("Bits per 5-CpG block (45 WGBS samples)", fontsize=6.4)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False, fontsize=6.0, borderaxespad=0.0)
    ax_b.text(5.65, 4.55, "Cross-sect.:\n+0.41 H_j,\n−0.31 TC\nP=0.002", fontsize=6.0,
              color=fs.COLORS["muted"], ha="right", va="center")

    # Panel c: Stream 2 — Loyfer WGBS age slopes (explicitly note TC age slope P=0.92 unresolved!)
    fs.panel_label(fig, "c", 2.0, 69.0, "Stream 2: Loyfer WGBS age slopes (10 purified lineages)")
    ax_c = fs.axes_mm(fig, 36.5, 79.0, 52.0, 48.0)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    loy_s = loy.sort_values("polycomb_minus_active_slope_bits_per_block_per_decade", ascending=False).reset_index(drop=True)
    for i, r in loy_s.iterrows():
        p_sl, a_sl = r["polycomb_slope_bits_per_block_per_decade"], r["active_promoter_slope_bits_per_block_per_decade"]
        is_liv = bool(r["lab_batch_age_confounded"])
        ax_c.hlines(i, min(a_sl, p_sl), max(a_sl, p_sl), color="#CCCCCC", lw=1.2, zorder=2)
        ax_c.plot(a_sl, i, "s", ms=3.5, mfc="white" if is_liv else fs.COLORS["sys"], mec=fs.COLORS["sys"], mew=0.8,
                  zorder=3, label="Active (1_TssA)" if i == 1 else None)
        ax_c.plot(p_sl, i, "o", ms=3.8, mfc="white" if is_liv else fs.COLORS["disp"], mec=fs.COLORS["disp"], mew=0.8,
                  zorder=4, label="Polycomb (13_ReprPC)" if i == 1 else None)

    short_ct = {
        "Liver-Hepatocytes": "Liver-Hep. (batch*)", "Blood-T-Eff-CD8": "Blood CD8+ T eff.",
        "Blood-T-CenMem-CD4": "Blood CD4+ T CM", "Blood-T-EffMem-CD4": "Blood CD4+ T EM",
        "Heart-Fibroblasts": "Heart fibroblasts", "WBC": "WBC (n=12)",
        "Oligodendrocytes": "Oligodendrocytes", "Lung-Alveolar-Epithelium": "Lung alv. epith.",
        "Cortex-Neuron": "Cortex neuron", "Lung-Alveolar-Endothelium": "Lung alv. endoth.",
    }
    ax_c.set_yticks(np.arange(len(loy_s)))
    ax_c.set_yticklabels([short_ct.get(c, c) for c in loy_s["cell_type"]], fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.035, 0.105)
    ax_c.set_xticks([-0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax_c.set_xlabel(r"$H_{\mathrm{joint}}$ age slope (bits/block/decade)", fontsize=6.4)
    ax_c.legend(loc="lower right", frameon=False, fontsize=6.0, borderaxespad=0.25)
    ax_c.text(0.102, 1.8, "H_j: 10/10 PcG>Act\n(P=0.002; 7/7 P=0.016)\nTC age slope: P=0.92\n(loss NOT established)",
              fontsize=6.0, color=fs.COLORS["disp"], ha="right", va="top", linespacing=1.12)

    # Panel d: Stream 2 depth sensitivity (d1) + Stream 3 independent scRRBS validation (d2)
    fs.panel_label(fig, "d", 93.0, 69.0, "Stream 2 depth check & Stream 3 scRRBS validation")
    ax_d1 = fs.axes_mm(fig, 105.0, 79.0, 32.0, 48.0)
    ax_d2 = fs.axes_mm(fig, 152.5, 79.0, 25.0, 48.0)
    fs.finish_axis(ax_d1, grid_y=True)
    fs.finish_axis(ax_d2, grid_y=True)

    ds = df_d["depth"].to_numpy()
    ax_d1.errorbar(ds, df_d["SGCE_TC"], yerr=df_d["SGCE_sd"], fmt="o-", color=fs.COLORS["sys"], lw=1.25, ms=3.8, capsize=2, label="SGCE (1_TssA)")
    ax_d1.errorbar(ds, df_d["B4G_TC"], yerr=df_d["B4G_sd"], fmt="s-", color=fs.COLORS["disp"], lw=1.25, ms=3.8, capsize=2, label="B4GALNT1 (PRC2)")
    ax_d1.plot(ds, df_d["null_TC"], "^:", color=fs.COLORS["ctrl"], lw=1.0, ms=3.4, label="Indep. null")
    ax_d1.invert_xaxis()
    ax_d1.set_xticks([32, 24, 16, 8])
    ax_d1.set_ylim(0, 4.1)
    ax_d1.set_xlabel("WGBS reads / block", fontsize=6.3)
    ax_d1.set_ylabel("Total correlation TC (bits)", fontsize=6.3)
    ax_d1.set_title("Loyfer WGBS depth", fontsize=6.2, pad=2)
    ax_d1.legend(loc="lower left", frameon=False, fontsize=6.0, handlelength=1.3, borderaxespad=0.2)

    ax_d2.axhline(0.0, color=fs.COLORS["total"], lw=0.7, ls="--", zorder=0)
    sub_r1 = r1[(r1["contrast"] == "ReprPC_minus_1_TssA") & (r1["estimator"] == "grassberger")].set_index("quantity")
    for xi, (qkey, col) in enumerate([("H_joint", fs.COLORS["ent"]), ("S_marg", fs.COLORS["total"]), ("TC", fs.COLORS["sys"])]):
        row = sub_r1.loc[qkey]
        fs.point_ci(ax_d2, xi, float(row["diff"]), float(row["ci_low"]), float(row["ci_high"]), color=col, marker="D", ms=4.0)
    ax_d2.set_xlim(-0.55, 2.55)
    ax_d2.set_ylim(-0.6, 3.0)
    ax_d2.set_xticks([0, 1, 2])
    ax_d2.set_xticklabels([r"$\Delta H_j$", r"$\Delta\Sigma H$", r"$\Delta$TC"], fontsize=6.0)
    ax_d2.set_ylabel("scRRBS ReprPC − TssA (bits)", fontsize=6.2, labelpad=1)
    ax_d2.set_title("Stream 3: scRRBS", fontsize=6.2, pad=2)
    ax_d2.text(0.0, 2.65, "P=0.026", fontsize=6.0, color=fs.COLORS["ent"], fontweight="bold", ha="center")

    panel_boxes = {
        "a": (0.0, 0.0, 91.0, 67.0),
        "b": (91.0, 0.0, 180.0, 67.0),
        "c": (0.0, 67.0, 91.0, 138.0),
        "d": (91.0, 67.0, 180.0, 138.0),
    }
    prov.panel("a", "Revised (Stream 1 isolated; exact H_joint & TC independently verified from 15x5 matrices)",
               "Single-cell RRBS exemplar patterns (GSE158067)", "Human scRRBS 5-CpG blocks",
               "results/single_molecule/gse158067_scrrbs_r1/r2_exemplar.json",
               "plotting_code/12_make_ed6.py", "Observed 15x5 binary rasters & exact plug-in H_joint / TC",
               "15 cells x 5 CpGs", "Single cells", "Binary state / bits", "Exact")
    prov.panel("b", "Revised (Stream 2 cross-sectional chromatin contrasts explicitly labeled)",
               "Loyfer WGBS joint organization (Stage 4)", "45 WGBS samples across 10 human cell lineages",
               "results/itoa_framework_final/logs/s04.log", "plotting_code/12_make_ed6.py",
               "Cross-sectional H_joint, TC, Sigma H", "45 WGBS donors", "Biological donors", "Bits per 5-CpG block", "Exact sign-flip P=0.002")
    prov.panel("c", "Revised (explicitly notes TC age slope P=0.92; age-associated TC loss NOT established)",
               "Loyfer WGBS aging slopes", "10 purified human cell lineages",
               "results/single_molecule/ITOA_Loyfer_v4_Five_CpG_Slopes.csv",
               "plotting_code/12_make_ed6.py", "Per-decade H_joint slopes in Polycomb vs active promoters",
               "10 lineages", "Cell lineages", "Bits/block/decade", "Exact sign-flip P=0.002 (TC age slope P=0.92)")
    prov.panel("d", "Revised (Stream 2 WGBS depth vs Stream 3 independent scRRBS Grassberger validation separated)",
               "Depth downsampling & independent scRRBS validation", "Loyfer WGBS & GSE158067 scRRBS",
               "results/itoa_framework_final/logs/s04.log; r1_contrasts_own.csv", "plotting_code/12_make_ed6.py",
               "WGBS TC vs depth (d=32..8) & scRRBS Grassberger ReprPC minus 1_TssA contrasts",
               "d=32..8 reads; 7 ReprPC vs 9 TssA blocks", "Reads / genomic blocks", "Bits", "SD / 95% block bootstrap CI")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_6"), "Extended_Data_Figure_6", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
