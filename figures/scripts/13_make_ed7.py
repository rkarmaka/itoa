#!/usr/bin/env python3
"""Extended Data Figure 7 — Developmental remodeling as biological calibration.

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


def main() -> None:
    dev_dir = fs.RESULTS / "results" / "development"
    hdev = pd.read_csv(dev_dir / "human_developmental_master_stage_decomposition.csv")
    h_all = hdev[hdev["region"] == "All"].copy()
    mouse = pd.read_csv(dev_dir / "mouse_embryo_archived" / "mouse_embryo_verified_summary.csv")
    rev_satb = pd.read_csv(dev_dir / "gse289184_satb2_v1" / "reference_reversal.csv")
    rev_satb = rev_satb[rev_satb["region"] == "All"].copy()
    rev_cd4 = pd.read_csv(dev_dir / "gse288076_cd4nv_v1" / "reference_reversal.csv")
    rev_cd4 = rev_cd4[rev_cd4["region"] == "All"].copy()

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_7")
    prov.save_source_data(mouse, "a", "mouse_embryo_summary")
    prov.save_source_data(h_all[h_all["dev_id"].isin(["gse289184_satb2_v1", "gse288076_cd4nv_v1"])], "b", "human_cortex_and_cd4nv_development")
    prov.save_source_data(h_all[h_all["dataset"] == "GSE159526"], "c", "human_placenta_development")
    prov.save_source_data(pd.concat([rev_satb.assign(study="GSE289184_SATB2"), rev_cd4.assign(study="GSE288076_CD4Nv")]), "d", "forward_vs_reversed_reference")

    sat_df = h_all[h_all["dev_id"] == "gse289184_satb2_v1"].sort_values("stage_rank")
    sat_early, sat_child = sat_df.iloc[0], sat_df.iloc[-1]
    sat_delta_share = 100.0 * (float(sat_child["Bc"]) - float(sat_early["Bc"])) / (float(sat_child["D"]) - float(sat_early["D"]))

    cd4_df = h_all[h_all["dev_id"] == "gse288076_cd4nv_v1"].sort_values("stage_rank")
    cd4_yad = cd4_df[cd4_df["stage"].str.contains("Younger", case=False)].iloc[0]
    cd4_old = cd4_df[cd4_df["stage"].str.contains("Older", case=False)].iloc[0]

    prov.check("a", "GSE84235_ICM_Epiblast_D", float(mouse.loc[0, "value"]), 0.2803, 0.001)
    prov.check("b", "SATB2_child_endpoint_sys_pct", float(sat_child["systematic_share_bc"]) * 100, 68.02, 0.1)
    prov.check("b", "SATB2_child_delta_sys_pct", sat_delta_share, 80.7, 0.8)
    prov.check("b", "CD4Nv_younger_adult_endpoint_sys_pct", float(cd4_yad["systematic_share_bc"]) * 100, 74.9, 0.4)
    prov.check("b", "CD4Nv_older_adult_endpoint_sys_pct", float(cd4_old["systematic_share_bc"]) * 100, 79.54, 0.1)

    fig = fs.figure_mm(180.0, 140.0)

    # Panel a
    fs.panel_label(fig, "a", 2.0, 2.0, "Mouse embryonic remodeling (99.2% systematic)")
    ax_a1 = fs.axes_mm(fig, 14.0, 11.5, 31.0, 47.0)
    ax_a2 = fs.axes_mm(fig, 54.0, 11.5, 34.0, 47.0)
    fs.finish_axis(ax_a1, grid_y=True)
    fs.finish_axis(ax_a2, grid_y=True)

    ax_a1.bar([0], [0.2781], width=0.5, color=fs.COLORS["sys"], label="Systematic (B)", zorder=3)
    ax_a1.bar([0], [0.0022], bottom=[0.2781], width=0.5, color=fs.COLORS["disp"], label="Dispersion (N)", zorder=3)
    ax_a1.text(0, 0.14, "99.2%\nsys.", fontsize=6.2, color="white", fontweight="bold", ha="center", va="center")
    ax_a1.text(0, 0.285, "D = 0.280 β²\n(E KL=1.12 b)", fontsize=6.0, color=fs.COLORS["ink"], ha="center", va="bottom")
    ax_a1.set_xlim(-0.6, 0.6)
    ax_a1.set_ylim(0, 0.425)
    ax_a1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_a1.set_xticks([0])
    ax_a1.set_xticklabels(["GSE84235\nICM→Epi"], fontsize=6.0)
    ax_a1.set_ylabel(r"Departure $D$ ($\beta^2$)", fontsize=6.4)
    ax_a1.legend(loc="upper center", frameon=False, fontsize=6.0, handlelength=0.9, borderaxespad=0.15)

    ax_a2.plot([0, 1], [0.076, 0.294], "o-", color=fs.COLORS["sys"], lw=1.4, ms=4.5, label="Ref = E4.5 (fwd)")
    ax_a2.plot([0, 1], [0.242, 0.027], "s--", color=fs.COLORS["reprog"], lw=1.4, ms=4.5, label="Ref = E7.5 (rev)")
    ax_a2.set_xlim(-0.25, 1.25)
    ax_a2.set_ylim(0, 0.355)
    ax_a2.set_xticks([0, 1])
    ax_a2.set_xticklabels(["E4.5", "E7.5"], fontsize=6.2)
    ax_a2.set_xlabel("GSE121708 stage (275 cells)", fontsize=6.2)
    ax_a2.set_ylabel(r"Ref-split MSE ($\beta^2$)", fontsize=6.2, labelpad=1)
    ax_a2.legend(loc="upper center", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.2)

    # Panel b: Explicitly distinguishes endpoint fraction vs share of increase (68% vs 81%) & YAd (75%) vs OAd (80%)
    fs.panel_label(fig, "b", 94.5, 2.0, "Human neuronal & naive CD4+ T-cell maturation")
    ax_b1 = fs.axes_mm(fig, 106.5, 11.5, 31.0, 47.0)
    ax_b2 = fs.axes_mm(fig, 145.5, 11.5, 32.0, 47.0)
    fs.finish_axis(ax_b1, grid_y=True)
    fs.finish_axis(ax_b2, grid_y=True)

    xs1 = np.arange(len(sat_df))
    ax_b1.bar(xs1, sat_df["Bc"] * 1e3, width=0.58, color=fs.COLORS["sys"], label=r"$B_c$ (sys.)", zorder=3)
    ax_b1.bar(xs1, sat_df["s2"] * 1e3, bottom=sat_df["Bc"] * 1e3, width=0.58, color=fs.COLORS["disp"], label=r"$s^2$ (disp.)", zorder=3)
    ax_b1.set_xticks(xs1)
    ax_b1.set_xticklabels(["Early\npren.", "Mid\nfetal", "Infant", "Child"], fontsize=6.0)
    ax_b1.set_ylim(0, 31)
    ax_b1.set_ylabel(r"Departure ($10^{-3}\,\beta^2$)", fontsize=6.3)
    ax_b1.set_title("GSE289184 SATB2+ (n=44)", fontsize=6.2, pad=2)
    ax_b1.text(2.95, 25.0, "Endpt: 68%\nΔD: 81%", fontsize=6.0, color=fs.COLORS["sys"],
               fontweight="bold", ha="right", va="bottom", linespacing=1.1)
    ax_b1.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=0.9, borderaxespad=0.2)

    xs2 = np.arange(len(cd4_df))
    ax_b2.bar(xs2, cd4_df["Bc"] * 1e3, width=0.60, color=fs.COLORS["sys"], zorder=3)
    ax_b2.bar(xs2, cd4_df["s2"] * 1e3, bottom=cd4_df["Bc"] * 1e3, width=0.60, color=fs.COLORS["disp"], zorder=3)
    ax_b2.set_xticks(xs2)
    ax_b2.set_xticklabels(["Pre", "Term", "Inf", "Chd", "Y.Ad", "O.Ad"], fontsize=6.0)
    ax_b2.set_ylim(0, 9.2)
    ax_b2.set_ylabel(r"Departure ($10^{-3}\,\beta^2$)", fontsize=6.2, labelpad=1)
    ax_b2.set_title("GSE288076 CD4+ naive (n=32)", fontsize=6.2, pad=2)
    ax_b2.text(3.9, 6.2, "Y.Ad: 75%", fontsize=6.0, color=fs.COLORS["sys"], ha="right", va="bottom")
    ax_b2.text(5.2, 7.6, "O.Ad: 80%", fontsize=6.0, color=fs.COLORS["sys"], fontweight="bold", ha="right", va="bottom")

    # Panel c: Explicitly labels endpoint systematic fraction vs adult MESA increase share (descriptive cross-platform)
    fs.panel_label(fig, "c", 2.0, 69.5, "Endpoint systematic fraction vs MESA ΔD share (descriptive)")
    ax_c = fs.axes_mm(fig, 14.0, 79.5, 74.0, 46.5)
    fs.finish_axis(ax_c, grid_y=True)

    cal_items = [
        ("Mouse\nICM→Epi", 99.2, fs.COLORS["sys"]),
        ("Placenta\nStromal", 81.8, fs.COLORS["sys"]),
        ("Placenta\nEndoth.", 81.0, fs.COLORS["sys"]),
        ("CD4nv\nO.Ad", 79.5, fs.COLORS["sys"]),
        ("CD4nv\nY.Ad", 74.9, "#5698C4"),
        ("Placenta\nTroph.", 72.1, fs.COLORS["sys"]),
        ("SATB2+\n(ΔD:81%)", 68.0, fs.COLORS["sys"]),
        ("MESA\nΔD (R3)", 6.0, fs.COLORS["disp"]),
    ]
    xs_c = np.arange(len(cal_items))
    for i, (lbl, pct, col) in enumerate(cal_items):
        ax_c.bar(i, pct, width=0.58, color=col, alpha=0.88, zorder=3)
        ax_c.text(i, pct + 2.0, f"{pct:.0f}%", fontsize=6.0, fontweight="bold", color=col, ha="center", va="bottom")
    ax_c.axvline(6.5, color=fs.COLORS["faint"], lw=0.75, ls=":")
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels([x[0] for x in cal_items], fontsize=6.0)
    ax_c.set_ylim(0, 124)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("Endpoint systematic fraction (%)", fontsize=6.3)
    ax_c.text(3.2, 120, "Cross-platform descriptive calibration; remodeling ≠ damage", fontsize=6.0,
              color=fs.COLORS["muted"], style="italic", ha="center", va="top")

    # Panel d
    fs.panel_label(fig, "d", 94.5, 69.5, "Forward vs reversed reference flips departure")
    ax_d1 = fs.axes_mm(fig, 106.5, 79.5, 31.0, 46.5)
    ax_d2 = fs.axes_mm(fig, 145.5, 79.5, 32.0, 46.5)
    fs.finish_axis(ax_d1, grid_y=True)
    fs.finish_axis(ax_d2, grid_y=True)

    for dname, col, mk, ls, lbl in [("forward", fs.COLORS["sys"], "o", "-", "Early ref."), ("reversed", fs.COLORS["reprog"], "s", "--", "Child ref.")]:
        s = rev_satb[rev_satb["direction"] == dname].sort_values("stage_rank")
        ax_d1.plot(np.arange(len(s)), s["D"] * 1e3, marker=mk, ls=ls, color=col, lw=1.3, ms=3.8, label=lbl)
    ax_d1.set_xticks([0, 1, 2, 3])
    ax_d1.set_xticklabels(["Early", "Mid", "Inf", "Child"], fontsize=6.0)
    ax_d1.set_ylim(0, 28)
    ax_d1.set_ylabel(r"Total $D$ ($10^{-3}\,\beta^2$)", fontsize=6.3)
    ax_d1.set_title("SATB2+ (GSE289184)", fontsize=6.2, pad=2)
    ax_d1.legend(loc="upper center", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.2)

    for dname, col, mk, ls, lbl in [("forward", fs.COLORS["sys"], "o", "-", "Preterm ref."), ("reversed", fs.COLORS["reprog"], "s", "--", "Adult ref.")]:
        s = rev_cd4[rev_cd4["direction"] == dname].sort_values("stage_rank")
        ax_d2.plot(np.arange(len(s)), s["D"] * 1e3, marker=mk, ls=ls, color=col, lw=1.3, ms=3.5, label=lbl)
    ax_d2.set_xticks([0, 1, 2, 3, 4, 5])
    ax_d2.set_xticklabels(["Pre", "Trm", "Inf", "Chd", "YAd", "OAd"], fontsize=6.0)
    ax_d2.set_ylim(0, 8.8)
    ax_d2.set_ylabel(r"Total $D$ ($10^{-3}\,\beta^2$)", fontsize=6.2, labelpad=1)
    ax_d2.set_title("CD4+ naive (GSE288076)", fontsize=6.2, pad=2)
    ax_d2.legend(loc="upper center", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.2)

    panel_boxes = {
        "a": (0.0, 0.0, 92.5, 67.5),
        "b": (92.5, 0.0, 180.0, 67.5),
        "c": (0.0, 67.5, 92.5, 140.0),
        "d": (92.5, 67.5, 180.0, 140.0),
    }
    prov.panel("a", "Retained", "Biological calibration (mouse embryo)", "GSE84235 & GSE121708",
               "results/development/mouse_embryo_archived/mouse_embryo_verified_summary.csv",
               "plotting_code/13_make_ed7.py", "ICM->Epiblast B+N decomposition and E4.5<->E7.5 forward/reversed reference MSE",
               "2v2 WGBS; 275 scNMT cells", "Biological embryos / pseudobulks", "beta^2", "Verified archive")
    prov.panel("b", "Revised (explicitly separates 68% endpoint vs 81% Delta D share & YAd 75% vs OAd 80%)",
               "Biological calibration (human development)", "GSE289184 SATB2+ (n=44) & GSE288076 CD4Nv (n=32)",
               "results/development/human_developmental_master_stage_decomposition.csv",
               "plotting_code/13_make_ed7.py", "Stage-wise B_c and s^2 across prenatal-to-adult maturation",
               "n=44 SATB2+, n=32 CD4Nv", "Biological donors", "10^-3 beta^2", "Bias-corrected decomposition")
    prov.panel("c", "Revised (endpoint fraction vs Delta D share & descriptive cross-platform disclaimer)",
               "Biological calibration (placenta & summary)", "GSE159526 placenta + calibration benchmark vs MESA",
               "human_developmental_master_stage_decomposition.csv", "plotting_code/13_make_ed7.py",
               "Endpoint systematic fraction across developmental systems vs adult MESA Delta D share", "7 developmental endpoints + MESA",
               "Biological donors", "%", "Point estimates (descriptive across platforms)")
    prov.panel("d", "Retained", "Reference reversal calibration", "GSE289184 SATB2+ & GSE288076 CD4Nv",
               "gse289184_satb2_v1/reference_reversal.csv; gse288076_cd4nv_v1/reference_reversal.csv",
               "plotting_code/13_make_ed7.py", "Forward vs reversed reference trajectories of total D",
               "n=44 & n=32 donors", "Biological donors", "10^-3 beta^2", "Exact reference reversal")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_7"), "Extended_Data_Figure_7", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
