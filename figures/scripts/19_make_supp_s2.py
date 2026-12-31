#!/usr/bin/env python3
"""Supplementary Figure S2 — T-cell differentiation-axis projections.

Data source: figures/figure_3/source_data/tcell_axis_projection_e4.csv.
Quantifies the geometric projection of systematic aging change (B_c) and between-donor dispersion (N_old)
onto empirical inter-state methylation axes across T-cell subsets, cross-lineage immune controls, and
cortical neuron-glia controls, alongside isotropic random-axis baselines.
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
    df = pd.read_csv(fs.RESULTS / "figures" / "figure_3" / "source_data" / "tcell_axis_projection_e4.csv")
    prov = fs.ProvenanceRecorder("Supplementary_Figure_S2")
    prov.save_source_data(df, "all", "tcell_axis_projection_e4")

    # Exact verification assertions
    m_map = df.set_index("label")
    prov.check("a", "naive_to_memory_frac_B_pct", float(m_map.loc["naive->memory", "frac_B"]) * 100, 18.56, 0.05)
    prov.check("a", "memory_to_naive_frac_B_pct", float(m_map.loc["memory->naive", "frac_B"]) * 100, 12.65, 0.05)
    prov.check("a", "cd4_to_cd8_frac_B_pct", float(m_map.loc["CD4->CD8 (control)", "frac_B"]) * 100, 43.75, 0.05)
    prov.check("b", "naive_to_memory_frac_N_pct", float(m_map.loc["naive->memory", "frac_N"]) * 100, 2.51, 0.05)
    prov.check("c", "naive_to_memory_enrich_N", float(m_map.loc["naive->memory", "enrich_N"]), 9615.4, 2.0)

    order = [
        ("naive->memory", "CD4 Naive → Memory (GSE131989)", fs.COLORS["sys"], True),
        ("memory->naive", "CD4 Memory → Naive (GSE131989)", fs.COLORS["ent"], True),
        ("CD4->CD8 (control)", "CD4 → CD8 T-cell (GSE87640, n=19)*", "#7E57C2", False),
        ("CD4Nv->B (control)", "CD4 Naive → B cell (ctrl)", fs.COLORS["ctrl"], False),
        ("CD4Nv->mono (control)", "CD4 Naive → Monocyte (ctrl)", fs.COLORS["ctrl"], False),
        ("CD4Mem->B (control)", "CD4 Memory → B cell (ctrl)", fs.COLORS["ctrl"], False),
        ("B->CD4Mem (control)", "B cell → CD4 Memory (ctrl)", fs.COLORS["ctrl"], False),
        ("CD4->mono (control)", "CD4 → Monocyte (ctrl, GSE87640)", fs.COLORS["ctrl"], False),
        ("neuron->glia (control)", "Neuron → Glia (GSE279509, ctrl)", fs.COLORS["young"], False),
        ("glia->neuron (control)", "Glia → Neuron (GSE279509, ctrl)", fs.COLORS["young"], False),
    ]
    rows = []
    for k, lbl, col, is_prim in order:
        r = m_map.loc[k]
        rows.append({
            "label": lbl, "color": col, "is_prim": is_prim,
            "frac_B_pct": float(r["frac_B"]) * 100.0,
            "frac_N_pct": float(r["frac_N"]) * 100.0,
            "enrich_N": float(r["enrich_N"]),
            "sign": "+" if float(r["sign_proj"]) > 0 else "−",
            "n_old": int(r["n_old"]),
        })
    p_df = pd.DataFrame(rows)
    ys = np.array([0.0, 0.9, 2.0, 3.2, 4.05, 4.9, 5.75, 6.6, 7.8, 8.65])

    fig = fs.figure_mm(180.0, 114.0)

    # Panel a: Systematic aging alignment (frac_B %)
    fs.panel_label(fig, "a", 2.0, 2.0, r"Systematic aging ($B_c$) projected onto lineage axes")
    ax_a = fs.axes_mm(fig, 52.0, 11.5, 42.0, 84.0)
    fs.finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_a.axhline(1.45, color=fs.COLORS["grid"], lw=0.7)
    ax_a.axhline(2.6, color=fs.COLORS["grid"], lw=0.7)
    ax_a.axhline(7.2, color=fs.COLORS["grid"], lw=0.7)

    for i, r in p_df.iterrows():
        v = r["frac_B_pct"]
        ax_a.barh(ys[i], v, height=0.62, color=r["color"], alpha=0.88 if r["is_prim"] else 0.72, zorder=3)
        if v >= 0:
            ax_a.text(v + 1.1, ys[i], f"{v:+.1f}% ({r['sign']})", fontsize=6.0,
                      color=r["color"], fontweight="bold" if r["is_prim"] else "normal", va="center", ha="left")
        else:
            ax_a.text(1.1, ys[i], f"{v:+.1f}% ({r['sign']})", fontsize=6.0, color=fs.COLORS["muted"], va="center", ha="left")
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels(p_df["label"].tolist(), fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-9.0, 66.0)
    ax_a.set_xticks([0, 20, 40, 60])
    ax_a.set_xlabel(r"% of $B_c$ on axis (sign)", fontsize=6.3)

    # Panel b: Dispersion alignment (frac_N %)
    fs.panel_label(fig, "b", 97.5, 2.0, r"Old dispersion ($N_{\mathrm{old}}$) on axis")
    ax_b = fs.axes_mm(fig, 99.5, 11.5, 36.5, 84.0)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axhline(1.45, color=fs.COLORS["grid"], lw=0.7)
    ax_b.axhline(2.6, color=fs.COLORS["grid"], lw=0.7)
    ax_b.axhline(7.2, color=fs.COLORS["grid"], lw=0.7)

    for i, r in p_df.iterrows():
        v = r["frac_N_pct"]
        ax_b.barh(ys[i], v, height=0.62, color=r["color"], alpha=0.88 if r["is_prim"] else 0.72, zorder=3)
        ax_b.text(v + 0.35, ys[i], f"{v:.1f}%", fontsize=6.0, color=r["color"],
                  fontweight="bold" if r["is_prim"] else "normal", va="center", ha="left")
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 16.5)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.set_xlabel(r"% of $N_{\mathrm{old}}$ on axis", fontsize=6.3)

    # Panel c: Fold enrichment over isotropic random axis
    fs.panel_label(fig, "c", 139.0, 2.0, "Enrichment vs random axis")
    ax_c = fs.axes_mm(fig, 141.0, 11.5, 36.5, 84.0)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.set_xscale("log")
    ax_c.axhline(1.45, color=fs.COLORS["grid"], lw=0.7)
    ax_c.axhline(2.6, color=fs.COLORS["grid"], lw=0.7)
    ax_c.axhline(7.2, color=fs.COLORS["grid"], lw=0.7)

    for i, r in p_df.iterrows():
        v = r["enrich_N"]
        ax_c.plot([1.0, v], [ys[i], ys[i]], color=r["color"], lw=1.1, alpha=0.7, zorder=2)
        ax_c.plot(v, ys[i], "o", ms=4.2, color=r["color"], zorder=3)
    ax_c.axvline(1.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=1)
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([])
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.6, 1.5e5)
    ax_c.set_xticks([1, 1e2, 1e4])
    ax_c.set_xticklabels(["1×", r"$10^2\times$", r"$10^4\times$"], fontsize=6.0)
    ax_c.set_xlabel("Variance enrichment (log)", fontsize=6.3)

    fs.text_mm(fig, 2.0, 107.0,
               "Moved from Main Figure 3. Sign (+) = shift toward partner mean; (−) = away. Random-axis baseline: ~0.00002% of B_c.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic")
    fs.text_mm(fig, 2.0, 110.5,
               "*GSE87640 CD4→CD8 (n=19 old) shares T-cell covariance; geometric alignment does not establish clonal fate conversion.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic")

    panel_boxes = {
        "a": (0.0, 0.0, 96.0, 105.0),
        "b": (96.0, 0.0, 137.5, 105.0),
        "c": (137.5, 0.0, 180.0, 105.0),
    }
    prov.panel("a", "Recovered & moved from Main Fig 3", "Exploratory geometric projection (E4)",
               "GSE131989, GSE87640, GSE279509 (10 axes)",
               "figures/figure_3/source_data/tcell_axis_projection_e4.csv",
               "plotting_code/19_make_supp_s2.py", "Fraction of corrected systematic departure B_c aligned with inter-state axes",
               "n_old=19 to 58 donors", "Biological donors", "% of B_c", "Exact projection ratio; negative allowed")
    prov.panel("b", "Recovered & moved from Main Fig 3", "Exploratory geometric projection (E4)",
               "GSE131989, GSE87640, GSE279509 (10 axes)",
               "figures/figure_3/source_data/tcell_axis_projection_e4.csv",
               "plotting_code/19_make_supp_s2.py", "Fraction of old-donor dispersion N_old projected onto inter-state axes",
               "n_old=19 to 58 donors", "Biological donors", "% of N_old", "Exact projection ratio")
    prov.panel("c", "Recovered & moved from Main Fig 3", "Exploratory geometric projection (E4)",
               "GSE131989, GSE87640, GSE279509 (10 axes)",
               "figures/figure_3/source_data/tcell_axis_projection_e4.csv",
               "plotting_code/19_make_supp_s2.py", "Fold enrichment of dispersion along differentiation axes vs isotropic null",
               "n_old=19 to 58 donors", "Biological donors", "Fold enrichment", "Observed / isotropic variance")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Supplementary_Figure_S2"), "Supplementary_Figure_S2", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
