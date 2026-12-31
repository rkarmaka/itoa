#!/usr/bin/env python3
"""Extended Data Figure 3 — Donor trimming, dimensionality, and age-direction alignment.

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
    trim = pd.read_csv(fs.RESULTS / "results" / "mesa" / "mesa_donor_trimming_e2_scratchpad.csv")
    e1 = pd.read_csv(fs.RESULTS / "results" / "mesa" / "mesa_dimensionality_alignment_e1_scratchpad.csv").iloc[0]
    eigs = pd.read_csv(fs.get_export("mesa_old_band_eigenvalues.csv"))

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_3")
    prov.save_source_data(trim, "a", "mesa_donor_trimming_e2_both_bands_split_half")
    prov.save_source_data(eigs, "b", "mesa_old_band_eigenvalues")
    df_c = pd.DataFrame({
        "pc": [f"PC{k}" for k in range(1, 6)],
        "alignment_with_age_dir": [float(e1[f"align_pc{k}"]) for k in range(1, 6)],
        "var_frac_pct": [
            float(e1["pc1_frac"]) * 100, float(e1["pc2_frac"]) * 100, float(e1["pc3_frac"]) * 100,
            float(eigs.iloc[3]["variance_fraction"]) * 100, float(eigs.iloc[4]["variance_fraction"]) * 100,
        ],
    })
    prov.save_source_data(df_c, "c", "mesa_pc_age_alignment")
    df_d = pd.DataFrame([
        {"group": "Young (45–54)", "enrich_fold": float(e1["enrich_yng"]), "se": np.nan, "share_of_N_pct": float(e1["share_yng"]) * 100},
        {"group": "Old (65–74)", "enrich_fold": float(e1["enrich_old"]), "se": float(e1["enrich_old_se"]), "share_of_N_pct": float(e1["share_old"]) * 100},
    ])
    prov.save_source_data(df_d, "d", "mesa_age_direction_enrichment")

    # Exact verification assertions
    raw_pc1 = float(eigs.iloc[0]["variance_fraction"]) * 100.0
    p_all = eigs["variance_fraction"].to_numpy(dtype=np.float64)
    # Participation ratio effective rank: (sum lambda_k)^2 / sum(lambda_k^2) = 1 / sum(p_k^2)
    raw_eff_rank = float(1.0 / np.sum(p_all ** 2))
    prov.check("a", "trim0_disp_share_pct", float(trim.loc[0, "dN_over_dD"]) * 100, 94.42, 0.05)
    prov.check("a", "trim10_disp_share_pct", float(trim.loc[3, "dN_over_dD"]) * 100, 94.92, 0.05)
    prov.check("a", "trim20_disp_share_pct", float(trim.loc[4, "dN_over_dD"]) * 100, 95.26, 0.05)
    prov.check("b", "raw_pc1_pct", raw_pc1, 4.53, 0.05)
    prov.check("b", "resid_pc1_pct", float(e1["pc1_frac"]) * 100, 4.37, 0.05)
    prov.check("b", "raw_eff_rank", raw_eff_rank, 134.4, 0.5)
    prov.check("b", "resid_eff_rank", float(e1["eff_rank"]), 144.47, 0.1)
    prov.check("c", "align_pc1", float(e1["align_pc1"]), 0.2244, 0.002)
    prov.check("d", "enrich_old_z", float(e1["z"]), 4.231, 0.01)

    fig = fs.figure_mm(180.0, 130.0)

    # Panel a: Explicitly documents both-band trimming + 4x split-half CpG ranking + 94.4-94.9% vs 94.4-95.3%
    fs.panel_label(fig, "a", 2.0, 2.0, "Outlier trimming (both bands; 4× split-half CpGs)")
    ax_a = fs.axes_mm(fig, 14.0, 11.5, 73.0, 45.0)
    fs.finish_axis(ax_a, grid_y=True)

    pct_trim = trim["trim"].to_numpy() * 100.0
    ax_a.plot(pct_trim, trim["dD_frac"] * 100, "D-", color=fs.COLORS["total"], lw=1.35, ms=4.2, label=r"Retained $\Delta D$ (%)")
    ax_a.plot(pct_trim, trim["dN_frac"] * 100, "o--", color=fs.COLORS["disp"], lw=1.15, ms=3.8, label=r"Retained $\Delta N$ (%)")
    ax_a.plot(pct_trim, trim["dB_frac"] * 100, "^:", color=fs.COLORS["sys"], lw=1.15, ms=4.0, label=r"Retained $\Delta B$ (%)")

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(pct_trim, trim["dN_over_dD"] * 100, "s-", color=fs.COLORS["young"], lw=1.2, ms=3.5, label=r"$\Delta N/\Delta D$ share")
    ax_a2.set_ylim(85, 100)
    ax_a2.set_yticks([88, 92, 96, 100])
    ax_a2.set_ylabel(r"Dispersion share $\Delta N / \Delta D$ (%)", fontsize=6.4, color=fs.COLORS["young"])
    ax_a2.tick_params(axis="y", colors=fs.COLORS["young"], labelsize=6.2)

    ax_a.set_xlim(-1.0, 21.5)
    ax_a.set_ylim(42, 108)
    ax_a.set_xticks([0, 2.5, 5, 10, 20])
    ax_a.set_xticklabels(["0%", "2.5%", "5%", "10%", "20%"], fontsize=6.2)
    ax_a.set_xlabel("Top-D_i donors trimmed equally from BOTH bands", fontsize=6.3)
    ax_a.set_ylabel("Retained age signal (%)", fontsize=6.5)
    ax_a.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.3)
    ax_a.text(20.6, 105.5, "0–10%: 94.4–94.9%\n0–20%: 94.4–95.3%", fontsize=6.0,
              color=fs.COLORS["young"], fontweight="bold", ha="right", va="top", linespacing=1.15)

    # Panel b: Eigenvalue spectrum
    fs.panel_label(fig, "b", 96.0, 2.0, "High-dimensional dispersion spectrum (65–74)")
    ax_b = fs.axes_mm(fig, 108.5, 11.5, 62.0, 45.0)
    fs.finish_axis(ax_b, grid_y=True)

    top30 = eigs.head(30)
    pcs = top30["pc"].to_numpy()
    vf = top30["variance_fraction"].to_numpy() * 100.0
    cvf = top30["cumulative_fraction"].to_numpy() * 100.0

    ax_b.bar(pcs, vf, width=0.72, color=fs.COLORS["disp"], alpha=0.82, zorder=3)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(pcs, cvf, color=fs.COLORS["sys"], lw=1.35, zorder=4)
    ax_b2.set_ylim(0, 52)
    ax_b2.set_yticks([0, 15, 30, 45])
    ax_b2.set_ylabel("Cumulative variance (%)", fontsize=6.3, color=fs.COLORS["sys"])
    ax_b2.tick_params(axis="y", colors=fs.COLORS["sys"], labelsize=6.2)

    ax_b.set_xlim(0.2, 30.8)
    ax_b.set_ylim(0, 5.6)
    ax_b.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax_b.set_xlabel("Principal component rank (n = 341 old donors)", fontsize=6.4)
    ax_b.set_ylabel("Variance explained (%)", fontsize=6.4)
    ax_b.text(16.0, 4.95, "Raw PC1 = 4.53% (resid. 4.37%)\nRaw eff. rank = 134.4\nCov.-resid. eff. rank = 144.5",
              fontsize=6.0, color=fs.COLORS["ink"], ha="center", va="top",
              bbox=dict(facecolor="white", edgecolor=fs.COLORS["grid"], pad=1.8, alpha=0.92))

    # Panel c
    fs.panel_label(fig, "c", 2.0, 67.0, "Alignment of top PCs with cross-sectional age axis")
    ax_c = fs.axes_mm(fig, 14.0, 76.5, 73.0, 44.0)
    fs.finish_axis(ax_c, grid_y=True)

    xs_c = np.arange(5)
    vals_c = df_c["alignment_with_age_dir"].to_numpy()
    cols_c = [fs.COLORS["sys"] if k == 0 else fs.COLORS["ctrl"] for k in range(5)]
    ax_c.bar(xs_c, vals_c, width=0.52, color=cols_c, zorder=3)
    for i, v in enumerate(vals_c):
        ax_c.text(i, v + 0.008, f"{v:.3f}", fontsize=6.0, fontweight="bold" if i == 0 else "normal",
                  color=cols_c[i], ha="center", va="bottom")
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(df_c["pc"].tolist(), fontsize=6.3)
    ax_c.set_ylim(0, 0.28)
    ax_c.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_c.set_ylabel(r"$|\cos(\mathrm{PC}_k, \Delta\hat{\mu}_{\mathrm{age}})|$", fontsize=6.5)
    ax_c.set_xlabel("Covariate-residualized principal component", fontsize=6.5)
    ax_c.text(4.35, 0.255, "PC1 donor leverage:\ntop-1 donor = 6.7%\ntop-3 donors = 15.5%",
              fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="top")

    # Panel d
    fs.panel_label(fig, "d", 96.0, 67.0, "Variance enrichment along held-out age direction")
    ax_d = fs.axes_mm(fig, 108.5, 76.5, 62.0, 44.0)
    fs.finish_axis(ax_d, grid_y=True)

    xs_d = np.array([0.0, 1.0])
    enr = df_d["enrich_fold"].to_numpy()
    ax_d.bar(xs_d, enr / 1000.0, width=0.45, color=[fs.COLORS["young"], fs.COLORS["old"]], zorder=3)
    ax_d.errorbar([1.0], [enr[1] / 1000.0], yerr=[float(e1["enrich_old_se"]) * 1.96 / 1000.0],
                  fmt="none", ecolor=fs.COLORS["ink"], elinewidth=1.1, capsize=2.5, zorder=4)
    ax_d.text(0.0, enr[0] / 1000.0 + 0.35, "6,214×\n(1.44% of N)", fontsize=6.0, color=fs.COLORS["young"],
              fontweight="bold", ha="center", va="bottom")
    ax_d.text(1.0, (enr[1] + 1.96 * float(e1["enrich_old_se"])) / 1000.0 + 0.3,
              "7,148× (1.66% of N)\nOld/Young = 1.15×, z = 4.23",
              fontsize=6.0, color=fs.COLORS["old"], fontweight="bold", ha="center", va="bottom")
    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(0, 13.0)
    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels(["Young (45–54)\nn = 199", "Old (65–74)\nn = 341"], fontsize=6.2)
    ax_d.set_yticks([0, 3, 6, 9, 12])
    ax_d.set_ylabel(r"Enrichment over isotropic ($\times 10^3$)", fontsize=6.4)
    ax_d.text(-0.45, 12.2, "431,707 CpGs\n(held-out age axis)", fontsize=6.0, color=fs.COLORS["muted"],
              ha="left", va="top", zorder=5)

    panel_boxes = {
        "a": (0.0, 0.0, 94.0, 65.0),
        "b": (94.0, 0.0, 180.0, 65.0),
        "c": (0.0, 65.0, 94.0, 130.0),
        "d": (94.0, 65.0, 180.0, 130.0),
    }
    prov.panel("a", "Revised (both-band trimming & 4x split-half CpG protocol verified; 94.4-94.9% vs 94.4-95.3% reconciled)",
               "Exploratory sensitivity (E2)", "MESA CD14+ (431,707 CpGs)",
               "results/mesa/mesa_donor_trimming_e2_scratchpad.csv; analysis_code/exploratory_scratchpad_hyp/e2_tail.py",
               "plotting_code/09_make_ed3.py", "Retained delta D, delta N, delta B and dispersion share under 0-20% equal both-band trimming",
               "n=199 young, 341 old (4x split-half disjoint CpG ranking)", "Biological donors", "%", "Deterministic trimming sweep")
    prov.panel("b", "Revised (exact raw 4.53%/134.4 vs cov.-resid. 4.37%/144.5 verified)", "Exploratory dimensionality audit",
               "MESA CD14+ 65-74 (n=341, 431,707 CpGs)",
               "source_data/exports/mesa_old_band_eigenvalues.csv; mesa_dimensionality_alignment_e1_scratchpad.csv",
               "plotting_code/09_make_ed3.py", "Top 30 covariance eigenvalues, cumulative variance, raw & residualized effective rank",
               "n=341 old donors", "Biological donors", "% variance / rank", "Exact SVD")
    prov.panel("c", "Retained", "Exploratory dimensionality audit (E1)", "MESA CD14+ (431,707 CpGs)",
               "results/mesa/mesa_dimensionality_alignment_e1_scratchpad.csv",
               "plotting_code/09_make_ed3.py", "Cosine alignment of top 5 PCs with held-out age direction & PC1 donor leverage",
               "n=341 old donors", "Biological donors", "|cos|", "Covariate-residualized")
    prov.panel("d", "Retained", "Exploratory dimensionality audit (E1)", "MESA CD14+ (431,707 CpGs)",
               "results/mesa/mesa_dimensionality_alignment_e1_scratchpad.csv",
               "plotting_code/09_make_ed3.py", "Variance enrichment along held-out age direction and fraction of total N",
               "n=199 young, 341 old donors", "Biological donors", "Fold enrichment & % of N", "SE / z-statistic")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_3"), "Extended_Data_Figure_3", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
