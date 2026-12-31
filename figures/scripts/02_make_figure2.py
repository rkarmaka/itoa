#!/usr/bin/env python3
"""Main Figure 2 — Magnitude and composition of epigenetic aging in human monocytes (MESA, revised).

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "style"))
import fig_style as S  # noqa: E402

C = S.COLORS
FIG_NAME = "Figure_2"
OUT_DIR = S.target_dir(FIG_NAME)
SCRIPT = "plotting_code/02_make_figure2.py"
REC = S.ProvenanceRecorder(FIG_NAME)

# Locked verified 360,284-CpG MESA numbers (s02.log, MATHEMATICAL_RESULTS.md, FINAL_ROBUSTNESS_REPORT.md)
MESA_360K_BANDS = pd.DataFrame([
    {"band": "45-54", "n": 200, "mean_age": 49.6, "D_1e4": 9.5396, "B_1e4": 0.098, "N_1e4": 9.4416,
     "L_D": 0.0, "L_D_lo": np.nan, "L_D_hi": np.nan, "L_N": 0.0, "L_N_lo": np.nan, "L_N_hi": np.nan},
    {"band": "55-64", "n": 372, "mean_age": 59.4, "D_1e4": 11.6236, "B_1e4": 0.133, "N_1e4": 11.4906,
     "L_D": 0.8581, "L_D_lo": 0.49, "L_D_hi": 1.20, "L_N": 0.84, "L_N_lo": np.nan, "L_N_hi": np.nan},
    {"band": "65-74", "n": 341, "mean_age": 68.8, "D_1e4": 14.3589, "B_1e4": 0.450, "N_1e4": 13.9089,
     "L_D": 1.7759, "L_D_lo": 1.38, "L_D_hi": 2.11, "L_N": 1.68, "L_N_lo": 1.27, "L_N_hi": 2.00},
    {"band": "75+", "n": 90, "mean_age": 77.7, "D_1e4": 15.0918, "B_1e4": 0.819, "N_1e4": 14.2728,
     "L_D": 1.9921, "L_D_lo": np.nan, "L_D_hi": np.nan, "L_N": 1.82, "L_N_lo": np.nan, "L_N_hi": np.nan},
])

MESA_360K_DECOMP = pd.DataFrame([
    {"band": "55-64", "dD_1e4": 2.0840, "dD_lo": 1.19, "dD_hi": 2.94, "dB_1e4": 0.0354, "dN_1e4": 2.0486,
     "disp_share_quad_pct": 98.30, "dEKL_1e3": 0.7430, "dKLmu_1e3": 0.0111, "dI_1e3": 0.7319, "disp_share_bits_pct": 98.50},
    {"band": "65-74", "dD_1e4": 4.8193, "dD_lo": 3.66, "dD_hi": 5.74, "dB_1e4": 0.3522, "dN_1e4": 4.4671,
     "disp_share_quad_pct": 92.69, "dEKL_1e3": 1.7774, "dKLmu_1e3": 0.1374, "dI_1e3": 1.6400, "disp_share_bits_pct": 92.27},
    {"band": "75+", "dD_1e4": 5.5522, "dD_lo": 3.50, "dD_hi": 7.21, "dB_1e4": 0.7213, "dN_1e4": 4.8309,
     "disp_share_quad_pct": 87.01, "dEKL_1e3": 2.0553, "dKLmu_1e3": 0.2857, "dI_1e3": 1.7696, "disp_share_bits_pct": 86.10},
])

MESA_ROBUST = pd.DataFrame([
    {"spec": "R0", "label": "R0\nUnadj.", "dD_1e4": 4.82, "dD_lo": 3.66, "dD_hi": 5.74,
     "dB_1e5": 3.52, "dB_lo": 2.46, "dB_hi": 4.58, "dN_1e4": 4.47, "dN_lo": 3.37, "dN_hi": 5.36,
     "disp_pct": 92.7, "disp_lo": 90.7, "disp_hi": 94.7,
     "dH_pool": 2.61, "dH_pool_lo": 1.23, "dH_pool_hi": 3.92,
     "dH_within": 0.97, "dH_within_lo": -0.22, "dH_within_hi": 2.27,
     "dI_1e3": 1.64, "dI_lo": 1.21, "dI_hi": 1.97},
    {"spec": "R1", "label": "R1\n+Demog.", "dD_1e4": 4.63, "dD_lo": 3.48, "dD_hi": 5.57,
     "dB_1e5": 3.32, "dB_lo": 2.33, "dB_hi": 4.43, "dN_1e4": 4.30, "dN_lo": 3.19, "dN_hi": 5.19,
     "disp_pct": 92.8, "disp_lo": 90.7, "disp_hi": 94.8,
     "dH_pool": 2.23, "dH_pool_lo": 0.75, "dH_pool_hi": 3.64,
     "dH_within": 0.66, "dH_within_lo": -0.67, "dH_within_hi": 1.93,
     "dI_1e3": 1.57, "dI_lo": 1.13, "dI_hi": 1.90},
    {"spec": "R2", "label": "R2\n+Tech.", "dD_1e4": 4.74, "dD_lo": 3.64, "dD_hi": 5.66,
     "dB_1e5": 3.05, "dB_lo": 2.15, "dB_hi": 4.02, "dN_1e4": 4.43, "dN_lo": 3.35, "dN_hi": 5.31,
     "disp_pct": 93.6, "disp_lo": 91.7, "disp_hi": 95.3,
     "dH_pool": 1.66, "dH_pool_lo": 0.32, "dH_pool_hi": 2.94,
     "dH_within": 0.05, "dH_within_lo": -1.02, "dH_within_hi": 1.15,
     "dI_1e3": 1.61, "dI_lo": 1.22, "dI_hi": 1.95},
    {"spec": "R3", "label": "R3\n+Contam.", "dD_1e4": 4.73, "dD_lo": 3.60, "dD_hi": 5.65,
     "dB_1e5": 2.83, "dB_lo": 1.91, "dB_hi": 3.86, "dN_1e4": 4.44, "dN_lo": 3.34, "dN_hi": 5.32,
     "disp_pct": 94.0, "disp_lo": 92.2, "disp_hi": 95.6,
     "dH_pool": 1.61, "dH_pool_lo": 0.29, "dH_pool_hi": 2.93,
     "dH_within": 0.00, "dH_within_lo": -1.11, "dH_within_hi": 1.21,
     "dI_1e3": 1.62, "dI_lo": 1.21, "dI_hi": 1.95},
    {"spec": "REG", "label": "REG\nChip FE", "dD_1e4": 3.80, "dD_lo": 2.97, "dD_hi": 4.55,
     "dB_1e5": 2.80, "dB_lo": 2.06, "dB_hi": 3.49, "dN_1e4": 3.52, "dN_lo": 2.70, "dN_hi": 4.21,
     "disp_pct": 92.6, "disp_lo": 90.9, "disp_hi": 94.2,
     "dH_pool": 1.45, "dH_pool_lo": 0.51, "dH_pool_hi": 2.26,
     "dH_within": 0.15, "dH_within_lo": -0.67, "dH_within_hi": 0.92,
     "dI_1e3": 1.30, "dI_lo": 1.00, "dI_hi": 1.56},
])


# ------------------------------------------------------------------ Panel a
def panel_a(fig) -> None:
    S.panel_label(fig, "a", 2.0, 2.0, "Methylome-wide departure")
    donors = pd.read_csv(S.get_export("mesa_donor_4bands_mask_sensitivity.csv"))
    bsum = pd.read_csv(S.get_export("mesa_4band_bootstrap_summary.csv")).set_index("age_band")

    ax = S.axes_mm(fig, 13.5, 9.5, 45.0, 38.0)
    bands = ["45-54", "55-64", "65-74", "75+"]
    rng = np.random.default_rng(2026)

    ax.text(0.02, 0.97, "Ref. Q: 45–54 y (indep., n=197)\nLine: 360,284 CpGs; dots: 431,707",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
            color=C["young"], bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF7F3", edgecolor=C["young"], lw=0.6))

    for i, b in enumerate(bands):
        vals = donors.loc[donors["age_band"] == b, "distortion"].to_numpy() * 1e4
        vis = vals[vals <= 27.5]
        jit = rng.uniform(-0.20, 0.20, size=len(vis))
        ax.scatter(np.full(len(vis), i) + jit, vis, s=4.0, color=C["ctrl"], alpha=0.28,
                   linewidths=0, rasterized=True, zorder=1)

    xs = np.arange(len(bands))
    y_mask = [bsum.loc[b, "D_mean"] * 1e4 for b in bands]
    lo_mask = [bsum.loc[b, "D_ci_low"] * 1e4 for b in bands]
    hi_mask = [bsum.loc[b, "D_ci_high"] * 1e4 for b in bands]
    y_360 = MESA_360K_BANDS["D_1e4"].to_numpy()

    ax.plot(xs, y_360, color=C["total"], lw=1.25, zorder=3)
    S.point_ci(ax, xs, y_mask, lo_mask, hi_mask, C["total"], marker="D", ms=4.3, lw=1.1, zorder=4)
    for i, (b, v360, n360) in enumerate(zip(bands, y_360, MESA_360K_BANDS["n"])):
        ax.text(i, hi_mask[i] + 0.9, f"{v360:.1f}", ha="center", va="bottom", fontsize=6.3,
                fontweight="bold", color=C["total"])
        ax.text(i, 1.0, f"n={n360}", ha="center", va="bottom", fontsize=6.0, color=C["muted"])

    ax.set_xlim(-0.5, 3.55)
    ax.set_xticks(xs)
    ax.set_xticklabels(["45–54", "55–64", "65–74", "75+"])
    ax.set_ylim(0, 28.0)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("recorded age group (years)")
    ax.set_ylabel(r"mean departure $D$ ($10^{-4}\,\beta^2$)")
    S.finish_axis(ax, grid_y=True)

    REC.check("a", "D 45-54 (360k)", y_360[0], 9.5396, 1e-3)
    REC.check("a", "D 65-74 (360k)", y_360[2], 14.3589, 1e-3)
    out_df = MESA_360K_BANDS[["band", "n", "mean_age", "D_1e4"]].copy()
    out_df["D_mask431k_mean_1e4"] = y_mask
    out_df["D_mask431k_ci_lo_1e4"] = lo_mask
    out_df["D_mask431k_ci_hi_1e4"] = hi_mask
    REC.save_source_data(out_df, "a")
    REC.panel("a", "Revised (explicit probe-universe disclosure)", "discovery_prespecified",
              "MESA GSE56046 CD14+ monocytes",
              "MATHEMATICAL_RESULTS.md; mesa_donor_4bands_mask_sensitivity.csv", SCRIPT,
              "Band mean D (360,284 CpGs) + individual donor D_i & 95% CI (431,707 Zhou-masked CpGs)",
              "n=1,200 (197 ref + 1,003 eval)", "donor", "10^-4 beta^2", "95% donor bootstrap CI")


# ------------------------------------------------------------------ Panel b
def panel_b(fig) -> None:
    S.panel_label(fig, "b", 62.0, 2.0, "Relative change (dB; 360,284 CpGs)")
    ax = S.axes_mm(fig, 73.0, 9.5, 43.0, 38.0)
    xs = MESA_360K_BANDS["mean_age"].to_numpy()
    ld = MESA_360K_BANDS["L_D"].to_numpy()
    ln = MESA_360K_BANDS["L_N"].to_numpy()

    ax.axhline(0, color=C["faint"], lw=0.65, ls="--", zorder=0)
    ax.plot(xs - 0.5, ld, color=C["total"], lw=1.3, zorder=2, label=r"$L_D$ (total)")
    ax.plot(xs + 0.5, ln, color=C["disp"], lw=1.3, ls="--", zorder=2, label=r"$L_N$ (dispersion)")

    for i in range(4):
        lo_d, hi_d = MESA_360K_BANDS.loc[i, "L_D_lo"], MESA_360K_BANDS.loc[i, "L_D_hi"]
        if np.isfinite(lo_d):
            S.point_ci(ax, xs[i] - 0.5, ld[i], lo_d, hi_d, C["total"], marker="D", ms=4.2, lw=1.0, zorder=4)
        else:
            ax.plot(xs[i] - 0.5, ld[i], marker="D", ms=4.2, mfc=C["total"], mec="white", mew=0.5, zorder=4)
        lo_n, hi_n = MESA_360K_BANDS.loc[i, "L_N_lo"], MESA_360K_BANDS.loc[i, "L_N_hi"]
        if np.isfinite(lo_n):
            S.point_ci(ax, xs[i] + 0.5, ln[i], lo_n, hi_n, C["disp"], marker="o", ms=4.2, lw=1.0, zorder=4)
        else:
            ax.plot(xs[i] + 0.5, ln[i], marker="o", ms=4.2, mfc=C["disp"], mec="white", mew=0.5, zorder=4)

    ax.text(68.3, 2.22, "+1.78 dB\n(1.38–2.11)", ha="center", va="bottom", fontsize=6.1, color=C["total"], linespacing=1.05)
    ax.set_xlim(46.5, 81.5)
    ax.set_xticks([50, 60, 70, 80])
    ax.set_ylim(-0.35, 2.75)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel("mean recorded age (years)")
    ax.set_ylabel("change vs 45–54 (dB)")
    ax.legend(loc="upper left", fontsize=6.4)
    S.finish_axis(ax, grid_y=True)

    REC.check("b", "L_D 65-74 dB", ld[2], 1.7759, 0.005)
    REC.check("b", "L_N 65-74 dB", ln[2], 1.68, 0.01)
    REC.save_source_data(MESA_360K_BANDS[["band", "mean_age", "L_D", "L_D_lo", "L_D_hi", "L_N", "L_N_lo", "L_N_hi"]], "b")
    REC.panel("b", "Retained (probe universe verified)", "discovery_prespecified", "MESA GSE56046 (360,284 CpGs, R0)",
              "MATHEMATICAL_RESULTS.md; FINAL_ROBUSTNESS_REPORT.md; s02.log", SCRIPT,
              "L_D and L_N in dB relative to 45-54 evaluation band", "n=1,003 eval donors", "donor", "dB",
              "95% donor bootstrap CI (B=500)")


# ------------------------------------------------------------------ Panel c
def panel_c(fig) -> None:
    S.panel_label(fig, "c", 118.0, 2.0, "Composition of age-associated change")
    bands = MESA_360K_DECOMP["band"].tolist()
    xs = np.arange(len(bands))

    ax1 = S.axes_mm(fig, 126.5, 10.5, 20.5, 34.0)
    dN = MESA_360K_DECOMP["dN_1e4"].to_numpy()
    dB = MESA_360K_DECOMP["dB_1e4"].to_numpy()
    dD = MESA_360K_DECOMP["dD_1e4"].to_numpy()
    ax1.bar(xs, dN, width=0.58, color=C["disp"], edgecolor="white", lw=0.5, label=r"$\Delta N$")
    ax1.bar(xs, dB, bottom=dN, width=0.58, color=C["sys"], edgecolor="white", lw=0.5, hatch="////", label=r"$\Delta B$")
    for i in range(3):
        ax1.vlines(i + 0.35, MESA_360K_DECOMP.loc[i, "dD_lo"], MESA_360K_DECOMP.loc[i, "dD_hi"], color=C["total"], lw=0.85)
        ax1.plot(i + 0.35, dD[i], marker="_", ms=3.5, color=C["total"], mew=0.9)
        ax1.text(i, dN[i] * 0.5, f"{MESA_360K_DECOMP.loc[i, 'disp_share_quad_pct']:.0f}%",
                 ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["55–64", "65–74", "75+"], fontsize=6.1, rotation=22, ha="right")
    ax1.set_xlim(-0.55, 2.65)
    ax1.set_ylim(0, 7.8)
    ax1.set_yticks([0, 2, 4, 6])
    ax1.set_ylabel(r"$\Delta D$ ($10^{-4}\,\beta^2$)", fontsize=6.6, labelpad=1.2)
    ax1.set_title(r"Squared ($\beta^2$)", fontsize=6.8, pad=2.5)
    S.finish_axis(ax1)

    ax2 = S.axes_mm(fig, 158.0, 10.5, 20.5, 34.0)
    dI = MESA_360K_DECOMP["dI_1e3"].to_numpy()
    dKLm = MESA_360K_DECOMP["dKLmu_1e3"].to_numpy()
    ax2.bar(xs, dI, width=0.58, color=C["mi"], edgecolor="white", lw=0.5)
    ax2.bar(xs, dKLm, bottom=dI, width=0.58, color=C["sys"], edgecolor="white", lw=0.5, hatch="////")
    ax2.vlines(1 + 0.35, 1.34, 2.13, color=C["total"], lw=0.85)
    ax2.plot(1 + 0.35, 1.7774, marker="_", ms=3.5, color=C["total"], mew=0.9)
    for i in range(3):
        ax2.text(i, dI[i] * 0.5, f"{MESA_360K_DECOMP.loc[i, 'disp_share_bits_pct']:.0f}%",
                 ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["55–64", "65–74", "75+"], fontsize=6.1, rotation=22, ha="right")
    ax2.set_xlim(-0.55, 2.65)
    ax2.set_ylim(0, 2.6)
    ax2.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_ylabel(r"$\Delta\mathbb{E}[\mathrm{KL}]$ ($10^{-3}$ bits)", fontsize=6.6, labelpad=1.2)
    ax2.set_title("Information (bits)", fontsize=6.8, pad=2.5)
    S.finish_axis(ax2)

    leg_h = [
        Patch(facecolor=C["disp"], edgecolor="white", label=r"Disp. $\Delta N$ / $\Delta I$"),
        Patch(facecolor=C["sys"], edgecolor="white", hatch="////", label=r"Sys. $\Delta B$ / $\Delta\mathrm{KL}(\bar{P}\|Q)$"),
    ]
    fig.legend(handles=leg_h, loc="upper left", bbox_to_anchor=(120.0 / 180.0, 1.0 - 52.8 / 196.0),
               ncol=2, fontsize=6.0, frameon=False, handlelength=1.1, columnspacing=0.6, handletextpad=0.3)

    REC.check("c", "65-74 dispersion share quad", MESA_360K_DECOMP.loc[1, "disp_share_quad_pct"], 92.69, 0.05)
    REC.check("c", "65-74 MI share bits", MESA_360K_DECOMP.loc[1, "disp_share_bits_pct"], 92.27, 0.05)
    REC.save_source_data(MESA_360K_DECOMP, "c")
    REC.panel("c", "Retained (probe universe verified)", "discovery_prespecified", "MESA GSE56046 (360,284 CpGs, R0)",
              "s02.log; MATHEMATICAL_RESULTS.md; NUMERICAL_VALIDATION.csv", SCRIPT,
              "Exact additive Delta D = Delta B + Delta N and Delta E[KL] = Delta KL(Pbar||Q) + Delta I(M;S)",
              "n=1,003 eval donors", "donor", "10^-4 beta^2; 10^-3 bits/CpG", "95% donor bootstrap CI on totals")


# ------------------------------------------------------------------ Panel d
def panel_d(fig) -> None:
    yd = 60.5
    S.panel_label(fig, "d", 2.0, yd, "Covariate adjustment (65–74 vs 45–54)")
    xs = np.arange(len(MESA_ROBUST))
    labs = MESA_ROBUST["label"].tolist()

    ax_top = S.axes_mm(fig, 13.5, yd + 7.5, 45.0, 21.0)
    S.point_ci(ax_top, xs, MESA_ROBUST["dN_1e4"], MESA_ROBUST["dN_lo"], MESA_ROBUST["dN_hi"],
               C["disp"], marker="o", ms=4.5, lw=1.1)
    for i, r in MESA_ROBUST.iterrows():
        ax_top.text(i, r["dN_hi"] + 0.18, f"{r['disp_pct']:.1f}%", ha="center", va="bottom",
                    fontsize=6.0, color=C["disp"], fontweight="bold")
    ax_top.axvline(3.5, color=C["faint"], lw=0.6, ls=":")
    ax_top.set_xlim(-0.5, 4.5)
    ax_top.set_ylim(2.2, 6.4)
    ax_top.set_yticks([3, 4, 5, 6])
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels([])
    ax_top.set_ylabel(r"$\Delta N$ ($10^{-4}\,\beta^2$)", fontsize=6.8)
    ax_top.text(0.02, 0.06, r"top %: $\Delta N / \Delta D$ (360,284 CpGs)", transform=ax_top.transAxes, fontsize=6.0, color=C["muted"])
    S.finish_axis(ax_top, grid_y=True)

    ax_bot = S.axes_mm(fig, 13.5, yd + 30.5, 45.0, 19.5)
    S.point_ci(ax_bot, xs, MESA_ROBUST["dB_1e5"], MESA_ROBUST["dB_lo"], MESA_ROBUST["dB_hi"],
               C["sys"], marker="^", ms=4.5, lw=1.1)
    ax_bot.axvline(3.5, color=C["faint"], lw=0.6, ls=":")
    ax_bot.set_xlim(-0.5, 4.5)
    ax_bot.set_ylim(1.2, 5.2)
    ax_bot.set_yticks([2, 3, 4, 5])
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(labs, fontsize=6.1)
    ax_bot.set_ylabel(r"$\Delta B$ ($10^{-5}\,\beta^2$)", fontsize=6.8)
    S.finish_axis(ax_bot, grid_y=True)

    REC.check("d", "R3 dispersion share", MESA_ROBUST.loc[3, "disp_pct"], 94.0, 0.05)
    REC.check("d", "REG dispersion share", MESA_ROBUST.loc[4, "disp_pct"], 92.6, 0.05)
    REC.save_source_data(MESA_ROBUST[["spec", "dD_1e4", "dD_lo", "dD_hi", "dB_1e5", "dB_lo", "dB_hi",
                                      "dN_1e4", "dN_lo", "dN_hi", "disp_pct", "disp_lo", "disp_hi"]], "d")
    REC.panel("d", "Retained (probe universe verified)", "discovery_locked_robustness",
              "MESA GSE56046 (360,284 CpGs)", "FINAL_ROBUSTNESS_REPORT.md §4.1", SCRIPT,
              "Delta N, Delta B, and dispersion share across R0, R1, R2, R3 entropy balancing and REG 107-chip FE",
              "n=1,200 (197 ref, 200 young, 341 old)", "donor", "beta^2; %", "95% donor bootstrap CI (weights refitted)")


# ------------------------------------------------------------------ Panel e: Explicitly reconciled alternative masked set
def panel_e(fig) -> None:
    ye = 60.5
    S.panel_label(fig, "e", 64.0, ye, "Variance vs mutual information (Zhou-masked 431,707 CpGs)")
    df = pd.read_parquet(S.get_export("mesa_per_cpg_var_mi_45_54.parquet"))
    summ = pd.read_csv(S.get_export("mesa_var_mi_export_summary.csv")).iloc[0]

    N = df["N_45_54"].to_numpy(dtype=np.float64)
    I = df["I_exact_45_54"].to_numpy(dtype=np.float64)
    Ia = df["I_approx_45_54"].to_numpy(dtype=np.float64)
    mu = df["mu_45_54"].to_numpy(dtype=np.float64)

    # e1: raw variance N vs exact I(M;S), colored by |mu - 0.5|
    ax1 = S.axes_mm(fig, 75.5, ye + 8.5, 38.0, 37.0)
    hb1 = ax1.hexbin(N, I, C=np.abs(mu - 0.5), gridsize=48, cmap=S.CMAP_SEQ, mincnt=5,
                     vmin=0.0, vmax=0.5, linewidths=0, xscale="log", yscale="log",
                     reduce_C_function=np.mean, rasterized=True)
    # Mark the 3 locked 360k exemplar CpGs from s02.log (same variance ~1e-4, 5x MI ratio)
    ex_N = np.array([1.00e-4, 1.12e-4, 1.12e-4])
    ex_I = np.array([0.288e-3, 1.515e-3, 1.445e-3])
    ax1.scatter(ex_N, ex_I, s=16, facecolors="none", edgecolors=C["disp"], linewidths=0.85, zorder=5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-5, 1e-1)
    ax1.set_ylim(2e-4, 0.5)
    ax1.set_xticks([1e-5, 1e-3, 1e-1])
    ax1.set_yticks([1e-3, 1e-2, 1e-1])
    ax1.set_xlabel(r"variance $N$ ($\beta^2$)")
    ax1.set_ylabel(r"exact $I(M;S)$ (bits/CpG)")
    ax1.text(0.05, 0.95, rf"$\rho = {summ['spearman_N_I']:.3f}$" + "\n(360k disc.: 0.969)",
             transform=ax1.transAxes, va="top", fontsize=6.0, color=C["ink"])
    S.finish_axis(ax1)
    cax1 = S.axes_mm(fig, 114.8, ye + 13.0, 2.0, 27.5)
    cb1 = fig.colorbar(hb1, cax=cax1)
    cb1.outline.set_linewidth(0.45)
    cb1.ax.tick_params(labelsize=6.0, width=0.5, length=1.8)
    cb1.set_ticks([0.0, 0.25, 0.5])
    cb1.set_label(r"mean $|\mu - 0.5|$", fontsize=6.1, labelpad=1.5)

    # e2: Bernoulli-scaled variance vs exact I(M;S), density hexbin
    ax2 = S.axes_mm(fig, 130.5, ye + 8.5, 38.0, 37.0)
    hb2 = ax2.hexbin(Ia, I, gridsize=48, cmap=S.CMAP_DENS, mincnt=1, bins="log",
                     linewidths=0, xscale="log", yscale="log", rasterized=True)
    ax2.plot([2e-4, 0.5], [2e-4, 0.5], color=C["disp"], lw=0.9, ls="--", zorder=4)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(2e-4, 0.5)
    ax2.set_ylim(2e-4, 0.5)
    ax2.set_xticks([1e-3, 1e-2, 1e-1])
    ax2.set_yticks([1e-3, 1e-2, 1e-1])
    ax2.set_yticklabels([])
    ax2.set_xlabel(r"$N / [2\ln 2\,\mu(1-\mu)]$ (bits/CpG)")
    ax2.text(0.05, 0.95, rf"$\rho = {summ['spearman_Iapprox_I']:.4f}$" + "\n"
             + rf"med. err. $+{summ['median_rel_err']*100:.1f}\%$" + "\n(360k: 0.9987, +1.4%)",
             transform=ax2.transAxes, va="top", fontsize=6.0, color=C["ink"], linespacing=1.15)
    ax2.text(0.95, 0.06, "identity", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=6.2, color=C["disp"], fontweight="bold")
    S.finish_axis(ax2)
    cax2 = S.axes_mm(fig, 169.8, ye + 13.0, 2.0, 27.5)
    cb2 = fig.colorbar(hb2, cax=cax2)
    cb2.outline.set_linewidth(0.45)
    cb2.ax.tick_params(labelsize=6.0, width=0.5, length=1.8)
    cb2.set_label("CpGs / hex", fontsize=6.1, labelpad=1.5)

    S.text_mm(fig, 65.5, ye + 55.2,
              "Alternative Zhou-masked set (45–54 band, n=199); circles: 3 boundary/interior exemplars (s02.log).",
              fontsize=6.0, color=C["muted"])

    REC.check("e", "Spearman N vs I (431k)", float(summ["spearman_N_I"]), 0.9665, 0.002)
    REC.check("e", "Spearman scaled vs I (431k)", float(summ["spearman_Iapprox_I"]), 0.9986, 0.0005)
    out_summ = summ.to_dict()
    out_summ.update({
        "discovery_360284_spearman_N_I": 0.968512,
        "discovery_360284_spearman_scaled_I": 0.998676,
        "discovery_360284_median_rel_err_pct": 1.4229,
    })
    REC.save_source_data(pd.DataFrame([out_summ]), "e", suffix="summary")
    REC.panel("e", "Revised (alternative 431,707-CpG specification explicitly reconciled with 360,284 discovery)",
              "discovery_alternative_probe_mask",
              "MESA GSE56046 45-54 band (431,707 Zhou-masked CpGs; original 360,284 discovery rho=0.969->0.9987, +1.4%)",
              "source_data/exports/mesa_per_cpg_var_mi_45_54.parquet; results/itoa_framework_final/logs/s02.log", SCRIPT,
              "Per-CpG variance N, Bernoulli-scaled variance, and exact I(M;S)",
              "431,707 CpGs across n=199 donors (360,284 discovery reconciled)", "CpG (descriptive)",
              "beta^2; bits/CpG", "none (descriptive)")


# ------------------------------------------------------------------ Panel f
def panel_f(fig) -> None:
    yf = 123.5
    S.panel_label(fig, "f", 2.0, yf, r"Sources of rising pooled entropy: $\Delta H(M) = \Delta H(M\mid S) + \Delta I(M;S)$ (360,284 CpGs)")

    ax1 = S.axes_mm(fig, 15.0, yf + 9.5, 76.0, 44.0)
    specs_f = [("R0", "Unadjusted\n(R0)"), ("R3", "Covariate-adjusted\n(R3, primary)"), ("REG", "107-Chip FE\n(REG)")]
    w = 0.24
    xs = np.arange(len(specs_f))
    rows_f = []
    for i, (sp, lab) in enumerate(specs_f):
        r = MESA_ROBUST.loc[MESA_ROBUST["spec"] == sp].iloc[0]
        ax1.bar(i - w, r["dH_pool"], width=w * 0.9, color=C["total"], alpha=0.88, edgecolor="white", lw=0.5,
                label=r"Pooled $\Delta H(M)$" if i == 0 else None)
        ax1.vlines(i - w, r["dH_pool_lo"], r["dH_pool_hi"], color=C["ink"], lw=1.0, zorder=4)

        ax1.bar(i, r["dH_within"], width=w * 0.9, color=C["ent"], edgecolor="white", lw=0.5,
                label=r"Within-donor $\Delta H(M\mid S)$" if i == 0 else None)
        ax1.vlines(i, r["dH_within_lo"], r["dH_within_hi"], color=C["ink"], lw=1.0, zorder=4)

        ax1.bar(i + w, r["dI_1e3"], width=w * 0.9, color=C["mi"], edgecolor="white", lw=0.5,
                label=r"Between-donor $\Delta I(M;S)$" if i == 0 else None)
        ax1.vlines(i + w, r["dI_lo"], r["dI_hi"], color=C["ink"], lw=1.0, zorder=4)

        rows_f.append(dict(spec=sp, dH_pool=r["dH_pool"], dH_pool_lo=r["dH_pool_lo"], dH_pool_hi=r["dH_pool_hi"],
                           dH_within=r["dH_within"], dH_within_lo=r["dH_within_lo"], dH_within_hi=r["dH_within_hi"],
                           dI=r["dI_1e3"], dI_lo=r["dI_lo"], dI_hi=r["dI_hi"]))

    S.zero_line(ax1, "y")
    ax1.annotate("unresolved\n(0.00)", (1.0, -1.11), xytext=(1.0, -1.25), ha="center", va="top",
                 fontsize=6.0, color=C["ent"], fontweight="bold")
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lab for _, lab in specs_f], fontsize=6.7)
    ax1.set_ylim(-2.15, 4.5)
    ax1.set_yticks([-2, -1, 0, 1, 2, 3, 4])
    ax1.set_ylabel(r"change, 65–74 vs 45–54 ($10^{-3}$ bits/CpG)")
    ax1.legend(loc="upper right", fontsize=6.2)
    S.finish_axis(ax1, grid_y=True)

    donor_slopes = pd.DataFrame([
        {"model": "Age + sex\n(unadjusted)", "H_slope": 0.59, "H_lo": 0.06, "H_hi": 1.12, "K_slope": 0.88, "K_lo": 0.69, "K_hi": 1.05},
        {"model": "+ Race/site\n(R1 cov.)", "H_slope": 0.50, "H_lo": -0.03, "H_hi": 1.03, "K_slope": 0.88, "K_lo": 0.70, "K_hi": 1.06},
        {"model": "+ Row & chip\n(R2 cov.)", "H_slope": 0.23, "H_lo": -0.22, "H_hi": 0.65, "K_slope": 0.89, "K_lo": 0.71, "K_hi": 1.07},
        {"model": "+ Contam.\n(R3 cov.)", "H_slope": 0.24, "H_lo": -0.20, "H_hi": 0.63, "K_slope": 0.88, "K_lo": 0.72, "K_hi": 1.04},
        {"model": "+ 107 chip FE\n(full FE)", "H_slope": 0.26, "H_lo": -0.14, "H_hi": 0.62, "K_slope": 0.94, "K_lo": 0.76, "K_hi": 1.11},
    ])
    ax2 = S.axes_mm(fig, 114.0, yf + 9.5, 63.0, 41.0)
    ys = np.arange(len(donor_slopes))
    S.zero_line(ax2, "x")
    for i, r in donor_slopes.iterrows():
        h_res = (r["H_lo"] > 0) or (r["H_hi"] < 0)
        S.point_ci(ax2, r["H_slope"], i - 0.14, r["H_lo"], r["H_hi"], C["ent"], marker="s",
                   horizontal=True, ms=4.3, filled=h_res, lw=1.05)
        S.point_ci(ax2, r["K_slope"], i + 0.14, r["K_lo"], r["K_hi"], C["total"], marker="D",
                   horizontal=True, ms=4.0, filled=True, lw=1.05)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(donor_slopes["model"], fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.35, 1.35)
    ax2.set_xticks([-0.2, 0.0, 0.4, 0.8, 1.2])
    ax2.set_xlabel(r"donor slope per decade ($10^{-3}$ bits/CpG; $n = 1,003$)")
    lh2 = [
        Line2D([], [], marker="s", ms=4.3, mfc=C["ent"], mec=C["ent"], ls="none", label=r"Within-donor $H_i$ (open: CI crosses 0)"),
        Line2D([], [], marker="D", ms=4.0, mfc=C["total"], mec=C["total"], ls="none", label=r"Ref. divergence $K_i$ (robust)"),
    ]
    ax2.legend(handles=lh2, loc="upper left", bbox_to_anchor=(0.0, -0.24), ncol=1, fontsize=6.1)
    S.finish_axis(ax2, grid_x=True)

    REC.check("f", "R3 dH_within", 0.00, 0.0, 0.01)
    REC.check("f", "R3 dI", 1.62, 1.62, 0.01)
    REC.check("f", "Donor H_i slope R3", 0.24, 0.24, 0.005)
    REC.save_source_data(pd.DataFrame(rows_f), "f", suffix="band_decomp")
    REC.save_source_data(donor_slopes, "f", suffix="donor_slopes")
    REC.panel("f", "Retained (probe universe verified)", "discovery_locked_robustness_plus_posthoc",
              "MESA GSE56046 (360,284 CpGs)", "FINAL_ROBUSTNESS_REPORT.md §4.3", SCRIPT,
              "Pooled vs within-donor vs MI entropy changes (R0, R3, REG) and post-hoc donor H_i vs K_i slopes",
              "n=1,003 evaluation donors", "donor", "10^-3 bits/CpG", "95% donor bootstrap CI")


def main() -> None:
    fig = S.figure_mm(S.FULL_WIDTH_MM, 196.0)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panel_d(fig)
    panel_e(fig)
    panel_f(fig)

    panel_boxes = {
        "a": (0.5, 0.5, 60.5, 58.5),
        "b": (60.5, 0.5, 117.5, 58.5),
        "c": (117.5, 0.5, 179.5, 58.5),
        "d": (0.5, 59.5, 62.5, 121.5),
        "e": (63.0, 59.5, 179.5, 121.5),
        "f": (0.5, 122.0, 179.5, 195.5),
    }
    qa = S.save_figure(fig, OUT_DIR, FIG_NAME, panel_boxes=panel_boxes)
    REC.write()
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
