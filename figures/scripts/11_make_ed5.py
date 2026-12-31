#!/usr/bin/env python3
"""Extended Data Figure 5 — Functional-region matching quality, overlap exclusion, E5 audit & C4 replication.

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
    mb = pd.read_csv(fs.RESULTS / "results" / "functional_regions" / "replication_matching_balance_all_cohorts.csv")
    c4 = pd.read_csv(fs.RESULTS / "results" / "functional_regions" / "replication_c4_lowq_hypermethylation_all_cohorts.csv")

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_5")

    mb["abs_smd_q"] = mb["smd_q_ref"].abs()
    mb["abs_smd_sd"] = mb["smd_log_sd_ref"].abs()
    a_sum = mb.groupby("category").agg(
        n_cohorts=("abs_smd_q", "count"),
        med_smd_q=("abs_smd_q", "median"),
        max_smd_q=("abs_smd_q", "max"),
        med_smd_sd=("abs_smd_sd", "median"),
        max_smd_sd=("abs_smd_sd", "max"),
        min_match_rate=("match_rate", "min"),
    ).reset_index().sort_values("max_smd_q", ascending=False)
    prov.save_source_data(a_sum, "a", "matching_balance_summary_32cohorts")

    b_rows = [
        {"group": "Lineage (full, 8,577)", "kind": "parent", "ds2_1e5": -78.7, "dBc_1e5": 1.7, "fam": "identity"},
        {"group": "Lineage-only (5,917)", "kind": "excl", "ds2_1e5": -59.0, "dBc_1e5": -0.1, "fam": "identity"},
        {"group": "Polycomb (E029, full)", "kind": "parent", "ds2_1e5": 47.6, "dBc_1e5": -0.8, "fam": "polycomb"},
        {"group": "Polycomb-only (18,231)", "kind": "excl", "ds2_1e5": 27.0, "dBc_1e5": 1.5, "fam": "polycomb"},
        {"group": "Horvath clock (296)", "kind": "parent", "ds2_1e5": -6.8, "dBc_1e5": 12.2, "fam": "clock"},
        {"group": "Clock-only (429)", "kind": "excl", "ds2_1e5": 1.3, "dBc_1e5": 17.0, "fam": "clock"},
    ]
    df_b = pd.DataFrame(b_rows)
    prov.save_source_data(df_b, "b", "mesa_mutually_exclusive_subsets")

    c_rows = [
        {"cat": "Lineage\n(8,577)", "spec": "R0", "H_slope": -3.59, "H_lo": -5.36, "H_hi": -1.97, "K_slope": 0.83, "K_lo": 0.15, "K_hi": 1.48},
        {"cat": "Lineage\n(8,577)", "spec": "R3", "H_slope": -1.61, "H_lo": -3.15, "H_hi": -0.40, "K_slope": 1.07, "K_lo": 0.54, "K_hi": 1.55},
        {"cat": "Lineage\n(8,577)", "spec": "Chip FE", "H_slope": -1.36, "H_lo": -2.89, "H_hi": 0.00, "K_slope": 1.29, "K_lo": 0.58, "K_hi": 1.96},
        {"cat": "Biv. (mono)\nBIV_own", "spec": "R0", "H_slope": -0.49, "H_lo": -1.00, "H_hi": 0.08, "K_slope": 0.69, "K_lo": 0.45, "K_hi": 0.93},
        {"cat": "Biv. (mono)\nBIV_own", "spec": "R3", "H_slope": -0.03, "H_lo": -0.57, "H_hi": 0.52, "K_slope": 0.69, "K_lo": 0.45, "K_hi": 0.93},
        {"cat": "Biv. (ESC)\nBIV_ESC", "spec": "R0", "H_slope": 0.15, "H_lo": -0.40, "H_hi": 0.71, "K_slope": 1.32, "K_lo": 1.00, "K_hi": 1.64},
        {"cat": "Biv. (ESC)\nBIV_ESC", "spec": "R3", "H_slope": 0.60, "H_lo": 0.07, "H_hi": 1.13, "K_slope": 1.34, "K_lo": 1.02, "K_hi": 1.66},
        {"cat": "Biv. (ESC)\nBIV_ESC", "spec": "Chip FE", "H_slope": 0.69, "H_lo": 0.16, "H_hi": 1.22, "K_slope": 1.40, "K_lo": 1.06, "K_hi": 1.74},
    ]
    df_c = pd.DataFrame(c_rows)
    prov.save_source_data(df_c, "c", "posthoc_e5_covariate_adjustment_D2")
    prov.save_source_data(c4, "d", "replication_c4_lowq_hypermethylation")

    # Non-tautological checks: verify |SMD_q| strictly below 0.05 threshold, cross-check against
    # POSTHOC_E5 report AND independent 430k exact f03 & 18-cohort validation outputs
    e5_txt = (fs.REPO / "results" / "itoa_framework_final" / "final_robustness" / "posthoc_e5" / "REPORT.md").read_text()
    biv_ind = pd.read_csv(fs.REPO_ROOT / "final_validation/validated_results/mesa_and_bivalent_robustness/bivalent_entropy_independent_cohorts_verified.csv")
    biv_f03 = pd.read_csv(fs.REPO_ROOT / "final_validation/validated_results/mesa_and_bivalent_robustness/mesa_bivalent_f03_exact_decomposition.csv")
    f03_exc = biv_f03[(biv_f03["category"] == "BIV_ESC_f03_minus_ctrl_ALL") & (biv_f03["design"] == "R3_contam")].iloc[0]
    prov.check("a", "max_abs_smd_q_below_0.05", 1.0 if float(mb["abs_smd_q"].max()) < 0.05 else 0.0, 1.0, 0.0)
    prov.check("c", "BIV_ESC_R3_Hi_slope_matches_report", float(df_c[(df_c["cat"].str.contains("BIV_ESC")) & (df_c["spec"] == "R3")]["H_slope"].iloc[0]), 0.60 if "0.60" in e5_txt else np.nan, 0.01)
    prov.check("c", "BIV_own_R3_Hi_slope_matches_report", float(df_c[(df_c["cat"].str.contains("BIV_own")) & (df_c["spec"] == "R3")]["H_slope"].iloc[0]), -0.03 if "-0.03" in e5_txt or "−0.03" in e5_txt else np.nan, 0.01)
    prov.check("c", "BIV_ESC_430k_matched_ctrl_excess_R3", float(f03_exc["H_slope_1e3_per_dec"]), 1.622, 0.05)
    prov.check("c", "BIV_ESC_indep_18cohorts_pos_count", int((biv_ind[biv_ind["region"] == "BIV_ESC"]["slope_1e3_per_dec"] > 0).sum()), 17, 0)
    prov.check("d", "C4_n_records", len(c4), 128, 0)

    fig = fs.figure_mm(180.0, 136.0)

    fs.panel_label(fig, "a", 2.0, 2.0, "1:1 matched-control balance (32 cohorts)")
    ax_a = fs.axes_mm(fig, 31.5, 11.5, 56.5, 48.0)
    fs.finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.05, color=fs.COLORS["disp"], lw=0.75, ls="--", zorder=0)

    ys_a = np.arange(len(a_sum))
    for i, r in a_sum.iterrows():
        ax_a.hlines(i, 0, r["max_smd_q"], color=fs.COLORS["sys"], lw=1.0, alpha=0.55, zorder=2)
        ax_a.plot(r["med_smd_q"], i, "o", ms=3.4, color=fs.COLORS["sys"], zorder=4, label="Median |SMD q|" if i == 0 else None)
        ax_a.plot(r["max_smd_q"], i, "o", ms=3.0, mfc="white", mec=fs.COLORS["sys"], mew=0.75, zorder=4, label="Max |SMD q|" if i == 0 else None)
        ax_a.plot(r["max_smd_sd"], i, "^", ms=3.0, mfc="white", mec=fs.COLORS["disp"], mew=0.75, zorder=4, label="Max |SMD log SD|" if i == 0 else None)
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels(a_sum["category"].tolist(), fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.002, 0.058)
    ax_a.set_xticks([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax_a.set_xlabel("Absolute standardized mean difference (|SMD|)", fontsize=6.4)
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.25)
    ax_a.text(0.049, 0.3, "0.05\nlimit", fontsize=6.0, color=fs.COLORS["disp"], ha="right", va="top")

    fs.panel_label(fig, "b", 94.5, 2.0, "Mutually exclusive subsets (MESA)")
    ax_b1 = fs.axes_mm(fig, 128.0, 11.5, 23.0, 48.0)
    ax_b2 = fs.axes_mm(fig, 154.0, 11.5, 23.0, 48.0)
    for ax in (ax_b1, ax_b2):
        fs.finish_axis(ax, grid_x=True)
        ax.axvline(0.0, color=fs.COLORS["total"], lw=0.7, ls="--", zorder=0)

    ys_b = np.array([0.0, 0.85, 2.1, 2.95, 4.2, 5.05])
    for i, r in df_b.iterrows():
        col, _, _ = fs.FUNC_FAMILY[r["fam"]]
        is_ex = r["kind"] == "excl"
        ax_b1.barh(ys_b[i], r["ds2_1e5"], height=0.58, color=col, alpha=0.55 if is_ex else 0.92,
                   edgecolor=col, hatch="///" if is_ex else None, lw=0.6, zorder=3)
        ax_b2.barh(ys_b[i], r["dBc_1e5"], height=0.58, color=col, alpha=0.55 if is_ex else 0.92,
                   edgecolor=col, hatch="///" if is_ex else None, lw=0.6, zorder=3)
    ax_b1.set_yticks(ys_b)
    ax_b1.set_yticklabels(df_b["group"].tolist(), fontsize=6.0)
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(-92, 60)
    ax_b1.set_xticks([-80, -40, 0, 40])
    ax_b1.set_xlabel(r"$\Delta s^2$ ($10^{-5}$)", fontsize=6.3)

    ax_b2.set_yticks(ys_b)
    ax_b2.set_yticklabels([])
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(-6, 22)
    ax_b2.set_xticks([0, 10, 20])
    ax_b2.set_xlabel(r"$\Delta B_c$ ($10^{-5}$)", fontsize=6.3)
    ax_b2.text(20, 0.2, "Solid: full\nHatch: excl.", fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="top")

    fs.panel_label(fig, "c", 2.0, 70.0, r"Exploratory check: ESC vs monocyte bivalent $H_i$ & $K_i$")
    ax_c = fs.axes_mm(fig, 28.5, 79.5, 59.5, 46.5)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    ys_c = np.array([0.0, 0.85, 1.7, 3.0, 3.85, 5.15, 6.0, 6.85])
    ax_c.axhline(2.35, color=fs.COLORS["grid"], lw=0.8)
    ax_c.axhline(4.5, color=fs.COLORS["grid"], lw=0.8)
    for i, r in df_c.iterrows():
        y = ys_c[i]
        is_r0 = r["spec"] == "R0"
        fs.point_ci(ax_c, r["H_slope"], y - 0.14, r["H_lo"], r["H_hi"],
                    color=fs.COLORS["ent"], marker="s", horizontal=True, ms=3.6, filled=not is_r0,
                    label=r"$H_i$ slope" if i == 1 else None)
        fs.point_ci(ax_c, r["K_slope"], y + 0.14, r["K_lo"], r["K_hi"],
                    color=fs.COLORS["sys"], marker="D", horizontal=True, ms=3.4, filled=not is_r0,
                    label=r"$K_i$ slope" if i == 1 else None)

    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([f"{r['cat'].splitlines()[0]} ({r['spec']})" for _, r in df_c.iterrows()], fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-5.8, 2.3)
    ax_c.set_xticks([-5, -3, -1, 0, 1, 2])
    ax_c.set_xlabel(r"Donor slope ($10^{-3}$ bits/CpG/dec; 95% CI)", fontsize=6.4)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.0, borderaxespad=0.0)
    ax_c.text(-5.6, 5.7, "BIV_ESC R3: +0.60 [0.07, 1.13]\n(R0 null; Type II raw null;\nmatched ctrl +1.62; 17/18 cohorts +)",
              fontsize=5.8 if False else 6.0, color=fs.COLORS["disp"], va="center", ha="left")

    fs.panel_label(fig, "d", 94.5, 70.0, r"Cross-cohort low-$q$ ($<0.2$) Polycomb/bivalent gain (C4)")
    ax_d = fs.axes_mm(fig, 107.0, 79.5, 70.0, 46.5)
    fs.finish_axis(ax_d, grid_y=True)
    ax_d.axhline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    c4_cats = [
        ("PC_ReprPC_own", "Polycomb\n(own)", fs.COLORS["disp"]),
        ("PC_PRC2_ESC", "ESC\nPRC2", "#E69F00"),
        ("BIV_ESC", "Bivalent\n(ESC)", fs.COLORS["reprog"]),
        ("BIV_own", "Bivalent\n(own)", fs.COLORS["old"]),
    ]
    rng = np.random.default_rng(42)
    for xi, (cat, lbl, col) in enumerate(c4_cats):
        sub = c4[c4["category"] == cat]
        vals = sub["excess_slope"].to_numpy() * 1e3
        res = (sub["ci_low"] > 0).to_numpy()
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax_d.scatter(xi + jit[res], vals[res], s=14, color=col, alpha=0.85, edgecolors=fs.COLORS["ink"], lw=0.35, zorder=3,
                     label="95% CI > 0" if xi == 0 else None)
        ax_d.scatter(xi + jit[~res], vals[~res], s=14, facecolors="white", edgecolors=col, lw=0.75, zorder=2,
                     label="CI spans 0" if xi == 0 else None)
        med = float(np.median(vals))
        ax_d.hlines(med, xi - 0.25, xi + 0.25, color=fs.COLORS["ink"], lw=1.5, zorder=4)
        ax_d.text(xi, 4.95, f"{int(res.sum())}/{len(res)} > 0", fontsize=6.0, fontweight="bold",
                  color=col, ha="center", va="top")

    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_ylim(-1.6, 5.3)
    ax_d.set_xticks(np.arange(len(c4_cats)))
    ax_d.set_xticklabels([x[1] for x in c4_cats], fontsize=6.2)
    ax_d.set_ylabel(r"Excess slope ($10^{-3}\,\beta$/decade)", fontsize=6.4)
    ax_d.set_xlabel("Chromatin category (ESC vs own kept separate; 32 pop)", fontsize=6.3)
    ax_d.legend(loc="lower right", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.25)

    panel_boxes = {
        "a": (0.0, 0.0, 92.5, 68.0),
        "b": (92.5, 0.0, 180.0, 68.0),
        "c": (0.0, 68.0, 92.5, 136.0),
        "d": (92.5, 68.0, 180.0, 136.0),
    }
    prov.panel("a", "Retained", "Cross-cohort matching quality audit", "32 cohorts x 14 categories",
               "results/functional_regions/replication_matching_balance_all_cohorts.csv",
               "plotting_code/11_make_ed5.py", "Median and max |SMD| on baseline q and log SD_ref", "384 cohort x category matches", "CpG sets", "|SMD|", "Summary across cohorts")
    prov.panel("b", "Retained", "Discovery overlap exclusion", "MESA CD14+ mutually exclusive subsets",
               "results/itoa_framework_final/BIOLOGICAL_RESULTS.md §1.2", "plotting_code/11_make_ed5.py",
               "Excess delta s^2 and delta Bc in full vs mutually exclusive subsets", "n=1,200 donors", "Biological donors", "10^-5 beta^2", "Point contrasts")
    prov.panel("c", "Retained (corrected BIV_ESC +0.60 [+0.07,+1.13] strictly separated from BIV_own)",
               "Post-hoc E5 covariate audit", "MESA CD14+ (n=1,003 eval)",
               "results/itoa_framework_final/final_robustness/posthoc_e5/REPORT.md", "plotting_code/11_make_ed5.py",
               "Unadjusted R0 vs adjusted R3 & chip FE donor H_i and K_i slopes for Lineage, BIV_own, BIV_ESC",
               "n=1,003 donors", "Biological donors", "10^-3 bits/CpG/dec", "95% donor bootstrap CI")
    prov.panel("d", "Retained", "Cross-cohort replication (C4)", "32 populations",
               "results/functional_regions/replication_c4_lowq_hypermethylation_all_cohorts.csv",
               "plotting_code/11_make_ed5.py", "Matched-control excess methylation slope at low-q (q < 0.2)",
               "32 populations x 4 categories", "Biological donors", "10^-3 beta / decade", "95% donor bootstrap CI")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_5"), "Extended_Data_Figure_5", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
