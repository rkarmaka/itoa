#!/usr/bin/env python3
"""Extended Data Figure 10 — Clinical benchmarking & clock vs non-clock comparison.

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
    ctab = fs.REPO / "results" / "clinical_validation" / "tables"
    disc = pd.read_csv(ctab / "clock_clinical_discordance.csv")
    cv = pd.read_csv(ctab / "clinical_validation_nested_cv.csv")
    sc = pd.read_csv(ctab / "similar_clock_age_decoupling.csv")
    clk = pd.read_csv(ctab / "clock_vs_nonclock_and_regional.csv")

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_10")

    # Panel a: 6 key clinical trial endpoints
    df_a = disc.iloc[[0, 1, 3, 7, 8, 9]].copy().reset_index(drop=True)
    df_a["short_label"] = [
        "B-PROOF: Homocyst. (85)", "14w Ex.: 6-min walk (40)", "14w Ex.: Systolic BP (40)",
        "HIV ART: HIV RNA (180)", "8w Obes. Ex.: VO2 (12)", "8w Obes. Ex.: BMI (13)",
    ]
    prov.save_source_data(df_a, "a", "clinical_endpoint_vs_clock_and_itoa")

    # Panel b: Full 22 primary longitudinal + 3 observational audit + 10 displayed endpoints
    cv_ca = cv[cv["adjustment"] == "cell_adjusted"].copy()
    n_prim_22 = int((cv_ca["tier_family"] == "Primary_Longitudinal").sum())
    n_obs_3 = int((cv_ca["tier_family"] == "Observational").sum())
    n_pos_fdr_prim = int(((cv_ca["tier_family"] == "Primary_Longitudinal") & (cv_ca["M3_minus_M1"] > 0) & (cv_ca["M3_minus_M1_q"] < 0.05)).sum())
    n_pos_fdr_all = int(((cv_ca["M3_minus_M1"] > 0) & (cv_ca["M3_minus_M1_q"] < 0.05)).sum())

    b_rows, seen = [], set()
    for _, r in cv_ca.iterrows():
        key = (r["cohort"], r["target"], r["task"])
        if key not in seen:
            seen.add(key)
            b_rows.append(r)
    df_b = pd.DataFrame(b_rows)
    keep_targets = [
        ("GSE74548", "clin_homocysteine"), ("GSE199700", "clin_6mwt"), ("GSE199700", "clin_sbp"),
        ("GSE176168", "clin_response_bin"), ("GSE191297", "clin_remission_bin"),
        ("GSE217633", "clin_log10_hiv_rna"), ("GSE217633", "clin_hiv_positive_bin"),
        ("GSE328810", "clin_vo2_peak"), ("GSE336176", "clin_active_infl_bin"), ("GSE336176", "clin_antitnf_resp_bin"),
    ]
    df_b_plot = pd.DataFrame([
        df_b[(df_b["cohort"] == coh) & (df_b["target"] == tgt)].iloc[0]
        for coh, tgt in keep_targets
    ]).reset_index(drop=True)
    prov.save_source_data(df_b_plot, "b", "nested_cv_cell_adjusted_10_displayed")
    prov.save_source_data(cv_ca, "b", "nested_cv_cell_adjusted_all_25_endpoints")

    c_sub = cv[(cv["cohort"] == "GSE217633") & (cv["target"] == "clin_hiv_positive_bin")].copy()
    prov.save_source_data(c_sub, "c", "gse217633_hiv_auc_cell_confounding")

    # Panel d (moved from Fig 5d): Clock vs non-clock across 9 clinical cohorts
    prov.save_source_data(clk, "d", "clock_vs_nonclock_and_regional_9cohorts")

    # Panel e: Unexplained D variance beyond clocks across the 6 cohorts in similar_clock_age_decoupling.csv.
    # Use each cohort's full-cohort (max n_participants) unadjusted rows so smaller outcome-restricted subsets
    # (e.g. GSE336176 anti-TNF n=46 vs full n=119; GSE217633 HIV+ n=183 vs full n=226) are never averaged into
    # the full-cohort bar.
    sc_all = sc[(sc["itoa_feature"] == "itoa_D__All") & (sc["adjustment"] == "unadjusted")].copy()
    sc_max_n = sc_all.groupby("cohort")["n_participants"].transform("max")
    sc_full = sc_all[sc_all["n_participants"] == sc_max_n].copy()
    e_sub = (
        sc_full
       .groupby("cohort", as_index=False)
       .agg(
            n=("n_participants", "max"),
            unexp_pct=("unexplained_D_variance_pct", "mean"),
            unexp_pct_min=("unexplained_D_variance_pct", "min"),
            unexp_pct_max=("unexplained_D_variance_pct", "max"),
            r2=("r2_D_explained_by_clocks", "mean"),
            n_full_outcomes=("clinical_outcome", "nunique"),
        )
       .sort_values("unexp_pct", ascending=False)
       .reset_index(drop=True)
    )
    prov.save_source_data(e_sub, "e", "unexplained_D_variance_beyond_clocks_6cohorts")

    # Exact verification assertions
    hiv_un = c_sub[c_sub["adjustment"] == "unadjusted"].iloc[0]
    hiv_ca = c_sub[c_sub["adjustment"] == "cell_adjusted"].iloc[0]
    prov.check("b", "n_primary_longitudinal_endpoints", n_prim_22, 22, 0)
    prov.check("b", "n_observational_endpoints", n_obs_3, 3, 0)
    prov.check("b", "n_celladj_positive_fdr_prim22", n_pos_fdr_prim, 0, 0)
    prov.check("b", "n_celladj_positive_fdr_all25", n_pos_fdr_all, 0, 0)
    prov.check("c", "HIV_unadj_M3_minus_M1", float(hiv_un["M3_minus_M1"]), 0.0821, 0.002)
    prov.check("c", "HIV_celladj_M3_minus_M1", float(hiv_ca["M3_minus_M1"]), 0.0028, 0.002)
    prov.check("d", "n_clock_nonclock_cohorts", len(clk), 9, 0)
    prov.check("d", "min_nonclock_share_pct", float(clk["nonclock_share_of_total_D_pct"].min()), 99.139, 0.01)
    prov.check("e", "n_decoupling_cohorts", len(e_sub), 6, 0)
    prov.check("e", "max_unexp_D_variance_full_cohort_pct", float(e_sub["unexp_pct"].max()), 70.54, 0.05)
    prov.check("e", "min_unexp_D_variance_full_cohort_pct", float(e_sub["unexp_pct"].min()), 36.06, 0.05)

    # ------------------------------------------------------------------ Layout (180 x 198 mm, 5 clean panels a-e)
    fig = fs.figure_mm(180.0, 198.0)

    # Panel a (top-left)
    fs.panel_label(fig, "a", 2.0, 2.0, "Clinical improvements vs clock & ITOA responses")
    ax_a = fs.axes_mm(fig, 38.5, 11.5, 50.0, 48.0)
    fs.finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    for i, r in df_a.iterrows():
        cd = float(r["clinical_favorable_d"])
        ax_a.plot(min(cd, 1.95), i - 0.18, "D", ms=4.2, color=fs.COLORS["young"], zorder=4, label="Clinical endpoint" if i == 0 else None)
        if cd > 1.95:
            ax_a.text(1.92, i - 0.18, f" +{cd:.2f}→", fontsize=6.0, color=fs.COLORS["young"], fontweight="bold", ha="right", va="center")
        ax_a.plot(float(r["PhenoAge_d"]), i, "s", ms=3.5, color=fs.COLORS["sys"], zorder=3, label="PhenoAge" if i == 0 else None)
        ax_a.plot(float(r["DunedinPACE_d"]), i + 0.06, "^", ms=3.5, color=fs.COLORS["ent"], zorder=3, label="DunedinPACE" if i == 0 else None)
        ax_a.plot(float(r["ITOA_D_cellres_d"]), i + 0.18, "o", ms=3.8, color=fs.COLORS["disp"], zorder=4, label="ITOA D (cell-adj)" if i == 0 else None)

    ax_a.set_yticks(np.arange(len(df_a)))
    ax_a.set_yticklabels(df_a["short_label"].tolist(), fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-1.05, 2.08)
    ax_a.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_xlabel("Standardized intervention shift (Cohen's d)", fontsize=6.3)
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.0, handletextpad=0.15, borderaxespad=0.2)

    # Panel b (top-right): 10 displayed out of complete 22 primary longitudinal (+3 observational = 25)
    fs.panel_label(fig, "b", 94.5, 2.0, "Nested CV M3 − M1 (10 shown of 22 prim. + 3 obs.)")
    ax_b = fs.axes_mm(fig, 134.5, 11.5, 43.0, 48.0)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    b_lbls = [
        "GSE74548: Homocyst. (R²)", "GSE199700: 6MWT (R²)", "GSE199700: SBP (R²)",
        "GSE176168: RA resp. (AUC)", "GSE191297: IBD rem. (AUC)", "GSE217633: HIV RNA (R²)",
        "GSE217633: HIV+ (AUC)", "GSE328810: VO2 n=13 (R²)", "GSE336176: IBD infl. (AUC)", "GSE336176: anti-TNF (AUC)",
    ]
    for i, r in df_b_plot.iterrows():
        est, lo, hi = float(r["M3_minus_M1"]), float(r["M3_minus_M1_ci_low"]), float(r["M3_minus_M1_ci_high"])
        col = fs.COLORS["sys"] if r["task"] == "binary" else fs.COLORS["disp"]
        mk = "s" if r["task"] == "binary" else "o"
        fs.point_ci(ax_b, est, i, max(lo, -0.27), min(hi, 0.16), color=col, marker=mk, horizontal=True, ms=3.4,
                    filled=(lo > 0 or hi < 0))
    ax_b.set_yticks(np.arange(len(df_b_plot)))
    ax_b.set_yticklabels(b_lbls, fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.28, 0.17)
    ax_b.set_xticks([-0.2, -0.1, 0.0, 0.1])
    ax_b.set_xlabel("Δ CV score (cell-adj. M3 − M1; 95% CI)", fontsize=6.2)
    ax_b.text(-0.265, 0.25, "0 / 22 primary\n(0 / 25 total)\npositive FDR\n(blue: AUC,\norange: R²)", fontsize=6.0,
              color=fs.COLORS["muted"], ha="left", va="top", linespacing=1.12)

    # Panel c (middle-left): Cell confounding on HIV AUC
    fs.panel_label(fig, "c", 2.0, 69.5, "Cell adjustment removes unadjusted HIV AUC gap")
    ax_c = fs.axes_mm(fig, 14.0, 79.5, 74.0, 45.0)
    fs.finish_axis(ax_c, grid_y=True)

    models = ["M0_score", "M1_score", "M2_score", "M3_score"]
    xs_c = np.arange(4)
    w_c = 0.32
    un_vals = [float(hiv_un[m]) for m in models]
    ca_vals = [float(hiv_ca[m]) for m in models]
    ax_c.bar(xs_c - w_c / 2, un_vals, width=w_c, color=fs.COLORS["disp"], label="Unadjusted (no cell fractions)", zorder=3)
    ax_c.bar(xs_c + w_c / 2, ca_vals, width=w_c, color=fs.COLORS["sys"], label="Cell-adjusted (Salas 6-cell)", zorder=3)
    for i in range(4):
        ax_c.text(i - w_c / 2, un_vals[i] + 0.015, f"{un_vals[i]:.2f}", fontsize=6.0, color=fs.COLORS["disp"], ha="center", va="bottom")
        ax_c.text(i + w_c / 2, ca_vals[i] + 0.015, f"{ca_vals[i]:.2f}", fontsize=6.0, color=fs.COLORS["sys"], ha="center", va="bottom")
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(["M0\n(Base)", "M1\n(Clocks)", "M2\n(ITOA)", "M3\n(Both)"], fontsize=6.2)
    ax_c.set_ylim(0.30, 1.08)
    ax_c.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("Nested-CV ROC-AUC (GSE217633, n=226)", fontsize=6.3)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.0,
                handlelength=1.0, columnspacing=0.8, borderaxespad=0.0)

    # Panel d (bottom, full left-to-mid): Clock vs non-clock CpGs (9 cohorts)
    fs.panel_label(fig, "d", 2.0, 134.5, "Clock vs non-clock CpGs across 9 clinical cohorts")
    ax_d1 = fs.axes_mm(fig, 14.0, 144.0, 74.0, 12.0)
    ax_d2 = fs.axes_mm(fig, 14.0, 162.5, 74.0, 27.5)
    fs.finish_axis(ax_d1)
    fs.finish_axis(ax_d2, grid_y=True)

    med_nc = float(clk["nonclock_share_of_total_D_pct"].median())
    ax_d1.barh([0], [med_nc], color=fs.COLORS["ctrl"], height=0.58)
    ax_d1.barh([0], [100.0 - med_nc], left=[med_nc], color=fs.COLORS["sys"], height=0.58)
    ax_d1.set_xlim(0, 100)
    ax_d1.set_ylim(-0.6, 0.7)
    ax_d1.set_yticks([])
    ax_d1.set_xticks([0, 50, 100])
    ax_d1.set_xticklabels(["0%", "50%", "100%"], fontsize=6.0)
    ax_d1.spines["left"].set_visible(False)
    ax_d1.text(49.5, 0.0, "99.1–99.5% outside clocks (~190× more CpGs)",
               fontsize=6.0, color="white", fontweight="bold", ha="center", va="center")
    ax_d1.set_title("Aggregate share of total D (9 cohorts: ~395k non-clock vs ~2.1k clock CpGs)", fontsize=6.1, pad=1.5)

    cats_d = [
        ("D_pre_All_1e4", "All CpGs", fs.COLORS["total"]),
        ("D_pre_Clock_1e4", "Clock union", fs.COLORS["sys"]),
        ("D_pre_NonClock_Matched_1e4", "Matched\nnon-clock", fs.COLORS["ctrl"]),
        ("D_pre_PRC2_Biv_1e4", "PRC2 / Biv.", fs.COLORS["disp"]),
        ("D_pre_Active_TSS_1e4", "Active TSS", fs.COLORS["ent"]),
    ]
    xs_d = np.arange(len(cats_d))
    clk_std = clk[clk["cohort"] != "GSE328810"].copy()
    for _, row in clk_std.iterrows():
        ax_d2.plot(xs_d, [float(row[c]) for c, _, _ in cats_d], color="#D4D4D4", lw=0.6, zorder=1)
    for xi, (col_name, _, col) in enumerate(cats_d):
        vals = clk_std[col_name].to_numpy(dtype=float)
        jit = np.linspace(-0.14, 0.14, len(vals))
        ax_d2.scatter(xi + jit, vals, s=11, color=col, alpha=0.72, edgecolors="none", zorder=2)
        ax_d2.hlines(float(np.median(vals)), xi - 0.24, xi + 0.24, color=fs.COLORS["ink"], lw=1.4, zorder=4)
    ax_d2.set_xticks(xs_d)
    ax_d2.set_xticklabels([lbl for _, lbl, _ in cats_d], fontsize=6.0)
    ax_d2.set_ylim(0, 145)
    ax_d2.set_yticks([0, 40, 80, 120])
    ax_d2.set_ylabel(r"Per-CpG $D$ ($10^{-4}\,\beta^2$)", fontsize=6.3)
    ax_d2.text(4.4, 138, "n=8 cohorts (excl. GSE328810\n" + r"$239\times 10^{-4}$); bar: median", fontsize=6.0,
               color=fs.COLORS["muted"], ha="right", va="top")

    # Panel e (right bottom): Unexplained D variance across the 6 decoupling cohorts (explicitly reconciled!)
    fs.panel_label(fig, "e", 94.5, 69.5, f"D variance orthogonal to clocks ({len(e_sub)} decoupling cohorts)")
    ax_e = fs.axes_mm(fig, 122.0, 79.5, 55.5, 96.0)
    fs.finish_axis(ax_e, grid_x=True)

    ys_e = np.arange(len(e_sub))
    ax_e.barh(ys_e, e_sub["unexp_pct"], height=0.56, color=fs.COLORS["sys"], alpha=0.85, zorder=3)
    for i, r in e_sub.iterrows():
        ax_e.text(r["unexp_pct"] + 1.2, i, f"{r['unexp_pct']:.1f}%", fontsize=6.2, fontweight="bold",
                  color=fs.COLORS["sys"], va="center", ha="left")
    ax_e.set_yticks(ys_e)
    ax_e.set_yticklabels([f"{r['cohort']} (n={int(r['n'])})" for _, r in e_sub.iterrows()], fontsize=6.2)
    ax_e.invert_yaxis()
    ax_e.set_xlim(0, 88)
    ax_e.set_xticks([0, 20, 40, 60, 80])
    ax_e.set_xlabel("Unexplained D variance beyond clocks (%)", fontsize=6.3)
    fs.text_mm(fig, 95.5, 184.5,
               "Cohort subsets reconciled: 6 decoupling cohorts (shown);\n7 nested-CV cohorts (+GSE191297); 9 clock/non-clock cohorts (Panel d).\nOrthogonal variance does NOT establish clinical predictive superiority.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic", linespacing=1.2)

    panel_boxes = {
        "a": (0.0, 0.0, 92.5, 68.0),
        "b": (92.5, 0.0, 180.0, 68.0),
        "c": (0.0, 68.0, 92.5, 133.0),
        "d": (0.0, 133.0, 92.5, 198.0),
        "e": (92.5, 68.0, 180.0, 198.0),
    }
    prov.panel("a", "Retained", "Hash-locked clinical validation", "4 Tier-1 intervention cohorts",
               "results/clinical_validation/tables/clock_clinical_discordance.csv", "plotting_code/16_make_ed10.py",
               "Standardized pre->post Cohen's d for clinical endpoints, clocks, and cell-adjusted ITOA D",
               "n=12 to 180 participants", "Biological participants", "Cohen's d", "Paired standardized shift")
    prov.panel("b", "Revised (explicitly distinguishes 10 displayed vs complete 22 primary + 3 observational endpoints)",
               "Hash-locked clinical validation (nested 10x5 CV)", "7 Tier-1 clinical cohorts (22 primary + 3 observational endpoints)",
               "results/clinical_validation/tables/clinical_validation_nested_cv.csv", "plotting_code/16_make_ed10.py",
               "Cell-adjusted incremental CV delta (M3 minus M1); 0/22 primary positive FDR gains",
               "n=13 to 226 participants (10 displayed of 25 tested)", "Biological participants", "Delta AUC or Delta R^2", "95% CV CI & BH-FDR q")
    prov.panel("c", "Retained", "Hash-locked cell-confounding audit", "GSE217633 HIV status (n=226)",
               "results/clinical_validation/tables/clinical_validation_nested_cv.csv", "plotting_code/16_make_ed10.py",
               "Nested-CV ROC-AUC across M0-M3 unadjusted vs Salas 6-cell adjusted", "n=226 participants", "Biological participants", "ROC-AUC", "10x5-fold nested CV")
    prov.panel("d", "Integrated from Main Figure 5d", "Hash-locked Clinical Validation (bulk blood/saliva)",
               "9 clinical cohorts (GSE149747, GSE176168, GSE191297, GSE199700, GSE210245, GSE217633, GSE240184, GSE328810, GSE74548)",
               "results/clinical_validation/tables/clock_vs_nonclock_and_regional.csv", "plotting_code/16_make_ed10.py",
               "Aggregate non-clock share (~99.3% due to ~190x CpG count) AND per-CpG D vs matched controls",
               "9 cohorts (n=13 to 181)", "Biological participants", "% & 10^-4 beta^2", "Cohort-level distribution & medians")
    prov.panel("e", "Revised (reconciles 6 decoupling cohorts vs 7 nested-CV vs 9 clock/non-clock cohorts)",
               "Hash-locked orthogonality audit", "6 clinical decoupling cohorts",
               "results/clinical_validation/tables/similar_clock_age_decoupling.csv", "plotting_code/16_make_ed10.py",
               "Percentage of methylome-wide D variance unexplained by chronological age + all clocks",
               "6 cohorts (n=13 to 226)", "Biological participants", "% variance", "1 - R^2 (negative clinical superiority preserved)")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_10"), "Extended_Data_Figure_10", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
