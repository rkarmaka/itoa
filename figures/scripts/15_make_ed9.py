#!/usr/bin/env python3
"""Extended Data Figure 9 — Artificial tissue-mixture validation & cellular composition.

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
    mix = pd.read_csv(ctab / "gse110554_mixture_benchmark.csv")
    dj = json.loads((ctab / "gse110554_deconv_benchmark.json").read_text())
    disc = pd.read_csv(ctab / "clock_clinical_discordance.csv")
    sens = pd.read_csv(ctab / "sensitivity_analyses.csv")

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_9")

    cells = ["Neu", "CD4T", "CD8T", "NK", "Bcell", "Mono"]
    a_rows = []
    for c in cells:
        s = dj["deconvolution_validation"]["Salas_EPIC_6cell"]["per_cell"][c]
        r = dj["deconvolution_validation"]["Reinius_450K_6cell"]["per_cell"][c]
        a_rows.append({"cell": c, "salas_r": s["pearson_r"], "salas_mae_pct": s["mae"] * 100.0,
                       "reinius_r": r["pearson_r"], "reinius_mae_pct": r["mae"] * 100.0})
    df_a = pd.DataFrame(a_rows)
    prov.save_source_data(df_a, "a", "gse110554_deconvolution_accuracy_dna_fractions")
    prov.save_source_data(mix[["gsm", "Neu", "CD4T", "Mono", "D__All", "D__Clock_Union", "D__PRC2_Biv_E003", "D__Leukocyte_Lineage"]], "b", "gse110554_mixture_departure")

    c_sub = disc.drop_duplicates(subset=["cohort", "stratum"])[
        ["cohort", "stratum", "n", "ITOA_D_all_d", "ITOA_D_cellres_d", "ITOA_D_PRC2_d"]
    ].copy()
    c_sub["label"] = c_sub["cohort"].map({
        "GSE74548": "B-PROOF RCT\n(n=85)", "GSE199700": "14w Exercise\n(n=40)",
        "GSE217633": "96w HIV ART\n(n=180)", "GSE328810": "8w Obesity Ex.\n(n=13)",
    })
    prov.save_source_data(c_sub, "c", "unadjusted_vs_mixture_residualized_d")

    d_sub = sens[sens["sensitivity_type"] == "gse328810_raw_idat_vs_author_cellcorr"].copy()
    prov.save_source_data(d_sub, "d", "gse328810_raw_vs_author_cellcorr")

    prov.check("a", "Salas_overall_r", dj["deconvolution_validation"]["Salas_EPIC_6cell"]["overall"]["overall_r"], 0.9955, 0.001)
    prov.check("b", "Lineage_r_with_Neu", dj["mixture_perturbation"]["ITOA_D__Leukocyte_Lineage"]["r_with_neutrophil_frac"], -0.8585, 0.002)
    prov.check("c", "HIV_ART_unadj_d", float(c_sub[c_sub["cohort"] == "GSE217633"]["ITOA_D_all_d"].iloc[0]), -0.3142, 0.002)
    prov.check("c", "HIV_ART_cellres_d", float(c_sub[c_sub["cohort"] == "GSE217633"]["ITOA_D_cellres_d"].iloc[0]), 0.1458, 0.002)

    fig = fs.figure_mm(180.0, 136.0)

    fs.panel_label(fig, "a", 2.0, 2.0, "GSE110554 artificial DNA-mixture deconvolution accuracy")
    ax_a = fs.axes_mm(fig, 14.0, 11.5, 74.0, 45.0)
    fs.finish_axis(ax_a, grid_y=True)

    xs_a = np.arange(len(cells))
    w = 0.34
    ax_a.bar(xs_a - w / 2, df_a["salas_mae_pct"], width=w, color=fs.COLORS["sys"], label="Salas EPIC (r=0.996, MAE=1.3%)", zorder=3)
    ax_a.bar(xs_a + w / 2, df_a["reinius_mae_pct"], width=w, color=fs.COLORS["ctrl"], label="Reinius 450K (r=0.978, MAE=3.1%)", zorder=3)
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels(cells, fontsize=6.2)
    ax_a.set_ylim(0, 6.4)
    ax_a.set_yticks([0, 2, 4, 6])
    ax_a.set_ylabel("MAE (% DNA fraction)", fontsize=6.3)
    ax_a.set_xlabel("Purified leukocyte subset (12 DNA mixtures; not cell counts)", fontsize=6.2)
    ax_a.legend(loc="upper right", frameon=False, fontsize=6.0, borderaxespad=0.25)

    fs.panel_label(fig, "b", 94.0, 2.0, "DNA-fraction shifts drive bulk lineage & PRC2 departure")
    ax_b = fs.axes_mm(fig, 106.5, 11.5, 71.0, 45.0)
    fs.finish_axis(ax_b, grid_x=True, grid_y=True)

    neu = mix["Neu"].to_numpy() * 100.0
    for col_k, lbl, col, mk in [
        ("D__Leukocyte_Lineage", "Leukocyte lineage (r = −0.86)", fs.COLORS["young"], "D"),
        ("D__All", "Genome-wide All (r = +0.13)", fs.COLORS["total"], "o"),
        ("D__PRC2_Biv_E003", "PRC2 / Bivalent (r = +0.59)", fs.COLORS["disp"], "^"),
    ]:
        yv = mix[col_k].to_numpy() * 1e4
        ax_b.scatter(neu, yv, s=18, marker=mk, color=col, alpha=0.85, label=lbl, zorder=3)
        m_, b_ = np.polyfit(neu, yv, 1)
        xline = np.linspace(neu.min(), neu.max(), 30)
        ax_b.plot(xline, m_ * xline + b_, color=col, lw=1.0, ls="--", alpha=0.75, zorder=2)

    ax_b.set_xlim(15, 92)
    ax_b.set_ylim(25, 215)
    ax_b.set_yticks([40, 80, 120, 160, 200])
    ax_b.set_xlabel("Ground-truth neutrophil DNA fraction (%)", fontsize=6.3)
    ax_b.set_ylabel(r"Bulk mixture $D$ ($10^{-4}\,\beta^2$)", fontsize=6.3)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.25)

    fs.panel_label(fig, "c", 2.0, 67.5, "Effect of linear mixture-model residualization in trials")
    ax_c = fs.axes_mm(fig, 14.0, 77.5, 74.0, 44.5)
    fs.finish_axis(ax_c, grid_y=True)
    ax_c.axhline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    xs_c = np.arange(len(c_sub))
    w_c = 0.32
    ax_c.bar(xs_c - w_c / 2, c_sub["ITOA_D_all_d"], width=w_c, color=fs.COLORS["disp"], label="Unadjusted bulk D", zorder=3)
    ax_c.bar(xs_c + w_c / 2, c_sub["ITOA_D_cellres_d"], width=w_c, color=fs.COLORS["sys"], label="Mixture-model residualized D", zorder=3)
    for idx, (_, r) in enumerate(c_sub.iterrows()):
        u, cr = r["ITOA_D_all_d"], r["ITOA_D_cellres_d"]
        ax_c.text(idx - w_c / 2, u + (0.04 if u >= 0 else -0.05), f"{u:+.2f}", fontsize=6.0, color=fs.COLORS["disp"],
                  ha="center", va="bottom" if u >= 0 else "top")
        ax_c.text(idx + w_c / 2, cr + (0.04 if cr >= 0 else -0.05), f"{cr:+.2f}", fontsize=6.0, color=fs.COLORS["sys"],
                  ha="center", va="bottom" if cr >= 0 else "top")

    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(c_sub["label"].tolist(), fontsize=6.0)
    ax_c.set_ylim(-1.05, 0.42)
    ax_c.set_yticks([-0.8, -0.4, 0.0, 0.4])
    ax_c.set_ylabel("Pre→Post effect (Cohen's d)", fontsize=6.4)
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.25)
    fs.text_mm(fig, 2.5, 130.5,
               "Residuals measure net deviations under linear mixture model, not necessarily pure within-cell-type aging.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic")

    fs.panel_label(fig, "d", 94.0, 67.5, "Raw IDAT vs author cell-corrected betas (GSE328810)")
    ax_d = fs.axes_mm(fig, 108.5, 77.5, 69.0, 44.5)
    fs.finish_axis(ax_d, grid_y=True)

    d_items = [
        ("itoa_D__All", "ITOA D\n(All)", 226.17, 74.23, 0.006996, 0.000926),
        ("itoa_KL_rev__All", "ITOA KL\n(All)", 1135.1, 353.4, 0.03029, 0.004285),
        ("itoa_D__PRC2_Biv_E003", "ITOA D\n(PRC2)", 132.19, 91.13, 0.004269, 0.001088),
        ("clock_PhenoAge", "PhenoAge\nclock", 33.50, 18.75, 7.008, 1.889),
        ("clock_Horvath1", "Horvath1\nclock", 47.70, 43.53, 5.315, 1.698),
    ]
    xs_d = np.arange(len(d_items))
    mean_ret = [100.0 * ac / rw for _, _, rw, ac, _, _ in d_items]
    sd_ret = [100.0 * s_ac / s_rw for _, _, _, _, s_rw, s_ac in d_items]
    ax_d.bar(xs_d - 0.17, mean_ret, width=0.32, color=fs.COLORS["sys"], label="Retained mean (%)", zorder=3)
    ax_d.bar(xs_d + 0.17, sd_ret, width=0.32, color=fs.COLORS["disp"], label="Retained SD (%)", zorder=3)
    ax_d.axhline(100.0, color=fs.COLORS["faint"], lw=0.7, ls=":")
    for i in range(len(d_items)):
        ax_d.text(i - 0.17, mean_ret[i] + 2, f"{mean_ret[i]:.0f}%", fontsize=6.0, color=fs.COLORS["sys"], ha="center", va="bottom")
        ax_d.text(i + 0.17, sd_ret[i] + 2, f"{sd_ret[i]:.0f}%", fontsize=6.0, color=fs.COLORS["disp"], ha="center", va="bottom")

    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels([x[1] for x in d_items], fontsize=6.0)
    ax_d.set_ylim(0, 118)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_ylabel("Author cell-corr. / Raw IDAT (%)", fontsize=6.3)
    ax_d.legend(loc="upper left", frameon=False, fontsize=6.0, ncol=2, borderaxespad=0.2)

    panel_boxes = {
        "a": (0.0, 0.0, 92.0, 65.5),
        "b": (92.0, 0.0, 180.0, 65.5),
        "c": (0.0, 65.5, 92.0, 136.0),
        "d": (92.0, 65.5, 180.0, 136.0),
    }
    prov.panel("a", "Revised (explicitly notes DNA mixing fractions vs cell-count fractions)",
               "Hash-locked deconvolution benchmark", "GSE110554 (12 artificial DNA mixtures)",
               "results/clinical_validation/tables/gse110554_deconv_benchmark.json", "plotting_code/15_make_ed9.py",
               "Per-subset deconvolution MAE (% DNA fraction) and overall Pearson r", "12 DNA mixtures x 6 leukocyte subsets",
               "Artificial DNA mixtures", "% DNA fraction", "Exact benchmark")
    prov.panel("b", "Revised (DNA fraction axis label)", "Hash-locked tissue-mixture benchmark",
               "GSE110554 (12 artificial DNA mixtures)",
               "results/clinical_validation/tables/gse110554_mixture_benchmark.csv", "plotting_code/15_make_ed9.py",
               "Bulk D__All, D__PRC2_Biv, D__Leukocyte_Lineage vs ground-truth neutrophil DNA fraction", "12 DNA mixtures",
               "Artificial DNA mixtures", "10^-4 beta^2 vs %", "OLS trend & r")
    prov.panel("c", "Revised (explicit mixture-model residual interpretation caveat)", "Hash-locked clinical validation",
               "4 Tier-1 clinical intervention cohorts",
               "results/clinical_validation/tables/clock_clinical_discordance.csv", "plotting_code/15_make_ed9.py",
               "Pre-to-post Cohen's d for unadjusted vs linear mixture-model residualized ITOA D", "n=13 to 180 paired participants",
               "Biological participants", "Cohen's d", "Paired standardized effect")
    prov.panel("d", "Retained", "Hash-locked preprocessing sensitivity", "GSE328810 (n=26 arrays, 13 paired women)",
               "results/clinical_validation/tables/sensitivity_analyses.csv", "plotting_code/15_make_ed9.py",
               "Retained mean and SD comparing author cell-corrected betas to raw IDATs", "n=26 arrays", "Biological participants", "% retained", "Exact ratio")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_9"), "Extended_Data_Figure_9", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
