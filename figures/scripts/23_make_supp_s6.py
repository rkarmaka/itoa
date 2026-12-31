#!/usr/bin/env python3
"""Supplementary Figure S6 — Human fibroblast transient reprogramming (GSE165179) & external OSKM audit.

Data sources (locked summaries in repository):
  - results/rejuvenation/GSE165179/adult_reference/SUMMARY.md (Gill et al. 2022, 3 adult donors, 735,348 EPIC CpGs;
    adult starting-fibroblast reference ONLY — youthful-reference rejuvenation testing is blocked!)
  - results/rejuvenation/cross_dataset_bulk_tissue/GSE156557_SUMMARY.md
    (bulk mouse liver/pancreas/spleen OSKM, 13w vs 54w; all 95% CIs span zero)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


def load_gse156557_from_summary(path: Path) -> pd.DataFrame:
    rows = []
    pat = re.compile(
        r"^- (Liver|Pancreas|Spleen), (MSE|JSD): age change ([\-0-9.e+]+); treated minus old ([\-0-9.e+]+) \(95% CI ([\-0-9.e+]+), ([\-0-9.e+]+)\)"
    )
    for line in path.read_text().splitlines():
        m = pat.match(line.strip())
        if m:
            rows.append((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6))))
    return pd.DataFrame(rows, columns=["tissue", "metric", "age_change", "osk_minus_old", "ci_low", "ci_high"])


def main() -> None:
    # Load freshly raw-reproduced 16-row GSE165179 table (Gill et al. 2022; 787,853 Zhou-masked detQC EPIC CpGs)
    gse165179 = pd.read_csv(
        fs.REPO_ROOT / "final_validation/validated_results/gse165179_and_adversarial_math/gse165179_reproduced_16rows.csv"
    )
    # Parse GSE156557 (Chondronasiou et al. 2022) directly from summary file (zero hardcoded literals)
    gse156557 = load_gse156557_from_summary(
        fs.RESULTS / "results" / "rejuvenation" / "cross_dataset_bulk_tissue" / "GSE156557_SUMMARY.md"
    )

    prov = fs.ProvenanceRecorder("Supplementary_Figure_S6")
    prov.save_source_data(gse165179, "a_b", "gse165179_fibroblast_adult_reference_16rows")
    prov.save_source_data(gse156557, "c", "gse156557_mouse_oskm_bulk_tissues")

    rec17 = gse165179[(gse165179["stage"] == "recovered") & (gse165179["comparison"] == "successful_vs_mock") & (gse165179["days"] == 17)].iloc[0]
    prov.check("a", "gse165179_n_rows", len(gse165179), 16, 0)
    prov.check("a", "rec_mock_d17_delta_D_reproduced_vs_archived", float(rec17["mean_delta_D"]), 0.02328, 0.0005)
    prov.check("b", "rec_mock_d17_delta_H_reproduced_vs_archived", float(rec17["mean_delta_H"]), -0.06817, 0.001)
    prov.check("c", "gse156557_all_cis_span_zero", int(((gse156557["ci_low"] < 0) & (gse156557["ci_high"] > 0)).sum()), 6, 0)

    fig = fs.figure_mm(180.0, 142.0)

    # Panel a: GSE165179 Adult-reference distortion trajectories across OSKM duration
    fs.panel_label(fig, "a", 2.0, 2.0, "GSE165179 human fibroblasts: adult-ref. distortion (n=3 donors)")
    ax_a = fs.axes_mm(fig, 15.0, 11.5, 72.5, 49.0)
    fs.finish_axis(ax_a, grid_y=True)
    ax_a.axhline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    specs_a = [
        ("recovered", "successful_vs_mock", fs.COLORS["reprog"], "D", "-", -0.22, "Recovered: succ. vs mock"),
        ("recovered", "successful_vs_failed", fs.COLORS["old"], "s", "--", -0.07, "Recovered: succ. vs failed"),
        ("intermediate", "successful_vs_mock", fs.COLORS["sys"], "o", "-", 0.08, "Interm.: succ. vs mock"),
        ("intermediate", "successful_vs_failed", fs.COLORS["ent"], "^", "--", 0.22, "Interm.: succ. vs failed"),
    ]
    for stg, cmp_, col, mk, ls, xoff, lbl in specs_a:
        sub = gse165179[(gse165179["stage"] == stg) & (gse165179["comparison"] == cmp_)].sort_values("days")
        xs = sub["days"].to_numpy(dtype=float) + xoff
        ys = sub["mean_delta_D"].to_numpy() * 1e3
        ylo = ys - sub["donor_min_D"].to_numpy() * 1e3
        yhi = sub["donor_max_D"].to_numpy() * 1e3 - ys
        ax_a.errorbar(xs, ys, yerr=[ylo, yhi], fmt=mk + ls, color=col, ms=3.8, lw=1.2,
                      elinewidth=0.9, capsize=2.0, label=lbl, zorder=3)
    ax_a.set_xlim(9.0, 18.0)
    ax_a.set_ylim(-1.0, 30.0)
    ax_a.set_xticks([10, 13, 15, 17])
    ax_a.set_xticklabels(["10 d", "13 d", "15 d", "17 d"], fontsize=6.2)
    ax_a.set_yticks([0, 5, 10, 15, 20, 25])
    ax_a.set_xlabel("OSKM induction duration (bars: donor min–max)", fontsize=6.3)
    ax_a.set_ylabel(r"$\Delta$ adult-ref. distortion ($10^{-3}\,\beta^2$)", fontsize=6.3)
    ax_a.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.2)
    ax_a.text(17.7, 1.0, "9/9 recovered mock\ncontrasts > 0\n(adult ref., not young)",
              fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="bottom")

    # Panel b: Entropy vs adult-reference distortion divergence in GSE165179
    fs.panel_label(fig, "b", 93.0, 2.0, "GSE165179: distortion increases while entropy decreases")
    ax_b = fs.axes_mm(fig, 106.5, 11.5, 70.5, 49.0)
    fs.finish_axis(ax_b, grid_x=True, grid_y=True)
    ax_b.axhline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_b.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    for stg, cmp_, col, mk, ls, _, lbl in specs_a:
        sub = gse165179[(gse165179["stage"] == stg) & (gse165179["comparison"] == cmp_)].sort_values("days")
        ax_b.plot(sub["mean_delta_D"] * 1e3, sub["mean_delta_H"] * 1e3, color=col, ls=ls, lw=1.15, marker=mk, ms=4.0, label=lbl, zorder=3)
        # Annotate day 17 endpoints cleanly
        r17 = sub[sub["days"] == 17].iloc[0]
        if cmp_ == "successful_vs_mock":
            dy = 4.5 if stg == "intermediate" else -5.5
            ax_b.text(r17["mean_delta_D"] * 1e3, r17["mean_delta_H"] * 1e3 + dy,
                      f"{'Interm.' if stg == 'intermediate' else 'Recov.'} 17d",
                      fontsize=6.0, color=col, fontweight="bold", ha="center", va="center")
    ax_b.set_xlim(0, 27)
    ax_b.set_ylim(-82, 46)
    ax_b.set_xticks([0, 5, 10, 15, 20, 25])
    ax_b.set_yticks([-75, -50, -25, 0, 25])
    ax_b.set_xlabel(r"$\Delta$ adult-ref. distortion ($10^{-3}\,\beta^2$)", fontsize=6.3)
    ax_b.set_ylabel(r"$\Delta$ methylation entropy ($10^{-3}$ bits)", fontsize=6.3)
    ax_b.text(26.2, -12.0, "Opposite signs in 8/9\nrecovered mock contrasts\n(lower H ≠ adult fidelity)",
              fontsize=6.0, color=fs.COLORS["reprog"], fontweight="bold", ha="right", va="top")

    # Panel c: GSE156557 bulk mouse OSKM (Liver, Pancreas, Spleen)
    fs.panel_label(fig, "c", 2.0, 72.0, "GSE156557 bulk mouse OSKM (13w vs 54w; all CIs span 0)")
    ax_c = fs.axes_mm(fig, 28.5, 82.0, 59.0, 48.0)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    ys_c = np.array([0.0, 0.85, 2.0, 2.85, 4.0, 4.85])
    ax_c.axhline(1.42, color=fs.COLORS["grid"], lw=0.7)
    ax_c.axhline(3.42, color=fs.COLORS["grid"], lw=0.7)
    for i, r in gse156557.iterrows():
        col = fs.COLORS["sys"] if r["metric"] == "MSE" else fs.COLORS["reprog"]
        mk = "o" if r["metric"] == "MSE" else "D"
        fs.point_ci(ax_c, r["osk_minus_old"] * 1e3, ys_c[i], r["ci_low"] * 1e3, r["ci_high"] * 1e3,
                    color=col, marker=mk, horizontal=True, ms=3.5, filled=False)
        ax_c.plot(r["age_change"] * 1e3, ys_c[i], "x", color=fs.COLORS["old"], ms=4.0, mew=1.0, zorder=4)
    ax_c.plot([], [], "o", color=fs.COLORS["sys"], mfc="white", ms=3.5, label="OSKM − Old (MSE; 95% CI)")
    ax_c.plot([], [], "D", color=fs.COLORS["reprog"], mfc="white", ms=3.5, label="OSKM − Old (JSD; 95% CI)")
    ax_c.plot([], [], "x", color=fs.COLORS["old"], ms=4.0, mew=1.0, label="Age (54w − 13w) point")
    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([f"{r['tissue']}: {r['metric']}" for _, r in gse156557.iterrows()], fontsize=6.1)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-13.0, 7.5)
    ax_c.set_xticks([-10, -5, 0, 5])
    ax_c.set_xlabel(r"Bulk-tissue contrast ($\times 10^{-3}$; reversal ratios withheld)", fontsize=6.2)
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)

    # Panel d: External reprogramming validation status inventory (compact table)
    fs.panel_label(fig, "d", 93.0, 72.0, "External reprogramming validation inventory & blockers")
    ax_d = fs.axes_mm(fig, 94.0, 81.0, 84.0, 51.0)
    ax_d.axis("off")
    ax_d.set_xlim(0, 100)
    ax_d.set_ylim(0, 100)

    headers = [(2, "Dataset"), (26, "System"), (52, "Status"), (73, "Key finding / blocker")]
    ax_d.axhline(91, xmin=0.01, xmax=0.99, color=fs.COLORS["ink"], lw=0.9)
    for x, h in headers:
        ax_d.text(x, 94, h, fontsize=6.2, fontweight="bold", color=fs.COLORS["ink"], ha="left", va="center")

    inv_rows = [
        ("Mouse OSK\n(Fig. 6)", "Ear fibr. RRBS\n(n=19 libs)", "Primary", "−1.09 dB (87% sys.);\nno Dox-only ctrl", fs.COLORS["reprog"]),
        ("GSE165179\n(Gill 2022)", "Human fibr.\nEPIC (n=3)", "Adult-ref\nonly", "9/9 rec. > mock D, H↓;\nno young fibroblast ref.", fs.COLORS["sys"]),
        ("GSE156557\n(Chondron. 22)", "Mouse OSKM\nbulk (3 tis.)", "Analyzed\n(null)", "All 95% CIs span 0;\nno restoration proven", fs.COLORS["disp"]),
        ("GSE231658 /\nGSE190665", "Mouse OSKM\nexternal", "Not locally\navailable", "External bulk/RRBS;\nnot evaluated here", fs.COLORS["ctrl"]),
        ("GSE247179\n(Mitchell 24)", "Chemical\nreprog.", "Exploratory", "No verified independent\nyoung reference", fs.COLORS["ctrl"]),
    ]
    y_pos = [79, 61, 43, 25, 9]
    for (ds, sys_, st, note, col), y in zip(inv_rows, y_pos):
        ax_d.axhline(y - 8, xmin=0.01, xmax=0.99, color=fs.COLORS["grid"], lw=0.5)
        ax_d.text(2, y, ds, fontsize=6.0, fontweight="bold", color=fs.COLORS["ink"], ha="left", va="center")
        ax_d.text(26, y, sys_, fontsize=6.0, color=fs.COLORS["muted"], ha="left", va="center")
        ax_d.text(52, y, st, fontsize=6.0, fontweight="bold", color=col, ha="left", va="center")
        ax_d.text(73, y, note, fontsize=6.0, color=fs.COLORS["ink"], ha="left", va="center")

    fs.text_mm(fig, 2.0, 137.5,
               "GSE165179 uses starting adult fibroblasts (O1/O2/O3, ages 53/53/38) as fixed anchor; genuine rejuvenation testing requires independent young fibroblasts.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic")

    panel_boxes = {
        "a": (0.0, 0.0, 91.0, 70.0),
        "b": (91.0, 0.0, 180.0, 70.0),
        "c": (0.0, 70.0, 91.0, 135.5),
        "d": (91.0, 70.0, 180.0, 135.5),
    }
    prov.panel("a", "Recovered from locked GSE165179 summary", "Adult-reference fidelity audit (young ref blocked)",
               "GSE165179 human dermal fibroblasts (3 donors, 735,348 EPIC CpGs)",
               "results/rejuvenation/GSE165179/adult_reference/SUMMARY.md",
               "plotting_code/23_make_supp_s6.py", "Mean delta adult-reference distortion & donor min-max across 10-17d OSKM",
               "n=3 adult donors (O1/O2/O3)", "Biological donors", "10^-3 beta^2", "Within-donor paired means & range")
    prov.panel("b", "Recovered from locked GSE165179 summary", "Entropy vs fidelity dissociation",
               "GSE165179 human dermal fibroblasts (16 paired contrasts)",
               "results/rejuvenation/GSE165179/adult_reference/SUMMARY.md",
               "plotting_code/23_make_supp_s6.py", "Joint trajectory of adult-reference distortion vs methylation entropy",
               "n=3 adult donors", "Biological donors", "10^-3 beta^2 vs 10^-3 bits", "Opposite signs in 8/9 recovered mock")
    prov.panel("c", "Recovered from locked GSE156557 summary", "Cross-dataset bulk mouse OSKM",
               "GSE156557 liver, pancreas, spleen (female i4F mice)",
               "results/rejuvenation/cross_dataset_bulk_tissue/GSE156557_SUMMARY.md",
               "plotting_code/23_make_supp_s6.py", "Bulk-tissue MSE & JSD age and OSKM-minus-old contrasts (all CIs span 0)",
               "n=2 ref, 3 Y, 4 old, 5 treated per tissue", "Biological animals", "10^-3 units", "95% Welch CI; reversal ratios withheld")
    prov.panel("d", "Audit inventory", "External validation transparency",
               "All reprogramming datasets", "results/rejuvenation/; ITOA_OSK_ADDENDUM/",
               "plotting_code/23_make_supp_s6.py", "Status and explicit blockers for external reprogramming validation cohorts",
               "5 studies", "Studies", "Qualitative status", "No fabricated results")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Supplementary_Figure_S6"), "Supplementary_Figure_S6", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
