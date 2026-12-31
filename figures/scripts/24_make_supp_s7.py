#!/usr/bin/env python3
"""Supplementary Figure S7 — Complete regional lineage-marker analyses across MESA & replication cohorts.

Data sources:
  - results/identity_fidelity/05_monocyte_age/results.json (320-site monocyte identity fidelity & signed shift)
  - results/functional_regions/mesa_16_categories_matched_contrasts.csv
  - results/functional_regions/replication_i4_residual_dispersion_all_cohorts.csv
Guardrail compliance: Reduced dispersion or small shifts at lineage-marker CpGs do NOT establish preservation
or loss of cellular identity without independent biological/functional evidence.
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
    id_res = json.loads((fs.REPO / "results" / "identity_fidelity" / "05_monocyte_age" / "results.json").read_text())
    key_df = pd.DataFrame(id_res["key"])
    mesa16 = pd.read_csv(fs.RESULTS / "results" / "functional_regions" / "mesa_16_categories_matched_contrasts.csv")
    i4_all = pd.read_csv(fs.RESULTS / "results" / "functional_regions" / "replication_i4_residual_dispersion_all_cohorts.csv")
    i4_id = i4_all[i4_all["category"] == "ID_lineage"].copy().reset_index(drop=True)

    prov = fs.ProvenanceRecorder("Supplementary_Figure_S7")
    prov.save_source_data(key_df, "a_b", "mesa_320_identity_fidelity_models")
    prov.save_source_data(mesa16, "c", "mesa_16_categories_matched_contrasts")
    prov.save_source_data(i4_id, "d", "replication_i4_id_lineage_residual_dispersion")

    # Exact verification assertions
    pf = key_df[key_df["model"] == "primary_full"].set_index("outcome")
    prov.check("a", "n_identity_sites", int(id_res["n_identity_sites"]), 320, 0)
    prov.check("a", "primary_E_slope_1e4", float(pf.loc["E", "estimate"]) * 1e4, -4.225, 0.02)
    prov.check("a", "primary_E_chromatin_1e4", float(pf.loc["E_chromatin", "estimate"]) * 1e4, -0.457, 0.02)
    prov.check("b", "primary_S_id_pp", float(pf.loc["S_id", "estimate"]) * 100, -0.323, 0.01)
    prov.check("d", "n_id_lineage_i4_pops", len(i4_id), 16, 0)  # 14 replication + MESA discovery + GSE59065 CD4 expl.

    fig = fs.figure_mm(180.0, 144.0)

    # Panel a: MESA 320-site monocyte identity excess departure (primary vs chromatin-matched) across models
    fs.panel_label(fig, "a", 2.0, 2.0, "MESA 320 monocyte identity sites: matching attenuates excess E")
    ax_a = fs.axes_mm(fig, 36.0, 11.5, 51.5, 49.0)
    fs.finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_a.axvspan(-2.69, 2.69, color="#F3F4F6", zorder=0)

    a_specs = [
        ("primary_full", "E", "Primary full: E (unmatched chr.)", fs.COLORS["sys"], "o"),
        ("primary_full", "E_chromatin", "Primary full: E (chrom.-matched)", fs.COLORS["disp"], "D"),
        ("primary_full_reference_resampled", "E", "Ref.-resampled: E", fs.COLORS["sys"], "s"),
        ("no_chip", "E", "No-chip adj.: E", fs.COLORS["ent"], "o"),
        ("no_chip", "E_chromatin", "No-chip: E (chrom.-matched)", fs.COLORS["disp"], "D"),
        ("unadjusted", "E", "Unadjusted: E", fs.COLORS["ctrl"], "o"),
        ("unadjusted", "E_chromatin", "Unadj.: E (chrom.-matched)", fs.COLORS["disp"], "D"),
        ("usable_chips_full", "E_chromatin", "Usable chips (n=682): E chrom.", fs.COLORS["disp"], "D"),
    ]
    ys_a = np.arange(len(a_specs))
    for i, (mod, out, lbl, col, mk) in enumerate(a_specs):
        r = key_df[(key_df["model"] == mod) & (key_df["outcome"] == out)].iloc[0]
        est, lo, hi = float(r["estimate"]) * 1e4, float(r["ci_low"]) * 1e4, float(r["ci_high"]) * 1e4
        fs.point_ci(ax_a, est, i, lo, hi, color=col, marker=mk, horizontal=True, ms=3.4, filled=bool(r["ci_excludes_zero"]))
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels([x[2] for x in a_specs], fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-9.8, 8.2)
    ax_a.set_xticks([-8, -4, 0, 4, 8])
    ax_a.set_xlabel(r"Excess departure slope $E$ ($10^{-4}\,\beta^2$/dec; 95% CI)", fontsize=6.1)
    ax_a.text(7.8, 0.2, "Shaded: ±Δ\n(±2.7×10⁻⁴)".replace("⁻⁴", ""), fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="top")

    # Clean up the text above without missing superscript glyph
    ax_a.texts[-1].set_text("Shaded: ±Δ\n" + r"($\pm 2.7\times 10^{-4}$)")

    # Panel b: Signed monocyte identity shift S_id vs matched controls
    fs.panel_label(fig, "b", 93.0, 2.0, "MESA signed monocyte-marker shift (within ±0.67 pp margin)")
    ax_b = fs.axes_mm(fig, 127.0, 11.5, 50.5, 49.0)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_b.axvspan(-0.671, 0.671, color="#EEF6FA", zorder=0)

    b_specs = [
        ("primary_full", "S_id", "Primary: S_id (320 sites)", fs.COLORS["sys"]),
        ("primary_full", "S_control", "Primary: S_control", fs.COLORS["ctrl"]),
        ("primary_full", "S_diff", "Primary: S_id − S_ctrl", fs.COLORS["disp"]),
        ("no_chip", "S_id", "No-chip: S_id", fs.COLORS["sys"]),
        ("unadjusted", "S_id", "Unadjusted: S_id", fs.COLORS["ent"]),
        ("usable_chips_full", "S_id", "Usable chips: S_id", fs.COLORS["sys"]),
    ]
    ys_b = np.arange(len(b_specs))
    for i, (mod, out, lbl, col) in enumerate(b_specs):
        r = key_df[(key_df["model"] == mod) & (key_df["outcome"] == out)].iloc[0]
        est, lo, hi = float(r["estimate"]) * 100, float(r["ci_low"]) * 100, float(r["ci_high"]) * 100
        fs.point_ci(ax_b, est, i, lo, hi, color=col, marker="o", horizontal=True, ms=3.5, filled=bool(r["ci_excludes_zero"]))
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([x[2] for x in b_specs], fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.82, 0.35)
    ax_b.set_xticks([-0.67, -0.3, 0.0, 0.3])
    ax_b.set_xticklabels(["−0.67", "−0.3", "0.0", "+0.3"], fontsize=6.0)
    ax_b.set_xlabel("Signed atlas shift (pp / decade; 95% CI)", fontsize=6.2)
    ax_b.text(0.32, 5.4, "Shaded: prespecified\n±0.67 pp equivalence", fontsize=6.0, color=fs.COLORS["sys"], ha="right", va="bottom")

    # Panel c: MESA two lineage-marker definitions vs chromatin categories (matched excess Δs² and ΔBc)
    fs.panel_label(fig, "c", 2.0, 71.0, "MESA: both lineage-marker definitions vs chromatin classes")
    ax_c = fs.axes_mm(fig, 31.5, 81.0, 56.0, 50.0)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    c_cats = [
        ("Identity_published_Loyfer", "Published markers (42)"),
        ("Identity_locked_Loyfer", "Locked lineage (8,577)"),
        ("Active_TSS", "Active TSS"),
        ("Enhancer_H3K4me1", "Enhancers (H3K4me1)"),
        ("Bivalent_ESC", "Bivalent ESC (38.3k)"),
        ("ReprPC_E029", "Polycomb ReprPC"),
        ("Horvath_clock", "Horvath clock (296)"),
        ("PhenoAge_clock", "PhenoAge clock (433)"),
    ]
    m16 = mesa16.set_index("category")
    ys_c = np.arange(len(c_cats))
    for i, (cid, lbl) in enumerate(c_cats):
        r = m16.loc[cid]
        fs.point_ci(ax_c, float(r["delta_s2_R0_1e5"]), i - 0.14, float(r["delta_s2_R0_lo"]), float(r["delta_s2_R0_hi"]),
                    color=fs.COLORS["disp"], marker="o", horizontal=True, ms=3.2, filled=True)
        fs.point_ci(ax_c, float(r["delta_Bc_R0_1e5"]), i + 0.14, float(r["delta_Bc_R0_lo"]), float(r["delta_Bc_R0_hi"]),
                    color=fs.COLORS["sys"], marker="s", horizontal=True, ms=3.0, filled=True)
    ax_c.plot([], [], "o", color=fs.COLORS["disp"], ms=3.5, label=r"Excess $\Delta s^2$")
    ax_c.plot([], [], "s", color=fs.COLORS["sys"], ms=3.3, label=r"Excess $\Delta B_c$")
    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([x[1] for x in c_cats], fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-124, 68)
    ax_c.set_xticks([-100, -50, 0, 50])
    ax_c.set_xlabel(r"Matched excess vs controls ($10^{-5}\,\beta^2$; 95% CI)", fontsize=6.1)
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)

    # Panel d: Cross-cohort Claim I4 lineage-marker residual dispersion excess (14 immune populations)
    fs.panel_label(fig, "d", 93.0, 71.0, "Cross-cohort lineage-marker excess dispersion (Claim I4)")
    ax_d = fs.axes_mm(fig, 127.0, 81.0, 50.5, 50.0)
    fs.finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    def nice_pop(row) -> tuple[str, str]:
        s = row["study_id"]
        p = row["population_dir"]
        gse = s.split("_")[0].upper()
        if gse == "GSE56046":
            return "MESA CD14+ (disc.)", fs.COLORS["disp"]
        cell = p if p != "primary" else s.split("_")[1].upper()
        if "CD14" in cell.upper():
            col = fs.COLORS["disp"]
        elif "CD19" in cell.upper():
            col = fs.COLORS["reprog"]
        else:
            col = fs.COLORS["sys"]
        return f"{gse} {cell} ({int(row['n_probes'])})", col

    i4_sorted = i4_id.copy()
    i4_sorted["is_mono"] = i4_sorted.apply(lambda r: 0 if ("cd14" in r["study_id"] or r["population_dir"] == "CD14") else 1, axis=1)
    i4_sorted = i4_sorted.sort_values(["is_mono", "estimate"]).reset_index(drop=True)

    ys_d = np.arange(len(i4_sorted))
    d_lbls = []
    for i, r in i4_sorted.iterrows():
        lbl, col = nice_pop(r)
        d_lbls.append(lbl)
        est, lo, hi = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])
        fs.point_ci(ax_d, est, i, max(lo, -1.65), min(hi, 1.55), color=col, marker="o", horizontal=True, ms=3.1,
                    filled=(lo > 0 or hi < 0))
    ax_d.axhline(3.5, color=fs.COLORS["grid"], lw=0.7)
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels(d_lbls, fontsize=5.8 if False else 6.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-1.7, 1.6)
    ax_d.set_xticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    ax_d.set_xlabel("ID-marker excess disp. slope (dB/dec; 95% CI)", fontsize=6.1)

    fs.text_mm(fig, 2.0, 139.0,
               "Guardrail: Reduced dispersion or small shifts at lineage-marker CpGs do not establish preservation of cellular identity without functional evidence.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic")

    panel_boxes = {
        "a": (0.0, 0.0, 91.0, 69.5),
        "b": (91.0, 0.0, 180.0, 69.5),
        "c": (0.0, 69.5, 91.0, 137.0),
        "d": (91.0, 69.5, 180.0, 137.0),
    }
    prov.panel("a", "Recovered from locked identity_fidelity results", "MESA 320-site lineage-marker audit",
               "MESA CD14+ monocytes (n=1,106 eval; 320 identity CpGs)",
               "results/identity_fidelity/05_monocyte_age/results.json",
               "plotting_code/24_make_supp_s7.py", "Excess departure slope E across models with and without chromatin matching",
               "n=1,106 eval (682 usable chips)", "Biological donors", "10^-4 beta^2 / decade", "95% bootstrap CI")
    prov.panel("b", "Recovered from locked identity_fidelity results", "MESA signed atlas shift",
               "MESA CD14+ monocytes (320 identity CpGs)",
               "results/identity_fidelity/05_monocyte_age/results.json",
               "plotting_code/24_make_supp_s7.py", "Signed monocyte-marker shift vs matched controls relative to +/-0.67 pp margin",
               "n=1,106 evaluation donors", "Biological donors", "pp / decade", "95% bootstrap CI")
    prov.panel("c", "Recovered from locked MESA 16-category contrasts", "Lineage-marker definitions audit",
               "MESA CD14+ monocytes (ID_published 42 & ID_locked 8,577 vs chromatin)",
               "results/functional_regions/mesa_16_categories_matched_contrasts.csv",
               "plotting_code/24_make_supp_s7.py", "Matched excess delta s^2 and delta B_c across lineage and regulatory classes",
               "n=1,003 evaluation donors", "Biological donors", "10^-5 beta^2", "95% donor bootstrap CI")
    prov.panel("d", "Recovered from locked Claim I4 replication table", "Prespecified replication (Claim I4)",
               "14 replication immune populations + MESA discovery + GSE59065 CD4 exploratory",
               "results/functional_regions/replication_i4_residual_dispersion_all_cohorts.csv",
               "plotting_code/24_make_supp_s7.py", "Lineage-marker residual dispersion excess slope (dB/decade)",
               "16 immune populations (n=9 to 1,002)", "Biological donors", "dB / decade", "95% bootstrap CI (B=500)")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Supplementary_Figure_S7"), "Supplementary_Figure_S7", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
