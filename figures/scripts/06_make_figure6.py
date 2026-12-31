#!/usr/bin/env python3
"""Main Figure 6 — Partial reprogramming reverses age-associated epigenetic changes.

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


def main() -> None:
    add = fs.OSK_ADD
    val = fs.REPO_ROOT / "final_validation" / "validated_results" / "osk_validation"
    sheet = pd.read_csv(add / "metadata" / "sample_sheet.csv")
    osk_sum = json.loads((val / "osk_complete_validation_summary.json").read_text())
    sm = osk_sum["strand_merged_mm10_dyads"]
    anim_all = pd.read_csv(val / "osk_per_animal_orig_vs_merged.csv")
    gw_anim = anim_all[anim_all["representation"] == "strand_merged_mm10_dyads"].copy()
    reg_all = pd.read_csv(val / "osk_regions_orig_vs_merged.csv")
    reg_e14 = reg_all[(reg_all["representation"] == "strand_merged_mm10_dyads") & (reg_all["esc_line"] == "E14TG2a.4")].copy()
    gd = sm["group_decomp"]

    prov = fs.ProvenanceRecorder("Figure_6")
    prov.save_source_data(sheet, "a", "osk_ear_fibroblast_sample_sheet")
    prov.save_source_data(gw_anim, "b", "osk_strand_merged_animal_outcomes")
    prov.save_source_data(pd.DataFrame([
        {"contrast": "Aging (Old - Young)", "delta_Dc_1e4": gd["age_delta"]["dDc"] * 1e4,
         "delta_Bc_1e4": gd["age_delta"]["dBc"] * 1e4, "delta_Nc_1e4": gd["age_delta"]["dNc"] * 1e4,
         "sys_share_pct": gd["age_delta"]["sys_share"] * 100.0},
        {"contrast": "OSK (Old+OSK - Old)", "delta_Dc_1e4": gd["osk_old_delta"]["dDc"] * 1e4,
         "delta_Bc_1e4": gd["osk_old_delta"]["dBc"] * 1e4, "delta_Nc_1e4": gd["osk_old_delta"]["dNc"] * 1e4,
         "sys_share_pct": gd["osk_old_delta"]["sys_share"] * 100.0},
    ]), "c", "osk_strand_merged_linear_decomposition")
    prov.save_source_data(pd.DataFrame([gd["reversal_descriptive"]]), "d", "osk_strand_merged_descriptive_reversal")
    prov.save_source_data(reg_e14, "e", "osk_strand_merged_polycomb_bivalent_e14")
    prov.save_source_data(gw_anim[["sample_id", "animal_id", "role", "I10_bits", "I20_bits"]], "f", "osk_strand_merged_I10_per_animal")

    ld_age = sm["L_Dc_dB"]["age_A_minus_Y_welch"]
    ld_osk = sm["L_Dc_dB"]["osk_old_paired"]
    ld_yng = sm["L_Dc_dB"]["osk_young_paired"]
    ld_int = sm["L_Dc_dB"]["age_x_treatment_interaction_old_minus_young"]
    mi_age = sm["youthful_ref_mi"]["I10"]["age_A_minus_Y_welch"]
    mi_osk = sm["youthful_ref_mi"]["I10"]["osk_old_paired"]

    prov.check("b", "OSK_merged_n_dyads", int(sm["n_sites"]), 1216555, 0)
    prov.check("b", "OSK_merged_age_L_Dc_dB", float(ld_age["diff"]), 4.9537, 0.005)
    prov.check("b", "OSK_merged_old_L_Dc_dB", float(ld_osk["diff"]), -1.0916, 0.005)
    prov.check("b", "OSK_merged_interaction_L_Dc_dB", float(ld_int["diff"]), -1.2427, 0.005)
    prov.check("c", "OSK_merged_age_sys_share_pct", float(gd["age_delta"]["sys_share"]) * 100.0, 75.69, 0.05)
    prov.check("c", "OSK_merged_osk_sys_share_pct", float(gd["osk_old_delta"]["sys_share"]) * 100.0, 86.89, 0.05)
    prov.check("d", "OSK_merged_rev_Dc_pct", float(gd["reversal_descriptive"]["R_D"]) * 100.0, 34.48, 0.05)
    prov.check("d", "OSK_merged_rev_Bc_pct", float(gd["reversal_descriptive"]["R_B"]) * 100.0, 39.58, 0.05)
    prov.check("d", "OSK_merged_rev_Nc_pct", float(gd["reversal_descriptive"]["R_N"]) * 100.0, 18.60, 0.05)
    prov.check("f", "OSK_merged_I10_age_bits", float(mi_age["diff"]), -0.0473, 0.0005)
    prov.check("f", "OSK_merged_I10_osk_bits", float(mi_osk["diff"]), 0.0147, 0.0005)
    prov.check("f", "OSK_merged_I10_osk_p", float(mi_osk["p_paired_t"]), 0.0616, 0.001)
    prov.check("f", "OSK_merged_I10_recovery_pct", float(sm["youthful_ref_mi"]["R_I10_descriptive"]) * 100.0, 31.00, 0.1)

    fig = fs.figure_mm(180.0, 150.0)

    # ------------------------------------------------------------------ Panel a
    fs.panel_label(fig, "a", 2.0, 2.0, "Mouse ear fibroblast OSK RRBS design")
    ax_a = fs.axes_mm(fig, 3.0, 9.5, 58.0, 56.5)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")

    ax_a.text(2, 97, "19 RRBS libs · 1,216,555 strand-merged mm10 CpG dyads ≥10×", fontsize=5.8 if False else 6.0, color=fs.COLORS["muted"], va="top")

    def box(x, y, w, h, title, sub, edge_col, fill_col="#FFFFFF"):
        ax_a.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2.0",
            facecolor=fill_col, edgecolor=edge_col, lw=1.0, zorder=2,
        ))
        ax_a.text(x + w / 2, y + h * 0.65, title, fontsize=6.2, fontweight="bold",
                  color=edge_col, ha="center", va="center", zorder=3)
        ax_a.text(x + w / 2, y + h * 0.28, sub, fontsize=6.0, color=fs.COLORS["ink"],
                  ha="center", va="center", zorder=3)

    box(3, 73, 44, 17, "Young reference (R)", "n = 2 (Y-Ref1, Y-Ref2)", fs.COLORS["total"], "#F5F5F5")
    ax_a.text(51, 82, "Defines youthful\nprofile q (held out)", fontsize=6.0, color=fs.COLORS["muted"], va="center")

    box(2, 49, 39, 17, "Young no-Dox (Y)", "n = 3 (Y1–Y3)", fs.COLORS["young"], "#F2FBF7")
    box(59, 49, 39, 17, "Young +Dox OSK", "n = 3 (Y1–Y3)", "#2E8B57", "#F2FBF7")
    ax_a.annotate("", xy=(58, 56.0), xytext=(42, 56.0),
                  arrowprops=dict(arrowstyle="<->", color=fs.COLORS["young"], lw=0.95, mutation_scale=7))
    ax_a.text(50, 60.0, "3 pairs", fontsize=6.0, color=fs.COLORS["young"], ha="center", va="bottom")

    box(2, 25, 39, 17, "Old no-Dox (A)", "n = 4 (O1–O4)", fs.COLORS["old"], "#FDF4F6")
    box(59, 25, 39, 17, "Old +Dox OSK (T)", "n = 4 (O1–O4)", fs.COLORS["reprog"], "#FAF2F9")
    ax_a.annotate("", xy=(58, 32.0), xytext=(42, 32.0),
                  arrowprops=dict(arrowstyle="<->", color=fs.COLORS["reprog"], lw=0.95, mutation_scale=7))
    ax_a.text(50, 36.0, "4 pairs", fontsize=6.0, color=fs.COLORS["reprog"], ha="center", va="bottom")

    ax_a.text(2, 18.5, "Excluded from paired primary: 2 ref. +Dox partners &\n1 unpaired Old+OSK (O5*; sensitivity in ED Fig. 8).",
              fontsize=6.0, color=fs.COLORS["muted"], va="top", linespacing=1.25)
    ax_a.text(2, 5.5, "Primary ear fibroblasts; each paired control/treated\nline from the same animal (no Dox-only control).",
              fontsize=6.0, color=fs.COLORS["ink"], style="italic", va="top", linespacing=1.25)

    # ------------------------------------------------------------------ Panel b
    fs.panel_label(fig, "b", 64.0, 2.0, r"Genome-wide departure & reversal ($L_{D_c}$)")
    ax_b = fs.axes_mm(fig, 74.5, 11.5, 49.0, 50.0)
    fs.finish_axis(ax_b, grid_y=True)
    ax_b.axhline(0.0, color=fs.COLORS["faint"], lw=0.7, ls="--", zorder=0)

    grp_spec = [
        ("Y", 0.0, "Young\n(n=3)", fs.COLORS["young"], "o", True),
        ("YT", 1.0, "Young\n+OSK (3)", fs.COLORS["young"], "^", False),
        ("A", 2.3, "Old\n(n=4)", fs.COLORS["old"], "s", True),
        ("T", 3.3, "Old\n+OSK (4)", fs.COLORS["reprog"], "D", True),
    ]
    g_map = gw_anim.set_index("sample_id")
    for c_id, t_id in [("Y1-C", "Y1-D"), ("Y2-C", "Y2-D"), ("Y3-C", "Y3-D")]:
        ax_b.plot([0.0, 1.0], [g_map.loc[c_id, "L_Dc_dB_vs_young"], g_map.loc[t_id, "L_Dc_dB_vs_young"]],
                  color=fs.COLORS["young"], lw=0.8, alpha=0.55, zorder=2)
    for c_id, t_id in [("O1-C", "O1-D"), ("O2-C", "O2-D"), ("O3-C", "O3-D"), ("O4-C", "O4-D")]:
        ax_b.plot([2.3, 3.3], [g_map.loc[c_id, "L_Dc_dB_vs_young"], g_map.loc[t_id, "L_Dc_dB_vs_young"]],
                  color=fs.COLORS["reprog"], lw=0.95, alpha=0.75, zorder=2)

    for role, xp, _, col, mk, filled in grp_spec:
        vals = gw_anim[gw_anim["role"] == role]["L_Dc_dB_vs_young"].to_numpy()
        ax_b.scatter(np.full_like(vals, xp), vals, s=22, marker=mk,
                     facecolors=col if filled else "white", edgecolors=col, linewidths=0.9, zorder=4)
        mean_v = float(vals.mean())
        se_v = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        tcrit = float(tdist.ppf(0.975, df=len(vals) - 1))
        dx = 0.24 if role in ("YT", "T") else -0.24
        ax_b.errorbar(xp + dx, mean_v, yerr=tcrit * se_v, fmt="none", ecolor=col, elinewidth=1.2, capsize=2.0, zorder=3)
        ax_b.plot(xp + dx, mean_v, marker="_", ms=6.0, color=col, mew=1.6, zorder=5)

    ax_b.plot([0.0, 0.0, 2.3, 2.3], [9.6, 9.95, 9.95, 9.6], color=fs.COLORS["total"], lw=0.75)
    ax_b.text(1.15, 10.15, f"Age: +{ld_age['diff']:.2f} dB [{ld_age['ci_low']:.2f}, {ld_age['ci_high']:.2f}]", fontsize=6.0, fontweight="bold",
              color=fs.COLORS["total"], ha="center", va="bottom")
    ax_b.plot([2.3, 2.3, 3.3, 3.3], [7.55, 7.80, 7.80, 7.55], color=fs.COLORS["reprog"], lw=0.8)
    ax_b.text(2.85, 7.92, f"{ld_osk['diff']:+.2f} dB [{ld_osk['ci_low']:.2f}, {ld_osk['ci_high']:.2f}]\n(4/4; sign-flip P=0.125)", fontsize=6.0, fontweight="bold",
              color=fs.COLORS["reprog"], ha="center", va="bottom", linespacing=1.12)
    ax_b.text(0.5, -1.6, f"Young+OSK:\n{ld_yng['diff']:+.2f} dB\n[{ld_yng['ci_low']:.2f}, +{ld_yng['ci_high']:.2f}]", fontsize=6.0, color=fs.COLORS["muted"],
              ha="center", va="top", linespacing=1.15)

    ax_b.set_xlim(-0.55, 3.85)
    ax_b.set_ylim(-3.5, 11.4)
    ax_b.set_xticks([0.0, 1.0, 2.3, 3.3])
    ax_b.set_xticklabels([lbl for _, _, lbl, _, _, _ in grp_spec], fontsize=6.0)
    ax_b.set_yticks([-2, 0, 2, 4, 6, 8, 10])
    ax_b.set_ylabel(r"$L_{D_c}$ vs young (dB)", fontsize=6.8)

    # ------------------------------------------------------------------ Panel c
    fs.panel_label(fig, "c", 127.0, 2.0, "Linear component decomposition")
    ax_c = fs.axes_mm(fig, 138.0, 11.5, 39.5, 50.0)
    fs.finish_axis(ax_c, grid_y=True)
    ax_c.axhline(0.0, color=fs.COLORS["total"], lw=0.75, zorder=1)

    age_bc = float(gd["age_delta"]["dBc"]) * 1e4
    age_nc = float(gd["age_delta"]["dNc"]) * 1e4
    age_dc = float(gd["age_delta"]["dDc"]) * 1e4
    osk_bc = float(gd["osk_old_delta"]["dBc"]) * 1e4
    osk_nc = float(gd["osk_old_delta"]["dNc"]) * 1e4
    osk_dc = float(gd["osk_old_delta"]["dDc"]) * 1e4

    bw = 0.52
    ax_c.bar([0], [age_bc], width=bw, color=fs.COLORS["sys"], label=r"Systematic ($\Delta B_c$)", zorder=3)
    ax_c.bar([0], [age_nc], bottom=[age_bc], width=bw, color=fs.COLORS["disp"], label=r"Dispersion ($\Delta N_c$)", zorder=3)
    ax_c.plot([0], [age_dc], "D", ms=4.5, mfc=fs.COLORS["total"], mec="white", mew=0.6, zorder=5, label=r"Total ($\Delta D_c$)")

    ax_c.bar([1], [osk_bc], width=bw, color=fs.COLORS["sys"], zorder=3)
    ax_c.bar([1], [osk_nc], bottom=[osk_bc], width=bw, color=fs.COLORS["disp"], zorder=3)
    ax_c.plot([1], [osk_dc], "D", ms=4.5, mfc=fs.COLORS["total"], mec="white", mew=0.6, zorder=5)

    ax_c.text(0, age_bc * 0.5, f"{gd['age_delta']['sys_share']*100:.1f}%\nsys.", fontsize=6.0, color="white", fontweight="bold", ha="center", va="center", zorder=4)
    ax_c.text(0, age_bc + age_nc * 0.5, f"{(1-gd['age_delta']['sys_share'])*100:.1f}%", fontsize=6.0, color="white", fontweight="bold", ha="center", va="center", zorder=4)
    ax_c.text(0, age_dc + 0.9, f"+{age_dc:.2f}", fontsize=6.2, fontweight="bold", color=fs.COLORS["total"], ha="center", va="bottom")

    ax_c.text(1, osk_bc * 0.52, f"{gd['osk_old_delta']['sys_share']*100:.1f}%\nsys.", fontsize=6.0, color="white", fontweight="bold", ha="center", va="center", zorder=4)
    ax_c.text(1, osk_dc - 0.9, f"{osk_dc:.2f}\n({(1-gd['osk_old_delta']['sys_share'])*100:.1f}% disp.)", fontsize=6.0, color=fs.COLORS["total"], ha="center", va="top", linespacing=1.15)

    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(-10.5, 21.0)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Aging\n(Old − Young)", "OSK shift\n(Old+OSK − Old)"], fontsize=6.0)
    ax_c.set_yticks([-8, -4, 0, 4, 8, 12, 16, 20])
    ax_c.set_ylabel(r"Linear change ($10^{-4}\,\beta^2$)", fontsize=6.8)
    ax_c.legend(loc="upper right", frameon=False, fontsize=6.0, handlelength=1.1, borderaxespad=0.2)

    # ------------------------------------------------------------------ Panel d: Descriptive reversal (point estimates)
    fs.panel_label(fig, "d", 2.0, 71.0, "Fraction of aging reduced (descriptive)")
    ax_d = fs.axes_mm(fig, 13.5, 81.5, 45.5, 50.5)
    fs.finish_axis(ax_d, grid_y=True)

    d_items = [
        ("Total\n" + r"($D_c$)", float(gd["reversal_descriptive"]["R_D"]) * 100.0, fs.COLORS["total"], f"{osk_dc:.2f} / +{age_dc:.2f}"),
        ("Systematic\n" + r"($B_c$)", float(gd["reversal_descriptive"]["R_B"]) * 100.0, fs.COLORS["sys"], f"{osk_bc:.2f} / +{age_bc:.2f}"),
        ("Dispersion\n" + r"($N_c$)", float(gd["reversal_descriptive"]["R_N"]) * 100.0, fs.COLORS["disp"], f"{osk_nc:.2f} / +{age_nc:.2f}"),
    ]
    xs_d = np.arange(len(d_items))
    for i, (lbl, val, col, ratio_txt) in enumerate(d_items):
        ax_d.bar(i, val, width=0.52, color=col, alpha=0.9, zorder=3)
        ax_d.text(i, val + 1.5, f"{val:.1f}%", fontsize=6.6, fontweight="bold", color=col, ha="center", va="bottom")
        ax_d.text(i, val * 0.45, ratio_txt, fontsize=6.0, color="white", ha="center", va="center", rotation=90)

    ax_d.set_xlim(-0.55, 2.55)
    ax_d.set_ylim(0, 56)
    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels([lbl for lbl, _, _, _ in d_items], fontsize=6.2)
    ax_d.set_yticks([0, 10, 20, 30, 40, 50])
    ax_d.set_ylabel("Descriptive reduction (%)", fontsize=6.8)
    ax_d.text(-0.45, 54.0, "Point estimates (no CI; no formal\nBc vs Nc selectivity test)", fontsize=6.0,
              color=fs.COLORS["muted"], style="italic", ha="left", va="top", linespacing=1.15)

    # ------------------------------------------------------------------ Panel e: Regional Polycomb & Bivalent (strand-merged dyads)
    fs.panel_label(fig, "e", 64.0, 71.0, "Regional restoration: 3 distinct metrics")

    ax_e1 = fs.axes_mm(fig, 75.0, 81.5, 22.5, 50.5)
    ax_e2 = fs.axes_mm(fig, 104.5, 81.5, 20.5, 50.5)

    for ax in (ax_e1, ax_e2):
        fs.finish_axis(ax, grid_y=True)
        ax.axhline(0.0, color=fs.COLORS["total"], lw=0.7, zorder=1)

    rmap = reg_e14.set_index("category")
    xs_e = np.array([0.0, 1.0])
    off = 0.17
    for idx, (cat, col_cat) in enumerate([("polycomb", fs.COLORS["disp"]), ("bivalent", fs.COLORS["reprog"])]):
        rr = rmap.loc[cat]
        ax_e1.bar(idx - off, float(rr["osk_Dc_cat_1e4"]), width=0.30, color=col_cat, zorder=3)
        ax_e1.bar(idx + off, float(rr["osk_Dc_ctrl_1e4"]), width=0.30, color=fs.COLORS["ctrl"], zorder=3)
        # Plot relative excess in dB with paired 95% CI
        ax_e2.bar(idx, float(rr["osk_dB_excess"]), width=0.42, color=col_cat, alpha=0.85, zorder=3)
        ax_e2.vlines(idx, float(rr["osk_dB_excess_ci_lo"]), float(rr["osk_dB_excess_ci_hi"]), color=fs.COLORS["ink"], lw=0.95, zorder=4)
        ax_e2.text(idx, 0.08, f"Rev.:\n{float(rr['rev_pct_cat']):.1f}% vs\n{float(rr['rev_pct_ctrl']):.1f}%",
                   fontsize=6.0, color=fs.COLORS["ink"], ha="center", va="bottom", linespacing=1.08)

    ax_e1.set_ylim(-20.0, 5.5)
    ax_e1.set_yticks([-15, -10, -5, 0])
    ax_e1.set_xticks(xs_e)
    ax_e1.set_xticklabels(["Polycomb", "Bivalent"], fontsize=6.0)
    ax_e1.set_ylabel(r"Absolute $\Delta D_c$ ($10^{-4}\,\beta^2$)", fontsize=6.3)
    ax_e1.set_title("1. Absolute (linear)", fontsize=6.2, pad=2)
    pc_ex = float(rmap.loc["polycomb", "osk_Dc_excess_1e4"])
    bv_ex = float(rmap.loc["bivalent", "osk_Dc_excess_1e4"])
    ax_e1.text(0.0, 1.0, f"Δ={pc_ex:+.2f}*\n(4/4 down)", fontsize=6.0, fontweight="bold",
               color=fs.COLORS["disp"], ha="center", va="bottom", linespacing=1.1)
    ax_e1.text(1.0, 1.0, f"Δ={bv_ex:+.2f}*\n(4/4 down)", fontsize=6.0, fontweight="bold",
               color=fs.COLORS["reprog"], ha="center", va="bottom", linespacing=1.1)

    ax_e2.set_ylim(-0.58, 0.50)
    ax_e2.set_yticks([-0.4, -0.2, 0.0, 0.2])
    ax_e2.set_xticks(xs_e)
    ax_e2.set_xticklabels(["Polycomb", "Bivalent"], fontsize=6.0)
    ax_e2.set_ylabel(r"Cat−ctrl $\Delta L_{D_c}$ (dB)", fontsize=6.3, labelpad=1)
    ax_e2.set_title("2. dB & 3. % red.", fontsize=6.2, pad=2)
    ax_e2.text(0.52, -0.55, "PC −0.14 (P=0.059)\nBiv −0.25 (P=0.002)", fontsize=6.0,
               color=fs.COLORS["muted"], ha="center", va="bottom", linespacing=1.1)

    fs.text_mm(fig, 65.0, 141.5, "Color: E14TG2a.4 dyads; grey: 1:1 matched ctrl.",
               fontsize=6.0, color=fs.COLORS["muted"])

    # ------------------------------------------------------------------ Panel f: Youthful-reference I_10 (CI spans 0!)
    fs.panel_label(fig, "f", 128.0, 71.0, r"Youthful-reference MI ($I_{10}$)")
    ax_f = fs.axes_mm(fig, 139.5, 81.5, 38.0, 50.5)
    fs.finish_axis(ax_f, grid_y=True)

    for c_id, t_id in [("Y1-C", "Y1-D"), ("Y2-C", "Y2-D"), ("Y3-C", "Y3-D")]:
        ax_f.plot([0.0, 1.0], [g_map.loc[c_id, "I10_bits"], g_map.loc[t_id, "I10_bits"]],
                  color=fs.COLORS["young"], lw=0.8, alpha=0.55, zorder=2)
    for c_id, t_id in [("O1-C", "O1-D"), ("O2-C", "O2-D"), ("O3-C", "O3-D"), ("O4-C", "O4-D")]:
        ax_f.plot([2.2, 3.2], [g_map.loc[c_id, "I10_bits"], g_map.loc[t_id, "I10_bits"]],
                  color=fs.COLORS["reprog"], lw=0.95, alpha=0.75, zorder=2)

    f_specs = [
        ("Y", 0.0, "Y\n(3)", fs.COLORS["young"], "o", True),
        ("YT", 1.0, "Y+OSK\n(3)", fs.COLORS["young"], "^", False),
        ("A", 2.2, "Old\n(4)", fs.COLORS["old"], "s", True),
        ("T", 3.2, "Old+OSK\n(4)", fs.COLORS["reprog"], "D", True),
    ]
    for grp, xp, _, col, mk, filled in f_specs:
        vals = gw_anim[gw_anim["role"] == grp]["I10_bits"].to_numpy()
        ax_f.scatter(np.full_like(vals, xp), vals, s=22, marker=mk,
                     facecolors=col if filled else "white", edgecolors=col, linewidths=0.9, zorder=4)
        mv = float(vals.mean())
        sv = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        tc = float(tdist.ppf(0.975, df=len(vals) - 1))
        dx = 0.25 if grp in ("YT", "T") else -0.25
        ax_f.errorbar(xp + dx, mv, yerr=tc * sv, fmt="none", ecolor=col, elinewidth=1.1, capsize=1.8, zorder=3)
        ax_f.plot(xp + dx, mv, marker="_", ms=5.5, color=col, mew=1.5, zorder=5)

    ax_f.text(1.1, 1.356, f"Age: {mi_age['diff']:+.4f} bits\nP = {mi_age['p_two_sided']:.3f}", fontsize=6.0, fontweight="bold",
              color=fs.COLORS["total"], ha="center", va="bottom", linespacing=1.1)
    ax_f.text(-0.45, 1.298, f"+{mi_osk['diff']:.4f} bits\n[{mi_osk['ci_low']:+.3f}, +{mi_osk['ci_high']:.3f}]\n{sm['youthful_ref_mi']['R_I10_descriptive']*100:.1f}% descr. (4/4)\nP = {mi_osk['p_paired_t']:.3f} (CI incl. 0)",
              fontsize=6.0, fontweight="bold", color=fs.COLORS["reprog"], ha="left", va="top", linespacing=1.12)

    ax_f.set_xlim(-0.55, 3.75)
    ax_f.set_ylim(1.220, 1.380)
    ax_f.set_xticks([0.0, 1.0, 2.2, 3.2])
    ax_f.set_xticklabels([lbl for _, _, lbl, _, _, _ in f_specs], fontsize=6.0)
    ax_f.set_yticks([1.24, 1.28, 1.32, 1.36])
    ax_f.set_ylabel(r"Youthful-ref. $I_{10}$ (bits)", fontsize=6.6)
    fs.text_mm(fig, 127.5, 141.5, r"Distinct from $I(M;S)$ & $I(M_0;M_t)$.",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic")

    panel_boxes = {
        "a": (0.0, 0.0, 62.5, 69.0),
        "b": (62.5, 0.0, 125.5, 69.0),
        "c": (125.5, 0.0, 180.0, 69.0),
        "d": (0.0, 69.0, 62.5, 150.0),
        "e": (62.5, 69.0, 126.5, 150.0),
        "f": (126.5, 69.0, 180.0, 150.0),
    }

    prov.panel("a", "Updated (confirmed ear fibroblast design & mm10 strand merging)", "Primary mouse ear fibroblast RRBS",
               "Sinclair-lab mouse ear fibroblast OSK RRBS (19 libs, 1,216,555 strand-merged mm10 CpG dyads >= 10x)",
               "final_validation/validated_results/osk_validation/osk_complete_validation_summary.json",
               "figures/scripts/06_make_figure6.py", "Experimental groups, within-animal C/D pairings, exclusions",
               "n=2 R, 3 Y, 3 YT, 4 A, 4 T (+3 excluded)", "Biological animals", "Counts",
               "N/A", "Confirmed primary ear fibroblasts, within-animal C/D pairs; no Dox-only control.")
    prov.panel("b", "Updated (strand-merged mm10 CpG dyads)", "Validated primary analysis", "Mouse ear fibroblast OSK RRBS (1,216,555 dyads)",
               "final_validation/validated_results/osk_validation/osk_per_animal_orig_vs_merged.csv",
               "figures/scripts/06_make_figure6.py", "Genome-wide L_Dc (dB vs young) per animal, paired trajectories, group contrasts",
               "n=3 Y, 3 YT, 4 A, 4 T", "Biological animals", "dB", "95% Welch (age) / paired t (OSK) CI; exact sign-flip P=0.125")
    prov.panel("c", "Updated (strand-merged dyads)", "Validated primary analysis", "Mouse ear fibroblast OSK RRBS (1,216,555 dyads)",
               "final_validation/validated_results/osk_validation/osk_complete_validation_summary.json",
               "figures/scripts/06_make_figure6.py", "Linear additive decomposition D_c = B_c + N_c (75.7% age sys, 86.9% OSK sys)",
               "n=3 Y, 4 A, 4 T", "Biological animals", "10^-4 beta^2", "Exact read-noise-corrected additive decomposition")
    prov.panel("d", "Updated (strand-merged dyads)", "Descriptive point estimates (no CI)", "Mouse ear fibroblast OSK RRBS (1,216,555 dyads)",
               "final_validation/validated_results/osk_validation/osk_complete_validation_summary.json",
               "figures/scripts/06_make_figure6.py", "Descriptive reversal ratios: D_c 34.5%, B_c 39.6%, N_c 18.6%",
               "Derived from n=3 Y, 4 A, 4 T group deltas", "Biological animals", "%", "Point estimates (no CI)")
    prov.panel("e", "Updated (strand-merged dyads, E14TG2a.4)", "Validated primary analysis",
               "mm10 ENCODE4 E14TG2a.4 Polycomb (35,937 dyads) & bivalent (148,358 dyads) vs 1:1 matched controls",
               "final_validation/validated_results/osk_validation/osk_regions_orig_vs_merged.csv",
               "figures/scripts/06_make_figure6.py", "Absolute linear delta D_c vs matched-control dB excess vs % reduced",
               "n=4 paired old animals", "Paired biological animals", "10^-4 beta^2, dB, %", "95% paired t CI")
    prov.panel("f", "Updated (strand-merged dyads)", "Validated primary analysis",
               "Mouse ear fibroblast OSK RRBS fixed-read-depth I_10 (22-bin youthful reference MI)",
               "final_validation/validated_results/osk_validation/osk_per_animal_orig_vs_merged.csv",
               "figures/scripts/06_make_figure6.py", "Animal-level I_10 MI (bits), paired trajectories (4/4 up), age & OSK contrasts",
               "n=3 Y, 3 YT, 4 A, 4 T", "Biological animals", "Bits", "95% Welch (age, P=0.019) / paired t (OSK, P=0.062, CI spans 0)")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Figure_6"), "Figure_6", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
