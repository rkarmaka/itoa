#!/usr/bin/env python3
"""Extended Data Figure 8 — Mouse OSK RRBS QC, sensitivity analyses, and MI pooling split.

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
    add = fs.OSK_ADD
    qc_meta = json.loads((add / "metadata" / "rrbs_counts_min10_current.json").read_text())
    qc_df = pd.DataFrame(qc_meta["qc"])
    gw = pd.read_csv(fs.get_export("osk_genome_wide_animal_outcomes.csv"))
    mi_con = pd.read_csv(add / "osk_mutual_information" / "results" / "osk_mi_contrasts_verified.csv")
    mi_split = pd.read_csv(add / "osk_mutual_information" / "results" / "osk_mi_shared_vs_between_split.csv")

    qc_df = qc_df.merge(gw[["sample_id", "role", "L_Dc_dB_vs_young", "D_c"]], on="sample_id", how="left")
    role_order = {"R": 0, "Y": 1, "YT": 2, "A": 3, "T": 4, "excl_ref_partner": 5, "excl_unpaired": 6}
    qc_df["r_ord"] = qc_df["role"].map(role_order)
    qc_df = qc_df.sort_values(["r_ord", "sample_id"]).reset_index(drop=True)

    ANON_LIB = {
        "YR1-C": "YR1-C", "YR2-C": "YR2-C",
        "Y1-C": "Y1-C", "Y2-C": "Y2-C", "Y3-C": "Y3-C",
        "Y1-D": "Y1-D", "Y2-D": "Y2-D", "Y3-D": "Y3-D",
        "O1-C": "O1-C", "O2-C": "O2-C", "O3-C": "O3-C", "O4-C": "O4-C",
        "O1-D": "O1-D", "O2-D": "O2-D", "O3-D": "O3-D", "O4-D": "O4-D",
        "YR1-D*": "YR1-D*", "YR2-D*": "YR2-D*", "O5-D*": "O5-D*",
    }
    ANON_ANIM = {"O1": "O1", "O2": "O2", "O3": "O3", "O4": "O4"}
    qc_df["public_label"] = qc_df["sample_id"].map(ANON_LIB)

    pairs = [("O1", "O1-C", "O1-D"), ("O2", "O2-C", "O2-D"), ("O3", "O3-C", "O3-D"), ("O4", "O4-C", "O4-D")]
    gmap = gw.set_index("sample_id")
    pair_deltas = {pid: float(gmap.loc[t, "L_Dc_dB_vs_young"] - gmap.loc[c, "L_Dc_dB_vs_young"]) for pid, c, t in pairs}
    val = fs.REPO_ROOT / "final_validation" / "validated_results" / "osk_validation"
    osk_sum = json.loads((val / "osk_complete_validation_summary.json").read_text())
    sm_lopo = osk_sum["strand_merged_mm10_dyads"]["L_Dc_dB"]
    lopo_rows = [
        {"subset": "Strand-merged (1.22M dyads)", "delta_dB": float(sm_lopo["osk_old_paired"]["diff"])},
        {"subset": "Strand-specific (1.86M rec.)", "delta_dB": float(np.mean(list(pair_deltas.values())))},
    ]
    for rec in sm_lopo["loao_old_paired"]:
        lopo_rows.append({"subset": f"Drop animal {ANON_ANIM.get(str(rec['dropped_animal']), rec['dropped_animal'])} (dyads)", "delta_dB": float(rec["diff"])})
    lopo_rows.append({"subset": "Unpaired (+O5-D*, n=5)", "delta_dB": float(sm_lopo["osk_old_unpaired_welch_n5v4_incl_O5D"]["diff"])})
    df_lopo = pd.DataFrame(lopo_rows)

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_8")
    prov.save_source_data(qc_df.drop(columns=["sample_id"]), "a", "osk_19_libraries_qc")
    prov.save_source_data(df_lopo, "b", "osk_strand_merged_lopo_and_O5D_sensitivity")
    prov.save_source_data(mi_con, "c", "osk_mi_depth_sensitivity_I10_I20_I1")
    prov.save_source_data(mi_split, "d", "osk_mi_shared_vs_between_descriptive_pooling")

    prov.check("a", "n_rrbs_libraries", len(qc_df), 19, 0)
    prov.check("b", "strand_merged_delta_dB", float(df_lopo.loc[0, "delta_dB"]), -1.0916, 0.005)
    prov.check("b", "strand_specific_delta_dB", float(df_lopo.loc[1, "delta_dB"]), -1.0969, 0.005)
    prov.check("b", "O5D_LDc_dB", float(gmap.loc["O5-D*", "L_Dc_dB_vs_young"]), 5.6273, 0.005)
    prov.check("d", "shared_age_loss_pct", float(mi_split.loc[5, "share"]) * 100, 90.31, 0.05)
    prov.check("d", "shared_osk_gain_pct", float(mi_split.loc[8, "share"]) * 100, 99.48, 0.05)

    fig = fs.figure_mm(180.0, 140.0)

    # Panel a
    fs.panel_label(fig, "a", 2.0, 2.0, "RRBS sequencing QC across all 19 libraries")
    ax_a = fs.axes_mm(fig, 14.0, 11.5, 74.5, 47.0)
    fs.finish_axis(ax_a, grid_y=True)
    ax_a.axhline(1.86155, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=1)

    role_col = {
        "R": fs.COLORS["total"], "Y": fs.COLORS["young"], "YT": "#52B788",
        "A": fs.COLORS["old"], "T": fs.COLORS["reprog"],
        "excl_ref_partner": fs.COLORS["ctrl"], "excl_unpaired": "#E69F00",
    }
    xs_a = np.arange(len(qc_df))
    ax_a.bar(xs_a, qc_df["retained_sites"] / 1e6, width=0.68, color=[role_col[r] for r in qc_df["role"]], alpha=0.88, zorder=3)
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels(qc_df["public_label"].tolist(), fontsize=6.0, rotation=90, ha="center")
    ax_a.set_ylim(0, 2.65)
    ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_a.set_ylabel("Autosomal CpGs ≥10× (millions)", fontsize=6.3)
    ax_a.text(18.4, 1.88, "Common universe: 1.86M", fontsize=6.0, color=fs.COLORS["total"], ha="right", va="bottom",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88), zorder=5)
    ax_a.text(18.2, 2.48, "Amber: unpaired O5-D*; Grey: ref. partners", fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="top")

    # Panel b
    fs.panel_label(fig, "b", 94.0, 2.0, "Strand-merging, leave-one-out & unpaired sensitivity")
    ax_b = fs.axes_mm(fig, 132.5, 11.5, 45.0, 47.0)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_b.axvline(-1.0916, color=fs.COLORS["reprog"], lw=0.7, ls=":", zorder=0)

    for i, r in df_lopo.iterrows():
        v = r["delta_dB"]
        col = fs.COLORS["reprog"] if i == 0 else (fs.COLORS["young"] if i == 1 else ("#E69F00" if i == len(df_lopo) - 1 else fs.COLORS["sys"]))
        ax_b.barh(i, v, height=0.58, color=col, alpha=0.88, zorder=3)
        ax_b.text(v - 0.04, i, f"{v:+.2f}", fontsize=6.0, fontweight="bold" if i == 0 else "normal",
                  color=col, ha="right", va="center")
    ax_b.set_yticks(np.arange(len(df_lopo)))
    ax_b.set_yticklabels(df_lopo["subset"].tolist(), fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-1.82, 0.12)
    ax_b.set_xticks([-1.5, -1.0, -0.5, 0.0])
    ax_b.set_xlabel(r"OSK Old $\Delta L_{D_c}$ (dB) · Age×OSK −1.24 dB (P=0.029)", fontsize=6.1)

    # Panel c
    fs.panel_label(fig, "c", 2.0, 71.0, r"MI read-depth sensitivity ($I_{10}$, $I_{20}$, $I_{1,\mathrm{single}}$)")
    ax_c = fs.axes_mm(fig, 28.0, 81.0, 60.5, 46.5)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    c_specs = [
        ("I10", "age_A_minus_Y", "I10: Age (A − Y)", fs.COLORS["old"], "s"),
        ("I10", "osk_old_T_minus_A", "I10: Old+OSK (T − A)", fs.COLORS["reprog"], "D"),
        ("I20", "age_A_minus_Y", "I20: Age (A − Y)", fs.COLORS["old"], "s"),
        ("I20", "osk_old_T_minus_A", "I20: Old+OSK (T − A)", fs.COLORS["reprog"], "D"),
        ("I1_single", "age_A_minus_Y", "I1,single: Age (ctrl)", fs.COLORS["ctrl"], "o"),
        ("I1_single", "osk_old_T_minus_A", "I1,single: OSK (ctrl)", fs.COLORS["ctrl"], "o"),
    ]
    ys_c = np.array([0.0, 0.85, 2.0, 2.85, 4.0, 4.85])
    ax_c.axhline(1.42, color=fs.COLORS["grid"], lw=0.7)
    ax_c.axhline(3.42, color=fs.COLORS["grid"], lw=0.7)

    for idx, (met, con, lbl, col, mk) in enumerate(c_specs):
        r = mi_con[(mi_con["metric"] == met) & (mi_con["contrast"] == con)].iloc[0]
        est, lo, hi, pval = float(r["estimate_bits"]), float(r["ci_low_bits"]), float(r["ci_high_bits"]), float(r["p_value_two_sided"])
        fs.point_ci(ax_c, est, ys_c[idx], lo, hi, color=col, marker=mk, horizontal=True, ms=3.8,
                    filled=bool(r["resolved_by_prespecified_CI"]))
        ax_c.text(hi + 0.004, ys_c[idx], f"P={pval:.3f}", fontsize=6.0, color=col, va="center", ha="left")
    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([x[2] for x in c_specs], fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.145, 0.095)
    ax_c.set_xticks([-0.12, -0.06, 0.0, 0.06])
    ax_c.set_xlabel("Youthful-reference MI contrast (bits; 95% CI)", fontsize=6.4)

    # Panel d: Explicitly labeled DESCRIPTIVE POOLING SPLIT (NOT an exact IT decomposition)
    fs.panel_label(fig, "d", 94.0, 71.0, r"Descriptive pooling split of $I_{10}$ (not exact IT decomp.)")
    ax_d = fs.axes_mm(fig, 107.0, 81.0, 70.0, 41.5)
    fs.finish_axis(ax_d, grid_y=True)

    age_sh, age_bt = float(mi_split.loc[5, "value_bits"]), float(mi_split.loc[6, "value_bits"])
    osk_sh, osk_bt = float(mi_split.loc[8, "value_bits"]), float(mi_split.loc[9, "value_bits"])

    bw = 0.45
    ax_d.bar([0], [age_sh], width=bw, color=fs.COLORS["sys"], label="Pooled profile (read-wt.)", zorder=3)
    ax_d.bar([0], [age_bt], bottom=[age_sh], width=bw, color=fs.COLORS["disp"], label="Between-animal scatter", zorder=3)
    ax_d.bar([1], [osk_sh], width=bw, color=fs.COLORS["sys"], zorder=3)
    ax_d.bar([1], [osk_bt], bottom=[osk_sh], width=bw, color=fs.COLORS["disp"], zorder=3)

    ax_d.text(0, age_sh * 0.5, "90.3%\npooled", fontsize=6.2, color="white", fontweight="bold", ha="center", va="center")
    ax_d.text(0, age_sh + age_bt + 0.0018, "0.0450 bits\n(9.7% scatter)", fontsize=6.0, color=fs.COLORS["ink"], ha="center", va="bottom")
    ax_d.text(1, osk_sh * 0.48, "99.5%", fontsize=6.2, color="white", fontweight="bold", ha="center", va="center")
    ax_d.text(1, osk_sh + osk_bt + 0.0018, "0.0144 bits\n(0.5% scatter)", fontsize=6.0, color=fs.COLORS["ink"], ha="center", va="bottom")

    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(0, 0.056)
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels(["Age MI loss\n(Young − Old)", "OSK MI gain\n(Old+OSK − Old)"], fontsize=6.2)
    ax_d.set_yticks([0.0, 0.015, 0.030, 0.045])
    ax_d.set_ylabel(r"Magnitude of $\Delta I_{10}$ (bits)", fontsize=6.4)
    ax_d.legend(loc="upper right", frameon=False, fontsize=6.0, borderaxespad=0.25)
    fs.text_mm(fig, 94.5, 134.0,
               "Descriptive raw-count pooling (read-count weighted;\nnot an exact information-theoretic decomposition).",
               fontsize=6.0, color=fs.COLORS["muted"], style="italic", linespacing=1.18)

    panel_boxes = {
        "a": (0.0, 0.0, 92.0, 69.0),
        "b": (92.0, 0.0, 180.0, 69.0),
        "c": (0.0, 69.0, 92.0, 140.0),
        "d": (92.0, 69.0, 180.0, 140.0),
    }
    prov.panel("a", "Retained", "Locked OSK addendum QC", "19 mouse OSK RRBS libraries",
               "ITOA_OSK_ADDENDUM/metadata/rrbs_counts_min10_current.json", "plotting_code/14_make_ed8.py",
               "Autosomal CpGs >=10x per library and 1,861,550 common universe", "19 libraries", "Sequencing libraries", "Millions of CpGs", "Exact counts")
    prov.panel("b", "Retained", "Locked OSK sensitivity", "Mouse OSK RRBS + ES-Bruce4",
               "source_data/exports/osk_genome_wide_animal_outcomes.csv; step2_bruce4_direction_check.json",
               "plotting_code/14_make_ed8.py", "Leave-one-pair-out L_Dc deltas, unpaired +O5-D*, ES-Bruce4 direction check",
               "4 old pairs + O5-D*", "Biological animals", "dB", "Deterministic subset checks")
    prov.panel("c", "Retained", "Hash-locked OSK MI sensitivity", "Mouse OSK RRBS (I10, I20, I1_single)",
               "ITOA_OSK_ADDENDUM/osk_mutual_information/results/osk_mi_contrasts_verified.csv",
               "plotting_code/14_make_ed8.py", "Age and OSK MI contrasts across read depths 10, 20, and single-read control",
               "n=3 Y, 4 A, 4 T", "Biological animals", "Bits", "95% Welch / paired t CI")
    prov.panel("d", "Revised (explicitly labeled descriptive pooling split, not exact IT decomposition)",
               "Descriptive pooling check (read-count weighted)", "Mouse OSK RRBS (I10)",
               "ITOA_OSK_ADDENDUM/osk_mutual_information/results/osk_mi_shared_vs_between_split.csv",
               "plotting_code/14_make_ed8.py", "Descriptive pooled-profile vs between-animal scatter split (90.3% / 99.5%)",
               "n=3 Y, 4 A, 4 T", "Biological animals", "Bits & %", "3-animal subset raw-count pooling (equal-weight pending)")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_8"), "Extended_Data_Figure_8", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
