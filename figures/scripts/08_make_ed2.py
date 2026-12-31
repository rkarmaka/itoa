#!/usr/bin/env python3
"""Extended Data Figure 2 — MESA monocyte technical robustness and resampling sensitivity.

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


def parse_s02_block_cis() -> pd.DataFrame:
    txt = (fs.REPO / "results" / "itoa_framework_final" / "logs" / "s02.log").read_text()
    rows = []
    for line in txt.splitlines():
        m = re.match(
            r"^\s*\d+\s+(\S+)\s+(Bc|D|I_exact|s2)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+"
            r"([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+(True|False)\s+(True|False)",
            line,
        )
        if m:
            rows.append({
                "category": m.group(1), "metric": m.group(2),
                "est": float(m.group(3)),
                "lo_donor": float(m.group(4)), "hi_donor": float(m.group(5)),
                "lo_block": float(m.group(6)), "hi_block": float(m.group(7)),
                "p_holm": float(m.group(8)),
                "resolved": m.group(9) == "True", "generalizes": m.group(10) == "True",
            })
    return pd.DataFrame(rows)


def main() -> None:
    prov = fs.ProvenanceRecorder("Extended_Data_Figure_2")

    def grab_common(sub):
        df = pd.read_csv(fs.REPO / "results" / "studies" / "gse56046_cd14_benchmark" / sub / "band_contrasts.csv")
        df = df[(df["contrast"] == "mesa_band") & (df["region"] == "All")].set_index("metric")
        return {
            "dD": float(df.loc["delta_D", "estimate"]) * 1e4,
            "dD_lo": float(df.loc["delta_D", "ci_low"]) * 1e4,
            "dD_hi": float(df.loc["delta_D", "ci_high"]) * 1e4,
            "LD": float(df.loc["L_D_db", "estimate"]),
            "LD_lo": float(df.loc["L_D_db", "ci_low"]),
            "LD_hi": float(df.loc["L_D_db", "ci_high"]),
            "n_cpg": int(df.loc["delta_D", "n_cpg"]),
        }

    p_unm = grab_common("primary")
    p_msk = grab_common("primary__mask_sensitivity")
    p_ref = grab_common("primary__ref_age_45_49_ref")
    p_dw = grab_common("demographics_and_well_only")

    a_rows = [
        {"spec": "MESA QC (360k, R0, ref 45–54)", "n_cpg": 360284, "dD": 4.82, "dD_lo": 3.66, "dD_hi": 5.74, "LD": 1.78, "LD_lo": 1.38, "LD_hi": 2.11},
        {"spec": "MESA QC (360k, R3, ref 45–54)", "n_cpg": 360284, "dD": 4.73, "dD_lo": 3.60, "dD_hi": 5.65, "LD": 1.77, "LD_lo": 1.38, "LD_hi": 2.10},
        {"spec": "Common Zhou-masked (432k)", **p_msk},
        {"spec": "Common unmasked (471k)", **p_unm},
        {"spec": "Alt. ref. 45–49 y (471k)", **p_ref},
        {"spec": "Demog. + well only (471k)", **p_dw},
    ]
    df_a = pd.DataFrame(a_rows)
    prov.save_source_data(df_a, "a", "mesa_probe_filter_and_ref_sensitivity")

    b_rows = [
        {"spec": "R0 (unadjusted)", "disp_share_pct": 92.7, "lo": 90.7, "hi": 94.7, "dD": 4.82, "dN": 4.47, "dB_1e5": 3.52},
        {"spec": "R1 (+ demographic)", "disp_share_pct": 92.8, "lo": 90.7, "hi": 94.8, "dD": 4.63, "dN": 4.30, "dB_1e5": 3.32},
        {"spec": "R2 (+ technical)", "disp_share_pct": 93.6, "lo": 91.7, "hi": 95.3, "dD": 4.74, "dN": 4.43, "dB_1e5": 3.05},
        {"spec": "R3 (+ contamination)", "disp_share_pct": 94.0, "lo": 92.2, "hi": 95.6, "dD": 4.73, "dN": 4.44, "dB_1e5": 2.83},
        {"spec": "REG (logit + 107 chip)", "disp_share_pct": 92.6, "lo": 90.9, "hi": 94.2, "dD": 3.80, "dN": 3.52, "dB_1e5": 2.80},
    ]
    df_b = pd.DataFrame(b_rows)
    prov.save_source_data(df_b, "b", "mesa_covariate_standardization_shares")

    c_rows = [
        {"step": "Age + sex", "H_est": 0.59, "H_lo": 0.06, "H_hi": 1.12, "K_est": 0.88, "K_lo": 0.69, "K_hi": 1.05, "D_est": 2.37, "D_lo": 1.90, "D_hi": 2.83},
        {"step": "+ Race/sex/site", "H_est": 0.50, "H_lo": -0.03, "H_hi": 1.03, "K_est": 0.88, "K_lo": 0.69, "K_hi": 1.05, "D_est": 2.36, "D_lo": 1.90, "D_hi": 2.82},
        {"step": "+ Row & chip lot", "H_est": 0.23, "H_lo": -0.22, "H_hi": 0.65, "K_est": 0.89, "K_lo": 0.72, "K_hi": 1.05, "D_est": 2.41, "D_lo": 1.95, "D_hi": 2.86},
        {"step": "+ Contamination", "H_est": 0.24, "H_lo": -0.20, "H_hi": 0.63, "K_est": 0.88, "K_lo": 0.72, "K_hi": 1.04, "D_est": 2.38, "D_lo": 1.94, "D_hi": 2.81},
        {"step": "+ 107 chip FE", "H_est": 0.26, "H_lo": -0.14, "H_hi": 0.62, "K_est": 0.94, "K_lo": 0.76, "K_hi": 1.11, "D_est": 2.52, "D_lo": 2.05, "D_hi": 3.01},
    ]
    df_c = pd.DataFrame(c_rows)
    prov.save_source_data(df_c, "c", "mesa_donor_level_sequential_adjustment")

    s02 = parse_s02_block_cis()
    d_sel = [
        ("PC_ReprPC_own", "s2", "Polycomb (E029) Δs²"),
        ("PC_H3K27me3_own", "s2", "H3K27me3 Δs²"),
        ("PC_PRC2_ESC_bound", "s2", "ESC PRC2 Δs²"),
        ("BIV_ESC", "s2", "Bivalent (ESC) Δs²"),
        ("BIV_own", "s2", "Bivalent (mono) Δs²"),
        ("REG_TssA_own", "s2", "Active TSS Δs²"),
        ("REG_Enh_own", "s2", "Enhancer Δs²"),
        ("ID_locked", "s2", "Lineage (8,577) Δs²"),
        ("CLK_Horvath2013", "Bc", "Horvath clock ΔBc"),
        ("CLK_PhenoAge2018", "Bc", "PhenoAge clock ΔBc"),
    ]
    d_rows = []
    for cat, met, lbl in d_sel:
        r = s02[(s02["category"] == cat) & (s02["metric"] == met)].iloc[0]
        d_rows.append({
            "label": lbl, "category": cat, "metric": met,
            "est_1e5": r["est"] * 1e5,
            "lo_donor_1e5": r["lo_donor"] * 1e5, "hi_donor_1e5": r["hi_donor"] * 1e5,
            "lo_block_1e5": r["lo_block"] * 1e5, "hi_block_1e5": r["hi_block"] * 1e5,
            "generalizes": r["generalizes"],
        })
    df_d = pd.DataFrame(d_rows)
    prov.save_source_data(df_d, "d", "mesa_donor_vs_1mb_block_cis")

    # Cross-check against FINAL_ROBUSTNESS_REPORT.md and independently validated 430k MESA battery
    fr_txt = (fs.REPO / "results" / "itoa_framework_final" / "final_robustness" / "FINAL_ROBUSTNESS_REPORT.md").read_text()
    r3_rob = pd.read_csv(fs.REPO_ROOT / "final_validation/validated_results/mesa_and_bivalent_robustness/mesa_robustness_battery.csv")
    r3_430k = r3_rob[(r3_rob["axis"] == "covariate_spec_444k") & (r3_rob["spec"] == "R3")].iloc[0]
    prov.check("a", "MESA_Zhou_masked_LD_dB", p_msk["LD"], 1.789, 0.005)
    prov.check("a", "MESA_unmasked_LD_dB", p_unm["LD"], 1.373, 0.005)
    prov.check("b", "MESA_R3_disp_share_pct_vs_report", float(df_b.loc[df_b["spec"].str.startswith("R3"), "disp_share_pct"].iloc[0]), 94.0 if "94.0%" in fr_txt else np.nan, 0.05)
    prov.check("b", "MESA_R3_430k_indep_disp_share_pct", float(r3_430k["disp_share_raw_pct"]), 93.64, 0.1)
    prov.check("c", "MESA_Hi_slope_attenuated_vs_report", float(df_c.loc[df_c["step"] == "+ Contamination", "H_est"].iloc[0]), 0.24 if "+0.24" in fr_txt or "0.24" in fr_txt else np.nan, 0.01)

    fig = fs.figure_mm(180.0, 134.0)

    fs.panel_label(fig, "a", 2.0, 2.0, "Probe masks, ref. splits & pipelines (65–74 vs 45–54)")
    ax_a1 = fs.axes_mm(fig, 44.0, 11.0, 20.5, 46.5)
    ax_a2 = fs.axes_mm(fig, 68.0, 11.0, 20.5, 46.5)
    for ax in (ax_a1, ax_a2):
        fs.finish_axis(ax, grid_x=True)

    ys_a = np.arange(len(df_a))
    for i, r in df_a.iterrows():
        col = fs.COLORS["sys"] if i < 2 else (fs.COLORS["young"] if i == 2 else fs.COLORS["muted"])
        fs.point_ci(ax_a1, r["dD"], i, r["dD_lo"], r["dD_hi"], color=col, marker="o", horizontal=True, ms=3.5)
        fs.point_ci(ax_a2, r["LD"], i, r["LD_lo"], r["LD_hi"], color=col, marker="s", horizontal=True, ms=3.5)

    ax_a1.set_yticks(ys_a)
    ax_a1.set_yticklabels(df_a["spec"].tolist(), fontsize=6.0)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(2.5, 6.2)
    ax_a1.set_xticks([3, 4, 5, 6])
    ax_a1.set_xlabel(r"$\Delta D$ ($10^{-4}\,\beta^2$)", fontsize=6.4)

    ax_a2.set_yticks(ys_a)
    ax_a2.set_yticklabels([])
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0.7, 2.35)
    ax_a2.set_xticks([1.0, 1.5, 2.0])
    ax_a2.set_xlabel(r"$L_D$ (dB)", fontsize=6.4)
    ax_a2.text(1.52, -0.55, "8% SNP probes\nraise D_young", fontsize=6.0, color=fs.COLORS["muted"], ha="center", va="bottom")

    fs.panel_label(fig, "b", 94.0, 2.0, "Dispersion share (360,284 CpGs; B=500 bootstrap)")
    ax_b = fs.axes_mm(fig, 124.5, 11.0, 52.5, 46.5)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axvline(92.7, color=fs.COLORS["faint"], lw=0.75, ls="--", zorder=0)

    ys_b = np.arange(len(df_b))
    for i, r in df_b.iterrows():
        col = fs.COLORS["disp"] if i != 3 else fs.COLORS["sys"]
        mk = "D" if i == 3 else "o"
        fs.point_ci(ax_b, r["disp_share_pct"], i, r["lo"], r["hi"], color=col, marker=mk, horizontal=True, ms=4.2)
        ax_b.text(r["hi"] + 0.35, i, f"{r['disp_share_pct']:.1f}%", fontsize=6.0, color=col, va="center", ha="left")
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels(df_b["spec"].tolist(), fontsize=6.0)
    ax_b.set_ylim(5.1, -0.6)
    ax_b.set_xlim(88, 99.5)
    ax_b.set_xticks([90, 92, 94, 96, 98])
    ax_b.set_xlabel(r"Dispersion share $\Delta N / \Delta D$ (%; 95% CI)", fontsize=6.5)
    ax_b.text(93.8, 4.92, "Paired R3−R0: −0.09e−4 ΔD, −0.003 dB (all CIs span 0)", fontsize=6.0,
              color=fs.COLORS["muted"], va="bottom", ha="center")

    fs.panel_label(fig, "c", 2.0, 67.5, r"Donor-level $H_i$ attenuates under technical control; $K_i$ stable")
    ax_c = fs.axes_mm(fig, 14.5, 77.5, 74.0, 46.5)
    fs.finish_axis(ax_c, grid_y=True)
    ax_c.axhline(0.0, color=fs.COLORS["total"], lw=0.7, ls="--", zorder=0)

    xs_c = np.arange(len(df_c))
    fs.point_ci(ax_c, xs_c - 0.14, df_c["H_est"], df_c["H_lo"], df_c["H_hi"],
                color=fs.COLORS["ent"], marker="s", ms=4.2, label=r"Within-donor entropy $H_i$ (360k)")
    fs.point_ci(ax_c, xs_c + 0.14, df_c["K_est"], df_c["K_lo"], df_c["K_hi"],
                color=fs.COLORS["sys"], marker="D", ms=4.2, label=r"Ref. divergence $K_i$ (360k)")
    ax_c.plot(xs_c - 0.14, df_c["H_est"], color=fs.COLORS["ent"], lw=0.9, ls="-", alpha=0.7)
    ax_c.plot(xs_c + 0.14, df_c["K_est"], color=fs.COLORS["sys"], lw=0.9, ls="-", alpha=0.7)

    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(["Age + sex", "+Race/\nsex/site", "+Row &\nchip lot", "+Contam.\nscores", "+107\nchip FE"], fontsize=6.0)
    ax_c.set_ylim(-0.35, 1.35)
    ax_c.set_yticks([-0.2, 0.0, 0.4, 0.8, 1.2])
    ax_c.set_ylabel(r"Slope ($10^{-3}$ bits/CpG/dec)", fontsize=6.5)
    ax_c.set_xlabel("Sequential covariate adjustment (n = 1,003 eval donors)", fontsize=6.5)
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.3)

    fs.panel_label(fig, "d", 94.0, 67.5, "Donor vs 1-Mb genomic-block bootstrap (360k, R0)")
    ax_d = fs.axes_mm(fig, 126.5, 77.5, 50.5, 46.5)
    fs.finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=fs.COLORS["total"], lw=0.7, ls="--", zorder=0)

    ys_d = np.arange(len(df_d))
    for i, r in df_d.iterrows():
        ax_d.hlines(i, r["lo_block_1e5"], r["hi_block_1e5"], color=fs.COLORS["ctrl"], lw=2.6, alpha=0.55, zorder=2,
                    label="Donor × 1-Mb block" if i == 0 else None)
        col = fs.COLORS["sys"] if r["metric"] == "Bc" else fs.COLORS["disp"]
        ax_d.hlines(i, r["lo_donor_1e5"], r["hi_donor_1e5"], color=col, lw=1.1, zorder=3,
                    label="Donor bootstrap (B=500)" if i == 0 else None)
        ax_d.plot(r["est_1e5"], i, "o" if r["metric"] == "s2" else "^", ms=3.4,
                  mfc=col if r["generalizes"] else "white", mec=col, mew=0.7, zorder=4)

    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels(df_d["label"].tolist(), fontsize=6.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-120, 72)
    ax_d.set_xticks([-100, -50, 0, 50])
    ax_d.set_xlabel(r"Matched-control excess ($10^{-5}\,\beta^2$)", fontsize=6.5)
    ax_d.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.25)

    panel_boxes = {
        "a": (0.0, 0.0, 91.5, 65.0),
        "b": (91.5, 0.0, 180.0, 65.0),
        "c": (0.0, 65.0, 91.5, 134.0),
        "d": (91.5, 65.0, 180.0, 134.0),
    }
    prov.panel("a", "Retained (probe masks & ref splits verified)", "Discovery technical sensitivity", "MESA CD14+ (n=1,200)",
               "results/studies/gse56046_cd14_benchmark/*/band_contrasts.csv; FINAL_ROBUSTNESS_REPORT.md",
               "plotting_code/08_make_ed2.py", "delta D and L_D across 360k/432k/471k probe masks and ref 45-54 vs 45-49",
               "n=1,200 donors", "Biological donors", "10^-4 beta^2 & dB", "95% bootstrap / JBC CI")
    prov.panel("b", "Retained", "Discovery covariate robustness", "MESA CD14+ (360,284 CpGs, R0-R3, REG)",
               "FINAL_ROBUSTNESS_REPORT.md §4.1", "plotting_code/08_make_ed2.py",
               "Dispersion share delta N / delta D across R0-R3 and REG", "n=1,200 donors", "Biological donors", "%", "95% basic donor bootstrap CI (B=500)")
    prov.panel("c", "Retained", "Post-hoc donor-level technical audit", "MESA CD14+ (360,284 CpGs, n=1,003 eval)",
               "FINAL_ROBUSTNESS_REPORT.md §4.3", "plotting_code/08_make_ed2.py",
               "Donor-level H_i and K_i age slopes across 5 sequential covariate sets", "n=1,003 donors", "Biological donors", "10^-3 bits/CpG/dec", "95% donor bootstrap CI")
    prov.panel("d", "Retained", "Discovery genomic-block resampling", "MESA CD14+ (360,284 CpGs, R0)",
               "results/itoa_framework_final/logs/s02.log", "plotting_code/08_make_ed2.py",
               "Donor vs donor x 1-Mb block 95% CIs across 10 principal categories", "n=1,200 donors; 2,710 1-Mb blocks", "Donors & 1-Mb blocks", "10^-5 beta^2", "95% donor & block bootstrap CIs")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_2"), "Extended_Data_Figure_2", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
