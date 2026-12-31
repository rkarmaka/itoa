#!/usr/bin/env python3
"""Extended Data Figure 4 — Cross-cohort replication robustness & denominator reconciliation.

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
    t26 = pd.read_csv(fs.RESULTS / "results" / "replication" / "tallies_prespecified_26pop_frozen.csv")
    led = pd.read_csv(fs.RESULTS / "results" / "replication" / "replication_ledger_frozen_1223rows.csv")
    bj = pd.read_csv(fs.RESULTS / "results" / "replication" / "adr0011_bootstrap_vs_jackknife_changes.csv")
    ss = pd.read_csv(fs.RESULTS / "results" / "replication" / "adr0011_span_scaling_sensitivity_changes.csv")
    df32 = pd.read_csv(fs.RESULTS / "results" / "replication" / "cross_cell_type_32populations_frozen.csv")
    pair = pd.read_csv(fs.RESULTS / "results" / "replication" / "paired_cross_lineage_summary.csv")

    prov = fs.ProvenanceRecorder("Extended_Data_Figure_4")

    # Exact denominator audit directly from frozen files
    n_repl = int(t26["replicated"].sum())
    n_att = int(t26["attenuated_or_null"].sum())
    n_con = int(t26["contradicted"].sum())
    n_uni = int(t26["uninformative"].sum())
    n_blk = int(t26["blocked"].sum())
    n_ne = int(t26["not_estimable"].sum())
    n_eval_26 = n_repl + n_att + n_con + n_uni
    n_tot_26 = int(t26["n_tests"].sum())
    n_all_32 = int(len(led))
    n_jk_32 = int((led["inference_method"] == "jackknife").sum())
    n_jk_26 = int(((led["standing"] == "prespecified_replication") & (led["inference_method"] == "jackknife")).sum())

    denom_df = pd.DataFrame([
        {"universe": "Prespecified 26 pop (all rows)", "total": n_tot_26, "evaluable": n_eval_26,
         "replicated": n_repl, "attenuated_or_null": n_att, "contradicted": n_con, "uninformative": n_uni,
         "blocked": n_blk, "not_estimable": n_ne, "uninf_pct_of_evaluable": 100.0 * n_uni / n_eval_26,
         "uninf_pct_of_total": 100.0 * n_uni / n_tot_26},
        {"universe": "All 32 pop (26 prespec + 6 expl)", "total": n_all_32,
         "evaluable": int(led["verdict"].isin(["replicated", "attenuated_or_null", "contradicted", "uninformative"]).sum()),
         "replicated": int((led["verdict"] == "replicated").sum()),
         "attenuated_or_null": int((led["verdict"] == "attenuated_or_null").sum()),
         "contradicted": int((led["verdict"] == "contradicted").sum()),
         "uninformative": int((led["verdict"] == "uninformative").sum()),
         "blocked": int((led["verdict"] == "blocked").sum()),
         "not_estimable": int((led["verdict"] == "not_estimable").sum()),
         "uninf_pct_of_evaluable": 100.0 * (led["verdict"] == "uninformative").sum() / led["verdict"].isin(["replicated", "attenuated_or_null", "contradicted", "uninformative"]).sum(),
         "uninf_pct_of_total": 100.0 * (led["verdict"] == "uninformative").sum() / n_all_32},
    ])
    prov.save_source_data(denom_df, "ab", "frozen_ledger_denominator_reconciliation")

    # Verify all exact counts!
    prov.check("a", "prespec_replicated_total", n_repl, 198, 0)
    prov.check("a", "prespec_attenuated_total", n_att, 120, 0)
    prov.check("a", "prespec_contradicted_total", n_con, 33, 0)
    prov.check("a", "prespec_uninformative_total", n_uni, 605, 0)
    prov.check("a", "prespec_evaluable_total", n_eval_26, 956, 0)
    prov.check("a", "prespec_all_rows_total", n_tot_26, 989, 0)
    prov.check("a", "prespec_uninf_pct_of_956", 100.0 * n_uni / n_eval_26, 63.2845, 0.05)
    prov.check("b", "all32_ledger_rows", n_all_32, 1223, 0)
    prov.check("b", "jackknife_rows_all32", n_jk_32, 460, 0)
    prov.check("b", "jackknife_rows_prespec26", n_jk_26, 373, 0)
    prov.check("b", "total_boot_to_jbc_changes", len(bj), 65, 0)
    prov.check("b", "total_span_scaling_changes", len(ss), 86, 0)

    sel_claims = [
        ("G1", "dD", "G1: Total ΔD"),
        ("G2/G3", "dBc", "G2/G3: Systematic ΔBc"),
        ("G2", "ds2", "G2: Dispersion Δs²"),
        ("E1/E3", "dI", "E1/E3: Sample MI ΔI"),
        ("C2", "hannum", "C2: Hannum clock ΔBc"),
        ("C2", "horvath", "C2: Horvath clock ΔBc"),
        ("C2", "CLK_PhenoAge_delta_Bc", "C2: PhenoAge clock ΔBc"),
        ("C4", "PC_PRC2_ESC_lowq_hypermethylation", "C4: Low-q PRC2 gain"),
        ("C4", "BIV_ESC_lowq_hypermethylation", "C4: Low-q Biv. gain"),
        ("C3", "prc2_esc", "C3: PRC2 excess Δs²"),
        ("C6", "tssa", "C6: Active TSS Δs²"),
        ("C9", "total_departure_masks_components", "C9: Masked components"),
    ]
    a_rows = []
    for cl, est, lbl in sel_claims:
        r = t26[(t26["claim"] == cl) & (t26["estimand"] == est)].iloc[0]
        a_rows.append({
            "label": lbl, "claim": cl, "estimand": est, "n_tests": int(r["n_tests"]),
            "replicated": int(r["replicated"]), "attenuated_or_null": int(r["attenuated_or_null"]),
            "contradicted": int(r["contradicted"]), "uninformative": int(r["uninformative"]),
        })
    df_a = pd.DataFrame(a_rows)
    prov.save_source_data(df_a, "a", "prespecified_26pop_verdict_tallies")

    bj_counts = bj.groupby(["verdict_old_bootstrap", "verdict_new_default"]).size().reset_index(name="n")
    bj_counts.columns = ["from_verdict", "to_verdict", "n"]
    ss_counts = ss.groupby(["verdict_linear", "verdict_quad"]).size().reset_index(name="n")
    ss_counts.columns = ["from_verdict", "to_verdict", "n"]
    prov.save_source_data(bj_counts, "b", "adr0011_boot_to_jbc_transitions")
    prov.save_source_data(ss_counts, "b", "adr0011_span_scaling_transitions")

    df32["n_eval"] = df32["n_young"] + df32["n_old"]
    df32["ci_hw_D"] = 0.5 * (df32["delta_D_ci_high"] - df32["delta_D_ci_low"])
    prov.save_source_data(df32[["dataset", "population", "standing", "n_eval", "delta_D_1e4", "ci_hw_D", "delta_s2_1e4", "delta_Bc_1e4"]], "c", "sample_size_precision_and_platform")

    d_rows = [{"label": "MESA: CD4+ − Mono (211)", "dD": -4.39, "dD_lo": -7.41, "dD_hi": -1.00, "ds2": np.nan, "ds2_lo": np.nan, "ds2_hi": np.nan}]
    lbl_map = {
        "gse87640_cd14_vs_cd4": "GSE87640: CD4+ − Mono (55)",
        "gse59065_cd8_vs_cd4": "GSE59065*: CD4+ − CD8+ (98)",
        "gse137594_cd19_vs_gse137593_cd4": "GSE137593/4: CD4+ − B (81)",
        "gse279509_neun_vs_sox10": "GSE279509: SOX10 − NeuN (140)",
        "gse41826_neuron_vs_glia": "GSE41826: Glia − Neuron (44)",
        "gse66351_neuron_vs_glia": "GSE66351: Glia − Neuron (31)",
    }
    for _, r in pair.iterrows():
        arr = json.loads(r["c8_summary_json"])
        dd = [x for x in arr if x["design"] == "band_contrast" and x["metric"] == "delta_D"][0]
        ds = [x for x in arr if x["design"] == "band_contrast" and x["metric"] == "delta_s2"][0]
        d_rows.append({
            "label": lbl_map[r["paired_id"]],
            "dD": float(dd["diff_b_minus_a"]) * 1e4, "dD_lo": float(dd["diff_ci_low"]) * 1e4, "dD_hi": float(dd["diff_ci_high"]) * 1e4,
            "ds2": float(ds["diff_b_minus_a"]) * 1e4, "ds2_lo": float(ds["diff_ci_low"]) * 1e4, "ds2_hi": float(ds["diff_ci_high"]) * 1e4,
        })
    df_d = pd.DataFrame(d_rows)
    prov.save_source_data(df_d, "d", "paired_lineage_linear_units")

    fig = fs.figure_mm(180.0, 145.0)

    # Panel a
    fs.panel_label(fig, "a", 2.0, 2.0, "Prespecified verdicts (26 pop: 956 eval. / 989 total)")
    ax_a = fs.axes_mm(fig, 38.0, 13.0, 51.0, 51.0)
    fs.finish_axis(ax_a, grid_x=True)

    ys_a = np.arange(len(df_a))
    cats_v = [
        ("replicated", "Replicated (198)", fs.COLORS["young"]),
        ("attenuated_or_null", "Atten./null (120)", fs.COLORS["sys"]),
        ("contradicted", "Contradicted (33)", fs.COLORS["disp"]),
        ("uninformative", "Uninf. (605; 63.3%)", "#D8D8D8"),
    ]
    lefts = np.zeros(len(df_a))
    for col_k, lbl, col in cats_v:
        vals = df_a[col_k].to_numpy()
        ax_a.barh(ys_a, vals, left=lefts, height=0.66, color=col, edgecolor="white", lw=0.4, label=lbl, zorder=3)
        for i, v in enumerate(vals):
            if v >= 4:
                tc = "white" if col_k != "uninformative" else fs.COLORS["muted"]
                ax_a.text(lefts[i] + v / 2, i, str(int(v)), fontsize=6.0, color=tc, ha="center", va="center", zorder=4)
        lefts += vals

    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels(df_a["label"].tolist(), fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 26)
    ax_a.set_xticks([0, 6, 13, 20, 26])
    ax_a.set_xlabel("Prespecified populations (out of 26; +25 blocked, 8 n.e.)", fontsize=6.2)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False, fontsize=6.0,
                handlelength=0.9, columnspacing=0.6, borderaxespad=0.0)

    # Panel b: Exact verified denominators across full 1,223-row ledger (32 pop)
    fs.panel_label(fig, "b", 94.5, 2.0, "ADR-0011 sensitivity (full 32-pop ledger: 1,223 rows)")
    ax_b = fs.axes_mm(fig, 134.0, 13.0, 43.0, 51.0)
    fs.finish_axis(ax_b, grid_x=True)

    b_bars = [
        ("Boot→JBC: Repl.→Uninf.", int(bj_counts[(bj_counts["from_verdict"] == "replicated") & (bj_counts["to_verdict"] == "uninformative")]["n"].sum()), fs.COLORS["disp"]),
        ("Boot→JBC: Atten.→Uninf.", int(bj_counts[(bj_counts["from_verdict"] == "attenuated_or_null") & (bj_counts["to_verdict"] == "uninformative")]["n"].sum()), fs.COLORS["sys"]),
        ("Boot→JBC: Other shifts", int(len(bj) - bj_counts[(bj_counts["from_verdict"].isin(["replicated", "attenuated_or_null"])) & (bj_counts["to_verdict"] == "uninformative")]["n"].sum()), fs.COLORS["ctrl"]),
        ("Span: Uninf.→Atten.", int(ss_counts[(ss_counts["from_verdict"] == "uninformative") & (ss_counts["to_verdict"] == "attenuated_or_null")]["n"].sum()), fs.COLORS["reprog"]),
        ("Span: Repl.→Atten.", int(ss_counts[(ss_counts["from_verdict"] == "replicated") & (ss_counts["to_verdict"] == "attenuated_or_null")]["n"].sum()), fs.COLORS["old"]),
        ("Span: Other shifts", int(len(ss) - ss_counts[(ss_counts["from_verdict"].isin(["uninformative", "replicated"])) & (ss_counts["to_verdict"] == "attenuated_or_null")]["n"].sum()), fs.COLORS["ent"]),
    ]
    ys_b = np.array([0.0, 1.0, 2.0, 3.5, 4.5, 5.5])
    ax_b.axhline(2.75, color=fs.COLORS["grid"], lw=0.8)
    for idx, (lbl, cnt, col) in enumerate(b_bars):
        ax_b.barh(ys_b[idx], cnt, height=0.6, color=col, alpha=0.88, zorder=3)
        ax_b.text(cnt + 1.2, ys_b[idx], str(cnt), fontsize=6.2, fontweight="bold", color=col, va="center", ha="left")
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([x[0] for x in b_bars], fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 96)
    ax_b.set_xticks([0, 25, 50, 75])
    ax_b.set_xlabel("Verdict changes (all 32 pop: 65 JBC / 86 span)", fontsize=6.2)
    ax_b.text(94, 0.15, "65 JBC flips\n(460 JK rows;\n373 prespec.)", fontsize=6.0,
              color=fs.COLORS["muted"], ha="right", va="top", linespacing=1.12)

    # Panel c
    fs.panel_label(fig, "c", 2.0, 76.0, "Sample-size precision & array platform check")
    ax_c1 = fs.axes_mm(fig, 14.0, 85.5, 44.0, 47.0)
    ax_c2 = fs.axes_mm(fig, 68.5, 85.5, 22.0, 47.0)
    fs.finish_axis(ax_c1, grid_x=True, grid_y=True)
    fs.finish_axis(ax_c2, grid_y=True)

    is_presp = df32["standing"] == "prespecified_replication"
    ax_c1.scatter(df32[is_presp]["n_eval"], df32[is_presp]["ci_hw_D"], s=18, color=fs.COLORS["sys"], alpha=0.75, label="Prespecified (26)")
    ax_c1.scatter(df32[~is_presp]["n_eval"], df32[~is_presp]["ci_hw_D"], s=18, facecolors="white", edgecolors=fs.COLORS["disp"], lw=0.9, label="Disc./Expl. (6)")
    n_grid = np.geomspace(8, 700, 50)
    ax_c1.plot(n_grid, 0.91 * np.sqrt(540.0 / n_grid), "--", color=fs.COLORS["faint"], lw=0.85, label=r"$\propto n^{-1/2}$ scaling")
    ax_c1.set_xscale("log")
    ax_c1.set_yscale("log")
    ax_c1.set_xlim(7, 800)
    ax_c1.set_ylim(0.5, 350)
    ax_c1.set_xlabel("Evaluation donors (n_young + n_old)", fontsize=6.3)
    ax_c1.set_ylabel(r"$\Delta D$ 95% JBC CI half-width ($10^{-4}$)", fontsize=6.3)
    ax_c1.legend(loc="upper right", frameon=False, fontsize=6.0, borderaxespad=0.25)

    g22 = df32[df32["dataset"] == "GSE222595"].set_index("population")
    ax_c2.axhline(0.0, color=fs.COLORS["total"], lw=0.7, ls="--", zorder=0)
    for idx, (depot, p450, pepic) in enumerate([("SubQ", "SubQ_450K", "SubQ_EPIC"), ("Visc", "Visc_450K", "Visc_EPIC")]):
        r4, re_ = g22.loc[p450], g22.loc[pepic]
        fs.point_ci(ax_c2, idx - 0.16, r4["delta_D_1e4"], r4["delta_D_ci_low"], r4["delta_D_ci_high"],
                    color=fs.COLORS["sys"], marker="o", ms=3.5, label="450K" if idx == 0 else None)
        fs.point_ci(ax_c2, idx + 0.16, re_["delta_D_1e4"], re_["delta_D_ci_low"], re_["delta_D_ci_high"],
                    color=fs.COLORS["disp"], marker="s", ms=3.5, label="EPIC" if idx == 0 else None)
    ax_c2.set_xlim(-0.55, 1.55)
    ax_c2.set_ylim(-4.5, 15.0)
    ax_c2.set_xticks([0, 1])
    ax_c2.set_xticklabels(["SubQ", "Visc"], fontsize=6.2)
    ax_c2.set_ylabel(r"$\Delta D$ ($10^{-4}\,\beta^2$)", fontsize=6.3, labelpad=1)
    ax_c2.set_title("GSE222595", fontsize=6.2, pad=2)
    ax_c2.legend(loc="upper left", frameon=False, fontsize=6.0, handletextpad=0.15, borderaxespad=0.2)

    # Panel d
    fs.panel_label(fig, "d", 94.5, 76.0, r"Matched-donor lineage contrasts (linear $10^{-4}\,\beta^2$)")
    ax_d = fs.axes_mm(fig, 134.5, 85.5, 42.5, 47.0)
    fs.finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    ys_d = np.arange(len(df_d))
    for i, r in df_d.iterrows():
        fs.point_ci(ax_d, r["dD"], i - 0.14, r["dD_lo"], r["dD_hi"], color=fs.COLORS["total"], marker="D",
                    horizontal=True, ms=3.4, label=r"$\Delta\Delta D$" if i == 0 else None)
        if pd.notna(r["ds2"]):
            fs.point_ci(ax_d, r["ds2"], i + 0.14, r["ds2_lo"], r["ds2_hi"], color=fs.COLORS["disp"], marker="o",
                        horizontal=True, ms=3.4, label=r"$\Delta\Delta s^2$" if i == 1 else None)
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels(df_d["label"].tolist(), fontsize=6.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-29, 16)
    ax_d.set_xticks([-20, -10, 0, 10])
    ax_d.set_xlabel(r"Paired difference ($10^{-4}\,\beta^2$; 95% CI)", fontsize=6.4)
    ax_d.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.25)

    panel_boxes = {
        "a": (0.0, 0.0, 92.5, 74.0),
        "b": (92.5, 0.0, 180.0, 74.0),
        "c": (0.0, 74.0, 92.5, 145.0),
        "d": (92.5, 74.0, 180.0, 145.0),
    }
    prov.panel("a", "Revised (exact 956 evaluable / 989 total prespecified denominator verified)",
               "Frozen ADR-0011 prespecified replication", "26 prespecified populations",
               "results/replication/tallies_prespecified_26pop_frozen.csv", "plotting_code/10_make_ed4.py",
               "198 replicated, 120 attenuated/null, 33 contradicted, 605 uninformative (63.3% of 956 evaluable; +25 blocked, 8 not estimable = 989)",
               "26 populations x 46 claims (956 evaluable)", "Populations / claim tests", "Count", "Frozen ADR-0011 JBC")
    prov.panel("b", "Revised (removed unverified '818' label; reconciled exact 1,223-row / 460-JK test universes)",
               "Methodological sensitivity audit (ADR-0011)", "All 32 populations (1,223 ledger rows; 460 jackknife rows)",
               "adr0011_bootstrap_vs_jackknife_changes.csv; adr0011_span_scaling_sensitivity_changes.csv; replication_ledger_frozen_1223rows.csv",
               "plotting_code/10_make_ed4.py",
               "65 verdict transitions from bootstrap to JBC (460 JK rows across 32 pop) and 86 under span scaling",
               "1,223 ledger rows (460 JK rows)", "Tests", "Count", "Exact audit")
    prov.panel("c", "Retained", "Cross-cohort precision & platform check", "32 populations & GSE222595 450K/EPIC",
               "cross_cell_type_32populations_frozen.csv", "plotting_code/10_make_ed4.py",
               "JBC CI half-width vs donor count and same-donor 450K vs EPIC adipocyte contrast", "32 populations (GSE222595 n=48)", "Biological donors", "10^-4 beta^2", "95% JBC CI")
    prov.panel("d", "Retained", "Matched-donor paired contrasts", "MESA paired (n=211) + 6 external paired cohorts",
               "paired_cross_lineage_summary.csv; FINAL_ROBUSTNESS_REPORT.md §7", "plotting_code/10_make_ed4.py",
               "Linear paired differences in delta D and delta s^2", "n=31 to 211 paired donors", "Paired donors", "10^-4 beta^2", "95% paired bootstrap CI")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_4"), "Extended_Data_Figure_4", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
