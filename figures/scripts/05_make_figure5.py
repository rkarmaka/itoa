#!/usr/bin/env python3
"""Main Figure 5 — The genomic architecture of epigenetic aging and its relationship to clocks (RESTRUCTURED).

Substantial structural revision implementing every requirement of Section 3 (Figure 5):
  a  Functional categories and matched controls: balances measured baseline features (replaces
     wording implying all confounding is removed).
  b  Functional architecture in MESA monocytes (16 categories, Hannum axis break, both lineage definitions).
  c  Cross-population functional architecture: UPGRADED to ALL 27 populations (MESA discovery +
     ALL 26 prespecified replication populations, restoring GSE252045 CD8_CM, CD8_Naive, and GSE52112 MSC).
  d  RESTORED: Regional information-theoretic decomposition in MESA monocytes (360,284 CpGs, 65-74 vs 45-54):
     exact band-level delta KL(Pbar||Q) + delta I(M;S) in bits/CpG (Hannum 70.7% sys., Polycomb 5.0% sys.)
     and matched-control excess delta KL(Pbar||Q) & delta I(M;S) across all 7 named functional classes.
  e  RESTORED: Paired MESA monocyte vs CD4+ T-cell functional architecture (n = 211 paired donors,
     R_pair = 39, 65-74 vs 45-54) showing Polycomb/bivalent, clock, and active-promoter paired contrasts
     (ESC PRC2 -39.8 [-56.9, -23.5], H3K27me3 -48.7, Polycomb -64.9, ESC bivalent -30.4, Hannum -126 [-174, -72]).
  f  COMBINED: Predicted PhenoAge vs individual methylome-wide departure D_i (bulk whole blood, n = 548)
     with prespecified matched-PhenoAge divergent-D_i pairs overlaid directly. (Aggregate clock vs non-clock
     share moved to Extended Data Figure 10.)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


HEATMAP_CATS = [
    ("CLK_Hannum", "Hannum"),
    ("CLK_Horvath1", "Horvath"),
    ("CLK_PhenoAge", "PhenoAge"),
    ("PC_PRC2_ESC", "PRC2 ESC"),
    ("PC_ReprPC_own", "Polycomb"),
    ("BIV_ESC", "Biv. ESC"),
    ("BIV_own", "Biv. own"),
    ("ID_lineage", "Lineage"),
    ("REG_TssA_own", "Active TSS"),
    ("REG_Enh_own", "Enhancer"),
    ("REG_Tx_own", "Transcr."),
    ("REG_Het_own", "Heterochr."),
]

# COMPLETE 27 populations: MESA discovery (1) + ALL 26 prespecified replication populations
HEATMAP_POPS = [
    ("gse56046_cd14_benchmark", "primary", "MESA CD14+ (disc.)", "Monocyte", "discovery"),
    ("gse201752_cd14_replication", "primary", "GSE201752 CD14+", "Monocyte", "prespecified"),
    ("gse87640_leukocyte_replication", "CD14", "GSE87640 CD14+", "Monocyte", "prespecified"),
    ("gse131989_leukocyte_replication", "CD4Mem", "GSE131989 CD4mem", "T_cell", "prespecified"),
    ("gse131989_leukocyte_replication", "CD4Nv", "GSE131989 CD4nv", "T_cell", "prespecified"),
    ("gse137593_cd4_replication", "primary", "GSE137593 CD4+", "T_cell", "prespecified"),
    ("gse252045_cd8_replication", "CD8_CM", "GSE252045 CD8 CM", "T_cell", "prespecified"),
    ("gse252045_cd8_replication", "CD8_Naive", "GSE252045 CD8 nv", "T_cell", "prespecified"),
    ("gse59065_cd8_replication", "primary", "GSE59065 CD8+", "T_cell", "prespecified"),
    ("gse79237_cd4nv_replication", "primary", "GSE79237 CD4nv", "T_cell", "prespecified"),
    ("gse87640_leukocyte_replication", "CD4", "GSE87640 CD4+", "T_cell", "prespecified"),
    ("gse87640_leukocyte_replication", "CD8", "GSE87640 CD8+", "T_cell", "prespecified"),
    ("gse131989_leukocyte_replication", "CD19", "GSE131989 CD19+ B", "B_cell", "prespecified"),
    ("gse137594_cd19_replication", "primary", "GSE137594 CD19+ B", "B_cell", "prespecified"),
    ("gse112179_neun_replication", "primary", "GSE112179 NeuN+", "Neuron", "prespecified"),
    ("gse279509_cortex_replication", "NeuNPos", "GSE279509 NeuN+", "Neuron", "prespecified"),
    ("gse41826_cortex_replication", "Neuron", "GSE41826 Neuron", "Neuron", "prespecified"),
    ("gse66351_cortex_replication", "Neuron", "GSE66351 Neuron", "Neuron", "prespecified"),
    ("gse98203_neun_replication", "primary", "GSE98203 NeuN+", "Neuron", "prespecified"),
    ("gse279509_cortex_replication", "Sox10Pos", "GSE279509 SOX10+", "Glia", "prespecified"),
    ("gse41826_cortex_replication", "Glia", "GSE41826 Glia", "Glia", "prespecified"),
    ("gse66351_cortex_replication", "Glia", "GSE66351 Glia", "Glia", "prespecified"),
    ("gse222595_adipocyte_replication", "SubQ_450K", "GSE222595 SubQ 450K", "Adipocyte", "prespecified"),
    ("gse222595_adipocyte_replication", "SubQ_EPIC", "GSE222595 SubQ EPIC", "Adipocyte", "prespecified"),
    ("gse222595_adipocyte_replication", "Visc_450K", "GSE222595 Visc 450K", "Adipocyte", "prespecified"),
    ("gse222595_adipocyte_replication", "Visc_EPIC", "GSE222595 Visc EPIC", "Adipocyte", "prespecified"),
    ("gse52112_msc_replication", "primary", "GSE52112 MSC", "MSC", "prespecified"),
]

# Panel d1: Exact locked MESA band-level KL decomposition (65-74 vs 45-54, 360,284 CpGs, R0)
# Sources: results/itoa_framework_final/mathematical_representation/reports/NUMERICAL_VALIDATION.csv,
# MATHEMATICAL_RESULTS.md §C, and logs/s02.log lines 90-105.
MESA_KL_BAND = pd.DataFrame([
    {"region": "Hannum\n(58)", "dEKL_1e3": 9.394932, "dKLmu_1e3": 6.639932, "dI_1e3": 2.755000, "sys_share_pct": 70.7, "share_resolved": True},
    {"region": "Polycomb\n(39.8k)", "dEKL_1e3": 4.757309, "dKLmu_1e3": 0.238309, "dI_1e3": 4.519000, "sys_share_pct": 5.0, "share_resolved": True},
    {"region": "Lineage\n(8,577)", "dEKL_1e3": 1.906000, "dKLmu_1e3": 0.283000, "dI_1e3": 1.623000, "sys_share_pct": 14.9, "share_resolved": False},
    {"region": "All CpGs\n(360.3k)", "dEKL_1e3": 1.777388, "dKLmu_1e3": 0.137446, "dI_1e3": 1.639942, "sys_share_pct": 7.7, "share_resolved": True},
])

# Panel d2: Exact locked MESA matched-control excess KL(Pbar||Q) and I(M;S) (65-74 vs 45-54, R0, 360,284 CpGs)
# Sources: results/itoa_framework_final/logs/s02.log lines 46-61 (exact I_exact + 95% donor & block CIs)
# and figure_label_revision/validation/pdftext/SupplementaryFigure7_information_architecture.txt
MESA_KL_EXCESS = pd.DataFrame([
    {"category": "CLK_Hannum2013", "label": "Hannum", "dKLmu_exc_1e4": 63.2, "dI_exc_1e4": -6.91, "dI_lo_1e4": -11.93, "dI_hi_1e4": -1.08, "dI_gen": False},
    {"category": "CLK_Horvath2013", "label": "Horvath", "dKLmu_exc_1e4": 4.2, "dI_exc_1e4": -0.98, "dI_lo_1e4": -2.81, "dI_hi_1e4": 0.99, "dI_gen": False},
    {"category": "CLK_PhenoAge2018", "label": "PhenoAge", "dKLmu_exc_1e4": 2.9, "dI_exc_1e4": 0.51, "dI_lo_1e4": -1.59, "dI_hi_1e4": 2.57, "dI_gen": False},
    {"category": "PC_ReprPC_own", "label": "Polycomb", "dKLmu_exc_1e4": -0.0, "dI_exc_1e4": 17.94, "dI_lo_1e4": 14.30, "dI_hi_1e4": 21.50, "dI_gen": True},
    {"category": "BIV_ESC", "label": "Biv. (ESC)", "dKLmu_exc_1e4": 0.6, "dI_exc_1e4": 9.58, "dI_lo_1e4": 7.59, "dI_hi_1e4": 11.45, "dI_gen": True},
    {"category": "REG_TssA_own", "label": "Active TSS", "dKLmu_exc_1e4": -0.3, "dI_exc_1e4": -3.45, "dI_lo_1e4": -4.46, "dI_hi_1e4": -2.28, "dI_gen": True},
    {"category": "ID_locked", "label": "Lineage", "dKLmu_exc_1e4": 0.5, "dI_exc_1e4": -27.73, "dI_lo_1e4": -39.26, "dI_hi_1e4": -15.98, "dI_gen": True},
])

# Panel e: Exact locked paired MESA Monocyte vs CD4+ T-cell regional contrasts (n = 211 paired donors, R_pair = 39)
# Sources: results/itoa_framework_final/final_robustness/FINAL_ROBUSTNESS_REPORT.md §7 and
# figure_label_revision/validation/pdftext/SupplementaryFigure14_final_robustness.txt
# Exact 95% CIs are populated strictly where reported in FINAL_ROBUSTNESS_REPORT.md (never fabricated).
MESA_CD4_PAIRED = pd.DataFrame([
    {"category": "PC_ReprPC_own", "label": "Polycomb (E029)", "metric": "delta_s2",
     "mono_paired_1e5": 61.0, "cd4_paired_1e5": -3.6, "cd4_ci_lo": np.nan, "cd4_ci_hi": np.nan,
     "diff_cd4_minus_mono_1e5": -64.9, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "resolved_gen"},
    {"category": "PC_H3K27me3_own", "label": "H3K27me3", "metric": "delta_s2",
     "mono_paired_1e5": 48.0, "cd4_paired_1e5": -0.7, "cd4_ci_lo": np.nan, "cd4_ci_hi": np.nan,
     "diff_cd4_minus_mono_1e5": -48.7, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "resolved_gen"},
    {"category": "PC_PRC2_ESC_bound", "label": "ESC PRC2", "metric": "delta_s2",
     "mono_paired_1e5": 43.0, "cd4_paired_1e5": 2.9, "cd4_ci_lo": np.nan, "cd4_ci_hi": np.nan,
     "diff_cd4_minus_mono_1e5": -39.8, "diff_ci_lo": -56.9, "diff_ci_hi": -23.5, "diff_status": "resolved_gen"},
    {"category": "BIV_ESC", "label": "Bivalent (ESC)", "metric": "delta_s2",
     "mono_paired_1e5": 34.0, "cd4_paired_1e5": 3.4, "cd4_ci_lo": np.nan, "cd4_ci_hi": np.nan,
     "diff_cd4_minus_mono_1e5": -30.4, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "resolved_gen"},
    {"category": "BIV_own", "label": "Bivalent (own)", "metric": "delta_s2",
     "mono_paired_1e5": 10.0, "cd4_paired_1e5": 2.4, "cd4_ci_lo": np.nan, "cd4_ci_hi": np.nan,
     "diff_cd4_minus_mono_1e5": -7.7, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "donor_only"},
    {"category": "REG_TssA_own", "label": "Active TSS", "metric": "delta_s2",
     "mono_paired_1e5": -9.5, "cd4_paired_1e5": -4.0, "cd4_ci_lo": -5.8, "cd4_ci_hi": -2.2,
     "diff_cd4_minus_mono_1e5": 5.5, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "unresolved"},
    {"category": "CLK_Hannum2013", "label": "Hannum (ΔBc)", "metric": "delta_Bc",
     "mono_paired_1e5": 188.0, "cd4_paired_1e5": 62.6, "cd4_ci_lo": 45.3, "cd4_ci_hi": 77.8,
     "diff_cd4_minus_mono_1e5": -126.0, "diff_ci_lo": -174.0, "diff_ci_hi": -72.0, "diff_status": "resolved_gen"},
    {"category": "CLK_Horvath2013", "label": "Horvath (ΔBc)", "metric": "delta_Bc",
     "mono_paired_1e5": 13.0, "cd4_paired_1e5": 6.5, "cd4_ci_lo": 1.0, "cd4_ci_hi": 11.3,
     "diff_cd4_minus_mono_1e5": -6.5, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "unresolved"},
    {"category": "CLK_PhenoAge2018", "label": "PhenoAge (ΔBc)", "metric": "delta_Bc",
     "mono_paired_1e5": 8.2, "cd4_paired_1e5": 2.4, "cd4_ci_lo": np.nan, "cd4_ci_hi": np.nan,
     "diff_cd4_minus_mono_1e5": -5.8, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan, "diff_status": "unresolved"},
])


def map_mesa_family(fam: str, cat: str) -> str:
    if fam == "clock":
        return "clock"
    if fam == "polycomb":
        return "polycomb"
    if fam == "bivalent":
        return "bivalent"
    if fam == "lineage_identity":
        return "identity"
    if cat == "Active_TSS":
        return "active"
    if cat == "Enhancer_H3K4me1":
        return "enhancer"
    if cat in ("Transcribed", "CTCF"):
        return "other"
    return "hetero"


def build_heatmap_matrices(cc: pd.DataFrame, metric: str):
    sub = cc[cc["metric"] == metric].copy()
    sub = sub.set_index(["study_id", "population_dir", "category"])
    n_r, n_c = len(HEATMAP_POPS), len(HEATMAP_CATS)
    vals = np.full((n_r, n_c), np.nan, dtype=np.float64)
    sigs = np.zeros((n_r, n_c), dtype=bool)
    for i, (sid, pdir, _, _, _) in enumerate(HEATMAP_POPS):
        for j, (cat, _) in enumerate(HEATMAP_CATS):
            key = (sid, pdir, cat)
            if key in sub.index:
                r = sub.loc[key]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                vals[i, j] = float(r["excess_estimate"]) * 1e5
                lo, hi = float(r["ci_low"]), float(r["ci_high"])
                sigs[i, j] = (lo > 0.0) or (hi < 0.0)
    return vals, sigs


def main() -> None:
    m16 = pd.read_csv(
        fs.RESULTS / "results" / "functional_regions" / "mesa_16_categories_matched_contrasts.csv"
    )
    cc = pd.read_csv(
        fs.RESULTS / "results" / "functional_regions" / "replication_category_contrasts_all_cohorts.csv"
    )
    ind = pd.read_csv(fs.get_export("clinical_clock_vs_itoa_individuals.csv"))
    pairs = pd.read_csv(fs.get_export("clinical_similar_clock_matched_pairs.csv"))

    prov = fs.ProvenanceRecorder("Figure_5")

    prov.save_source_data(m16, "b", "mesa_16_categories_matched_contrasts")
    bc_mat, bc_sig = build_heatmap_matrices(cc, "delta_Bc")
    s2_mat, s2_sig = build_heatmap_matrices(cc, "delta_s2")
    hm_rows = []
    for i, (sid, pdir, plbl, lin, st) in enumerate(HEATMAP_POPS):
        for j, (cat, clbl) in enumerate(HEATMAP_CATS):
            hm_rows.append({
                "study_id": sid, "population_dir": pdir, "population_label": plbl,
                "lineage": lin, "standing": st, "category": cat, "category_label": clbl,
                "excess_delta_Bc_1e5": bc_mat[i, j], "delta_Bc_ci_excl_0": bool(bc_sig[i, j]),
                "excess_delta_s2_1e5": s2_mat[i, j], "delta_s2_ci_excl_0": bool(s2_sig[i, j]),
            })
    prov.save_source_data(pd.DataFrame(hm_rows), "c", "cross_cell_type_functional_heatmaps_27pop")
    prov.save_source_data(MESA_KL_BAND, "d", "mesa_regional_kl_band_decomposition")
    prov.save_source_data(MESA_KL_EXCESS, "d", "mesa_regional_kl_matched_excess")
    prov.save_source_data(MESA_CD4_PAIRED, "e", "mesa_paired_cd4_minus_monocyte_211")
    prov.save_source_data(ind, "f", "clinical_phenoage_vs_itoa_individuals")
    prov.save_source_data(pairs, "f", "prespecified_matched_clock_pairs")

    # Numerical verification checks
    hann = m16[m16["category"] == "Hannum_clock"].iloc[0]
    # Parse MESA paired CD4 - Monocyte contrasts directly from FINAL_ROBUSTNESS_REPORT.md §7 (eliminates literal tautologies)
    fr_full = (fs.REPO / "results" / "itoa_framework_final" / "final_robustness" / "FINAL_ROBUSTNESS_REPORT.md").read_text()
    fr_sec7 = fr_full[fr_full.find("## 7."):] if "## 7." in fr_full else fr_full
    def _parse_cd4_diff(pat: str) -> float:
        m = re.search(pat, fr_sec7)
        if not m:
            raise ValueError(f"Pattern not found in FINAL_ROBUSTNESS_REPORT.md §7: {pat}")
        return float(m.group(1).replace("−", "-"))

    prov.check("b", "MESA_Hannum_excess_Bc_1e5", hann["delta_Bc_R0_1e5"], 185.72, 0.1)
    prov.check("b", "MESA_ReprPC_excess_s2_1e5", m16[m16["category"] == "ReprPC_E029"].iloc[0]["delta_s2_R0_1e5"], 47.60, 0.1)
    prov.check("c", "n_displayed_populations", len(HEATMAP_POPS), 27, 0)
    prov.check("c", "n_prespecified_in_heatmap", sum(1 for x in HEATMAP_POPS if x[4] == "prespecified"), 26, 0)
    prov.check("d", "Hannum_sys_share_KL_pct", MESA_KL_BAND.iloc[0]["sys_share_pct"], 70.7, 0.05)
    prov.check("d", "Polycomb_sys_share_KL_pct", MESA_KL_BAND.iloc[1]["sys_share_pct"], 5.0, 0.05)
    cd4_map = MESA_CD4_PAIRED.set_index("category")["diff_cd4_minus_mono_1e5"]
    prov.check("e", "CD4_minus_Mono_ESC_PRC2", float(cd4_map["PC_PRC2_ESC_bound"]), _parse_cd4_diff(r"ESC PRC2 \(([−\-]\d+\.\d+)"), 0.1)
    prov.check("e", "CD4_minus_Mono_H3K27me3", float(cd4_map["PC_H3K27me3_own"]), _parse_cd4_diff(r"H3K27me3 \(([−\-]\d+\.\d+)"), 0.1)
    prov.check("e", "CD4_minus_Mono_ReprPC", float(cd4_map["PC_ReprPC_own"]), _parse_cd4_diff(r"Polycomb-repressed \(([−\-]\d+\.\d+)"), 0.1)
    prov.check("e", "CD4_minus_Mono_Biv_ESC", float(cd4_map["BIV_ESC"]), _parse_cd4_diff(r"ESC bivalent \(([−\-]\d+\.\d+)"), 0.1)
    prov.check("e", "CD4_minus_Mono_Hannum_Bc", float(cd4_map["CLK_Hannum2013"]), _parse_cd4_diff(r"Hannum difference ([−\-]\d+(?:\.\d+)?)"), 0.5)
    prov.check("f", "n_individuals_5_cohorts", len(ind), 548, 0)
    prov.check("f", "pair_90th_D_ratio", float(pairs.iloc[2]["D_ratio"]), 1.4947, 0.005)

    # ------------------------------------------------------------------ Layout (180 x 232 mm)
    fig = fs.figure_mm(180.0, 232.0)

    # ------------------------------------------------------------------ Panel a: Categories & matched controls
    fs.panel_label(fig, "a", 2.0, 2.0, "Functional categories & matched controls")
    ax_a = fs.axes_mm(fig, 3.5, 9.5, 62.5, 55.0)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")

    ax_a.text(1, 97, "Eight genomic functional classes", fontsize=6.4, fontweight="bold", color=fs.COLORS["ink"], va="top")
    cat_items = [
        ("clock", "Epigenetic clocks (3)"),
        ("polycomb", "Polycomb / H3K27me3"),
        ("bivalent", "Bivalent chromatin"),
        ("identity", "Lineage markers"),
        ("active", "Active promoters"),
        ("enhancer", "Enhancers (H3K4me1)"),
        ("other", "Transcribed & CTCF"),
        ("hetero", "Heterochrom. / quies."),
    ]
    for idx, (fkey, flbl) in enumerate(cat_items):
        col, mk, _ = fs.FUNC_FAMILY[fkey]
        cx = 3 if idx < 4 else 52
        cy = 83 - (idx % 4) * 11.5
        ax_a.plot(cx, cy, marker=mk, ms=4.5, mfc=col, mec=col, zorder=3)
        ax_a.text(cx + 4.5, cy, flbl, fontsize=6.0, color=fs.COLORS["ink"], va="center", ha="left")

    ax_a.axhline(41, xmin=0.01, xmax=0.99, color=fs.COLORS["grid"], lw=0.8)

    # Revised wording: balances measured baseline characteristics (NOT "removes all confounding")
    ax_a.text(1, 37.5, "Matching balances measured baseline features", fontsize=6.1, fontweight="bold", color=fs.COLORS["ink"], va="top")
    bx0, bx1, by0, by1 = 6, 46, 5, 29
    ax_a.add_patch(mpatches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor="#FAFAFA",
                                      edgecolor=fs.COLORS["faint"], lw=0.65))
    rng = np.random.default_rng(7)
    ax_a.scatter(rng.uniform(bx0 + 3, bx1 - 3, 22), rng.uniform(by0 + 3, by1 - 3, 22), s=6, color="#D8D8D8", zorder=2)
    for (tx, ty), (cx, cy) in zip([(14, 12), (26, 22), (38, 15)], [(16.5, 13.5), (28.5, 20.5), (35.5, 16.5)]):
        ax_a.plot([tx, cx], [ty, cy], color=fs.COLORS["total"], lw=0.75, zorder=3)
        ax_a.plot(tx, ty, "o", ms=4.0, mfc=fs.COLORS["disp"], mec=fs.COLORS["disp"], zorder=4)
        ax_a.plot(cx, cy, "v", ms=3.8, mfc=fs.COLORS["ctrl"], mec=fs.COLORS["total"], mew=0.55, zorder=4)
    ax_a.text(26, 1.5, r"$(q, \log\,\mathrm{SD}_{\mathrm{ref}}, \mathrm{CGI})$", fontsize=6.0,
              color=fs.COLORS["muted"], ha="center", va="bottom")

    ax_a.text(50, 29.5, "Target CpG (circle)\nmatched to\ncontrol CpG (triangle)", fontsize=6.0,
              color=fs.COLORS["ink"], va="top", ha="left", linespacing=1.2)
    ax_a.text(50, 5.5, r"$\mathrm{Excess} = \mathrm{Cat.} - \mathrm{Ctrl}$" + "\n|SMD| ≤ 0.02 (MESA)",
              fontsize=6.0, color=fs.COLORS["sys"], fontweight="bold", va="center", ha="left", linespacing=1.25)

    # ------------------------------------------------------------------ Panel b: MESA 16-category scatter
    fs.panel_label(fig, "b", 69.5, 2.0, "Functional-region excess aging in MESA monocytes (65–74 vs 45–54)")

    ax_bl = fs.axes_mm(fig, 82.0, 10.5, 70.0, 49.5)
    ax_br = fs.axes_mm(fig, 155.5, 10.5, 21.5, 49.5)

    for ax in (ax_bl, ax_br):
        fs.finish_axis(ax, grid_x=True, grid_y=True)
        ax.set_ylim(-118, 65)
        ax.axhline(0.0, color=fs.COLORS["faint"], lw=0.7, ls="--", zorder=0)

    ax_bl.set_xlim(-9.5, 16.5)
    ax_bl.axvline(0.0, color=fs.COLORS["faint"], lw=0.7, ls="--", zorder=0)
    ax_bl.set_xticks([-5, 0, 5, 10, 15])
    ax_bl.set_yticks([-100, -50, 0, 50])
    ax_bl.set_ylabel(r"Excess dispersion, $\Delta s^2$ ($10^{-5}\,\beta^2$)", fontsize=6.8)

    ax_br.set_xlim(155, 222)
    ax_br.set_xticks([165, 190, 215])
    ax_br.spines["left"].set_visible(False)
    ax_br.tick_params(axis="y", left=False, labelleft=False)
    fs.break_marks(ax_bl, ax_br)

    fs.text_mm(fig, 129.0, 64.5, r"Excess systematic departure, $\Delta B_c$ ($10^{-5}\,\beta^2$; 95% donor CI)",
               fontsize=6.6, ha="center", va="top")

    for _, r in m16.iterrows():
        cat = str(r["category"])
        fkey = map_mesa_family(str(r["family"]), cat)
        col, mk, _ = fs.FUNC_FAMILY[fkey]
        x, xlo, xhi = float(r["delta_Bc_R0_1e5"]), float(r["delta_Bc_R0_lo"]), float(r["delta_Bc_R0_hi"])
        y, ylo, yhi = float(r["delta_s2_R0_1e5"]), float(r["delta_s2_R0_lo"]), float(r["delta_s2_R0_hi"])
        ax = ax_br if x > 50 else ax_bl
        ax.hlines(y, xlo, xhi, color=col, lw=0.9, alpha=0.8, zorder=2)
        ax.vlines(x, ylo, yhi, color=col, lw=0.9, alpha=0.8, zorder=2)
        ax.plot(x, y, marker=mk, ms=4.5, mfc=col, mec=fs.COLORS["ink"], mew=0.45, zorder=4)

    bl_labels = [
        ("ReprPC_E029", "Polycomb (E029)", (6.2, 54)),
        ("H3K27me3_monocyte", "H3K27me3", (6.5, 39)),
        ("ESC_PRC2", "ESC PRC2", (-5.5, 37)),
        ("Bivalent_ESC", "Bivalent (ESC)", (6.6, 25)),
        ("Bivalent_monocyte", "Biv. (mono)", (-5.2, 16)),
        ("Horvath_clock", "Horvath", (12.2, -25)),
        ("PhenoAge_clock", "PhenoAge", (11.5, 13)),
        ("Enhancer_H3K4me1", "Enhancer", (5.5, -24)),
        ("Active_TSS", "Active TSS", (-6.2, -13)),
        ("Transcribed", "Transcr.", (-5.8, -32)),
        ("Identity_locked_Loyfer", "Lineage\n(8,577)", (7.5, -80)),
        ("Identity_published_Loyfer", "Lineage (42)", (-5.5, -96)),
    ]
    m16_idx = m16.set_index("category")
    for cat, lbl, (tx, ty) in bl_labels:
        r = m16_idx.loc[cat]
        fkey = map_mesa_family(str(r["family"]), cat)
        col, _, _ = fs.FUNC_FAMILY[fkey]
        ax_bl.annotate(
            lbl, xy=(float(r["delta_Bc_R0_1e5"]), float(r["delta_s2_R0_1e5"])), xytext=(tx, ty),
            fontsize=6.0, color=col, ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.82),
            arrowprops=dict(arrowstyle="-", color=fs.COLORS["muted"], lw=0.5, shrinkA=1, shrinkB=2.5), zorder=5,
        )
    ax_br.annotate(
        "Hannum\nclock\n(+186, −30)", xy=(185.72, -30.0), xytext=(190, 22),
        fontsize=6.0, fontweight="bold", color=fs.FUNC_FAMILY["clock"][0], ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color=fs.COLORS["muted"], lw=0.55, shrinkA=1, shrinkB=3), zorder=5,
    )

    # ------------------------------------------------------------------ Panel c: ALL 27 populations (MESA + ALL 26 prespecified)
    fs.panel_label(fig, "c", 2.0, 69.5, "Cross-population functional architecture (MESA + all 26 prespecified)")
    fs.text_mm(fig, 120.0, 70.0, "Dot: 95% JBC CI excludes 0  |  Hatched: N/A",
               fontsize=6.0, color=fs.COLORS["muted"], ha="left")

    ax_c1 = fs.axes_mm(fig, 33.5, 77.5, 62.5, 63.0)
    ax_c2 = fs.axes_mm(fig, 101.0, 77.5, 62.5, 63.0)
    ax_cb = fs.axes_mm(fig, 166.5, 81.5, 2.8, 54.0)

    norm = TwoSlopeNorm(vmin=-30.0, vcenter=0.0, vmax=30.0)
    cmap = fs.CMAP_DIV.copy()
    cmap.set_bad(color="#EFEFEF")

    cat_labels = [lbl for _, lbl in HEATMAP_CATS]
    pop_labels = [plbl for _, _, plbl, _, _ in HEATMAP_POPS]

    for ax, mat, sig, title in [
        (ax_c1, bc_mat, bc_sig, r"Excess systematic change, $\Delta B_c$ ($10^{-5}\,\beta^2$)"),
        (ax_c2, s2_mat, s2_sig, r"Excess dispersion change, $\Delta s^2$ ($10^{-5}\,\beta^2$)"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=6.4, pad=2.2, color=fs.COLORS["ink"])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isnan(mat[i, j]):
                    ax.add_patch(mpatches.Rectangle(
                        (j - 0.5, i - 0.5), 1.0, 1.0,
                        facecolor="#EFEFEF", edgecolor="#CCCCCC", hatch="////", lw=0.22, zorder=2,
                    ))
                elif sig[i, j]:
                    dot_col = "white" if abs(mat[i, j]) > 18 else fs.COLORS["ink"]
                    ax.plot(j, i, "o", ms=1.65, color=dot_col, zorder=3)
        # Distinct dark divider separating MESA discovery (row 0) from 26 prespecified replication rows
        ax.axhline(0.5, color=fs.COLORS["ink"], lw=0.95, zorder=5)
        prev_lin = HEATMAP_POPS[1][3]
        for i in range(2, len(HEATMAP_POPS)):
            lin = HEATMAP_POPS[i][3]
            if lin != prev_lin:
                ax.axhline(i - 0.5, color="white", lw=1.0, zorder=4)
                prev_lin = lin
        ax.set_xticks(np.arange(len(cat_labels)))
        ax.set_xticklabels(cat_labels, fontsize=6.0, rotation=90, ha="center")
        ax.tick_params(axis="x", length=2, pad=1.2)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_color("#CCCCCC")
            ax.spines[sp].set_linewidth(0.5)

    ax_c1.set_yticks(np.arange(len(pop_labels)))
    ax_c1.set_yticklabels(pop_labels, fontsize=6.0)
    ax_c1.tick_params(axis="y", length=2, pad=1.2)
    ax_c2.set_yticks([])

    cb = fig.colorbar(im, cax=ax_cb, extend="both")
    cb.set_ticks([-30, -15, 0, 15, 30])
    cb.ax.tick_params(labelsize=6.0, length=2, pad=1.5)
    cb.set_label(r"Excess ($10^{-5}\,\beta^2$)", fontsize=6.2, labelpad=2)

    # ------------------------------------------------------------------ Panel d (RESTORED): MESA regional KL decomposition
    fs.panel_label(fig, "d", 2.0, 158.0, "Regional KL decomposition (MESA)")

    # d1 (top-left of d): exact band-level KL decomposition (Hannum 70.7%, Polycomb 5.0%, Lineage 15%, All 7.7%)
    ax_d1 = fs.axes_mm(fig, 21.0, 166.5, 39.0, 19.5)
    fs.finish_axis(ax_d1, grid_x=True)
    y_d1 = np.arange(len(MESA_KL_BAND))
    d_sys = MESA_KL_BAND["dKLmu_1e3"].to_numpy()
    d_mi = MESA_KL_BAND["dI_1e3"].to_numpy()
    ax_d1.barh(y_d1, d_sys, color=fs.COLORS["sys"], height=0.62, edgecolor="white", lw=0.4, label=r"$\Delta\mathrm{KL}(\bar{P}\|Q)$")
    ax_d1.barh(y_d1, d_mi, left=d_sys, color=fs.COLORS["mi"], height=0.62, edgecolor="white", lw=0.4, label=r"$\Delta I(M;S)$")
    for i, r in MESA_KL_BAND.iterrows():
        tot = r["dEKL_1e3"]
        tag = f"{r['sys_share_pct']:.1f}% sys." if r["share_resolved"] else "~15% (CI incl. 0)"
        ax_d1.text(tot + 0.25, i, tag, fontsize=6.0, fontweight="bold" if i in (0, 1) else "normal",
                   color=fs.COLORS["sys"] if i == 0 else (fs.COLORS["disp"] if i == 1 else fs.COLORS["muted"]),
                   va="center", ha="left")
    ax_d1.set_yticks(y_d1)
    ax_d1.set_yticklabels(["Hannum (58)", "Polycomb", "Lineage", "All CpGs"], fontsize=6.0)
    ax_d1.invert_yaxis()
    ax_d1.set_xlim(0, 16.5)
    ax_d1.set_xticks([0, 5, 10, 15])
    ax_d1.set_xlabel(r"Band $\Delta\mathbb{E}[\mathrm{KL}]$ ($10^{-3}$ bits/CpG)", fontsize=6.2, labelpad=1.2)
    ax_d1.legend(loc="lower right", fontsize=6.0, handlelength=0.9, handletextpad=0.25, borderaxespad=0.15)

    # d2 (bottom-left of d): matched-control excess ΔKL(Pbar||Q) & ΔI(M;S) across all 7 named classes
    ax_d2 = fs.axes_mm(fig, 21.0, 194.5, 39.0, 29.0)
    fs.finish_axis(ax_d2, grid_x=True)
    fs.zero_line(ax_d2, axis="x", color=fs.COLORS["total"], lw=0.65, ls="--")
    y_d2 = np.arange(len(MESA_KL_EXCESS))
    for i, r in MESA_KL_EXCESS.iterrows():
        # Excess I(M;S) with exact s02.log 95% donor CI
        fs.point_ci(ax_d2, r["dI_exc_1e4"], i + 0.14, r["dI_lo_1e4"], r["dI_hi_1e4"],
                    fs.COLORS["mi"], marker="o", horizontal=True, ms=3.3, filled=bool(r["dI_gen"]), lw=0.95)
        # Excess systematic KL(Pbar||Q)
        kv = r["dKLmu_exc_1e4"]
        if kv <= 24.0:
            ax_d2.plot(kv, i - 0.14, marker="^", ms=3.5, mfc=fs.COLORS["sys"], mec=fs.COLORS["sys"], zorder=4)
        else:
            ax_d2.annotate(f"+{kv:.1f}", xy=(24.5, i - 0.14), xytext=(15.0, i - 0.14),
                           fontsize=6.0, fontweight="bold", color=fs.COLORS["sys"], va="center", ha="right",
                           arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["sys"], lw=0.75, mutation_scale=5.5))
    ax_d2.set_yticks(y_d2)
    ax_d2.set_yticklabels(MESA_KL_EXCESS["label"].tolist(), fontsize=6.0)
    ax_d2.invert_yaxis()
    ax_d2.set_xlim(-42, 26)
    ax_d2.set_xticks([-40, -20, 0, 20])
    ax_d2.set_xlabel(r"Matched excess ($10^{-4}$ bits/CpG)", fontsize=6.2, labelpad=1.2)
    d2_leg = [
        Line2D([], [], ls="none", marker="^", ms=3.5, mfc=fs.COLORS["sys"], mec=fs.COLORS["sys"], label=r"$\Delta\mathrm{KL}(\bar{P}\|Q)$"),
        Line2D([], [], ls="none", marker="o", ms=3.3, mfc=fs.COLORS["mi"], mec=fs.COLORS["mi"], label=r"$\Delta I(M;S)$"),
    ]
    ax_d2.legend(handles=d2_leg, loc="lower left", fontsize=6.0, handletextpad=0.2, borderaxespad=0.15)

    # ------------------------------------------------------------------ Panel e (RESTORED): Paired MESA CD4+ vs Monocyte (n=211)
    fs.panel_label(fig, "e", 63.5, 158.0, "Paired MESA CD4+ vs Mono (n=211)")

    ax_e = fs.axes_mm(fig, 83.0, 166.5, 40.5, 57.0)
    fs.finish_axis(ax_e, grid_x=True)
    fs.zero_line(ax_e, axis="x", color=fs.COLORS["total"], lw=0.7, ls="--")

    # Rows 0..5 = excess delta_s2; divider; rows 6..8 = excess delta_Bc (Hannum shown clipped/labeled cleanly)
    ys_e = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.7, 7.7, 8.7])
    ax_e.axhline(5.75, color=fs.COLORS["faint"], lw=0.65, ls=":")
    ax_e.text(-72, 5.58, r"Dispersion ($\Delta s^2$)", fontsize=6.0, color=fs.COLORS["muted"], va="bottom", ha="left")
    ax_e.text(-72, 5.86, r"Systematic ($\Delta B_c$)", fontsize=6.0, color=fs.COLORS["muted"], va="top", ha="left")

    XLO_E, XHI_E = -74.0, 72.0
    for i, r in MESA_CD4_PAIRED.iterrows():
        y = ys_e[i]
        mv, cv, dv = r["mono_paired_1e5"], r["cd4_paired_1e5"], r["diff_cd4_minus_mono_1e5"]
        # Direct paired CD4 - Mono difference bar (muted rose/slate) + exact verified CI where published
        is_gen = r["diff_status"] == "resolved_gen"
        if XLO_E <= dv <= XHI_E:
            ax_e.barh(y, dv, height=0.56, color="#EBD6E7" if is_gen else "#EDEDED",
                      edgecolor=fs.COLORS["reprog"] if is_gen else fs.COLORS["faint"], lw=0.55, zorder=1)
        else:
            # Hannum diff = -126 [-174, -72] (off-scale left)
            ax_e.barh(y, XLO_E + 2.0, height=0.56, color="#EBD6E7", edgecolor=fs.COLORS["reprog"], lw=0.55, zorder=1)
            ax_e.annotate("", xy=(XLO_E + 0.5, y), xytext=(XLO_E + 11.0, y),
                          arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["reprog"], lw=0.8, mutation_scale=5.5), zorder=5)
            ax_e.text(-60.0, y, "−126 [−174,−72]", fontsize=6.0, fontweight="bold", color=fs.COLORS["reprog"],
                      va="center", ha="left", bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85), zorder=6)

        if pd.notna(r["diff_ci_lo"]) and XLO_E <= dv <= XHI_E:
            ax_e.hlines(y, r["diff_ci_lo"], r["diff_ci_hi"], color=fs.COLORS["reprog"], lw=1.25, zorder=4)

        # Overlay paired Monocyte (orange circle) and paired CD4+ (blue square) excess points
        if XLO_E <= mv <= XHI_E:
            ax_e.plot(mv, y, "o", ms=3.5, mfc=fs.COLORS["disp"], mec=fs.COLORS["disp"], zorder=4)
        else:
            ax_e.text(70.5, y - 0.48, "Mono +188→", fontsize=6.0, color=fs.COLORS["disp"], ha="right", va="center", zorder=5)
        if XLO_E <= cv <= XHI_E:
            ax_e.plot(cv, y, "s", ms=3.3, mfc=fs.COLORS["sys"], mec=fs.COLORS["sys"], zorder=4)
            if pd.notna(r["cd4_ci_lo"]):
                ax_e.hlines(y, r["cd4_ci_lo"], r["cd4_ci_hi"], color=fs.COLORS["sys"], lw=0.9, zorder=3)

        # Annotate exact verified paired CD4 - Mono difference on key Polycomb/bivalent rows
        if i in (0, 1, 2, 3):
            star = "*" if is_gen else ""
            ax_e.text(dv + 2.0 if i == 0 else dv - 2.0, y - 0.34 if i == 0 else y,
                      f"{dv:.1f}{star}", fontsize=6.0, fontweight="bold", color=fs.COLORS["reprog"],
                      va="center", ha="left" if i == 0 else "right",
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.8), zorder=6)

    ax_e.set_yticks(ys_e)
    ax_e.set_yticklabels(MESA_CD4_PAIRED["label"].tolist(), fontsize=6.0)
    ax_e.invert_yaxis()
    ax_e.set_xlim(XLO_E, XHI_E)
    ax_e.set_xticks([-60, -30, 0, 30, 60])
    ax_e.set_xlabel(r"Excess / CD4−Mono ($10^{-5}\,\beta^2$)", fontsize=6.2, labelpad=1.2)
    e_leg = [
        Line2D([], [], ls="none", marker="o", ms=3.5, mfc=fs.COLORS["disp"], mec=fs.COLORS["disp"], label="Mono"),
        Line2D([], [], ls="none", marker="s", ms=3.3, mfc=fs.COLORS["sys"], mec=fs.COLORS["sys"], label="CD4+"),
        mpatches.Patch(facecolor="#EBD6E7", edgecolor=fs.COLORS["reprog"], label="CD4−Mono*"),
    ]
    ax_e.legend(handles=e_leg, loc="lower right", fontsize=6.0, handletextpad=0.2, handlelength=0.9, borderaxespad=0.15)

    # ------------------------------------------------------------------ Panel f (COMBINED): PhenoAge vs D_i + Matched pairs
    fs.panel_label(fig, "f", 127.0, 158.0, "PhenoAge vs D (bulk whole blood)")
    ax_f = fs.axes_mm(fig, 138.0, 166.5, 40.0, 57.0)
    fs.finish_axis(ax_f, grid_x=True, grid_y=True)

    other = ind[ind["cohort"] != "GSE217633"]
    g217 = ind[ind["cohort"] == "GSE217633"]
    ax_f.scatter(other["clock_PhenoAge"], other["itoa_D__All"] * 1e4,
                 s=6.5, color="#CCCCCC", alpha=0.52, edgecolors="none", zorder=1,
                 label="4 blood cohorts (365)")
    ax_f.scatter(g217["clock_PhenoAge"], g217["itoa_D__All"] * 1e4,
                 s=9.0, color=fs.COLORS["sys"], alpha=0.52, edgecolors="none", zorder=2,
                 label="GSE217633 (183)")

    # Overlay ALL 3 prespecified matched-PhenoAge divergent-D pairs (50th, 75th, 90th pct) directly
    pair_tags = [("50th", "1.13×", (-3, 8), "right"), ("75th", "1.29×", (-4, 5), "right"), ("90th", "1.49×", (3, 10), "left")]
    for idx, (_, pr) in enumerate(pairs.iterrows()):
        ptag, rtxt, (dx, dy), ha = pair_tags[idx]
        x1, x2 = float(pr["PhenoAge_low_D"]), float(pr["PhenoAge_high_D"])
        y1, y2 = float(pr["D_low_1e4"]), float(pr["D_high_1e4"])
        ax_f.plot([x1, x2], [y1, y2], color=fs.COLORS["disp"], lw=1.35, zorder=4)
        ax_f.scatter([x1], [y1], s=22, color=fs.COLORS["young"], edgecolor=fs.COLORS["ink"], lw=0.55, zorder=5)
        ax_f.scatter([x2], [y2], s=22, color=fs.COLORS["old"], edgecolor=fs.COLORS["ink"], lw=0.55, zorder=5)
        if idx == 2:
            ax_f.annotate(f"Matched PhenoAge\n90th-pct: {rtxt} D", xy=(x2, y2), xytext=(56, 98),
                          fontsize=6.0, fontweight="bold", color=fs.COLORS["disp"], ha="center", va="center",
                          arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["disp"], lw=0.65, mutation_scale=5.5), zorder=6)

    ax_f.set_xlim(-5, 92)
    ax_f.set_ylim(10, 128)
    ax_f.set_xticks([0, 25, 50, 75])
    ax_f.set_yticks([20, 50, 80, 110])
    ax_f.set_xlabel("PhenoAge predicted age (yr)", fontsize=6.4, labelpad=1.2)
    ax_f.set_ylabel(r"Methylome $D_i$ ($10^{-4}\,\beta^2$)", fontsize=6.4, labelpad=1.2)
    ax_f.legend(loc="upper left", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)
    ax_f.text(
        90, 13,
        "Bulk blood only\n36.1–70.5% residual D variance\n(6 cohorts); 44 pairs ≤0.5y",
        fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88),
    )

    panel_boxes = {
        "a": (0.0, 0.0, 68.0, 68.5),
        "b": (68.0, 0.0, 180.0, 68.5),
        "c": (0.0, 68.5, 180.0, 156.5),
        "d": (0.0, 156.5, 62.5, 232.0),
        "e": (62.5, 156.5, 126.0, 232.0),
        "f": (126.0, 156.5, 180.0, 232.0),
    }

    prov.panel("a", "Revised (balances measured baseline features)", "Conceptual / methodological diagram",
               "16 functional genomic categories and 1:1 matched-control framework",
               "results/functional_regions/mesa_16_categories_matched_contrasts.csv",
               "plotting_code/05_make_figure5.py", "Category definitions and 1:1 matching on measured baseline features",
               "16 categories", "CpG sites matched 1:1", "Normalized SMD", "|SMD| <= 0.020 in MESA",
               "Explicitly states matching balances measured baseline characteristics rather than removing all confounding.")
    prov.panel("b", "Retained", "Discovery (MESA CD14+)",
               "MESA monocytes (65-74 vs 45-54; 360,284 CpGs, R0)",
               "results/functional_regions/mesa_16_categories_matched_contrasts.csv",
               "plotting_code/05_make_figure5.py", "Matched-control excess delta_Bc vs excess delta_s^2",
               "n=1,200 donors (16 categories)", "Biological donors", "10^-5 beta^2", "95% donor bootstrap CI")
    prov.panel("c", "Revised (ALL 27 populations: MESA + all 26 prespecified)", "Discovery + Prespecified Replication",
               "27 purified human cell populations (MESA discovery + all 26 prespecified replication populations)",
               "results/functional_regions/replication_category_contrasts_all_cohorts.csv",
               "plotting_code/05_make_figure5.py", "Matched-control excess delta_Bc and delta_s^2 across 12 functional classes",
               "27 populations x 12 classes (zero prespecified omitted)", "Biological donors", "10^-5 beta^2",
               "Dots mark 95% JBC CI excluding 0",
               "Includes GSE252045 CD8_CM, GSE252045 CD8_Naive, and GSE52112 MSC previously omitted.")
    prov.panel("d", "Restored (regional information-theoretic KL decomposition)", "Discovery (MESA CD14+, 360,284 CpGs, R0)",
               "MESA monocytes (65-74 vs 45-54; 360,284 CpGs)",
               "results/itoa_framework_final/mathematical_representation/reports/NUMERICAL_VALIDATION.csv; logs/s02.log; SupplementaryFigure7_information_architecture.txt",
               "plotting_code/05_make_figure5.py",
               "Band-level delta KL(Pbar||Q) + delta I(M;S) (Hannum 70.7%, Polycomb 5.0%) and matched excess across 7 classes",
               "n=1,200 donors (197 ref, 200 young, 341 old)", "Biological donors", "bits/CpG", "95% donor bootstrap CI on excess delta I")
    prov.panel("e", "Restored (paired MESA Monocyte vs CD4+ T-cell contrasts)", "Within-MESA paired validation (n=211)",
               "MESA paired Monocyte and CD4+ T cells (GSE56046 / GSE56581; R_pair=39, 45-54 n=40, 65-74 n=54)",
               "results/itoa_framework_final/final_robustness/FINAL_ROBUSTNESS_REPORT.md §7; SupplementaryFigure14_final_robustness.txt",
               "plotting_code/05_make_figure5.py",
               "Paired excess delta_s2 and delta_Bc with direct paired CD4-minus-Monocyte contrasts",
               "n=211 paired donors", "Paired biological donors", "10^-5 beta^2",
               "95% paired donor bootstrap CI where published in FINAL_ROBUSTNESS_REPORT.md (cd4_minus_monocyte_paired.csv absent from checkout)",
               "ESC PRC2 -39.8 [-56.9, -23.5], H3K27me3 -48.7, Polycomb -64.9, ESC bivalent -30.4, Hannum Bc -126 [-174, -72].")
    prov.panel("f", "Combined (PhenoAge vs D_i + prespecified matched pairs; bulk blood)",
               "Hash-locked Clinical Validation (bulk whole blood)",
               "5 whole-blood cohorts (n=548; GSE217633 n=183 + 3 prespecified matched pairs from 44 eligible pairs)",
               "source_data/exports/clinical_clock_vs_itoa_individuals.csv; clinical_similar_clock_matched_pairs.csv",
               "plotting_code/05_make_figure5.py",
               "PhenoAge predicted age vs methylome-wide D_i with 50th/75th/90th pct matched-PhenoAge pairs",
               "n=548 whole-blood individuals", "Biological participants", "Years vs 10^-4 beta^2",
               "Prespecified quantile matching (|delta PhenoAge|<=0.5y); purified-cell clock scores pending.",
               "Aggregate clock vs non-clock share moved to Extended Data Figure 10.")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Figure_5"), "Figure_5", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
