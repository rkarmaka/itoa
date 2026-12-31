#!/usr/bin/env python3
"""Main Figure 3 — Distinct patterns of epigenetic aging across human cell populations.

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

sys.path.insert(0, str(Path(__file__).resolve().parent / "style"))
import fig_style as fs  # noqa: E402


LINEAGE_ORDER = ["Monocyte", "T_cell", "B_cell", "Neuron", "Glia", "Adipocyte", "MSC"]

BAND_CODE = {
    "mesa_band": "M",
    "adult_band": "A",
    "cohort_band": "C",
    "late_life_band": "L",
    "older_adult_band": "O",
    "young_vs_old": "Y",
}


def classify_lineage(pop: str) -> str:
    p = str(pop)
    if p == "CD14":
        return "Monocyte"
    if p.startswith(("CD4", "CD8")):
        return "T_cell"
    if p == "CD19":
        return "B_cell"
    if p.startswith("NeuN") or p == "Neuron":
        return "Neuron"
    if p in ("Glia", "Sox10Pos", "IRF8Pos"):
        return "Glia"
    if p.startswith(("SubQ", "Visc")):
        return "Adipocyte"
    return "MSC"


def pretty_pop(ds: str, pop: str, standing: str) -> str:
    name_map = {
        "CD14": "CD14+",
        "CD4": "CD4+",
        "CD4Nv": "CD4+ naive",
        "CD4Mem": "CD4+ mem.",
        "CD8": "CD8+",
        "CD8_CM": "CD8+ CM",
        "CD8_Naive": "CD8+ naive",
        "CD19": "CD19+ B",
        "NeuNPos": "NeuN+",
        "NeuN": "NeuN+",
        "Neuron": "Neuron",
        "Sox10Pos": "SOX10+",
        "IRF8Pos": "IRF8+",
        "Glia": "Glia",
        "SubQ_450K": "SubQ (450K)",
        "SubQ_EPIC": "SubQ (EPIC)",
        "Visc_450K": "Visc (450K)",
        "Visc_EPIC": "Visc (EPIC)",
        "MSC": "MSC",
    }
    label = f"{ds} {name_map.get(pop, pop)}"
    if ds == "GSE56046":
        return "MESA CD14+ (disc.)"
    if standing == "exploratory":
        return label + " *"
    return label


def load_32_populations() -> pd.DataFrame:
    df = pd.read_csv(
        fs.RESULTS / "results" / "replication" / "cross_cell_type_32populations_frozen.csv"
    )
    inv = pd.read_csv(fs.RESULTS / "DATASET_INVENTORY.csv")

    records = []
    for _, r in df.iterrows():
        ds, pop = str(r["dataset"]), str(r["population"])
        m = inv[inv["accession"] == ds]
        if len(m) > 1:
            m_exact = m[
                m["cell_type"].astype(str).str.startswith(pop + " ")
                | (m["cell_type"].astype(str) == pop)
            ]
            if len(m_exact) >= 1:
                m = m_exact
            else:
                m_sub = m[m["cell_type"].astype(str).str.contains(pop, regex=False)]
                if len(m_sub) >= 1:
                    m = m_sub
        row = m.iloc[0] if len(m) else None

        plat = "EPIC" if (row is not None and "EPIC" in str(row["methylation_platform"])) else "450K"
        if "EPIC" in pop:
            plat = "EPIC"
        elif "450K" in pop:
            plat = "450K"

        age_str = str(row["age_range"]) if row is not None else ""
        nums = re.findall(r"([0-9]+(?:\.[0-9]+)?)", age_str)
        age_min, age_max = (float(nums[0]), float(nums[1])) if len(nums) >= 2 else (np.nan, np.nan)

        ntot_str = str(row["n_biological_samples"]) if row is not None else ""
        m_n = re.search(r"(\d+)", ntot_str)
        n_total = int(m_n.group(1)) if m_n else int(r["n_ref"] + r["n_young"] + r["n_old"])

        standing_clean = "discovery" if ds == "GSE56046" else str(r["standing"])
        rec = dict(r)
        rec.update(
            lineage=classify_lineage(pop),
            platform=plat,
            age_min=age_min,
            age_max=age_max,
            n_total=n_total,
            standing_clean=standing_clean,
            band_code=BAND_CODE.get(str(r["band_definition"]), "?"),
            display_label=pretty_pop(ds, pop, standing_clean),
        )
        records.append(rec)

    out = pd.DataFrame(records)
    lin_rank = {k: i for i, k in enumerate(LINEAGE_ORDER)}
    st_rank = {"discovery": 0, "prespecified_replication": 1, "exploratory": 2}
    out["lin_rank"] = out["lineage"].map(lin_rank)
    out["st_rank"] = out["standing_clean"].map(st_rank)
    out = out.sort_values(["lin_rank", "st_rank", "dataset", "population"]).reset_index(drop=True)
    return out


def load_paired_lineage() -> pd.DataFrame:
    p = pd.read_csv(fs.RESULTS / "results" / "replication" / "paired_cross_lineage_summary.csv")
    rows = [
        {
            "paired_id": "mesa_cd4_minus_mono",
            "label": "MESA: CD4+ − Mono",
            "standing": "discovery_paired",
            "n_paired": 211,
            "diff_L_D_db": -1.03,
            "ci_lo": -1.98,
            "ci_hi": -0.08,
            "diff_delta_D_1e4": -4.39,
            "diff_delta_D_lo": -7.41,
            "diff_delta_D_hi": -1.00,
            "group": "Blood",
        }
    ]
    label_map = {
        "gse87640_cd14_vs_cd4": ("GSE87640: CD4+ − Mono", "Blood"),
        "gse59065_cd8_vs_cd4": ("GSE59065*: CD4+ − CD8+", "Blood"),
        "gse137594_cd19_vs_gse137593_cd4": ("GSE137593/4: CD4+ − B", "Blood"),
        "gse279509_neun_vs_sox10": ("GSE279509: SOX10+ − NeuN+", "Cortex"),
        "gse41826_neuron_vs_glia": ("GSE41826: Glia − Neuron", "Cortex"),
        "gse66351_neuron_vs_glia": ("GSE66351: Glia − Neuron", "Cortex"),
    }
    for _, r in p.iterrows():
        pid = str(r["paired_id"])
        lbl, grp = label_map[pid]
        arr = json.loads(r["c8_summary_json"])
        ld = [x for x in arr if x["design"] == "band_contrast" and x["metric"] == "L_D_db"][0]
        dd = [x for x in arr if x["design"] == "band_contrast" and x["metric"] == "delta_D"][0]
        rows.append(
            {
                "paired_id": pid,
                "label": lbl,
                "standing": str(r["standing"]),
                "n_paired": int(r["n_paired_donors"]),
                "diff_L_D_db": float(ld["diff_b_minus_a"]),
                "ci_lo": float(ld["diff_ci_low"]),
                "ci_hi": float(ld["diff_ci_high"]),
                "diff_delta_D_1e4": float(dd["diff_b_minus_a"]) * 1e4,
                "diff_delta_D_lo": float(dd["diff_ci_low"]) * 1e4,
                "diff_delta_D_hi": float(dd["diff_ci_high"]) * 1e4,
                "group": grp,
            }
        )
    return pd.DataFrame(rows)


def load_c9_examples(df32: pd.DataFrame) -> pd.DataFrame:
    cc = pd.read_csv(
        fs.RESULTS / "results" / "functional_regions" / "replication_category_contrasts_all_cohorts.csv"
    )
    rows = []
    for pop, lbl in [("CD4Mem", "GSE131989 CD4+ mem."), ("CD4Nv", "GSE131989 CD4+ naive")]:
        r = df32[(df32["dataset"] == "GSE131989") & (df32["population"] == pop)].iloc[0]
        rows.append(
            {
                "scope": "Genome-wide",
                "label": lbl,
                "Bc": float(r["delta_Bc_1e4"]),
                "Bc_lo": float(r["delta_Bc_ci_low"]),
                "Bc_hi": float(r["delta_Bc_ci_high"]),
                "s2": float(r["delta_s2_1e4"]),
                "s2_lo": float(r["delta_s2_ci_low"]),
                "s2_hi": float(r["delta_s2_ci_high"]),
                "D": float(r["delta_D_1e4"]),
                "D_lo": float(r["delta_D_ci_low"]),
                "D_hi": float(r["delta_D_ci_high"]),
            }
        )
    reg_specs = [
        ("gse87640_leukocyte_replication", "CD4", "PC_PRC2_ESC", "GSE87640 CD4 · PRC2"),
        ("gse279509_cortex_replication", "NeuNPos", "CLK_Horvath1", "GSE279509 NeuN · Horv."),
        ("gse41826_cortex_replication", "Neuron", "CLK_Horvath1", "GSE41826 NeuN · Horv."),
    ]
    for sid, pdir, cat, lbl in reg_specs:
        sub = cc[(cc["study_id"] == sid) & (cc["population_dir"] == pdir) & (cc["category"] == cat)]
        rec = {"scope": "Matched excess", "label": lbl}
        for mkey, short in [("delta_Bc", "Bc"), ("delta_s2", "s2"), ("delta_D", "D")]:
            mr = sub[sub["metric"] == mkey].iloc[0]
            rec[short] = float(mr["excess_estimate"]) * 1e4
            rec[short + "_lo"] = float(mr["ci_low"]) * 1e4
            rec[short + "_hi"] = float(mr["ci_high"]) * 1e4
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    df32 = load_32_populations()
    df_pair = load_paired_lineage()
    df_c9 = load_c9_examples(df32)

    prov = fs.ProvenanceRecorder("Figure_3")
    prov.save_source_data(df32, "ab", "32_populations_overview_and_deltaD")
    prov.save_source_data(
        df32[
            [
                "dataset", "population", "lineage", "standing_clean", "band_definition",
                "n_ref", "n_young", "n_old", "delta_Bc_1e4", "delta_Bc_ci_low", "delta_Bc_ci_high",
                "delta_s2_1e4", "delta_s2_ci_low", "delta_s2_ci_high", "delta_D_1e4",
            ]
        ],
        "c",
        "systematic_vs_dispersion_32pop",
    )
    prov.save_source_data(df_pair, "d", "paired_donor_lineage_L_D_dB")
    prov.save_source_data(df_c9, "e", "c9_opposing_masked_examples")

    # Verify frozen replication ledger counts directly
    prespec = df32[df32["standing_clean"] == "prespecified_replication"]
    n_prespec = int(len(prespec))
    n_expl = int((df32["standing_clean"] == "exploratory").sum())
    n_disc = int((df32["standing_clean"] == "discovery").sum())
    n_bc_pos = int((prespec["delta_Bc_ci_low"] > 0).sum())
    n_s2_pos = int((prespec["delta_s2_ci_low"] > 0).sum())
    n_d_pos = int((prespec["delta_D_ci_low"] > 0).sum())
    n_d_neg = int((prespec["delta_D_ci_high"] < 0).sum())

    prov.check("a", "n_prespecified_populations", n_prespec, 26, 0)
    prov.check("a", "n_discovery_populations", n_disc, 1, 0)
    prov.check("a", "n_exploratory_populations", n_expl, 5, 0)
    prov.check("c", "prespec_resolved_pos_Bc", n_bc_pos, 8, 0)
    prov.check("c", "prespec_resolved_pos_s2", n_s2_pos, 4, 0)
    prov.check("b", "prespec_resolved_pos_D", n_d_pos, 8, 0)
    prov.check("b", "prespec_resolved_neg_D", n_d_neg, 1, 0)
    mesa = df32[df32["dataset"] == "GSE56046"].iloc[0]
    prov.check("b", "MESA_common_pipeline_delta_D_1e4", mesa["delta_D_1e4"], 4.4215, 1e-3)
    prov.check("c", "MESA_common_pipeline_delta_Bc_1e4", mesa["delta_Bc_1e4"], 0.2842, 1e-3)
    prov.check("c", "MESA_common_pipeline_delta_s2_1e4", mesa["delta_s2_1e4"], 4.1374, 1e-3)
    mesa_pair = df_pair[df_pair["paired_id"] == "mesa_cd4_minus_mono"].iloc[0]
    prov.check("d", "MESA_paired_CD4_minus_Mono_L_D_dB", float(mesa_pair["diff_L_D_db"]), -1.03, 1e-3)
    for _, r in df_c9.iterrows():
        prov.check("e", f"C9_identity_{r['label']}", r["Bc"] + r["s2"], r["D"], 0.02)

    fig = fs.figure_mm(180.0, 222.0)

    y_pos = []
    cur = 0.0
    prev_lin = None
    lineage_spans = {}
    for _, r in df32.iterrows():
        lin = r["lineage"]
        if prev_lin is not None and lin != prev_lin:
            cur += 0.65
        y_pos.append(cur)
        lineage_spans.setdefault(lin, []).append(cur)
        cur += 1.0
        prev_lin = lin
    y_pos = np.array(y_pos)
    y_max = float(y_pos.max())

    # ------------------------------------------------------------------ Panel a & b
    fs.panel_label(fig, "a", 2.0, 2.0, "Study overview (26 prespecified, 1 discovery, 5 exploratory)")
    fs.panel_label(fig, "b", 97.5, 2.0, "Total age-associated departure (ΔD)")

    fs.text_mm(
        fig, 5.8, 6.6,
        "Platform: circle 450K, square EPIC  |  Standing: filled prespecified, star MESA discovery, open* exploratory  |  Window: M MESA, A adult, C cohort, L late-life, O older, Y young-old",
        fontsize=6.0, color=fs.COLORS["muted"],
    )

    fs.text_mm(fig, 44.0, 10.6, "Cohort & cell population", fontsize=6.2, fontweight="bold", ha="right")
    fs.text_mm(fig, 61.5, 10.6, "Donor age range (yr)", fontsize=6.2, fontweight="bold", ha="center")
    fs.text_mm(fig, 86.2, 10.6, "n", fontsize=6.2, fontweight="bold", ha="right")
    fs.text_mm(fig, 91.5, 10.6, "Win.", fontsize=6.2, fontweight="bold", ha="center")
    fs.text_mm(fig, 137.0, 10.4, r"$\Delta D$ ($10^{-4}\,\beta^2$, 95% JBC CI)", fontsize=6.2, fontweight="bold", ha="center")

    ax_a = fs.axes_mm(fig, 45.5, 14.0, 32.0, 99.5)
    ax_b = fs.axes_mm(fig, 97.5, 14.0, 79.5, 99.5)

    for ax in (ax_a, ax_b):
        ax.set_ylim(y_max + 0.7, -0.7)
        fs.finish_axis(ax, grid_x=True)

    for lin_i, lin in enumerate(LINEAGE_ORDER):
        ys = lineage_spans[lin]
        ymin_l, ymax_l = min(ys) - 0.45, max(ys) + 0.45
        col, _, _ = fs.LINEAGE_STYLE[lin]
        if lin_i % 2 == 1:
            ax_a.axhspan(ymin_l, ymax_l, color="#F7F7F7", zorder=0)
            ax_b.axhspan(ymin_l, ymax_l, color="#F7F7F7", zorder=0)
        frac_top = (ymin_l + 0.7) / (y_max + 1.4)
        frac_bot = (ymax_l + 0.7) / (y_max + 1.4)
        y_mm_top = 14.0 + frac_top * 99.5
        y_mm_bot = 14.0 + frac_bot * 99.5
        W, H = fig._mm
        fig.patches.append(mpatches.Rectangle(
            (2.2 / W, 1.0 - y_mm_bot / H), 1.3 / W, (y_mm_bot - y_mm_top) / H,
            transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=2,
        ))

    ax_a.set_xlim(0, 112)
    ax_a.set_xticks([20, 40, 60, 80, 100])
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="x", labelsize=6.2)
    ax_a.set_xlabel("Age (yr)", fontsize=6.5, labelpad=1.5)

    XLO, XHI = -16.0, 32.0
    ax_b.set_xlim(XLO, XHI)
    ax_b.set_xticks([-10, 0, 10, 20, 30])
    ax_b.set_yticks([])
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="x", labelsize=6.2)
    ax_b.set_xlabel(r"Age-associated total departure, $\Delta D$ ($10^{-4}\,\beta^2$; prespec.: 8+, 1−)", fontsize=6.5, labelpad=1.5)
    fs.zero_line(ax_b, axis="x", color=fs.COLORS["total"], lw=0.7, ls="--")

    for i, r in df32.iterrows():
        y = y_pos[i]
        col, lin_mk, _ = fs.LINEAGE_STYLE[r["lineage"]]
        is_disc = r["standing_clean"] == "discovery"
        is_expl = r["standing_clean"] == "exploratory"
        plat_mk = "s" if r["platform"] == "EPIC" else "o"
        mk_a = "*" if is_disc else plat_mk
        ms_a = 5.2 if is_disc else 2.9
        mfc_a = col if not is_expl else "white"

        y_mm = 14.0 + ((y + 0.7) / (y_max + 1.4)) * 99.5
        fs.text_mm(
            fig, 44.0, y_mm, r["display_label"],
            fontsize=6.0, fontweight="bold" if is_disc else "normal",
            color=fs.COLORS["ink"] if not is_expl else fs.COLORS["muted"],
            ha="right", va="center",
        )
        if pd.notna(r["age_min"]) and pd.notna(r["age_max"]):
            ax_a.hlines(y, r["age_min"], r["age_max"], color=col, lw=1.3 if not is_expl else 0.9,
                        alpha=0.85 if not is_expl else 0.6, zorder=2)
            ax_a.plot(0.5 * (r["age_min"] + r["age_max"]), y, marker=mk_a, ms=ms_a, mfc=mfc_a, mec=col, mew=0.65, zorder=3)

        fs.text_mm(
            fig, 86.2, y_mm, f"{int(r['n_total']):,}",
            fontsize=6.0, fontweight="bold" if is_disc else "normal",
            color=fs.COLORS["ink"] if not is_expl else fs.COLORS["muted"],
            ha="right", va="center",
        )
        fs.text_mm(fig, 91.5, y_mm, r["band_code"], fontsize=6.0, color=fs.COLORS["muted"], ha="center", va="center")

        est, lo, hi = float(r["delta_D_1e4"]), float(r["delta_D_ci_low"]), float(r["delta_D_ci_high"])
        lo_c, hi_c = max(lo, XLO + 0.6), min(hi, XHI - 0.6)
        if lo_c <= hi_c:
            ax_b.hlines(y, lo_c, hi_c, color=col, lw=1.05 if not is_expl else 0.85,
                        ls="-" if not is_expl else ":", zorder=2)
        if lo < XLO:
            ax_b.annotate("", xy=(XLO + 0.1, y), xytext=(XLO + 2.2, y),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, mutation_scale=5.5))
        if hi > XHI:
            ax_b.annotate("", xy=(XHI - 0.1, y), xytext=(XHI - 2.2, y),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, mutation_scale=5.5))

        mk_b = "*" if is_disc else lin_mk
        ms_b = 5.6 if is_disc else 3.2
        if XLO <= est <= XHI:
            ax_b.plot(est, y, marker=mk_b, ms=ms_b,
                      mfc=col if not is_expl else "white",
                      mec=fs.COLORS["ink"] if is_disc else col, mew=0.65, zorder=4)
        else:
            edge_x = XLO + 1.0 if est < XLO else XHI - 1.0
            ax_b.plot(edge_x, y, marker=mk_b, ms=ms_b, mfc="white", mec=col, mew=0.7, zorder=4)
            ax_b.text(edge_x + (1.6 if est < XLO else -1.6), y, f"{est:+.1f}",
                      fontsize=6.0, color=col, va="center",
                      ha="left" if est < XLO else "right",
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.9), zorder=5)
        pill = dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.9)
        if r["dataset"] == "GSE52112":
            ax_b.text(28.0, y, "+30.4 [−155,+216]", fontsize=6.0, color=col, ha="right", va="center", bbox=pill, zorder=5)
        elif r["dataset"] == "GSE131989" and r["population"] == "CD19":
            ax_b.text(24.0, y, "+27.7 [0.5,54.9]", fontsize=6.0, color=col, ha="right", va="center", bbox=pill, zorder=5)
        elif r["dataset"] == "GSE234520" and r["population"] == "IRF8Pos":
            ax_b.text(29.8, y, "[−18,+48]", fontsize=6.0, color=col, ha="right", va="center", bbox=pill, zorder=5)

    # ------------------------------------------------------------------ Panel c
    fs.panel_label(fig, "c", 2.0, 123.0, r"Systematic ($\Delta B_c$: 8/26+) vs dispersion ($\Delta s^2$: 4/26+)")

    ax_c = fs.axes_mm(fig, 13.0, 131.0, 88.0, 74.0)
    fs.finish_axis(ax_c, grid_x=True, grid_y=True)
    ax_c.set_xlim(-3.2, 13.5)
    ax_c.set_ylim(-5.8, 11.2)
    fs.zero_line(ax_c, axis="x", color=fs.COLORS["faint"], lw=0.75, ls="--")
    fs.zero_line(ax_c, axis="y", color=fs.COLORS["faint"], lw=0.75, ls="--")
    ax_c.plot([0, 11.2], [0, 11.2], color=fs.COLORS["muted"], lw=0.75, ls=":", zorder=1)
    ax_c.text(6.3, 10.35, "Dispersion > systematic", fontsize=6.2, color=fs.COLORS["disp"],
              ha="center", va="center", style="italic")
    ax_c.text(10.6, 5.2, "Systematic >\ndispersion", fontsize=6.2, color=fs.COLORS["sys"],
              ha="center", va="center", style="italic")
    ax_c.text(8.1, 8.65, r"$\Delta B_c = \Delta s^2$", fontsize=6.0, color=fs.COLORS["muted"], rotation=38,
              ha="center", va="center")

    def in_main_zoom(r):
        return (-3.0 <= r["delta_Bc_1e4"] <= 13.2) and (-5.5 <= r["delta_s2_1e4"] <= 11.0)

    for _, r in df32.iterrows():
        if not in_main_zoom(r):
            continue
        col, mk, _ = fs.LINEAGE_STYLE[r["lineage"]]
        is_disc = r["standing_clean"] == "discovery"
        is_expl = r["standing_clean"] == "exploratory"
        x, y = float(r["delta_Bc_1e4"]), float(r["delta_s2_1e4"])
        xlo, xhi = max(float(r["delta_Bc_ci_low"]), -3.15), min(float(r["delta_Bc_ci_high"]), 13.45)
        ylo, yhi = max(float(r["delta_s2_ci_low"]), -5.75), min(float(r["delta_s2_ci_high"]), 11.15)
        ax_c.hlines(y, xlo, xhi, color=col, lw=0.55 if not is_disc else 1.2, alpha=0.35 if not is_disc else 0.95, zorder=2)
        ax_c.vlines(x, ylo, yhi, color=col, lw=0.55 if not is_disc else 1.2, alpha=0.35 if not is_disc else 0.95, zorder=2)
        ax_c.plot(x, y, marker="*" if is_disc else mk, ms=8.0 if is_disc else 4.2,
                  mfc=col if not is_expl else "white", mec=fs.COLORS["ink"] if is_disc else col,
                  mew=0.85 if is_disc else 0.75, zorder=5 if is_disc else 4)

    callouts = [
        ("GSE56046", "CD14", "MESA CD14+\n(n=1,200)", (5.0, 4.0)),
        ("GSE59065", "CD8", "GSE59065 CD8+", (10.7, 8.3)),
        ("GSE87640", "CD8", "GSE87640 CD8+", (11.1, 0.5)),
        ("GSE87640", "CD4", "GSE87640 CD4+", (6.4, -1.6)),
        ("GSE222595", "Visc_EPIC", "Adipo Visc", (5.2, 6.2)),
        ("GSE66351", "Glia", "GSE66351\nGlia", (-1.5, -4.6)),
        ("GSE131989", "CD4Mem", "GSE131989\nCD4Mem/Nv", (4.5, -3.7)),
        ("GSE234520", "Sox10Pos", "GSE234520*\nSOX10+", (10.5, -2.5)),
    ]
    for ds, pop, lbl, (tx, ty) in callouts:
        rr = df32[(df32["dataset"] == ds) & (df32["population"] == pop)].iloc[0]
        x, y = float(rr["delta_Bc_1e4"]), float(rr["delta_s2_1e4"])
        col, _, _ = fs.LINEAGE_STYLE[rr["lineage"]]
        ax_c.annotate(
            lbl, xy=(x, y), xytext=(tx, ty), fontsize=6.0,
            fontweight="bold" if ds == "GSE56046" else "normal",
            color=fs.COLORS["ink"] if ds == "GSE56046" else col,
            ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85),
            arrowprops=dict(arrowstyle="-", color=fs.COLORS["muted"], lw=0.55, shrinkA=1, shrinkB=2.5),
            zorder=6,
        )

    ax_c.set_xlabel(r"Corrected systematic departure change, $\Delta B_c$ ($10^{-4}\,\beta^2$)", fontsize=7.0)
    ax_c.set_ylabel(r"Between-donor dispersion change, $\Delta s^2$ ($10^{-4}\,\beta^2$)", fontsize=7.0)

    ax_ins = fs.axes_mm(fig, 20.5, 134.0, 26.5, 21.0)
    ax_ins.set_facecolor("white")
    for sp in ("top", "right", "bottom", "left"):
        ax_ins.spines[sp].set_color(fs.COLORS["faint"])
        ax_ins.spines[sp].set_linewidth(0.55)
    ax_ins.set_xlim(-32, 20)
    ax_ins.set_ylim(-20, 64)
    ax_ins.axhline(0, color=fs.COLORS["grid"], lw=0.5, zorder=0)
    ax_ins.axvline(0, color=fs.COLORS["grid"], lw=0.5, zorder=0)
    ax_ins.add_patch(mpatches.Rectangle((-3.2, -5.8), 16.7, 17.0, facecolor="#F0F4F8",
                                        edgecolor=fs.COLORS["total"], lw=0.6, ls="--", zorder=1))
    for _, r in df32.iterrows():
        col, mk, _ = fs.LINEAGE_STYLE[r["lineage"]]
        is_expl = r["standing_clean"] == "exploratory"
        ax_ins.plot(r["delta_Bc_1e4"], r["delta_s2_1e4"], marker=mk, ms=2.6,
                    mfc=col if not is_expl else "white", mec=col, mew=0.55, zorder=3)
    for ds, pop, lbl, (dx, dy), ha in [
        ("GSE52112", "MSC", "MSC", (6, -1), "left"),
        ("GSE234520", "IRF8Pos", "IRF8+*", (3.5, 0), "left"),
        ("GSE131989", "CD19", "CD19", (2.5, 3), "left"),
        ("GSE252045", "CD8_Naive", "CD8 Nv", (3.5, -2), "left"),
    ]:
        rr = df32[(df32["dataset"] == ds) & (df32["population"] == pop)].iloc[0]
        col, _, _ = fs.LINEAGE_STYLE[rr["lineage"]]
        ax_ins.text(rr["delta_Bc_1e4"] + dx, rr["delta_s2_1e4"] + dy, lbl, fontsize=6.0, color=col, ha=ha, va="center")
    ax_ins.set_xticks([-25, 0, 15])
    ax_ins.set_yticks([-15, 0, 30, 60])
    ax_ins.tick_params(labelsize=6.0, pad=1, length=2)
    ax_ins.set_title("All 32 populations (full range)", fontsize=6.0, pad=1.5, color=fs.COLORS["muted"])

    leg_handles = [
        plt.Line2D([0], [0], ls="none", marker=fs.LINEAGE_STYLE[lin][1], ms=4.2,
                   mfc=fs.LINEAGE_STYLE[lin][0], mec=fs.LINEAGE_STYLE[lin][0],
                   label=fs.LINEAGE_STYLE[lin][2].split(" (")[0])
        for lin in LINEAGE_ORDER
    ]
    ax_c.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.48, -0.135), ncol=4,
                frameon=False, fontsize=6.0, handletextpad=0.25, columnspacing=0.8, borderaxespad=0.0)

    # ------------------------------------------------------------------ Panel d (explicitly TOTAL departure L_D in dB)
    fs.panel_label(fig, "d", 107.0, 123.0, r"Matched-donor paired $\Delta L_D$ (total, dB)")
    ax_d = fs.axes_mm(fig, 145.0, 130.5, 32.0, 30.5)
    fs.finish_axis(ax_d, grid_x=True)
    fs.zero_line(ax_d, axis="x", color=fs.COLORS["total"], lw=0.7, ls="--")

    ys_d = np.arange(len(df_pair))
    for i, r in df_pair.iterrows():
        est, lo, hi = r["diff_L_D_db"], r["ci_lo"], r["ci_hi"]
        resolved = (lo > 0) or (hi < 0)
        is_blood = r["group"] == "Blood"
        col = fs.COLORS["sys"] if is_blood else fs.COLORS["reprog"]
        mk = "D" if r["standing"] == "discovery_paired" else ("o" if is_blood else "^")
        fs.point_ci(ax_d, est, i, lo, hi, color=col, marker=mk, horizontal=True,
                    ms=4.0 if resolved else 3.5, filled=resolved, lw=1.15 if resolved else 0.9)
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([f"{r['label']} ({r['n_paired']})" for _, r in df_pair.iterrows()], fontsize=6.0)
    ax_d.invert_yaxis()
    ax_d.axhline(3.5, color=fs.COLORS["grid"], lw=0.7, ls="-")
    ax_d.set_xlim(-5.5, 2.8)
    ax_d.set_xticks([-4, -2, 0, 2])
    ax_d.tick_params(axis="x", labelsize=6.2)
    ax_d.set_xlabel(r"Paired total $\Delta L_D$ (dB; 95% CI)", fontsize=6.4, labelpad=1.5)
    fs.text_mm(
        fig, 107.5, 167.8,
        r"Total $L_D$ (not $\Delta B_c$). Filled: CI excl. 0. *Expl. T-axis: Supp. S2.",
        fontsize=6.0, color=fs.COLORS["muted"],
    )

    # ------------------------------------------------------------------ Panel e
    fs.panel_label(fig, "e", 107.0, 173.5, r"Components hidden by total $\Delta D$")

    ax_e = fs.axes_mm(fig, 145.0, 182.5, 32.0, 29.5)
    fs.finish_axis(ax_e, grid_x=True)
    fs.zero_line(ax_e, axis="x", color=fs.COLORS["total"], lw=0.7, ls="--")
    e_leg = [
        plt.Line2D([0], [0], ls="none", marker="^", ms=3.5, mfc=fs.COLORS["sys"], mec=fs.COLORS["sys"], label=r"$\Delta B_c$"),
        plt.Line2D([0], [0], ls="none", marker="o", ms=3.5, mfc=fs.COLORS["disp"], mec=fs.COLORS["disp"], label=r"$\Delta s^2$"),
        plt.Line2D([0], [0], ls="none", marker="D", ms=3.3, mfc=fs.COLORS["total"], mec=fs.COLORS["total"], label=r"$\Delta D$"),
    ]
    ax_e.legend(handles=e_leg, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3,
                frameon=False, fontsize=6.0, handletextpad=0.15, columnspacing=0.6, borderaxespad=0.0)

    ys_e = np.array([0.0, 1.0, 2.35, 3.35, 4.35])
    ax_e.axhline(1.68, color=fs.COLORS["faint"], lw=0.6, ls=":")
    ax_e.text(-4.65, 1.56, "Genome-wide", fontsize=6.0, color=fs.COLORS["muted"], va="bottom", ha="left",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9), zorder=5)
    ax_e.text(-4.65, 1.80, "Matched excess", fontsize=6.0, color=fs.COLORS["muted"], va="top", ha="left",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9), zorder=5)

    offsets = [("Bc", -0.22, fs.COLORS["sys"], "^"), ("s2", 0.0, fs.COLORS["disp"], "o"), ("D", 0.22, fs.COLORS["total"], "D")]
    for idx, r in df_c9.iterrows():
        y0 = ys_e[idx]
        for key, dy, col, mk in offsets:
            est, lo, hi = r[key], r[key + "_lo"], r[key + "_hi"]
            res = (lo > 0) or (hi < 0)
            fs.point_ci(ax_e, est, y0 + dy, lo, hi, color=col, marker=mk, horizontal=True,
                        ms=3.3, filled=res, lw=0.95 if res else 0.75)

    ax_e.set_yticks(ys_e)
    ax_e.set_yticklabels(df_c9["label"].tolist(), fontsize=6.0)
    ax_e.invert_yaxis()
    ax_e.set_xlim(-4.8, 4.3)
    ax_e.set_xticks([-4, -2, 0, 2, 4])
    ax_e.tick_params(axis="x", labelsize=6.2)
    ax_e.set_xlabel(r"Component or sum ($10^{-4}\,\beta^2$; 95% CI)", fontsize=6.5, labelpad=1.5)

    panel_boxes = {
        "a": (0.0, 0.0, 96.0, 121.0),
        "b": (96.0, 0.0, 180.0, 121.0),
        "c": (0.0, 121.5, 106.0, 222.0),
        "d": (106.0, 121.5, 180.0, 172.0),
        "e": (106.0, 172.0, 180.0, 222.0),
    }

    prov.panel(
        "a", "Retained", "Prespecified (26) + Discovery (1) + Exploratory (5)",
        "15 replication cohorts + MESA discovery (32 purified populations)",
        "DATASET_INVENTORY.csv; cross_cell_type_32populations_frozen.csv",
        "plotting_code/03_make_figure3.py",
        "Biological sample counts, donor age ranges, methylation platforms, age-band definitions",
        "32 populations (n=15 to 1,200 donors)", "Biological donors", "Years / counts", "N/A (cohort metadata)",
    )
    prov.panel(
        "b", "Retained (counts verified against frozen ledger)", "Prespecified (26) + Discovery (1) + Exploratory (5)",
        "32 purified human cell populations (frozen ADR-0011 ledger, commit v1.0)",
        "results/replication/cross_cell_type_32populations_frozen.csv",
        "plotting_code/03_make_figure3.py",
        "Age-associated total reference departure delta_D",
        "32 populations (prespecified: 8 positive, 1 negative)", "Biological donors", "10^-4 beta^2",
        "95% jackknife bias-corrected (JBC) CI", "Age-band windows explicitly coded (M/A/C/L/O/Y).",
    )
    prov.panel(
        "c", "Revised (explicit verified 8/26 Bc & 4/26 s2 counts)", "Prespecified + Discovery + Exploratory",
        "32 purified human cell populations",
        "results/replication/cross_cell_type_32populations_frozen.csv",
        "plotting_code/03_make_figure3.py",
        "Corrected systematic departure delta_Bc vs between-donor dispersion delta_s^2",
        "32 populations (prespecified: 8/26 resolved Bc+, 4/26 resolved s2+)", "Biological donors", "10^-4 beta^2",
        "2D 95% JBC CIs", "Negative delta_Bc and wide CIs preserved without truncation.",
    )
    prov.panel(
        "d", "Revised (explicitly labeled paired total L_D in dB, not delta_Bc)",
        "Matched-donor paired validation (6 prespecified/discovery + 1 exploratory)",
        "MESA paired (n=211) + 6 external paired-donor studies",
        "results/itoa_framework_final/final_robustness/FINAL_ROBUSTNESS_REPORT.md; paired_cross_lineage_summary.csv",
        "plotting_code/03_make_figure3.py",
        "Direct paired-donor difference in TOTAL departure L_D (cell B minus cell A) in dB",
        "n=31 to 211 paired donors per study", "Paired biological donors", "dB", "95% paired donor bootstrap CI",
        "Reports paired total L_D (dB), not systematic delta_Bc; T-cell differentiation axis in Supplementary Fig. S2.",
    )
    prov.panel(
        "e", "Retained", "Prespecified replication (C9)",
        "GSE131989 CD4Mem/CD4Nv (genome-wide) & GSE87640/GSE279509/GSE41826 (matched excess)",
        "cross_cell_type_32populations_frozen.csv; replication_category_contrasts_all_cohorts.csv",
        "plotting_code/03_make_figure3.py",
        "Opposing delta_Bc and delta_s^2 alongside masked sum delta_D",
        "5 prespecified examples", "Biological donors", "10^-4 beta^2", "95% JBC CI",
    )
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Figure_3"), "Figure_3", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
