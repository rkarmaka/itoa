#!/usr/bin/env python3
"""Regenerate the 8 cleaned publication-ready supporting figures in pure numpy + matplotlib:
  - Extended_Data_Figure_2.pdf (replaces "MESA QC" with "Discovery QC")
  - Extended_Data_Figure_4.pdf (replaces ADR-0011, G1/C2/C4/C9 codes, blocked->untested)
  - Extended_Data_Figure_5.pdf (replaces raw code names in panel a, removes (C4) from panel d)
  - Extended_Data_Figure_6.pdf (replaces Stream 1/2/3 with dataset/measurement names)
  - Supplementary_Figure_S2.pdf (removes "Moved from Main Figure 3.")
  - Supplementary_Figure_S4.pdf (clean 3-panel ex-S6 removing dataset-status/blocker panel d)
  - Supplementary_Figure_S5.pdf (clean ex-S7: removes Claim I4, Locked, Guardrail; fixes panel b overlap)
  - Supplementary_Figure_S6.pdf (clean ex-S8: removes internal check counts & script labels in panel d)
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PUB = ROOT / "validation_outputs"
STYLE_PATH = ROOT / "figures/scripts/style/nature_aging.mplstyle"
MM = 1.0 / 25.4

COLORS = {
    "sys": "#0072B2",
    "disp": "#D55E00",
    "total": "#333333",
    "ent": "#56B4E9",
    "mi": "#D55E00",
    "young": "#009E73",
    "old": "#CC6677",
    "reprog": "#AA4499",
    "ctrl": "#999999",
    "ink": "#222222",
    "muted": "#666666",
    "faint": "#A6A6A6",
    "grid": "#EAEAEA",
}

FUNC_FAMILY = {
    "clock": "#0072B2",
    "polycomb": "#D55E00",
    "bivalent": "#AA4499",
    "identity": "#009E73",
    "active": "#56B4E9",
    "enhancer": "#E69F00",
    "other": "#666666",
    "hetero": "#999999",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fig_mm(w_mm: float, h_mm: float) -> plt.Figure:
    plt.style.use(str(STYLE_PATH))
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM), dpi=300)
    fig._w_mm, fig._h_mm = w_mm, h_mm
    return fig


def axes_mm(fig: plt.Figure, x: float, y_top: float, w: float, h: float) -> plt.Axes:
    return fig.add_axes([
        x / fig._w_mm,
        1.0 - (y_top + h) / fig._h_mm,
        w / fig._w_mm,
        h / fig._h_mm,
    ])


def panel_label(fig: plt.Figure, letter: str, x: float, y_top: float, title: str = "") -> None:
    fx = x / fig._w_mm
    fy = 1.0 - y_top / fig._h_mm
    fig.text(fx, fy, letter, fontsize=8.5, fontweight="bold", color=COLORS["ink"], ha="left", va="top")
    if title:
        fig.text((x + 3.8) / fig._w_mm, fy - 0.001, title, fontsize=7.0, fontweight="bold",
                 color=COLORS["ink"], ha="left", va="top")


def text_mm(fig: plt.Figure, x: float, y_top: float, s: str, **kw) -> None:
    fig.text(x / fig._w_mm, 1.0 - y_top / fig._h_mm, s, ha="left", va="top", **kw)


def finish_axis(ax: plt.Axes, grid_x: bool = False, grid_y: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=6.2, length=2.4, width=0.55, pad=1.8)
    if grid_x:
        ax.xaxis.grid(True, color=COLORS["grid"], lw=0.5, zorder=0)
    if grid_y:
        ax.yaxis.grid(True, color=COLORS["grid"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def point_ci(ax, est, pos, lo, hi, color, marker="o", horizontal=True, ms=3.8, filled=True, lw=1.05, label=None, zorder=4):
    mfc = color if filled else "white"
    if horizontal:
        ax.hlines(pos, lo, hi, color=color, lw=lw, zorder=zorder - 1)
        ax.plot(est, pos, marker=marker, ms=ms, mfc=mfc, mec=color, mew=0.8, zorder=zorder, label=label)
    else:
        ax.vlines(pos, lo, hi, color=color, lw=lw, zorder=zorder - 1)
        ax.plot(pos, est, marker=marker, ms=ms, mfc=mfc, mec=color, mew=0.8, zorder=zorder, label=label)


def save_pdf(fig: plt.Figure, rel_path: str) -> None:
    out = PUB / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf", dpi=600)
    plt.close(fig)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


# =============================================================================
# 1. Extended Data Figure 2 (cleaned: "Discovery QC" instead of "MESA QC")
# =============================================================================
def build_ed2() -> None:
    def grab_common(sub: str) -> dict:
        rows = read_csv(ROOT / "results/discovery/gse56046_cd14_benchmark" / sub / "band_contrasts.csv")
        by_m = {r["metric"]: r for r in rows if r["contrast"] == "mesa_band" and r["region"] == "All"}
        return {
            "dD": float(by_m["delta_D"]["estimate"]) * 1e4,
            "dD_lo": float(by_m["delta_D"]["ci_low"]) * 1e4,
            "dD_hi": float(by_m["delta_D"]["ci_high"]) * 1e4,
            "LD": float(by_m["L_D_db"]["estimate"]),
            "LD_lo": float(by_m["L_D_db"]["ci_low"]),
            "LD_hi": float(by_m["L_D_db"]["ci_high"]),
        }

    p_unm = grab_common("primary")
    p_msk = grab_common("primary__mask_sensitivity")
    p_ref = grab_common("primary__ref_age_45_49_ref")
    p_dw = grab_common("demographics_and_well_only")

    a_rows = [
        {"spec": "Discovery QC (360k, R0, ref 45–54)", "dD": 4.82, "dD_lo": 3.66, "dD_hi": 5.74, "LD": 1.78, "LD_lo": 1.38, "LD_hi": 2.11},
        {"spec": "Discovery QC (360k, R3, ref 45–54)", "dD": 4.73, "dD_lo": 3.60, "dD_hi": 5.65, "LD": 1.77, "LD_lo": 1.38, "LD_hi": 2.10},
        {"spec": "Common Zhou-masked (432k)", **p_msk},
        {"spec": "Common unmasked (471k)", **p_unm},
        {"spec": "Alt. ref. 45–49 y (471k)", **p_ref},
        {"spec": "Demog. + well only (471k)", **p_dw},
    ]

    b_rows = [
        ("R0 (unadjusted)", 92.7, 90.7, 94.7),
        ("R1 (+ demographic)", 92.8, 90.7, 94.8),
        ("R2 (+ technical)", 93.6, 91.7, 95.3),
        ("R3 (+ contamination)", 94.0, 92.2, 95.6),
        ("REG (logit + 107 chip)", 92.6, 90.9, 94.2),
    ]

    c_rows = [
        ("Age + sex", 0.59, 0.06, 1.12, 0.88, 0.69, 1.05),
        ("+Race/\nsex/site", 0.50, -0.03, 1.03, 0.88, 0.69, 1.05),
        ("+Row &\nchip lot", 0.23, -0.22, 0.65, 0.89, 0.72, 1.05),
        ("+Contam.\nscores", 0.24, -0.20, 0.63, 0.88, 0.72, 1.04),
        ("+107\nchip FE", 0.26, -0.14, 0.62, 0.94, 0.76, 1.11),
    ]

    s02_txt = (ROOT / "results/discovery/framework_logs/s02.log").read_text()
    s02 = {}
    for line in s02_txt.splitlines():
        m = re.match(
            r"^\s*\d+\s+(\S+)\s+(Bc|D|I_exact|s2)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+"
            r"([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+(True|False)\s+(True|False)",
            line,
        )
        if m:
            s02[(m.group(1), m.group(2))] = (
                float(m.group(3)) * 1e5, float(m.group(4)) * 1e5, float(m.group(5)) * 1e5,
                float(m.group(6)) * 1e5, float(m.group(7)) * 1e5, m.group(10) == "True"
            )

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

    fig = fig_mm(180.0, 134.0)
    panel_label(fig, "a", 2.0, 2.0, "Probe masks, ref. splits & pipelines (65–74 vs 45–54)")
    ax_a1 = axes_mm(fig, 44.0, 11.0, 20.5, 46.5)
    ax_a2 = axes_mm(fig, 68.0, 11.0, 20.5, 46.5)
    for ax in (ax_a1, ax_a2):
        finish_axis(ax, grid_x=True)

    for i, r in enumerate(a_rows):
        col = COLORS["sys"] if i < 2 else (COLORS["young"] if i == 2 else COLORS["muted"])
        point_ci(ax_a1, r["dD"], i, r["dD_lo"], r["dD_hi"], color=col, marker="o", ms=3.5)
        point_ci(ax_a2, r["LD"], i, r["LD_lo"], r["LD_hi"], color=col, marker="s", ms=3.5)
    ax_a1.set_yticks(np.arange(len(a_rows)))
    ax_a1.set_yticklabels([r["spec"] for r in a_rows], fontsize=6.0)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(2.5, 6.2)
    ax_a1.set_xticks([3, 4, 5, 6])
    ax_a1.set_xlabel(r"$\Delta D$ ($10^{-4}\,\beta^2$)", fontsize=6.4)
    ax_a2.set_yticks(np.arange(len(a_rows)))
    ax_a2.set_yticklabels([])
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0.7, 2.35)
    ax_a2.set_xticks([1.0, 1.5, 2.0])
    ax_a2.set_xlabel(r"$L_D$ (dB)", fontsize=6.4)
    ax_a2.text(1.52, -0.55, "8% SNP probes\nraise baseline D", fontsize=5.9, color=COLORS["muted"], ha="center", va="bottom")

    panel_label(fig, "b", 94.0, 2.0, "Dispersion share (360,284 CpGs; B=500 bootstrap)")
    ax_b = axes_mm(fig, 124.5, 11.0, 52.5, 46.5)
    finish_axis(ax_b, grid_x=True)
    ax_b.axvline(92.7, color=COLORS["faint"], lw=0.75, ls="--", zorder=0)
    for i, (lbl, est, lo, hi) in enumerate(b_rows):
        col = COLORS["disp"] if i != 3 else COLORS["sys"]
        point_ci(ax_b, est, i, lo, hi, color=col, marker="D" if i == 3 else "o", ms=4.2)
        ax_b.text(hi + 0.35, i, f"{est:.1f}%", fontsize=6.0, color=col, va="center", ha="left")
    ax_b.set_yticks(np.arange(len(b_rows)))
    ax_b.set_yticklabels([x[0] for x in b_rows], fontsize=6.0)
    ax_b.set_ylim(5.1, -0.6)
    ax_b.set_xlim(88, 99.5)
    ax_b.set_xticks([90, 92, 94, 96, 98])
    ax_b.set_xlabel(r"Dispersion share $\Delta N / \Delta D$ (%; 95% CI)", fontsize=6.5)
    ax_b.text(93.8, 4.92, "Paired R3−R0: −0.09e−4 ΔD, −0.003 dB (all CIs span 0)", fontsize=5.9, color=COLORS["muted"], va="bottom", ha="center")

    panel_label(fig, "c", 2.0, 67.5, r"Donor-level $H_i$ attenuates under technical control; $K_i$ stable")
    ax_c = axes_mm(fig, 14.5, 77.5, 74.0, 46.5)
    finish_axis(ax_c, grid_y=True)
    ax_c.axhline(0.0, color=COLORS["total"], lw=0.7, ls="--", zorder=0)
    xs_c = np.arange(len(c_rows))
    h_est = [r[1] for r in c_rows]; h_lo = [r[2] for r in c_rows]; h_hi = [r[3] for r in c_rows]
    k_est = [r[4] for r in c_rows]; k_lo = [r[5] for r in c_rows]; k_hi = [r[6] for r in c_rows]
    for i in range(len(c_rows)):
        point_ci(ax_c, h_est[i], xs_c[i] - 0.14, h_lo[i], h_hi[i], color=COLORS["ent"], marker="s", horizontal=False, ms=4.2,
                 label=r"Within-donor entropy $H_i$ (360k)" if i == 0 else None)
        point_ci(ax_c, k_est[i], xs_c[i] + 0.14, k_lo[i], k_hi[i], color=COLORS["sys"], marker="D", horizontal=False, ms=4.2,
                 label=r"Ref. divergence $K_i$ (360k)" if i == 0 else None)
    ax_c.plot(xs_c - 0.14, h_est, color=COLORS["ent"], lw=0.9, alpha=0.7)
    ax_c.plot(xs_c + 0.14, k_est, color=COLORS["sys"], lw=0.9, alpha=0.7)
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels([r[0] for r in c_rows], fontsize=6.0)
    ax_c.set_ylim(-0.35, 1.35)
    ax_c.set_yticks([-0.2, 0.0, 0.4, 0.8, 1.2])
    ax_c.set_ylabel(r"Slope ($10^{-3}$ bits/CpG/dec)", fontsize=6.5)
    ax_c.set_xlabel("Sequential covariate adjustment (n = 1,003 eval donors)", fontsize=6.5)
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.3)

    panel_label(fig, "d", 94.0, 67.5, "Donor vs 1-Mb genomic-block bootstrap (360k, R0)")
    ax_d = axes_mm(fig, 126.5, 77.5, 50.5, 46.5)
    finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=COLORS["total"], lw=0.7, ls="--", zorder=0)
    for i, (cat, met, lbl) in enumerate(d_sel):
        est, lo_d, hi_d, lo_b, hi_b, gen = s02[(cat, met)]
        ax_d.hlines(i, lo_b, hi_b, color=COLORS["ctrl"], lw=2.6, alpha=0.55, zorder=2, label="Donor × 1-Mb block" if i == 0 else None)
        col = COLORS["sys"] if met == "Bc" else COLORS["disp"]
        ax_d.hlines(i, lo_d, hi_d, color=col, lw=1.1, zorder=3, label="Donor bootstrap (B=500)" if i == 0 else None)
        ax_d.plot(est, i, "o" if met == "s2" else "^", ms=3.4, mfc=col if gen else "white", mec=col, mew=0.7, zorder=4)
    ax_d.set_yticks(np.arange(len(d_sel)))
    ax_d.set_yticklabels([x[2] for x in d_sel], fontsize=6.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-120, 72)
    ax_d.set_xticks([-100, -50, 0, 50])
    ax_d.set_xlabel(r"Matched-control excess ($10^{-5}\,\beta^2$)", fontsize=6.5)
    ax_d.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.25)

    save_pdf(fig, "figures/extended_data/Extended_Data_Figure_2.pdf")


# =============================================================================
# 2. Extended Data Figure 4 (cleaned: no ADR-0011, no G1/C2/C4/C9 codes, untested)
# =============================================================================
def build_ed4() -> None:
    t26 = read_csv(ROOT / "results/replication/tallies_prespecified_26pop_frozen.csv")
    bj = read_csv(ROOT / "results/replication/adr0011_bootstrap_vs_jackknife_changes.csv")
    ss = read_csv(ROOT / "results/replication/adr0011_span_scaling_sensitivity_changes.csv")
    df32 = read_csv(ROOT / "results/replication/cross_cell_type_32populations_frozen.csv")
    pair = read_csv(ROOT / "results/replication/paired_cross_lineage_summary.csv")

    t26_map = {(r["claim"], r["estimand"]): r for r in t26}
    sel_claims = [
        ("G1", "dD", "Total departure ΔD"),
        ("G2/G3", "dBc", "Systematic shift ΔBc"),
        ("G2", "ds2", "Dispersion Δs²"),
        ("E1/E3", "dI", "Sample MI ΔI(M;S)"),
        ("C2", "hannum", "Hannum clock ΔBc"),
        ("C2", "horvath", "Horvath clock ΔBc"),
        ("C2", "CLK_PhenoAge_delta_Bc", "PhenoAge clock ΔBc"),
        ("C4", "PC_PRC2_ESC_lowq_hypermethylation", "Low-q PRC2 gain"),
        ("C4", "BIV_ESC_lowq_hypermethylation", "Low-q bivalent gain"),
        ("C3", "prc2_esc", "PRC2 excess Δs²"),
        ("C6", "tssa", "Active TSS Δs²"),
        ("C9", "total_departure_masks_components", "Opposing components"),
    ]

    bj_counts = defaultdict(int)
    for r in bj:
        bj_counts[(r["verdict_old_bootstrap"], r["verdict_new_default"])] += 1
    ss_counts = defaultdict(int)
    for r in ss:
        ss_counts[(r["verdict_linear"], r["verdict_quad"])] += 1

    lbl_map = {
        "gse87640_cd14_vs_cd4": "GSE87640: CD4+ − Mono (55)",
        "gse59065_cd8_vs_cd4": "GSE59065*: CD4+ − CD8+ (98)",
        "gse137594_cd19_vs_gse137593_cd4": "GSE137593/4: CD4+ − B (81)",
        "gse279509_neun_vs_sox10": "GSE279509: SOX10 − NeuN (140)",
        "gse41826_neuron_vs_glia": "GSE41826: Glia − Neuron (44)",
        "gse66351_neuron_vs_glia": "GSE66351: Glia − Neuron (31)",
    }
    d_rows = [("MESA: CD4+ − Mono (211)", -4.39, -7.41, -1.00, None, None, None)]
    for r in pair:
        arr = json.loads(r["c8_summary_json"])
        dd = [x for x in arr if x["design"] == "band_contrast" and x["metric"] == "delta_D"][0]
        ds = [x for x in arr if x["design"] == "band_contrast" and x["metric"] == "delta_s2"][0]
        d_rows.append((
            lbl_map[r["paired_id"]],
            float(dd["diff_b_minus_a"]) * 1e4, float(dd["diff_ci_low"]) * 1e4, float(dd["diff_ci_high"]) * 1e4,
            float(ds["diff_b_minus_a"]) * 1e4, float(ds["diff_ci_low"]) * 1e4, float(ds["diff_ci_high"]) * 1e4,
        ))

    fig = fig_mm(180.0, 145.0)
    panel_label(fig, "a", 2.0, 2.0, "Prespecified outcomes (26 pop: 956 eval. / 989 total)")
    ax_a = axes_mm(fig, 38.0, 13.0, 51.0, 51.0)
    finish_axis(ax_a, grid_x=True)

    ys_a = np.arange(len(sel_claims))
    cats_v = [
        ("replicated", "Replicated (198)", COLORS["young"]),
        ("attenuated_or_null", "Atten./null (120)", COLORS["sys"]),
        ("contradicted", "Contradicted (33)", COLORS["disp"]),
        ("uninformative", "Uninf. (605; 63.3%)", "#D8D8D8"),
    ]
    lefts = np.zeros(len(sel_claims))
    for col_k, lbl, col in cats_v:
        vals = np.array([int(t26_map[(cl, est)][col_k]) for cl, est, _ in sel_claims])
        ax_a.barh(ys_a, vals, left=lefts, height=0.66, color=col, edgecolor="white", lw=0.4, label=lbl, zorder=3)
        for i, v in enumerate(vals):
            if v >= 4:
                tc = "white" if col_k != "uninformative" else COLORS["muted"]
                ax_a.text(lefts[i] + v / 2, i, str(int(v)), fontsize=6.0, color=tc, ha="center", va="center", zorder=4)
        lefts += vals
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels([x[2] for x in sel_claims], fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 26)
    ax_a.set_xticks([0, 6, 13, 20, 26])
    ax_a.set_xlabel("Prespecified populations (out of 26; +25 untested, 8 n.e.)", fontsize=6.1)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False, fontsize=6.0, handlelength=0.9, columnspacing=0.6, borderaxespad=0.0)

    panel_label(fig, "b", 94.5, 2.0, "Inference & age-span scaling sensitivity (1,223 tests)")
    ax_b = axes_mm(fig, 134.0, 13.0, 43.0, 51.0)
    finish_axis(ax_b, grid_x=True)
    b1 = bj_counts[("replicated", "uninformative")]
    b2 = bj_counts[("attenuated_or_null", "uninformative")]
    b3 = len(bj) - b1 - b2
    s1 = ss_counts[("uninformative", "attenuated_or_null")]
    s2 = ss_counts[("replicated", "attenuated_or_null")]
    s3 = len(ss) - s1 - s2
    b_bars = [
        ("Boot→JBC: Repl.→Uninf.", b1, COLORS["disp"]),
        ("Boot→JBC: Atten.→Uninf.", b2, COLORS["sys"]),
        ("Boot→JBC: Other shifts", b3, COLORS["ctrl"]),
        ("Span: Uninf.→Atten.", s1, COLORS["reprog"]),
        ("Span: Repl.→Atten.", s2, COLORS["old"]),
        ("Span: Other shifts", s3, COLORS["ent"]),
    ]
    ys_b = np.array([0.0, 1.0, 2.0, 3.5, 4.5, 5.5])
    ax_b.axhline(2.75, color=COLORS["grid"], lw=0.8)
    for idx, (lbl, cnt, col) in enumerate(b_bars):
        ax_b.barh(ys_b[idx], cnt, height=0.6, color=col, alpha=0.88, zorder=3)
        ax_b.text(cnt + 1.2, ys_b[idx], str(cnt), fontsize=6.2, fontweight="bold", color=col, va="center", ha="left")
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([x[0] for x in b_bars], fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 96)
    ax_b.set_xticks([0, 25, 50, 75])
    ax_b.set_xlabel("Outcome changes (all 32 pop: 65 JBC / 86 span)", fontsize=6.1)
    ax_b.text(94, 0.15, "65 JBC shifts\n(460 JK tests;\n373 prespec.)", fontsize=6.0, color=COLORS["muted"], ha="right", va="top", linespacing=1.12)

    panel_label(fig, "c", 2.0, 76.0, "Sample-size precision & array platform check")
    ax_c1 = axes_mm(fig, 14.0, 85.5, 44.0, 47.0)
    ax_c2 = axes_mm(fig, 68.5, 85.5, 22.0, 47.0)
    finish_axis(ax_c1, grid_x=True, grid_y=True)
    finish_axis(ax_c2, grid_y=True)
    n_p, hw_p, n_e, hw_e = [], [], [], []
    for r in df32:
        ne = float(r["n_young"]) + float(r["n_old"])
        hw = 0.5 * (float(r["delta_D_ci_high"]) - float(r["delta_D_ci_low"]))
        if r["standing"] == "prespecified_replication":
            n_p.append(ne); hw_p.append(hw)
        else:
            n_e.append(ne); hw_e.append(hw)
    ax_c1.scatter(n_p, hw_p, s=18, color=COLORS["sys"], alpha=0.75, label="Prespecified (26)")
    ax_c1.scatter(n_e, hw_e, s=18, facecolors="white", edgecolors=COLORS["disp"], lw=0.9, label="Disc./Expl. (6)")
    n_grid = np.geomspace(8, 700, 50)
    ax_c1.plot(n_grid, 0.91 * np.sqrt(540.0 / n_grid), "--", color=COLORS["faint"], lw=0.85, label=r"$\propto n^{-1/2}$ scaling")
    ax_c1.set_xscale("log"); ax_c1.set_yscale("log")
    ax_c1.set_xlim(7, 800); ax_c1.set_ylim(0.5, 350)
    ax_c1.set_xlabel("Evaluation donors (n_young + n_old)", fontsize=6.3)
    ax_c1.set_ylabel(r"$\Delta D$ 95% JBC CI half-width ($10^{-4}$)", fontsize=6.3)
    ax_c1.legend(loc="upper right", frameon=False, fontsize=6.0, borderaxespad=0.25)

    g22 = {r["population"]: r for r in df32 if r["dataset"] == "GSE222595"}
    ax_c2.axhline(0.0, color=COLORS["total"], lw=0.7, ls="--", zorder=0)
    for idx, (depot, p450, pepic) in enumerate([("SubQ", "SubQ_450K", "SubQ_EPIC"), ("Visc", "Visc_450K", "Visc_EPIC")]):
        r4, re_ = g22[p450], g22[pepic]
        point_ci(ax_c2, float(r4["delta_D_1e4"]), idx - 0.16, float(r4["delta_D_ci_low"]), float(r4["delta_D_ci_high"]),
                 color=COLORS["sys"], marker="o", horizontal=False, ms=3.5, label="450K" if idx == 0 else None)
        point_ci(ax_c2, float(re_["delta_D_1e4"]), idx + 0.16, float(re_["delta_D_ci_low"]), float(re_["delta_D_ci_high"]),
                 color=COLORS["disp"], marker="s", horizontal=False, ms=3.5, label="EPIC" if idx == 0 else None)
    ax_c2.set_xlim(-0.55, 1.55); ax_c2.set_ylim(-4.5, 15.0)
    ax_c2.set_xticks([0, 1]); ax_c2.set_xticklabels(["SubQ", "Visc"], fontsize=6.2)
    ax_c2.set_ylabel(r"$\Delta D$ ($10^{-4}\,\beta^2$)", fontsize=6.3, labelpad=1)
    ax_c2.set_title("GSE222595", fontsize=6.2, pad=2)
    ax_c2.legend(loc="upper left", frameon=False, fontsize=6.0, handletextpad=0.15, borderaxespad=0.2)

    panel_label(fig, "d", 94.5, 76.0, r"Matched-donor lineage contrasts (linear $10^{-4}\,\beta^2$)")
    ax_d = axes_mm(fig, 134.5, 85.5, 42.5, 47.0)
    finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    for i, (lbl, dd, dd_lo, dd_hi, ds, ds_lo, ds_hi) in enumerate(d_rows):
        point_ci(ax_d, dd, i - 0.14, dd_lo, dd_hi, color=COLORS["total"], marker="D", ms=3.4, label=r"$\Delta\Delta D$" if i == 0 else None)
        if ds is not None:
            point_ci(ax_d, ds, i + 0.14, ds_lo, ds_hi, color=COLORS["disp"], marker="o", ms=3.4, label=r"$\Delta\Delta s^2$" if i == 1 else None)
    ax_d.set_yticks(np.arange(len(d_rows)))
    ax_d.set_yticklabels([x[0] for x in d_rows], fontsize=5.9)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-18.5, 11.5)
    ax_d.set_xticks([-15, -10, -5, 0, 5, 10])
    ax_d.set_xlabel(r"Paired difference ($10^{-4}\,\beta^2$; 95% CI)", fontsize=6.2)
    ax_d.legend(loc="lower left", frameon=False, fontsize=6.0, borderaxespad=0.2)

    save_pdf(fig, "figures/extended_data/Extended_Data_Figure_4.pdf")


# =============================================================================
# 3. Extended Data Figure 5 (cleaned: plain scientific category labels, no (C4))
# =============================================================================
def build_ed5() -> None:
    mb = read_csv(ROOT / "results/functional_architecture/replication_matching_balance_all_cohorts.csv")
    c4 = read_csv(ROOT / "results/functional_architecture/replication_c4_lowq_hypermethylation_all_cohorts.csv")

    cat_pretty = {
        "REG_TssA_own": "Active TSS (own)",
        "REG_Enh_own": "Enhancer (own)",
        "REG_Tx_own": "Transcribed (own)",
        "REG_Het_own": "Heterochromatin (own)",
        "REG_Quies_own": "Quiescent (own)",
        "REG_CTCF": "CTCF-bound",
        "PC_ReprPC_own": "Polycomb ReprPC (own)",
        "PC_PRC2_ESC": "ESC PRC2 (EZH2/SUZ12)",
        "BIV_ESC": "Bivalent (ESC)",
        "BIV_own": "Bivalent (own)",
        "ID_lineage": "Blood lineage markers",
        "ID_published_42": "Published markers (42)",
        "ID_monocyte_320": "Monocyte markers (320)",
        "CLK_Hannum": "Hannum clock",
        "CLK_Horvath": "Horvath clock",
        "CLK_Horvath1": "Horvath clock",
        "CLK_PhenoAge": "PhenoAge clock",
    }
    by_cat = defaultdict(lambda: {"q": [], "sd": []})
    for r in mb:
        by_cat[r["category"]]["q"].append(abs(float(r["smd_q_ref"])))
        by_cat[r["category"]]["sd"].append(abs(float(r["smd_log_sd_ref"])))
    a_sum = []
    for k, d in by_cat.items():
        a_sum.append((cat_pretty.get(k, k), float(np.median(d["q"])), float(np.max(d["q"])), float(np.max(d["sd"]))))
    a_sum.sort(key=lambda x: x[2], reverse=True)

    b_rows = [
        ("Lineage (full, 8,577)", False, -78.7, 1.7, "identity"),
        ("Lineage-only (5,917)", True, -59.0, -0.1, "identity"),
        ("Polycomb (E029, full)", False, 47.6, -0.8, "polycomb"),
        ("Polycomb-only (18,231)", True, 27.0, 1.5, "polycomb"),
        ("Horvath clock (296)", False, -6.8, 12.2, "clock"),
        ("Clock-only (429)", True, 1.3, 17.0, "clock"),
    ]

    c_rows = [
        ("Lineage (R0)", True, -3.59, -5.36, -1.97, 0.83, 0.15, 1.48),
        ("Lineage (R3)", False, -1.61, -3.15, -0.40, 1.07, 0.54, 1.55),
        ("Lineage (Chip FE)", False, -1.36, -2.89, 0.00, 1.29, 0.58, 1.96),
        ("Biv. mono (R0)", True, -0.49, -1.00, 0.08, 0.69, 0.45, 0.93),
        ("Biv. mono (R3)", False, -0.03, -0.57, 0.52, 0.69, 0.45, 0.93),
        ("Biv. ESC (R0)", True, 0.15, -0.40, 0.71, 1.32, 1.00, 1.64),
        ("Biv. ESC (R3)", False, 0.60, 0.07, 1.13, 1.34, 1.02, 1.66),
        ("Biv. ESC (Chip FE)", False, 0.69, 0.16, 1.22, 1.40, 1.06, 1.74),
    ]

    fig = fig_mm(180.0, 136.0)
    panel_label(fig, "a", 2.0, 2.0, "1:1 matched-control balance (32 cohorts)")
    ax_a = axes_mm(fig, 34.5, 11.5, 53.5, 48.0)
    finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.05, color=COLORS["disp"], lw=0.75, ls="--", zorder=0)
    for i, (lbl, med_q, max_q, max_sd) in enumerate(a_sum):
        ax_a.hlines(i, 0, max_q, color=COLORS["sys"], lw=1.0, alpha=0.55, zorder=2)
        ax_a.plot(med_q, i, "o", ms=3.4, color=COLORS["sys"], zorder=4, label="Median |SMD q|" if i == 0 else None)
        ax_a.plot(max_q, i, "o", ms=3.0, mfc="white", mec=COLORS["sys"], mew=0.75, zorder=4, label="Max |SMD q|" if i == 0 else None)
        ax_a.plot(max_sd, i, "^", ms=3.0, mfc="white", mec=COLORS["disp"], mew=0.75, zorder=4, label="Max |SMD log SD|" if i == 0 else None)
    ax_a.set_yticks(np.arange(len(a_sum)))
    ax_a.set_yticklabels([x[0] for x in a_sum], fontsize=5.9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.002, 0.058)
    ax_a.set_xticks([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax_a.set_xlabel("Absolute standardized mean difference (|SMD|)", fontsize=6.4)
    ax_a.legend(loc="lower right", frameon=False, fontsize=5.9, handletextpad=0.2, borderaxespad=0.25)
    ax_a.text(0.049, 0.3, "0.05\nlimit", fontsize=6.0, color=COLORS["disp"], ha="right", va="top")

    panel_label(fig, "b", 94.5, 2.0, "Mutually exclusive subsets (MESA)")
    ax_b1 = axes_mm(fig, 128.0, 11.5, 23.0, 48.0)
    ax_b2 = axes_mm(fig, 154.0, 11.5, 23.0, 48.0)
    for ax in (ax_b1, ax_b2):
        finish_axis(ax, grid_x=True)
        ax.axvline(0.0, color=COLORS["total"], lw=0.7, ls="--", zorder=0)
    ys_b = np.array([0.0, 0.85, 2.1, 2.95, 4.2, 5.05])
    for i, (grp, is_ex, ds2, dbc, fam) in enumerate(b_rows):
        col = FUNC_FAMILY[fam]
        ax_b1.barh(ys_b[i], ds2, height=0.58, color=col, alpha=0.55 if is_ex else 0.92, edgecolor=col, hatch="///" if is_ex else None, lw=0.6, zorder=3)
        ax_b2.barh(ys_b[i], dbc, height=0.58, color=col, alpha=0.55 if is_ex else 0.92, edgecolor=col, hatch="///" if is_ex else None, lw=0.6, zorder=3)
    ax_b1.set_yticks(ys_b); ax_b1.set_yticklabels([x[0] for x in b_rows], fontsize=6.0); ax_b1.invert_yaxis()
    ax_b1.set_xlim(-92, 60); ax_b1.set_xticks([-80, -40, 0, 40]); ax_b1.set_xlabel(r"$\Delta s^2$ ($10^{-5}$)", fontsize=6.3)
    ax_b2.set_yticks(ys_b); ax_b2.set_yticklabels([]); ax_b2.invert_yaxis()
    ax_b2.set_xlim(-6, 22); ax_b2.set_xticks([0, 10, 20]); ax_b2.set_xlabel(r"$\Delta B_c$ ($10^{-5}$)", fontsize=6.3)
    ax_b2.text(20, 0.2, "Solid: full\nHatch: excl.", fontsize=6.0, color=COLORS["muted"], ha="right", va="top")

    panel_label(fig, "c", 2.0, 70.0, r"Exploratory check: ESC vs monocyte bivalent $H_i$ & $K_i$")
    ax_c = axes_mm(fig, 28.5, 79.5, 59.5, 46.5)
    finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    ys_c = np.array([0.0, 0.85, 1.7, 3.0, 3.85, 5.15, 6.0, 6.85])
    ax_c.axhline(2.35, color=COLORS["grid"], lw=0.8)
    ax_c.axhline(4.5, color=COLORS["grid"], lw=0.8)
    for i, (lbl, is_r0, hs, hlo, hhi, ks, klo, khi) in enumerate(c_rows):
        y = ys_c[i]
        point_ci(ax_c, hs, y - 0.14, hlo, hhi, color=COLORS["ent"], marker="s", ms=3.6, filled=not is_r0, label=r"$H_i$ slope" if i == 1 else None)
        point_ci(ax_c, ks, y + 0.14, klo, khi, color=COLORS["sys"], marker="D", ms=3.4, filled=not is_r0, label=r"$K_i$ slope" if i == 1 else None)
    ax_c.set_yticks(ys_c); ax_c.set_yticklabels([x[0] for x in c_rows], fontsize=6.0); ax_c.invert_yaxis()
    ax_c.set_xlim(-5.8, 2.3); ax_c.set_xticks([-5, -3, -1, 0, 1, 2])
    ax_c.set_xlabel(r"Donor slope ($10^{-3}$ bits/CpG/dec; 95% CI)", fontsize=6.4)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.0, borderaxespad=0.0)
    ax_c.text(-5.6, 5.7, "Biv. ESC R3: +0.60 [0.07, 1.13]\n(R0 null; Type II raw null;\nmatched ctrl +1.62; 17/18 cohorts +)",
              fontsize=5.8, color=COLORS["disp"], va="center", ha="left")

    panel_label(fig, "d", 94.5, 70.0, r"Cross-cohort low-$q$ ($<0.2$) Polycomb & bivalent gain")
    ax_d = axes_mm(fig, 107.0, 79.5, 70.0, 46.5)
    finish_axis(ax_d, grid_y=True)
    ax_d.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    c4_cats = [
        ("PC_ReprPC_own", "Polycomb\n(own)", COLORS["disp"]),
        ("PC_PRC2_ESC", "ESC\nPRC2", "#E69F00"),
        ("BIV_ESC", "Bivalent\n(ESC)", COLORS["reprog"]),
        ("BIV_own", "Bivalent\n(own)", COLORS["old"]),
    ]
    rng = np.random.default_rng(42)
    for xi, (cat, lbl, col) in enumerate(c4_cats):
        sub = [r for r in c4 if r["category"] == cat]
        vals = np.array([float(r["excess_slope"]) * 1e3 for r in sub])
        res = np.array([float(r["ci_low"]) > 0 for r in sub])
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax_d.scatter(xi + jit[res], vals[res], s=14, color=col, alpha=0.85, edgecolors=COLORS["ink"], lw=0.35, zorder=3, label="95% CI > 0" if xi == 0 else None)
        ax_d.scatter(xi + jit[~res], vals[~res], s=14, facecolors="white", edgecolors=col, lw=0.75, zorder=2, label="CI spans 0" if xi == 0 else None)
        ax_d.hlines(float(np.median(vals)), xi - 0.25, xi + 0.25, color=COLORS["ink"], lw=1.5, zorder=4)
        ax_d.text(xi, 4.95, f"{int(res.sum())}/{len(res)} > 0", fontsize=6.0, fontweight="bold", color=col, ha="center", va="top")
    ax_d.set_xlim(-0.55, 3.55); ax_d.set_ylim(-1.6, 5.3)
    ax_d.set_xticks(np.arange(len(c4_cats))); ax_d.set_xticklabels([x[1] for x in c4_cats], fontsize=6.2)
    ax_d.set_ylabel(r"Excess slope ($10^{-3}\,\beta$/decade)", fontsize=6.4)
    ax_d.set_xlabel("Chromatin category (ESC vs own kept separate; 32 pop)", fontsize=6.3)
    ax_d.legend(loc="lower right", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.25)

    save_pdf(fig, "figures/extended_data/Extended_Data_Figure_5.pdf")


# =============================================================================
# 4. Extended Data Figure 6 (cleaned: replace Stream 1/2/3 with dataset names)
# =============================================================================
def build_ed6() -> None:
    loy = read_csv(ROOT / "results/molecular_organization/ITOA_Loyfer_v4_Five_CpG_Slopes.csv")
    ex = json.loads((ROOT / "results/molecular_organization/gse158067_scrrbs_r1/r2_exemplar.json").read_text())
    r1 = read_csv(ROOT / "results/molecular_organization/gse158067_scrrbs_r1/r1_contrasts_own.csv")

    mat_act = np.array(ex["active_block_matrix"])
    mat_prc = np.array(ex["polycomb_block_matrix"])
    ab, pb = ex["active_block"], ex["polycomb_block"]

    def hb(p):
        p = np.asarray(p, dtype=float)
        out = np.zeros_like(p)
        m = (p > 0) & (p < 1)
        out[m] = -(p[m] * np.log2(p[m]) + (1 - p[m]) * np.log2(1 - p[m]))
        return out

    def calc(mat):
        sm = float(hb(mat.mean(0)).sum())
        _, cnts = np.unique(mat, axis=0, return_counts=True)
        pr = cnts / float(len(mat))
        hj = float(-np.sum(pr * np.log2(pr)))
        return hj, sm - hj

    hj_a, tc_a = calc(mat_act)
    hj_p, tc_p = calc(mat_prc)

    loci_rows = [
        ("SGCE (Active, Y)", 1.6394, 3.2415, 4.8808),
        ("SGCE (Active, O)", 1.6028, 3.3830, 4.9859),
        ("B4GALNT1 (PcG, Y)", 4.0778, 0.8797, 4.9575),
        ("B4GALNT1 (PcG, O)", 4.2653, 0.6092, 4.8745),
        ("Active TSS (10-lin.)", 2.1108, 0.9289, 3.0397),
        ("Polycomb (10-lin.)", 2.5249, 0.6236, 3.1485),
    ]
    depth_rows = [
        (32, 3.2415, 0.0000, 0.8797, 0.0000, 0.6891),
        (24, 3.2586, 0.1718, 1.0572, 0.1207, 0.9172),
        (16, 3.2943, 0.2944, 1.3303, 0.1955, 1.2372),
        (8, 3.2250, 0.5684, 1.8195, 0.3237, 1.7827),
    ]

    fig = fig_mm(180.0, 138.0)
    panel_label(fig, "a", 2.0, 2.0, "Single-cell 5-CpG patterns (GSE158067 CD34+ scRRBS)")
    ax_a1 = axes_mm(fig, 13.0, 13.5, 22.0, 44.0)
    ax_a2 = axes_mm(fig, 52.0, 13.5, 22.0, 44.0)
    for ax, mat, title, sub_txt, edge_col in [
        (ax_a1, mat_act, "Active promoter (1_TssA)", f"μ={ab['mean_beta']:.2f}, H_j={hj_a:.2f}, TC={tc_a:.2f}", COLORS["sys"]),
        (ax_a2, mat_prc, "Polycomb (13_ReprPC)", f"μ={pb['mean_beta']:.2f}, H_j={hj_p:.2f}, TC={tc_p:.2f}", COLORS["disp"]),
    ]:
        ax.set_xlim(-0.7, 4.7); ax.set_ylim(-0.7, 14.7)
        for row_i in range(mat.shape[0]):
            ax.plot([0, 4], [row_i, row_i], color="#DDDDDD", lw=0.6, zorder=1)
            for col_j in range(mat.shape[1]):
                st = int(mat[row_i, col_j])
                ax.add_patch(mpatches.Circle((col_j, row_i), 0.34, facecolor=edge_col if st else "white", edgecolor=edge_col, lw=0.7, zorder=3))
        ax.set_aspect("equal", adjustable="box"); ax.invert_yaxis()
        ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["C1", "C2", "C3", "C4", "C5"], fontsize=6.0)
        ax.set_yticks([0, 7, 14]); ax.set_yticklabels(["Cell 1", "Cell 8", "Cell 15"], fontsize=6.0)
        finish_axis(ax); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
        ax.set_title(title, fontsize=6.4, color=edge_col, fontweight="bold", pad=2.5)
        ax.set_xlabel(sub_txt, fontsize=6.0, color=COLORS["muted"], labelpad=2)
    ax_a2.set_yticklabels([])

    panel_label(fig, "b", 93.0, 2.0, r"Loyfer WGBS (GSE186458): cross-sectional ($\Sigma H_j = H_j + \mathrm{TC}$)")
    ax_b = axes_mm(fig, 127.0, 13.0, 50.0, 45.5)
    finish_axis(ax_b, grid_x=True)
    ys_b = np.array([0.0, 0.9, 1.9, 2.8, 4.1, 5.0])
    ax_b.axhline(3.45, color=COLORS["grid"], lw=0.8)
    for i, (loc, hj, tc, sm) in enumerate(loci_rows):
        y = ys_b[i]
        ax_b.barh(y, hj, height=0.62, color=COLORS["ent"], label=r"Joint entropy $H_{\mathrm{joint}}$" if i == 0 else None, zorder=3)
        ax_b.barh(y, tc, left=hj, height=0.62, color=COLORS["sys"], label="Total correlation TC" if i == 0 else None, zorder=3)
        ax_b.text(sm + 0.08, y, f"{sm:.2f}", fontsize=6.0, color=COLORS["total"], va="center")
    ax_b.set_yticks(ys_b); ax_b.set_yticklabels([x[0] for x in loci_rows], fontsize=6.0); ax_b.invert_yaxis()
    ax_b.set_xlim(0, 5.75); ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_xlabel("Bits per 5-CpG block (45 WGBS samples)", fontsize=6.4)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False, fontsize=6.0, borderaxespad=0.0)
    ax_b.text(5.65, 4.55, "Cross-sect.:\n+0.41 H_j,\n−0.31 TC\nP=0.002", fontsize=6.0, color=COLORS["muted"], ha="right", va="center")

    panel_label(fig, "c", 2.0, 69.0, "Loyfer WGBS (GSE186458): age slopes across 10 lineages")
    ax_c = axes_mm(fig, 36.5, 79.0, 52.0, 48.0)
    finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    loy_s = sorted(loy, key=lambda r: float(r["polycomb_minus_active_slope_bits_per_block_per_decade"]), reverse=True)
    short_ct = {
        "Liver-Hepatocytes": "Liver-Hep. (batch*)", "Blood-T-Eff-CD8": "Blood CD8+ T eff.",
        "Blood-T-CenMem-CD4": "Blood CD4+ T CM", "Blood-T-EffMem-CD4": "Blood CD4+ T EM",
        "Heart-Fibroblasts": "Heart fibroblasts", "WBC": "WBC (n=12)",
        "Oligodendrocytes": "Oligodendrocytes", "Lung-Alveolar-Epithelium": "Lung alv. epith.",
        "Cortex-Neuron": "Cortex neuron", "Lung-Alveolar-Endothelium": "Lung alv. endoth.",
    }
    for i, r in enumerate(loy_s):
        p_sl = float(r["polycomb_slope_bits_per_block_per_decade"])
        a_sl = float(r["active_promoter_slope_bits_per_block_per_decade"])
        is_liv = (r["lab_batch_age_confounded"].strip().lower() == "true")
        ax_c.hlines(i, min(a_sl, p_sl), max(a_sl, p_sl), color="#CCCCCC", lw=1.2, zorder=2)
        ax_c.plot(a_sl, i, "s", ms=3.5, mfc="white" if is_liv else COLORS["sys"], mec=COLORS["sys"], mew=0.8, zorder=3, label="Active (1_TssA)" if i == 1 else None)
        ax_c.plot(p_sl, i, "o", ms=3.8, mfc="white" if is_liv else COLORS["disp"], mec=COLORS["disp"], mew=0.8, zorder=4, label="Polycomb (13_ReprPC)" if i == 1 else None)
    ax_c.set_yticks(np.arange(len(loy_s))); ax_c.set_yticklabels([short_ct.get(r["cell_type"], r["cell_type"]) for r in loy_s], fontsize=6.0); ax_c.invert_yaxis()
    ax_c.set_xlim(-0.035, 0.105); ax_c.set_xticks([-0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax_c.set_xlabel(r"$H_{\mathrm{joint}}$ age slope (bits/block/decade)", fontsize=6.4)
    ax_c.legend(loc="lower right", frameon=False, fontsize=6.0, borderaxespad=0.25)
    ax_c.text(0.102, 1.8, "H_j: 10/10 PcG>Act\n(P=0.002; 7/7 P=0.016)\nTC age slope: P=0.92\n(loss not established)",
              fontsize=6.0, color=COLORS["disp"], ha="right", va="top", linespacing=1.12)

    panel_label(fig, "d", 93.0, 69.0, "WGBS depth check & GSE158067 scRRBS validation")
    ax_d1 = axes_mm(fig, 105.0, 79.0, 32.0, 48.0)
    ax_d2 = axes_mm(fig, 152.5, 79.0, 25.0, 48.0)
    finish_axis(ax_d1, grid_y=True); finish_axis(ax_d2, grid_y=True)
    ds = [x[0] for x in depth_rows]
    ax_d1.errorbar(ds, [x[1] for x in depth_rows], yerr=[x[2] for x in depth_rows], fmt="o-", color=COLORS["sys"], lw=1.25, ms=3.8, capsize=2, label="SGCE (1_TssA)")
    ax_d1.errorbar(ds, [x[3] for x in depth_rows], yerr=[x[4] for x in depth_rows], fmt="s-", color=COLORS["disp"], lw=1.25, ms=3.8, capsize=2, label="B4GALNT1 (PRC2)")
    ax_d1.plot(ds, [x[5] for x in depth_rows], "^:", color=COLORS["ctrl"], lw=1.0, ms=3.4, label="Indep. null")
    ax_d1.invert_xaxis(); ax_d1.set_xticks([32, 24, 16, 8]); ax_d1.set_ylim(0, 4.1)
    ax_d1.set_xlabel("WGBS reads / block", fontsize=6.3); ax_d1.set_ylabel("Total correlation TC (bits)", fontsize=6.3)
    ax_d1.set_title("Loyfer WGBS depth", fontsize=6.2, pad=2)
    ax_d1.legend(loc="lower left", frameon=False, fontsize=6.0, handlelength=1.3, borderaxespad=0.2)

    ax_d2.axhline(0.0, color=COLORS["total"], lw=0.7, ls="--", zorder=0)
    sub_r1 = {r["quantity"]: r for r in r1 if r["contrast"] == "ReprPC_minus_1_TssA" and r["estimator"] == "grassberger"}
    for xi, (qkey, col) in enumerate([("H_joint", COLORS["ent"]), ("S_marg", COLORS["total"]), ("TC", COLORS["sys"])]):
        row = sub_r1[qkey]
        point_ci(ax_d2, float(row["diff"]), xi, float(row["ci_low"]), float(row["ci_high"]), color=col, marker="D", horizontal=False, ms=4.0)
    ax_d2.set_xlim(-0.55, 2.55); ax_d2.set_ylim(-0.6, 3.0)
    ax_d2.set_xticks([0, 1, 2]); ax_d2.set_xticklabels([r"$\Delta H_j$", r"$\Delta\Sigma H$", r"$\Delta$TC"], fontsize=6.0)
    ax_d2.set_ylabel("scRRBS ReprPC − TssA (bits)", fontsize=6.2, labelpad=1)
    ax_d2.set_title("GSE158067 scRRBS", fontsize=6.2, pad=2)
    ax_d2.text(0.0, 2.65, "P=0.026", fontsize=6.0, color=COLORS["ent"], fontweight="bold", ha="center")

    save_pdf(fig, "figures/extended_data/Extended_Data_Figure_6.pdf")


# =============================================================================
# 5. Supplementary Figure S2 (cleaned: remove "Moved from Main Figure 3.")
# =============================================================================
def build_s2() -> None:
    rows = read_csv(ROOT / "results/directional/tcell_axis_projection_e4.csv")
    m_map = {r["label"]: r for r in rows}
    order = [
        ("naive->memory", "CD4 Naive → Memory (GSE131989)", COLORS["sys"], True),
        ("memory->naive", "CD4 Memory → Naive (GSE131989)", COLORS["ent"], True),
        ("CD4->CD8 (control)", "CD4 → CD8 T-cell (GSE87640, n=19)*", "#7E57C2", False),
        ("CD4Nv->B (control)", "CD4 Naive → B cell (ctrl)", COLORS["ctrl"], False),
        ("CD4Nv->mono (control)", "CD4 Naive → Monocyte (ctrl)", COLORS["ctrl"], False),
        ("CD4Mem->B (control)", "CD4 Memory → B cell (ctrl)", COLORS["ctrl"], False),
        ("B->CD4Mem (control)", "B cell → CD4 Memory (ctrl)", COLORS["ctrl"], False),
        ("CD4->mono (control)", "CD4 → Monocyte (ctrl, GSE87640)", COLORS["ctrl"], False),
        ("neuron->glia (control)", "Neuron → Glia (GSE279509, ctrl)", COLORS["young"], False),
        ("glia->neuron (control)", "Glia → Neuron (GSE279509, ctrl)", COLORS["young"], False),
    ]
    ys = np.array([0.0, 0.9, 2.0, 3.2, 4.05, 4.9, 5.75, 6.6, 7.8, 8.65])
    fig = fig_mm(180.0, 114.0)

    panel_label(fig, "a", 2.0, 2.0, r"Systematic aging ($B_c$) projected onto lineage axes")
    ax_a = axes_mm(fig, 52.0, 11.5, 42.0, 84.0)
    finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    for hy in (1.45, 2.6, 7.2):
        ax_a.axhline(hy, color=COLORS["grid"], lw=0.7)
    for i, (k, lbl, col, is_p) in enumerate(order):
        r = m_map[k]
        v = float(r["frac_B"]) * 100.0
        sgn = "+" if float(r["sign_proj"]) > 0 else "−"
        ax_a.barh(ys[i], v, height=0.62, color=col, alpha=0.88 if is_p else 0.72, zorder=3)
        ax_a.text(max(v, 0.0) + 1.1, ys[i], f"{v:+.1f}% ({sgn})", fontsize=6.0, color=col if v >= 0 else COLORS["muted"],
                  fontweight="bold" if is_p else "normal", va="center", ha="left")
    ax_a.set_yticks(ys); ax_a.set_yticklabels([x[1] for x in order], fontsize=6.0); ax_a.invert_yaxis()
    ax_a.set_xlim(-9.0, 66.0); ax_a.set_xticks([0, 20, 40, 60]); ax_a.set_xlabel(r"% of $B_c$ on axis (sign)", fontsize=6.3)

    panel_label(fig, "b", 97.5, 2.0, r"Old dispersion ($N_{\mathrm{old}}$) on axis")
    ax_b = axes_mm(fig, 99.5, 11.5, 36.5, 84.0)
    finish_axis(ax_b, grid_x=True)
    for hy in (1.45, 2.6, 7.2):
        ax_b.axhline(hy, color=COLORS["grid"], lw=0.7)
    for i, (k, lbl, col, is_p) in enumerate(order):
        v = float(m_map[k]["frac_N"]) * 100.0
        ax_b.barh(ys[i], v, height=0.62, color=col, alpha=0.88 if is_p else 0.72, zorder=3)
        ax_b.text(v + 0.35, ys[i], f"{v:.1f}%", fontsize=6.0, color=col, fontweight="bold" if is_p else "normal", va="center", ha="left")
    ax_b.set_yticks(ys); ax_b.set_yticklabels([]); ax_b.invert_yaxis()
    ax_b.set_xlim(0, 16.5); ax_b.set_xticks([0, 5, 10, 15]); ax_b.set_xlabel(r"% of $N_{\mathrm{old}}$ on axis", fontsize=6.3)

    panel_label(fig, "c", 139.0, 2.0, "Enrichment vs random axis")
    ax_c = axes_mm(fig, 141.0, 11.5, 36.5, 84.0)
    finish_axis(ax_c, grid_x=True); ax_c.set_xscale("log")
    for hy in (1.45, 2.6, 7.2):
        ax_c.axhline(hy, color=COLORS["grid"], lw=0.7)
    for i, (k, lbl, col, is_p) in enumerate(order):
        v = float(m_map[k]["enrich_N"])
        ax_c.plot([1.0, v], [ys[i], ys[i]], color=col, lw=1.1, alpha=0.7, zorder=2)
        ax_c.plot(v, ys[i], "o", ms=4.2, color=col, zorder=3)
    ax_c.axvline(1.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)
    ax_c.set_yticks(ys); ax_c.set_yticklabels([]); ax_c.invert_yaxis()
    ax_c.set_xlim(0.6, 1.5e5); ax_c.set_xticks([1, 1e2, 1e4]); ax_c.set_xticklabels(["1×", r"$10^2\times$", r"$10^4\times$"], fontsize=6.0)
    ax_c.set_xlabel("Variance enrichment (log)", fontsize=6.3)

    text_mm(fig, 2.0, 105.5, "Sign (+) = shift toward partner mean; (−) = away. Isotropic random-axis baseline: ~0.00002% of B_c.",
            fontsize=6.0, color=COLORS["muted"], style="italic")
    text_mm(fig, 2.0, 109.5, "*GSE87640 CD4→CD8 (n=19 old) shares T-cell covariance; geometric projection does not establish clonal fate conversion.",
            fontsize=6.0, color=COLORS["muted"], style="italic")

    save_pdf(fig, "figures/supplementary/Supplementary_Figure_S2.pdf")


# =============================================================================
# 6. Supplementary Figure S4 (clean 3-panel ex-S6, dataset-status panel removed)
# =============================================================================
def build_s4() -> None:
    g165 = read_csv(ROOT / "final_validation/validated_results/gse165179_and_adversarial_math/gse165179_reproduced_16rows.csv")
    g156_txt = (ROOT / "results/reprogramming/cross_dataset_bulk_tissue/GSE156557_SUMMARY.md").read_text()
    pat = re.compile(r"^- (Liver|Pancreas|Spleen), (MSE|JSD): age change ([\-0-9.e+]+); treated minus old ([\-0-9.e+]+) \(95% CI ([\-0-9.e+]+), ([\-0-9.e+]+)\)")
    g156 = []
    for line in g156_txt.splitlines():
        m = pat.match(line.strip())
        if m:
            g156.append((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6))))

    fig = fig_mm(180.0, 82.0)
    specs_a = [
        ("recovered", "successful_vs_mock", COLORS["reprog"], "D", "-", -0.22, "Recovered: succ. vs mock"),
        ("recovered", "successful_vs_failed", COLORS["old"], "s", "--", -0.07, "Recovered: succ. vs failed"),
        ("intermediate", "successful_vs_mock", COLORS["sys"], "o", "-", 0.08, "Interm.: succ. vs mock"),
        ("intermediate", "successful_vs_failed", COLORS["ent"], "^", "--", 0.22, "Interm.: succ. vs failed"),
    ]

    # Panel a
    panel_label(fig, "a", 1.5, 2.0, "GSE165179: adult-ref. departure")
    ax_a = axes_mm(fig, 13.0, 12.0, 44.5, 53.0)
    finish_axis(ax_a, grid_y=True)
    ax_a.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    for stg, cmp_, col, mk, ls, xoff, lbl in specs_a:
        sub = sorted([r for r in g165 if r["stage"] == stg and r["comparison"] == cmp_], key=lambda r: float(r["days"]))
        xs = np.array([float(r["days"]) for r in sub]) + xoff
        ys = np.array([float(r["mean_delta_D"]) * 1e3 for r in sub])
        ylo = ys - np.array([float(r["donor_min_D"]) * 1e3 for r in sub])
        yhi = np.array([float(r["donor_max_D"]) * 1e3 for r in sub]) - ys
        ax_a.errorbar(xs, ys, yerr=[ylo, yhi], fmt=mk + ls, color=col, ms=3.5, lw=1.1, elinewidth=0.85, capsize=1.8, label=lbl, zorder=3)
    ax_a.set_xlim(9.0, 18.0); ax_a.set_ylim(-1.0, 30.5)
    ax_a.set_xticks([10, 13, 15, 17]); ax_a.set_xticklabels(["10 d", "13 d", "15 d", "17 d"], fontsize=6.0)
    ax_a.set_yticks([0, 10, 20, 30])
    ax_a.set_xlabel("OSKM duration (donor range)", fontsize=6.2)
    ax_a.set_ylabel(r"$\Delta$ adult-ref. $D$ ($10^{-3}\,\beta^2$)", fontsize=6.2)
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.6, handlelength=1.2, borderaxespad=0.15)
    ax_a.text(17.7, 0.8, "9/9 rec. > mock\n(adult anchor)", fontsize=5.7, color=COLORS["muted"], ha="right", va="bottom")

    # Panel b
    panel_label(fig, "b", 61.5, 2.0, "GSE165179: departure vs entropy")
    ax_b = axes_mm(fig, 74.5, 12.0, 44.5, 53.0)
    finish_axis(ax_b, grid_x=True, grid_y=True)
    ax_b.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_b.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    for stg, cmp_, col, mk, ls, _, lbl in specs_a:
        sub = sorted([r for r in g165 if r["stage"] == stg and r["comparison"] == cmp_], key=lambda r: float(r["days"]))
        ax_b.plot([float(r["mean_delta_D"]) * 1e3 for r in sub], [float(r["mean_delta_H"]) * 1e3 for r in sub],
                  color=col, ls=ls, lw=1.1, marker=mk, ms=3.6, zorder=3)
        r17 = [r for r in sub if int(r["days"]) == 17][0]
        if cmp_ == "successful_vs_mock":
            dy = 5.5 if stg == "intermediate" else -6.5
            ax_b.text(float(r17["mean_delta_D"]) * 1e3, float(r17["mean_delta_H"]) * 1e3 + dy,
                      "Interm. 17d" if stg == "intermediate" else "Recov. 17d", fontsize=5.7, color=col, fontweight="bold", ha="center", va="center")
    ax_b.set_xlim(0, 27); ax_b.set_ylim(-84, 48)
    ax_b.set_xticks([0, 10, 20]); ax_b.set_yticks([-75, -50, -25, 0, 25])
    ax_b.set_xlabel(r"$\Delta$ adult-ref. $D$ ($10^{-3}\,\beta^2$)", fontsize=6.2)
    ax_b.set_ylabel(r"$\Delta$ entropy $H$ ($10^{-3}$ bits)", fontsize=6.2)
    ax_b.text(26.2, -10.0, "Opposite signs in\n8/9 rec. vs mock", fontsize=5.7, color=COLORS["reprog"], fontweight="bold", ha="right", va="top")

    # Panel c
    panel_label(fig, "c", 122.5, 2.0, "GSE156557 mouse OSKM (all CIs span 0)")
    ax_c = axes_mm(fig, 141.5, 12.0, 36.5, 53.0)
    finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    ys_c = np.array([0.0, 0.85, 2.0, 2.85, 4.0, 4.85])
    ax_c.axhline(1.42, color=COLORS["grid"], lw=0.7); ax_c.axhline(3.42, color=COLORS["grid"], lw=0.7)
    for i, (tis, met, age_c, osk_c, lo, hi) in enumerate(g156):
        col = COLORS["sys"] if met == "MSE" else COLORS["reprog"]
        point_ci(ax_c, osk_c * 1e3, ys_c[i], lo * 1e3, hi * 1e3, color=col, marker="o" if met == "MSE" else "D", ms=3.4, filled=False)
        ax_c.plot(age_c * 1e3, ys_c[i], "x", color=COLORS["old"], ms=3.8, mew=1.0, zorder=4)
    ax_c.plot([], [], "o", color=COLORS["sys"], mfc="white", ms=3.3, label="OSKM − Old (MSE)")
    ax_c.plot([], [], "D", color=COLORS["reprog"], mfc="white", ms=3.3, label="OSKM − Old (JSD)")
    ax_c.plot([], [], "x", color=COLORS["old"], ms=3.8, mew=1.0, label="Age (54w − 13w)")
    ax_c.set_yticks(ys_c); ax_c.set_yticklabels([f"{x[0] if x[0] != 'Pancreas' else 'Pancr.'}: {x[1]}" for x in g156], fontsize=5.8); ax_c.invert_yaxis()
    ax_c.set_xlim(-13.0, 7.5); ax_c.set_xticks([-10, -5, 0, 5])
    ax_c.set_xlabel(r"Bulk contrast ($\times 10^{-3}$; 95% CI)", fontsize=6.1)
    ax_c.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), frameon=True, facecolor="white", edgecolor="none", fontsize=5.5, handletextpad=0.15, borderaxespad=0.15)

    text_mm(fig, 1.5, 76.5, "GSE165179 (n=3 adult donors) anchors departure to each donor's starting adult fibroblast profile (no young reference); GSE156557 (n=14 mice/tissue) shows null bulk-tissue contrasts.",
            fontsize=5.8, color=COLORS["muted"], style="italic")

    save_pdf(fig, "figures/supplementary/Supplementary_Figure_S4.pdf")


# =============================================================================
# 7. Supplementary Figure S5 (cleaned ex-S7: no Claim I4/Locked/Guardrail; fixed panel b)
# =============================================================================
def build_s5() -> None:
    id_res = json.loads((ROOT / "results/functional_architecture/identity_fidelity_320_results.json").read_text())
    key_rows = id_res["key"]
    mesa16 = read_csv(ROOT / "results/functional_architecture/mesa_16_categories_matched_contrasts.csv")
    i4_all = read_csv(ROOT / "results/functional_architecture/replication_i4_residual_dispersion_all_cohorts.csv")
    i4_id = [r for r in i4_all if r["category"] == "ID_lineage"]

    key_map = {(r["model"], r["outcome"]): r for r in key_rows}
    m16 = {r["category"]: r for r in mesa16}

    fig = fig_mm(180.0, 144.0)
    panel_label(fig, "a", 2.0, 2.0, "MESA 320 monocyte lineage sites: chromatin matching")
    ax_a = axes_mm(fig, 36.0, 11.5, 51.5, 49.0)
    finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_a.axvspan(-2.69, 2.69, color="#F3F4F6", zorder=0)
    a_specs = [
        ("primary_full", "E", "Primary full: E (unmatched chr.)", COLORS["sys"], "o"),
        ("primary_full", "E_chromatin", "Primary full: E (chrom.-matched)", COLORS["disp"], "D"),
        ("primary_full_reference_resampled", "E", "Ref.-resampled: E", COLORS["sys"], "s"),
        ("no_chip", "E", "No-chip adj.: E", COLORS["ent"], "o"),
        ("no_chip", "E_chromatin", "No-chip: E (chrom.-matched)", COLORS["disp"], "D"),
        ("unadjusted", "E", "Unadjusted: E", COLORS["ctrl"], "o"),
        ("unadjusted", "E_chromatin", "Unadj.: E (chrom.-matched)", COLORS["disp"], "D"),
        ("usable_chips_full", "E_chromatin", "Usable chips (n=682): E chrom.", COLORS["disp"], "D"),
    ]
    for i, (mod, out, lbl, col, mk) in enumerate(a_specs):
        r = key_map[(mod, out)]
        point_ci(ax_a, float(r["estimate"]) * 1e4, i, float(r["ci_low"]) * 1e4, float(r["ci_high"]) * 1e4,
                 color=col, marker=mk, ms=3.4, filled=bool(r["ci_excludes_zero"]))
    ax_a.set_yticks(np.arange(len(a_specs))); ax_a.set_yticklabels([x[2] for x in a_specs], fontsize=6.0); ax_a.invert_yaxis()
    ax_a.set_xlim(-9.8, 8.2); ax_a.set_xticks([-8, -4, 0, 4, 8])
    ax_a.set_xlabel(r"Excess departure slope $E$ ($10^{-4}\,\beta^2$/dec; 95% CI)", fontsize=6.1)
    ax_a.text(7.8, 0.2, "Shaded: ±Δ\n" + r"($\pm 2.7\times 10^{-4}$)", fontsize=5.9, color=COLORS["muted"], ha="right", va="top")

    panel_label(fig, "b", 93.0, 2.0, "MESA signed monocyte-marker shift (±0.67 pp margin)")
    ax_b = axes_mm(fig, 127.0, 11.5, 50.5, 49.0)
    finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_b.axvspan(-0.671, 0.671, color="#EEF6FA", zorder=0)
    b_specs = [
        ("primary_full", "S_id", "Primary: S_id (320 sites)", COLORS["sys"]),
        ("primary_full", "S_control", "Primary: S_control", COLORS["ctrl"]),
        ("primary_full", "S_diff", "Primary: S_id − S_ctrl", COLORS["disp"]),
        ("no_chip", "S_id", "No-chip: S_id", COLORS["sys"]),
        ("unadjusted", "S_id", "Unadjusted: S_id", COLORS["ent"]),
        ("usable_chips_full", "S_id", "Usable chips: S_id", COLORS["sys"]),
    ]
    for i, (mod, out, lbl, col) in enumerate(b_specs):
        r = key_map[(mod, out)]
        point_ci(ax_b, float(r["estimate"]) * 100, i, float(r["ci_low"]) * 100, float(r["ci_high"]) * 100,
                 color=col, marker="o", ms=3.5, filled=bool(r["ci_excludes_zero"]))
    ax_b.set_yticks(np.arange(len(b_specs))); ax_b.set_yticklabels([x[2] for x in b_specs], fontsize=6.0); ax_b.invert_yaxis()
    ax_b.set_xlim(-0.82, 0.42); ax_b.set_xticks([-0.67, -0.3, 0.0, 0.3]); ax_b.set_xticklabels(["−0.67", "−0.3", "0.0", "+0.3"], fontsize=6.0)
    ax_b.set_xlabel("Signed atlas shift (pp / decade; 95% CI)", fontsize=6.2)
    # Placed in clean upper-right space with zero overlap!
    ax_b.text(0.40, 0.15, "Shaded:\n±0.67 pp\nequiv.", fontsize=5.8, color=COLORS["sys"], ha="right", va="top", linespacing=1.1)

    panel_label(fig, "c", 2.0, 71.0, "MESA: lineage-marker panels vs chromatin classes")
    ax_c = axes_mm(fig, 31.5, 81.0, 56.0, 50.0)
    finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    c_cats = [
        ("Identity_published_Loyfer", "Published markers (42)"),
        ("Identity_locked_Loyfer", "Lineage panel (8,577)"),
        ("Active_TSS", "Active TSS"),
        ("Enhancer_H3K4me1", "Enhancers (H3K4me1)"),
        ("Bivalent_ESC", "Bivalent ESC (38.3k)"),
        ("ReprPC_E029", "Polycomb ReprPC"),
        ("Horvath_clock", "Horvath clock (296)"),
        ("PhenoAge_clock", "PhenoAge clock (433)"),
    ]
    for i, (cid, lbl) in enumerate(c_cats):
        r = m16[cid]
        point_ci(ax_c, float(r["delta_s2_R0_1e5"]), i - 0.14, float(r["delta_s2_R0_lo"]), float(r["delta_s2_R0_hi"]), color=COLORS["disp"], marker="o", ms=3.2)
        point_ci(ax_c, float(r["delta_Bc_R0_1e5"]), i + 0.14, float(r["delta_Bc_R0_lo"]), float(r["delta_Bc_R0_hi"]), color=COLORS["sys"], marker="s", ms=3.0)
    ax_c.plot([], [], "o", color=COLORS["disp"], ms=3.5, label=r"Excess $\Delta s^2$")
    ax_c.plot([], [], "s", color=COLORS["sys"], ms=3.3, label=r"Excess $\Delta B_c$")
    ax_c.set_yticks(np.arange(len(c_cats))); ax_c.set_yticklabels([x[1] for x in c_cats], fontsize=6.0); ax_c.invert_yaxis()
    ax_c.set_xlim(-124, 68); ax_c.set_xticks([-100, -50, 0, 50])
    ax_c.set_xlabel(r"Matched excess vs controls ($10^{-5}\,\beta^2$; 95% CI)", fontsize=6.1)
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)

    panel_label(fig, "d", 93.0, 71.0, "Cross-cohort lineage-marker excess dispersion")
    ax_d = axes_mm(fig, 127.0, 81.0, 50.5, 50.0)
    finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)

    def nice_pop(r):
        s, p = r["study_id"], r["population_dir"]
        gse = s.split("_")[0].upper()
        if gse == "GSE56046":
            return "MESA CD14+ (disc.)", COLORS["disp"]
        cell = p if p != "primary" else s.split("_")[1].upper()
        col = COLORS["disp"] if "CD14" in cell.upper() else (COLORS["reprog"] if "CD19" in cell.upper() else COLORS["sys"])
        return f"{gse} {cell} ({int(r['n_probes'])})", col

    i4_sorted = sorted(i4_id, key=lambda r: (0 if ("cd14" in r["study_id"] or r["population_dir"] == "CD14") else 1, float(r["estimate"])))
    d_lbls = []
    for i, r in enumerate(i4_sorted):
        lbl, col = nice_pop(r)
        d_lbls.append(lbl)
        est, lo, hi = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])
        point_ci(ax_d, est, i, max(lo, -1.65), min(hi, 1.55), color=col, marker="o", ms=3.1, filled=(lo > 0 or hi < 0))
    ax_d.axhline(3.5, color=COLORS["grid"], lw=0.7)
    ax_d.set_yticks(np.arange(len(i4_sorted))); ax_d.set_yticklabels(d_lbls, fontsize=6.0); ax_d.invert_yaxis()
    ax_d.set_xlim(-1.7, 1.6); ax_d.set_xticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    ax_d.set_xlabel("Lineage-marker excess disp. slope (dB/dec; 95% CI)", fontsize=6.1)

    text_mm(fig, 2.0, 139.0, "Reduced dispersion or small shifts at lineage-associated CpGs do not establish preservation of cellular identity without independent functional evidence.",
            fontsize=5.9, color=COLORS["muted"], style="italic")

    save_pdf(fig, "figures/supplementary/Supplementary_Figure_S5.pdf")


# =============================================================================
# 8. Supplementary Figure S6 (cleaned ex-S8: clean academic precision labels)
# =============================================================================
def build_s6() -> None:
    s4_cal = read_csv(ROOT / "manuscript/supplementary/tables/handover/table_S4_mesa_benchmark_calibration.csv")
    syn = read_csv(ROOT / "results/simulations/framework_synthetic_validation.csv")
    syn_map = {r["check"]: float(r["value"]) for r in syn}

    s03_models = {
        ("cpg_subset", "A0"): 0.1999, ("cpg_subset", "A"): 0.1956, ("cpg_subset", "B0"): 0.2213, ("cpg_subset", "B"): 0.1213,
        ("cpg_subset", "C0"): 0.1057, ("cpg_subset", "C"): 0.0694, ("cpg_subset", "D0"): 0.0577, ("cpg_subset", "D"): 0.0293,
        ("category_x_stratum", "A0"): 0.0492, ("category_x_stratum", "A"): 0.0492, ("category_x_stratum", "B0"): 0.4098, ("category_x_stratum", "B"): 0.1803,
        ("category_x_stratum", "C0"): 0.1639, ("category_x_stratum", "C"): 0.0984, ("category_x_stratum", "D0"): 0.0492, ("category_x_stratum", "D"): 0.0000,
    }

    df_res = [
        ("D = B + N (MESA 360k)", 1.665e-16, True),
        ("KL decomposition (MESA)", 9.595e-15, True),
        ("Entropy chain (MESA)", 9.502e-15, True),
        ("I(M;S) vs mixture KL", 9.502e-15, True),
        ("Weighted vs unweighted R0", 4.330e-15, True),
        ("Direct vs matrix regression", 4.052e-15, True),
        ("Inconsist. clip (eps=1e-6)", 1.539e-05, False),
        ("Inconsist. clip (eps=1e-3)", 8.077e-03, False),
        ("Inconsist. clip (eps=1e-2)", 5.635e-02, False),
    ]

    fig = fig_mm(180.0, 142.0)
    panel_label(fig, "a", 2.0, 2.0, r"MESA benchmark SE-ratio calibration ($\kappa = \mathrm{SE}_{\mathrm{obs}}/\mathrm{SE}_{\mathrm{pred}}$)")
    ax_a = axes_mm(fig, 25.0, 11.5, 62.5, 49.0)
    finish_axis(ax_a, grid_x=True)
    ax_a.axvline(1.0, color=COLORS["total"], lw=0.8, ls="--", zorder=0)
    ax_a.axvspan(0.5, 1.25, color="#F3F4F6", zorder=0)
    regs_a = ["All", "Active_TSS", "Bivalent", "PRC2_Strong", "Transcribed", "Het_Quies", "Other"]
    reg_lbls = ["All CpGs", "Active TSS", "Bivalent", "PRC2 Strong", "Transcribed", "Het./Quies.", "Other"]
    ys_a = np.arange(len(regs_a))
    cal_map = {(r["group"], r["metric"], r["region"]): float(r["kappa"]) for r in s4_cal}
    for grp, met, col, mk, yoff, lbl in [
        ("controls", "directional_rate", COLORS["sys"], "o", -0.18, "Ctrl (n=23): Dir. rate"),
        ("controls", "spread_trend", COLORS["disp"], "s", -0.06, "Ctrl (n=23): Spread"),
        ("ra", "directional_rate", COLORS["ent"], "^", 0.06, "RA (n=36): Dir. rate"),
        ("ra", "spread_trend", COLORS["reprog"], "D", 0.18, "RA (n=36): Spread"),
    ]:
        ax_a.scatter([cal_map[(grp, met, rg)] for rg in regs_a], ys_a + yoff, s=22, color=col, marker=mk, alpha=0.9, label=lbl, zorder=3)
    ax_a.set_yticks(ys_a); ax_a.set_yticklabels(reg_lbls, fontsize=6.1); ax_a.invert_yaxis()
    ax_a.set_xlim(0.30, 1.40); ax_a.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax_a.set_xlabel(r"Calibration factor $\kappa$ (1.0 = exact prediction)", fontsize=6.3)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", fontsize=5.9, handletextpad=0.15, borderaxespad=0.15)

    panel_label(fig, "b", 93.0, 2.0, "Finite-sample bias in total correlation (true TC = 0)")
    ax_b = axes_mm(fig, 106.0, 11.5, 71.0, 49.0)
    finish_axis(ax_b, grid_y=True)
    ax_b.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=0)
    ns = [8, 16, 32, 64]
    for p_val, col, lbl_p in [(0.5, COLORS["disp"], "p = 0.5"), (0.1, COLORS["sys"], "p = 0.1")]:
        pi_v = [syn_map[f"TC independent sites, n={n}, p={p_val}: mean plug-in"] for n in ns]
        mm_v = [syn_map[f"TC independent sites, n={n}, p={p_val}: mean Miller-Madow"] for n in ns]
        ax_b.plot(ns, pi_v, "o-", color=col, lw=1.3, ms=4.0, label=f"Plug-in ({lbl_p})", zorder=3)
        ax_b.plot(ns, mm_v, "s--", color=col, lw=1.1, ms=3.5, mfc="white", label=f"Miller–Madow ({lbl_p})", zorder=3)
    ax_b.set_xscale("log", base=2); ax_b.set_xticks(ns); ax_b.set_xticklabels(["8", "16", "32", "64"], fontsize=6.2)
    ax_b.set_ylim(-0.08, 1.95); ax_b.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_b.set_xlabel("Fragments / cells per locus (n; log2 scale)", fontsize=6.3)
    ax_b.set_ylabel("Estimated total correlation (bits)", fontsize=6.3)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.2)
    ax_b.text(62.0, 1.20, "Independent sites (true TC = 0):\nrequires matched n & Grassberger", fontsize=6.0, color=COLORS["muted"], ha="right", va="top")

    panel_label(fig, "c", 2.0, 71.5, "Cross-sectional non-identifiability: linear vs decay models")
    ax_c = axes_mm(fig, 14.5, 84.5, 73.0, 45.0)
    finish_axis(ax_c, grid_y=True)
    mods = ["A0", "A", "B0", "B", "C0", "C", "D0", "D"]
    xs_c = np.arange(len(mods)); w_c = 0.34
    ax_c.bar(xs_c - w_c / 2, [s03_models[("cpg_subset", m)] * 100 for m in mods], width=w_c, color=COLORS["sys"], label="Per-CpG CV best (%)", zorder=3)
    ax_c.bar(xs_c + w_c / 2, [s03_models[("category_x_stratum", m)] * 100 for m in mods], width=w_c, color=COLORS["disp"], label="Category×stratum CV best (%)", zorder=3)
    ax_c.axvline(3.5, color=COLORS["total"], lw=0.75, ls=":", zorder=1)
    ax_c.text(1.5, 45.0, "Constant / Linear\n(A0–B)", fontsize=6.0, color=COLORS["ink"], ha="center", va="top")
    ax_c.text(5.5, 45.0, "Exponential decay\n(C0–D)", fontsize=6.0, color=COLORS["muted"], ha="center", va="top")
    ax_c.text(7.35, 31.0, "0.0% BH-sig curvature;\n63.5% D-rates hit\ngrid boundary", fontsize=6.0, color=COLORS["old"], fontweight="bold", ha="right", va="top")
    ax_c.set_xticks(xs_c); ax_c.set_xticklabels(mods, fontsize=6.2); ax_c.set_ylim(0, 48); ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.set_xlabel("Model family (MESA cross-sectional trajectories)", fontsize=6.3)
    ax_c.set_ylabel("CV-best selection share (%)", fontsize=6.3)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.0, handlelength=1.0, columnspacing=0.8, borderaxespad=0.0)

    panel_label(fig, "d", 93.0, 71.5, "Algebraic identity precision vs inconsistent clipping")
    ax_d = axes_mm(fig, 129.0, 81.5, 48.5, 48.0)
    finish_axis(ax_d, grid_x=True); ax_d.set_xscale("log")
    ax_d.axvline(1e-12, color=COLORS["young"], lw=0.8, ls="--", zorder=1)
    for i, (chk, val, is_ok) in enumerate(df_res):
        col = COLORS["young"] if is_ok else COLORS["old"]
        ax_d.plot([1e-17, val], [i, i], color=col, lw=1.1, alpha=0.65, zorder=2)
        ax_d.plot(val, i, "o" if is_ok else "X", ms=4.2, color=col, zorder=3)
    ax_d.axhline(5.5, color=COLORS["grid"], lw=0.7)
    ax_d.set_yticks(np.arange(len(df_res))); ax_d.set_yticklabels([x[0] for x in df_res], fontsize=5.9); ax_d.invert_yaxis()
    ax_d.set_xlim(1e-17, 2e-1)
    ax_d.set_xticks([1e-16, 1e-12, 1e-8, 1e-4, 1e-1]); ax_d.set_xticklabels([r"$10^{-16}$", r"$10^{-12}$", r"$10^{-8}$", r"$10^{-4}$", r"$10^{-1}$"], fontsize=6.0)
    ax_d.set_xlabel("Max |residual| (float64; log10)", fontsize=6.3)
    ax_d.text(3e-12, 2.0, "Tolerance\n" + r"$10^{-12}$", fontsize=6.0, color=COLORS["young"], ha="left", va="center")

    text_mm(fig, 2.0, 137.5, r"Exact identities hold to IEEE-754 double precision ($<10^{-14}$) under consistent regularization; cross-sectional fits cannot separate linear from decay trajectories.",
            fontsize=5.9, color=COLORS["muted"], style="italic")

    save_pdf(fig, "figures/supplementary/Supplementary_Figure_S6.pdf")


if __name__ == "__main__":
    build_ed2()
    build_ed4()
    build_ed5()
    build_ed6()
    build_s2()
    build_s4()
    build_s5()
    build_s6()
