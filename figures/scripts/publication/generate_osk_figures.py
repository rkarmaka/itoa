#!/usr/bin/env python3
"""Generate the two consolidated publication-ready OSK supporting figures:
  - Extended Data Figure 8 (Consolidated OSK Figure A): Robustness of epigenetic restoration (6 panels a-f)
  - Supplementary Figure S3 (Consolidated OSK Figure B): Youthful-reference mutual information (4 panels a-d)

Runs cleanly with /usr/bin/python3 (numpy + matplotlib, no pandas required) inside standard sandbox.
Matches Nature Aging visual language (figures/scripts/style/nature_aging.mplstyle & fig_style.py).
Primary: mm10 strand-merged CpG dyads (1,216,555 dyads >=10x); Sensitivity: strand-specific (1,861,550 records).
All animal identifiers strictly anonymized (YR1-YR2, Y1-Y3, O1-O4, O5-D*).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PUB = ROOT / "validation_outputs"
STYLE_PATH = ROOT / "figures/scripts/style/nature_aging.mplstyle"
OSK_VAL = ROOT / "final_validation/validated_results/osk_validation"
MI_DIR = ROOT / "results/reprogramming/osk_mutual_information"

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

SPLIT_MAP = {
    "YR1": "YR1", "YR2": "YR2", "Y1": "Y1", "Y2": "Y2", "Y3": "Y3",
}
SAMPLE_MAP = {
    "YR1-C": "YR1", "YR2-C": "YR2", "YR1-D*": "YR1-D*", "YR2-D*": "YR2-D*",
    "Y1-C": "Y1", "Y1-D": "Y1+OSK", "Y2-C": "Y2", "Y2-D": "Y2+OSK", "Y3-C": "Y3", "Y3-D": "Y3+OSK",
    "O1-C": "O1", "O1-D": "O1+OSK", "O2-C": "O2", "O2-D": "O2+OSK",
    "O3-C": "O3", "O3-D": "O3+OSK", "O4-C": "O4", "O4-D": "O4+OSK",
    "O5-D*": "O5-D*",
}
ANIMAL_MAP = {
    "YR1": "YR1", "YR2": "YR2", "Y1": "Y1", "Y2": "Y2", "Y3": "Y3",
    "O1": "O1", "O2": "O2", "O3": "O3", "O4": "O4", "O5": "O5",
}


def anon_split(s: str) -> str:
    return "+".join(SPLIT_MAP.get(p, p) for p in s.split("+"))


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


# =============================================================================
# Extended Data Figure 8: Robustness of epigenetic restoration (6 panels, a-f)
# =============================================================================
def build_ed8() -> None:
    summary = json.loads((OSK_VAL / "osk_complete_validation_summary.json").read_text())
    sm = summary["strand_merged_mm10_dyads"]
    ss = summary["strand_specific_original"]
    cov_rows = read_csv(OSK_VAL / "osk_cov_sens_orig_vs_merged.csv")
    split_rows = read_csv(OSK_VAL / "osk_splits_orig_vs_merged.csv")
    reg_rows = read_csv(OSK_VAL / "osk_regions_orig_vs_merged.csv")
    qbin_rows = read_csv(OSK_VAL / "osk_qbins_orig_vs_merged.csv")

    fig = fig_mm(180.0, 178.0)

    # --- Panel a: Specification, strand-merging & coverage sensitivity of Old +OSK L_Dc ---
    panel_label(fig, "a", 2.0, 2.0, "Specification & coverage sensitivity (Old +OSK)")
    ax_a = axes_mm(fig, 40.5, 11.5, 48.0, 45.0)
    finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    cov_sm = {int(r["min_cov"]): r for r in cov_rows if r["representation"] == "strand_merged_mm10_dyads"}
    cov_ss = {int(r["min_cov"]): r for r in cov_rows if r["representation"] == "strand_specific_original"}
    loao_diffs = [r["diff"] for r in sm["L_Dc_dB"]["loao_old_paired"]]

    a_items = [
        ("Merged dyads ≥10× (1.22M)", sm["L_Dc_dB"]["osk_old_paired"]["diff"], sm["L_Dc_dB"]["osk_old_paired"]["ci_low"], sm["L_Dc_dB"]["osk_old_paired"]["ci_high"], COLORS["reprog"], "D", True),
        ("Merged dyads ≥20× (1.09M)", float(cov_sm[20]["osk_old_L_Dc_dB"]), float(cov_sm[20]["osk_old_L_Dc_ci_lo"]), float(cov_sm[20]["osk_old_L_Dc_ci_hi"]), COLORS["reprog"], "o", True),
        ("Merged dyads ≥30× (1.00M)", float(cov_sm[30]["osk_old_L_Dc_dB"]), float(cov_sm[30]["osk_old_L_Dc_ci_lo"]), float(cov_sm[30]["osk_old_L_Dc_ci_hi"]), COLORS["reprog"], "o", True),
        ("Strand-specific ≥10× (1.86M)", ss["L_Dc_dB"]["osk_old_paired"]["diff"], ss["L_Dc_dB"]["osk_old_paired"]["ci_low"], ss["L_Dc_dB"]["osk_old_paired"]["ci_high"], COLORS["sys"], "s", True),
        ("Strand-specific ≥30× (1.41M)", float(cov_ss[30]["osk_old_L_Dc_dB"]), float(cov_ss[30]["osk_old_L_Dc_ci_lo"]), float(cov_ss[30]["osk_old_L_Dc_ci_hi"]), COLORS["sys"], "s", True),
        ("Age × OSK interact. (merged)", sm["L_Dc_dB"]["age_x_treatment_interaction_old_minus_young"]["diff"], sm["L_Dc_dB"]["age_x_treatment_interaction_old_minus_young"]["ci_low"], sm["L_Dc_dB"]["age_x_treatment_interaction_old_minus_young"]["ci_high"], COLORS["young"], "^", True),
        ("Unpaired Welch (n=4 vs 4)", sm["L_Dc_dB"]["osk_old_unpaired_welch_n4v4"]["diff"], sm["L_Dc_dB"]["osk_old_unpaired_welch_n4v4"]["ci_low"], sm["L_Dc_dB"]["osk_old_unpaired_welch_n4v4"]["ci_high"], COLORS["ctrl"], "o", False),
        ("Unpaired +O5-D* (n=5 vs 4)", sm["L_Dc_dB"]["osk_old_unpaired_welch_n5v4_incl_O5D"]["diff"], sm["L_Dc_dB"]["osk_old_unpaired_welch_n5v4_incl_O5D"]["ci_low"], sm["L_Dc_dB"]["osk_old_unpaired_welch_n5v4_incl_O5D"]["ci_high"], COLORS["ctrl"], "o", False),
    ]
    ys_a = np.arange(len(a_items))
    ax_a.axhline(4.5, color=COLORS["grid"], lw=0.7)
    for i, (lbl, est, lo, hi, col, mk, fil) in enumerate(a_items):
        point_ci(ax_a, est, i, lo, hi, color=col, marker=mk, horizontal=True, ms=3.5, filled=fil)
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels([x[0] for x in a_items], fontsize=5.9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-3.75, 2.05)
    ax_a.set_xticks([-3, -2, -1, 0, 1, 2])
    ax_a.set_xlabel(r"$\Delta L_{D_c}$ (dB; 95% CI; filled excl. 0)", fontsize=6.2)
    ax_a.text(1.95, 0.1, f"LOAO (O1–O4):\n{min(loao_diffs):.2f} to {max(loao_diffs):.2f} dB\nSign-flip P=0.125",
              fontsize=5.8, color=COLORS["muted"], ha="right", va="top", linespacing=1.15)

    # --- Panel b: All 10 two-young reference splits (Old +OSK & Age L_Dc) ---
    panel_label(fig, "b", 93.0, 2.0, "All 10 two-young reference splits (merged dyads)")
    ax_b = axes_mm(fig, 111.5, 11.5, 65.5, 45.0)
    finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    sm_splits = [r for r in split_rows if r["representation"] == "strand_merged_mm10_dyads"]
    ss_splits = {r["ref_animals"]: r for r in split_rows if r["representation"] == "strand_specific_original"}
    ys_b = np.arange(len(sm_splits))
    for i, r in enumerate(sm_splits):
        est = float(r["osk_old_L_Dc_dB"])
        lo = float(r["osk_old_L_Dc_ci_lo"])
        hi = float(r["osk_old_L_Dc_ci_hi"])
        age_db = float(r["age_L_Dc_dB"])
        ss_est = float(ss_splits[r["ref_animals"]]["osk_old_L_Dc_dB"])
        is_prim = (r["ref_animals"] == "3B+3F")
        point_ci(ax_b, est, i, lo, hi, color=COLORS["reprog"], marker="D" if is_prim else "o",
                 ms=3.8 if is_prim else 3.1, filled=True, label="Old +OSK (merged)" if i == 0 else None)
        ax_b.plot(ss_est, i + 0.16, "x", ms=3.0, color=COLORS["sys"], mew=0.8, zorder=5,
                  label="Old +OSK (strand-spec.)" if i == 0 else None)
        ax_b.plot(age_db, i, "s", ms=3.0, color=COLORS["old"], zorder=4,
                  label="Age (Old − Young)" if i == 0 else None)
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([anon_split(r["ref_animals"]) + ("*" if r["ref_animals"] == "3B+3F" else "") for r in sm_splits], fontsize=5.9)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-2.45, 6.25)
    ax_b.set_xticks([-2, -1, 0, 2, 4, 6])
    ax_b.set_xlabel(r"$\Delta L_{D_c}$ (dB; *primary split; 10/10 splits 4/4 down)", fontsize=6.1)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), frameon=True, facecolor="white",
                edgecolor="none", fontsize=5.8, handletextpad=0.2, borderaxespad=0.15)

    # --- Panel c: Component shares & descriptive reversals across all 10 splits ---
    panel_label(fig, "c", 2.0, 66.5, "Component shares & reversal across 10 reference splits")
    ax_c = axes_mm(fig, 15.0, 76.5, 73.5, 42.5)
    finish_axis(ax_c, grid_y=True)

    c_metrics = [
        ("sys_share_age_pct", "Sys. share\n(aging)", COLORS["sys"]),
        ("sys_share_osk_pct", "Sys. share\n(OSK)", COLORS["reprog"]),
        ("R_D_pct", r"$R_D$" + "\n(total)", COLORS["total"]),
        ("R_B_pct", r"$R_B$" + "\n(sys.)", COLORS["sys"]),
        ("R_N_pct", r"$R_N$" + "\n(disp.)", COLORS["disp"]),
    ]
    rng = np.random.default_rng(7)
    for xi, (col_k, lbl, col) in enumerate(c_metrics):
        vals = np.array([float(r[col_k]) for r in sm_splits])
        prim_v = float(sm_splits[0][col_k])
        ss_v = float(ss_splits["3B+3F"][col_k])
        jit = rng.uniform(-0.14, 0.14, size=len(vals) - 1)
        ax_c.scatter(xi + jit, vals[1:], s=14, color=col, alpha=0.55, edgecolors="none", zorder=3,
                     label="Other 9 splits (merged)" if xi == 0 else None)
        ax_c.plot(xi, prim_v, "D", ms=4.8, mfc=col, mec=COLORS["ink"], mew=0.8, zorder=5,
                  label="Primary split (merged)" if xi == 0 else None)
        ax_c.plot(xi + 0.22, ss_v, "^", ms=4.0, mfc="white", mec=col, mew=0.9, zorder=5,
                  label="Primary (strand-spec.)" if xi == 0 else None)
        ax_c.text(xi, max(vals.max(), ss_v) + 2.5, f"{prim_v:.1f}%", fontsize=5.9, fontweight="bold",
                  color=col, ha="center", va="bottom")
    ax_c.axvline(1.5, color=COLORS["grid"], lw=0.9, ls="--")
    ax_c.set_xticks(np.arange(len(c_metrics)))
    ax_c.set_xticklabels([x[1] for x in c_metrics], fontsize=6.0)
    ax_c.set_xlim(-0.55, 4.65)
    ax_c.set_ylim(10, 102)
    ax_c.set_yticks([20, 40, 60, 80, 100])
    ax_c.set_ylabel("Descriptive percentage (%)", fontsize=6.3)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", fontsize=5.8,
                handletextpad=0.2, borderaxespad=0.15)

    # --- Panel d: Equal-depth (m=10), size-matched (n=3) KL decomposition ---
    panel_label(fig, "d", 93.0, 66.5, r"Equal-depth KL ($m=10, n=3$; 1.09M interior dyads)")
    ax_d = axes_mm(fig, 106.5, 76.5, 70.5, 42.5)
    finish_axis(ax_d, grid_y=True)
    ax_d.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    kl_sm = sm["equal_depth_kl"]
    kl_ss = ss["equal_depth_kl"]
    d_groups = [
        ("Age\n(Old − Young)", kl_sm["dKLsys_age"] * 1e3, kl_sm["dI_age"] * 1e3, kl_ss["dKL_age"] * 1e3, f"+{kl_sm['dKL_age']*1e3:.2f}\n({kl_sm['sys_share_kl_age']*100:.1f}% sys)"),
        ("Old +OSK\n(T − A)", kl_sm["dKLsys_osk"] * 1e3, kl_sm["dI_osk"] * 1e3, kl_ss["dKL_osk"] * 1e3, f"{kl_sm['dKL_osk']*1e3:.2f}\n({kl_sm['sys_share_kl_osk']*100:.1f}% sys)"),
        ("Young +OSK\n(YT − Y)", (kl_sm["YT"]["KL_mean"] - kl_sm["Y"]["KL_mean"]) * 1e3, (kl_sm["YT"]["I"] - kl_sm["Y"]["I"]) * 1e3, (kl_ss["YT"]["E_KL"] - kl_ss["Y"]["E_KL"]) * 1e3, f"+{(kl_sm['YT']['E_KL']-kl_sm['Y']['E_KL'])*1e3:.2f}"),
    ]
    xs_d = np.arange(len(d_groups))
    w_d = 0.48
    for i, (lbl, sys_v, mi_v, ss_tot, txt) in enumerate(d_groups):
        ax_d.bar(i, sys_v, width=w_d, color=COLORS["sys"], label=r"Systematic $\Delta D_{\mathrm{KL}}(\bar{P}\Vert Q)$" if i == 0 else None, zorder=3)
        ax_d.bar(i, mi_v, bottom=sys_v, width=w_d, color=COLORS["disp"], label=r"Between-animal $\Delta I(M;S)$" if i == 0 else None, zorder=3)
        ax_d.plot(i, ss_tot, "^", ms=4.2, mfc="white", mec=COLORS["ink"], mew=0.85, zorder=5,
                  label="Strand-spec. total (1.55M)" if i == 0 else None)
        tot = sys_v + mi_v
        va = "bottom" if tot >= 0 else "top"
        dy = 0.35 if tot >= 0 else -0.35
        ax_d.text(i, tot + dy, txt, fontsize=5.8, color=COLORS["ink"], ha="center", va=va, linespacing=1.08)
    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels([x[0] for x in d_groups], fontsize=6.0)
    ax_d.set_ylim(-6.2, 10.6)
    ax_d.set_yticks([-6, -4, -2, 0, 2, 4, 6, 8, 10])
    ax_d.set_ylabel(r"$\Delta \mathbb{E}[D_{\mathrm{KL}}]$ ($10^{-3}$ bits/CpG)", fontsize=6.2)
    ax_d.legend(loc="upper right", frameon=False, fontsize=5.8, handlelength=1.1, borderaxespad=0.2)
    ax_d.text(1.0, -5.85, f"Descriptive R_KL = {kl_sm['R_KL_descriptive']*100:.1f}% (strand-spec. {kl_ss['R_KL_descriptive']*100:.1f}%)",
              fontsize=5.8, color=COLORS["reprog"], fontweight="bold", ha="center", va="bottom")

    # --- Panel e: Regional Polycomb & bivalent matched controls (E14TG2a.4 vs ES-Bruce4) ---
    panel_label(fig, "e", 2.0, 126.5, "Matched regional sensitivity (E14TG2a.4 vs ES-Bruce4)")
    ax_e1 = axes_mm(fig, 33.5, 136.0, 27.5, 34.0)
    ax_e2 = axes_mm(fig, 63.5, 136.0, 25.0, 34.0)
    for ax in (ax_e1, ax_e2):
        finish_axis(ax, grid_x=True)
        ax.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    reg_sm = {(r["esc_line"], r["category"]): r for r in reg_rows if r["representation"] == "strand_merged_mm10_dyads"}
    reg_ss = {(r["esc_line"], r["category"]): r for r in reg_rows if r["representation"] == "strand_specific_original"}
    e_order = [
        ("E14TG2a.4", "polycomb", "E14 Polycomb\n(35.9k dyads)", COLORS["disp"]),
        ("E14TG2a.4", "bivalent", "E14 Bivalent\n(148.4k dyads)", COLORS["reprog"]),
        ("ES-Bruce4", "polycomb", "Bruce4 Polycomb\n(4.4k dyads)", COLORS["disp"]),
        ("ES-Bruce4", "bivalent", "Bruce4 Bivalent\n(39.2k dyads)", COLORS["reprog"]),
    ]
    ys_e = np.arange(len(e_order))
    for i, (line, cat, lbl, col) in enumerate(e_order):
        r = reg_sm[(line, cat)]
        rs = reg_ss[(line, cat)]
        p_lin = float(r["osk_Dc_excess_p"])
        p_db = float(r["osk_dB_excess_p"])
        point_ci(ax_e1, float(r["osk_Dc_excess_1e4"]), i - 0.12, float(r["osk_Dc_excess_ci_lo_1e4"]), float(r["osk_Dc_excess_ci_hi_1e4"]),
                 color=col, marker="D", ms=3.4, filled=(p_lin < 0.05))
        ax_e1.plot(float(rs["osk_Dc_excess_1e4"]), i + 0.16, "^", ms=3.0, mfc="white", mec=col, mew=0.75, zorder=5)
        point_ci(ax_e2, float(r["osk_dB_excess"]), i - 0.12, float(r["osk_dB_excess_ci_lo"]), float(r["osk_dB_excess_ci_hi"]),
                 color=col, marker="D", ms=3.4, filled=(p_db < 0.05))
        ax_e2.plot(float(rs["osk_dB_excess"]), i + 0.16, "^", ms=3.0, mfc="white", mec=col, mew=0.75, zorder=5)
    ax_e1.set_yticks(ys_e)
    ax_e1.set_yticklabels([x[2] for x in e_order], fontsize=5.8)
    ax_e1.invert_yaxis()
    ax_e1.set_xlim(-21.0, 4.0)
    ax_e1.set_xticks([-15, -10, -5, 0])
    ax_e1.set_xlabel(r"Excess $\Delta D_c$ ($10^{-4}\,\beta^2$)", fontsize=6.0)
    ax_e2.set_yticks(ys_e)
    ax_e2.set_yticklabels([])
    ax_e2.invert_yaxis()
    ax_e2.set_xlim(-1.6, 0.7)
    ax_e2.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5])
    ax_e2.set_xlabel(r"Excess $\Delta L_{D_c}$ (dB)", fontsize=6.0)
    ax_e2.plot([], [], "D", ms=3.2, color=COLORS["total"], label="Merged (filled: P<0.05)")
    ax_e2.plot([], [], "^", ms=3.0, mfc="white", mec=COLORS["total"], mew=0.75, label="Strand-specific")
    ax_e2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", fontsize=5.3, handletextpad=0.15, borderaxespad=0.1)

    # --- Panel f: Mean methylation shift across 22 reference q-bins (strand-merged dyads) ---
    panel_label(fig, "f", 93.0, 126.5, "Mean methylation shift across 22 reference q-bins (dyads)")
    ax_f = axes_mm(fig, 106.5, 136.0, 70.5, 34.0)
    finish_axis(ax_f, grid_x=True, grid_y=True)
    ax_f.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    qb_sm = [r for r in qbin_rows if r["representation"] == "strand_merged_mm10_dyads"]
    qs = np.array([float(r["q_mid"]) for r in qb_sm])
    age_sh = np.array([float(r["age_shift_pp"]) for r in qb_sm])
    osk_sh = np.array([float(r["osk_old_shift_pp"]) for r in qb_sm])
    y_sh = np.array([float(r["osk_young_shift_pp"]) for r in qb_sm])

    ax_f.plot(qs, age_sh, "o-", color=COLORS["old"], lw=1.25, ms=2.8, label="Age (Old − Young)", zorder=4)
    ax_f.plot(qs, osk_sh, "D-", color=COLORS["reprog"], lw=1.25, ms=2.8, label="Old +OSK (20/20 int. < 0)", zorder=4)
    ax_f.plot(qs, y_sh, "s:", color=COLORS["young"], lw=1.0, ms=2.4, label="Young +OSK", zorder=3)
    peak_i = int(np.argmax(age_sh))
    ax_f.annotate(f"+{age_sh[peak_i]:.2f} pp\n(0.20–0.25)", xy=(qs[peak_i], age_sh[peak_i]),
                  xytext=(qs[peak_i] + 0.14, age_sh[peak_i] - 0.1), fontsize=5.8, color=COLORS["old"],
                  fontweight="bold", arrowprops=dict(arrowstyle="->", color=COLORS["old"], lw=0.7))
    ax_f.set_xlim(-0.03, 1.03)
    ax_f.set_ylim(-1.6, 3.85)
    ax_f.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_f.set_yticks([-1, 0, 1, 2, 3])
    ax_f.set_xlabel("Youthful reference methylation bin midpoint, q", fontsize=6.2)
    ax_f.set_ylabel("Mean shift (pp)", fontsize=6.2)
    ax_f.legend(loc="upper right", frameon=False, fontsize=5.8, handlelength=1.2, borderaxespad=0.15)

    out_pdf = PUB / "figures/extended_data/Extended_Data_Figure_8.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=600)
    plt.close(fig)
    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


# =============================================================================
# Supplementary Figure S3: Youthful-reference mutual information (4 panels a-d)
# =============================================================================
def build_s3() -> None:
    summary = json.loads((OSK_VAL / "osk_complete_validation_summary.json").read_text())
    sm = summary["strand_merged_mm10_dyads"]
    ss = summary["strand_specific_original"]
    pa_rows = read_csv(OSK_VAL / "osk_per_animal_orig_vs_merged.csv")
    split_rows = read_csv(OSK_VAL / "osk_splits_orig_vs_merged.csv")
    perbin_rows = read_csv(MI_DIR / "osk_mi_per_bin_22q.csv")

    fig = fig_mm(180.0, 134.0)

    # --- Panel a: Fixed-depth I10, I20, and single-molecule control I_single contrasts ---
    panel_label(fig, "a", 2.0, 2.0, r"Fixed-depth $I_{10}$, $I_{20}$ & single-molecule $I_{\mathrm{single}}$ contrasts")
    ax_a = axes_mm(fig, 36.5, 11.5, 51.5, 48.0)
    finish_axis(ax_a, grid_x=True)
    ax_a.axvline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    a_rows = [
        ("I10: Age (Old − Young)", sm["youthful_ref_mi"]["I10"]["age_A_minus_Y_welch"], ss["youthful_ref_mi"]["I10"]["age_A_minus_Y_welch"], COLORS["old"]),
        ("I10: Old +OSK (P=0.062)", sm["youthful_ref_mi"]["I10"]["osk_old_paired"], ss["youthful_ref_mi"]["I10"]["osk_old_paired"], COLORS["reprog"]),
        ("I10: Young +OSK", sm["youthful_ref_mi"]["I10"]["osk_young_paired"], ss["youthful_ref_mi"]["I10"]["osk_young_paired"], COLORS["young"]),
        ("I10: Age × OSK interact.", sm["youthful_ref_mi"]["I10"]["age_x_treatment_interaction_old_minus_young"], ss["youthful_ref_mi"]["I10"]["age_x_treatment_interaction_old_minus_young"], COLORS["sys"]),
        ("I20: Age (Old − Young)", sm["youthful_ref_mi"]["I20"]["age_A_minus_Y_welch"], ss["youthful_ref_mi"]["I20"]["age_A_minus_Y_welch"], COLORS["old"]),
        ("I20: Old +OSK (P=0.064)", sm["youthful_ref_mi"]["I20"]["osk_old_paired"], ss["youthful_ref_mi"]["I20"]["osk_old_paired"], COLORS["reprog"]),
        ("I20: Age × OSK interact.", sm["youthful_ref_mi"]["I20"]["age_x_treatment_interaction_old_minus_young"], ss["youthful_ref_mi"]["I20"]["age_x_treatment_interaction_old_minus_young"], COLORS["sys"]),
        ("I_single: Age (null)", sm["youthful_ref_mi"]["I_single"]["age_A_minus_Y_welch"], ss["youthful_ref_mi"]["I_single"]["age_A_minus_Y_welch"], COLORS["ctrl"]),
        ("I_single: Old +OSK (null)", sm["youthful_ref_mi"]["I_single"]["osk_old_paired"], ss["youthful_ref_mi"]["I_single"]["osk_old_paired"], COLORS["ctrl"]),
    ]
    ys_a = np.array([0.0, 0.9, 1.8, 2.7, 4.0, 4.9, 5.8, 7.1, 8.0])
    ax_a.axhline(3.35, color=COLORS["grid"], lw=0.75)
    ax_a.axhline(6.45, color=COLORS["grid"], lw=0.75)
    for i, (lbl, d_m, d_s, col) in enumerate(a_rows):
        excl = (d_m["ci_low"] > 0 or d_m["ci_high"] < 0)
        point_ci(ax_a, d_m["diff"], ys_a[i] - 0.1, d_m["ci_low"], d_m["ci_high"], color=col, marker="D", ms=3.4, filled=excl,
                 label="Merged dyads (primary)" if i == 0 else None)
        ax_a.plot(d_s["diff"], ys_a[i] + 0.18, "^", ms=3.0, mfc="white", mec=col, mew=0.75, zorder=5,
                  label="Strand-spec. (sens.)" if i == 0 else None)
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels([x[0] for x in a_rows], fontsize=5.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.145, 0.062)
    ax_a.set_xticks([-0.12, -0.08, -0.04, 0.0, 0.04])
    ax_a.set_xlabel("Mutual information contrast (bits; 95% CI; open spans 0)", fontsize=6.1)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", fontsize=5.8, handletextpad=0.2, borderaxespad=0.15)

    # --- Panel b: Paired per-animal trajectories (I10 & I20, anonymized) ---
    panel_label(fig, "b", 93.0, 2.0, "Paired per-animal trajectories (strand-merged dyads)")
    ax_b1 = axes_mm(fig, 106.0, 11.5, 31.5, 48.0)
    ax_b2 = axes_mm(fig, 145.5, 11.5, 31.5, 48.0)
    for ax in (ax_b1, ax_b2):
        finish_axis(ax, grid_y=True)

    pa_sm = [r for r in pa_rows if r["representation"] == "strand_merged_mm10_dyads"]
    by_sid = {SAMPLE_MAP.get(r["sample_id"], r["sample_id"]): r for r in pa_sm}

    for ax, col_k, title_s, ylims, yticks in [
        (ax_b1, "I10_bits", r"$I_{10}$ (1.22M dyads)", (1.255, 1.365), [1.26, 1.29, 1.32, 1.35]),
        (ax_b2, "I20_bits", r"$I_{20}$ (1.09M dyads)", (1.445, 1.615), [1.46, 1.50, 1.54, 1.58]),
    ]:
        for an in ("Y1", "Y2", "Y3"):
            v0 = float(by_sid[an][col_k])
            v1 = float(by_sid[an + "+OSK"][col_k])
            ax.plot([0, 1], [v0, v1], "o-", color=COLORS["young"], lw=1.1, ms=3.5, zorder=3)
        for an in ("O1", "O2", "O3", "O4"):
            v0 = float(by_sid[an][col_k])
            v1 = float(by_sid[an + "+OSK"][col_k])
            ax.plot([2, 3], [v0, v1], "s-", color=COLORS["reprog"], lw=1.15, ms=3.5, zorder=4)
        # Unpaired O5-D* shown as open diamond
        ax.plot(3.22, float(by_sid["O5-D*"][col_k]), "D", ms=3.6, mfc="white", mec=COLORS["ctrl"], mew=0.9, zorder=4)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["Y", "Y\n+OSK", "Old", "Old\n+OSK"], fontsize=5.9)
        ax.set_xlim(-0.4, 3.6)
        ax.set_ylim(*ylims)
        ax.set_yticks(yticks)
        ax.set_title(title_s, fontsize=6.4, pad=2.5)
    ax_b1.set_ylabel("Youthful-reference MI (bits)", fontsize=6.2)
    ax_b1.text(2.55, 1.358, "4/4 old pairs up\n(open: O5-D* unp.)", fontsize=5.6, color=COLORS["muted"], ha="center", va="top", linespacing=1.1)
    ax_b2.text(2.55, 1.608, r"$R_{I_{20}}$=28.0%" + "\n(inconcl.)", fontsize=5.6, color=COLORS["reprog"], ha="center", va="top", linespacing=1.1)

    # --- Panel c: Reference-split stability across all 10 splits (Delta I10 & R_I10) ---
    panel_label(fig, "c", 2.0, 69.0, r"Reference-split stability of Old +OSK $I_{10}$ (10 splits)")
    ax_c = axes_mm(fig, 15.0, 79.0, 73.0, 45.0)
    finish_axis(ax_c, grid_y=True)
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.tick_params(labelsize=6.0, length=2.4, width=0.55, colors=COLORS["sys"])

    sm_splits = [r for r in split_rows if r["representation"] == "strand_merged_mm10_dyads"]
    ss_splits = {r["ref_animals"]: r for r in split_rows if r["representation"] == "strand_specific_original"}
    xs_c = np.arange(len(sm_splits))
    dI_sm = [float(r["osk_old_I10_bits"]) * 1e3 for r in sm_splits]
    dI_ss = [float(ss_splits[r["ref_animals"]]["osk_old_I10_bits"]) * 1e3 for r in sm_splits]
    rI_sm = [float(r["R_I10_pct"]) for r in sm_splits]

    ax_c.bar(xs_c - 0.16, dI_sm, width=0.32, color=COLORS["reprog"], alpha=0.88, label=r"$\Delta I_{10}$ merged (mbits)", zorder=3)
    ax_c.bar(xs_c + 0.16, dI_ss, width=0.32, color=COLORS["ctrl"], alpha=0.60, label=r"$\Delta I_{10}$ strand-spec. (mbits)", zorder=3)
    ax_c2.plot(xs_c, rI_sm, "D-", color=COLORS["sys"], lw=1.0, ms=3.2, label=r"$R_{I_{10}}$ merged (%)", zorder=5)
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels([anon_split(r["ref_animals"]) for r in sm_splits], fontsize=5.6, rotation=32, ha="right")
    ax_c.set_ylim(0, 22.0)
    ax_c.set_yticks([0, 5, 10, 15, 20])
    ax_c.set_ylabel(r"Old +OSK $\Delta I_{10}$ ($10^{-3}$ bits)", fontsize=6.2, color=COLORS["reprog"])
    ax_c2.set_ylim(0, 44.0)
    ax_c2.set_yticks([0, 10, 20, 30, 40])
    ax_c2.set_ylabel(r"Descriptive recovery $R_{I_{10}}$ (%)", fontsize=6.2, color=COLORS["sys"])
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", edgecolor="none", fontsize=5.6, ncol=1, borderaxespad=0.15)
    ax_c.text(0.15, 20.6, "All 10 splits: P = 0.051–0.062\n(all CIs span 0; R = 29.2–33.3%)", fontsize=5.7, color=COLORS["muted"], ha="left", va="top")

    # --- Panel d: Additive per-bin contributions to I10 across 22 q-bins (strand-specific sensitivity) ---
    panel_label(fig, "d", 93.0, 69.0, r"Per-bin $I_{10}$ contributions (strand-spec. sens., 1.86M)")
    ax_d = axes_mm(fig, 107.0, 79.0, 70.0, 45.0)
    finish_axis(ax_d, grid_y=True)
    ax_d.axhline(0.0, color=COLORS["total"], lw=0.75, ls="--", zorder=1)

    xs_d = np.arange(len(perbin_rows))
    age_b = np.array([float(r["age_loss_A_minus_Y_bits"]) * 1e3 for r in perbin_rows])
    osk_b = np.array([float(r["osk_gain_T_minus_A_bits"]) * 1e3 for r in perbin_rows])
    y_b = np.array([float(r["young_check_YT_minus_Y_bits"]) * 1e3 for r in perbin_rows])

    ax_d.bar(xs_d - 0.18, age_b, width=0.36, color=COLORS["old"], alpha=0.85, label="Age (Old − Young)", zorder=3)
    ax_d.bar(xs_d + 0.18, osk_b, width=0.36, color=COLORS["reprog"], alpha=0.90, label="Old +OSK (T − A)", zorder=3)
    ax_d.plot(xs_d, y_b, "o-", color=COLORS["young"], lw=0.9, ms=2.2, label="Young +OSK", zorder=5)
    ax_d.set_xticks([0, 5, 10, 15, 21])
    ax_d.set_xticklabels(["q=0", "0.25", "0.50", "0.75", "q=1"], fontsize=6.0)
    ax_d.set_xlim(-0.8, 21.8)
    ax_d.set_ylim(-5.6, 2.8)
    ax_d.set_yticks([-5, -3, -1, 0, 1, 2])
    ax_d.set_xlabel("Youthful reference q-bin (22 bins; additive sum = ΔI10)", fontsize=6.1)
    ax_d.set_ylabel(r"Bin contribution ($10^{-3}$ bits)", fontsize=6.2)
    ax_d.legend(loc="lower left", frameon=False, fontsize=5.8, handlelength=1.1, borderaxespad=0.15)

    out_pdf = PUB / "figures/supplementary/Supplementary_Figure_S3.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=600)
    plt.close(fig)
    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_ed8()
    build_s3()
