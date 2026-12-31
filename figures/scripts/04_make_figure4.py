#!/usr/bin/env python3
"""Main Figure 4 — Cell-type-specific direction and asymmetry of methylation changes.

Panels a-e are exploratory directional analyses:
- Panel a & d: gain/loss rate notation (e+, e-) matching Figure 1f
  (dp/dt = e+(1-p) - e-p; symmetric e+=e- predicts zero crossing p_inf = 0.50).
- Panel c: 0.50 marks equal gain/loss balance, NOT the symmetric-model prediction for low-q CpGs.
- Panel e: within-study paired donor-cluster bootstrap contrasts accounting for shared donors
  (GSE131989 n_shared=59-63, GSE87640 n_shared=42-45) on both native and common 450K∩EPIC
  probe sets, inverse-variance pooled FE meta-estimates, and same-donor T-vs-T negative controls.
- Panel f: MESA monocyte genomic context (CpG island vs non-island and low-q chromatin contrasts).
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


IMMUNE_ORDER = [
    ("gse56046_cd14_benchmark__CD14", "MESA CD14+ (disc.)", "Monocyte", "discovery"),
    ("gse131989_cd14__CD14", "GSE131989 CD14+ *", "Monocyte", "exploratory"),
    ("gse87640_leukocyte_replication__CD14", "GSE87640 CD14+", "Monocyte", "prespecified"),
    ("gse201752_cd14_replication__CD14", "GSE201752 CD14+ (55–92y)", "Monocyte", "prespecified_latelife"),
    ("gse59065_cd4_exploratory__CD4", "GSE59065 CD4+ *", "T_cell", "exploratory"),
    ("gse79237_cd4nv_replication__CD4Nv", "GSE79237 CD4+ nv", "T_cell", "prespecified"),
    ("gse131989_leukocyte_replication__CD4Nv", "GSE131989 CD4+ nv", "T_cell", "prespecified"),
    ("gse131989_leukocyte_replication__CD4Mem", "GSE131989 CD4+ mem", "T_cell", "prespecified"),
    ("gse137593_cd4_replication__CD4", "GSE137593 CD4+", "T_cell", "prespecified"),
    ("gse87640_leukocyte_replication__CD4", "GSE87640 CD4+", "T_cell", "prespecified"),
    ("gse87640_leukocyte_replication__CD8", "GSE87640 CD8+", "T_cell", "prespecified"),
    ("gse131989_leukocyte_replication__CD19", "GSE131989 CD19+ B", "B_cell", "prespecified"),
    ("gse137594_cd19_replication__CD19", "GSE137594 CD19+ B", "B_cell", "prespecified"),
]


def load_mesa_cgi_profiles() -> pd.DataFrame:
    nv = pd.read_csv(
        fs.REPO / "results" / "itoa_framework_final" / "mathematical_representation" / "reports" / "NUMERICAL_VALIDATION.csv"
    )
    sub = nv[nv["figure"] == "E_context_dependent_error"].copy()
    rows = []
    for _, r in sub.iterrows():
        m = re.match(r"^(island|nonisland) bin (\d+) slope", str(r["item"]))
        if m:
            kind, b = m.group(1), int(m.group(2))
            q_mid = (b + 0.5) * 0.05
            rows.append({"context": kind, "bin": b, "q_mid": q_mid, "slope_per_decade": float(r["source_value"])})
    return pd.DataFrame(rows).sort_values(["context", "bin"]).reset_index(drop=True)


def load_mesa_lowq_chromatin() -> pd.DataFrame:
    txt = (fs.REPO / "results" / "itoa_framework_final" / "logs" / "s03.log").read_text()
    rows = []
    for line in txt.splitlines():
        m = re.match(
            r"^\s*\d+\s+(\S+)\s+(low|mid|high)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+"
            r"([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+"
            r"([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([\-0-9.e+]+)\s+([0-9.]+)",
            line,
        )
        if m:
            rows.append({
                "category": m.group(1),
                "q_stratum": m.group(2),
                "treated_slope": float(m.group(3)),
                "control_slope": float(m.group(4)),
                "treated_lo": float(m.group(5)),
                "treated_hi": float(m.group(6)),
                "contrast": float(m.group(7)),
                "ci_lo": float(m.group(8)),
                "ci_hi": float(m.group(9)),
                "p": float(m.group(10)),
                "p_bh": float(m.group(11)),
                "n_treated": int(float(m.group(12))),
            })
    return pd.DataFrame(rows)


def main() -> None:
    d_dir = fs.RESULTS / "results" / "directional"
    prof = pd.read_csv(d_dir / "scratchpad_hyp_e6_profile.csv")
    arm = pd.read_csv(d_dir / "scratchpad_hyp_e6_arm.csv").set_index("key")
    cross = pd.read_csv(d_dir / "scratchpad_hyp_e5_crossing.csv").set_index("key")
    e6_fin = pd.read_csv(d_dir / "scratchpad_hyp_e6_final.csv").set_index("key")
    e6_con = pd.read_csv(d_dir / "scratchpad_hyp_e6_contrasts.csv")
    cgi = load_mesa_cgi_profiles()
    chrom_all = load_mesa_lowq_chromatin()

    prov = fs.ProvenanceRecorder("Figure_4")

    q_grid = np.linspace(0.02, 0.98, 200)
    slope_sym = 0.008 * (0.5 - q_grid)          # e+ = e- -> zero crossing at 0.5
    slope_asym = 0.008 * (0.20 - q_grid)        # e- > e+ -> zero crossing at 0.2
    df_a = pd.DataFrame({"q": q_grid, "symmetric_slope": slope_sym, "asymmetric_loss_slope": slope_asym})
    prov.save_source_data(df_a, "a", "theoretical_directional_models")

    b_keys = [
        ("gse56046_cd14_benchmark__CD14", "MESA CD14+ (n=1,002)", fs.COLORS["disp"], "-", 1.45),
        ("gse131989_cd14__CD14", "GSE131989 CD14+ (n=75)", "#E69F00", "--", 1.05),
        ("gse131989_leukocyte_replication__CD4Nv", "GSE131989 CD4+ naive (n=73)", fs.COLORS["sys"], "-", 1.45),
        ("gse59065_cd4_exploratory__CD4", "GSE59065 CD4+* (n=82)", fs.COLORS["ent"], "-", 1.15),
    ]
    df_b = prof[prof["key"].isin([k for k, *_ in b_keys])].copy()
    prov.save_source_data(df_b, "b", "observed_q_slope_profiles")

    cd_rows = []
    for k, lbl, lin, standing in IMMUNE_ORDER:
        ar = arm.loc[k]
        cr = cross.loc[k]
        cd_rows.append({
            "key": k,
            "label": lbl,
            "lineage": lin,
            "standing": standing,
            "in_3mono_primary_set": k in (
                "gse56046_cd14_benchmark__CD14",
                "gse131989_cd14__CD14",
                "gse87640_leukocyte_replication__CD14",
            ),
            "n_ref": int(ar["n_ref"]),
            "n_slope": int(ar["n_slope"]),
            "frac_gain_low": float(ar["frac_gain_low"]),
            "frac_gain_low_se": float(ar["frac_gain_low_se"]),
            "frac_gain_low_ci_lo": float(ar["frac_gain_low"] - 1.96 * ar["frac_gain_low_se"]),
            "frac_gain_low_ci_hi": float(ar["frac_gain_low"] + 1.96 * ar["frac_gain_low_se"]),
            "crossing": float(cr["crossing"]),
            "crossing_se": float(cr["crossing_se"]),
            "crossing_ci_lo": float(cr["ci_lo"]),
            "crossing_ci_hi": float(cr["ci_hi"]),
        })
    df_cd = pd.DataFrame(cd_rows)
    prov.save_source_data(df_cd, "c", "immune_lowq_gain_fraction_13pop")
    prov.save_source_data(df_cd, "d", "immune_zero_crossings_13pop")

    # Panel e: Shared-donor paired cluster bootstrap directional contrasts (val_02)
    val_dir = fs.REPO / "final_validation" / "validated_results" / "cross_platform_and_directional"
    paired_df = pd.read_csv(val_dir / "directional_shared_donor_and_chemistry.csv")
    val_sum = json.loads((val_dir / "cross_platform_and_directional_summary.json").read_text())

    def _pick(ds: str, pa: str, pb: str, pset: str = "native") -> pd.Series:
        m = paired_df[
            (paired_df["dataset"] == ds)
            & (paired_df["pop_a"] == pa)
            & (paired_df["pop_b"] == pb)
            & (paired_df["probe_set"] == pset)
            & (paired_df["metric"] == "fgl")
        ]
        if len(m) != 1:
            raise ValueError(f"Expected 1 row for {ds} {pa}->{pb} ({pset}), got {len(m)}")
        return m.iloc[0]

    r_131_nat = _pick("GSE131989", "CD14", "CD4Nv", "native")
    r_131_com = _pick("GSE131989", "CD14", "CD4Nv", "common_450k_epic")
    r_87_nat = _pick("GSE87640", "CD14", "CD4", "native")
    r_131_mem = _pick("GSE131989", "CD14", "CD4Mem", "native")
    r_87_cd8 = _pick("GSE87640", "CD14", "CD8", "native")
    r_131_cd19 = _pick("GSE131989", "CD14", "CD19", "native")
    r_131_ctrl = _pick("GSE131989", "CD4Mem", "CD4Nv", "native")
    r_87_ctrl = _pick("GSE87640", "CD4", "CD8", "native")

    pool_nat = val_sum["pooled_primary_fgl_by_probe_set"]["native"]
    pool_com = val_sum["pooled_primary_fgl_by_probe_set"]["common_450k_epic"]

    def _row_from(group: str, label: str, r: pd.Series, kind: str) -> dict:
        return {
            "group": group,
            "label": label,
            "diff": float(r["diff"]),
            "se": float(r["se_paired"]),
            "ci_lo": float(r["ci_low"]),
            "ci_hi": float(r["ci_high"]),
            "z": float(r["z_paired"]),
            "n_shared": int(r["n_shared_slope"]),
            "kind": kind,
        }

    e_rows = [
        _row_from("Primary (mono vs T)", "GSE131989: CD4nv − CD14 (paired)", r_131_nat, "primary"),
        _row_from("Primary (mono vs T)", "GSE131989: CD4nv − CD14 (450K∩EPIC)", r_131_com, "native"),
        _row_from("Primary (mono vs T)", "GSE87640: CD4+ − CD14 (paired)", r_87_nat, "primary"),
        {
            "group": "Pooled FE",
            "label": "Pooled FE (paired, native)",
            "diff": float(pool_nat["pooled_fgl_diff"]),
            "se": float(pool_nat["pooled_se_paired"]),
            "ci_lo": float(pool_nat["ci_low"]),
            "ci_hi": float(pool_nat["ci_high"]),
            "z": float(pool_nat["z_paired"]),
            "n_shared": 103,
            "kind": "pooled",
        },
        {
            "group": "Pooled FE",
            "label": "Pooled FE (paired, 450K∩EPIC)",
            "diff": float(pool_com["pooled_fgl_diff"]),
            "se": float(pool_com["pooled_se_paired"]),
            "ci_lo": float(pool_com["ci_low"]),
            "ci_hi": float(pool_com["ci_high"]),
            "z": float(pool_com["z_paired"]),
            "n_shared": 103,
            "kind": "pooled_com",
        },
        _row_from("Same-donor other", "GSE131989: CD4mem − CD14", r_131_mem, "secondary"),
        _row_from("Same-donor other", "GSE87640: CD8+ − CD14", r_87_cd8, "secondary"),
        _row_from("Same-donor other", "GSE131989: CD19+ B − CD14", r_131_cd19, "secondary"),
        _row_from("Negative control (T vs T)", "GSE131989: CD4nv − CD4mem", r_131_ctrl, "negctrl"),
        _row_from("Negative control (T vs T)", "GSE87640: CD8+ − CD4+", r_87_ctrl, "negctrl"),
    ]
    df_e = pd.DataFrame(e_rows)
    prov.save_source_data(df_e, "e", "within_study_paired_directional_contrasts")

    prov.save_source_data(cgi, "f", "mesa_cgi_vs_noncgi_slopes")
    sel_cats = [
        ("REG_Het_own", "Heterochromatin", "hetero"),
        ("PC_ReprPC_own", "Polycomb (E029)", "polycomb"),
        ("PC_H3K27me3_own", "H3K27me3 (mono)", "polycomb"),
        ("PC_PRC2_ESC_bound", "ESC PRC2", "polycomb"),
        ("BIV_ESC", "Bivalent (ESC)", "bivalent"),
        ("BIV_own", "Bivalent (mono)", "bivalent"),
        ("REG_TssA_own", "Active promoter", "active"),
        ("REG_CTCF_own", "CTCF site", "other"),
        ("REG_Enh_own", "Enhancer", "enhancer"),
        ("ID_locked", "Lineage markers", "identity"),
    ]
    lowq = chrom_all[chrom_all["q_stratum"] == "low"].set_index("category")
    f2_rows = []
    for cat, lbl, fam in sel_cats:
        r = lowq.loc[cat]
        f2_rows.append({
            "category": cat, "label": lbl, "family": fam,
            "treated_slope_1e3": float(r["treated_slope"]) * 1e3,
            "control_slope_1e3": float(r["control_slope"]) * 1e3,
            "contrast_1e3": float(r["contrast"]) * 1e3,
            "ci_lo_1e3": float(r["ci_lo"]) * 1e3,
            "ci_hi_1e3": float(r["ci_hi"]) * 1e3,
            "p_bh": float(r["p_bh"]),
            "n_treated": int(r["n_treated"]),
        })
    df_f2 = pd.DataFrame(f2_rows)
    prov.save_source_data(df_f2, "f", "mesa_lowq_chromatin_contrasts")

    prov.check("c", "MESA_lowq_gain_frac", arm.loc["gse56046_cd14_benchmark__CD14", "frac_gain_low"], 0.4364, 1e-3)
    prov.check("c", "GSE131989_CD14_gain_frac", arm.loc["gse131989_cd14__CD14", "frac_gain_low"], 0.4955, 1e-3)
    prov.check("c", "GSE87640_CD14_gain_frac", arm.loc["gse87640_leukocyte_replication__CD14", "frac_gain_low"], 0.4841, 1e-3)
    prov.check("d", "MESA_zero_crossing_harmonized", cross.loc["gse56046_cd14_benchmark__CD14", "crossing"], 0.1984, 1e-3)
    prov.check("e", "Pooled_FE_paired_native_diff", float(pool_nat["pooled_fgl_diff"]), 0.1505, 1e-3)
    prov.check("e", "Pooled_FE_paired_native_z", float(pool_nat["z_paired"]), 4.42, 0.05)
    prov.check("e", "Pooled_FE_paired_450k_epic_diff", float(pool_com["pooled_fgl_diff"]), 0.1490, 1e-3)
    prov.check("f", "MESA_PC_ReprPC_lowq_contrast_1e3", df_f2[df_f2["category"] == "PC_ReprPC_own"]["contrast_1e3"].iloc[0], 1.598, 0.005)

    fig = fs.figure_mm(180.0, 200.0)

    # ------------------------------------------------------------------ Panel a (e+, e- consistent with Fig 1f)
    fs.panel_label(fig, "a", 2.0, 2.0, r"Symmetric-drift null ($e^{+}, e^{-}$)")
    ax_a = fs.axes_mm(fig, 13.5, 11.5, 48.0, 42.5)
    fs.finish_axis(ax_a, grid_y=True)
    ax_a.axhline(0.0, color=fs.COLORS["faint"], lw=0.7, ls="--", zorder=0)
    ax_a.axvline(0.5, color=fs.COLORS["faint"], lw=0.7, ls=":", zorder=0)

    ax_a.plot(q_grid, slope_sym * 1e3, color=fs.COLORS["total"], lw=1.45, ls="--", label=r"Symmetric ($e^{+} = e^{-}$)")
    ax_a.plot(q_grid, slope_asym * 1e3, color=fs.COLORS["disp"], lw=1.35, ls="-", label=r"Loss-biased ($e^{-} > e^{+}$)")
    ax_a.plot(0.5, 0.0, "o", ms=4.5, mfc="white", mec=fs.COLORS["total"], mew=1.0, zorder=5)
    ax_a.plot(0.2, 0.0, "o", ms=4.0, mfc=fs.COLORS["disp"], mec=fs.COLORS["disp"], zorder=5)

    ax_a.annotate("Zero crossing\n" + r"$p_\infty = 0.50$", xy=(0.50, 0.0), xytext=(0.68, 2.3),
                  fontsize=6.0, color=fs.COLORS["total"], ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["total"], lw=0.6, mutation_scale=6))
    ax_a.annotate("Shifted\n" + r"$p_\infty < 0.50$", xy=(0.20, 0.0), xytext=(0.25, -3.5),
                  fontsize=6.0, color=fs.COLORS["disp"], ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["disp"], lw=0.6, mutation_scale=6))
    ax_a.text(0.04, 4.3, "Theoretical", fontsize=6.0, color=fs.COLORS["muted"], style="italic")
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-6.8, 5.2)
    ax_a.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_xlabel("Younger-reference methylation, q", fontsize=6.8)
    ax_a.set_ylabel(r"Expected slope ($10^{-3}\,\beta$/dec)", fontsize=6.8)
    ax_a.legend(loc="lower left", frameon=False, fontsize=6.0, handlelength=1.6, borderaxespad=0.3)

    # ------------------------------------------------------------------ Panel b
    fs.panel_label(fig, "b", 67.5, 2.0, "Observed methylation slopes across reference methylation")
    ax_b = fs.axes_mm(fig, 80.5, 11.5, 96.5, 42.5)
    fs.finish_axis(ax_b, grid_y=True)
    ax_b.axvspan(0.05, 0.45, color="#F3F7FB", zorder=0)
    ax_b.axhline(0.0, color=fs.COLORS["faint"], lw=0.7, ls="--", zorder=1)
    ax_b.axvline(0.5, color=fs.COLORS["faint"], lw=0.7, ls=":", zorder=1)

    for key, lbl, col, ls, lw in b_keys:
        sub = prof[prof["key"] == key].sort_values("q_mid")
        qm = sub["q_mid"].to_numpy()
        y = sub["mean_slope"].to_numpy() * 1e3
        se = sub["mean_slope_se"].to_numpy() * 1e3
        ax_b.fill_between(qm, y - 1.96 * se, y + 1.96 * se, color=col, alpha=0.14, lw=0, zorder=2)
        ax_b.plot(qm, y, color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    ax_b.text(0.25, 5.65, "Low-q window (0.05–0.45):\nreduced gain in monocytes", fontsize=6.0,
              color=fs.COLORS["muted"], ha="center", va="top")
    ax_b.text(0.515, -4.4, "q = 0.5", fontsize=6.0, color=fs.COLORS["muted"], ha="left", va="bottom")
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(-4.8, 6.2)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Independently estimated younger-reference methylation, q", fontsize=6.8)
    ax_b.set_ylabel(r"Mean slope ($10^{-3}\,\beta$/decade)", fontsize=6.8)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.0, ncol=1, handlelength=1.8, borderaxespad=0.3)

    # ------------------------------------------------------------------ Panel c: Equal gain/loss (NOT symmetric null!)
    fs.panel_label(fig, "c", 2.0, 63.5, "Low-q gain fraction (0.05 ≤ q ≤ 0.45)")
    ax_c = fs.axes_mm(fig, 39.0, 72.5, 49.0, 46.5)
    fs.finish_axis(ax_c, grid_x=True)
    ax_c.axvline(0.5, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    ys_cd = np.array([0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6, 8.6, 9.6, 10.6, 12.2, 13.2])
    ax_c.axhline(3.8, color=fs.COLORS["grid"], lw=0.7)
    ax_c.axhline(11.4, color=fs.COLORS["grid"], lw=0.7)

    for i, r in df_cd.iterrows():
        y = ys_cd[i]
        col, mk, _ = fs.LINEAGE_STYLE[r["lineage"]]
        is_disc = r["standing"] == "discovery"
        is_expl = r["standing"] == "exploratory"
        est, lo, hi = r["frac_gain_low"], r["frac_gain_low_ci_lo"], r["frac_gain_low_ci_hi"]
        lo_c, hi_c = max(lo, 0.02), min(hi, 0.98)
        ax_c.hlines(y, lo_c, hi_c, color=col, lw=1.05 if not is_expl else 0.85,
                    ls="-" if not is_expl else ":", zorder=2)
        if lo < 0.02:
            ax_c.annotate("", xy=(0.01, y), xytext=(0.06, y),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5))
        ax_c.plot(est, y, marker="*" if is_disc else mk, ms=5.8 if is_disc else 3.6,
                  mfc=col if not is_expl else "white",
                  mec=fs.COLORS["ink"] if is_disc else col, mew=0.7, zorder=4)

    ax_c.set_yticks(ys_cd)
    ax_c.set_yticklabels([f"{r['label']} ({r['n_slope']})" for _, r in df_cd.iterrows()], fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 0.96)
    ax_c.set_xticks([0.0, 0.25, 0.5, 0.75])
    ax_c.set_xlabel("Fraction of low-q CpGs gaining methylation (95% CI)", fontsize=6.5)
    # Label 0.50 as equal gain/loss balance
    ax_c.text(0.515, -0.45, "Equal gain/loss (0.50)", fontsize=6.0, color=fs.COLORS["muted"], va="center", ha="left")
    fs.text_mm(fig, 3.0, 126.3,
               "4 monocyte pops plotted (3 adult: 0.436–0.495; + late-life GSE201752: 0.355). 0.50 is gain/loss balance, not sym.-model null.",
               fontsize=6.0, color=fs.COLORS["muted"])

    # ------------------------------------------------------------------ Panel d: Zero crossing vs symmetric 0.50
    fs.panel_label(fig, "d", 94.0, 63.5, "Estimated zero crossings vs symmetric 0.50")
    ax_d = fs.axes_mm(fig, 129.0, 72.5, 48.0, 46.5)
    fs.finish_axis(ax_d, grid_x=True)
    ax_d.axvline(0.5, color=fs.COLORS["total"], lw=0.8, ls="--", zorder=0)
    ax_d.axhline(3.8, color=fs.COLORS["grid"], lw=0.7)
    ax_d.axhline(11.4, color=fs.COLORS["grid"], lw=0.7)

    for i, r in df_cd.iterrows():
        y = ys_cd[i]
        col, mk, _ = fs.LINEAGE_STYLE[r["lineage"]]
        is_disc = r["standing"] == "discovery"
        is_expl = r["standing"] == "exploratory"
        est, lo, hi = r["crossing"], r["crossing_ci_lo"], r["crossing_ci_hi"]
        lo_c, hi_c = max(lo, 0.0), min(hi, 1.0)
        ax_d.hlines(y, lo_c, hi_c, color=col, lw=1.05 if not is_expl else 0.85,
                    ls="-" if not is_expl else ":", zorder=2)
        if lo < 0.0:
            ax_d.annotate("", xy=(0.0, y), xytext=(0.055, y),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5))
        if hi > 1.0:
            ax_d.annotate("", xy=(1.0, y), xytext=(0.945, y),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5))
        ax_d.plot(est, y, marker="*" if is_disc else mk, ms=5.8 if is_disc else 3.6,
                  mfc=col if not is_expl else "white",
                  mec=fs.COLORS["ink"] if is_disc else col, mew=0.7, zorder=4)

    ax_d.set_yticks(ys_cd)
    ax_d.set_yticklabels([r["label"] for _, r in df_cd.iterrows()], fontsize=6.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.02, 1.02)
    ax_d.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_xlabel("Estimated zero crossing (95% CI)", fontsize=6.5)
    ax_d.text(0.53, -0.35, r"Symmetric ($e^{+}=e^{-}$)", fontsize=6.0, color=fs.COLORS["muted"], va="center", ha="left")

    # ------------------------------------------------------------------ Panel e
    fs.panel_label(fig, "e", 2.0, 132.5, "Paired within-study directional contrasts")
    ax_e = fs.axes_mm(fig, 48.0, 141.5, 36.0, 44.5)
    fs.finish_axis(ax_e, grid_x=True)
    fs.zero_line(ax_e, axis="x", color=fs.COLORS["total"], lw=0.75, ls="--")

    ys_e = np.array([0.0, 0.85, 1.70, 2.85, 3.70, 4.90, 5.75, 6.60, 7.80, 8.65])
    ax_e.axhline(2.28, color=fs.COLORS["grid"], lw=0.6)
    ax_e.axhline(4.30, color=fs.COLORS["grid"], lw=0.7)
    ax_e.axhline(7.20, color=fs.COLORS["grid"], lw=0.7)

    for i, r in df_e.iterrows():
        y = ys_e[i]
        kind = r["kind"]
        est, lo, hi = r["diff"], r["ci_lo"], r["ci_hi"]
        if kind == "pooled":
            col, mk, ms, filled, lw = fs.COLORS["sys"], "D", 4.8, True, 1.4
        elif kind == "pooled_com":
            col, mk, ms, filled, lw = fs.COLORS["sys"], "D", 4.2, False, 1.2
        elif kind == "primary":
            col, mk, ms, filled, lw = fs.COLORS["sys"], "o", 3.6, True, 1.05
        elif kind == "native":
            col, mk, ms, filled, lw = fs.COLORS["sys"], "o", 3.2, False, 0.9
        elif kind == "secondary":
            col, mk, ms, filled, lw = fs.COLORS["muted"], "s", 3.1, (lo > 0 or hi < 0), 0.85
        else:
            col, mk, ms, filled, lw = fs.COLORS["ctrl"], "^", 3.4, False, 0.95
        fs.point_ci(ax_e, est, y, lo, hi, color=col, marker=mk, horizontal=True, ms=ms, filled=filled, lw=lw)

    ax_e.text(0.325, 3.28, f"z={pool_nat['z_paired']:.2f}", fontsize=6.0, color=fs.COLORS["sys"], ha="right", va="center")
    ax_e.text(0.325, 8.22, "T vs T\nneg. ctrl", fontsize=6.0, color=fs.COLORS["muted"], ha="right", va="center")
    ax_e.set_yticks(ys_e)
    ax_e.set_yticklabels(df_e["label"].tolist(), fontsize=6.0)
    ax_e.invert_yaxis()
    ax_e.set_xlim(-0.15, 0.34)
    ax_e.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax_e.set_xlabel("Δ Low-q gain fraction (paired 95% CI)", fontsize=6.4)

    # ------------------------------------------------------------------ Panel f: MESA monocyte genomic context only
    fs.panel_label(fig, "f", 87.5, 132.5, "Genomic context in MESA monocytes (CD14+ only)")

    ax_f1 = fs.axes_mm(fig, 98.5, 141.5, 34.5, 44.5)
    fs.finish_axis(ax_f1, grid_y=True)
    ax_f1.axhline(0.0, color=fs.COLORS["faint"], lw=0.7, ls="--", zorder=0)
    ax_f1.axvline(0.5, color=fs.COLORS["faint"], lw=0.7, ls=":", zorder=0)
    for ctx, col, lbl, mk in [
        ("island", fs.COLORS["sys"], "CpG island", "o"),
        ("nonisland", fs.COLORS["disp"], "Non-island", "s"),
    ]:
        sub = cgi[cgi["context"] == ctx].sort_values("q_mid")
        ax_f1.plot(sub["q_mid"], sub["slope_per_decade"] * 1e3, color=col, lw=1.25,
                   marker=mk, ms=2.4, label=lbl, zorder=3)
    ax_f1.set_xlim(0.0, 1.0)
    ax_f1.set_ylim(-3.8, 1.9)
    ax_f1.set_xticks([0.0, 0.5, 1.0])
    ax_f1.set_xlabel("Reference q (MESA)", fontsize=6.5)
    ax_f1.set_ylabel(r"Mean slope ($10^{-3}\,\beta$/dec)", fontsize=6.5)
    ax_f1.legend(loc="lower left", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.3)

    ax_f2 = fs.axes_mm(fig, 154.0, 141.5, 23.0, 44.5)
    fs.finish_axis(ax_f2, grid_x=True)
    fs.zero_line(ax_f2, axis="x", color=fs.COLORS["total"], lw=0.7, ls="--")

    ys_f2 = np.arange(len(df_f2))
    for i, r in df_f2.iterrows():
        col, mk, _ = fs.FUNC_FAMILY[r["family"]]
        est, lo, hi = r["contrast_1e3"], r["ci_lo_1e3"], r["ci_hi_1e3"]
        res = (lo > 0) or (hi < 0)
        fs.point_ci(ax_f2, est, i, lo, hi, color=col, marker=mk, horizontal=True, ms=3.4, filled=res, lw=1.0)

    ax_f2.set_yticks(ys_f2)
    ax_f2.set_yticklabels(df_f2["label"].tolist(), fontsize=6.0)
    ax_f2.invert_yaxis()
    ax_f2.set_xlim(-5.0, 2.8)
    ax_f2.set_xticks([-4, -2, 0, 2])
    ax_f2.set_xlabel(r"Low-$q$ $\Delta$slope ($10^{-3}$)", fontsize=6.4)
    fs.text_mm(
        fig, 89.0, 194.5,
        "MESA monocytes; low-reference comparisons (q < 0.2).",
        fontsize=6.0, color=fs.COLORS["muted"],
    )

    panel_boxes = {
        "a": (0.0, 0.0, 65.5, 62.5),
        "b": (65.5, 0.0, 180.0, 62.5),
        "c": (0.0, 62.5, 92.5, 131.5),
        "d": (92.5, 62.5, 180.0, 131.5),
        "e": (0.0, 131.5, 86.0, 200.0),
        "f": (86.0, 131.5, 180.0, 200.0),
    }

    prov.panel("a", "Revised (e+/e- notation unified with Fig 1f)", "Theoretical model",
               "Symmetric (e+=e-) vs loss-biased (e->e+) channel",
               "Analytical derivation (eq:channel)", "plotting_code/04_make_figure4.py",
               "Expected methylation slope vs baseline q", "Theoretical curves", "N/A", "10^-3 beta / decade", "N/A")
    prov.panel("b", "Revised (explicitly tagged exploratory)", "Discovery + Exploratory directional analysis",
               "MESA CD14+, GSE131989 CD14+ & CD4Nv, GSE59065 CD4+",
               "results/directional/scratchpad_hyp_e6_profile.csv",
               "plotting_code/04_make_figure4.py", "Empirical mean age slope across 40 held-out q bins",
               "n=73 to 1,002 donors per population", "Biological donors", "10^-3 beta / decade", "95% CI (+/- 1.96 SE)")
    prov.panel("c", "Revised ('Equal gain/loss' label; 4 vs 3 monocyte counts reconciled)", "Exploratory directional meta-analysis",
               "13 purified blood immune populations (4 monocyte: 3 adult + late-life GSE201752; 7 T-cell; 2 B-cell)",
               "results/directional/scratchpad_hyp_e6_arm.csv",
               "plotting_code/04_make_figure4.py", "Fraction of CpGs gaining methylation in 0.05 <= q <= 0.45",
               "13 immune populations", "Biological donors", "Proportion [0, 1]", "95% CI (+/- 1.96 donor-block SE)",
               "0.50 marks equal gain/loss balance, NOT the symmetric-model prediction for low-q CpGs.")
    prov.panel("d", "Revised (consistent e+=e- symmetric 0.50 prediction)", "Exploratory directional meta-analysis",
               "13 purified blood immune populations",
               "results/directional/scratchpad_hyp_e5_crossing.csv",
               "plotting_code/04_make_figure4.py", "Estimated zero crossing vs symmetric model prediction 0.50",
               "13 immune populations", "Biological donors", "Methylation fraction", "95% CI")
    prov.panel("e", "Updated (shared-donor paired cluster bootstrap + 450K∩EPIC common probes)", "Exploratory within-study paired contrasts",
               "GSE131989 (59-63 shared donors) & GSE87640 (42-45 shared donors) leukocyte comparisons",
               "final_validation/validated_results/cross_platform_and_directional/directional_shared_donor_and_chemistry.csv; cross_platform_and_directional_summary.json",
               "figures/scripts/04_make_figure4.py", "Within-study paired low-q gain fraction contrasts, pooled FE (native & 450K∩EPIC), T-vs-T neg. controls",
               "2 independent cohorts", "Paired biological donors (cluster bootstrap)", "Difference in proportion",
               "95% paired donor-cluster bootstrap CI (individual) & inverse-variance pooled FE 95% CI",
               f"Pooled paired FE native +{pool_nat['pooled_fgl_diff']:.3f} (z={pool_nat['z_paired']:.2f}); common 450K∩EPIC +{pool_com['pooled_fgl_diff']:.3f} (z={pool_com['z_paired']:.2f}).")
    prov.panel("f", "Revised (strictly scoped to MESA monocytes)", "Discovery (MESA CD14+)",
               "MESA monocytes (n=1,200; 360,284 CpGs)",
               "results/itoa_framework_final/mathematical_representation/reports/NUMERICAL_VALIDATION.csv; logs/s03.log",
               "plotting_code/04_make_figure4.py", "CpG island vs non-island slopes and low-q chromatin matched contrasts",
               "n=1,003 evaluation donors", "Biological donors", "10^-3 beta / decade", "95% donor bootstrap CI",
               "MESA CD14+ only; genomic origin of monocyte-vs-T asymmetry not established.")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Figure_4"), "Figure_4", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
