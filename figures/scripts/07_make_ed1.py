#!/usr/bin/env python3
"""Extended Data Figure 1 — Mathematical validation and synthetic estimator calibration.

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
    sv = pd.read_csv(fs.RESULTS / "figures" / "figure_1" / "source_data" / "synthetic_validation.csv")
    prov = fs.ProvenanceRecorder("Extended_Data_Figure_1")
    prov.save_source_data(sv, "ab", "synthetic_validation_checks")

    a_rows = [
        ("D = B + N (boundary)", float(sv.loc[0, "value"]), "exact"),
        ("KL consistent (eps=1e-6)", float(sv.loc[1, "value"]), "exact"),
        ("KL consistent (eps=1e-3)", float(sv.loc[3, "value"]), "exact"),
        ("KL consistent (eps=1e-2)", float(sv.loc[5, "value"]), "exact"),
        ("MESA D=B+N (65-74)", 1.63e-19, "empirical"),
        ("MESA KL=KLsys+I", 1.56e-17, "empirical"),
        ("MESA H=H|S+I", 3.88e-16, "empirical"),
        ("KL INCONSISTENT (1e-6)", float(sv.loc[2, "value"]), "inconsistent"),
        ("KL INCONSISTENT (1e-3)", float(sv.loc[4, "value"]), "inconsistent"),
        ("KL INCONSISTENT (1e-2)", float(sv.loc[6, "value"]), "inconsistent"),
    ]
    df_a = pd.DataFrame(a_rows, columns=["check", "abs_residual", "group"])
    df_a["log10_residual"] = np.log10(np.maximum(df_a["abs_residual"], 1e-20))
    prov.save_source_data(df_a, "a", "decomposition_identity_residuals")

    b_rows = [
        ("Interior sym.\n(μ=0.5, σ=0.03)", float(sv.loc[9, "value"]) * 100.0, "synthetic"),
        ("Boundary sym.\n(μ=0.05, σ=0.01)", float(sv.loc[10, "value"]) * 100.0, "synthetic"),
        ("MESA median\n(360k CpGs)", 1.42, "empirical"),
        ("Boundary skewed\n(gamma, cv=1)", float(sv.loc[11, "value"]) * 100.0, "stress"),
        ("Bimodal mQTL\n(0.1/0.5/0.9)", float(sv.loc[12, "value"]) * 100.0, "stress"),
    ]
    df_b = pd.DataFrame(b_rows, columns=["regime", "rel_err_pct", "kind"])
    prov.save_source_data(df_b, "b", "mi_approximation_accuracy")

    # Panel c: Deterministic Monte Carlo calibration comparing BOTH:
    # (1) Fixed known reference q: B_raw bias = s^2/n; unbiased B_c = B - s^2/n
    # (2) Independently estimated reference q_hat (n_ref = n): B_raw bias = s^2/n + s_ref^2/n_ref;
    #     unbiased B_c = B - s^2/n - s_ref^2/n_ref (Eq. 2)
    rng = np.random.default_rng(20261221)
    ns = np.array([5, 10, 20, 40, 80, 200])
    true_sigma = 0.04   # true s^2 = 16e-4
    n_mc = 4000
    c_rows = []
    for n in ns:
        x_eval = rng.normal(0.5, true_sigma, size=(n_mc, n))
        x_ref = rng.normal(0.5, true_sigma, size=(n_mc, n))
        mu_e = x_eval.mean(axis=1)
        q_hat = x_ref.mean(axis=1)
        s2_e = x_eval.var(axis=1, ddof=1)
        s2_r = x_ref.var(axis=1, ddof=1)

        # Fixed q = 0.5
        b_raw_fix = (mu_e - 0.5) ** 2
        bc_fix = b_raw_fix - s2_e / n
        # Estimated q_hat (independent reference of size n_ref = n)
        b_raw_est = (mu_e - q_hat) ** 2
        bc_est_one = b_raw_est - s2_e / n                      # incomplete (omits ref variance!)
        bc_est_both = b_raw_est - s2_e / n - s2_r / n          # Eq. 2 unbiased!

        c_rows.append({
            "n_donors": int(n),
            "B_raw_estref_mean_1e4": float(b_raw_est.mean() * 1e4),
            "B_raw_fixref_mean_1e4": float(b_raw_fix.mean() * 1e4),
            "Bc_estref_omit_ref_mean_1e4": float(bc_est_one.mean() * 1e4),
            "Bc_estref_full_mean_1e4": float(bc_est_both.mean() * 1e4),
            "Bc_estref_full_p10_1e4": float(np.percentile(bc_est_both, 10) * 1e4),
            "Bc_estref_full_p90_1e4": float(np.percentile(bc_est_both, 90) * 1e4),
            "Bc_fixref_mean_1e4": float(bc_fix.mean() * 1e4),
            "theo_bias_estref_1e4": float((2.0 * true_sigma ** 2 / n) * 1e4),
            "theo_bias_fixref_1e4": float((true_sigma ** 2 / n) * 1e4),
        })
    df_c = pd.DataFrame(c_rows)
    prov.save_source_data(df_c, "c", "finite_sample_bias_calibration_fixed_vs_estimated_ref")

    # Panel d: Binary channels with consistent e+, e- notation
    eps = np.linspace(0.0, 1.0, 201)
    mi_sym = 1.0 - fs.Hb(eps)
    t = np.linspace(0.0, 4.0, 150)
    ep, em = 0.1, 0.9
    r = ep + em
    p10 = (ep / r) * (1.0 - np.exp(-r * t))
    p01 = (em / r) * (1.0 - np.exp(-r * t))
    p11 = 1.0 - p01
    pm1 = 0.5 * p11 + 0.5 * p10
    mismatch_asym = 0.5 * p10 + 0.5 * p01
    mi_asym = fs.Hb(pm1) - 0.5 * (fs.Hb(p10) + fs.Hb(p11))
    prov.save_source_data(pd.DataFrame({"mismatch_sym": eps[:101], "MI_sym_bits": mi_sym[:101]}), "d", "channel_symmetric_curve")
    prov.save_source_data(pd.DataFrame({"t": t, "mismatch_asym": mismatch_asym, "MI_asym_bits": mi_asym}), "d", "channel_asymmetric_curve")

    prov.check("a", "D_identity_residual_lt_1e-14", float(sv.loc[0, "value"]), 2.78e-16, 1e-14)
    prov.check("c", "Bc_estref_full_unbiased_at_n5", float(df_c.loc[0, "Bc_estref_full_mean_1e4"]), 0.0, 0.35)
    prov.check("c", "Bc_fixref_unbiased_at_n5", float(df_c.loc[0, "Bc_fixref_mean_1e4"]), 0.0, 0.25)
    prov.check("d", "MI_at_inversion_equals_1bit", float(mi_sym[-1]), 1.0, 1e-12)

    fig = fs.figure_mm(180.0, 136.0)

    # Panel a
    fs.panel_label(fig, "a", 2.0, 2.0, "Exact decomposition residuals (float64)")
    ax_a = fs.axes_mm(fig, 40.5, 10.5, 48.0, 48.0)
    fs.finish_axis(ax_a, grid_x=True)
    ax_a.axvline(-14, color=fs.COLORS["young"], lw=0.75, ls="--", zorder=0)
    ax_a.axvline(-6, color=fs.COLORS["old"], lw=0.75, ls=":", zorder=0)
    col_map = {"exact": fs.COLORS["sys"], "empirical": fs.COLORS["young"], "inconsistent": fs.COLORS["disp"]}
    for i, r in df_a.iterrows():
        ax_a.barh(i, r["log10_residual"] + 20.0, left=-20.0, height=0.6, color=col_map[r["group"]], alpha=0.85, zorder=3)
    ax_a.set_yticks(np.arange(len(df_a)))
    ax_a.set_yticklabels(df_a["check"].tolist(), fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-20, 0)
    ax_a.set_xticks([-18, -14, -10, -6, -2])
    ax_a.set_xlabel(r"$\log_{10}\,|\mathrm{identity\ residual}|$", fontsize=6.6)
    ax_a.text(-13.6, 4.7, "Machine\nprec.", fontsize=6.0, color=fs.COLORS["young"], ha="left", va="center")
    ax_a.text(-5.6, 0.4, "Expected\nclip failure", fontsize=6.0, color=fs.COLORS["disp"], ha="left", va="top")

    # Panel b
    fs.panel_label(fig, "b", 93.5, 2.0, r"Second-order $I_{\mathrm{approx}}$ relative error")
    ax_b = fs.axes_mm(fig, 118.0, 10.5, 59.0, 48.0)
    fs.finish_axis(ax_b, grid_x=True)
    ax_b.axvline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)
    ax_b.axvspan(-10, 10, color="#F4F8FB", zorder=0)
    b_cols = {"synthetic": fs.COLORS["sys"], "empirical": fs.COLORS["young"], "stress": fs.COLORS["disp"]}
    for i, r in df_b.iterrows():
        c, v = b_cols[r["kind"]], r["rel_err_pct"]
        ax_b.barh(i, v, height=0.55, color=c, alpha=0.88, zorder=3)
        ax_b.text(v + (0.8 if v >= 0 else -0.8), i, f"{v:+.1f}%", fontsize=6.0,
                  color=c, fontweight="bold", va="center", ha="left" if v >= 0 else "right")
    ax_b.set_yticks(np.arange(len(df_b)))
    ax_b.set_yticklabels(df_b["regime"].tolist(), fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-21, 24)
    ax_b.set_xticks([-20, -10, 0, 10, 20])
    ax_b.set_xlabel(r"$(I_{\mathrm{approx}}/I_{\mathrm{exact}} - 1)$ (%)", fontsize=6.6)
    ax_b.text(0.0, -0.58, "±10% band", fontsize=6.0, color=fs.COLORS["muted"], ha="center", va="bottom")

    # Panel c: Explicitly distinguishes estimated empirical ref q_hat (Eq. 2) vs fixed ref q
    fs.panel_label(fig, "c", 2.0, 68.5, r"Finite-sample correction: estimated $\hat{q}$ ($n_{\mathrm{ref}}=n$) vs fixed $q$")
    ax_c = fs.axes_mm(fig, 14.5, 78.0, 74.0, 47.0)
    fs.finish_axis(ax_c, grid_y=True)
    ax_c.axhline(0.0, color=fs.COLORS["total"], lw=0.75, ls="--", zorder=0)

    xs_c = np.arange(len(ns))
    ax_c.fill_between(xs_c, df_c["Bc_estref_full_p10_1e4"], df_c["Bc_estref_full_p90_1e4"],
                      color=fs.COLORS["sys"], alpha=0.14, lw=0)
    ax_c.plot(xs_c, df_c["B_raw_estref_mean_1e4"], "o-", color=fs.COLORS["disp"], lw=1.35, ms=3.8,
              label=r"Raw $B$ (est. $\hat{q}$: bias $s^2/n + s_{\mathrm{ref}}^2/n_{\mathrm{ref}}$)")
    ax_c.plot(xs_c, df_c["Bc_estref_omit_ref_mean_1e4"], "s--", color="#E69F00", lw=1.1, ms=3.4,
              label=r"Partial $B - s^2/n$ (omits ref. variance)")
    ax_c.plot(xs_c, df_c["Bc_estref_full_mean_1e4"], "^-", color=fs.COLORS["sys"], lw=1.35, ms=4.2,
              label=r"Full $B_c = B - s^2/n - s_{\mathrm{ref}}^2/n_{\mathrm{ref}}$ (unbiased)")
    ax_c.plot(xs_c, df_c["Bc_fixref_mean_1e4"], "d:", color=fs.COLORS["young"], lw=1.0, ms=3.3,
              label=r"Fixed $q$: $B - s^2/n$ (unbiased)")

    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels([f"n={int(n)}" for n in ns], fontsize=6.2)
    ax_c.set_ylim(-5.2, 8.2)
    ax_c.set_xlabel(r"Sample size ($n = n_{\mathrm{ref}}$; 4,000 MC reps, true $B = 0$)", fontsize=6.3)
    ax_c.set_ylabel(r"Estimate ($10^{-4}\,\beta^2$; 10–90th pct)", fontsize=6.4)
    ax_c.legend(loc="upper right", frameon=False, fontsize=6.0, handlelength=1.4, borderaxespad=0.2)
    ax_c.text(2.8, -4.8, "Unbiased B_c requires subtracting BOTH mean variances & retaining B_c < 0",
              fontsize=6.0, color=fs.COLORS["sys"], style="italic", ha="center", va="bottom")

    # Panel d
    fs.panel_label(fig, "d", 93.5, 68.5, r"Binary channels: mismatch vs retained $I(M_0; M_t)$")
    ax_d = fs.axes_mm(fig, 106.0, 78.0, 71.0, 47.0)
    fs.finish_axis(ax_d, grid_x=True, grid_y=True)

    ax_d.plot(eps, mi_sym, color=fs.COLORS["sys"], lw=1.45, label=r"Symmetric ($e^{+}=e^{-}$: $I = 1 - H_b(\varepsilon)$)")
    ax_d.plot(mismatch_asym, mi_asym, color=fs.COLORS["disp"], lw=1.3, ls="--", label=r"Loss-biased ($e^{-} > e^{+}$)")
    ax_d.plot([0.5], [0.0], "o", ms=4.5, mfc="white", mec=fs.COLORS["total"], mew=1.0, zorder=5)
    ax_d.plot([1.0], [1.0], "D", ms=4.8, mfc=fs.COLORS["reprog"], mec=fs.COLORS["ink"], mew=0.6, zorder=5)

    ax_d.annotate("Max noise\n(I = 0 bits)", xy=(0.5, 0.0), xytext=(0.50, 0.30),
                  fontsize=6.0, color=fs.COLORS["total"], ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["total"], lw=0.6, mutation_scale=6))
    ax_d.annotate("Deterministic inversion:\n100% mismatch, 1.0 bit retained", xy=(1.0, 1.0), xytext=(0.64, 0.66),
                  fontsize=6.0, color=fs.COLORS["reprog"], ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=fs.COLORS["reprog"], lw=0.6, mutation_scale=6))

    ax_d.set_xlim(-0.02, 1.04)
    ax_d.set_ylim(-0.05, 1.12)
    ax_d.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_xlabel(r"Molecular mismatch probability, $P(M_t \neq M_0)$", fontsize=6.5)
    ax_d.set_ylabel(r"Retained information, $I(M_0; M_t)$ (bits)", fontsize=6.5)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), frameon=False, fontsize=6.0, borderaxespad=0.2)

    panel_boxes = {
        "a": (0.0, 0.0, 91.5, 66.0),
        "b": (91.5, 0.0, 180.0, 66.0),
        "c": (0.0, 66.0, 91.5, 136.0),
        "d": (91.5, 66.0, 180.0, 136.0),
    }
    prov.panel("a", "Retained", "Mathematical verification", "Synthetic + MESA identity checks",
               "figures/figure_1/source_data/synthetic_validation.csv; NUMERICAL_VALIDATION.csv",
               "plotting_code/07_make_ed1.py", "Exact residuals for D=B+N, KL=KLsys+I, H=H|S+I", "10 checks", "N/A", "log10 |residual|", "Exact float64")
    prov.panel("b", "Retained", "Mathematical verification", "Synthetic regimes + MESA",
               "synthetic_validation.csv; logs/s02.log", "plotting_code/07_make_ed1.py",
               "Relative error (I_approx/I_exact - 1)", "5 regimes", "N/A", "%", "Deterministic")
    prov.panel("c", "Revised (explicitly separates fixed q vs independently estimated q_hat)",
               "Monte Carlo calibration (simulation)", "Null shift B=0, s^2=16e-4, n_ref=n vs fixed q",
               "Deterministic simulation in plotting_code/07_make_ed1.py (seed 20261221)", "plotting_code/07_make_ed1.py",
               "Raw B vs partial B-s^2/n vs full Eq. 2 B_c = B - s^2/n - s_ref^2/n_ref across n=5..200",
               "4,000 replicates per n", "Simulated samples", "10^-4 beta^2", "10th-90th percentile band")
    prov.panel("d", "Revised (consistent e+/e- rate notation)", "Theoretical channel simulation",
               "Symmetric, asymmetric & inversion binary channels",
               "NUMERICAL_VALIDATION.csv (I_theoretical_channels)", "plotting_code/07_make_ed1.py",
               "Molecular mismatch P(M_t != M_0) vs retained mutual information I(M_0; M_t)", "Analytical curves", "N/A", "Probability & bits", "Exact")
    prov.write()

    qa = fs.save_figure(fig, fs.target_dir("Extended_Data_Figure_1"), "Extended_Data_Figure_1", panel_boxes)
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()
