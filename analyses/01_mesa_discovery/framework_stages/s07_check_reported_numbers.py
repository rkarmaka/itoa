#!/usr/bin/env python3
"""Recompute every headline number quoted in the reports from the generated tables and assert agreement at the
quoted precision. Writes tables/reported_numbers_check.csv; exits non-zero on any mismatch."""
from __future__ import annotations

import json
import sys

import pandas as pd

import common as C

T = C.TAB


def main():
    ch = pd.read_csv(T / "stage1_changes.csv"); con = pd.read_csv(T / "stage1_category_contrasts.csv")
    sh = pd.read_csv(T / "stage1_shares.csv"); kl = pd.read_csv(T / "stage2_kl_decomposition.csv")
    vm = pd.read_csv(T / "stage2_variance_vs_mi.csv"); k3 = json.loads((T / "stage3_key_numbers.json").read_text())
    s4 = pd.read_csv(T / "stage4_polycomb_vs_active_slope_contrasts.csv"); l4 = pd.read_csv(T / "stage4_polycomb_vs_active_levels.csv")
    ill = pd.read_csv(T / "stage4_illustrative_blocks_tc.csv"); rk = json.loads((T / "stage12_key_numbers.json").read_text())

    def g(df, **kw):
        m = df
        for k, v in kw.items():
            m = m[m[k] == v]
        assert len(m) == 1, kw
        return m.iloc[0]

    a = lambda b, m, kind="difference": g(ch, column="ALL|all", band=b, metric=m, kind=kind)
    c = lambda cat, m, kind="change", b=C.PRIMARY_OLD: g(con, category=cat, band=b, metric=m, kind=kind)
    checks = [
        ("ΔD 65-74 (x1e-4)", a("65-74", "D").estimate * 1e4, 4.82, 0.005),
        ("ΔD 65-74 dB", a("65-74", "D", "dB").estimate, 1.78, 0.005),
        ("ΔD 75+ dB", a("75+", "D", "dB").estimate, 1.99, 0.005),
        ("share ΔN/ΔD 65-74 %", g(sh, column="ALL|all", band="65-74").share_dN_of_dD * 100, 92.7, 0.05),
        ("share ΔB/ΔD 75+ %", g(sh, column="ALL|all", band="75+").share_dB_of_dD * 100, 13.0, 0.05),
        ("ΔBc 65-74 (x1e-4)", a("65-74", "Bc").estimate * 1e4, 0.36, 0.005),
        ("Δs2 65-74 (x1e-4)", a("65-74", "s2").estimate * 1e4, 4.46, 0.005),
        ("ΔH_mu 65-74 (x1e-3)", a("65-74", "H_mu").estimate * 1e3, 2.61, 0.005),
        ("ΔI 65-74 (x1e-3)", a("65-74", "I_exact").estimate * 1e3, 1.64, 0.005),
        ("ΔH_within 65-74 (x1e-3)", a("65-74", "H_within").estimate * 1e3, 0.97, 0.005),
        ("Hannum ΔBc excess (x1e-5)", c("CLK_Hannum2013", "Bc").estimate * 1e5, 186, 0.5),
        ("Horvath ΔBc excess (x1e-5)", c("CLK_Horvath2013", "Bc").estimate * 1e5, 12.2, 0.05),
        ("PhenoAge ΔBc excess (x1e-5)", c("CLK_PhenoAge2018", "Bc").estimate * 1e5, 8.6, 0.05),
        ("Horvath ΔD excess dB", c("CLK_Horvath2013", "D", "dB_change").estimate, 0.16, 0.005),
        ("ReprPC Δs2 excess (x1e-5)", c("PC_ReprPC_own", "s2").estimate * 1e5, 47.6, 0.05),
        ("ID_locked Δs2 excess (x1e-5)", c("ID_locked", "s2").estimate * 1e5, -78.7, 0.05),
        ("ID_locked ΔD excess dB", c("ID_locked", "D", "dB_change").estimate, -1.06, 0.005),
        ("ESC PRC2 ΔD excess dB", c("PC_PRC2_ESC_bound", "D", "dB_change").estimate, 0.87, 0.005),
        ("I share of E KL, ALL 45-54 %", g(kl, column="ALL|all", band="45-54").share_I_of_E_KL * 100, 98.9, 0.05),
        ("I share of E KL, ALL 65-74 %", g(kl, column="ALL|all", band="65-74").share_I_of_E_KL * 100, 96.9, 0.05),
        ("I share of E KL, Hannum 65-74 %", g(kl, column="CLK_Hannum2013|all", band="65-74").share_I_of_E_KL * 100, 55.6, 0.5),
        ("Spearman N vs I 45-54", g(vm, band="45-54").spearman_N_I, 0.969, 0.0005),
        ("Spearman normvar vs I 45-54", g(vm, band="45-54").spearman_normvar_I, 0.9987, 0.00005),
        ("median rel err 45-54 %", g(vm, band="45-54").median_rel_err * 100, 1.4, 0.05),
        ("frac |rel err|>10% 45-54 %", g(vm, band="45-54").frac_abs_rel_err_gt_10pct * 100, 7.2, 0.05),
        ("Kendall tau levels", rk["taus"]["kendall_tau_levels"], 0.93, 0.005),
        ("frac sig toward among sig %", k3["overall"]["share_toward_among_sig"] * 100, 75.2, 0.05),
        ("zero crossing q", k3["overall"]["zero_crossing_main"], 0.11, 0.005),
        ("H_joint PcG-TssA slope (bits/decade)", g(s4, quantity="h_joint", lineage_set="all_10").mean_contrast_per_decade, 0.026, 0.0005),
        ("S_marg PcG-TssA slope", g(s4, quantity="S_marg", lineage_set="all_10").mean_contrast_per_decade, 0.027, 0.0005),
        ("TC PcG-TssA slope p", g(s4, quantity="TC_unclipped", lineage_set="all_10").p_signflip_exact, 0.92, 0.005),
        ("TC level contrast", g(l4, quantity="TC_unclipped").mean_over_lineages, -0.31, 0.005),
        ("H_joint level contrast", g(l4, quantity="h_joint").mean_over_lineages, 0.41, 0.005),
        ("SGCE young TC", g(ill, gene="SGCE", age_group="Young_21_39_n4").TC_plugin, 3.24, 0.005),
        ("B4GALNT1 young TC", g(ill, gene="B4GALNT1", age_group="Young_21_39_n4").TC_plugin, 0.88, 0.005),
    ]
    rows = [dict(quantity=q, computed=v, reported=r, tolerance=t, match=abs(v - r) <= t) for q, v, r, t in checks]
    out = pd.DataFrame(rows); out.to_csv(T / "reported_numbers_check.csv", index=False)
    print(out.to_string())
    if not out.match.all():
        sys.exit(1)


if __name__ == "__main__":
    main()
