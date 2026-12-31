"""Stage p06: consolidated statistical-test table and key numbers for the reports.

Outputs: results/statistical_tests.csv (every direct test, labelled primary / secondary / sensitivity / post hoc),
         results/key_numbers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402


def main() -> int:
    lock = P.verify_lock()
    rows = []
    for src in ("normalized", "raw"):
        od = P.RES / src
        pr = pd.read_csv(od / "primary_test.csv")
        for r in pr.itertuples():
            role = "primary" if r.is_primary else ("sensitivity" if r.panel in ("published_discriminating",) else "secondary")
            if src == "raw":
                role = "sensitivity (raw intensity)" if r.is_primary else role + " (raw intensity)"
            rows.append(dict(role=role, beta_source=src, test="matched-set |age effect| contrast", panel_a=r.panel,
                             panel_b="its matched non-identity controls", cell_type=r.cell_type, estimate=r.estimate,
                             ci_low=r.donor_boot_ci_low, ci_high=r.donor_boot_ci_high, interval="95% paired donor bootstrap (percentile)",
                             ci2_low=r.donor_x_set_ci_low, ci2_high=r.donor_x_set_ci_high, interval2="95% donor x matched-set bootstrap",
                             basic_ci_low=r.basic_ci_low, basic_ci_high=r.basic_ci_high, p_boot=r.p_boot,
                             p_perm=r.label_perm_p, units=r.units, verdict=r.verdict))
        con = pd.read_csv(od / "panel_contrasts.csv")
        keep = con[(con.panel_b.isin(["bg_published", "bg_locked", "locked_8577", "all_eligible", "published_T"])) &
                   ~((con.family == "per-CpG |age effect|") & (con.panel_a == "published_matched_identity"))]
        for r in keep.itertuples():
            role = "secondary" if src == "normalized" else "secondary (raw intensity)"
            if r.panel_b == "all_eligible" or r.panel_a.startswith("bg_") or \
                    ("relative" in r.metric and r.panel_b.startswith("bg_")):
                role = "descriptive" if src == "normalized" else "descriptive (raw intensity)"
            rows.append(dict(role=role, beta_source=src, test=f"{r.family}: {r.metric}", panel_a=r.panel_a, panel_b=r.panel_b,
                             cell_type=r.cell_type, estimate=r.estimate, ci_low=r.ci_low, ci_high=r.ci_high,
                             interval="95% paired donor bootstrap (percentile)", basic_ci_low=r.basic_ci_low,
                             basic_ci_high=r.basic_ci_high, p_boot=r.p_boot, units=r.units,
                             verdict=("interval excludes 0" if (r.ci_low > 0 or r.ci_high < 0) else "interval includes 0"),
                             note=r.note if isinstance(r.note, str) else ""))
    ph = pd.read_csv(P.RES / "normalized/posthoc_contamination_adjusted.csv")
    for r in ph.itertuples():
        rows.append(dict(role="post hoc (outside lock)", beta_source="normalized", test=f"contamination-adjusted: {r.statistic}",
                         panel_a="published_all", panel_b="its matched non-identity controls", cell_type=r.cell_type,
                         estimate=r.estimate, ci_low=r.ci_low, ci_high=r.ci_high, interval="95% paired donor bootstrap (percentile)",
                         units=r.units, note=f"covariates: {r.covariates}",
                         verdict=("interval excludes 0" if (r.ci_low > 0 or r.ci_high < 0) else "interval includes 0")))
    t = pd.DataFrame(rows)
    t.to_csv(P.RES / "statistical_tests.csv", index=False)

    n = P.RES / "normalized"
    ver = pd.read_csv(P.REF / "published_markers_verified.csv")
    an = ver[ver.analysed]
    prim = pd.read_csv(n / "primary_test.csv"); praw = pd.read_csv(P.RES / "raw/primary_test.csv")
    mi = pd.read_csv(n / "identity_mi_change.csv").set_index("panel")
    mir = pd.read_csv(P.RES / "raw/identity_mi_change.csv").set_index("panel")
    eff = pd.read_csv(n / "panel_age_effects.csv")
    bal = pd.read_csv(P.RES / "matching_balance.csv")
    key = dict(
        lock_written=lock["written_utc"],
        markers=dict(n_published_blood_mono_macro=int((an.group == "Blood-Mono+Macro").sum()), n_published_blood_T=int((an.group == "Blood-T").sum()),
                     n_primary=int(an.primary_panel_member.sum()), n_mono_primary=int(((an.group == "Blood-Mono+Macro") & an.primary_panel_member).sum()),
                     n_T_primary=int(((an.group == "Blood-T") & an.primary_panel_member).sum()),
                     exclusions=an[~an.primary_panel_member][["probe_id", "group", "base_first_failing_step"]].to_dict(orient="records"),
                     t_classes=an[an.group == "Blood-T"].t_marker_class.value_counts().to_dict(),
                     n_cd4_biased=int((an.cd8_minus_cd4 >= P.SPEC_TAU).sum()),
                     mono_discriminating=int(an[an.group == "Blood-Mono+Macro"].mono_vs_cd4_discriminating.sum()),
                     T_discriminating=int(an[an.group == "Blood-T"].mono_vs_cd4_discriminating.sum()),
                     mesa_direction_agree=int(an.mesa_direction_agrees_with_loyfer.sum()),
                     in_locked=int(an.in_locked_8577.sum()), in_locked_primary=int((an.in_locked_8577 & an.primary_panel_member).sum()),
                     mono_low_also_in_gran=int(an[an.group == "Blood-Mono+Macro"].loyfer_low_also_in.fillna("").str.contains("Granulocyte").sum()),
                     T_low_also_in_NK=int(an[an.group == "Blood-T"].loyfer_low_also_in.fillna("").str.contains("NK").sum())),
        primary_normalized=prim[prim.is_primary].iloc[0].to_dict(), primary_raw=praw[praw.is_primary].iloc[0].to_dict(),
        primary_by_cell=prim[prim.panel == "published_all"].set_index("cell_type")[["estimate", "donor_boot_ci_low", "donor_boot_ci_high",
                                                                                     "donor_x_set_ci_low", "donor_x_set_ci_high",
                                                                                     "label_perm_p"]].to_dict(orient="index"),
        mi_normalized=mi[["I50", "I75", "delta", "delta_ci_low", "delta_ci_high", "relative_change", "relative_ci_low",
                          "relative_ci_high"]].to_dict(orient="index"),
        mi_raw=mir[["I50", "delta", "delta_ci_low", "delta_ci_high"]].to_dict(orient="index"),
        panel_effects=eff.set_index(["cell_type", "panel"])[["mean_abs_slope", "abs_ci_low", "abs_ci_high", "mean_se_hc3",
                                                             "fraction_fdr_lt_0.05"]].reset_index().to_dict(orient="records"),
        matching=bal[["target_panel", "cell_type", "feature", "smd", "variance_ratio", "ks", "n_identity_fully_matched",
                      "n_identity_unmatched", "n_controls"]].to_dict(orient="records"),
    )
    (P.RES / "key_numbers.json").write_text(json.dumps(key, indent=2, default=str))
    print(t[t.role.str.startswith(("primary", "post hoc"))][["role", "beta_source", "panel_a", "cell_type", "estimate", "ci_low",
                                                              "ci_high", "verdict"]].round(5).to_string())
    print(t[(t.verdict == "interval excludes 0") & (t.beta_source == "normalized")][["role", "test", "panel_a", "panel_b", "cell_type",
                                                                                    "estimate", "ci_low", "ci_high"]].round(5).to_string())
    P.log_run("p06_summary", dict(n_tests=len(t)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
