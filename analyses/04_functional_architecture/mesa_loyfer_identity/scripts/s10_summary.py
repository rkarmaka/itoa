"""Stage 10: statistical_summary.csv and dataset_inventory.csv (machine-readable digest of all stages)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main() -> int:
    lock = C.verify_lock()
    feas = json.loads((C.META / "feasibility_summary.json").read_text())
    pan = json.loads((C.REF / "panel_summary.json").read_text())
    bs = pd.read_csv(C.RES / "bootstrap_summary.csv").set_index("quantity")
    perm = pd.read_csv(C.RES / "permutation_results.csv")
    sl = pd.read_csv(C.RES / "_cache/metric_slopes.csv")
    sens = pd.read_csv(C.RES / "sensitivity_analysis.csv")
    dec = pd.read_csv(C.RES / "decoder_performance.csv"); das = pd.read_csv(C.RES / "decoder_age_slopes.csv")
    grp = pd.read_csv(C.RES / "identity_mi_by_age_group.csv"); pt = pd.read_csv(C.RES / "platform_transfer.csv").iloc[0]
    diag = json.loads((C.RES / "_cache/s07_diag.json").read_text())
    rows = []
    def add(section, quantity, estimate, lo=np.nan, hi=np.nan, units="", n=np.nan, cohort="", panel="", interval="", note=""):
        rows.append(dict(section=section, quantity=quantity, estimate=estimate, ci_low=lo, ci_high=hi, units=units, n_donors=n,
                         cohort=cohort, panel=panel, interval=interval, note=note))
    add("cohort", "GSE56046 monocyte arrays (GEO)", feas["n_mono_series"], units="arrays")
    add("cohort", "GSE56581 CD4 arrays (GEO)", feas["n_cd4_series"], units="arrays")
    add("cohort", "eligible monocyte arrays (age >= 45)", feas["n_mono_eligible"], units="arrays")
    add("cohort", "claimed monocyte-CD4 pairs", feas["n_pairs_claimed"], units="participants")
    add("cohort", "verified matched pairs", feas["n_pairs_matched"], units="participants", note="genotype r>=0.90, margin>=0.20, same sex, same age")
    add("cohort", "chips shared between series", feas["chips_shared"], units="chips", note="cell type fully confounded with chip")
    add("cohort", "matched recorded age range", f"{feas['matched_age_range'][0]:.0f}-{feas['matched_age_range'][1]:.0f}", units="years")
    for r in grp.itertuples():
        add("cohort", f"matched donors, band {r.age_band}", r.n_donors, units="participants")
    add("panel", "primary identity panel", pan["primary_panel_n"], units="CpGs", panel=pan["primary_panel_sha256"][:12],
        note=f"{pan['n_mono_hyper']} monocyte-hyper, {pan['n_mono_hypo']} monocyte-hypo")
    add("panel", "450K probes after harmonization", pan["n_universe"], units="probes")
    add("panel", "LODO minimum retention (all eligible)", pan["lodo_min_retention"]["all"], units="fraction")
    add("panel", "platform transfer: MESA vs Loyfer difference correlation", pt.pearson_r, units="Pearson r")
    add("panel", "platform transfer: sign agreement", pt.sign_agreement, units="fraction")
    add("panel", "Loyfer-invariant CpGs: MESA cell-type |diff|", pt.invariant_mean_abs_mesa_diff, units="beta", n=pt.n_donors_ref_band)
    add("panel", "Loyfer between-donor identity MI (benchmark)", np.mean(lock["benchmark_loyfer_between_donor_mi"]["per_donor"]),
        lock["benchmark_loyfer_between_donor_mi"]["min"], lock["benchmark_loyfer_between_donor_mi"]["max"], "bits/CpG", 3, "Loyfer", "primary", "range")
    for q in bs.index:
        r = bs.loc[q]
        add("identity MI (primary)", q, r.estimate, r.ci_low, r.ci_high, r.units, r.n_donors, "matched", "primary", "95% paired bootstrap", f"boot bias {r.boot_bias:+.2e}")
    for r in perm.itertuples():
        add("identity MI (nulls)", f"{r.test}: {r.statistic}", r.observed, r.null_p2_5, r.null_p97_5, "bits/CpG", np.nan, "matched", "primary",
            "null 2.5-97.5%", f"p = {r.p_two_sided}")
    add("identity MI (diagnostics)", "jackknife SE of Delta I", diag["jackknife_se_delta"], units="bits/CpG")
    add("identity MI (diagnostics)", "max |leave-one-out change| in Delta I", diag["max_abs_loo_change"], units="bits/CpG")
    se = bs.loc["Delta I(75)-I(50)", "boot_sd"]
    add("identity MI (diagnostics)", "minimum detectable |Delta I| (80% power, two-sided 5%)", 2.8 * se, units="bits/CpG",
        note=f"= 2.8 x bootstrap SE; {100 * 2.8 * se / bs.loc['I(50)', 'estimate']:.1f}% of I(50)")
    for r in grp.itertuples():
        add("identity MI (bands)", f"band {r.age_band}", r.identity_mi_bits_per_cpg, r.ci_low, r.ci_high, "bits/CpG", r.n_donors, "matched", "primary",
            "95% bootstrap", f"balanced n={r.balanced_n}: {r.balanced_mean:.4f}")
    key = [("background", "all_monocytes", "Monocyte"), ("background", "matched", "Monocyte"), ("background", "matched", "CD4"),
           ("identity_primary", "all_monocytes", "Monocyte"), ("identity_primary", "matched", "Monocyte"), ("identity_primary", "matched", "CD4"),
           ("background", "matched", "Monocyte minus CD4 (paired)"), ("identity_primary", "matched", "Monocyte minus CD4 (paired)")]
    for panel, coh, cell in key:
        for m in ["residual_power", "L_N_dB", "D_young", "D_loyfer", "entropy_bits", "ce_forward_bits", "kl_forward_bits", "kl_reverse_bits"]:
            r = sl[(sl.panel == panel) & (sl.cohort == coh) & (sl.cell_type == cell) & (sl.metric == m)]
            if len(r):
                r = r.iloc[0]
                add("disorder/mismatch slopes (per decade)", f"{cell}: {m}", r.estimate_per_decade, r.boot_ci_low, r.boot_ci_high, r.units,
                    r.n_donors, coh, panel, "95% donor bootstrap", f"value at 50: {r.value_at_50:.4g}")
    for r in dec.itertuples():
        add("decoding", f"{r.decoder}: log loss", r.log_loss_bits, units="bits", n=r.n_profiles, note=f"balanced acc {r.balanced_accuracy:.3f}; AUROC {r.auroc:.3f}; bound {r.info_lower_bound_bits:.4f}")
    for r in das.itertuples():
        add("decoding (age slopes)", f"{r.cell_type}: {r.metric}", r.estimate_per_decade, r.hc3_ci_low, r.hc3_ci_high, "per decade", r.n, "matched", "primary", "HC3 95%")
    for r in sens.itertuples():
        add("sensitivity", f"{r.category}: {r.analysis}", r.delta, r.delta_ci_low, r.delta_ci_high, "bits/CpG", r.n_monocyte, r.cohort, r.panel,
            f"95% bootstrap (B={r.n_boot})", f"I_ref {r.I_ref:.4f}; contrast {r.ref_age}->{r.contrast_age}")
    out = pd.DataFrame(rows)
    out.to_csv(C.RES / "statistical_summary.csv", index=False)
    # sensitivity overview
    s = sens[sens.delta.notna() & ~sens.category.isin(["control panel", "random control panel"])]
    ov = dict(n_analyses=len(s), n_ci_include_zero=int(((s.delta_ci_low <= 0) & (s.delta_ci_high >= 0)).sum()),
              n_negative_point=int((s.delta < 0).sum()), min_delta=float(s.delta.min()), max_delta=float(s.delta.max()),
              min_lo=float(s.delta_ci_low.min()), max_hi=float(s.delta_ci_high.max()))
    rp = sens[sens.category == "random control panel"]
    ov.update(random_I50_mean=float(rp.I_ref.mean()), random_I50_range=[float(rp.I_ref.min()), float(rp.I_ref.max())],
              random_delta_range=[float(rp.delta.min()), float(rp.delta.max())])
    (C.RES / "_cache/sensitivity_overview.json").write_text(json.dumps(ov, indent=2))
    print(json.dumps(ov, indent=2))

    # dataset inventory
    inv = pd.DataFrame([
        dict(accession="GSE56046", role="primary aging dataset; monocyte cohort and matched pairs", cell_type="CD14+ monocytes (anti-CD14 beads)",
             platform="Illumina HumanMethylation450 (GPL13534)", geo_samples=feas["n_mono_series"], arrays_in_matrix=1202,
             eligible=feas["n_mono_eligible"], in_matched_cohort=feas["n_pairs_matched"],
             recorded_age="44-83 (GEO; MESA Exam 1 age); cells from Exam 5",
             normalization="authors' lumi pipeline: smooth-quantile colour adjustment, negative-control background subtraction, quantile normalization (series-specific); M-values -> beta",
             files="GSE56046_methylome_normalized.txt.gz (on disk); signal intensities streamed for paired participants",
             covariates="chip, well, racegendersite (combined code), bcell/tcell/nkcell/neutro expression scores; sex array-inferred"),
        dict(accession="GSE56581", role="second lineage (CD4+ T cells) for identity MI", cell_type="CD4+ T cells (anti-CD4 beads)",
             platform="Illumina HumanMethylation450 (GPL13534)", geo_samples=feas["n_cd4_series"], arrays_in_matrix=214, eligible=feas["n_cd4_eligible"],
             in_matched_cohort=feas["n_pairs_matched"], recorded_age="45-79 (GEO; same recorded age as the participant's monocyte array)",
             normalization="same documented lumi pipeline, normalized within this series", files="GSE56581_methylome_normalized.txt.gz, GSE56581_methylome_signal_intensities.txt.gz",
             covariates="chip, well, racegendersite, bcell/mono/nkcell/neutro expression scores (no tcell score); sex array-inferred"),
        dict(accession="GSE186458", role="independent identity reference (panel selection, polarity)", cell_type="Blood monocytes, total CD4 T (paired donors 49/51/54); CD4 naive (1), central memory (3), effector memory (3)",
             platform="WGBS (Loyfer et al. 2023), hg38 .beta", geo_samples=13, arrays_in_matrix=np.nan, eligible=13, in_matched_cohort=np.nan,
             recorded_age="core donors 50-56; subtype donors 29-69", normalization="read counts; fraction = methylated/covered reads, >= 10 reads",
             files="13 .hg38.beta files", covariates="donor, sex, age (GEO)"),
    ])
    inv.to_csv(C.RES / "dataset_inventory.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
