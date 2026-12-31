"""Identity-fidelity study, stage 01: audit (metadata only; no methylation values, no age effects).

Writes to results/identity_fidelity/01_audit/:
  lineage_crosswalk.csv       source label, tissue, isolation/gating text, donors and mapping strength
  loyfer_core_samples.csv     the 18 atlas profiles (6 lineages x 3 donors) used for marker selection
  mesa_donors.csv             MESA CD14+ donors: recorded age, frozen reference role, chip, covariates
  mesa_age_support.csv        evaluation/reference donors per 5-year recorded-age band
  mesa_chip_support.csv       per chip: evaluation donors, age range, usable-coverage flag
  mesa_contamination_by_band.csv  contamination enrichment scores by age band (covariate support)
  cd4_gse56581_audit.csv      GSE56581 CD4+ samples and their pairing with GSE56046 participants
  cd4_paired_age_support.csv  paired monocyte/CD4 participants by age band
  roy_reuse.csv               Roy phase-1 profiles reused for the transfer check (age not used)
  audit_summary.json, summary.md
Usage: .venv/bin/python -I analyses/identity_fidelity/01_audit.py [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itoa.io.geo import metadata  # noqa: E402

BANDS = [45, 50, 55, 60, 65, 70, 75, 80]


def band(age):
    return (np.floor(np.asarray(age, dtype=float) / 5) * 5).astype(int)


def mesa_tables(out: Path) -> dict:
    m = metadata(C.MESA_SERIES)
    split = pd.read_csv(C.MESA_SPLIT, dtype={"DonorID": str})
    m = m.merge(split[["GSM", "Role"]], on="GSM", how="left")
    m["Role"] = m.Role.fillna("not_eligible")
    for c in C.CONTAMINATION:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["age_band"] = band(m.ExactAge)
    cols = ["GSM", "DonorID", "ExactAge", "age_band", "Role", "chip", "well", "racegendersite"] + C.CONTAMINATION
    m[cols].to_csv(out / "mesa_donors.csv", index=False)
    ev = m[m.Role == "evaluation"]; ref = m[m.Role == "reference"]
    sup = m[m.Role != "not_eligible"].groupby(["age_band", "Role"]).size().unstack(fill_value=0)
    sup.to_csv(out / "mesa_age_support.csv")
    # chip support among evaluation donors
    g = ev.groupby("chip")
    chips = pd.DataFrame({"n_eval": g.size(), "age_min": g.ExactAge.min(), "age_max": g.ExactAge.max(),
                          "n_under60": g.ExactAge.apply(lambda a: int((a < 60).sum())),
                          "n_70plus": g.ExactAge.apply(lambda a: int((a >= 70).sum()))})
    chips["usable_age_coverage"] = (chips.n_under60 >= C.USABLE_CHIP["min_eval_under60"]) & \
                                   (chips.n_70plus >= C.USABLE_CHIP["min_eval_70plus"])
    chips.to_csv(out / "mesa_chip_support.csv")
    # share of recorded-age variance explained by chip (evaluation donors)
    y = ev.ExactAge.to_numpy(float)
    Xc = pd.get_dummies(ev.chip, dtype=float).to_numpy()
    fit = Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
    r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    n, k = len(y), Xc.shape[1]
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    # recorded age vs racegendersite (categorical; the code combines race, sex and site)
    rgs = ev.groupby("racegendersite").ExactAge.agg(["size", "mean", "min", "max"])
    rgs.to_csv(out / "mesa_age_by_racegendersite.csv")
    cont = ev.groupby("age_band")[C.CONTAMINATION].median()
    cont.to_csv(out / "mesa_contamination_by_band.csv")
    spearman = {c: float(ev[["ExactAge", c]].corr(method="spearman").iloc[0, 1]) for c in C.CONTAMINATION}
    return dict(
        n_series_samples=len(m), n_eligible=int((m.Role != "not_eligible").sum()),
        n_reference=len(ref), n_evaluation=len(ev),
        not_eligible=m.loc[m.Role == "not_eligible", ["GSM", "ExactAge"]].to_dict("records"),
        reference_age_range=[float(ref.ExactAge.min()), float(ref.ExactAge.max())],
        evaluation_age_range=[float(ev.ExactAge.min()), float(ev.ExactAge.max())],
        evaluation_in_reference_band=int((ev.age_band == 45).sum()),
        evaluation_age_ge70=int((ev.ExactAge >= 70).sum()),
        n_chips=int(ev.chip.nunique()), donors_per_chip_median=float(g.size().median()),
        singleton_chips=int((g.size() == 1).sum()),
        chip_r2_age=float(r2), chip_adj_r2_age=float(adj),
        usable_chips=int(chips.usable_age_coverage.sum()),
        eval_in_usable_chips=int(chips.loc[chips.usable_age_coverage, "n_eval"].sum()),
        n_racegendersite_codes=int(ev.racegendersite.nunique()),
        contamination_missing=int(ev[C.CONTAMINATION].isna().any(axis=1).sum()),
        contamination_spearman_with_age=spearman,
        age_definition=("GEO describes the cohort as aged 44-83 at Exam 1; monocytes were isolated at Exam 5. "
                        "The recorded age is used as given; the collection age is later by the exam interval."),
        normalization="lumi color-bias smooth quantile, negative-control background subtraction, quantile normalization; no chip correction stated",
        smoking_available=False)


def cd4_tables(out: Path, mesa: pd.DataFrame) -> dict:
    if not C.CD4_SERIES.exists():
        return dict(status="series matrix not on disk")
    c = metadata(C.CD4_SERIES).rename(columns={"chip id": "chip", "well id": "well"})
    c["age_band"] = band(c.ExactAge)
    keep = [k for k in ["GSM", "Title", "DonorID", "ExactAge", "age_band", "chip", "racegendersite"] + C.CONTAMINATION
            + ["mono"] if k in c]
    c = c[keep].merge(mesa[["DonorID", "GSM", "ExactAge", "chip", "Role"]].rename(
        columns={"GSM": "mono_GSM", "ExactAge": "mono_age", "chip": "mono_chip", "Role": "mono_role"}),
        on="DonorID", how="left")
    c["paired"] = c.mono_GSM.notna()
    c.to_csv(out / "cd4_gse56581_audit.csv", index=False)
    p = c[c.paired]
    sup = p.groupby("age_band").size().rename("paired_participants")
    sup.to_csv(out / "cd4_paired_age_support.csv")
    return dict(n_samples=len(c), n_participants=int(c.DonorID.nunique()), n_paired_with_monocytes=int(c.paired.sum()),
                age_range=[float(c.ExactAge.min()), float(c.ExactAge.max())],
                paired_age_agrees=int((p.ExactAge == p.mono_age).sum()),
                paired_same_chip=int((p.chip == p.mono_chip).sum()) if "chip" in p else None,
                paired_age_lt60=int((p.ExactAge < 60).sum()), paired_age_ge70=int((p.ExactAge >= 70).sum()),
                paired_in_mono_reference=int((p.mono_role == "reference").sum()),
                n_chips=int(c.chip.nunique()) if "chip" in c else None,
                fields=list(c.columns))


def crosswalk(man: pd.DataFrame, cd4: dict) -> pd.DataFrame:
    loy = man[(man.dataset == "GSE186458")]
    roy = man[(man.dataset == "GSE184269") & (man.profile_kind == "sorted_cell_type")]
    def ldon(pop):
        s = loy[loy.sample_title.str.match(rf"^{pop}-Z")]
        return int(s.donor_id_original.nunique())
    def rdon(ct):
        s = roy[(roy.cell_type_harmonized == ct) & (roy.cohort_source.str.contains("GEO", na=False))]
        return int(s.donor_id_original.nunique())
    loyfer_gate = "FACS-sorted from healthy blood donors (GEO treatment protocol: antibodies + FACS; purity by marker mRNA); gate markers not stated in GEO"
    roy_gate = "magnetic beads + flow cytometry (GEO overall design); gate markers not stated in GEO"
    rows = [
        ("Monocyte", "Loyfer GSE186458", "Blood-Monocytes", "blood", loyfer_gate, ldon("Blood-Monocytes"), "reference lineage", "atlas target"),
        ("Monocyte", "Roy GSE184269 ph1", "Monocytes (Mono/mono)", "PBMC", roy_gate, rdon("Monocyte"), "strong", "CD14+ gate assumed from source label; not stated"),
        ("Monocyte", "MESA GSE56046", "CD14+ cell", "PBMC (CPT tubes)", "anti-CD14 magnetic beads, AutoMACS (GEO extract protocol)", 1202, "strong",
         "bead CD14+ selection; residual neutrophil/B/T/NK signal estimated from expression enrichment scores"),
        ("Granulocyte", "Loyfer GSE186458", "Blood-Granulocytes", "blood", loyfer_gate, ldon("Blood-Granulocytes"), "reference lineage", "comparator"),
        ("Granulocyte", "Roy GSE184269 ph1", "Granulocytes", "whole blood", roy_gate, rdon("Granulocyte"), "strong", "not in the decoding cache; not used"),
        ("B", "Loyfer GSE186458", "Blood-B", "blood", loyfer_gate, ldon("Blood-B"), "reference lineage", "comparator; total B (naive + memory not separated)"),
        ("B", "Roy GSE184269 ph1", "Naive B", "PBMC", roy_gate, rdon("Naive_B"), "moderate", "naive subset of the atlas total-B gate"),
        ("NK", "Loyfer GSE186458", "Blood-NK", "blood", loyfer_gate, ldon("Blood-NK"), "reference lineage", "comparator"),
        ("NK", "Roy GSE184269 ph1", "Natural Killer cells", "PBMC", roy_gate, rdon("NK"), "strong", ""),
        ("CD4_T", "Loyfer GSE186458", "Blood-T-CD4", "blood", loyfer_gate, ldon("Blood-T-CD4"), "reference lineage", "comparator; total CD4 (naive + memory)"),
        ("CD4_T", "Roy GSE184269 ph1", "Naive CD4", "PBMC", roy_gate, rdon("Naive_CD4_T"), "moderate", "naive subset of the atlas total-CD4 gate"),
        ("CD4_T", "MESA GSE56581", "CD4+ T cell", "PBMC", "anti-CD4 magnetic beads (series text; verify)", cd4.get("n_participants", "NA"),
         "moderate-strong", "broad CD4+ population; compatible with atlas total CD4"),
        ("CD8_T", "Loyfer GSE186458", "Blood-T-CD8", "blood", loyfer_gate, ldon("Blood-T-CD8"), "reference lineage", "comparator; total CD8"),
        ("CD8_T", "Roy GSE184269 ph1", "Naive CD8", "PBMC", roy_gate, rdon("Naive_CD8_T"), "moderate", "not in the decoding cache; not used"),
    ]
    return pd.DataFrame(rows, columns=["lineage", "dataset", "source_label", "tissue", "isolation_or_gating", "donors",
                                       "mapping_strength", "notes"])


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    out = C.prepare(C.AUDIT, a.overwrite)
    man = pd.read_csv(C.FEAS_MANIFEST, dtype=str)
    # Loyfer core samples
    loy = man[man.dataset == "GSE186458"].copy()
    rows = []
    for lin, pop in C.LOYFER_POPULATION.items():
        s = loy[loy.sample_title.str.match(rf"^{pop}-Z")]
        for _, r in s.iterrows():
            rows.append(dict(lineage=lin, gsm=r.sample_id, title=r.sample_title, donor=r.donor_id_original,
                             age=r.age_years, sex=r.sex, purity=r.purity_estimate, depth=r.cpg_depth_mean,
                             pct_ge10x=r.pct_cpg_ge10x))
    core = pd.DataFrame(rows); core.to_csv(out / "loyfer_core_samples.csv", index=False)
    donors = sorted(core.donor.unique())
    paired = core.groupby("donor").lineage.nunique().eq(len(C.LINEAGES)).all()
    mesa = mesa_tables(out)
    m = pd.read_csv(out / "mesa_donors.csv", dtype={"DonorID": str})
    cd4 = cd4_tables(out, m)
    cw = crosswalk(man, cd4); cw.to_csv(out / "lineage_crosswalk.csv", index=False)
    # Roy reuse (no ages used downstream)
    pred = pd.read_csv(C.ROY_PREDICTIONS)
    pred = pred[pred.scheme == "leave_one_donor_out"][["gsm", "donor", "experiment", "true_cell_type"]]
    pred.to_csv(out / "roy_reuse.csv", index=False)
    wb = pd.read_csv(C.REPO / "results/identity_feasibility/within_batch_overlap.csv")
    summary = dict(loyfer=dict(n_profiles=len(core), donors=donors, all_lineages_per_donor=bool(paired),
                               donor_ages=core.groupby("donor").age.first().to_dict(),
                               min_pct_ge10x=float(core.pct_ge10x.astype(float).min())),
                   mesa_monocyte=mesa, mesa_cd4=cd4,
                   roy=dict(n_profiles=len(pred), n_donors=int(pred.donor.nunique()),
                            by_type=pred.true_cell_type.value_counts().to_dict(),
                            note="Age comparison exploratory only: within experiment 2, 2 younger and 2 older men have all four types."))
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_summary(out, summary, cw)
    print(json.dumps(summary, indent=1, default=str)[:4000])
    return 0


def write_summary(out: Path, s: dict, cw: pd.DataFrame) -> None:
    mm, cd = s["mesa_monocyte"], s["mesa_cd4"]
    L = ["# Identity-fidelity study — stage 01 audit (metadata only)", "",
         "No methylation values and no age effects were examined in this stage.", "",
         "## Lineage crosswalk", "",
         C.md_table(list(cw.columns), cw.astype(str).values.tolist()), "",
         "## Loyfer atlas (marker definition)", "",
         f"- {s['loyfer']['n_profiles']} profiles: 6 lineages x donors {', '.join(map(str, s['loyfer']['donors']))} "
         f"(ages {s['loyfer']['donor_ages']}); every donor contributes every lineage: {s['loyfer']['all_lineages_per_donor']}.",
         "- Marker stability can be assessed only across these three donors (paired design); leave-one-donor-out leaves two.", "",
         "## MESA CD14+ monocytes (GSE56046; primary age test)", "",
         f"- {mm['n_series_samples']} samples; {mm['n_eligible']} with recorded age >= 45; frozen reference "
         f"{mm['n_reference']} donors (recorded age {mm['reference_age_range'][0]:.0f}–{mm['reference_age_range'][1]:.0f}); "
         f"{mm['n_evaluation']} evaluation donors ({mm['evaluation_age_range'][0]:.0f}–{mm['evaluation_age_range'][1]:.0f}), "
         f"including {mm['evaluation_in_reference_band']} separate donors in the 45–49 band and {mm['evaluation_age_ge70']} aged >= 70.",
         f"- Age definition: {mm['age_definition']}",
         f"- Processing: {mm['n_chips']} chips (median {mm['donors_per_chip_median']:.0f} evaluation donors per chip; "
         f"{mm['singleton_chips']} singleton chips). Chip explains R² = {mm['chip_r2_age']:.3f} of recorded-age variance "
         f"(adjusted {mm['chip_adj_r2_age']:.3f}). {mm['usable_chips']} chips have >= 2 evaluation donors < 60 and >= 2 aged >= 70 "
         f"({mm['eval_in_usable_chips']} evaluation donors).",
         f"- Normalization: {mm['normalization']}.",
         f"- Covariates available: racegendersite ({mm['n_racegendersite_codes']} codes; race, sex and site are combined and cannot be separated), "
         f"contamination enrichment scores {', '.join(C.CONTAMINATION)} (missing for {mm['contamination_missing']} evaluation donors), chip. "
         "Smoking is not in the GEO record.",
         "- Spearman correlation of contamination scores with recorded age: "
         + ", ".join(f"{k} {v:+.3f}" for k, v in mm["contamination_spearman_with_age"].items()) + ".", "",
         "## MESA CD4+ T cells (GSE56581; optional second lineage)", ""]
    if "n_samples" in cd:
        L += [f"- {cd['n_samples']} samples / {cd['n_participants']} participants; recorded age {cd['age_range'][0]:.0f}–{cd['age_range'][1]:.0f}.",
              f"- Pairing by participant id with GSE56046: {cd['n_paired_with_monocytes']} paired; recorded age identical in "
              f"{cd['paired_age_agrees']}; same chip as the monocyte array in {cd['paired_same_chip']}.",
              f"- Paired participants aged < 60: {cd['paired_age_lt60']}; aged >= 70: {cd['paired_age_ge70']}; "
              f"in the monocyte reference set: {cd['paired_in_mono_reference']}.",
              "- The CD4 methylation matrix is not on disk; the label-information analysis is not run in this pass."]
    else:
        L += [f"- {cd.get('status')}"]
    L += ["", "## Roy GSE184269 phase 1 (transfer check only)", "",
          f"- {s['roy']['n_profiles']} profiles from {s['roy']['n_donors']} donors reused from the donor-held-out decoding "
          f"({s['roy']['by_type']}); age is not used. {s['roy']['note']}"]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
