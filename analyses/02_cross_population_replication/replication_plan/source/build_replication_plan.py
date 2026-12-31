"""Build the draft replication matrix and power table (planning only; no ITOA run).

Reads:
- GEO series matrices (and one ArrayExpress SDRF) of the tier A datasets: sample metadata only, never beta values;
- recorded MESA effect sizes, copied into ESTIMANDS below from the reports named in each row;
- the stored outputs of the GSE131989-vs-MESA comparison (per-group slope SEs and the MESA donor selection), used to
  calibrate the power model against one observed cross-cohort case.

Writes aggregate tables only (no participant-level rows) to the output folder:
  estimands.csv, designs.csv, power.csv, calibration.csv, matrix.csv

Run from the repository root with the repository's environment, passing data paths as arguments:
  .venv/bin/python -I docs/replication_plan/source/build_replication_plan.py \
      --data-root data --comparison results/comparison/GSE131989_vs_GSE56046_cd14 --out docs/replication_plan

Power model (planning approximation, stated in docs/replication_plan/README.md):
- Information about an age effect is I = sum_i (age_i - mean age)^2 over evaluation donors, in decade^2. For MESA's
  two-band contrast (n1 donors at mean age a1, n2 at a2) this equals (a2 - a1)^2 / (1/n1 + 1/n2), so band contrasts
  and slopes sit on one scale.
- A new design with information I_new, relative to the design that produced the MESA estimate (I_basis), has
  expected z = |z_MESA| * sqrt(I_new / I_basis) / kappa, if the true per-decade effect equals MESA's. kappa is the
  ratio of residual SDs (new / MESA); kappa = 1 assumes equal residual SDs.
- Power is two-sided at alpha = 0.05 with a noncentral t on n_eval - 4 degrees of freedom.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

ALPHA = 0.05
TARGET_POWER = 0.80
DESIGN_PARAMS = 4          # intercept, age and two covariates: a placeholder until the protocol fixes covariates
REF_FRACTION = 0.15        # placeholder reference rule: youngest 15% of adult donors, at least 8, held out
REF_MIN = 8
ADULT_MIN_AGE = 18.0
MESA_WINDOW_MIN = 55.0     # MESA age at blood draw is about 55-94 (Exam 1 age + 10); reference-free contrasts use 55+
KAPPAS = (1.0, 1.5)        # 1.0: central (calibration median below 1); 1.5: above the largest calibrated ratio

# ---------------------------------------------------------------------------------------------------------------
# MESA estimands. Values copied from the reports named in `source`; z = estimate / SE, SE = (hi - lo) / 3.92
# unless `se` is given. `basis` names the design that produced the estimate (see basis_information()).
# ---------------------------------------------------------------------------------------------------------------
ESTIMANDS = [
    # id, claim, quantity, estimate, lo, hi, se, basis, cell_scope, needs, source
    ("dD", "G1", "Delta D, 65-74 vs 45-54 (1e-4 beta^2)", 4.82, 3.66, 5.74, None, "mesa_mono_band", "any", "",
     "results/itoa_framework_final/BIOLOGICAL_RESULTS.md 1.1"),
    ("dBc", "G2/G3", "Delta B_c corrected drift (1e-4 beta^2)", 0.36, 0.26, 0.46, None, "mesa_mono_band", "any", "",
     "BIOLOGICAL_RESULTS.md 1.1"),
    ("ds2", "G2", "Delta s^2 between-donor variance (1e-4 beta^2)", 4.46, 3.36, 5.36, None, "mesa_mono_band", "any", "",
     "BIOLOGICAL_RESULTS.md 1.1"),
    ("dI", "E1/E3", "Delta I(M;S) (1e-3 bits/CpG)", 1.64, 1.21, 1.97, None, "mesa_mono_band", "any", "",
     "final_robustness/EXECUTIVE_SUMMARY.md (R0)"),
    ("hannum", "C2", "Hannum CpGs, Delta B_c excess over matched controls (1e-5)", 186, 164, 214, None,
     "mesa_mono_band", "any", "clock CpGs on platform", "BIOLOGICAL_RESULTS.md 1.2"),
    ("horvath", "C2", "Horvath CpGs, Delta B_c excess (1e-5)", 12.2, 9.8, 14.8, None, "mesa_mono_band", "any",
     "clock CpGs on platform", "BIOLOGICAL_RESULTS.md 1.2"),
    ("prc2_esc", "C3", "ESC PRC2 targets, Delta s^2 excess (1e-5)", 29.3, 23.5, 34.7, None, "mesa_mono_band", "any",
     "ESC-defined set (portable)", "BIOLOGICAL_RESULTS.md 1.2"),
    ("biv_esc", "C3", "ESC bivalent, Delta s^2 excess (1e-5)", 23.0, 18.4, 27.2, None, "mesa_mono_band", "any",
     "ESC-defined set (portable)", "BIOLOGICAL_RESULTS.md 1.2"),
    ("identity", "C5", "Lineage-identity panel (locked 8,577), Delta s^2 excess (1e-5)", -78.7, -111, -45, None,
     "mesa_mono_band", "monocyte", "lineage panel for the cell type", "BIOLOGICAL_RESULTS.md 1.2"),
    ("tssa", "C6", "Active TSS, Delta s^2 excess (1e-5)", -6.4, -8.3, -4.3, None, "mesa_mono_band", "any",
     "chromatin states for the cell type", "BIOLOGICAL_RESULTS.md 1.2"),
    ("enh", "C6", "Enhancer (H3K4me1), Delta s^2 excess (1e-5)", -20.1, -27.5, -12.5, None, "mesa_mono_band", "any",
     "chromatin states for the cell type", "BIOLOGICAL_RESULTS.md 1.2"),
    ("tx", "C6", "Transcribed, Delta s^2 excess (1e-5)", -10.3, -12.5, -7.9, None, "mesa_mono_band", "any",
     "chromatin states for the cell type", "BIOLOGICAL_RESULTS.md 1.2"),
    ("zero_q", "D2", "Mean-slope zero crossing below q = 0.5 (0.114, CI 0.043-0.241)", 0.5 - 0.114, None, None,
     (0.241 - 0.114) / 1.96, "mesa_mono_band", "any", "", "tables/stage3_key_numbers.json"),
    ("Hi_lineage", "E5", "Within-donor entropy slope at lineage markers, adjusted (1e-3 bits/decade)", -1.61, -3.15,
     -0.40, None, "mesa_mono_slope_eval", "monocyte", "lineage panel for the cell type",
     "CLAIMS_REGISTER E5 (posthoc_e5 re-run)"),
    ("cd4_dB", "C8", "CD4 relative departure, +dB 65-74 vs 45-54 (paired MESA CD4)", 1.17, 0.63, 1.78, None,
     "mesa_cd4_band", "CD4", "", "final_robustness/EXECUTIVE_SUMMARY.md answer 5"),
    ("dir_rate", "matched", "Directional rate along MESA age direction, all CpGs (1e-3 beta/decade)", 0.688, None,
     None, 0.1019, "mesa_women_slope", "any", "reference-free",
     "results/comparison/GSE131989_vs_GSE56046_cd14/region_estimates.csv"),
    ("spread", "matched", "Spread trend, all CpGs (1e-5 beta^2/decade)", 13.81, None, None, 2.621,
     "mesa_women_slope", "any", "reference-free", "region_estimates.csv"),
    ("spread_prc2", "matched", "Spread trend, E029 PRC2_Strong (1e-5 beta^2/decade)", 39.10, None, None, 7.004,
     "mesa_women_slope", "monocyte", "reference-free; E029 states", "region_estimates.csv"),
]

# ---------------------------------------------------------------------------------------------------------------
# Claims register (Part I) -> what a replication needs. Estimands give power (the weakest one counts); the
# requirement keys are checked against each design in requirement_status().
# ---------------------------------------------------------------------------------------------------------------
CLAIMS = [
    ("G1", "Departure from a young reference rises with age", ["dD"], ["xs", "young_ref"]),
    ("G2", "Most of the rise is between-donor dispersion", ["ds2", "dBc"], ["xs", "young_ref"]),
    ("G3", "The systematic share grows toward the oldest band", ["dBc"], ["xs", "young_ref", "n75_30"]),
    ("G4", "The relative rise is largest at intermediate youthful methylation", ["dD"], ["xs", "young_ref"]),
    ("G5", "The rise is not linear in age (75+ unresolved in MESA, n = 90)", ["dD"], ["xs", "young_ref", "n75_90"]),
    ("C1", "Functional categories differ from matched controls", ["hannum", "prc2_esc", "tssa"],
     ["xs", "young_ref", "chromatin"]),
    ("C2", "Clock CpGs carry excess systematic change (positive control)", ["hannum", "horvath"],
     ["xs", "young_ref", "clock"]),
    ("C3", "Polycomb/bivalent CpGs show excess dispersion growth", ["prc2_esc", "biv_esc"], ["xs", "young_ref"]),
    ("C3b", "The Polycomb dispersion excess differs between cell types of the same donors", ["prc2_esc"],
     ["xs", "young_ref", "paired"]),
    ("C4", "Polycomb CpGs are relatively hypermethylated at low q (C3 power as proxy)", ["prc2_esc"],
     ["xs", "young_ref"]),
    ("C5", "Lineage-identity CpGs show less dispersion growth, not stability", ["identity"],
     ["xs", "young_ref", "lineage"]),
    ("C6", "Active TSS, enhancers and transcribed regions show less dispersion growth", ["tssa", "enh", "tx"],
     ["xs", "young_ref", "chromatin"]),
    ("C8", "CD4 departure rises, less than in the same donors' monocytes", ["cd4_dB"],
     ["xs", "young_ref", "cd4_mono_paired"]),
    ("C9", "A single total-departure metric misses components", ["hannum", "ds2"], ["xs", "young_ref", "clock"]),
    ("D1", "Direction of change depends on youthful level and CGI context (D2 power as proxy)", ["zero_q"],
     ["xs", "young_ref"]),
    ("D2", "Universal symmetric drift toward 1/2 is falsified", ["zero_q"], ["xs", "young_ref"]),
    ("D4", "Type II probe slopes exceed Type I (technical)", [], ["xs", "array"]),
    ("E1", "The information-unit split mirrors the quadratic split", ["dI"], ["xs", "young_ref"]),
    ("E3", "The pooled entropy rise is between-donor I(M;S)", ["dI"], ["xs", "young_ref"]),
    ("E4", "Within-donor entropy does not robustly rise (null; needs array-position covariates)", [],
     ["xs", "young_ref", "position"]),
    ("E5", "Divergence rises while within-donor entropy falls at lineage markers", ["Hi_lineage"],
     ["xs", "young_ref", "lineage"]),
    ("R1", "Polycomb blocks have higher joint entropy and lower TC than active TSS", [], ["read"]),
    ("R3", "The age slope of joint entropy is marginal, not dependence", [], ["read", "xs_or_long"]),
    ("V1", "Development gives large, almost entirely systematic departures", [], ["dev"]),
    ("I1", "Identity information between two cell types across age (MESA: unresolved)", [], ["xs", "paired"]),
    ("I2/I3", "Monocyte identity markers: no resistance, no excess departure", ["identity"],
     ["xs", "young_ref", "monocyte"]),
    ("I4", "Dispersion rises in both cell types, less at identity CpGs", ["ds2", "identity"],
     ["xs", "young_ref", "paired", "lineage"]),
    ("I5", "CD4 change toward the monocyte state tracks sort purity", [], ["xs", "cd4_mono_paired"]),
    ("S1", "Clocks and Polycomb CpGs differ in which component changes", ["hannum", "prc2_esc"],
     ["xs", "young_ref", "clock"]),
    ("XC", "Matched slopes: age direction and spread trend agree with MESA (55+ only)", ["dir_rate", "spread"],
     ["xs", "window55"]),
]

# Facts per dataset that the series matrices do not carry (from the manifests, data READMEs and the survey).
DATASET_FACTS = {
    # dataset: (local input, array position recorded, used before)
    "GSE131989": ("processed betas", "yes", "EXP-gse131989 runs (CD14 only)"),
    "GSE137593": ("processed betas", "no", ""),
    "GSE137594": ("processed betas", "no", ""),
    "GSE87640": ("signal intensities", "no", ""),
    "GSE79237": ("signal intensities", "yes", ""),
    "GSE59065": ("processed betas", "yes", "A2 (CD4: C2, C4 replication)"),
    "GSE252045": ("processed betas", "no", ""),
    "GSE279509": ("processed betas (dasen)", "yes", ""),
    "GSE234520": ("processed betas", "no", ""),
    "GSE112179": ("signal intensities", "no", ""),
    "GSE98203": ("processed betas", "no", ""),
    "GSE41826": ("processed betas", "no", ""),
    "GSE66351": ("raw IDATs", "yes", ""),
    "GSE110728": ("raw reads (padlock)", "n/a", ""),
    "GSE222595": ("processed betas (both cohorts combined)", "no", ""),
    "GSE104405": ("raw reads (ERRBS)", "n/a", ""),
    "GSE52112": ("signal intensities", "no", ""),
    "GSE222340": ("raw reads (WGBS, packed)", "n/a", ""),
    "E-MTAB-5463": ("raw IDATs", "yes", ""),
    "GSE289184": ("processed betas", "yes", ""),
    "GSE288076": ("processed betas", "no", ""),
}

# Strong candidates outside tier A (catalog n and age range only; ages assumed uniform over the range).
# Monocyte cohorts whose ages were read from their GEO headers (GSE273166, GSE324619, GSE201752, GSE134429,
# GSE120610, GSE270223) are in monocyte_candidates.py instead: the uniform-age assumption was wrong for GSE273166.
CANDIDATES = [
    ("GSE20242", "CD14 monocytes", "open, not in the download plan", 26, 16, 69),
    ("GSE20242", "CD4 T", "open, not in the download plan", 24, 16, 69),
    ("EGAD00010000850", "CD14, neutrophils, naive CD4 (BLUEPRINT)", "controlled (EGA)", 197, None, None),
    ("phs000741", "CD4 T (GOLDN)", "controlled (dbGaP)", 1000, None, None),
]

# ---------------------------------------------------------------------------------------------------------------
# Metadata readers (I/O only)
# ---------------------------------------------------------------------------------------------------------------

def read_series(path: Path) -> list[dict]:
    """Per-sample dict from a GEO series matrix: gsm, title, source and every 'key: value' characteristic."""
    rows: dict[str, list[list[str]]] = {}
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = line.rstrip("\n").split("\t")
                rows.setdefault(parts[0], []).append([v.strip('"') for v in parts[1:]])
    n = len(rows["!Sample_geo_accession"][0])
    samples = [{"gsm": rows["!Sample_geo_accession"][0][i], "title": rows["!Sample_title"][0][i],
                "source": rows.get("!Sample_source_name_ch1", [[""] * n])[0][i]} for i in range(n)]
    for vals in rows.get("!Sample_characteristics_ch1", []):
        for i, v in enumerate(vals):
            if ":" in v:
                k, val = v.split(":", 1)
                samples[i][k.strip().lower()] = val.strip()
    return samples


def read_sdrf(path: Path) -> list[dict]:
    with open(path, newline="", errors="replace") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        out = []
        for row in reader:
            d = {}
            for k, v in zip(header, row):
                d.setdefault(k, v)          # keep the first of duplicated column names
            out.append(d)
    return out


def num(s) -> float | None:
    if s is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else None


def processed_columns(path: Path) -> list[str]:
    with gzip.open(path, "rt", errors="replace") as fh:
        return fh.readline().rstrip("\n").split("\t")


# ---------------------------------------------------------------------------------------------------------------
# Designs: one row per dataset x cell population x donor group. Each returns a list of (donor_key, age_years).
# ---------------------------------------------------------------------------------------------------------------

def unique_by_donor(pairs):
    seen, out = set(), []
    for key, age in pairs:
        if key in seen or age is None:
            continue
        seen.add(key)
        out.append((key, age))
    return out


def designs(data: Path):
    """Yield (spec dict, list of (donor, age)). Specs carry the attributes the matrix needs."""
    def S(ds):
        p = data / ds / f"{ds}_series_matrix.txt.gz"
        return read_series(p)

    def spec(ds, pop, group, platform, **kw):
        d = dict(dataset=ds, population=pop, group=group, platform=platform, paired_with="", longitudinal="no",
                 read_level="no", developmental="no", healthy="unknown", chromatin="", lineage_panel="",
                 axis="donor age", note="")
        d.update(kw)
        return d

    # --- GSE131989: four sorted subsets, women; subjecttype 1 = RA, 2 = control; one sample per woman per subset
    g = S("GSE131989")
    pops = {"CD14": ("CD14 monocytes", "E029 (local)", "monocyte (built)"),
            "CD19": ("CD19 B cells", "E032 (Roadmap, not local)", "B (atlas type, not built)"),
            "CD4Mem": ("memory CD4 T", "E037 (Roadmap, not local)", "T (atlas type, not built)"),
            "CD4Nv": ("naive CD4 T", "E038 (Roadmap, not local)", "T (atlas type, not built)")}
    for code, (pop, chrom, lin) in pops.items():
        kept = set(processed_columns(data / "GSE131989" / f"GSE131989_{code}.processed.txt.gz"))
        rows = [s for s in g if s["sample_type"] == code]
        def in_processed(s):
            sid = f'{s["sentrix_id"]}_{s["sentrix_position"]}'
            return any(sid in c for c in kept)
        rows = [s for s in rows if in_processed(s)]
        for grp, codes in (("all (RA as covariate)", {"1", "2"}), ("controls only", {"2"})):
            pairs = [(s["gsm"], num(s["ageatblooddraw"])) for s in rows if s["subjecttype"] in codes]
            yield spec("GSE131989", pop, grp, "450K", paired_with="other GSE131989 subsets (no donor id)",
                       healthy="31 controls" if grp == "controls only" else "RA 2/3", chromatin=chrom,
                       lineage_panel=lin, note="women; submitters' processed betas"), pairs

    # --- GSE137593 / GSE137594: early-arthritis clinic, no healthy controls
    for ds, pop, chrom, lin in (("GSE137593", "CD4 T", "E034 (local; total T)", "T (atlas type, not built)"),
                                ("GSE137594", "CD19 B", "E032 (Roadmap, not local)", "B (atlas type, not built)")):
        rows = S(ds)
        pairs = [(s["title"].split(":")[0], num(s["age"])) for s in rows]
        yield spec(ds, pop, "all (diagnosis as covariate)", "EPIC", paired_with="GSE137593+GSE137594 (81 patients)",
                   healthy="none (disease controls)", chromatin=chrom, lineage_panel=lin), pairs

    # --- GSE87640: drop whole blood, the 7 submitter exclusions and technical replicates
    excl = {"P009034-16122013-TD8-01", "P009034-16122013-TDM-01", "P009034-16122013-TD4-01",
            "P008985-09102013-TDM-01", "P007821-10102013-TDM-01", "P007821-10102013-TD8-01",
            "P008946-28082013-TDM-01"}
    rows = [s for s in S("GSE87640") if s["title"] not in excl and not re.search(r"_R[2-4]$", s["title"])]
    for ct, pop, chrom, lin in (("monocytes", "CD14 monocytes", "E029 (local)", "monocyte (built)"),
                                ("CD4", "CD4 T", "E034 (local; total T)", "T (atlas type, not built)"),
                                ("CD8", "CD8 T", "E034 (local; total T)", "T (atlas type, not built)")):
        sub = [s for s in rows if s["cell type"] == ct]
        for grp, keep in (("all (IBD as covariate)", None), ("controls only", "HC")):
            pairs = [(s["patient_number"], num(s["age at sample"])) for s in sub
                     if keep is None or s["simplified_diagnosis"] == keep]
            yield spec("GSE87640", pop, grp, "450K", paired_with="CD14/CD4/CD8 per patient",
                       healthy="controls" if keep else "IBD + controls", chromatin=chrom, lineage_panel=lin,
                       note="unprocessed signal intensities"), pairs

    # --- GSE79237: healthy women, naive CD4
    pairs = [(s["gsm"], num(s["age"])) for s in S("GSE79237")]
    yield spec("GSE79237", "naive CD4 T", "healthy", "450K", healthy="yes", chromatin="E038 (Roadmap, not local)",
               lineage_panel="T (atlas type, not built)", note="women; non-normalised betas"), pairs

    # --- GSE59065: CD4 and CD8, young vs old (already in the repository; A2 used the CD4 columns)
    rows = S("GSE59065") if (data / "GSE59065" / "GSE59065_series_matrix.txt.gz").exists() else read_series(
        data / "GSE59065" / "metadata" / "GSE59065_series_matrix.txt.gz")
    for ct, pop in (("CD4", "CD4 T"), ("CD8", "CD8 T")):
        pairs = [(s["title"].split("_")[1], num(s["age (yr)"])) for s in rows if s["cell/tissue type"] == ct]
        yield spec("GSE59065", pop, "healthy (young vs old)", "450K", paired_with="CD4+CD8 per donor",
                   healthy="yes", chromatin="E034 (local; total T)", lineage_panel="T (atlas type, not built)",
                   note="already used by A2 (CD4 replication)"), pairs

    # --- GSE252045: 16 donors, 11 subsets, repeat collections; one sample per donor per cell type (first year)
    rows = sorted(S("GSE252045"), key=lambda s: s["year_collected"])
    for ct in ("cd8", "cd4", "b_cell", "nk_cell", "monocyte"):
        pairs = unique_by_donor((s["donor_id"], num(s["age"])) for s in rows if s["cell_type"] == ct)
        yield spec("GSE252045", f"{ct} (all subsets)", "healthy", "EPIC", paired_with="11 subsets per donor",
                   longitudinal="repeat draw 2021/2022", healthy="yes", note="16 donors; test-retest design"), pairs

    # --- GSE279509: cortical nuclei, 237 adults
    rows = S("GSE279509")
    for ct, pop, lin in (("NeuNPos", "NeuN+ neurons", "Neuron (atlas type, not built)"),
                         ("Sox10Pos", "SOX10+ oligodendrocyte lineage", "Oligodend (atlas type, not built)"),
                         ("IRF8Pos", "IRF8+ microglia", "none")):
        pairs = unique_by_donor((s["individual id"], num(s["age"])) for s in rows if s["cell type"] == ct)
        yield spec("GSE279509", pop, "all", "EPIC", paired_with="NeuN+/SOX10+ per individual", healthy="post-mortem",
                   chromatin="E073 (local; DLPFC tissue proxy)", lineage_panel=lin, note="dasen betas only"), pairs

    # --- GSE234520: FANS-sorted PFC nuclei (same group as GSE279509; overlap not checked)
    rows = S("GSE234520")
    for src, pop in (("NeuN+", "NeuN+ neurons"),):
        pairs = [(s["title"], num(s["age"])) for s in rows if s["source"] == src]
        yield spec("GSE234520", pop, "all", "EPIC", healthy="post-mortem", chromatin="E073 (local; tissue proxy)",
                   lineage_panel="Neuron (atlas type, not built)",
                   note="possible donor overlap with GSE279509 (not checked)"), pairs

    # --- Neuronal cohorts with diagnoses
    rows = S("GSE112179")
    for grp, keep in (("all (diagnosis as covariate)", None), ("controls only", "Control")):
        pairs = unique_by_donor((s["sampleid"].upper(), num(s["age"])) for s in rows
                                if keep is None or s["dist.dx"] == keep)
        yield spec("GSE112179", "NeuN+ neurons", grp, "EPIC", healthy="post-mortem",
                   chromatin="E073 (local; tissue proxy)", lineage_panel="Neuron (atlas type, not built)",
                   note="donors by sampleID (case-folded); repeat arrays"), pairs
    rows = [s for s in S("GSE98203") if not s["title"].startswith("OF13_")]
    for grp, keep in (("all (cohort as covariate)", None), ("controls only", "CONTROL")):
        pairs = [(s["gsm"], num(s["age"])) for s in rows if keep is None or s["cohort"] == keep]
        yield spec("GSE98203", "NeuN+ neurons", grp, "450K", healthy="post-mortem",
                   chromatin="E073 (local; tissue proxy)", lineage_panel="Neuron (atlas type, not built)",
                   note="OF13 dropped"), pairs
    rows = S("GSE41826")
    for suffix, pop, lin in (("N", "neuronal nuclei", "Neuron (atlas type, not built)"),
                             ("G", "non-neuronal nuclei (mixed glia)", "none (mixed)")):
        pairs = [(s["title"].rsplit("-", 1)[0], num(s["age"])) for s in rows if s["title"].endswith(f"-{suffix}")]
        yield spec("GSE41826", pop, "all (diagnosis as covariate)", "450K", paired_with="N/G per donor",
                   healthy="post-mortem", chromatin="E073 (local; tissue proxy)", lineage_panel=lin), pairs
    rows = S("GSE66351")
    for ct, pop, lin in (("Neuron", "neuronal nuclei", "Neuron (atlas type, not built)"),
                         ("Glia", "glial nuclei (mixed)", "none (mixed)")):
        for grp, keep in (("all (AD as covariate)", None), ("controls only", "CTRL")):
            pairs = [(s["donor_id"], num(s["age"])) for s in rows
                     if s["cell type"] == ct and (keep is None or s["diagnosis"] == keep)]
            yield spec("GSE66351", pop, grp, "450K", paired_with="neuron/glia per donor", healthy="post-mortem",
                       chromatin="E073 (local; tissue proxy)", lineage_panel=lin, note="occipital cortex"), pairs
    rows = [s for s in S("GSE110728") if s.get("replicate") == "Biological sample"]
    pairs = [(s["gsm"], num(s["age"])) for s in rows]
    yield spec("GSE110728", "NeuN+ neurons", "all (Braak as covariate)", "padlock seq (targeted)",
               read_level="short targeted reads (unchecked)", healthy="post-mortem",
               chromatin="E073 (local; tissue proxy)", lineage_panel="Neuron (atlas type, not built)",
               note="targeted CpGs only; donor ids not recorded"), pairs

    # --- Other primary cells
    for plat, fname in (("450K", "GSE222595-GPL13534"), ("EPIC", "GSE222595-GPL21145")):
        rows = read_series(data / "GSE222595" / f"{fname}_series_matrix.txt.gz")
        for depot in ("subcutaneous", "visceral"):
            pairs = [(s["gsm"], num(s["age"])) for s in rows if s["source"] == depot]
            yield spec("GSE222595", f"{depot} adipocytes", f"all ({plat} cohort; obesity as covariate)", plat,
                       paired_with="depots (pairing not checked)", healthy="obese + controls",
                       chromatin="E023/E025 (Roadmap proxies, not local)",
                       lineage_panel="Adipocytes (atlas type, not built)", note="donor ids not recorded"), pairs
    rows = S("GSE104405")
    pairs = [(s["title"], 25.0 if s["donor age"].startswith("<") else num(s["donor age"])) for s in rows]
    yield spec("GSE104405", "HSC-enriched Lin-CD34+CD38-", "healthy (young vs old)", "ERRBS",
               read_level="ERRBS reads (short)", healthy="yes", chromatin="E035/E050 (Roadmap, not local)",
               lineage_panel="none in atlas", note="two '<30' ages set to 25 for planning"), pairs
    rows = S("GSE52112")
    pairs = [(s["gsm"], num(s.get("age"))) for s in rows]
    yield spec("GSE52112", "cultured MSCs", "healthy (donor age 2-92)", "450K", healthy="yes",
               chromatin="E026 (Roadmap, not local)", lineage_panel="none in atlas",
               axis="donor age (cultured cells)", note="passage not recorded; two processing routes"), pairs
    rows = S("GSE222340")
    pairs = [(s["title"], num(s["age"])) for s in rows]
    yield spec("GSE222340", "sperm", "10 men x 2 time points", "WGBS", longitudinal="within-person, 10-18 years",
               read_level="WGBS (packed, unchecked)", healthy="yes", chromatin="none", lineage_panel="none in atlas",
               note="slope information counts 20 samples; within-person pairs are the real unit"), pairs

    # --- E-MTAB-5463: intestinal epithelium in children (SDRF)
    sd = read_sdrf(data / "E-MTAB-5463" / "E-MTAB-5463.sdrf.txt")
    seen = {}
    for r in sd:
        if "organoid" in (r.get("Characteristics[growth condition]", "") + r.get("Characteristics[cell type]", "")).lower():
            continue
        seen.setdefault(r["Characteristics[individual]"], num(r["Characteristics[age]"]))
    yield spec("E-MTAB-5463", "intestinal epithelial cells", "children (IBD as covariate)", "450K+EPIC",
               longitudinal="repeat endoscopy (some)", healthy="IBD + controls",
               chromatin="E109/E110 mucosa proxies (not local)", lineage_panel="Colon/Small-Int-Ep (atlas, not built)",
               axis="childhood age 3-17", note="two platforms; organoids dropped"), list(seen.items())

    # --- Development (not powered against MESA; listed for V1)
    rows = S("GSE289184")
    for ab, pop in (("SATB2+", "SATB2+ neurons"), ("SATB2-", "SATB2- nuclei (mixed)")):
        pairs = [(s["id"], num(s["age.years"])) for s in rows if s["antibody"] == ab]
        yield spec("GSE289184", pop, "development", "EPIC", developmental="8 pcw to 8 years", healthy="yes",
                   chromatin="E073 (local; adult tissue proxy)", lineage_panel="Neuron (atlas type, not built)",
                   axis="development"), pairs
    rows = S("GSE288076")
    pairs = [(s["gsm"], None) for s in rows]
    yield spec("GSE288076", "naive CD4 T", "development to older adult", "EPIC",
               developmental="preterm neonate to older adult (6 groups)", healthy="yes",
               chromatin="E038 (Roadmap, not local)", lineage_panel="T (atlas type, not built)",
               axis="six age groups, no exact ages"), pairs


# ---------------------------------------------------------------------------------------------------------------
# Power model (planning mathematics)
# ---------------------------------------------------------------------------------------------------------------

def information(ages_years) -> float:
    a = np.asarray(ages_years, dtype=np.float64) / 10.0
    return float(np.sum((a - a.mean()) ** 2)) if a.size > 1 else 0.0


def band_information(n1, a1, n2, a2) -> float:
    return ((a2 - a1) / 10.0) ** 2 / (1.0 / n1 + 1.0 / n2)


def mesa_eval_information() -> float:
    """MESA 1,003 evaluation donors (band counts and means from BIOLOGICAL_RESULTS.md; within-band ages assumed
    uniform over 10 years)."""
    bands = [(200, 49.6), (372, 59.4), (341, 68.8), (90, 77.7)]
    n = sum(b[0] for b in bands)
    grand = sum(b[0] * b[1] for b in bands) / n
    between = sum(b[0] * ((b[1] - grand) / 10.0) ** 2 for b in bands)
    within = n * (1.0 / 12.0)
    return between + within


def power_t(z_expected: float, df: int) -> float:
    if df < 1:
        return float("nan")
    if z_expected > 12:                 # the noncentral t is numerically unstable here; power is 1 to 3 decimals
        return 1.0
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    nct = stats.nct(df, z_expected)
    return float(nct.sf(tc) + nct.cdf(-tc))


def mde_ratio(info_ratio: float, z_mesa: float, kappa: float, df: int) -> float:
    """Smallest true effect with 80% power, as a multiple of MESA's effect."""
    if df < 1 or info_ratio <= 0:
        return float("nan")
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    lo, hi = 0.0, 200.0                 # solve power(z) = 0.8 for the noncentrality z
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_t(mid, df) < TARGET_POWER else (lo, mid)
    z_needed = hi
    return z_needed * kappa / (abs(z_mesa) * math.sqrt(info_ratio))


def requirement_status(req: str, d: dict) -> tuple[str, str]:
    """('ok' | 'prereq' | 'caveat' | 'blocked', text) for one requirement of one design row."""
    xs = d["kind"] == "cross-sectional"
    if req == "xs":
        return ("ok", "") if xs else ("blocked", "not a cross-sectional adult age design")
    if req == "xs_or_long":
        return ("ok", "") if xs or d["longitudinal"].startswith("within") else ("blocked", "no age axis")
    if req == "young_ref":
        return ("ok", "") if d["young_reference"] == "yes" else ("blocked", f"young reference: {d['young_reference']}")
    if req in ("n75_30", "n75_90"):
        need = 30 if req == "n75_30" else 90
        return ("ok", "") if d["n_75+"] >= need else ("blocked", f"{d['n_75+']} donors aged 75+ (needs {need})")
    if req == "chromatin":
        c = d["chromatin"]
        if c.startswith("none") or not c:
            return ("blocked", "no chromatin-state map for this cell type")
        if "proxy" in c:
            return ("caveat", f"chromatin states from a tissue proxy ({c})")
        if "not local" in c:
            return ("prereq", f"download Roadmap map {c.split(' ')[0]}")
        return ("ok", "")
    if req == "clock":
        p = d["platform"]
        if "450K" in p or "EPIC" in p or "WGBS" in p:
            return ("ok", "")
        if "ERRBS" in p:
            return ("caveat", "clock CpGs only partly covered by ERRBS")
        return ("blocked", "clock CpGs not measured")
    if req == "lineage":
        lp = d["lineage_panel"]
        if "(built)" in lp:
            return ("ok", "")
        if "not built" in lp:
            return ("prereq", "build a lineage panel from the Loyfer atlas (atlas type to verify)")
        return ("blocked", "no atlas lineage panel for this cell type")
    if req == "monocyte":
        return ("ok", "") if "monocyte" in d["population"].lower() else ("blocked", "monocyte-specific claim")
    if req == "paired":
        pw = d["paired_with"]
        if not pw:
            return ("blocked", "one cell type only")
        if "no donor id" in pw or "not checked" in pw:
            return ("blocked", f"pairing not recorded ({pw})")
        return ("ok", "")
    if req == "cd4_mono_paired":
        ok = d["dataset"] in ("GSE87640", "GSE252045") and any(
            t in d["population"].lower() for t in ("cd4", "monocyte"))
        if ok:
            return ("ok", "")
        if d["dataset"] == "GSE131989" and any(t in d["population"].lower() for t in ("cd4", "monocyte")):
            return ("blocked", "CD4 and CD14 from the same women, but no donor id")
        return ("blocked", "needs CD4 and monocytes from the same donors")
    if req == "array":
        return ("ok", "") if ("450K" in d["platform"] or "EPIC" in d["platform"]) else ("blocked", "not an array")
    if req == "position":
        return ("ok", "") if d["array_position"] == "yes" else ("blocked", "array position not recorded")
    if req == "read":
        return ("ok", "") if d["read_level"] != "no" else ("blocked", "no read-level data")
    if req == "dev":
        return ("ok", "") if d["developmental"] != "no" else ("blocked", "not developmental")
    if req == "window55":
        return ("ok", "") if d["n_55plus"] >= 10 else ("blocked", f"{d['n_55plus']} donors aged 55+ (needs 10)")
    raise KeyError(req)


def split_reference(pairs):
    adults = sorted((a, k) for k, a in pairs if a is not None and a >= ADULT_MIN_AGE)
    n_ref = max(REF_MIN, int(round(REF_FRACTION * len(adults))))
    if len(adults) < n_ref + 6:
        return [], [a for a, _ in adults]
    return [a for a, _ in adults[:n_ref]], [a for a, _ in adults[n_ref:]]


# ---------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--comparison", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True, help="docs/dataset_survey/catalog.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw_on_geo = {r["accession"]: ("yes" if "RAW.tar" in r["geo_supplementary"] else "no")
                  for r in csv.DictReader(open(args.catalog, newline="")) if r["geo_supplementary"]}

    # Basis designs
    basis = {
        "mesa_mono_band": band_information(200, 49.6, 341, 68.8),
        "mesa_cd4_band": band_information(40, 49.6, 54, 68.8),   # band means assumed equal to the monocyte bands
        "mesa_mono_slope_eval": mesa_eval_information(),
    }
    sel = list(csv.DictReader(open(args.comparison / "mesa_donor_selection.csv")))
    women_ages = [float(r["age_draw"]) for r in sel if r["selected"] == "True"]
    basis["mesa_women_slope"] = information(women_ages)

    est_rows = []
    for (eid, claim, qty, est, lo, hi, se, bas, scope, needs, src) in ESTIMANDS:
        se = se if se is not None else (hi - lo) / 3.92
        est_rows.append(dict(estimand=eid, claim=claim, quantity=qty, estimate=est, ci_low=lo, ci_high=hi,
                             se=round(se, 6), z_mesa=round(est / se, 2), basis=bas,
                             basis_information=round(basis[bas], 2), cell_scope=scope, needs=needs, source=src))
    write(args.out / "estimands.csv", est_rows)

    # Calibration: GSE131989 groups (CD14, 55-80 at draw, in the processed file) vs MESA women
    reg = {(r["cohort"], r["group"], r["metric"], r["region"]): r
           for r in csv.DictReader(open(args.comparison / "region_estimates.csv"))}
    g = read_series(args.data_root / "GSE131989" / "GSE131989_series_matrix.txt.gz")
    kept = set(processed_columns(args.data_root / "GSE131989" / "GSE131989_CD14.processed.txt.gz"))
    cd14 = [s for s in g if s["sample_type"] == "CD14"
            and any(f'{s["sentrix_id"]}_{s["sentrix_position"]}' in c for c in kept)]
    cal_rows = []
    for grp, code in (("controls", "2"), ("ra", "1")):
        ages = [num(s["ageatblooddraw"]) for s in cd14 if s["subjecttype"] == code
                and 55 <= num(s["ageatblooddraw"]) <= 80]
        info = information(ages)
        for metric in ("directional_rate", "spread_trend"):
            for region in ("All", "Active_TSS", "Bivalent", "Het_Quies", "Other", "PRC2_Strong", "Transcribed"):
                m = reg[("MESA", "women", metric, region)]
                o = reg[("GSE131989", grp, metric, region)]
                observed = float(o["se"]) / float(m["se"])
                predicted = math.sqrt(basis["mesa_women_slope"] / info)
                cal_rows.append(dict(group=grp, n_metadata=len(ages), n_run=o["n"], metric=metric, region=region,
                                     se_ratio_observed=round(observed, 3), se_ratio_predicted=round(predicted, 3),
                                     kappa=round(observed / predicted, 3)))
    write(args.out / "calibration.csv", cal_rows)
    kap = np.array([r["kappa"] for r in cal_rows], dtype=np.float64)

    # Designs and power
    design_rows, power_rows = [], []
    for sp, pairs in designs(args.data_root):
        ages_all = [a for _, a in pairs if a is not None]
        ref, ev = split_reference(pairs)
        did = f'{sp["dataset"]}|{sp["population"]}|{sp["group"]}'
        bands = {b: sum(1 for a in ages_all if lo <= a < hi) for b, (lo, hi) in
                 {"<18": (-5, 18), "18-44": (18, 45), "45-54": (45, 55), "55-64": (55, 65), "65-74": (65, 75),
                  "75+": (75, 200)}.items()}
        info_eval = information(ev) if len(ev) > 1 else 0.0
        info_all = information([a for a in ages_all if a >= ADULT_MIN_AGE]) if ages_all else 0.0
        row = dict(design=did, **{k: sp[k] for k in ("dataset", "population", "group", "platform", "axis")},
                   n_samples=len(pairs), n_with_age=len(ages_all),
                   age_min=round(min(ages_all), 1) if ages_all else "", age_max=round(max(ages_all), 1) if ages_all else "",
                   age_sd=round(float(np.std(ages_all, ddof=1)), 1) if len(ages_all) > 1 else "",
                   **{f"n_{k}": v for k, v in bands.items()},
                   n_ref=len(ref), ref_age_max=round(max(ref), 1) if ref else "", n_eval=len(ev),
                   young_reference="yes" if ref and max(ref) < 55 else ("no (reference older than 55)" if ref else "no (too few donors)"),
                   info_eval=round(info_eval, 2), info_all_adults=round(info_all, 2),
                   R_vs_mesa_band=round(info_eval / basis["mesa_mono_band"], 4),
                   share_eval_55plus=round(sum(a >= 55 for a in ev) / len(ev), 2) if ev else "",
                   **{k: sp[k] for k in ("paired_with", "longitudinal", "read_level", "developmental", "healthy",
                                          "chromatin", "lineage_panel", "note")})
        facts = DATASET_FACTS.get(sp["dataset"], ("", "", ""))
        if sp["developmental"] != "no":
            kind = "developmental"
        elif sp["longitudinal"].startswith("within-person"):
            kind = "longitudinal"
        elif sp["axis"] == "childhood age 3-17" or len(ev) < 6:
            kind = "other"
        else:
            kind = "cross-sectional"
        row.update(kind=kind, n_55plus=sum(1 for a in ages_all if a >= MESA_WINDOW_MIN),
                   local_input=facts[0], array_position=facts[1], used_before=facts[2],
                   raw_on_geo=raw_on_geo.get(sp["dataset"], "not in catalog"))
        design_rows.append(row)
        if kind != "cross-sectional":
            continue
        window = [a for a in ages_all if a >= MESA_WINDOW_MIN]
        for e in est_rows:
            ref_free = e["basis"] == "mesa_women_slope"
            if ref_free and len(window) < 10:
                continue
            info = information(window) if ref_free else info_eval
            n_used = len(window) if ref_free else len(ev)
            ratio = info / basis[e["basis"]]
            df = n_used - DESIGN_PARAMS
            out = dict(design=did, estimand=e["estimand"], claim=e["claim"], z_mesa=e["z_mesa"],
                       info_ratio=round(ratio, 4), n_used=n_used)
            for k in KAPPAS:
                zx = abs(e["z_mesa"]) * math.sqrt(ratio) / k
                out[f"power_k{k}"] = round(power_t(zx, df), 3)
            for k in KAPPAS:
                out[f"mde_ratio_k{k}"] = round(mde_ratio(ratio, e["z_mesa"], k, df), 2)
            power_rows.append(out)
    write(args.out / "designs.csv", design_rows)
    write(args.out / "power.csv", power_rows)

    # Claims x designs matrix (long form) and a per-claim summary
    power_ix = {(r["design"], r["estimand"]): r for r in power_rows}
    matrix_rows = []
    for cid, text, ests, reqs in CLAIMS:
        for d in design_rows:
            if d["kind"] == "other":
                continue
            checks = [requirement_status(r, d) for r in reqs]
            blockers = [t for s, t in checks if s == "blocked"]
            if "not a cross-sectional adult age design" in blockers and len(reqs) and reqs[0] == "xs" \
                    and d["kind"] != "cross-sectional":
                continue                        # design type irrelevant to this claim: leave it out
            if any(t in ("no read-level data", "not developmental") for t in blockers):
                continue
            prereqs = [t for s, t in checks if s == "prereq"]
            caveats = [t for s, t in checks if s == "caveat"]
            if d["kind"] == "cross-sectional" and d["share_eval_55plus"] != "" and d["share_eval_55plus"] < 0.5:
                caveats.append("most evaluation donors are younger than 55 (outside MESA's window)")
            if "covariate" in d["group"]:
                caveats.append("disease in the design")
            if d["used_before"]:
                caveats.append(f"used before: {d['used_before']}")
            p1 = p15 = mde = ""
            if ests and not blockers:
                rows = [power_ix.get((d["design"], e)) for e in ests]
                if all(rows):
                    p1 = min(r["power_k1.0"] for r in rows)
                    p15 = min(r["power_k1.5"] for r in rows)
                    mde = max(r["mde_ratio_k1.0"] for r in rows)
            if blockers:
                status = "blocked"
            elif not ests:
                status = "eligible (no power estimate)"
            elif p1 == "":
                status = "eligible (no power estimate)"
            elif p15 >= TARGET_POWER:
                status = "ready"
            elif p1 >= TARGET_POWER:
                status = "borderline"
            else:
                status = "underpowered"
            matrix_rows.append(dict(claim=cid, claim_text=text, design=d["design"], dataset=d["dataset"],
                                    population=d["population"], group=d["group"], status=status,
                                    power_k1=p1, power_k1_5=p15, mde_ratio_k1=mde,
                                    blockers="; ".join(blockers), prerequisites="; ".join(prereqs),
                                    caveats="; ".join(caveats)))
    write(args.out / "matrix.csv", matrix_rows)

    order = {"ready": 0, "borderline": 1, "eligible (no power estimate)": 2, "underpowered": 3, "blocked": 4}
    summary = []
    for cid, text, ests, reqs in CLAIMS:
        rows = [r for r in matrix_rows if r["claim"] == cid]
        best = {}                                # one entry per dataset x population: its best group
        for r in rows:
            key = (r["dataset"], r["population"])
            if key not in best or order[r["status"]] < order[best[key]["status"]]:
                best[key] = r
        counts = {s: sum(1 for r in best.values() if r["status"] == s) for s in order}
        def names(s):
            return "; ".join(f'{r["dataset"]} {r["population"]}' + (" (controls)" if "controls" in r["group"] else "")
                             for r in sorted(best.values(), key=lambda r: -(r["power_k1_5"] or 0))
                             if r["status"] == s)
        summary.append(dict(claim=cid, claim_text=text, estimands=" + ".join(ests) or "none",
                            n_ready=counts["ready"], n_borderline=counts["borderline"],
                            n_eligible_unpowered=counts["eligible (no power estimate)"],
                            n_underpowered=counts["underpowered"], n_blocked=counts["blocked"],
                            ready=names("ready"), borderline=names("borderline"),
                            eligible=names("eligible (no power estimate)"),
                            prerequisites="; ".join(sorted({p for r in best.values()
                                                            if r["status"] in ("ready", "borderline")
                                                            for p in r["prerequisites"].split("; ") if p}))))
    write(args.out / "matrix_summary.csv", summary)

    cand_rows = []
    for acc, pop, access, n, lo, hi in CANDIDATES:
        if lo is None:
            cand_rows.append(dict(accession=acc, population=pop, access=access, n=n, age_range="not recorded",
                                  R_vs_mesa_band_approx="", share_55plus_approx=""))
            continue
        n_ref = max(REF_MIN, int(round(REF_FRACTION * n)))
        sd_dec = (hi - lo) / math.sqrt(12) / 10.0
        lo_eval = lo + (hi - lo) * n_ref / n
        sd_eval = (hi - lo_eval) / math.sqrt(12) / 10.0
        cand_rows.append(dict(accession=acc, population=pop, access=access, n=n, age_range=f"{lo}-{hi}",
                              R_vs_mesa_band_approx=round((n - n_ref) * sd_eval ** 2 / basis["mesa_mono_band"], 3),
                              share_55plus_approx=round(max(0.0, (hi - 55) / (hi - lo_eval)), 2)))
    write(args.out / "candidates_not_downloaded.csv", cand_rows)
    write_tables(args.out / "TABLES.md", summary, design_rows, power_ix, cal_rows, cand_rows, basis)
    print(f"basis information (decade^2): { {k: round(v, 1) for k, v in basis.items()} }")
    print(f"calibration kappa over {len(kap)} ratios: median {np.median(kap):.2f}, range {kap.min():.2f}-{kap.max():.2f}")
    print(f"designs: {len(design_rows)}; power rows: {len(power_rows)}")


def md_table(header: list[str], rows: list[list]) -> str:
    def cell(v):
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).replace("|", "/")
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def write_tables(path, summary, design_rows, power_ix, cal_rows, cand_rows, basis):
    """Generated tables for README.md. Every number comes from the CSVs written in the same run."""
    parts = ["# Replication plan: generated tables",
             "",
             "Generated by `source/build_replication_plan.py`; do not edit by hand. Assumptions and reading guide: "
             "[README.md](README.md). Status counts take each dataset x population once, at its best donor group.",
             "",
             "## 1. Claims: how many tier A (plus local) designs can test each",
             "",
             "Ready: power >= 0.8 for a MESA-sized effect even with 1.5x MESA's residual SD. Borderline: >= 0.8 only "
             "at equal residual SD. Prerequisites are things to build or download before the claim can be tested.",
             ""]
    parts.append(md_table(
        ["Claim", "Statement", "Ready", "Borderline", "Under-powered", "No estimate", "Blocked",
         "Ready designs (eligible ones where no estimate exists)", "Prerequisites"],
        [[s["claim"], s["claim_text"], s["n_ready"], s["n_borderline"], s["n_underpowered"],
          s["n_eligible_unpowered"], s["n_blocked"], s["ready"] or s["eligible"] or "none", s["prerequisites"]]
         for s in summary]))
    parts += ["", "## 2. Cross-sectional designs",
              "",
              "R: age information of the evaluation donors relative to MESA's 65-74 vs 45-54 monocyte contrast "
              "(R = 1 matches MESA). MDE: smallest true effect on Delta D detectable with 80% power, as a multiple of "
              "MESA's effect, at residual-SD ratio 1 and 1.5. Reference: placeholder rule (youngest 15% of adult "
              "donors, at least 8).", ""]
    xs = [d for d in design_rows if d["kind"] == "cross-sectional"]
    xs.sort(key=lambda d: -d["R_vs_mesa_band"])
    rows = []
    for d in xs:
        p = power_ix.get((d["design"], "dD"), {})
        rows.append([d["dataset"], d["population"], d["group"], d["platform"], d["n_eval"],
                     f'{d["age_min"]}-{d["age_max"]}', d["n_ref"], d["young_reference"], d["R_vs_mesa_band"],
                     p.get("mde_ratio_k1.0", ""), p.get("mde_ratio_k1.5", ""), d["share_eval_55plus"], d["n_75+"],
                     d["local_input"], d["raw_on_geo"], d["used_before"]])
    parts.append(md_table(["Dataset", "Population", "Donors", "Platform", "n eval", "Ages", "n ref", "Young ref",
                           "R", "MDE k=1", "MDE k=1.5", "Share 55+", "n 75+", "Local input", "RAW on GEO",
                           "Used before"], rows))
    parts += ["", "## 3. Other designs (read level, longitudinal, development, childhood)", ""]
    other = [d for d in design_rows if d["kind"] != "cross-sectional"] + \
            [d for d in xs if d["read_level"] != "no"]
    parts.append(md_table(["Dataset", "Population", "Kind", "n", "Ages", "Read level", "Longitudinal",
                           "Developmental", "Local input"],
                          [[d["dataset"], d["population"], d["kind"], d["n_samples"],
                            f'{d["age_min"]}-{d["age_max"]}' if d["age_min"] != "" else d["axis"], d["read_level"],
                            d["longitudinal"], d["developmental"], d["local_input"]] for d in other]))
    parts += ["", "## 4. Calibration against the GSE131989 vs MESA comparison", "",
              "kappa = observed SE ratio (GSE131989 group / MESA women) divided by the ratio the model predicts from "
              "donor counts and ages alone. kappa < 1: the model was conservative.", ""]
    cal = {}
    for r in cal_rows:
        cal.setdefault((r["group"], r["metric"]), []).append(r["kappa"])
    parts.append(md_table(["Group", "Measure", "Donors", "kappa median", "kappa range (7 regions)"],
                          [[g, m, next(r["n_run"] for r in cal_rows if r["group"] == g), f"{np.median(v):.2f}",
                            f"{min(v):.2f}-{max(v):.2f}"] for (g, m), v in cal.items()]))
    parts += ["", "## 5. Candidates not downloaded (approximate: catalog n and range, ages assumed uniform)", "",
              "Monocyte cohorts with ages read from GEO are in MONOCYTE_OPTIONS.md.", ""]
    parts.append(md_table(["Accession", "Population", "Access", "n", "Ages", "R approx", "Share 55+ approx"],
                          [[c["accession"], c["population"], c["access"], c["n"], c["age_range"],
                            c["R_vs_mesa_band_approx"], c["share_55plus_approx"]] for c in cand_rows]))
    parts += ["", "## 6. Basis designs (age information, decade squared)", ""]
    parts.append(md_table(["Basis", "Information"], [[k, f"{v:.1f}"] for k, v in basis.items()]))
    path.write_text("\n".join(parts) + "\n")


def write(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
