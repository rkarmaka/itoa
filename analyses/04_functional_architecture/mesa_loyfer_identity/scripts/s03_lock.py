"""Stage 03: lock panels, cohorts, constants and the analysis plan before any age-dependent statistic.

Writes reference/lock.json and reference/analysis_plan.md. Later stages call common.verify_lock().
The Loyfer between-donor spread of identity MI on the primary panel is recorded here as a
descriptive benchmark (it is not an equivalence margin; no equivalence test is prespecified).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

from itoa.statistics import identity_information as ii  # noqa: E402

PLAN = """# Analysis plan (locked {when})

Written before any age-dependent MESA statistic was computed. Constants: `scripts/common.py`
(SHA-256 of the constants dictionary in `lock.json`).

## Cohorts
* **Matched cohort (primary joint analysis):** {n_matched} participants with an eligible monocyte (GSE56046) and CD4+ (GSE56581)
  array, identical recorded age, identical array-inferred sex and genotype-verified pairing (65 SNP probes).
* **Monocyte cohort (independent monocyte aging analysis):** all {n_mono} eligible monocyte arrays.
* Recorded age is the GEO age (described as MESA Exam 1 age; cells were collected at Exam 5).
* Age bands (rule: provisional 45-54/55-64/65-74/75+, merge bands with < 20 matched donors into the younger neighbour): {bands}.
* Evaluation grid: integer ages {grid0:.0f}-{grid1:.0f} (2.5th-97.5th percentile of matched recorded age). No extrapolation.

## Primary estimand
I_id(a) = mean_j [h(pbar_j(a)) - (h(p_mono,j(a)) + h(p_CD4,j(a)))/2], bits/CpG, equal priors, on the locked
primary panel ({panel_label}, {panel_n} CpGs). p_c,j(a) from per-CpG OLS within cell type on the matched cohort:
beta ~ 1 + (age - 50)/10 + array-inferred sex (centred); predictions at the cohort sex mix, bounded to [0, 1]
(clipped predictions counted). Primary contrast: Delta = I(75) - I(50); per decade = Delta / 2.5.
Retention R(a) = I(a) / I(50). Uncertainty: paired donor bootstrap (B = {n_boot}, seed {boot_seed}), both profiles of a
participant resampled together, models refitted in every replicate; 95% percentile intervals.

## Interpretation rule
Delta CI entirely < 0: identity distinguishability decreased; entirely > 0: increased; otherwise unresolved.
A CI including 0 is not evidence of retention. No equivalence margin is prespecified. The Loyfer between-donor
range of identity MI on the primary panel ({bench_lo:.4f}-{bench_hi:.4f} bits/CpG across the 3 paired atlas donors) is
reported only as a descriptive scale.

## Secondary and sensitivity analyses (all prespecified)
Age bands with balanced subsampling (n = smallest band, {n_bal} draws); quadratic age model; unadjusted (age only);
fully adjusted (+ contamination scores of the cell type + racegendersite); sex-stratified; all 214 claimed pairs;
unpaired (all eligible monocytes vs all CD4); alternative panel sizes (100/500/1000/5000/all); high-confidence margin >= 0.5;
existing locked monocyte panel; subtype-variable identity CpGs; alternative CD4 references (naive, central memory,
effector memory, pooled); Loyfer-invariant and 20 random control panels; raw-intensity betas (no quantile
normalization; matched cohort); alternative reference ages {alt_ref}; clipping eps {clips}; age permutation
({n_perm}, pairs keep a shared age); within-participant identity-label swap ({n_perm}); leave-one-donor-out influence;
exclusion of the sparsely sampled oldest ages (>= 75).

## Disorder and mismatch metrics (identity panel and a fixed random background panel of {n_bg} CpGs)
Residual dispersion N_i = mean_j r_ij^2 with leave-one-out residuals from per-CpG beta ~ age + sex within cell type
(cohort as stated); L_N = 10 log10(N / mean N of 45-54 donors). Reference mismatch D_ic = mean_j (beta - q_Loyfer)^2 and
against the same-platform 45-54 MESA mean (leave-one-out for band donors). Per-CpG decomposition D = (mean - q)^2 + Var
within age bands. Entropy H_i = mean_j h(beta_ij); pooled entropy and I(M;S) within bands. Cross-entropy CE(q, beta) =
H(q) + KL(q || beta), forward direction (reference first), reverse KL alongside with q clipped at eps. Donor-level
slopes per decade by OLS with HC3 and donor-bootstrap intervals.

## Decoders
(i) Loyfer-fixed decoder: atlas-axis coordinate t_i = sum_j (beta_ij - q_CD4,j)(q_mono,j - q_CD4,j) / sum_j (q_mono,j - q_CD4,j)^2
and the sign rule; no MESA fitting. (ii) MESA-trained ridge logistic decoder, 10-fold participant-grouped CV
(both profiles of a participant in the same fold), penalty chosen by inner grouped CV; metrics: balanced accuracy,
AUROC, log loss (bits), calibration, margins, decoder lower bound 1 + E[log2 q(C|X)]; by age band; younger-trained
(<= 59) decoder tested on >= 60 and on held-out younger participants.
"""


def main() -> int:
    if C.LOCK_FILE.exists():
        raise SystemExit("lock already exists; refuse to overwrite (write a new dated lock by hand if needed)")
    feas = json.loads((C.META / "feasibility_summary.json").read_text())
    pan = json.loads((C.REF / "panel_summary.json").read_text())
    ref = pd.read_csv(C.RES / "locked_mesa_identity_cpgs.csv", index_col=0)
    # Loyfer between-donor MI benchmark on the primary panel
    mi_d = [float(ii.identity_mi(ref[f"mono_d{d}"], ref[f"cd4_d{d}"]).mean()) for d in ("49", "51", "54")]
    files = ["results/locked_mesa_identity_cpgs.csv", "reference/panels.json", "reference/panel_definitions.csv",
             "metadata/matched_donors_with_ids.csv", "metadata/sample_metadata_harmonized_with_ids.csv"]
    when = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lock = dict(written_utc=when, constants=C.constants(), constants_sha256=C.constants_hash(),
                files_sha256={f: C.sha256(C.ROOT / f) for f in files},
                primary_panel=dict(label=pan["primary_panel_label"], n=pan["primary_panel_n"], sha256=pan["primary_panel_sha256"]),
                cohorts=dict(matched=feas["n_pairs_matched"], monocyte=feas["n_mono_eligible"], bands=feas["final_bands"],
                             grid=feas["grid"]),
                benchmark_loyfer_between_donor_mi=dict(per_donor=mi_d, min=min(mi_d), max=max(mi_d)),
                primary_model="per-CpG OLS beta ~ 1 + (age-50)/10 + sex_inferred (centred) within cell type, matched cohort",
                primary_contrast="I(75) - I(50); per decade = /2.5", equivalence_margin=None)
    C.LOCK_FILE.write_text(json.dumps(lock, indent=2, default=str))
    (C.REF / "analysis_plan.md").write_text(PLAN.format(
        when=when, n_matched=feas["n_pairs_matched"], n_mono=feas["n_mono_eligible"], bands=", ".join(feas["final_bands"]),
        grid0=feas["grid"][0], grid1=feas["grid"][1], panel_label=pan["primary_panel_label"], panel_n=pan["primary_panel_n"],
        n_boot=C.N_BOOT, boot_seed=C.BOOT_SEED, bench_lo=min(mi_d), bench_hi=max(mi_d), n_bal=C.N_BALANCED,
        alt_ref=C.ALT_REF_AGES, clips=C.CLIP_SENSITIVITY, n_perm=C.N_PERM, n_bg=C.N_BACKGROUND))
    print(json.dumps({k: v for k, v in lock.items() if k != "constants"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
