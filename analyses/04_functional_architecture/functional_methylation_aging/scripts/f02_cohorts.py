"""Stage f02: cohorts, held-out younger reference subsets and baseline (younger-reference) CpG features.

Cohorts (inherited from the base analysis, read-only):
  paired   211 genotype-verified participants with an eligible monocyte and CD4 array (recorded MESA Exam 1 age).
  monocyte 1,200 eligible monocyte arrays (GSE56046).
Held-out reference subsets (seeded, stratified by array-inferred sex), used ONLY for matching features and as the
younger reference profile, and excluded from every outcome model of the primary analysis:
  R_pair = 50% of paired participants aged 45-54 (their monocyte and CD4 arrays).
  R_mono = R_pair plus 50% of the other eligible monocyte participants aged 45-54.
Outcome sets: paired outcome = paired minus R_pair; monocyte outcome = all eligible monocytes minus R_mono.

Baseline features per CpG (no age statistic is computed): mean and log SD of beta in the reference subset
(monocyte from R_mono, CD4 from R_pair); 'same-sample' versions from all 45-54 paired participants (sensitivity only).
Outputs: reference/cohorts.csv (donor codes), metadata/cohorts_with_ids.csv (participant ids; not packaged),
reference/baseline_features.csv.gz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

from itoa.statistics import category_aging as ca  # noqa: E402

BA = F.BA


def load_rows(key: str, participants, probes, chunk: int = 20000) -> np.ndarray:
    c = BA.caches()[key]
    col = {s: i for i, s in enumerate(c["samples"].astype(str))}
    cols = np.array([col[str(p)] for p in participants])
    ri = BA.row_index(key); rows = np.array([ri[p] for p in probes])
    out = np.empty((len(cols), len(rows)), dtype=np.float64)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]; o = np.argsort(r)
        blk = np.asarray(c["beta"][r[o]])[:, cols].astype(np.float64)
        tmp = np.empty_like(blk); tmp[o] = blk; out[:, s:s + chunk] = tmp.T
    if not np.isfinite(out).all():
        raise SystemExit(f"non-finite beta in {key}")
    return out


def main() -> int:
    pairs = BA.matched(); mono = BA.monocytes()
    young = lambda a: (a >= F.YOUNG_BAND[0]) & (a <= F.YOUNG_BAND[1])  # noqa: E731
    yp = young(pairs.age.to_numpy())
    rp = np.zeros(len(pairs), dtype=bool)
    rp[np.flatnonzero(yp)] = ca.stratified_subset(pairs.female.to_numpy()[yp], F.REFERENCE_FRACTION, F.REFERENCE_SEED)
    r_pair = set(pairs.participant[rp])
    other = (~mono.participant.isin(set(pairs.participant))) & young(mono.age.to_numpy())
    ro = np.zeros(len(mono), dtype=bool)
    ro[np.flatnonzero(other)] = ca.stratified_subset(mono.female.to_numpy()[other.to_numpy()], F.REFERENCE_FRACTION,
                                                     F.REFERENCE_SEED + 1)
    r_mono = r_pair | set(mono.participant[ro])
    band = lambda a: pd.cut(a, [b[0] - 0.5 for b in F.AGE_BANDS] + [200], labels=[f"{a}-{b}" if b < 120 else f"{a}+"  # noqa: E731
                                                                                for a, b in F.AGE_BANDS]).astype(str)
    rows = []
    for d, cohort, R in ((pairs, "paired", r_pair), (mono, "monocyte", r_mono)):
        for r in d.itertuples():
            rows.append(dict(cohort=cohort, donor_code=r.donor_code, participant=r.participant, age=r.age, female=r.female,
                             role="reference" if r.participant in R else "outcome"))
    co = pd.DataFrame(rows)
    co["age_band"] = band(co.age.to_numpy())
    (F.ROOT / "metadata").mkdir(exist_ok=True)
    co.to_csv(F.ROOT / "metadata/cohorts_with_ids.csv", index=False)
    co.drop(columns="participant").to_csv(F.REF / "cohorts.csv", index=False)
    summ = co.groupby(["cohort", "role", "age_band"]).size().unstack(fill_value=0)
    print(summ); print(co.groupby(["cohort", "role"]).female.agg(["size", "mean"]))

    feats = pd.read_csv(F.REF / "cpg_features.csv.gz", usecols=["probe_id"])
    S = feats.probe_id.to_numpy()
    out = pd.DataFrame(dict(probe_id=S))
    ref_ids = {"Monocyte": co[(co.cohort == "monocyte") & (co.role == "reference")].participant,
               "CD4": co[(co.cohort == "paired") & (co.role == "reference")].participant}
    same_ids = pairs.participant[yp]
    for cell, key in (("Monocyte", "mono"), ("CD4", "cd4")):
        for tag, ids in (("", ref_ids[cell]), ("samesample_", same_ids)):
            Y = load_rows(key, ids, S)
            out[f"{tag}{cell}_young_mean"] = Y.mean(axis=0)
            sd = Y.std(axis=0, ddof=1)
            out[f"{tag}{cell}_young_log_sd"] = np.log(np.maximum(sd, 1e-6))
            out[f"{tag}{cell}_young_n"] = len(ids)
            del Y
    out.to_csv(F.REF / "baseline_features.csv.gz", index=False, float_format="%.7g")
    F.log_run("f02_cohorts", dict(n_paired=int(len(pairs)), n_r_pair=int(rp.sum()), n_mono=int(len(mono)),
                                  n_r_mono=int(len(r_mono))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
