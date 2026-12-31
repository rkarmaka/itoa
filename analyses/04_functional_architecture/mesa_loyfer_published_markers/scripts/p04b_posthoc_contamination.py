"""Stage p04b (POST HOC, outside the lock): contamination-adjusted primary contrast.

Motivation (recorded after seeing p04): identity CpGs differ strongly between blood lineages, so any age trend in
the purity of the bead-sorted fractions shifts identity CpGs but not matched non-identity CpGs (similar in every
lineage by construction). This check refits the per-CpG models with the base analysis' 'full' covariates (sex,
GEO expression-based contamination scores of that cell type, racegendersite) on the published markers and their
matched controls only, and recomputes the matched-set |b| contrast and toward-lineage drift with the same paired
donor bootstrap draws. It also reports how each contamination score varies with age.

Outputs: results/normalized/posthoc_contamination_adjusted.csv, results/normalized/contamination_vs_age.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

from itoa.statistics import panel_contrast as pc  # noqa: E402

BC, BA = P.BC, P.BA


def main() -> int:
    P.verify_lock()
    od = P.RES / "normalized"
    pan = P.panels()
    mc = pd.read_csv(P.REF / "matched_controls.csv")
    m = mc[mc.target_panel == "published_all"]
    refall = pd.read_csv(BC.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    pairs = BA.matched(); n = len(pairs)
    age = pairs.age.to_numpy(float)
    x = (age - P.REF_AGE) / P.DECADE
    counts = pc.bootstrap_counts(n, P.N_BOOT, P.BOOT_SEED)
    rows, crow, reps = [], [], {}
    for cell, key, qown, qoth, contam in (("Monocyte", "mono", "q_Monocyte", "q_CD4_total", BC.CONTAM_MONO),
                                           ("CD4", "cd4", "q_CD4_total", "q_Monocyte", BC.CONTAM_CD4)):
        mm = m[m.cell_type == cell]
        sets = {t: g.control_cpg.tolist() for t, g in mm.groupby("identity_cpg")}
        ids = sorted(set(sets) | set(mm.control_cpg))
        Y = BA.betas(key, pairs.participant, ids)
        pos = {p: i for i, p in enumerate(ids)}
        sign = {t: np.sign(refall.at[t, qoth] - refall.at[t, qown]) for t in sets}
        for level in ("sex", "full"):
            Z = BA.covariates(pairs, cell, level)
            X = np.column_stack([np.ones(n), x, Z])
            b_pt = np.linalg.lstsq(X, Y, rcond=None)[0][1]
            Bc = pc.replicate_coefficients(X, Y, counts, pseudo=True)[:, 1, :]
            def stats(b):
                d = np.mean([np.abs(b[..., pos[t]]) - np.abs(b[..., [pos[c] for c in sets[t]]]).mean(axis=-1) for t in sets], axis=0)
                tw = np.mean([sign[t] * (b[..., pos[t]] - b[..., [pos[c] for c in sets[t]]].mean(axis=-1)) for t in sets], axis=0)
                return d, tw
            (d0, t0), (db, tb) = stats(b_pt), stats(Bc)
            reps[(cell, level)] = (d0, db)
            for name, e, bt in (("abs_slope_matched_set_delta", d0, db), ("toward_drift_matched_set_delta", t0, tb)):
                rows.append(dict(cell_type=cell, covariates=level, statistic=name, estimate=float(e),
                                 ci_low=float(np.percentile(bt, 2.5)), ci_high=float(np.percentile(bt, 97.5)),
                                 boot_bias=float(bt.mean() - e), n_sets=len(sets), n_covariate_columns=int(Z.shape[1]),
                                 units="beta per decade"))
        for c in contam:
            col = ("mono_" if cell == "Monocyte" else "cd4_") + c
            y = pairs[col].to_numpy(float)
            X = np.column_stack([np.ones(n), x, pairs.female.to_numpy(float)])
            b, se = pc.hc3_columns(X, y[:, None], 1)
            Bs = pc.replicate_coefficients(X, y, counts)[:, 1, 0]
            crow.append(dict(cell_type=cell, contamination_score=c, slope_per_decade=float(b[0]), hc3_se=float(se[0]),
                             boot_ci_low=float(np.percentile(Bs, 2.5)), boot_ci_high=float(np.percentile(Bs, 97.5)),
                             mean=float(y.mean()), sd=float(y.std(ddof=1))))
    out = pd.DataFrame(rows)
    pooled = []
    for level in ("sex", "full"):
        e = (reps[("Monocyte", level)][0] + reps[("CD4", level)][0]) / 2
        bt = (reps[("Monocyte", level)][1] + reps[("CD4", level)][1]) / 2
        pooled.append(dict(cell_type="pooled (mean of cell types)", covariates=level, statistic="abs_slope_matched_set_delta",
                           estimate=float(e), ci_low=float(np.percentile(bt, 2.5)), ci_high=float(np.percentile(bt, 97.5)),
                           boot_bias=float(bt.mean() - e), units="beta per decade"))
    out = pd.concat([out, pd.DataFrame(pooled)], ignore_index=True)
    out["analysis"] = "POST HOC (outside the lock): contamination-adjusted per-CpG models"
    out.to_csv(od / "posthoc_contamination_adjusted.csv", index=False)
    pd.DataFrame(crow).assign(model="score ~ (age-50)/10 + sex, matched cohort").to_csv(od / "contamination_vs_age.csv", index=False)
    print(out.round(5).to_string()); print(pd.DataFrame(crow).round(4).to_string())
    P.log_run("p04b_posthoc_contamination", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
