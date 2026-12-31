#!/usr/bin/env python3
"""Stage r03b (POST HOC, outside the design lock): covariate-adjusted donor-level slopes of H_i and D_i.

Prompted by the r03 result that the band-level within-donor entropy change (Delta E H(p_s), 65-74 vs 45-54) falls from
+0.97e-3 (R0) to ~0 once array row and chip lot are balanced (R2, R3). The manuscript also cites a donor-level
regression: H_i = mean_j H(p_ij) on recorded age + sex across the 1,003 evaluation donors, +0.59e-3 bits/CpG per
decade. This stage refits that regression, using the same donor table (mathematical_representation m01 cache, read-only)
and the same bootstrap multiplicities (s01 seed), with these covariate sets:
  base  age + sex (reproduces the existing donor_level_slopes.csv)
  R1    + pooled race/gender/site
  R2    + array row + pooled chip lot
  R3    + contamination scores (linear and squared)
  CHIP  + 107 chip fixed effects + row + race/gender/site + contamination (the REG covariates)
Slopes are per decade of recorded age (basic donor-bootstrap 95% intervals, B = 500). Descriptive robustness check of an
existing estimate; it is not part of the prespecified design.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r03b_donor_level_posthoc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

from itoa.statistics import framework as fw  # noqa: E402
from itoa.statistics.category_aging import bootstrap_summary  # noqa: E402

MR = R.REPO / "results/itoa_framework_final/mathematical_representation"


def main() -> int:
    R.verify_lock()
    dl = pd.read_parquet(MR / "_cache/m01_donor_level_primary.parquet")
    dl = dl[dl.role == "outcome"]
    base = dl[dl.quantity == "D_i"].reset_index(drop=True)
    cnt = fw.stratified_bootstrap_counts(base.age_band.to_numpy(), R.N_BOOT, R.SEED_OUTCOME).astype(np.float64)
    d = R.monocyte_donors()
    X, _ = R.design_frame(d)
    d = pd.concat([d, X.add_prefix("x_")], axis=1).set_index("donor_code").loc[base.donor_code].reset_index()
    tau = (base.age.to_numpy() - 50.0) / 10.0
    core = [np.ones(len(base)), tau, base.female.to_numpy(float)]
    def cats(col):                                      # pooled levels from rcommon.design_frame (x_ prefix)
        v = d[f"x_{col}"].astype(str)
        lv = sorted(v.unique())
        return [(v == u).to_numpy(float) for u in lv[1:]]
    contam = [d[f"x_{c}"].to_numpy(float) for c in R.CONTAM] + [d[f"x_{c}"].to_numpy(float) ** 2 for c in R.CONTAM]
    chips = d.chip.astype(np.int64).astype(str).to_numpy(); clv = sorted(set(chips))
    chipfe = [(chips == c).astype(float) for c in clv[1:]]
    designs = {"base (age + sex)": core, "R1 covariates": core + cats("rgs"),
               "R2 covariates": core + cats("rgs") + cats("row") + cats("lot"),
               "R3 covariates": core + cats("rgs") + cats("row") + cats("lot") + contam,
               "chip fixed effects + R3 covariates": core + cats("rgs") + cats("row") + chipfe + contam[:4]}
    rows = []
    for qn in ("H_i", "D_i", "K_i"):
        Y = dl[dl.quantity == qn].reset_index(drop=True)
        assert (Y.donor_code.to_numpy() == base.donor_code.to_numpy()).all()
        y = Y["ALL|all"].to_numpy(np.float64)
        for nm, cols in designs.items():
            Xd = np.column_stack(cols)
            b = np.empty(cnt.shape[0])
            for r in range(cnt.shape[0]):
                w = cnt[r]
                XtW = Xd.T * w
                b[r] = np.linalg.lstsq(XtW @ Xd, XtW @ y, rcond=None)[0][1]
            s = bootstrap_summary(b[0], b[1:])
            rows.append(dict(quantity=qn, design=nm, n_columns=Xd.shape[1], rank=int(np.linalg.matrix_rank(Xd)),
                             slope_per_decade=b[0], se=s["se"], lo=s["basic_lo"], hi=s["basic_hi"], p=s["p"],
                             resolved=bool(s["basic_lo"] > 0 or s["basic_hi"] < 0)))
    out = pd.DataFrame(rows)
    ref = pd.read_csv(MR / "tables/donor_level_slopes.csv")
    ref = ref[(ref.group == "ALL|all") & (ref.kind == "slope_per_decade")].set_index("quantity")
    out["existing_table_slope"] = out.quantity.map(ref.estimate)
    out.to_csv(R.TAB / "posthoc_donor_level_slopes_adjusted.csv", index=False)
    chk = out[out.design == "base (age + sex)"]
    assert np.allclose(chk.slope_per_decade, chk.existing_table_slope, rtol=1e-10, atol=0), "base slopes do not reproduce m02"
    R.log_run("r03b_donor_level_posthoc", dict(rows=len(out)))
    pd.set_option("display.width", 220)
    print(out.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
