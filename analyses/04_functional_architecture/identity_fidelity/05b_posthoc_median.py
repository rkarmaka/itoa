"""Identity-fidelity study, stage 05b: POST-HOC check, not in the lock.

Reason: after the locked analysis, donor distances were found to be heavy-tailed (a few dozen
donors with grossly shifted identity-site methylation, consistent with mixed or contaminated
profiles). This check refits the primary design with median (0.5-quantile) regression, which
limits the influence of those donors. It does not replace the locked estimates.
Writes results/identity_fidelity/05_monocyte_age/posthoc_median_regression.csv and
posthoc_outlier_donors.csv (donors with D_id > 3x the median; descriptive).
Usage: .venv/bin/python -I analyses/identity_fidelity/05b_posthoc_median.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

spec = importlib.util.spec_from_file_location("age05", Path(__file__).resolve().parent / "05_monocyte_age.py")
age05 = importlib.util.module_from_spec(spec); spec.loader.exec_module(age05)


def main() -> int:
    o = pd.read_csv(C.AGE / "donor_outcomes.csv", dtype={"DonorID": str}).set_index("DonorID")
    d = pd.read_csv(C.AUDIT / "mesa_donors.csv", dtype={"DonorID": str, "chip": str, "racegendersite": str})
    E = d[d.Role == "evaluation"].reset_index(drop=True)
    X = age05.design(E, "full")
    # drop exactly collinear columns so the quantile solver sees a full-rank design (age stays column 1)
    q, r = np.linalg.qr(X); keep = np.abs(np.diag(r)) > 1e-8 * np.abs(np.diag(r)).max(); X = X[:, keep]
    rows = []
    for y in ["E", "D_id", "D_control", "S_id", "S_control", "S_diff", "E_chromatin"]:
        fit = sm.QuantReg(o.loc[E.DonorID, y].to_numpy(float), X).fit(q=0.5, max_iter=5000)
        lo, hi = fit.conf_int()[1]
        rows.append(dict(model="posthoc_median_full", outcome=y, n_donors=len(E), estimate_per_decade=fit.params[1],
                         ci_low=lo, ci_high=hi, ci_kind="asymptotic (kernel sandwich), not bootstrap"))
    pd.DataFrame(rows).to_csv(C.AGE / "posthoc_median_regression.csv", index=False)
    x = o.join(d.set_index("DonorID")[C.CONTAMINATION])
    out = x[x.D_id > 3 * x.D_id.median()].sort_values("D_id", ascending=False)
    out[["ExactAge", "D_id", "D_control", "S_id", "mean_beta_id"] + C.CONTAMINATION].to_csv(C.AGE / "posthoc_outlier_donors.csv")
    print(pd.DataFrame(rows).round(6).to_string()); print(len(out), "donors with D_id > 3x median")
    return 0


if __name__ == "__main__":
    sys.exit(main())
