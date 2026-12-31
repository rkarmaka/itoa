"""Stage 07b (POST HOC, outside the lock): direct contrasts for patterns noticed after the locked analysis.

1. Direction-specific Delta I on monocyte-hyper vs monocyte-hypo identity CpGs (Loyfer-defined), with the
   hyper-minus-hypo contrast and per-cell-type mean slopes, paired bootstrap B = 1000.
2. Female vs male Delta I (sex-stratified point estimates differed); direct contrast by bootstrap within sex.
Results are descriptive and must be labelled post hoc wherever reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data_access as A  # noqa: E402
from s07_sensitivity import mi_at, means  # noqa: E402

B = 1000


def main() -> int:
    C.verify_lock()
    pairs = A.matched(); age = pairs.age.to_numpy(float); fem = pairs.female.to_numpy(float)
    panel = A.panels()["identity_primary"]
    ref = pd.read_csv(C.RES / "locked_mesa_identity_cpgs.csv", index_col=0).loc[panel]
    bm = A.betas("mono", pairs.participant, panel); bc = A.betas("cd4", pairs.participant, panel)
    hyper = (ref.direction == "mono_hyper").to_numpy()
    Z = fem[:, None]; ages = (C.REF_AGE, C.OLD_AGE)
    rng = np.random.default_rng(C.BOOT_SEED + 300)
    def stats(i):
        m1 = means(bm[i], age[i], Z[i], ages, 1); m2 = means(bc[i], age[i], Z[i], ages, 1)
        from itoa.statistics.identity_information import identity_mi
        I = identity_mi(m1, m2)
        out = {}
        for lab, s in (("hyper", hyper), ("hypo", ~hyper)):
            out[f"dI_{lab}"] = I[1, s].mean() - I[0, s].mean()
            out[f"I50_{lab}"] = I[0, s].mean()
            out[f"mono_change_{lab}"] = (m1[1, s] - m1[0, s]).mean() / 2.5
            out[f"cd4_change_{lab}"] = (m2[1, s] - m2[0, s]).mean() / 2.5
            out[f"abs_sep_change_{lab}"] = (np.abs(m1[1, s] - m2[1, s]) - np.abs(m1[0, s] - m2[0, s])).mean() / 2.5
        out["dI_hyper_minus_hypo"] = out["dI_hyper"] - out["dI_hypo"]
        return out
    n = len(age); est = stats(np.arange(n))
    boots = pd.DataFrame([stats(rng.integers(0, n, n)) for _ in range(B)])
    rows = []
    for k, v in est.items():
        unit = "bits/CpG" if k.startswith(("dI", "I50")) else "beta per decade"
        rows.append(dict(analysis="direction-specific (post hoc)", quantity=k, estimate=v, ci_low=boots[k].quantile(0.025),
                         ci_high=boots[k].quantile(0.975), units=unit, n_donors=n, n_cpgs_hyper=int(hyper.sum()), n_cpgs_hypo=int((~hyper).sum()), n_boot=B))
    # sex contrast
    f = fem == 1; m = ~f
    def dI(idx):
        e = mi_at(bm[idx], age[idx], None, bc[idx], age[idx], None, ages)
        return e[1] - e[0]
    fi, mi_ = np.flatnonzero(f), np.flatnonzero(m)
    df, dm = dI(fi), dI(mi_)
    bs = []
    for _ in range(B):
        a = rng.choice(fi, len(fi)); b = rng.choice(mi_, len(mi_))
        bs.append(dI(a) - dI(b))
    bs = np.array(bs)
    rows.append(dict(analysis="sex contrast (post hoc)", quantity="Delta I female - Delta I male", estimate=df - dm,
                     ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), units="bits/CpG", n_donors=n, n_boot=B))
    out = pd.DataFrame(rows)
    out.to_csv(C.RES / "posthoc_contrasts.csv", index=False)
    print(out[["analysis", "quantity", "estimate", "ci_low", "ci_high"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
