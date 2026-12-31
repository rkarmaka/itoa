"""Stage 08: synthetic validation (Scenarios A-G) with the same estimators as the real-data analysis.

Writes results/synthetic_validation.csv (one row per check with expectation, tolerance and pass/fail),
results/synthetic_scenarios_raw.csv and results/synthetic_bias_by_n.csv. Also runs the pytest suite for
the identity-information module and records its outcome.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

from itoa.simulation import identity as sim  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402
from itoa.core.metrics import entropy, forward_kl  # noqa: E402


def main() -> int:
    res = sim.run_all(seed=2026)
    main_ = res["main"]; bias = res["bias"]
    main_.to_csv(C.RES / "synthetic_scenarios_raw.csv", index=False)
    bias.to_csv(C.RES / "synthetic_bias_by_n.csv", index=False)
    rows = []
    def add(scn, check, value, expect, tol, ok):
        rows.append(dict(scenario=scn, check=check, value=value, expectation=expect, tolerance=tol, passed=bool(ok)))
    a = main_[main_.scenario == "A"]
    add("A", "mean Delta I (bits/CpG), 20 reps", a.delta_mi.mean(), "0 (type means fixed)", "|x| < 0.01", abs(a.delta_mi.mean()) < 0.01)
    add("A", "residual-power slope > 0 in all reps", (a.disorder_slope_residual_power > 0).mean(), "1", "== 1", (a.disorder_slope_residual_power > 0).all())
    add("A", "background-entropy slope > 0 in all reps", (a.disorder_slope_background_entropy > 0).mean(), "1", "== 1",
        (a.disorder_slope_background_entropy > 0).all())
    for s, sign in (("B", -1), ("C", 1)):
        d = main_[main_.scenario == s]
        add(s, "fraction of reps with Delta I of the true sign", float((np.sign(d.delta_mi) == sign).mean()), "1", ">= 0.95",
            (np.sign(d.delta_mi) == sign).mean() >= 0.95)
        add(s, "mean |estimate - truth| (bits/CpG)", float(np.abs(d.delta_mi - d.truth_delta_mi).mean()), "0", "< 0.01",
            np.abs(d.delta_mi - d.truth_delta_mi).mean() < 0.01)
    d = main_[main_.scenario == "D"]
    add("D", "max |MI(proportion) - truth| (bits/CpG)", float(d.max_abs_dev.max()), "0 (equal priors)", "< 0.01", d.max_abs_dev.max() < 0.01)
    e0 = bias[bias.separation == 0]
    add("E", "plug-in bias at n=5 per type, identical distributions (bits/CpG)", float(e0.bias.iloc[0]), "> 0, decreasing with n",
        "monotone", bool(np.all(np.diff(e0.bias.to_numpy()) < 0)))
    add("E", "plug-in bias at n=80 per type (bits/CpG)", float(e0[e0.n_per_type == 80].bias.iloc[0]), "small", "< 0.002",
        float(e0[e0.n_per_type == 80].bias.iloc[0]) < 0.002)
    e6 = bias[bias.separation > 0]
    add("E", "bias at n=80 per type, separation 0.6 (bits/CpG)", float(e6[e6.n_per_type == 80].bias.iloc[0]), "small", "|x| < 0.003",
        abs(float(e6[e6.n_per_type == 80].bias.iloc[0])) < 0.003)
    f = main_[main_.scenario == "F"]
    add("F", "apparent MI at invariant CpGs from a type-confounded batch offset of 0.08 (bits/CpG)",
        float(f.apparent_mi_invariant.mean()), "> 0 (spurious identity information)", "> 0.005", f.apparent_mi_invariant.mean() > 0.005)
    add("F", "apparent Delta I from an age-associated technical pull (bits/CpG)", float(f.f2_delta_mi.mean()), "< 0 (spurious loss)",
        "< -0.02", f.f2_delta_mi.mean() < -0.02)
    # G: exact limits
    p = np.linspace(0, 1, 201)
    add("G", "identical probabilities -> MI", float(np.abs(ii.identity_mi(p, p)).max()), "0", "< 1e-15", np.abs(ii.identity_mi(p, p)).max() < 1e-15)
    add("G", "opposite deterministic states -> MI", float(ii.identity_mi(np.array([0.0]), np.array([1.0]))[0]), "1", "== 1",
        ii.identity_mi(np.array([0.0]), np.array([1.0]))[0] == 1.0)
    rng = np.random.default_rng(7)
    q = rng.uniform(0, 1, 2000); b = rng.uniform(0.001, 0.999, (50, 2000))
    t = ii.cross_entropy_terms(q, b)
    add("G", "max |CE - H(q) - KL(q||p)|", t["max_abs_identity_error"], "0", "< 1e-12", t["max_abs_identity_error"] < 1e-12)
    dd = ii.mismatch_decomposition(b, q)
    add("G", "max |D - bias^2 - Var|", dd["max_abs_identity_error"], "0", "< 1e-12", dd["max_abs_identity_error"] < 1e-12)
    curve = np.array([0.2, 0.21]); add("G", "R(a_ref)", float(ii.retention(curve, curve[0])[0]), "1", "== 1", ii.retention(curve, curve[0])[0] == 1)
    mi = ii.identity_mi(rng.uniform(0, 1, 10 ** 5), rng.uniform(0, 1, 10 ** 5))
    add("G", "MI range over 1e5 random pairs", f"[{mi.min():.2e}, {mi.max():.4f}]", "[0, 1]", "bounds", (mi.min() >= -1e-15) & (mi.max() <= 1))
    h = entropy(rng.uniform(0, 1, 10 ** 5))
    add("G", "entropy range", f"[{h.min():.2e}, {h.max():.4f}]", "[0, 1]", "bounds", (h.min() >= 0) & (h.max() <= 1))
    si = ii.sample_information(b)
    add("G", "I(M;S) >= 0", si["sample_information"], ">= 0", ">= 0", si["sample_information"] >= 0)
    out = pd.DataFrame(rows)
    # pytest
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(C.REPO / "tests/test_identity_information.py")],
                       capture_output=True, text=True, cwd=C.REPO)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
    out = pd.concat([out, pd.DataFrame([dict(scenario="unit tests", check="pytest tests/test_identity_information.py", value=tail,
                                             expectation="all pass", tolerance="documented per test", passed=r.returncode == 0)])])
    out.to_csv(C.RES / "synthetic_validation.csv", index=False)
    print(out.to_string())
    return 0 if out.passed.all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
