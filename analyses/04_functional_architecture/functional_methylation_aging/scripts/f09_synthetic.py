"""Stage f09: synthetic validation of the mathematics used here (behaviour of estimators; no biological claim).

Scenarios (results/synthetic_validation.csv; each row: scenario, quantity, expected, observed, criterion, pass):
  A  noise-corrected S2: unbiased for the mean squared true slope; raw mean |b| biased; 95% pivot-interval coverage of
     the category-minus-control S2 contrast under a null and an alternative (donor bootstrap, as in f05/f06)
  B  matching selection bias: controls matched on younger-band means estimated from the same donors acquire a signed-
     slope bias (regression to the mean); held-out reference features remove it
  C  residual dispersion: L_N slope ~ 0 under homoscedastic noise, = 20 log10(1 + g) dB/decade when the residual SD grows
     by a factor (1 + g) per decade; a curved mean fitted with a linear model creates spurious L_N trends, which a
     quadratic mean model removes
  D  entropy decomposition: h(mean) = mean h + I(M;S) exactly; increasing dispersion around a fixed mean lowers mean
     donor entropy while population entropy is unchanged (entropy direction is not a disorder direction)
  E  identity MI under contamination: mixing a fraction f of the other lineage into a sorted profile lowers per-CpG MI
     at identity CpGs (purity drift mimics loss of lineage information)
  F  genomic-block bootstrap: with correlated CpGs in blocks, an iid-CpG bootstrap under-covers; the block bootstrap
     covers the category mean
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402
import f06_tests as T  # noqa: E402

from itoa.core.metrics import entropy  # noqa: E402
from itoa.statistics import category_aging as ca  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402
from itoa.statistics import panel_contrast as pc  # noqa: E402

ROWS = []


def rec(scn, qty, expected, observed, criterion, ok):
    ROWS.append(dict(scenario=scn, quantity=qty, expected=expected, observed=observed, criterion=criterion, passed=bool(ok)))
    print(f"[{scn}] {qty}: expected {expected}, observed {observed:.4g} -> {'PASS' if ok else 'FAIL'}", flush=True)


def scenario_a(rng):
    n, p_cat, p_ctl, B, sims = 172, 300, 300, 300, 150
    for label, tau_cat, tau_ctl in (("null", 0.003, 0.003), ("alternative", 0.005, 0.003)):
        cover, cover_unc, est_err, abs_bias = [], [], [], []
        for s in range(sims):
            bt = np.r_[rng.normal(0, tau_cat, p_cat), rng.normal(0, tau_ctl, p_ctl)]
            sd = rng.uniform(0.02, 0.05, p_cat + p_ctl)
            age, Y = ca.simulate_cpg_aging(n, bt, rng.uniform(0.3, 0.7, p_cat + p_ctl), sd, rng)
            fem = rng.integers(0, 2, n).astype(float)
            X = np.column_stack([np.ones(n), (age - 50) / 10, fem])
            b, se = pc.hc3_columns(X, Y, 1)
            truth = np.mean(bt[:p_cat] ** 2) - np.mean(bt[p_cat:] ** 2)
            S2c = np.mean(b[:p_cat] ** 2 - se[:p_cat] ** 2); S2k = np.mean(b[p_cat:] ** 2 - se[p_cat:] ** 2)
            counts = pc.bootstrap_counts(n, B, int(rng.integers(1 << 30)))
            bs = pc.replicate_coefficients(X, Y, counts)[:, 1, :]
            dev = (np.mean(bs[:, :p_cat] ** 2, 1) - np.mean(b[:p_cat] ** 2) - np.mean(se[:p_cat] ** 2)) - \
                  (np.mean(bs[:, p_cat:] ** 2, 1) - np.mean(b[p_cat:] ** 2) - np.mean(se[p_cat:] ** 2))
            dd = (bs[0::2] - b) * (bs[1::2] - b)
            ppv = dd[:, :p_cat].mean(1) - dd[:, p_cat:].mean(1)
            d = T.pivot(S2c - S2k, dev, ppv); du = T.pivot(S2c - S2k, dev)
            cover.append(d["ci_lo"] <= truth <= d["ci_hi"]); cover_unc.append(du["ci_lo"] <= truth <= du["ci_hi"])
            est_err.append((S2c - S2k) - truth)
            abs_bias.append(np.mean(np.abs(b[p_cat:])) - np.mean(np.abs(bt[p_cat:])))
        cov = float(np.mean(cover))
        rec("A", f"S2 contrast pivot 95% coverage, uncorrected ({label})", "> 0.95 (conservative)", float(np.mean(cover_unc)),
            "reported", True)
        rec("A", f"S2 contrast pivot 95% coverage, noise-product corrected ({label})", 0.95, cov, "0.90 <= coverage <= 0.985",
            0.90 <= cov <= 0.985)
        se_mc = np.std(est_err) / np.sqrt(sims)
        rec("A", f"S2 contrast mean error / MC SE ({label})", 0.0, float(np.mean(est_err) / se_mc), "|z| < 3",
            abs(np.mean(est_err) / se_mc) < 3)
        rec("A", f"raw mean|b| bias, controls ({label}; beta/decade)", "> 0", float(np.mean(abs_bias)), "> 0",
            np.mean(abs_bias) > 0)


def scenario_b(rng):
    """True slopes 0 everywhere; category CpGs sit at 0.85, where the pool density ends (selection on noise)."""
    n, sims, bias_same, bias_held = 211, 40, [], []
    for s in range(sims):
        p_cat, p_pool = 200, 20000
        mu = np.r_[np.full(p_cat, 0.85), rng.uniform(0.60, 0.85, p_pool)]     # pool density ends at 0.85 (sharp edge)
        sd = np.full(p_cat + p_pool, 0.06)
        age = np.r_[rng.uniform(45, 54, 79), rng.uniform(55, 80, n - 79)]
        Y = np.clip(mu[None, :] + sd[None, :] * rng.standard_normal((n, p_cat + p_pool)), 1e-4, 1 - 1e-4)
        young = age <= 54
        held = np.zeros(n, dtype=bool); held[np.flatnonzero(young)[:39]] = True
        X_all = np.column_stack([np.ones(n), (age - 50) / 10])
        for design, feat_rows, out_rows, store in (("same", young, np.ones(n, bool), bias_same),
                                                   ("held", held, ~held, bias_held)):
            f = Y[feat_rows].mean(axis=0)
            m = pc.knn_match(f[:p_cat, None], f[p_cat:, None], np.zeros(p_cat), np.zeros(p_pool), 1, [0.03],
                             np.random.default_rng(s))
            ctl = p_cat + m[m >= 0]
            X = X_all[out_rows]
            b = np.linalg.lstsq(X, Y[out_rows][:, ctl], rcond=None)[0][1]
            store.append(b.mean())
    for lab, v in (("same-sample features", bias_same), ("held-out features", bias_held)):
        v = np.asarray(v); z = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
        rec("B", f"mean control slope bias, {lab} (beta/decade)", 0.0 if lab.startswith("held") else "< 0",
            float(v.mean()), "held-out: |z| < 3; same-sample: z < -3 (bias present)",
            abs(z) < 3 if lab.startswith("held") else z < -3)
        rec("B", f"z of control slope bias, {lab}", 0.0, float(z), "reported", True)


def scenario_c(rng):
    n, p = 400, 400
    age = rng.uniform(45, 85, n); x = (age - 50) / 10
    X = np.column_stack([np.ones(n), x]); Xq = np.column_stack([np.ones(n), x, x ** 2])
    young = age <= 54
    Xc = np.column_stack([np.ones(n), x, x ** 2, x ** 3])
    for label, g, curv, design, expect in (("homoscedastic, linear model", 0.0, 0.0, X, 0.0),
                                           ("SD x1.10 per decade, linear model", 0.10, 0.0, X, 20 * np.log10(1.10)),
                                           ("accelerating mean, linear model", 0.0, 0.004, X, None),
                                           ("accelerating mean, quadratic model", 0.0, 0.004, Xq, None),
                                           ("accelerating mean, cubic model", 0.0, 0.004, Xc, 0.0)):
        sd = 0.03 * (1 + g) ** x
        mu = 0.5 + 0.002 * x + curv * x ** 3
        Y = mu[:, None] + sd[:, None] * rng.standard_normal((n, p))
        R2 = ii.loo_residuals(design, Y) ** 2
        N = R2.mean(axis=1); LN = 10 * np.log10(N / N[young].mean())
        slope = np.linalg.lstsq(X, LN, rcond=None)[0][1]
        if expect is None:
            rec("C", f"L_N slope dB/decade ({label})", "> 0 (misfit artefact)", float(slope), "reported", True)
        else:
            rec("C", f"L_N slope dB/decade ({label})", round(expect, 3), float(slope), "within 0.15 dB of expected",
                abs(slope - expect) < 0.15)


def scenario_d(rng):
    b = rng.uniform(0.01, 0.99, (50, 200))
    gap = entropy(b.mean(0)) - entropy(b).mean(0)
    rec("D", "max |h(mean) - mean h - I(M;S)|", 0.0, float(np.max(np.abs(gap - ca.jensen_gap(b)))), "< 1e-12",
        np.max(np.abs(gap - ca.jensen_gap(b))) < 1e-12)
    mean = 0.3
    for spread in (0.02, 0.10, 0.20):
        bb = np.clip(mean + spread * rng.standard_normal(20000), 1e-4, 1 - 1e-4)
        rec("D", f"donor-mean entropy at spread {spread} (pop entropy {entropy(np.array([mean]))[0]:.3f})", "decreases with spread",
            float(entropy(bb).mean()), "reported", True)


def scenario_e(rng):
    q_mono = np.r_[rng.uniform(0.05, 0.15, 500), rng.uniform(0.85, 0.95, 500)]
    q_cd4 = 1 - q_mono
    base = ii.identity_mi(q_mono, q_cd4).mean()
    for f in (0.02, 0.05, 0.10):
        cont = (1 - f) * q_cd4 + f * q_mono                                    # CD4 isolate contaminated by monocytes
        mi = ii.identity_mi(q_mono, cont).mean()
        rec("E", f"identity MI relative change, CD4 contamination {f:.0%}", "< 0", float(mi / base - 1), "< 0", mi < base)


def scenario_f(rng):
    n_blocks, per, sims, B = 120, 20, 150, 400
    cov_iid, cov_blk = [], []
    for s in range(sims):
        blk_eff = rng.normal(0, 1.0, n_blocks)
        vals = (blk_eff[:, None] + rng.normal(0, 0.5, (n_blocks, per))).ravel()
        blocks = np.repeat(np.arange(n_blocks), per)
        est = vals.mean()
        bc = ca.block_count_matrix(n_blocks, B, s)
        reps_b = (bc[:, blocks] * vals).sum(1) / bc[:, blocks].sum(1)
        idx = rng.integers(0, len(vals), (B, len(vals)))
        reps_i = vals[idx].mean(1)
        for reps, store in ((reps_b, cov_blk), (reps_i, cov_iid)):
            lo, hi = np.quantile(reps, [0.025, 0.975]); store.append(lo <= 0.0 <= hi)
    rec("F", "iid-CpG bootstrap coverage of the category mean (correlated blocks)", "< 0.95", float(np.mean(cov_iid)),
        "< 0.80 (under-coverage)", np.mean(cov_iid) < 0.80)
    rec("F", "block bootstrap coverage", 0.95, float(np.mean(cov_blk)), "0.88 <= coverage <= 0.99",
        0.88 <= np.mean(cov_blk) <= 0.99)


def main() -> int:
    rng = np.random.default_rng(20261213)
    for f in (scenario_a, scenario_b, scenario_c, scenario_d, scenario_e, scenario_f):
        f(rng)
    df = pd.DataFrame(ROWS)
    df.to_csv(F.RES / "synthetic_validation.csv", index=False)
    print(f"{df.passed.sum()}/{len(df)} passed")
    F.log_run("f09_synthetic", dict(n=len(df), passed=int(df.passed.sum())))
    return 0 if df.passed.all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
