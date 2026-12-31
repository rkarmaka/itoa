#!/usr/bin/env python3
"""Synthetic validation of the Stage 1-4 estimators (no real data). Writes tables/synthetic_validation.csv.

1. Exact identities (D = B + N; E KL(P_s||Q) = KL(P||Q) + I) at binary boundaries, with consistent vs inconsistent
   regularization (sequencing-like fractions containing 0 and 1).
2. The reference-first direction KL(Q||P_s) has a gap that is not I(M;S).
3. Second-order MI approximation: interior vs boundary, symmetric vs skewed donor distributions.
4. Model discrimination at the MESA design (real ages, 1,003 donors, residual SD from the data): if the truth is
   symmetric decay toward 1/2, linear-in-age, or asymmetric decay, how often does 5-fold CV prefer each model?
5. Total correlation: plug-in / Miller-Madow bias for independent sites at the read depths of Stage 4.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
for _p in (
    _REPO / "src",
    _REPO / "analyses" / "01_mesa_discovery" / "framework_stages",
    _REPO / "analyses" / "03_directional_patterns",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common as C
from itoa.statistics import framework as fw

SEED = 20261215


def main():
    rng = np.random.default_rng(SEED)
    rows = []

    def rec(check, value, criterion, passed):
        rows.append(dict(check=check, value=value, criterion=criterion, passed=bool(passed)))

    # 1-2 identities at boundaries
    P = rng.integers(0, 6, (30, 500)) / 5.0                    # fractions incl. 0 and 1 (5-read sites)
    q = rng.integers(0, 11, 500) / 10.0                         # reference incl. 0 and 1
    d = fw.direct_decomposition(np.clip(P, 0, 1), np.clip(q, 0.05, 0.95))
    rec("D = B + N at boundary fractions", float(np.max(np.abs(d["D"] - d["B"] - d["N"]))), "< 1e-14",
        np.max(np.abs(d["D"] - d["B"] - d["N"])) < 1e-14)
    for eps in (1e-6, 1e-3, 1e-2):
        r = fw.regularized_kl_identity(P, q, eps)
        rec(f"KL identity, consistent clipping eps={eps}", r["residual"], "< 1e-12", r["residual"] < 1e-12)
        # inconsistent: clip donors for KL but use the unclipped mixture for KL(P||Q) and I
        Pc = np.clip(P, eps, 1 - eps); qc = np.clip(q, eps, 1 - eps)
        lhs = fw.direct_decomposition(Pc, qc)["KL_obs_ref"]
        raw = fw.direct_decomposition(P, qc)
        resid = float(np.max(np.abs(lhs - raw["KL_mu_ref"] - raw["I_exact"])))
        rec(f"KL identity, INCONSISTENT clipping eps={eps} (expected to fail)", resid, "> 1e-6", resid > 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        inf = fw.direct_decomposition(P, q)["KL_obs_ref"]
    rec("KL(P_s||Q) infinite where q in {0,1} and p differs (support check)", float(np.mean(~np.isfinite(inf))),
        "> 0 (needs a reference with valid support)", np.mean(~np.isfinite(inf)) > 0)
    Pi = rng.beta(3, 7, (40, 300)); qi = rng.beta(3, 7, 300)
    m = fw.decomposition_from_moments(Pi.mean(0), (Pi ** 2).mean(0), fw._h(Pi).mean(0), qi,
                                      np.log2(Pi).mean(0), np.log2(1 - Pi).mean(0))
    rec("G (reference-first gap) differs from I(M;S)", float(np.median(np.abs(m["G_ref"] - m["I_exact"]) / m["I_exact"])),
        "median relative difference > 1%", np.median(np.abs(m["G_ref"] - m["I_exact"]) / m["I_exact"]) > 0.01)

    # 3 approximation
    for label, gen in (("interior symmetric (mu 0.5, sd 0.03)", lambda: np.clip(rng.normal(0.5, 0.03, 2000), 0, 1)),
                       ("boundary symmetric (mu 0.05, sd 0.01)", lambda: np.clip(rng.normal(0.05, 0.01, 2000), 0, 1)),
                       ("boundary skewed (gamma, mu 0.05, cv 1)", lambda: np.clip(rng.gamma(1.0, 0.05, 2000), 0, 1)),
                       ("bimodal mQTL-like (0.1/0.5/0.9 genotypes)", lambda: rng.choice([0.1, 0.5, 0.9], 2000, p=[.25, .5, .25]))):
        x = gen()[:, None]
        mm = fw.decomposition_from_moments(x.mean(0), (x ** 2).mean(0), fw._h(x).mean(0), np.array([0.5]))
        rec(f"I_approx / I_exact - 1: {label}", float(mm["I_approx"][0] / mm["I_exact"][0] - 1), "descriptive", True)

    # 4 model discrimination at the MESA design
    coh = pd.read_csv(C.A2 / "reference/cohorts.csv")
    out = coh[(coh.cohort == "monocyte") & (coh.role == "outcome")]
    age = out.age.to_numpy(float); fem = out.female.to_numpy(float); band = out.age_band.to_numpy()
    tau = (age - C.REF_AGE) / C.DECADE
    from s03_directional_models import cross_validate, MODELS
    m_cpg, sd = 400, 0.03
    truths = {}
    p0 = rng.uniform(0.6, 0.9, m_cpg)
    lam = 0.003 / (2 * (p0 - 0.5))                              # slope -0.003 / decade at age 50 (typical mid-high q)
    truths["symmetric toward 1/2"] = (fw.predict_symmetric(tau, p0, lam), p0)
    p0b = rng.uniform(0.25, 0.45, m_cpg)
    truths["linear away from 1/2 (q 0.25-0.45, slope -0.003)"] = (p0b[None, :] - 0.003 * tau[:, None], p0b)
    p0c = rng.uniform(0.6, 0.9, m_cpg); pinf = np.full(m_cpg, 0.1); k = 0.003 / (p0c - pinf)
    truths["asymmetric to p_inf = 0.1"] = (fw.predict_asymmetric(tau, p0c, pinf, k), p0c)
    k2 = np.full(m_cpg, 0.5); pinf2 = p0c - 0.006 / 0.5
    truths["strongly curved asymmetric (k = 0.5/decade)"] = (fw.predict_asymmetric(tau, p0c, pinf2, k2), p0c)
    for name, (mu, q0) in truths.items():
        Y = mu + rng.normal(0, sd, mu.shape)
        qref = q0 + rng.normal(0, sd / np.sqrt(197), m_cpg)     # reference estimated from 197 donors
        cv = cross_validate(Y, age, fem, band, qref)
        M = cv[MODELS].to_numpy(); best = np.array(MODELS)[M.argmin(1)]
        for mdl in ("B", "B0", "C0", "D0", "D"):
            rec(f"model discrimination | truth: {name} | frac CV-best = {mdl}", float(np.mean(best == mdl)), "descriptive", True)
        rec(f"model discrimination | truth: {name} | frac C0 better than B", float(np.mean(cv.C0 < cv.B)), "descriptive", True)
        rec(f"model discrimination | truth: {name} | mean (C0 - B) x1e6", float((cv.C0 - cv.B).mean() * 1e6), "descriptive", True)

    # 5 total correlation bias (plug-in, Miller-Madow, and fixed-N Grassberger)
    for n in (8, 16, 32, 64):
        for pm in (0.5, 0.1):
            samples = [(rng.random((n, 5)) < pm).astype(int) for _ in range(400)]
            tc = [fw.total_correlation(s, "plugin")["TC"] for s in samples]
            tm = [fw.total_correlation(s, "miller_madow")["TC"] for s in samples]
            tg = [fw.total_correlation(s, "grassberger")["TC"] for s in samples]
            rec(f"TC independent sites, n={n}, p={pm}: mean plug-in", float(np.mean(tc)), "true TC = 0 (bias)", True)
            rec(f"TC independent sites, n={n}, p={pm}: mean Miller-Madow", float(np.mean(tm)), "true TC = 0 (bias)", True)
            rec(f"TC independent sites, n={n}, p={pm}: mean Grassberger", float(np.mean(tg)), "true TC = 0 (bias)", True)
    out = pd.DataFrame(rows)
    out_dir = Path(os.environ.get("ITOA_OUTPUT_DIR", str(C.TAB)))
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "synthetic_validation.csv", index=False)
    C.log_run("s05_synthetic_validation", dict(n_checks=len(out), n_failed=int((~out.passed).sum())))
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 110)
    print(out.to_string())


if __name__ == "__main__":
    main()
