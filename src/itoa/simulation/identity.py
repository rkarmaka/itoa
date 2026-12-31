"""Synthetic scenarios for cellular-identity information on marginal methylation probabilities.

Each scenario draws donor-level beta values from Beta distributions with a specified mean
(the cell-type methylation probability at the donor's age) and concentration kappa (between-donor
dispersion; Var = p(1-p)/(kappa+1)). Scenarios run the same estimators as the real-data analysis
(``itoa.statistics.identity_information``). They validate mathematical behaviour and generate
hypotheses; they do not validate biological mechanisms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from itoa.statistics import identity_information as ii


def beta_draw(p: np.ndarray, kappa: float | np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    k = np.broadcast_to(np.asarray(kappa, dtype=np.float64), p.shape)
    return rng.beta(p * k, (1 - p) * k)


def base_profiles(n_sites: int, rng: np.random.Generator, separation: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Two identity profiles with |p1 - p2| ~ separation at every site, random polarity."""
    mid = rng.uniform(0.35, 0.65, n_sites)
    sign = rng.choice([-1.0, 1.0], n_sites)
    return np.clip(mid + sign * separation / 2, 0.02, 0.98), np.clip(mid - sign * separation / 2, 0.02, 0.98)


def _ages(n: int, rng: np.random.Generator, lo=45, hi=80) -> np.ndarray:
    return rng.uniform(lo, hi, n)


def _fit(b1, a1, b2, a2, grid, center=50.0):
    return ii.fitted_identity_mi(b1, a1, b2, a2, grid, center)["curve"]


def scenario_a(rng, n=200, J=300, kappa_young=200.0, kappa_old=20.0, n_bg=300):
    """Disorder rises (between-donor dispersion at identity CpGs; background drifts to 0.5); type means fixed."""
    p1, p2 = base_profiles(J, rng)
    a = _ages(n, rng)
    frac = (a - 45) / 35
    kappa = kappa_young * (kappa_old / kappa_young) ** frac          # log-linear fall in concentration
    b1 = beta_draw(np.broadcast_to(p1, (n, J)), kappa[:, None], rng)
    b2 = beta_draw(np.broadcast_to(p2, (n, J)), kappa[:, None], rng)
    bg0 = rng.uniform(0.05, 0.2, n_bg)                                # background CpGs move toward 0.5 with age
    bg = beta_draw(bg0[None, :] + (0.5 - bg0[None, :]) * 0.4 * frac[:, None], 200.0, rng)
    curve = _fit(b1, a, b2, a, [50.0, 75.0])
    X = ii.age_design(a, 50.0)
    n_res = ii.residual_power(ii.loo_residuals(X, b1))
    slope_n = ii.ols(X, n_res)[1]
    slope_h = ii.ols(X, ii.donor_entropy(bg))[1]
    return dict(scenario="A", mi_ref=curve[0], mi_old=curve[1], delta_mi=curve[1] - curve[0],
                truth_delta_mi=0.0, disorder_slope_residual_power=slope_n, disorder_slope_background_entropy=slope_h)


def scenario_bc(rng, direction: str, n=200, J=300, kappa=60.0, shift=0.15):
    """B: profiles converge with age (MI falls); C: profiles diverge (MI rises)."""
    p1, p2 = base_profiles(J, rng, separation=0.5)
    a = _ages(n, rng)
    frac = (a - 45) / 35
    mid = (p1 + p2) / 2; half = (p1 - p2) / 2
    s = -1.0 if direction == "converge" else 1.0
    scale = 1 + s * shift * frac[:, None]
    b1 = beta_draw(mid + half * scale, kappa, rng)
    b2 = beta_draw(mid - half * scale, kappa, rng)
    curve = _fit(b1, a, b2, a, [50.0, 75.0])

    def truth(age):
        f = (age - 45) / 35; sc = 1 + s * shift * f
        return ii.identity_mi(np.clip(mid + half * sc, 0, 1), np.clip(mid - half * sc, 0, 1)).mean()
    return dict(scenario="B" if direction == "converge" else "C", mi_ref=curve[0], mi_old=curve[1],
                delta_mi=curve[1] - curve[0], truth_delta_mi=truth(75.0) - truth(50.0))


def scenario_d(rng, J=300, kappa=60.0, n_total=300):
    """Cell-type sample proportions change between strata; type-specific distributions fixed."""
    p1, p2 = base_profiles(J, rng)
    rows = []
    for frac1 in (0.2, 0.5, 0.8):
        n1 = int(n_total * frac1); n2 = n_total - n1
        b1 = beta_draw(np.broadcast_to(p1, (n1, J)), kappa, rng)
        b2 = beta_draw(np.broadcast_to(p2, (n2, J)), kappa, rng)
        rows.append(ii.band_identity_mi(b1, b2).mean())
    truth = ii.identity_mi(p1, p2).mean()
    return dict(scenario="D", mi_frac20=rows[0], mi_frac50=rows[1], mi_frac80=rows[2], truth_mi=truth,
                max_abs_dev=float(np.max(np.abs(np.array(rows) - truth))))


def scenario_e(rng, J=300, kappa=60.0, sizes=(5, 10, 20, 40, 80, 160), reps=50, separation=0.0):
    """Identical type distributions (separation 0: true MI = 0) or fixed separation; plug-in bias vs n per type."""
    p1, p2 = base_profiles(J, rng, separation=separation) if separation > 0 else (np.full(J, 0.3), np.full(J, 0.3))
    truth = ii.identity_mi(p1, p2).mean()
    out = []
    for n in sizes:
        est = [ii.band_identity_mi(beta_draw(np.broadcast_to(p1, (n, J)), kappa, rng),
                                   beta_draw(np.broadcast_to(p2, (n, J)), kappa, rng)).mean() for _ in range(reps)]
        out.append(dict(scenario="E", n_per_type=n, separation=separation, truth_mi=truth, mean_estimate=float(np.mean(est)),
                        bias=float(np.mean(est) - truth), sd=float(np.std(est, ddof=1))))
    return out


def scenario_f(rng, n=200, J=300, kappa=60.0, offset=0.08):
    """Technical confounding. F1: type-confounded batch offset at invariant CpGs creates apparent MI.
    F2: an age-associated technical pull toward 0.5 in one type creates apparent MI loss."""
    shared = rng.uniform(0.1, 0.9, J)
    a = _ages(n, rng)
    b1 = beta_draw(np.broadcast_to(shared, (n, J)), kappa, rng)
    b2 = beta_draw(np.clip(shared + offset, 0, 1)[None, :].repeat(n, 0), kappa, rng)   # batch offset in type 2 only
    f1 = ii.band_identity_mi(b1, b2).mean()
    p1, p2 = base_profiles(J, rng)
    frac = (a - 45) / 35
    b1 = beta_draw(np.broadcast_to(p1, (n, J)), kappa, rng)
    pull = 0.3 * (frac > 0.5)[:, None]                                 # later batches (older donors) pulled toward 0.5
    b2 = beta_draw(p2[None, :] * (1 - pull) + 0.5 * pull, kappa, rng)
    curve = _fit(b1, a, b2, a, [50.0, 75.0])
    return dict(scenario="F", apparent_mi_invariant=f1, truth_mi_invariant=0.0, f2_delta_mi=curve[1] - curve[0],
                truth_delta_mi=0.0)


def run_all(seed: int = 2026) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    reps = 20
    main = []
    for r in range(reps):
        main.append(dict(rep=r, **scenario_a(rng)))
        main.append(dict(rep=r, **scenario_bc(rng, "converge")))
        main.append(dict(rep=r, **scenario_bc(rng, "diverge")))
        main.append(dict(rep=r, **scenario_d(rng)))
        main.append(dict(rep=r, **scenario_f(rng)))
    e = pd.DataFrame(scenario_e(rng) + scenario_e(rng, separation=0.6))
    return dict(main=pd.DataFrame(main), bias=e)
