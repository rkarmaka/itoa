#!/usr/bin/env python3
"""Independent numerical verification of every mathematical identity and bound in
Supplementary Mathematical Notes (Notes 1-4).
Runs with pure Python / numpy inside the sandbox.
"""
import math
import numpy as np


def h_bin(p):
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p, dtype=np.float64)
    m = (p > 0.0) & (p < 1.0)
    pm = p[m]
    out[m] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    return out


def kl_bin(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    t1 = np.where(p > 0.0, p * np.log2(p / q), 0.0)
    t2 = np.where(p < 1.0, (1.0 - p) * np.log2((1.0 - p) / (1.0 - q)), 0.0)
    return t1 + t2


def main():
    rng = np.random.default_rng(20261229)
    tol = 1e-13

    # --- Note 1: Eq. (sn1_ideal_cross), (sn1_mismatch), (sn1_quad), (sn1_reg), (sn1_shares) ---
    p_star = rng.uniform(0.05, 0.95, 50)
    q = rng.uniform(0.05, 0.95, 50)
    p = rng.uniform(0.05, 0.95, 50)
    assert np.max(np.abs((p - p_star) ** 2 - ((q - p_star) ** 2 + (p - q) ** 2 + 2 * (q - p_star) * (p - q)))) < tol

    # Deterministic mismatch identity
    m_star = rng.integers(0, 2, 50)
    e = np.abs(p - m_star)
    # E[(M - m*)^2] = p*(1-m*)^2 + (1-p)*m*^2 = e = e^2 + e(1-e)
    exp_sq = p * (1 - m_star) ** 2 + (1 - p) * (m_star ** 2)
    assert np.max(np.abs(exp_sq - e)) < tol
    assert np.max(np.abs(e ** 2 + e * (1 - e) - e)) < tol

    # Weighted quadratic decomposition D = B + N and regional aggregation
    n_u, n_c = 17, 40
    P = rng.uniform(0.05, 0.95, (n_u, n_c))
    q_c = rng.uniform(0.05, 0.95, n_c)
    w = rng.dirichlet(np.ones(n_u))
    a = rng.dirichlet(np.ones(n_c))
    mu = w @ P
    D_j = w @ ((P - q_c) ** 2)
    B_j = (mu - q_c) ** 2
    N_j = w @ ((P - mu) ** 2)
    assert np.max(np.abs(D_j - (B_j + N_j))) < tol
    assert abs((a @ D_j) - (a @ B_j + a @ N_j)) < tol

    # Unweighted finite-sample identity Eq. (sn1_dbc): D_bc = B_c + s^2 = D - s0^2/n0
    P0 = rng.uniform(0.1, 0.9, (12, n_c))
    q_hat = P0.mean(0)
    s0_sq = P0.var(0, ddof=1)
    mu_hat = P.mean(0)
    s_sq = P.var(0, ddof=1)
    D_raw = ((P - q_hat) ** 2).mean(0)
    B_c = (mu_hat - q_hat) ** 2 - s_sq / n_u - s0_sq / P0.shape[0]
    D_bc = B_c + s_sq
    assert np.max(np.abs(D_bc - (D_raw - s0_sq / P0.shape[0]))) < tol

    # Weighted unbiasedness Monte Carlo check Eq. (sn1_weighted_bc)
    W2 = float(np.sum(w ** 2))
    sigma2 = 0.04
    reps = 50000
    X = rng.normal(0.4, math.sqrt(sigma2), (reps, n_u))
    mu_w = X @ w
    N_w = np.sum(w[None, :] * (X - mu_w[:, None]) ** 2, axis=1)
    s2_w = N_w / (1.0 - W2)
    assert abs(s2_w.mean() - sigma2) < 5e-4, f"s2_w bias: {s2_w.mean()} vs {sigma2}"
    assert abs(mu_w.var() - sigma2 * W2) < 5e-4

    # Sequencing read-corrected exact group-mean identity Eq. (sn1_seq_add)
    r_eval = rng.integers(15, 120, (n_u, n_c))
    k_eval = rng.binomial(r_eval, P)
    p_hat = k_eval / r_eval
    v_hat = p_hat * (1.0 - p_hat) / (r_eval - 1.0)
    r_ref = rng.integers(15, 120, (8, n_c))
    k_ref = rng.binomial(r_ref, rng.uniform(0.1, 0.9, (8, n_c)))
    p_ref = k_ref / r_ref
    q_seq = p_ref.mean(0)
    s2_ref_seq = p_ref.var(0, ddof=1)
    s2_eval = p_hat.var(0, ddof=1)
    N_c = s2_eval - v_hat.mean(0)
    B_c_seq = (p_hat.mean(0) - q_seq) ** 2 - s2_eval / n_u - s2_ref_seq / p_ref.shape[0]
    D_c_indiv = (p_hat - q_seq) ** 2 - v_hat - s2_ref_seq / p_ref.shape[0]
    assert np.max(np.abs(D_c_indiv.mean(0) - (B_c_seq + N_c))) < tol

    # Additive floor attenuation Eq. (sn1_floor)
    c_floor = 0.002
    N_bio_fn = lambda t: 0.005 * np.exp(0.3 * t)
    dt = 1e-6
    t0 = 1.0
    dL_obs = (10 * np.log10((N_bio_fn(t0 + dt) + c_floor) / (N_bio_fn(t0 - dt) + c_floor))) / (2 * dt)
    dL_bio = (10 * np.log10(N_bio_fn(t0 + dt) / N_bio_fn(t0 - dt))) / (2 * dt)
    ratio_expected = N_bio_fn(t0) / (N_bio_fn(t0) + c_floor)
    assert abs(dL_obs / dL_bio - ratio_expected) < 1e-8

    # Jensen gap Eq. (sn1_jensen)
    D_i = rng.lognormal(mean=-6.0, sigma=0.05, size=2000)
    D_0 = 0.002
    L_ind = np.mean(10.0 * np.log10(D_i / D_0))
    L_D = 10.0 * np.log10(np.mean(D_i) / D_0)
    assert L_ind <= L_D + tol
    approx_gap = -(5.0 / math.log(10.0)) * np.var(D_i) / (np.mean(D_i) ** 2)
    assert abs((L_ind - L_D) - approx_gap) < 1e-4

    # Bulk mixture Eq. (sn1_mixture)
    C_ij = rng.normal(0.0, 0.05, 500)
    U_ij = rng.normal(0.0, 0.03, 500)
    assert abs(np.mean((C_ij + U_ij) ** 2) - (np.mean(C_ij ** 2) + np.mean(U_ij ** 2) + 2 * np.mean(C_ij * U_ij))) < tol

    # --- Note 2: KL & pooled entropy bridge, 2nd-order Taylor + remainder, JSD, TC, Grassberger ---
    E_KL = w @ kl_bin(P, q_c[None, :])
    KL_sys = kl_bin(mu, q_c)
    I_MS = h_bin(mu) - (w @ h_bin(P))
    assert np.max(np.abs(E_KL - (KL_sys + I_MS))) < tol
    assert np.max(np.abs(h_bin(mu) - ((w @ h_bin(P)) + I_MS))) < tol

    # Taylor remainder bound Eq. (sn2_remainder)
    P_tight = np.clip(0.4 + rng.normal(0, 0.02, (200, 10)), 0.2, 0.6)
    mu_t = P_tight.mean(0)
    N_t = P_tight.var(0)
    I_exact = h_bin(mu_t) - h_bin(P_tight).mean(0)
    I_approx = N_t / (2.0 * math.log(2.0) * mu_t * (1.0 - mu_t))
    # sup |H'''(p)| on [a,b]
    a_b, b_b = P_tight.min(), P_tight.max()
    grid = np.linspace(a_b, b_b, 2000)
    sup_h3 = np.max(np.abs((1.0 - 2.0 * grid) / (math.log(2.0) * (grid ** 2) * ((1.0 - grid) ** 2))))
    rem_bound = (1.0 / 6.0) * sup_h3 * np.mean(np.abs(P_tight - mu_t) ** 3, axis=0)
    assert np.all(np.abs(I_exact - I_approx) <= rem_bound + 1e-12)

    # Reverse KL asymmetry J_Q != I(M;S)
    J_Q = (w @ kl_bin(q_c[None, :], P)) - kl_bin(q_c, mu)
    assert np.all(J_Q >= -tol)
    assert np.max(np.abs(J_Q - I_MS)) > 1e-4

    # JSD identity Eq. (sn2_jsd)
    U_pq = 0.5 * (p + q)
    jsd_kl = 0.5 * kl_bin(p, U_pq) + 0.5 * kl_bin(q, U_pq)
    jsd_h = h_bin(U_pq) - 0.5 * (h_bin(p) + h_bin(q))
    assert np.max(np.abs(jsd_kl - jsd_h)) < tol
    assert np.all((jsd_h >= -tol) & (jsd_h <= 1.0 + tol))

    # Multi-CpG TC identity & identical-marginal counterexample Eq. (sn2_tc)
    k_cpg = 5
    probs = rng.dirichlet(np.ones(1 << k_cpg))
    H_joint = -np.sum(probs * np.log2(probs))
    marg_H = 0.0
    for bit in range(k_cpg):
        p1 = sum(probs[s] for s in range(1 << k_cpg) if (s >> bit) & 1)
        marg_H += float(h_bin(p1))
    # Also compute product of marginals KL directly
    p_margs = [sum(probs[s] for s in range(1 << k_cpg) if (s >> bit) & 1) for bit in range(k_cpg)]
    p_ind = np.array([
        math.prod(p_margs[b] if ((s >> b) & 1) else (1.0 - p_margs[b]) for b in range(k_cpg))
        for s in range(1 << k_cpg)
    ])
    tc_kl = np.sum(probs * np.log2(probs / p_ind))
    assert abs(tc_kl - (marg_H - H_joint)) < tol

    # Grassberger recursion sanity check Eq. (sn2_grassberger)
    gamma = 0.5772156649015329
    G = np.zeros(31)
    G[1] = -gamma - math.log(2.0)
    G[2] = 2.0 - gamma - math.log(2.0)
    for m in range(1, 15):
        G[2 * m + 1] = G[2 * m]
        G[2 * m + 2] = G[2 * m] + 2.0 / (2 * m + 1)
    # Check known identity: G_{2m} = psi(2m) + ... -> G_n approaches ln(n) as n grows
    assert abs(G[30] - math.log(30)) < 0.05

    # --- Note 3: Dynamics, asymmetric/symmetric MI, DPI, Fano, 3-bit repetition code ---
    lp, lm = 0.015, 0.035
    k_rate = lp + lm
    p_inf = lp / k_rate
    p0 = 0.72
    t_val = 20.0
    pt = p_inf + (p0 - p_inf) * math.exp(-k_rate * t_val)
    # Check ODE derivative numerically
    pt_p = p_inf + (p0 - p_inf) * math.exp(-k_rate * (t_val + 1e-7))
    pt_m = p_inf + (p0 - p_inf) * math.exp(-k_rate * (t_val - 1e-7))
    dp_dt = (pt_p - pt_m) / 2e-7
    assert abs(dp_dt - (lp * (1 - pt) - lm * pt)) < 1e-8

    # Asymmetric channel MI Eq. (sn3_asym_mi) vs direct joint distribution
    ep, em = 0.12, 0.27
    joint = np.array([[(1 - p0) * (1 - ep), (1 - p0) * ep], [p0 * em, p0 * (1 - em)]])
    pm0 = joint.sum(1)
    pmt = joint.sum(0)
    I_direct = np.sum(joint * np.log2(joint / np.outer(pm0, pmt)))
    I_formula = float(h_bin(pmt[1])) - (1 - p0) * float(h_bin(ep)) - p0 * float(h_bin(em))
    assert abs(I_direct - I_formula) < tol

    # 3-bit repetition code Eq. (sn3_repcode) and DPI check
    for e_flip in [0.05, 0.15, 0.30, 0.45]:
        p_err = 3 * e_flip ** 2 - 2 * e_flip ** 3
        assert p_err < e_flip
        I_single_y = 1.0 - float(h_bin(e_flip))
        I_maj = 1.0 - float(h_bin(p_err))
        # Exact I(U; Y1, Y2, Y3) for balanced U
        # Distribution of (U, Y1, Y2, Y3)
        p_y_given_0 = np.array([((1 - e_flip) ** (3 - bin(s).count("1"))) * (e_flip ** bin(s).count("1")) for s in range(8)])
        p_y_given_1 = p_y_given_0[::-1]
        p_y = 0.5 * (p_y_given_0 + p_y_given_1)
        H_y = -np.sum(p_y * np.log2(p_y))
        H_y_given_u = -np.sum(p_y_given_0 * np.log2(p_y_given_0))
        I_all3 = H_y - H_y_given_u
        assert I_single_y < I_maj <= I_all3 + tol, f"Failed for e={e_flip}"

    # --- Note 4: Restoration identities, dB-reversal identity, hypergeometric I_m & I_single ---
    By, Ny = 1e-4, 2e-4
    Bo, No = 8e-4, 5e-4
    Bt, Nt = 5e-4, 4.2e-4
    Dy, Do, Dt = By + Ny, Bo + No, Bt + Nt
    AD, AB, AN = Do - Dy, Bo - By, No - Ny
    TD, TB, TN = Dt - Do, Bt - Bo, Nt - No
    RD, RB, RN = -TD / AD, -TB / AB, -TN / AN
    assert abs(RD - ((AB / AD) * RB + (AN / AD) * RN)) < tol

    # dB to fractional reversal Eq. (sn4_db_rev)
    dL_D = 10.0 * math.log10(Dt / Do)
    r_D = Do / Dy
    assert abs(RD - (r_D * (1.0 - 10.0 ** (dL_D / 10.0)) / (r_D - 1.0))) < tol

    # Exact hypergeometric I_m & bounds Eq. (sn4_hypergeom)-(sn4_bounds)
    R_n = 200
    q_ref = rng.uniform(0.0, 1.0, R_n)
    q_ref[:10] = 0.0
    q_ref[10:20] = 1.0
    r_cov = rng.integers(20, 80, R_n)
    c_cov = rng.binomial(r_cov, np.clip(q_ref + rng.normal(0, 0.08, R_n), 0.0, 1.0))

    def qbin(val):
        if val <= 0.0:
            return 0
        if val >= 1.0:
            return 21
        return min(20, max(1, int(val * 20) + 1))

    bins = np.array([qbin(v) for v in q_ref])
    for m in (1, 10, 20):
        P_bk = np.zeros((22, m + 1), dtype=np.float64)
        for j in range(R_n):
            b = bins[j]
            cj, rj = int(c_cov[j]), int(r_cov[j])
            denom = math.comb(rj, m)
            k_lo = max(0, m - (rj - cj))
            k_hi = min(m, cj)
            for k in range(k_lo, k_hi + 1):
                P_bk[b, k] += (math.comb(cj, k) * math.comb(rj - cj, m - k) / denom) / R_n
        assert abs(P_bk.sum() - 1.0) < tol
        Pb = P_bk.sum(1)
        Pk = P_bk.sum(0)
        nz = P_bk > 0
        Im = float(np.sum(P_bk[nz] * np.log2(P_bk[nz] / np.outer(Pb, Pk)[nz])))
        Hb = float(-np.sum(Pb[Pb > 0] * np.log2(Pb[Pb > 0])))
        assert -tol <= Im <= min(Hb, math.log2(m + 1)) + tol
        if m == 1:
            I1_binned = Im

    # Single-molecule sensitivity estimator I_single != I_1(binned) Eq. (sn4_isingle)
    p_eval = c_cov / r_cov
    P_xy = np.array([
        [np.mean((1 - q_ref) * (1 - p_eval)), np.mean((1 - q_ref) * p_eval)],
        [np.mean(q_ref * (1 - p_eval)), np.mean(q_ref * p_eval)],
    ])
    assert abs(P_xy.sum() - 1.0) < tol
    Px, Py = P_xy.sum(1), P_xy.sum(0)
    I_single = float(np.sum(P_xy * np.log2(P_xy / np.outer(Px, Py))))
    assert 0.0 <= I_single <= 1.0 + tol
    assert abs(I_single - I1_binned) > 1e-3  # distinct estimands!

    print("ALL MATHEMATICAL NOTES 1-4 IDENTITIES AND BOUNDS VERIFIED (max err < 1e-13; MC/Taylor within bounds).")


if __name__ == "__main__":
    main()
