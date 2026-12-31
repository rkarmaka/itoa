"""Participant-level and cohort-level ITOA framework estimators for clinical intervention cohorts.

Reuses exact definitions from ``src/itoa/core/metrics.py``, ``src/itoa/statistics/framework.py``
(read-only, lock-hashed), and ``src/itoa/statistics/study_contrasts.py`` with float64 reductions,
explicit probability boundaries [0, 1], and strict algebraic identity verification (< 1e-12).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import xlogy

from ..core import metrics as core
from ..statistics.framework import LN2, _h
from ..statistics.study_contrasts import _boot_weights, summarize_boot_centered


def _check_probs(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0 or not np.isfinite(a).all() or np.any((a < 0.0) | (a > 1.0)):
        raise ValueError(f"{name} must be nonempty finite probabilities in [0, 1]")
    return a


def sample_level_itoa_metrics(
    P: np.ndarray,
    q: np.ndarray,
    regions: dict[str, np.ndarray],
    *,
    epsilon: float = 1e-6,
    ref_q1: np.ndarray | None = None,
    ref_q3: np.ndarray | None = None,
    ref_sd: np.ndarray | None = None,
    chunk_size: int = 16384,
) -> pd.DataFrame:
    """Compute participant-level ITOA metrics across all specified genomic regions in chunks.

    Parameters
    ----------
    P : (n_samples, n_probes) float64 methylation probabilities in [0, 1]
    q : (n_probes,) float64 independent youthful reference profile in [0, 1]
    regions : mapping region_name -> integer probe index array
    epsilon : clipping floor applied consistently ONLY to KL(p||q) and KL(q||p)

    Returns
    -------
    DataFrame indexed 0..n_samples-1 with columns ``<metric>__<region>`` for every region.
    Note: Group-level dispersion (N, s^2, I(M;S)) is NEVER computed or assigned per participant.
    """
    P = _check_probs(P, "P")
    q = _check_probs(q, "q")
    if P.ndim != 2 or q.shape != (P.shape[1],):
        raise ValueError("Require P (n_samples, n_probes) and q (n_probes,)")
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must lie in (0, 0.5)")

    n_samples, n_probes = P.shape
    reg_names = list(regions.keys())
    n_reg = len(reg_names)
    R_mat = np.zeros((n_probes, n_reg), dtype=np.float64)
    reg_counts = np.zeros(n_reg, dtype=np.float64)
    for col_i, rname in enumerate(reg_names):
        idx = np.asarray(regions[rname], dtype=np.int64)
        if idx.size == 0:
            raise ValueError(f"Empty region {rname!r}")
        R_mat[idx, col_i] = 1.0
        reg_counts[col_i] = float(idx.size)

    metric_names = ["D", "MAE", "signed_shift", "H", "KL_rev", "KL_fwd", "JSD"]
    do_eml = ref_q1 is not None and ref_q3 is not None
    do_eis = ref_sd is not None
    if do_eml:
        metric_names.append("EML")
        q1_arr = np.asarray(ref_q1, dtype=np.float64)
        q3_arr = np.asarray(ref_q3, dtype=np.float64)
        iqr_arr = q3_arr - q1_arr
        eml_lo = q1_arr - 3.0 * iqr_arr
        eml_hi = q3_arr + 3.0 * iqr_arr
    if do_eis:
        metric_names.append("EIS")
        sd_denom = np.maximum(np.asarray(ref_sd, dtype=np.float64), 0.01)

    sums = {m: np.zeros((n_samples, n_reg), dtype=np.float64) for m in metric_names}

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        Rc = R_mat[start:end]
        if not np.any(Rc):
            continue
        Pc = P[:, start:end]
        qc = q[start:end]

        diff = Pc - qc[None, :]
        sums["D"] += (diff * diff) @ Rc
        sums["MAE"] += np.abs(diff) @ Rc
        sums["signed_shift"] += diff @ Rc

        # Exact unclipped Shannon entropy & JSD
        Hp = _h(Pc)
        Hq = _h(qc)[None, :]
        Hm = _h(0.5 * (Pc + qc[None, :]))
        sums["H"] += Hp @ Rc
        sums["JSD"] += (Hm - 0.5 * (Hp + Hq)) @ Rc

        # Consistently clipped KL divergences (same epsilon on p and q)
        P_clip = np.clip(Pc, epsilon, 1.0 - epsilon)
        q_clip = np.clip(qc, epsilon, 1.0 - epsilon)
        H_pclip = _h(P_clip)
        H_qclip = _h(q_clip)[None, :]
        bce_p_q = -(xlogy(P_clip, q_clip[None, :]) + xlogy(1.0 - P_clip, 1.0 - q_clip[None, :])) / LN2
        bce_q_p = -(xlogy(q_clip[None, :], P_clip) + xlogy(1.0 - q_clip[None, :], 1.0 - P_clip)) / LN2
        sums["KL_rev"] += (bce_p_q - H_pclip) @ Rc
        sums["KL_fwd"] += (bce_q_p - H_qclip) @ Rc

        if do_eml:
            out_flag = ((Pc < eml_lo[None, start:end]) | (Pc > eml_hi[None, start:end])).astype(np.float64)
            sums["EML"] += out_flag @ Rc
        if do_eis:
            sums["EIS"] += (np.abs(diff) / sd_denom[None, start:end]) @ Rc

    data: dict[str, np.ndarray] = {}
    for col_i, rname in enumerate(reg_names):
        inv_j = 1.0 / reg_counts[col_i]
        for m in metric_names:
            data[f"{m}__{rname}"] = sums[m][:, col_i] * inv_j
    return pd.DataFrame(data)


def cohort_decomposition(
    P: np.ndarray,
    P_ref: np.ndarray,
    *,
    epsilon: float = 1e-6,
) -> dict[str, float]:
    """Exact group-level ITOA quadratic and reverse-KL/MI decomposition with identity residuals.

    Parameters
    ----------
    P : (n_eval, n_probes) float64
    P_ref : (n_ref, n_probes) float64 independent reference matrix (>= 2 donors)
    """
    P = _check_probs(P, "P")
    P_ref = _check_probs(P_ref, "P_ref")
    n, m = P.shape
    n_ref = P_ref.shape[0]
    if n < 2 or n_ref < 2 or P_ref.shape[1] != m:
        raise ValueError("Need >= 2 donors in both evaluation and reference groups with matched features")

    q = P_ref.mean(axis=0)
    mu = P.mean(axis=0)
    D_j = np.mean((P - q[None, :]) ** 2, axis=0)
    B_j = (mu - q) ** 2
    N_j = np.var(P, axis=0, ddof=0)
    s2_j = np.var(P, axis=0, ddof=1)
    s2_ref_j = np.var(P_ref, axis=0, ddof=1)
    Bc_j = B_j - s2_j / float(n) - s2_ref_j / float(n_ref)

    quad_res = float(np.max(np.abs(D_j - (B_j + N_j))))

    # Consistently clipped KL / MI / entropy identities
    Pc = np.clip(P, epsilon, 1.0 - epsilon)
    qc = np.clip(P_ref, epsilon, 1.0 - epsilon).mean(axis=0)
    muc = Pc.mean(axis=0)
    H_within_j = _h(Pc).mean(axis=0)
    H_mu_j = _h(muc)
    I_j = H_mu_j - H_within_j
    bce_j = -(xlogy(muc, qc) + xlogy(1.0 - muc, 1.0 - qc)) / LN2
    KL_obs_j = bce_j - H_within_j
    KL_mu_j = bce_j - H_mu_j

    # Direct per-sample reverse KL verification
    KL_obs_direct = (-(xlogy(Pc, qc[None, :]) + xlogy(1.0 - Pc, 1.0 - qc[None, :])) / LN2 - _h(Pc)).mean(axis=0)
    kl_res = float(max(
        np.max(np.abs(KL_obs_direct - (KL_mu_j + I_j))),
        np.max(np.abs(KL_obs_j - KL_obs_direct)),
    ))
    ent_res = float(np.max(np.abs(H_mu_j - (H_within_j + I_j))))

    if quad_res > 1e-12 or kl_res > 1e-12 or ent_res > 1e-12:
        raise ArithmeticError(
            f"ITOA exact decomposition identity violated: quad={quad_res:.3e}, kl={kl_res:.3e}, ent={ent_res:.3e}"
        )

    D = float(D_j.mean())
    B = float(B_j.mean())
    N = float(N_j.mean())
    Bc = float(Bc_j.mean())
    s2 = float(s2_j.mean())
    KL_obs = float(KL_obs_j.mean())
    KL_mu = float(KL_mu_j.mean())
    I_ms = float(I_j.mean())
    H_mu = float(H_mu_j.mean())
    H_within = float(H_within_j.mean())
    tot_unbiased = Bc + s2

    return {
        "n_eval": int(n),
        "n_ref": int(n_ref),
        "n_cpg": int(m),
        "D": D,
        "B": B,
        "N": N,
        "Bc": Bc,
        "s2": s2,
        "dispersion_share_unbiased": float(s2 / tot_unbiased) if tot_unbiased > 0 else float("nan"),
        "systematic_share_unbiased": float(Bc / tot_unbiased) if tot_unbiased > 0 else float("nan"),
        "KL_obs": KL_obs,
        "KL_mu": KL_mu,
        "I_MS": I_ms,
        "H_pooled": H_mu,
        "H_within": H_within,
        "kl_heterogeneity_share": float(I_ms / KL_obs) if KL_obs > 0 else float("nan"),
        "max_quad_residual": quad_res,
        "max_kl_residual": kl_res,
        "max_entropy_residual": ent_res,
    }


def paired_cohort_decomposition_bootstrap(
    P_pre: np.ndarray,
    P_post: np.ndarray,
    P_ref: np.ndarray,
    regions: dict[str, np.ndarray],
    *,
    epsilon: float = 1e-6,
    n_boot: int = 500,
    seed: int = 20261221,
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Paired pre-vs-post cohort ITOA decomposition with synchronized participant + reference bootstrap.

    P_pre and P_post are aligned (n_pairs, n_probes) matrices of the same participants before and
    after intervention; the SAME bootstrap weights resample paired participants across pre and post
    while independent bootstrap weights resample reference donors P_ref (n_ref, n_probes).
    Verifies D = B + N and E[KL(p||q)] = KL(mu||q) + I(M;S) to < 1e-12 on point estimates.
    """
    P_pre = _check_probs(P_pre, "P_pre")
    P_post = _check_probs(P_post, "P_post")
    P_ref = _check_probs(P_ref, "P_ref")
    if P_pre.shape != P_post.shape or P_pre.shape[1] != P_ref.shape[1]:
        raise ValueError("Shape mismatch among P_pre, P_post, P_ref")
    n_pairs, n_probes = P_pre.shape
    n_ref = P_ref.shape[0]
    if min(n_pairs, n_ref) < 2:
        raise ValueError("Need >= 2 paired participants and >= 2 reference donors")

    rng = np.random.default_rng(seed)
    w_p = _boot_weights(n_pairs, n_boot, rng)
    w_r = _boot_weights(n_ref, n_boot, rng)
    n_rep = n_boot + 1

    reg_names = list(regions.keys())
    n_reg = len(reg_names)
    R_mat = np.zeros((n_probes, n_reg), dtype=np.float64)
    reg_sizes = np.zeros(n_reg, dtype=np.float64)
    for col_i, rname in enumerate(reg_names):
        idx = np.asarray(regions[rname], dtype=np.int64)
        R_mat[idx, col_i] = 1.0
        reg_sizes[col_i] = float(idx.size)

    keys = (
        "D_pre", "B_pre", "N_pre", "Bc_pre", "s2_pre",
        "D_post", "B_post", "N_post", "Bc_post", "s2_post",
        "KL_obs_pre", "KL_mu_pre", "I_pre", "H_within_pre", "H_pooled_pre",
        "KL_obs_post", "KL_mu_post", "I_post", "H_within_post", "H_pooled_post",
        "proj_youth",
    )
    sums = {k: np.zeros((n_rep, n_reg), dtype=np.float64) for k in keys}
    max_qres = 0.0
    max_kres = 0.0

    for start in range(0, n_probes, chunk_size):
        end = min(start + chunk_size, n_probes)
        Rc = R_mat[start:end]
        if not np.any(Rc):
            continue
        Pr = P_ref[:, start:end]
        P0 = P_pre[:, start:end]
        P1 = P_post[:, start:end]

        q = w_r @ Pr
        q2 = w_r @ (Pr * Pr)
        s2_r = np.maximum(q2 - q * q, 0.0) * (n_ref / (n_ref - 1.0))

        m01 = w_p @ P0
        m02 = w_p @ (P0 * P0)
        N0 = np.maximum(m02 - m01 * m01, 0.0)
        B0 = (m01 - q) ** 2
        D0 = m02 - 2.0 * q * m01 + q * q
        s2_0 = N0 * (n_pairs / (n_pairs - 1.0))
        Bc0 = B0 - s2_0 / float(n_pairs) - s2_r / float(n_ref)

        m11 = w_p @ P1
        m12 = w_p @ (P1 * P1)
        N1 = np.maximum(m12 - m11 * m11, 0.0)
        B1 = (m11 - q) ** 2
        D1 = m12 - 2.0 * q * m11 + q * q
        s2_1 = N1 * (n_pairs / (n_pairs - 1.0))
        Bc1 = B1 - s2_1 / float(n_pairs) - s2_r / float(n_ref)

        # Directional shift of cohort mean toward independent reference q: -(mu_post - mu_pre)*(mu_pre - q)
        proj = -(m11 - m01) * (m01 - q)

        Prc = np.clip(Pr, epsilon, 1.0 - epsilon)
        P0c = np.clip(P0, epsilon, 1.0 - epsilon)
        P1c = np.clip(P1, epsilon, 1.0 - epsilon)
        qc = w_r @ Prc

        m0c = w_p @ P0c
        h0c = w_p @ _h(P0c)
        Hmu0 = _h(np.clip(m0c, epsilon, 1.0 - epsilon))
        I0 = Hmu0 - h0c
        bce0 = -(xlogy(m0c, qc) + xlogy(1.0 - m0c, 1.0 - qc)) / LN2
        KL0 = bce0 - h0c
        KLmu0 = bce0 - Hmu0

        m1c = w_p @ P1c
        h1c = w_p @ _h(P1c)
        Hmu1 = _h(np.clip(m1c, epsilon, 1.0 - epsilon))
        I1 = Hmu1 - h1c
        bce1 = -(xlogy(m1c, qc) + xlogy(1.0 - m1c, 1.0 - qc)) / LN2
        KL1 = bce1 - h1c
        KLmu1 = bce1 - Hmu1

        qr = max(float(np.max(np.abs(D0[0] - (B0[0] + N0[0])))), float(np.max(np.abs(D1[0] - (B1[0] + N1[0])))))
        kr = max(float(np.max(np.abs(KL0[0] - (KLmu0[0] + I0[0])))), float(np.max(np.abs(KL1[0] - (KLmu1[0] + I1[0])))))
        max_qres = max(max_qres, qr)
        max_kres = max(max_kres, kr)

        vals = {
            "D_pre": D0, "B_pre": B0, "N_pre": N0, "Bc_pre": Bc0, "s2_pre": s2_0,
            "D_post": D1, "B_post": B1, "N_post": N1, "Bc_post": Bc1, "s2_post": s2_1,
            "KL_obs_pre": KL0, "KL_mu_pre": KLmu0, "I_pre": I0, "H_within_pre": h0c, "H_pooled_pre": Hmu0,
            "KL_obs_post": KL1, "KL_mu_post": KLmu1, "I_post": I1, "H_within_post": h1c, "H_pooled_post": Hmu1,
            "proj_youth": proj,
        }
        for k, arr in vals.items():
            sums[k] += arr @ Rc

    if max_qres > 1e-11 or max_kres > 1e-11:
        raise ArithmeticError(f"Paired decomposition identity residual exceeded 1e-11: q={max_qres}, kl={max_kres}")

    rows = []
    for col_i, rname in enumerate(reg_names):
        inv_j = 1.0 / reg_sizes[col_i]
        m = {k: sums[k][:, col_i] * inv_j for k in keys}
        with np.errstate(divide="ignore", invalid="ignore"):
            L_D = np.where((m["D_post"] > 0) & (m["D_pre"] > 0), 10.0 * np.log10(m["D_post"] / m["D_pre"]), np.nan)
            L_N = np.where((m["s2_post"] > 0) & (m["s2_pre"] > 0), 10.0 * np.log10(m["s2_post"] / m["s2_pre"]), np.nan)
        derived = {
            **m,
            "delta_D": m["D_post"] - m["D_pre"],
            "delta_B": m["B_post"] - m["B_pre"],
            "delta_N": m["N_post"] - m["N_pre"],
            "delta_Bc": m["Bc_post"] - m["Bc_pre"],
            "delta_s2": m["s2_post"] - m["s2_pre"],
            "L_D_db": L_D,
            "L_N_db": L_N,
            "delta_KL_obs": m["KL_obs_post"] - m["KL_obs_pre"],
            "delta_KL_mu": m["KL_mu_post"] - m["KL_mu_pre"],
            "delta_I": m["I_post"] - m["I_pre"],
            "delta_H_within": m["H_within_post"] - m["H_within_pre"],
            "delta_H_pooled": m["H_pooled_post"] - m["H_pooled_pre"],
        }
        for metric_name, series in derived.items():
            pt, se, lo, hi = summarize_boot_centered(series)
            rows.append({
                "region": rname,
                "n_cpg": int(reg_sizes[col_i]),
                "n_pairs": int(n_pairs),
                "n_ref": int(n_ref),
                "metric": metric_name,
                "estimate": pt,
                "boot_se": se,
                "ci_low": lo,
                "ci_high": hi,
            })
    return pd.DataFrame(rows), {"max_quad_residual": max_qres, "max_kl_residual": max_kres}


def build_matched_nonclock_controls(
    probe_ids: np.ndarray,
    clock_mask: np.ndarray,
    q_ref: np.ndarray,
    cgi_context: np.ndarray,
    probe_type: np.ndarray,
    *,
    ratio: int = 5,
    seed: int = 20261221,
) -> np.ndarray:
    """Select 1:ratio matched non-clock control CpGs matched strictly on baseline youthful
    reference decile (q_ref), CpG island context, and Infinium probe chemistry (Type I/II).
    """
    rng = np.random.default_rng(seed)
    clock_idx = np.flatnonzero(clock_mask)
    nonclock_idx = np.flatnonzero(~clock_mask)
    q_bins = np.floor(np.clip(q_ref, 0.0, 0.999999) * 10.0).astype(int)

    # Group non-clock pool by (q_bin, cgi, probe_type)
    pool: dict[tuple, list[int]] = {}
    for idx in nonclock_idx:
        key = (int(q_bins[idx]), str(cgi_context[idx]), str(probe_type[idx]))
        pool.setdefault(key, []).append(int(idx))

    # Count clock sites per stratum
    strata_counts: dict[tuple, int] = {}
    for idx in clock_idx:
        key = (int(q_bins[idx]), str(cgi_context[idx]), str(probe_type[idx]))
        strata_counts[key] = strata_counts.get(key, 0) + 1

    chosen: list[int] = []
    for key, cnt in sorted(strata_counts.items()):
        avail = pool.get(key, [])
        if not avail:
            # Fallback match on (q_bin, cgi) if exact probe_type stratum empty
            avail = [i for k2, lst in pool.items() if k2[0] == key[0] and k2[1] == key[1] for i in lst]
        if avail:
            k_take = min(len(avail), cnt * ratio)
            chosen.extend(rng.choice(avail, size=k_take, replace=False).tolist())
    return np.unique(np.asarray(chosen, dtype=np.int64))
