"""Pure float64 single-cell / single-molecule joint molecular organization statistics (Claims R1 & R2).

Definitions only (zero I/O). Every entropy quantity is expressed in bits (log2) using float64 reductions:
  - H_joint: joint entropy of a k-CpG binary state vector M in {0, 1}^k across d observed molecules/cells.
  - S_marg = sum_{j=1}^k H(M_j): sum of marginal single-CpG entropies.
  - TC = S_marg - H_joint: unclipped total correlation (multi-information), obeying the exact identity
    H_joint = S_marg - TC (both for plug-in and Grassberger estimators).

Interpretation notes:
  - Marginal probabilities do not determine joint organization: matched-beta contrasts and independent-site
    permutation nulls (preserving exact column sums) are required to separate dependence from marginality.
  - Single-cell diploid scRRBS joint calls are explicitly distinguished from bulk single-read WGBS haplotypes.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import digamma

from .framework import miller_madow_entropy as _fw_miller_madow_entropy
from .framework import plugin_entropy as _fw_plugin_entropy

LN2 = math.log(2.0)
EULER_GAMMA = 0.5772156649015329


def _grassberger_g_table(max_n: int) -> np.ndarray:
    """Exact Grassberger (2003) G_n sequence via recurrence (float64, G_0 = 0).

    G_1 = -gamma - ln(2), G_2 = 2 - gamma - ln(2),
    G_{2m+1} = G_{2m}, G_{2m+2} = G_{2m} + 2 / (2m + 1).
    """
    nmax = max(int(max_n), 2)
    G = np.zeros(nmax + 1, dtype=np.float64)
    G[1] = -EULER_GAMMA - LN2
    G[2] = 2.0 - EULER_GAMMA - LN2
    for m in range(1, (nmax // 2) + 1):
        odd = 2 * m + 1
        even = 2 * m + 2
        if odd <= nmax:
            G[odd] = G[2 * m]
        if even <= nmax:
            G[even] = G[2 * m] + 2.0 / float(odd)
    return G


def plugin_entropy_bits(counts: np.ndarray) -> float:
    """Plug-in Shannon entropy (bits) of a non-negative count vector (delegates to framework.plugin_entropy)."""
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0.0]
    if float(c.sum()) <= 0.0:
        return np.nan
    return _fw_plugin_entropy(c)


def miller_madow_entropy_bits(counts: np.ndarray) -> float:
    """Miller-Madow finite-sample bias-corrected entropy (bits; delegates to framework.miller_madow_entropy)."""
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0.0]
    if float(c.sum()) <= 0.0:
        return np.nan
    return _fw_miller_madow_entropy(c)


def grassberger_entropy_bits(counts: np.ndarray, g_table: np.ndarray | None = None) -> float:
    """Exact fixed-N Grassberger (2003, Eq. 27) low-bias entropy estimator (bits).

    Uses ``(psi(N) - (1/N) sum_{n_i > 0} n_i G(n_i)) / ln 2`` with exact monomorphic boundary
    ``H = 0.0`` when only a single state is observed (``n_1 == N``), preventing the O(1/N)
    odd/even oscillation of ``ln(N) - G(N)`` from injecting phantom entropy or TC onto constant sites.
    """
    c = np.asarray(counts, dtype=np.int64)
    c = c[c > 0]
    n = int(c.sum())
    if n <= 0:
        return np.nan
    if len(c) <= 1:
        return 0.0
    gt = g_table if (g_table is not None and len(g_table) > int(c.max())) else _grassberger_g_table(int(c.max()))
    h_nats = float(digamma(float(n))) - float(np.sum(c.astype(np.float64) * gt[c], dtype=np.float64)) / float(n)
    return float(h_nats / LN2)


def block_joint_metrics(
    M: np.ndarray,
    *,
    n_perm: int = 0,
    seed: int = 42,
    g_table: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Grassberger, plug-in, and Miller-Madow joint entropy, summed marginal entropy, and TC.

    Parameters
    ----------
    M : ndarray of shape (d, k)
        Binary {0, 1} methylation calls across d molecules/cells (rows) and k CpGs (columns).
    n_perm : int
        If > 0, run column-wise independent permutations preserving exact marginal sums to compute
        TC_null_mean (plug-in and Grassberger) and one-sided upper permutation p-value P(TC_perm >= TC_obs).
    """
    arr = np.asarray(M, dtype=np.int8)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f'Expected 2-D binary matrix with d>=2, k>=2; got {arr.shape}')
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError('M must contain strictly binary {0, 1} entries')
    d, k = arr.shape
    gt = g_table if (g_table is not None and len(g_table) > d) else _grassberger_g_table(d)

    # Encode k-bit rows into integers in [0, 2^k - 1]
    weights = (1 << np.arange(k - 1, -1, -1, dtype=np.int64))
    codes = (arr.astype(np.int64) * weights[None, :]).sum(axis=1)
    n_states = 1 << k
    joint_counts = np.bincount(codes, minlength=n_states)

    # Marginal counts per CpG j: (k1, d - k1)
    ones = arr.sum(axis=0, dtype=np.int64)
    zeros = d - ones

    h_joint_pl = plugin_entropy_bits(joint_counts)
    h_joint_mm = miller_madow_entropy_bits(joint_counts)
    h_joint_gr = grassberger_entropy_bits(joint_counts, gt)

    s_marg_pl = 0.0
    s_marg_mm = 0.0
    s_marg_gr = 0.0
    for j in range(k):
        mc = np.array([zeros[j], ones[j]], dtype=np.int64)
        s_marg_pl += plugin_entropy_bits(mc)
        s_marg_mm += miller_madow_entropy_bits(mc)
        s_marg_gr += grassberger_entropy_bits(mc, gt)

    tc_pl = float(s_marg_pl - h_joint_pl)
    tc_mm = float(s_marg_mm - h_joint_mm)
    tc_gr = float(s_marg_gr - h_joint_gr)
    mean_beta = float(ones.sum() / float(d * k))

    out: dict[str, float] = {
        'd_obs': float(d),
        'k_cpg': float(k),
        'mean_beta': mean_beta,
        'n_unique_patterns': float(np.count_nonzero(joint_counts)),
        'H_joint_grassberger': h_joint_gr,
        'S_marg_grassberger': s_marg_gr,
        'TC_grassberger': tc_gr,
        'H_joint_plugin': h_joint_pl,
        'S_marg_plugin': s_marg_pl,
        'TC_plugin': tc_pl,
        'H_joint_mm': h_joint_mm,
        'S_marg_mm': s_marg_mm,
        'TC_mm': tc_mm,
    }

    if n_perm > 0:
        rng = np.random.default_rng(seed)
        perm_tc_pl = np.empty(n_perm, dtype=np.float64)
        perm_tc_gr = np.empty(n_perm, dtype=np.float64)
        # Preserve each column's exact number of 1s by permuting rows independently per column
        cols = [arr[:, j].copy() for j in range(k)]
        for p_i in range(n_perm):
            pcodes = np.zeros(d, dtype=np.int64)
            for j in range(k):
                perm_col = rng.permutation(cols[j])
                pcodes += perm_col.astype(np.int64) * weights[j]
            jc = np.bincount(pcodes, minlength=n_states)
            perm_tc_pl[p_i] = s_marg_pl - plugin_entropy_bits(jc)
            perm_tc_gr[p_i] = s_marg_gr - grassberger_entropy_bits(jc, gt)
        out['TC_null_plugin_mean'] = float(np.mean(perm_tc_pl))
        out['TC_null_grassberger_mean'] = float(np.mean(perm_tc_gr))
        out['TC_perm_p'] = float((np.sum(perm_tc_pl >= tc_pl - 1e-12) + 1) / (n_perm + 1))
        out['TC_excess_plugin'] = float(tc_pl - out['TC_null_plugin_mean'])
        out['TC_excess_grassberger'] = float(tc_gr - out['TC_null_grassberger_mean'])

    return out


def subsample_and_score_blocks(
    blocks: Sequence[np.ndarray],
    *,
    target_depth: int = 15,
    seed: int = 42,
    n_perm: int = 0,
) -> pd.DataFrame:
    """Subsample each (d_i, k) block without replacement to exact ``target_depth`` and compute joint metrics."""
    rng = np.random.default_rng(seed)
    gt = _grassberger_g_table(target_depth)
    rows: list[dict[str, float]] = []
    for idx, M in enumerate(blocks):
        arr = np.asarray(M, dtype=np.int8)
        d = arr.shape[0]
        if d < target_depth:
            continue
        if d > target_depth:
            pick = rng.choice(d, size=target_depth, replace=False)
            sub = arr[pick]
        else:
            sub = arr
        met = block_joint_metrics(sub, n_perm=n_perm, seed=seed + idx + 1, g_table=gt)
        met['block_idx'] = float(idx)
        met['raw_depth'] = float(d)
        rows.append(met)
    return pd.DataFrame(rows)


def _boot_diff_ci(a: np.ndarray, b: np.ndarray, *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float]:
    """Difference of means (a - b) with percentile block-bootstrap 95% CI and Welch/MWU support."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, np.nan, np.nan
    est = float(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    se = float(np.std(diffs, ddof=1))
    lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
    return est, se, lo, hi


def match_blocks_on_marginal(
    treated_df: pd.DataFrame,
    control_df: pd.DataFrame,
    *,
    caliper_beta: float = 0.03,
    caliper_smarg: float | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1:1 greedy nearest-neighbor matching (without replacement) on mean_beta (and optional S_marg).

    Ensures chromatin-state contrasts in H_joint and TC cannot be explained by marginal methylation differences
    (Guardrail #5).
    """
    if treated_df.empty or control_df.empty:
        return treated_df.iloc[0:0].copy(), control_df.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    t_order = rng.permutation(len(treated_df))
    tb = treated_df['mean_beta'].to_numpy(dtype=np.float64)
    cb = control_df['mean_beta'].to_numpy(dtype=np.float64)
    ts = treated_df['S_marg_grassberger'].to_numpy(dtype=np.float64) if 'S_marg_grassberger' in treated_df else None
    cs = control_df['S_marg_grassberger'].to_numpy(dtype=np.float64) if 'S_marg_grassberger' in control_df else None

    used = np.zeros(len(control_df), dtype=bool)
    t_keep: list[int] = []
    c_keep: list[int] = []
    for ti in t_order:
        db = np.abs(cb - tb[ti])
        cand = (~used) & (db <= caliper_beta)
        if caliper_smarg is not None and ts is not None and cs is not None:
            ds = np.abs(cs - ts[ti])
            cand &= (ds <= caliper_smarg)
            score = db / max(caliper_beta, 1e-9) + ds / max(caliper_smarg, 1e-9)
        else:
            score = db
        if not np.any(cand):
            continue
        idxs = np.flatnonzero(cand)
        best = idxs[int(np.argmin(score[idxs]))]
        used[best] = True
        t_keep.append(int(ti))
        c_keep.append(int(best))
    return treated_df.iloc[t_keep].reset_index(drop=True), control_df.iloc[c_keep].reset_index(drop=True)


def compare_chromatin_joint_organization(
    blocks_df: pd.DataFrame,
    *,
    state_col: str = 'state',
    polycomb_groups: dict[str, tuple[str, ...]] | None = None,
    active_state: str = '1_TssA',
    caliper_beta: float = 0.03,
    caliper_smarg: float | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Claim R1: chromatin-state levels and Polycomb minus Active-TSS contrasts (unadjusted & matched).

    Returns
    -------
    state_summary : DataFrame
        Per-chromatin-state means and SEs of mean_beta, H_joint, S_marg, and TC (Grassberger & plug-in).
    contrasts : DataFrame
        Direct contrasts (Polycomb group minus active_state), both unadjusted and matched on (mean_beta, S_marg),
        with block-bootstrap 95% CIs and Mann-Whitney U two-sided p-values.
    """
    if polycomb_groups is None:
        polycomb_groups = {
            'ReprPC': ('13_ReprPC',),
            'ReprPC_plus_Biv': ('13_ReprPC', '10_TssBiv', '11_BivFlnk', '12_EnhBiv'),
            'Polycomb_All': ('13_ReprPC', '14_ReprPCWk', '10_TssBiv', '11_BivFlnk', '12_EnhBiv'),
            'TssBiv': ('10_TssBiv',),
        }

    # 1. Per-state summary table
    s_rows = []
    for st, g in blocks_df.groupby(state_col, sort=True):
        n = len(g)
        if n < 5:
            continue
        rec = {'state': str(st), 'n_blocks': int(n)}
        for col in (
            'mean_beta', 'H_joint_grassberger', 'S_marg_grassberger', 'TC_grassberger',
            'H_joint_plugin', 'S_marg_plugin', 'TC_plugin',
            'H_joint_mm', 'S_marg_mm', 'TC_mm',
            'TC_excess_grassberger', 'TC_excess_plugin',
        ):
            if col in g.columns:
                vals = g[col].to_numpy(dtype=np.float64)
                rec[f'{col}_mean'] = float(np.nanmean(vals))
                rec[f'{col}_se'] = float(np.nanstd(vals, ddof=1) / math.sqrt(max(1, np.isfinite(vals).sum())))
        s_rows.append(rec)
    state_summary = pd.DataFrame(s_rows)

    # 2. Direct contrasts vs active_state (unadjusted + marginal-matched)
    act = blocks_df[blocks_df[state_col] == active_state].copy()
    c_rows = []
    metrics = (
        ('H_joint_grassberger', 'H_joint', 'grassberger'),
        ('S_marg_grassberger', 'S_marg', 'grassberger'),
        ('TC_grassberger', 'TC', 'grassberger'),
        ('TC_excess_grassberger', 'TC_excess', 'grassberger'),
        ('H_joint_plugin', 'H_joint', 'plugin'),
        ('S_marg_plugin', 'S_marg', 'plugin'),
        ('TC_plugin', 'TC', 'plugin'),
        ('TC_excess_plugin', 'TC_excess', 'plugin'),
        ('H_joint_mm', 'H_joint', 'miller_madow'),
        ('S_marg_mm', 'S_marg', 'miller_madow'),
        ('TC_mm', 'TC', 'miller_madow'),
        ('mean_beta', 'mean_beta', 'marginal'),
    )
    for g_idx, (gname, states) in enumerate(polycomb_groups.items()):
        trt = blocks_df[blocks_df[state_col].isin(states)].copy()
        if len(trt) < 5 or len(act) < 5:
            continue
        trt_m, act_m = match_blocks_on_marginal(
            trt, act, caliper_beta=caliper_beta, caliper_smarg=caliper_smarg, seed=seed + 101 * g_idx,
        )
        for design_name, t_df, c_df in (
            ('unadjusted', trt, act),
            ('marginal_matched', trt_m, act_m),
        ):
            if len(t_df) < 5 or len(c_df) < 5:
                continue
            for m_idx, (col, qname, est_type) in enumerate(metrics):
                if col not in t_df.columns:
                    continue
                tv = t_df[col].to_numpy(dtype=np.float64)
                cv = c_df[col].to_numpy(dtype=np.float64)
                est, se, lo, hi = _boot_diff_ci(tv, cv, n_boot=n_boot, seed=seed + 1000 * g_idx + 17 * m_idx)
                if design_name == 'marginal_matched' and len(tv) == len(cv):
                    # Paired block difference on matched pairs
                    diff = tv - cv
                    rng_p = np.random.default_rng(seed + 5000 + 100 * g_idx + m_idx)
                    ib = rng_p.integers(0, len(diff), size=(n_boot, len(diff)))
                    bmeans = diff[ib].mean(axis=1)
                    est = float(np.mean(diff))
                    se = float(np.std(bmeans, ddof=1))
                    lo, hi = float(np.quantile(bmeans, 0.025)), float(np.quantile(bmeans, 0.975))
                    pval = float(stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided').pvalue) if np.any(diff != 0) else 1.0
                else:
                    pval = float(stats.mannwhitneyu(tv, cv, alternative='two-sided').pvalue)
                c_rows.append({
                    'contrast': f'{gname}_minus_{active_state}',
                    'polycomb_group': gname,
                    'active_state': active_state,
                    'design': design_name,
                    'quantity': qname,
                    'estimator': est_type,
                    'n_polycomb': int(len(t_df)),
                    'n_active': int(len(c_df)),
                    'mean_polycomb': float(np.mean(tv)),
                    'mean_active': float(np.mean(cv)),
                    'diff': est,
                    'boot_se': se,
                    'ci_low': lo,
                    'ci_high': hi,
                    'p_value': pval,
                })
    return state_summary, pd.DataFrame(c_rows)


def compare_genotype_joint_organization(
    blocks_wt: pd.DataFrame,
    blocks_mut: pd.DataFrame,
    *,
    id_col: str = 'block_id',
    state_col: str = 'state',
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired within-block Mutant minus WT comparison of H_joint, S_marg, TC, and mean_beta by chromatin state."""
    if blocks_wt.empty or blocks_mut.empty:
        return pd.DataFrame()
    merged = blocks_wt.merge(blocks_mut, on=[id_col, state_col], suffixes=('_wt', '_mut'))
    if merged.empty:
        return pd.DataFrame()

    rows = []
    groups = [('All', merged)] + [(str(st), g) for st, g in merged.groupby(state_col, sort=True) if len(g) >= 10]
    for g_idx, (st_name, g) in enumerate(groups):
        for m_idx, col in enumerate(('mean_beta', 'H_joint_grassberger', 'S_marg_grassberger', 'TC_grassberger')):
            w = g[f'{col}_wt'].to_numpy(dtype=np.float64)
            m = g[f'{col}_mut'].to_numpy(dtype=np.float64)
            diff = m - w
            ok = np.isfinite(diff)
            diff, w, m = diff[ok], w[ok], m[ok]
            if len(diff) < 5:
                continue
            rng = np.random.default_rng(seed + 100 * g_idx + m_idx)
            ib = rng.integers(0, len(diff), size=(n_boot, len(diff)))
            bm = diff[ib].mean(axis=1)
            pval = float(stats.wilcoxon(diff, alternative='two-sided').pvalue) if np.any(diff != 0) else 1.0
            rows.append({
                'state': st_name,
                'quantity': col,
                'n_shared_blocks': int(len(diff)),
                'mean_wt': float(np.mean(w)),
                'mean_mut': float(np.mean(m)),
                'diff_mut_minus_wt': float(np.mean(diff)),
                'boot_se': float(np.std(bm, ddof=1)),
                'ci_low': float(np.quantile(bm, 0.025)),
                'ci_high': float(np.quantile(bm, 0.975)),
                'p_value': pval,
            })
    return pd.DataFrame(rows)


def select_r2_exemplar_pair(
    blocks_df: pd.DataFrame,
    *,
    state_col: str = 'state',
    active_state: str = '1_TssA',
    polycomb_states: tuple[str, ...] = ('13_ReprPC', '10_TssBiv', '14_ReprPCWk'),
    beta_window: tuple[float, float] = (0.35, 0.65),
    max_beta_gap: float = 0.03,
) -> dict | None:
    """Find an R2 illustrative pair: an active-TSS block (high TC) and Polycomb block (low TC) at matched mean_beta."""
    lo, hi = beta_window
    sub = blocks_df[(blocks_df['mean_beta'] >= lo) & (blocks_df['mean_beta'] <= hi)]
    act = sub[sub[state_col] == active_state].sort_values('TC_plugin', ascending=False).head(50)
    pcg = sub[sub[state_col].isin(polycomb_states)].sort_values('TC_plugin', ascending=True).head(50)
    if act.empty or pcg.empty:
        return None
    best_gap = -np.inf
    best_pair = None
    for a in act.itertuples(index=False):
        for p in pcg.itertuples(index=False):
            if abs(float(a.mean_beta) - float(p.mean_beta)) <= max_beta_gap:
                tc_gap = float(a.TC_plugin) - float(p.TC_plugin)
                if tc_gap > best_gap:
                    best_gap = tc_gap
                    best_pair = (a._asdict(), p._asdict())
    if best_pair is None:
        return None
    return {'active_block': best_pair[0], 'polycomb_block': best_pair[1], 'tc_gap_plugin': float(best_gap)}
