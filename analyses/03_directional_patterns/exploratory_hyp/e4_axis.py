"""E4. How much of the systematic drift B and the dispersion N of a sorted population
lies along the axis separating it from another sorted population of the same cohort?

For target P and partner Q (same study, same CpG set, same batches):
    q  = mean of P's reference donors, half A
    w  = mean(Q, all Q donors) - mean(P's reference donors, half B)      (anchor disjoint from q)
    u  = w / |w|
Then, on P's old band (disjoint from both halves):
    frac_B = <delta,u>^2 / |delta|^2        systematic drift along the axis
    frac_N = (var_u / d) / N_old            dispersion along the axis

Both numerator and denominator are corrected for donor sampling noise (THEORY.md 4.14).
A random unit direction gives the 1/d floor; a cross-lineage partner is the specificity
control.

Usage: e4_axis.py <out.csv>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import core

PAIRS = [
    # (target, partner, label)
    ('gse131989_leukocyte_replication__CD4Nv',  'gse131989_leukocyte_replication__CD4Mem', 'naive->memory'),
    ('gse131989_leukocyte_replication__CD4Mem', 'gse131989_leukocyte_replication__CD4Nv',  'memory->naive'),
    ('gse131989_leukocyte_replication__CD4Nv',  'gse131989_leukocyte_replication__CD19',   'CD4Nv->B (control)'),
    ('gse131989_leukocyte_replication__CD4Nv',  'gse131989_cd14__CD14',                    'CD4Nv->mono (control)'),
    ('gse131989_leukocyte_replication__CD4Mem', 'gse131989_leukocyte_replication__CD19',   'CD4Mem->B (control)'),
    ('gse131989_leukocyte_replication__CD19',   'gse131989_leukocyte_replication__CD4Mem', 'B->CD4Mem (control)'),
    ('gse252045_cd8_replication__CD8_Naive',    'gse252045_cd8_replication__CD8_CM',       'CD8 naive->CM'),
    ('gse252045_cd8_replication__CD8_CM',       'gse252045_cd8_replication__CD8_Naive',    'CD8 CM->naive'),
    ('gse87640_leukocyte_replication__CD4',     'gse87640_leukocyte_replication__CD8',     'CD4->CD8 (control)'),
    ('gse87640_leukocyte_replication__CD4',     'gse87640_leukocyte_replication__CD14',    'CD4->mono (control)'),
    ('gse279509_cortex_replication__NeuNPos',   'gse279509_cortex_replication__Sox10Pos',  'neuron->glia (control)'),
    ('gse279509_cortex_replication__Sox10Pos',  'gse279509_cortex_replication__NeuNPos',   'glia->neuron (control)'),
    ('gse41826_cortex_replication__Neuron',     'gse41826_cortex_replication__Glia',       'neuron->glia 41826'),
    ('gse59065_cd4_exploratory__CD4',           'gse59065_cd8_replication__CD8',           'CD4->CD8 59065'),
]


def align(cpgP, cpgQ):
    s = pd.Index(cpgP)
    t = pd.Index(cpgQ)
    common = s.intersection(t)
    return s.get_indexer(common), t.get_indexer(common)


def run(tgt, par, label, rows):
    bP, aP, cP, _ = core.load(tgt)
    bQ, aQ, cQ, _ = core.load(par)
    iP, iQ = align(cP, cQ)
    if len(iP) < 50000:
        print(f'{label}: only {len(iP)} shared CpGs, skipped'); return

    ref, yev, old = core.bands_tertile(aP)
    if len(ref) < 8 or len(old) < 8:
        print(f'{label}: too few donors'); return
    rng = np.random.default_rng(42)
    rp = rng.permutation(len(ref))
    ref_q, ref_w = ref[np.sort(rp[:len(ref) // 2])], ref[np.sort(rp[len(ref) // 2:])]

    P = np.asarray(bP[:, iP], dtype=np.float64)
    Q = np.asarray(bQ[:, iQ], dtype=np.float64)
    d = P.shape[1]

    q = P[ref_q].mean(0)
    Yo = P[old]
    n_o, n_q = len(old), len(ref_q)
    delta = Yo.mean(0) - q
    Yo_c = Yo - Yo.mean(0)
    pr = P[ref_q]
    pr_c = pr - pr.mean(0)
    N_old = float(np.mean(Yo.var(0, ddof=1)))
    N_ref = float(np.mean(pr.var(0, ddof=1)))

    # |delta|^2 corrected for donor sampling noise  (THEORY.md 4.14)
    B_corr = float(np.mean(delta ** 2)) - N_old / n_o - N_ref / n_q

    # Two INDEPENDENT estimates of the axis: disjoint halves of Q's donors against
    # disjoint halves of P's reference anchor. Cross-moments are then unbiased, the
    # same correction as in E1 (a single noisy axis tilts toward high-variance
    # directions and inflates both numerators).
    qp = rng.permutation(len(Q))
    Q1, Q2 = Q[np.sort(qp[:len(Q) // 2])], Q[np.sort(qp[len(Q) // 2:])]
    ap = rng.permutation(len(ref_w))
    A1 = P[ref_w[np.sort(ap[:len(ref_w) // 2])]].mean(0)
    A2 = P[ref_w[np.sort(ap[len(ref_w) // 2:])]].mean(0)
    w1, w2 = Q1.mean(0) - A1, Q2.mean(0) - A2
    den_w = float(w1 @ w2)

    # drift along the axis:  <delta,w1><delta,w2> / (w1.w2), noise-corrected
    pw1_o, pw2_o = Yo_c @ w1, Yo_c @ w2
    pw1_r, pw2_r = pr_c @ w1, pr_c @ w2
    cov_o = float(np.cov(pw1_o, pw2_o, ddof=1)[0, 1])
    cov_r = float(np.cov(pw1_r, pw2_r, ddof=1)[0, 1])
    dp_num = float((delta @ w1) * (delta @ w2)) - cov_o / n_o - cov_r / n_q
    frac_B = (dp_num / den_w) / (B_corr * d) if (B_corr > 0 and den_w > 0) else np.nan
    # dispersion along the axis, as a share of mean per-CpG variance
    frac_N = ((cov_o / den_w) / d) / N_old if den_w > 0 else np.nan
    enrich_N = (cov_o / den_w) / N_old if den_w > 0 else np.nan

    # random-direction floor
    ur = rng.normal(size=d); ur /= np.linalg.norm(ur)
    dpr = float(delta @ ur)
    vr = float((Yo_c @ ur).var(ddof=1))
    vrr = float((pr_c @ ur).var(ddof=1))
    fB_rand = (dpr ** 2 - vr / n_o - vrr / n_q) / (B_corr * d) if B_corr > 0 else np.nan
    fN_rand = (vr / d) / N_old

    rows.append(dict(target=tgt, partner=par, label=label, n_old=n_o, n_ref=n_q,
                     n_partner=len(Q), d=d,
                     axis_norm2_per_cpg=float(den_w) / d,
                     B_corr=B_corr, N_old=N_old,
                     frac_B=frac_B, frac_B_rand=fB_rand,
                     frac_N=frac_N, frac_N_rand=fN_rand, enrich_N=enrich_N,
                     sign_proj=np.sign(float(delta @ w1))))
    print(f"{label:26s} n_old={n_o:4d}  frac_B={frac_B*100:7.2f}% (rand {fB_rand*100:6.3f}%)  "
          f"frac_N={frac_N*100:7.3f}% (rand {fN_rand*100:7.5f}%)  "
          f"sign={np.sign(float(delta @ w1)):+.0f}")


if __name__ == '__main__':
    out = Path(sys.argv[1])
    rows = []
    for tgt, par, label in PAIRS:
        if not (core.MAT / f'{tgt}.npz').exists() or not (core.MAT / f'{par}.npz').exists():
            print(f'{label}: matrices missing, skipped'); continue
        try:
            run(tgt, par, label, rows)
        except Exception as e:
            print(f'{label}: FAILED {type(e).__name__}: {e}')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'\nwrote {out}')
