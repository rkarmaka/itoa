"""Fixed-depth youthful-reference mutual information I_m = I(Q_bin; K_m) for mouse OSK RRBS.

See DESIGN.md (written before any MI value was computed). Reads the cached count matrix only.
Pure helper functions (qbins, mi_bits, H_bits, lchoose, mi_qk, mi_single, welch, paired, contrasts)
are importable without triggering CLI execution or requiring private data.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import t

R = ["YR1-C", "YR2-C"]
Y = ["Y1-C", "Y2-C", "Y3-C"]
A = ["O1-C", "O2-C", "O3-C", "O4-C"]
T = ["O1-D", "O2-D", "O3-D", "O4-D"]
YT = ["Y1-D", "Y2-D", "Y3-D"]
OLD_PAIRS = list(zip(A, T))
YOUNG_PAIRS = list(zip(Y, YT))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    r = t.ppf(0.975, df) * se
    return float(d), float(d - r), float(d + r)


def paired(c, tr):
    dd = np.asarray(tr, float) - np.asarray(c, float)
    n = len(dd)
    r = t.ppf(0.975, n - 1) * dd.std(ddof=1) / np.sqrt(n)
    return float(dd.mean()), float(dd.mean() - r), float(dd.mean() + r), int((dd < 0).sum()), int((dd > 0).sum())


def contrasts(v):
    age = welch([v[s] for s in Y], [v[s] for s in A])
    osk = paired([v[c] for c, _ in OLD_PAIRS], [v[x] for _, x in OLD_PAIRS])
    yng = paired([v[c] for c, _ in YOUNG_PAIRS], [v[x] for _, x in YOUNG_PAIRS])
    return {"age_A_minus_Y": age, "osk_old_T_minus_A": osk, "osk_young_YT_minus_Y": yng}


def qbins(qv):
    qv = np.asarray(qv, dtype=np.float64)
    b = np.empty(len(qv), dtype=np.int64)
    b[qv == 0] = 0
    b[qv == 1] = 21
    m = (qv > 0) & (qv < 1)
    b[m] = np.clip(np.ceil(qv[m] * 20).astype(np.int64), 1, 20)
    return b


def mi_bits(J):
    J = np.asarray(J, dtype=np.float64)
    J = J / J.sum()
    pa = J.sum(1, keepdims=True)
    pb = J.sum(0, keepdims=True)
    m = J > 0
    return float(np.sum(J[m] * np.log2(J[m] / (pa @ pb)[m])))


def H_bits(p):
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def lchoose(n, k):
    n = np.asarray(n, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def mi_qk(k, n, bins, m, nb=22):
    """I(Q; K_m): exact expected joint of reference bin and m reads drawn without replacement.

    Always casts ``k`` and ``n`` to float64 and allocates ``w`` as float64 to prevent silent
    integer-dtype truncation when integer count/coverage arrays are supplied directly.
    """
    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    b_arr = np.asarray(bins, dtype=np.int64)
    if k_arr.shape != n_arr.shape or k_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: k={k_arr.shape}, n={n_arr.shape}, bins={b_arr.shape}")
    if m < 1:
        raise ValueError(f"Sampling depth m must be >= 1; got {m}")
    if np.any(n_arr < m):
        raise ValueError(f"All coverage values must satisfy n >= m ({m}); min coverage = {float(n_arr.min())}")
    if np.any((k_arr < 0) | (k_arr > n_arr)):
        raise ValueError("Methylated counts k must satisfy 0 <= k <= n")

    J = np.zeros((nb, m + 1), dtype=np.float64)
    den = lchoose(n_arr, m)
    for x in range(m + 1):
        ok = (k_arr >= x) & (n_arr - k_arr >= m - x)
        w = np.zeros(len(n_arr), dtype=np.float64)
        w[ok] = np.exp(lchoose(k_arr[ok], x) + lchoose(n_arr[ok] - k_arr[ok], m - x) - den[ok])
        J[:, x] = np.bincount(b_arr, weights=w, minlength=nb)
    assert abs(J.sum() - len(n_arr)) < 1e-6 * len(n_arr)
    return mi_bits(J / len(n_arr)), J


def mi_single(qv, p):
    qv = np.asarray(qv, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    j11 = np.mean(qv * p)
    j10 = np.mean(qv * (1.0 - p))
    j01 = np.mean((1.0 - qv) * p)
    j00 = np.mean((1.0 - qv) * (1.0 - p))
    return mi_bits(np.array([[j00, j01], [j10, j11]], dtype=np.float64))


def bin_contrib(J):
    J = np.asarray(J, dtype=np.float64)
    J = J / J.sum()
    pa = J.sum(1, keepdims=True)
    pb = J.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(J > 0, J * np.log2(J / (pa @ pb)), 0.0)
    return c.sum(1)


def load_private_counts(osk_dir: Path):
    npz = (
        osk_dir / "derived" / "rrbs_counts_min10_current.npz"
        if (osk_dir / "derived" / "rrbs_counts_min10_current.npz").exists()
        else osk_dir / "rrbs_counts_min10_current.npz"
    )
    repo_meta = Path(__file__).resolve().parents[3] / "data" / "processed" / "osk_metadata" / "rrbs_counts_min10_current.json"
    meta_path = (
        osk_dir / "derived" / "rrbs_counts_min10_current.json"
        if (osk_dir / "derived" / "rrbs_counts_min10_current.json").exists()
        else repo_meta
    )
    samples = json.loads(Path(meta_path).read_text())["fingerprint"]["samples"]
    ix = {s: i for i, s in enumerate(samples)}
    z = np.load(npz)
    K = z["methylated"].astype(np.float64)
    N = z["coverage"].astype(np.float64)
    return K, N, samples, ix


def main() -> int:
    ap = argparse.ArgumentParser(description="Fixed-depth youthful-reference MI (private OSK RRBS; requires explicit authorization).")
    ap.add_argument("--allow-private-osk", action="store_true", help="Explicit authorization for private collaborator OSK RRBS data.")
    ap.add_argument("--private-osk-dir", type=Path, default=None, help="Directory holding derived/rrbs_counts_min10_current.npz.")
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("ITOA_OUTPUT_DIR", "validation_outputs/osk_mi")))
    args = ap.parse_args()
    if not args.allow_private_osk and os.environ.get("ITOA_ALLOW_PRIVATE_OSK") != "1":
        raise SystemExit("BLOCKED: Private collaborator OSK data required. Pass --allow-private-osk and --private-osk-dir <PATH>.")
    osk_dir = args.private_osk_dir or (Path(os.environ["ITOA_PRIVATE_OSK_DIR"]) if os.environ.get("ITOA_PRIVATE_OSK_DIR") else None)
    if osk_dir is None:
        raise SystemExit("BLOCKED: Set --private-osk-dir <PATH> or ITOA_PRIVATE_OSK_DIR.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"

    K, N, _samples, ix = load_private_counts(osk_dir)
    assert K.shape == (19, 1_861_550)
    C = K.shape[1]

    # Gate: reproduce genome-wide L_Dc
    pr = K[[ix[s] for s in R]] / N[[ix[s] for s in R]]
    q = pr.mean(axis=0)
    rv = lambda k, n: (k / n) * (1 - k / n) / (n - 1)
    vref = (rv(K[[ix[s] for s in R]], N[[ix[s] for s in R]]).sum(axis=0) / 4.0).mean()
    Dc = {}
    for s in Y + A + T + YT:
        p = K[ix[s]] / N[ix[s]]
        Dc[s] = np.mean((p - q) ** 2) - np.mean(rv(K[ix[s]], N[ix[s]])) - vref
    y0 = np.mean([Dc[s] for s in Y])
    LdB = {s: 10 * np.log10(Dc[s] / y0) for s in Dc}
    g = contrasts(LdB)
    gate_age = tuple(round(x, 2) for x in g["age_A_minus_Y"])
    gate_osk = tuple(round(x, 2) for x in g["osk_old_T_minus_A"][:3])
    print("gate age", gate_age, "osk", gate_osk)
    assert gate_age == (4.72, 2.42, 7.02) and gate_osk == (-1.10, -2.01, -0.18), "GATE FAILED"

    bins = qbins(q)
    HQ = H_bits(np.bincount(bins, minlength=22).astype(float))
    deep = (N >= 20).all(axis=0)
    bins20 = qbins(q[deep])
    HQ20 = H_bits(np.bincount(bins20, minlength=22).astype(float))
    HX = H_bits(np.array([1 - q.mean(), q.mean()]))
    print(f"H(Q)={HQ:.4f} bits; H(Q | depth20 set)={HQ20:.4f}; n depth20 CpGs={int(deep.sum())}; H(X)={HX:.4f}")

    res = {"I10": {}, "I1_single": {}, "I20": {}, "mean_p": {}}
    tables = {}
    for s in Y + A + T + YT:
        i = ix[s]
        res["I10"][s], tables[s] = mi_qk(K[i], N[i], bins, 10)
        res["I1_single"][s] = mi_single(q, K[i] / N[i])
        res["I20"][s], _ = mi_qk(K[i, deep], N[i, deep], bins20, 20)
        res["mean_p"][s] = float(np.mean(K[i] / N[i]))
        print(s, {k: round(v[s], 5) for k, v in res.items()})

    out = {
        "gate": {"age": gate_age, "osk_old": gate_osk},
        "H_Q": HQ,
        "H_Q_depth20": HQ20,
        "H_X": HX,
        "n_cpg": C,
        "n_cpg_depth20": int(deep.sum()),
        "per_sample": res,
        "contrasts": {},
        "group_means": {},
    }
    for metric in ["I10", "I1_single", "I20"]:
        v = res[metric]
        out["contrasts"][metric] = {k: [float(x) for x in c] for k, c in contrasts(v).items()}
        gm = {gname: float(np.mean([v[s] for s in grp])) for gname, grp in [("Y", Y), ("A", A), ("T", T), ("YT", YT)]}
        out["group_means"][metric] = gm
        loss = gm["A"] - gm["Y"]
        out["group_means"][metric]["recovery_share_descriptive"] = float((gm["T"] - gm["A"]) / (gm["Y"] - gm["A"])) if loss != 0 else None

    contrib = {s: bin_contrib(tables[s]) for s in tables}
    grp_fn = lambda G: np.mean([contrib[s] for s in G], axis=0)
    out["per_bin_contribution_bits"] = {
        "Y": grp_fn(Y).tolist(),
        "A": grp_fn(A).tolist(),
        "T": grp_fn(T).tolist(),
        "YT": grp_fn(YT).tolist(),
        "bin_share_of_cpgs": (np.bincount(bins, minlength=22) / C).tolist(),
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["contrasts"], indent=1))
    print(json.dumps(out["group_means"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
