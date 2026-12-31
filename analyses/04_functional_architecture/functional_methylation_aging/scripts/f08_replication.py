"""Stage f08: external replication of the CD4 category contrasts in GSE59065 (Tserel et al. 2015; 450K, purified CD4+).

Design (prespecified in analysis_plan.md section 8; not pooled with MESA):
  99 CD4+ arrays, younger group 22-34 y and older group 73-84 y, authors' processed betas (GEO MatrixProcessed).
  Probes: MESA universe intersected with GSE59065 probes detected (P <= 0.01) in >= 99% of arrays, no missing values.
  Held-out reference subset: 50% of the younger donors (stratified by sex) -> matching features (mean, log SD);
  outcome donors: the rest. Categories: the locked CD4 lists (Roadmap E043 / ENCODE CD4 annotations) restricted to the
  replication universe; controls re-matched with the primary specification on GSE59065 features.
  Model: beta ~ 1 + (age - 50)/10 + female on outcome donors (two age clusters; slope = per-decade difference).
  Contrasts: S2 (pivot interval), signed slope, L_N slope (dB/decade; residual power relative to younger outcome donors),
  donor bootstrap B = 2000.
Outputs: results/replication_gse59065/{contrasts.csv, categories.csv, comparison_with_mesa.csv, info.json}
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402
import f06_tests as T  # noqa: E402

from itoa.statistics import category_aging as ca  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402
from itoa.statistics import panel_contrast as pc  # noqa: E402

OUT = F.RES / "replication_gse59065"
SEED = 20261212


def metadata() -> pd.DataFrame:
    d = {}
    with gzip.open(F.GSE59065 / "metadata/GSE59065_series_matrix.txt.gz", "rt") as f:
        for line in f:
            if line.startswith("!Sample_"):
                p = line.rstrip("\n").split("\t")
                d.setdefault(p[0], []).append([x.strip('"') for x in p[1:]])
    t = pd.DataFrame(dict(title=d["!Sample_title"][0], gsm=d["!Sample_geo_accession"][0]))
    for ch in d["!Sample_characteristics_ch1"]:
        t[ch[0].split(":")[0]] = [x.split(": ", 1)[1] for x in ch]
    t = t[t["cell/tissue type"] == "CD4"].copy()
    t["age"] = t["age (yr)"].astype(float); t["female"] = (t.gender == "female").astype(float)
    return t.reset_index(drop=True)


def main() -> int:
    F.verify_lock()
    OUT.mkdir(parents=True, exist_ok=True)
    md = metadata()
    beta = np.load(F.GSE59065 / "derived/cd4_v1/beta.npy", mmap_mode="r")
    detp = np.load(F.GSE59065 / "derived/cd4_v1/detp.npy", mmap_mode="r")
    pids = np.load(F.GSE59065 / "derived/cd4_v1/probe_ids.npy").astype(str)
    samples = np.load(F.GSE59065 / "derived/cd4_v1/samples.npy").astype(str)
    md = md.set_index("title").loc[samples].reset_index()
    feats = pd.read_csv(F.REF / "cpg_features.csv.gz", usecols=["probe_id", "probe_class", "cgi_class", "log2_density",
                                                                "block_1mb"])
    ok = (np.asarray(detp) > 0.01).mean(axis=1) <= 0.01
    ok &= np.isfinite(np.asarray(beta)).all(axis=1)
    rowpos = {p: i for i, p in enumerate(pids)}
    feats = feats[feats.probe_id.map(lambda p: p in rowpos and ok[rowpos[p]])].reset_index(drop=True)
    S = feats.probe_id.to_numpy(); p = len(S)
    Y = np.asarray(beta)[[rowpos[s] for s in S]].T.astype(np.float64)              # donors x CpGs
    young = (md.age < 40).to_numpy()
    ref = np.zeros(len(md), dtype=bool)
    ref[np.flatnonzero(young)] = ca.stratified_subset(md.female.to_numpy()[young], F.REFERENCE_FRACTION, SEED)
    out = ~ref
    Yr, Yo = Y[ref], Y[out]; D = md[out].reset_index(drop=True)
    print(f"universe {p}, reference {ref.sum()}, outcome {out.sum()} ({(D.age < 40).sum()} younger, {(D.age >= 40).sum()} older)")
    fe = pd.DataFrame(dict(young_mean=Yr.mean(axis=0), young_log_sd=np.log(np.maximum(Yr.std(axis=0, ddof=1), 1e-6)),
                           log2_density=feats.log2_density.to_numpy()))
    # ---- categories (CD4, locked lists) and matching (primary specification)
    cats = json.loads((F.REF / "categories.json").read_text())
    defs = pd.read_csv(F.REF / "category_definitions.csv").set_index("category")
    prim = [k for k in defs.index if defs.loc[k, "tier"] == "primary"]
    import f03_panels as P3
    u = pd.read_csv(F.REF / "cpg_features.csv.gz", low_memory=False).set_index("probe_id").loc[S].reset_index()
    for col in [c for c in u.columns if c.startswith(("peak_", "clk_", "id_", "li_top5", "nonidentity_pool"))]:
        u[col] = u[col].astype(bool)
    pos = {s: i for i, s in enumerate(S)}
    strata = (u.probe_class + "|" + u.cgi_class).to_numpy()
    _, fnames, cal = F.MATCH_SPECS["primary"]
    Xf = fe[fnames].to_numpy(float)
    rng = np.random.default_rng(F.SUBSAMPLE_SEED)
    cols, names, mrows = [], [], []
    from scipy import sparse

    def add(name, idx, w=None):
        v = np.zeros(p); np.add.at(v, np.asarray(idx, dtype=np.int64), 1.0 if w is None else w)
        cols.append(sparse.csr_matrix(v / v.sum()).T); names.append(name)
    for cat in prim:
        member = np.zeros(p, dtype=bool); member[[pos[s] for s in cats[cat]["CD4"] if s in pos]] = True
        if member.sum() == 0:
            continue
        excl = P3.family_exclusion(u, "CD4", defs.loc[cat, "family"], member)
        pool = np.flatnonzero(~excl); treated = np.flatnonzero(member)
        add(f"cat::{cat}", treated)
        if len(treated) > F.LARGE_CATEGORY_SUBSAMPLE:
            treated = np.sort(rng.choice(treated, F.LARGE_CATEGORY_SUBSAMPLE, replace=False))
        k = ca.matching_k(int(member.sum()), F.K_RULE)
        m = pc.knn_match(Xf[treated], Xf[pool], strata[treated], strata[pool], k, cal,
                         np.random.default_rng(P3.seed_of("GSE59065", cat)))
        got = m >= 0; ti, ri = np.nonzero(got)
        if not got.any():
            continue
        add(f"mt::{cat}::primary", treated[got.any(axis=1)])
        add(f"ctl::{cat}::primary", pool[m[ti, ri]], 1.0 / got.sum(axis=1)[ti])
        mrows.append(dict(category=cat, n_category=int(member.sum()), n_treated=len(treated), k=k,
                          frac_unmatched=float(1 - got.any(axis=1).mean())))
    add("cat::ALL", np.arange(p))
    W = sparse.hstack(cols).tocsr()
    # ---- models
    n = len(D); x = (D.age.to_numpy() - F.REF_AGE) / F.DECADE
    X = np.column_stack([np.ones(n), x, D.female.to_numpy()])
    b, se = pc.hc3_columns(X, Yo, 1)
    R2 = ii.loo_residuals(X, Yo) ** 2
    N = np.asarray((W.T @ R2.T).T)
    yo = (D.age < 40).to_numpy()
    LN = 10 * np.log10(N / N[yo].mean(axis=0, keepdims=True))
    counts = pc.bootstrap_counts(n, F.N_BOOT, SEED + 1)
    Ginv = pc.replicate_inverse(X, counts)
    B = F.N_BOOT; K = len(names)
    sb = np.zeros((B, K)); sb2 = np.zeros((B, K))
    for s in range(0, p, F.CHUNK):
        J = slice(s, min(s + F.CHUNK, p))
        bs = pc.replicate_coefficients(X, Yo[:, J], counts, Ginv)[:, 1, :]
        Wj = W[J]
        sb += np.asarray((Wj.T @ bs.T).T); sb2 += np.asarray((Wj.T @ (bs ** 2).T).T)
    ln_b = pc.replicate_coefficients(X, LN, counts, Ginv)[:, 1, :]
    ln_pt = np.linalg.lstsq(X, LN, rcond=None)[0][1]
    wcols = {nm: W[:, i].toarray().ravel() for i, nm in enumerate(names)}
    pt = {nm: dict(mean=w @ b, msq=w @ b ** 2, mv=w @ se ** 2, S2=w @ (b ** 2 - se ** 2)) for nm, w in wcols.items()}
    ix = {nm: i for i, nm in enumerate(names)}
    rows, crow = [], []
    for nm in names:
        if nm.startswith("cat::"):
            i = ix[nm]; r = pt[nm]
            crow.append(dict(category=nm[5:], n_cpg=int((wcols[nm] > 0).sum()),
                             **{f"signed_{k}": v for k, v in T.pct(r["mean"], sb[:, i]).items()},
                             **{f"S2_{k}": v for k, v in T.pivot(r["S2"], sb2[:, i] - 2 * r["mv"] - r["S2"]).items()},
                             **{f"L_N_{k}": v for k, v in T.pct(ln_pt[i], ln_b[:, i]).items()}))
        if not nm.startswith("mt::"):
            continue
        cat = nm.split("::")[1]; cn = f"ctl::{cat}::primary"
        i, j = ix[nm], ix[cn]; a, c = pt[nm], pt[cn]
        for met, d in (("S2", T.pivot(a["S2"] - c["S2"], (sb2[:, i] - 2 * a["mv"] - a["S2"]) - (sb2[:, j] - 2 * c["mv"] - c["S2"]))),
                       ("signed_slope", T.pct(a["mean"] - c["mean"], sb[:, i] - sb[:, j])),
                       ("L_N_dB", T.pct(ln_pt[i] - ln_pt[j], ln_b[:, i] - ln_b[:, j]))):
            rows.append(dict(category=cat, metric=met, category_value={"S2": a["S2"], "signed_slope": a["mean"]}.get(met, ln_pt[i]),
                             control_value={"S2": c["S2"], "signed_slope": c["mean"]}.get(met, ln_pt[j]), **d))
    con = pd.DataFrame(rows); con.to_csv(OUT / "contrasts.csv", index=False)
    pd.DataFrame(crow).to_csv(OUT / "categories.csv", index=False)
    pd.DataFrame(mrows).to_csv(OUT / "matching_summary.csv", index=False)
    # ---- comparison with MESA CD4 (paired primary)
    mesa = F.RES / "paired_normalized_primary/contrasts.csv"
    if mesa.exists():
        m = pd.read_csv(mesa)
        m = m[(m.cell_type == "CD4") & (m.spec == "primary") & m.metric.isin(["S2", "signed_slope", "L_N_dB"])]
        cmp = con.merge(m[["category", "metric", "estimate", "ci_lo", "ci_hi", "p"]], on=["category", "metric"],
                        suffixes=("_gse59065", "_mesa"))
        cmp["same_sign"] = np.sign(cmp.estimate_gse59065) == np.sign(cmp.estimate_mesa)
        cmp["both_resolved_same_sign"] = cmp.same_sign & ((cmp.ci_lo_gse59065 > 0) | (cmp.ci_hi_gse59065 < 0)) & \
            ((cmp.ci_lo_mesa > 0) | (cmp.ci_hi_mesa < 0))
        cmp.to_csv(OUT / "comparison_with_mesa.csv", index=False)
    info = dict(n_arrays=int(len(md)), n_reference=int(ref.sum()), n_outcome=int(n), n_outcome_younger=int(yo.sum()),
                n_outcome_older=int((~yo).sum()), age_ranges={"younger": [float(md.age[young].min()), float(md.age[young].max())],
                                                               "older": [float(md.age[~young].min()), float(md.age[~young].max())]},
                n_cpg=int(p), n_boot=B, n_slides=int(md.slide_id.nunique()))
    (OUT / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2)); print(con.to_string())
    F.log_run("f08_replication", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
