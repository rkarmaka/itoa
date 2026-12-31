"""Identity-fidelity study, stage 03: transfer check of the locked atlas panel in Roy GSE184269 (EPIC).

Age is not read. Inputs: the locked identity panel, atlas lineage markers (02_panel), and the 86
primary Roy phase-1 profiles (naive B, naive CD4 T, monocyte, NK; 23 donors; GT016 excluded by
the prespecified sex rule) from the reprocessing cache of the decoding analysis.

Checks
  1. Direction: at each identity site, sign of the Roy contrast (monocyte minus the mean of naive B,
     naive CD4 T and NK, each averaged over donors) vs the sign of the atlas contrast against the
     same three lineages, and against all five atlas comparators.
  2. Fingerprint: each Roy profile is assigned to the atlas lineage whose mean profile has the
     highest Pearson correlation over the union of all atlas lineage marker sites.
  3. Descriptive cross-platform agreement at identity sites: Roy monocyte vs atlas monocyte and vs
     the MESA 45-49 reference mean.
Writes results/identity_fidelity/03_transfer/{direction_by_site.csv, direction_summary.csv,
fingerprint_profiles.csv, fingerprint_confusion.csv, platform_agreement.csv, transfer_manifest.json, summary.md}.
Usage: .venv/bin/python -I analyses/identity_fidelity/03_transfer.py [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROY_TYPES = list(C.ROY_LINEAGE)            # Monocyte, Naive_B, Naive_CD4_T, NK
SHARED_COMP = ["B", "CD4_T", "NK"]


def roy_matrix(probes: pd.Index):
    ids = np.load(C.ROY_CACHE / "probe_ids.npy").astype(str); cand = np.load(C.ROY_CACHE / "cand.npy").astype(str)
    beta = np.load(C.ROY_CACHE / "beta.npy", mmap_mode="r"); valid = np.load(C.ROY_CACHE / "valid.npy", mmap_mode="r")
    use = pd.read_csv(C.AUDIT / "roy_reuse.csv")
    col = {g: i for i, g in enumerate(cand)}; cols = np.array([col[g] for g in use.gsm])
    row = pd.Series(np.arange(len(ids)), index=ids)
    present = probes.isin(row.index)
    rr = row.reindex(probes[present]).to_numpy()
    b = np.asarray(beta[rr][:, cols], dtype=np.float64); v = np.asarray(valid[rr][:, cols])
    b[~v] = np.nan
    return pd.DataFrame(b, index=probes[present], columns=use.gsm), use


def lineage_means(x: pd.DataFrame, use: pd.DataFrame) -> pd.DataFrame:
    """Equal-donor-weight mean per Roy type (one profile per donor and type)."""
    if use.duplicated(["donor", "true_cell_type"]).any():
        raise ValueError("More than one profile per donor and cell type")
    return pd.DataFrame({t: x[use.gsm[use.true_cell_type == t]].mean(axis=1) for t in ROY_TYPES})


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    out = C.prepare(C.TRANSFER, a.overwrite)
    ident = pd.read_csv(C.PANEL / "identity_panel.csv", index_col=0)
    markers = pd.read_csv(C.PANEL / "lineage_markers.csv", index_col=0)
    uni = pd.read_parquet(C.LOYFER_DERIVED / "site_universe.parquet")
    x, use = roy_matrix(ident.index.append(markers.index).unique())
    mu = lineage_means(x, use)

    # 1. direction transfer at identity sites
    d = ident.loc[ident.index.intersection(mu.index)].copy()
    m = mu.loc[d.index]
    d["roy_contrast"] = m.Monocyte - m[["Naive_B", "Naive_CD4_T", "NK"]].mean(axis=1)
    d["atlas_contrast_shared"] = d[f"atlas_{C.TARGET}"] - d[[f"atlas_{c}" for c in SHARED_COMP]].mean(axis=1)
    for t in ["Naive_B", "Naive_CD4_T", "NK"]:
        d[f"roy_vs_{t}"] = m.Monocyte - m[t]
    d["agree_shared"] = np.sign(d.roy_contrast) == np.sign(d.atlas_contrast_shared)
    d["agree_five"] = np.sign(d.roy_contrast) == d.sign
    d["agree_each_comparator"] = np.all(np.sign(d[[f"roy_vs_{t}" for t in ["Naive_B", "Naive_CD4_T", "NK"]]].to_numpy())
                                        == d.sign.to_numpy()[:, None], axis=1)
    d["roy_missing_any_type"] = m.isna().any(axis=1)
    d.to_csv(out / "direction_by_site.csv")
    summ = []
    for lab, g in list(d.groupby("direction")) + [("all", d)]:
        g = g[~g.roy_missing_any_type]
        summ.append(dict(panel=lab, n_sites=len(g), agree_shared=float(g.agree_shared.mean()),
                         agree_five=float(g.agree_five.mean()), agree_each_comparator=float(g.agree_each_comparator.mean()),
                         r_roy_vs_atlas_shared=float(np.corrcoef(g.roy_contrast, g.atlas_contrast_shared)[0, 1]) if len(g) > 2 else np.nan,
                         mean_roy_contrast=float(g.roy_contrast.mean()), mean_atlas_contrast_shared=float(g.atlas_contrast_shared.mean())))
    summ = pd.DataFrame(summ); summ.to_csv(out / "direction_summary.csv", index=False)

    # 2. fingerprint assignment
    fp_sites = markers.index[markers.index.isin(x.index)]
    atlas = uni.loc[fp_sites, [f"atlas_{l}" for l in C.LINEAGES]].to_numpy()
    rows = []
    for _, r in use.iterrows():
        y = x.loc[fp_sites, r.gsm].to_numpy(); ok = np.isfinite(y)
        cor = np.array([np.corrcoef(y[ok], atlas[ok, k])[0, 1] for k in range(len(C.LINEAGES))])
        o = np.argsort(cor)[::-1]
        rows.append(dict(gsm=r.gsm, donor=r.donor, experiment=r.experiment, roy_type=r.true_cell_type,
                         expected=C.ROY_LINEAGE[r.true_cell_type], assigned=C.LINEAGES[o[0]], runner_up=C.LINEAGES[o[1]],
                         r_best=cor[o[0]], r_runner_up=cor[o[1]], n_sites=int(ok.sum()),
                         **{f"r_{l}": cor[k] for k, l in enumerate(C.LINEAGES)}))
    fp = pd.DataFrame(rows); fp["correct"] = fp.assigned == fp.expected
    fp.to_csv(out / "fingerprint_profiles.csv", index=False)
    conf = pd.crosstab(fp.roy_type, fp.assigned); conf.to_csv(out / "fingerprint_confusion.csv")

    # 3. platform agreement at identity sites (descriptive)
    pa = pd.DataFrame(dict(
        comparison=["Roy monocyte vs atlas monocyte", "Roy monocyte vs MESA 45-49 reference", "MESA reference vs atlas monocyte"],
        r=[np.corrcoef(m.Monocyte.dropna(), d.loc[m.Monocyte.dropna().index, f"atlas_{C.TARGET}"])[0, 1],
           np.corrcoef(m.Monocyte.dropna(), d.loc[m.Monocyte.dropna().index, "q_ref"])[0, 1],
           np.corrcoef(d.q_ref, d[f"atlas_{C.TARGET}"])[0, 1]],
        mean_difference=[float((m.Monocyte - d[f"atlas_{C.TARGET}"]).mean()), float((m.Monocyte - d.q_ref).mean()),
                         float((d.q_ref - d[f"atlas_{C.TARGET}"]).mean())]))
    pa.to_csv(out / "platform_agreement.csv", index=False)

    by_type = fp.groupby("roy_type").correct.mean().to_dict()
    hypo = summ.set_index("panel").loc["hypo"] if "hypo" in set(summ.panel) else None
    man = dict(n_profiles=len(use), n_donors=int(use.donor.nunique()), n_identity_sites_evaluated=int((~d.roy_missing_any_type).sum()),
               direction=summ.to_dict("records"), fingerprint_sites=int(len(fp_sites)), fingerprint_correct_by_type=by_type,
               fingerprint_monocyte_correct=float(by_type.get("Monocyte", np.nan)),
               hypo_agree_shared=float(hypo.agree_shared) if hypo is not None else None,
               files={f: C.sha256(out / f) for f in ["direction_by_site.csv", "fingerprint_profiles.csv"]})
    (out / "transfer_manifest.json").write_text(json.dumps(man, indent=2, default=str))
    L = ["# Identity-fidelity study — stage 03 transfer check in Roy GSE184269 (age not used)", "",
         f"{len(use)} profiles from {use.donor.nunique()} donors (naive B, naive CD4 T, monocyte, NK); unnormalized EPIC β "
         "from the decoding cache (no noob); values failing detection or bead QC set missing.", "",
         "## 1. Direction of the locked identity sites", "",
         C.md_table(list(summ.columns), summ.values.tolist()), "",
         "`agree_shared`: Roy monocyte-minus-(naive B, naive CD4 T, NK) contrast has the sign of the atlas contrast against "
         "the same three lineages; `agree_five`: sign of the atlas contrast against all five comparators; "
         "`agree_each_comparator`: monocyte beyond each of the three Roy types in the atlas direction. Granulocytes and CD8 T "
         "are not in the Roy decoding set, so the five-comparator direction cannot be fully checked here.", "",
         "## 2. Fingerprint assignment", "",
         f"Pearson correlation of each Roy profile with the six atlas lineage means over {len(fp_sites):,} atlas marker sites "
         "(union of all lineage markers, same rule as the monocyte panel).", "",
         C.md_table(["Roy type \\ assigned"] + list(conf.columns), [[i] + list(map(int, r)) for i, r in zip(conf.index, conf.values)]), "",
         f"Share assigned to the crosswalk lineage: " + ", ".join(f"{k} {v:.3f}" for k, v in by_type.items()) + ".", "",
         "## 3. Platform agreement at identity sites (descriptive)", "",
         C.md_table(list(pa.columns), pa.values.tolist()), "",
         "Array β at identity sites is offset from WGBS fractions (bead-array compression and different preprocessing), "
         "which is why the reference for distances is built on the same array platform and pipeline as the evaluation cohort."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
