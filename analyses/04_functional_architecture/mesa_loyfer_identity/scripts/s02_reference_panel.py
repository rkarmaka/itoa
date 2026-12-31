"""Stage 02: Loyfer monocyte and CD4 references, probe harmonization, and the identity panel.

Selection uses Loyfer WGBS only. MESA enters only through age-blind technical QC (finite values in
all eligible arrays, detection failures). No MESA cell-type contrast, age association or
classification result is used.

Primary rule (lineage identity, CD4-subtype-robust), per 450K probe j:
  * every paired atlas donor k (49, 51, 54): sign(mono_k - CD4total_k) equal and |.| >= TAU
  * every CD4 subtype profile s (naive x1, central memory x3, effector memory x3):
    sign(mono_mean - s) equal to the paired sign and |.| >= TAU_SUBTYPE
  * stable margin = min of all these absolute differences; panels are nested top-K by margin
Primary panel = largest prespecified size whose minimum leave-one-atlas-donor-out retention >= 0.95.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

from itoa.io.geo import read_annotation_table  # noqa: E402
from itoa.io.loyfer import CpGIndex, read_beta  # noqa: E402
from itoa.io.mesa import load_beta_cache  # noqa: E402
from itoa.statistics import identity_information as ii  # noqa: E402

CORE_DONORS = ["49", "51", "54"]


def loyfer_samples() -> pd.DataFrame:
    man = pd.read_csv(C.LOYFER_MANIFEST, dtype=str)
    man["group_label"] = man.title.str.rsplit("-", n=1).str[0]
    inv = {v: k for k, v in C.LOYFER_GROUPS.items()}
    man = man[man.group_label.isin(inv)].copy()
    man["group"] = man.group_label.map(inv)
    core = pd.read_csv(C.REPO / "results/identity_fidelity/01_audit/loyfer_core_samples.csv", dtype=str)
    donor = dict(zip(core.gsm, core.donor))
    man["donor"] = man.gsm.map(donor).fillna("other:" + man.title.str.rsplit("-", n=1).str[1])
    def path(r):
        d = C.LOYFER_RAW if r.group in ("Monocyte", "CD4_total") else C.LOYFER_SUBTYPE_DIR
        return str(d / r.beta_url.rsplit("/", 1)[1])
    man["path"] = man.apply(path, axis=1)
    return man.sort_values(["group", "donor"]).reset_index(drop=True)


def main() -> int:
    for d in (C.REF, C.RES):
        d.mkdir(parents=True, exist_ok=True)
    steps, reason = [], {}
    mc = load_beta_cache(C.MONO_CACHE); cc = load_beta_cache(C.CD4_CACHE)
    ids = mc["probe_ids"].astype(str)
    status = pd.Series("", index=pd.Index(ids, name="probe_id"))
    def step(label, keep_mask_index, rule):
        nonlocal status
        steps.append(dict(step=len(steps) + 1, label=label, probes_remaining=int(len(keep_mask_index)), rule=rule))
        dropped = status.index[(status == "") & ~status.index.isin(keep_mask_index)]
        status.loc[dropped] = label
        print(label, len(keep_mask_index), flush=True)
    step("450K matrix rows (GSE56046 and GSE56581, identical order)", status.index, "both GEO normalized matrices")
    u = pd.DataFrame(index=pd.Index(ids, name="probe_id")); u["row"] = np.arange(len(ids))
    u = u[u.index.str.startswith("cg")]; step("cg probes", u.index, "probe id starts with cg")
    hm = pd.read_csv(C.HM450_HG38, sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID", "type"], dtype={"CpG_chrm": str})
    hm = hm[hm.Probe_ID.str.startswith("cg", na=False) & hm.CpG_chrm.isin(C.AUTOSOMES) & hm.CpG_beg.notna()]
    hm["pos"] = hm.CpG_beg.astype(np.int64) + 1
    dup = hm.Probe_ID.duplicated(keep=False)
    hm = hm[~dup].set_index("Probe_ID")
    u = u.join(hm[["CpG_chrm", "pos", "type"]], how="inner")
    step("unique autosomal hg38 coordinate (Zhou HM450.hg38)", u.index, "chr1-22, one mapping per probe")
    idx = CpGIndex(C.CPG_INDEX); u["cpg_index"] = 0
    for c, g in u.groupby("CpG_chrm"):
        u.loc[g.index, "cpg_index"] = idx.lookup(c, g.pos.to_numpy())
    u = u[u.cpg_index > 0]
    step("hg38 position is a reference CpG (wgbstools index; + strand C)", u.index, "C at CpG_beg+1 followed by G")
    mask = pd.read_csv(C.HM450_MASK, sep="\t", usecols=["Probe_ID", "maskUniq"], dtype=str)
    masked = set(mask.Probe_ID[mask.maskUniq.fillna("") != ""])
    u = u[~u.index.isin(masked)]
    step("no Zhou mask (non-unique/cross-reactive, mapping, SNP any population)", u.index, C.MASK_RULE)

    # ---- MESA technical QC (age-blind)
    h = pd.read_csv(C.META / "sample_metadata_harmonized_with_ids.csv", dtype={"participant": str})
    rows = u.row.to_numpy(); order = np.argsort(rows)
    fin = np.ones(len(rows), bool)
    for cache, cell in ((mc, "Monocyte"), (cc, "CD4")):
        col = {s: i for i, s in enumerate(cache["samples"])}
        cols = np.array(sorted(col[p] for p in h.participant[(h.cell_type == cell) & h.eligible]))
        for k in range(0, len(rows), 50000):
            sel = order[k:k + 50000]
            blk = np.asarray(cache["beta"][rows[sel]])[:, cols]
            fin[sel] &= np.isfinite(blk).all(axis=1)
    det = (mc["det_fail"][rows] <= C.MAX_DET_FAIL_FRAC * len(mc["samples"])) & \
          (cc["det_fail"][rows] <= C.MAX_DET_FAIL_FRAC * len(cc["samples"]))
    u = u[fin]; det = det[fin]
    step("finite beta in every eligible array of both series", u.index, "no missing values")
    u = u[det]
    step("detection P > 0.01 in <= 1% of arrays, in each series", u.index, "GEO detectionPval columns")

    # ---- Loyfer counts
    ls = loyfer_samples()
    ls.drop(columns=["beta_url"]).to_csv(C.REF / "loyfer_samples_used.csv", index=False)
    M = np.zeros((len(ls), len(u)), np.uint8); N = np.zeros_like(M)
    for i, r in ls.iterrows():
        M[i], N[i] = read_beta(r.path, u.cpg_index.to_numpy(), n_cpg=idx.total)
    core_rows = ls.group.isin(["Monocyte", "CD4_total"]).to_numpy()
    cov_core = (N[core_rows] >= C.MIN_COV).all(axis=0)
    cov_all = (N >= C.MIN_COV).all(axis=0)
    u["cov_core_ok"] = cov_core; u["cov_all_ok"] = cov_all
    step_idx = u.index[cov_all]
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(N > 0, M / np.maximum(N, 1), np.nan).astype(np.float64)
    step(f"Loyfer coverage >= {C.MIN_COV} reads in all {len(ls)} monocyte and CD4 profiles", step_idx,
         "6 paired core + 7 CD4 subtype WGBS profiles")
    def rows_of(group, donor=None):
        m = (ls.group == group) & ((ls.donor == donor) if donor else True)
        return np.flatnonzero(m.to_numpy())
    # platform-coverage sensitivity: same rule with Loyfer coverage >= 5 reads (computed before the primary filter)
    cov5 = (N >= 5).all(axis=0)
    with np.errstate(invalid="ignore"):
        mk5 = np.vstack([P[rows_of("Monocyte", d)[0]] for d in CORE_DONORS])[:, cov5]
        ck5 = np.vstack([P[rows_of("CD4_total", d)[0]] for d in CORE_DONORS])[:, cov5]
        sp5 = np.vstack([P[rows_of(s_)] for s_ in C.CD4_SUBTYPES])[:, cov5]
        d5 = mk5 - ck5; sg5 = np.sign(d5[0]); ds5 = mk5.mean(0)[None, :] - sp5
        ok5 = (np.sign(d5) == sg5).all(0) & (np.abs(d5) >= C.TAU).all(0) & (sg5 != 0) & \
              (np.sign(ds5) == sg5).all(0) & (np.abs(ds5) >= C.TAU_SUBTYPE).all(0)
        mg5 = np.minimum(np.abs(d5).min(0), np.abs(ds5).min(0))
    relaxed_ids = u.index[cov5][ok5][np.argsort(-mg5[ok5])]
    epic = pd.read_csv(C.REPO / "data/annotations/infinium/EPIC.hg38.manifest.tsv.gz", sep="\t", usecols=["Probe_ID"]).Probe_ID
    epic = set(epic.astype(str))
    keep = cov_all
    u = u[keep]; P = P[:, keep]; N = N[:, keep]
    mono_k = np.vstack([P[rows_of("Monocyte", d)[0]] for d in CORE_DONORS])
    cd4_k = np.vstack([P[rows_of("CD4_total", d)[0]] for d in CORE_DONORS])
    sub = {s: P[rows_of(s)] for s in C.CD4_SUBTYPES}
    q = {"Monocyte": mono_k.mean(0), "CD4_total": cd4_k.mean(0)}
    for s in C.CD4_SUBTYPES:
        q[s] = sub[s].mean(0)
    q["CD4_pooled_subtypes"] = sum(C.POOLED_CD4_WEIGHTS[s] * q[s] for s in C.CD4_SUBTYPES)
    sub_profiles = np.vstack([sub[s] for s in C.CD4_SUBTYPES])
    sub_labels = sum([[s] * len(sub[s]) for s in C.CD4_SUBTYPES], [])

    def select(mono_d, cd4_d, mono_mean):
        d = mono_d - cd4_d                                    # donors x sites
        sgn = np.sign(d[0])
        paired_ok = (np.sign(d) == sgn).all(0) & (np.abs(d) >= C.TAU).all(0) & (sgn != 0)
        ds = mono_mean[None, :] - sub_profiles
        sub_ok = (np.sign(ds) == sgn).all(0) & (np.abs(ds) >= C.TAU_SUBTYPE).all(0)
        margin = np.minimum(np.abs(d).min(0), np.abs(ds).min(0))
        return sgn, paired_ok, sub_ok, margin

    sgn, paired_ok, sub_ok, margin = select(mono_k, cd4_k, q["Monocyte"])
    u["direction"] = np.where(sgn > 0, "mono_hyper", np.where(sgn < 0, "mono_hypo", "none"))
    u["paired_ok"] = paired_ok; u["subtype_ok"] = sub_ok; u["stable_margin"] = margin
    u["cd4_subtype_range"] = np.ptp(np.vstack([q[s] for s in C.CD4_SUBTYPES]), axis=0)
    u["lineage_identity"] = paired_ok & sub_ok
    u["subtype_variable_identity"] = paired_ok & ~sub_ok & (u.cd4_subtype_range > C.SUBTYPE_RANGE_MAX)
    inv = (np.abs(mono_k - cd4_k) < C.INVARIANT_MAX).all(0) & (np.abs(q["Monocyte"][None, :] - sub_profiles) < C.INVARIANT_MAX).all(0)
    u["loyfer_invariant"] = inv
    for k, v in q.items():
        u[f"q_{k}"] = v
    for i, d in enumerate(CORE_DONORS):
        u[f"mono_d{d}"] = mono_k[i]; u[f"cd4_d{d}"] = cd4_k[i]
    u["min_coverage"] = N.min(axis=0)
    n_lin = int(u.lineage_identity.sum())
    print("lineage identity CpGs:", n_lin, "subtype-variable:", int(u.subtype_variable_identity.sum()),
          "invariant:", int(inv.sum()), flush=True)

    # ---- nested panels by margin
    lin = u[u.lineage_identity].sort_values("stable_margin", ascending=False)
    u["margin_rank"] = np.nan
    u.loc[lin.index, "margin_rank"] = np.arange(1, len(lin) + 1)
    size_of = {str(s): (len(lin) if s == "all" else int(s)) for s in C.PANEL_SIZES}
    size_of = {k: v for k, v in size_of.items() if v <= len(lin)}

    # ---- leave-one-atlas-donor-out validation
    val = []
    for hold in range(3):
        tr = [k for k in range(3) if k != hold]
        sg, po, so, mg = select(mono_k[tr], cd4_k[tr], mono_k[tr].mean(0))
        cand = np.flatnonzero(po & so)
        cand = cand[np.argsort(-mg[cand])]
        dh = mono_k[hold] - cd4_k[hold]
        for size_label, s in zip(C.PANEL_SIZES, [x if x != "all" else len(cand) for x in C.PANEL_SIZES]):
            if s > len(cand):
                continue
            sel = cand[:s]
            kept = (np.sign(dh[sel]) == sg[sel]) & (np.abs(dh[sel]) >= C.TAU * C.LODO_HALF_MARGIN)
            same_sign = np.sign(dh[sel]) == sg[sel]
            mi_ho = ii.identity_mi(mono_k[hold, sel], cd4_k[hold, sel]).mean()
            mi_tr = ii.identity_mi(mono_k[tr].mean(0)[sel], cd4_k[tr].mean(0)[sel]).mean()
            # held-out profile assignment by correlation with training references
            rm, rc = mono_k[tr].mean(0)[sel], cd4_k[tr].mean(0)[sel]
            assign = []
            for prof, truth in ((mono_k[hold, sel], "Monocyte"), (cd4_k[hold, sel], "CD4")):
                cm, ccd = np.corrcoef(prof, rm)[0, 1], np.corrcoef(prof, rc)[0, 1]
                assign.append(("Monocyte" if cm > ccd else "CD4") == truth)
            val.append(dict(validation="leave-one-atlas-donor-out", held_out_donor=CORE_DONORS[hold], panel_size=str(size_label),
                            n_cpgs=int(s), n_candidates_train=int(len(cand)), retention=float(kept.mean()),
                            sign_agreement=float(same_sign.mean()), heldout_mi_bits=float(mi_ho), train_mi_bits=float(mi_tr),
                            heldout_profiles_correct=int(sum(assign)), heldout_profiles=2))
    val = pd.DataFrame(val)
    ret = val.groupby("panel_size", sort=False).retention.min()
    passing = [s for s in C.PANEL_SIZES if str(s) in ret.index and ret[str(s)] >= C.LODO_RETENTION_MIN]
    primary_label = passing[-1] if passing else C.PANEL_SIZES[0]
    primary_n = len(lin) if primary_label == "all" else int(primary_label)
    # subtype check: reference MI against each CD4 definition on the primary panel
    prim = lin.index[:primary_n]
    for ref in ["CD4_total", *C.CD4_SUBTYPES, "CD4_pooled_subtypes"]:
        val = pd.concat([val, pd.DataFrame([dict(validation="Loyfer reference MI by CD4 definition", held_out_donor="",
                                                 panel_size=str(primary_label), n_cpgs=primary_n,
                                                 heldout_mi_bits=float(ii.identity_mi(u.loc[prim, "q_Monocyte"], u.loc[prim, f"q_{ref}"]).mean()),
                                                 train_mi_bits=np.nan, cd4_reference=ref)])], ignore_index=True)
    val.to_csv(C.RES / "reference_validation.csv", index=False)

    # ---- control and alternative panels (age-blind)
    rng = np.random.default_rng(C.PANEL_SEED)
    universe = u.index.to_numpy()
    panels = {}
    for s_label, s in size_of.items():
        panels[f"identity_top{s_label}"] = list(lin.index[:s])
    panels["identity_primary"] = list(prim)
    hc = lin[lin.stable_margin >= 0.5].index
    panels["identity_high_confidence_margin050"] = list(hc)
    panels["identity_total_cd4_only_rule"] = list(u.index[u.paired_ok])
    panels["subtype_variable_identity"] = list(u.index[u.subtype_variable_identity])
    panels["loyfer_invariant_all"] = list(u.index[u.loyfer_invariant])
    inv_ids = u.index[u.loyfer_invariant].to_numpy()
    panels["loyfer_invariant_sizematched"] = list(rng.choice(inv_ids, size=min(primary_n, len(inv_ids)), replace=False))
    for r in range(C.N_RANDOM_PANELS):
        panels[f"random_{r:02d}"] = list(rng.choice(universe, size=primary_n, replace=False))
    bg_rng = np.random.default_rng(C.BACKGROUND_SEED)
    panels["background"] = list(bg_rng.choice(universe, size=min(C.N_BACKGROUND, len(universe)), replace=False))
    if C.EXISTING_LOCKED_PANEL.exists():
        old = pd.read_csv(C.EXISTING_LOCKED_PANEL).cpg_id.astype(str)
        panels["existing_locked_monocyte_panel"] = [p for p in old if p in set(universe)]
    # alternative CD4 reference panels (same rule, CD4 definition swapped; no subtype requirement)
    for ref in [*C.CD4_SUBTYPES, "CD4_pooled_subtypes"]:
        d = q["Monocyte"] - u[f"q_{ref}"].to_numpy()
        okr = np.abs(d) >= C.TAU                                # same margin rule against this CD4 definition only
        rk = np.argsort(-np.abs(d) * okr)
        panels[f"identity_ref_{ref}"] = list(u.index[rk[: min(primary_n, int(okr.sum()))]])
    panels["identity_relaxed_coverage5"] = list(relaxed_ids)
    panels["identity_primary_on_EPIC"] = [p_ for p_ in prim if p_ in epic]
    pan_rows = []
    for name, lst in panels.items():
        pan_rows.append(dict(panel=name, n_cpgs=len(lst), sha256=hashlib.sha256("\n".join(sorted(lst)).encode()).hexdigest()))
    pd.DataFrame(pan_rows).to_csv(C.REF / "panel_definitions.csv", index=False)
    (C.REF / "panels.json").write_text(json.dumps(panels))

    # ---- annotations (descriptive)
    ann = read_annotation_table(C.HM450_ILLUMINA, {"probe_id": ("IlmnID",), "relation": ("Relation_to_UCSC_CpG_Island",),
                                                   "gene": ("UCSC_RefGene_Name",), "chrom19": ("CHR",), "pos19": ("MAPINFO",)})
    ann = ann.set_index("probe_id")
    u = u.join(ann[["relation", "gene", "chrom19", "pos19"]], how="left")
    u["cgi_relation"] = u.relation.fillna("").replace({"": "OpenSea"})

    # ---- outputs
    ref_cols = ["CpG_chrm", "pos", "cpg_index", "chrom19", "pos19", "type", "cgi_relation", "gene", "direction", "stable_margin",
                "margin_rank", "lineage_identity", "subtype_variable_identity", "loyfer_invariant", "cd4_subtype_range", "min_coverage"] + \
               [f"q_{k}" for k in q] + [f"mono_d{d}" for d in CORE_DONORS] + [f"cd4_d{d}" for d in CORE_DONORS]
    u[ref_cols].to_csv(C.REF / "loyfer_reference_all_eligible.csv.gz")
    keep_ref = u.lineage_identity | u.subtype_variable_identity | u.index.isin(set().union(*map(set, panels.values())))
    u.loc[keep_ref, ref_cols].to_csv(C.RES / "loyfer_identity_reference.csv")
    lock = u.loc[prim, ref_cols].copy()
    for name in [k for k in panels if k.startswith("identity_top")]:
        lock[f"in_{name}"] = lock.index.isin(set(panels[name]))
    lock["panel_id"] = f"mesa_loyfer_identity_v1_{primary_label}"
    lock.to_csv(C.RES / "locked_mesa_identity_cpgs.csv")
    status.loc[status == ""] = "retained"
    status.to_frame("first_failing_step").to_csv(C.REF / "probe_exclusion_reasons.csv.gz")
    harm = pd.DataFrame(steps)
    harm.to_csv(C.RES / "cpg_harmonization_report.csv", index=False)
    info = dict(n_universe=int(len(u)), n_lineage_identity=n_lin, n_paired_only=int(u.paired_ok.sum()),
                n_subtype_variable=int(u.subtype_variable_identity.sum()), n_invariant=int(u.loyfer_invariant.sum()),
                primary_panel_label=str(primary_label), primary_panel_n=primary_n,
                primary_panel_sha256=hashlib.sha256("\n".join(sorted(prim)).encode()).hexdigest(),
                lodo_min_retention=ret.to_dict(), n_mono_hyper=int((lock.direction == "mono_hyper").sum()),
                n_mono_hypo=int((lock.direction == "mono_hypo").sum()),
                existing_locked_overlap=int(len(set(panels.get("existing_locked_monocyte_panel", [])) & set(prim))),
                loyfer_profiles=ls[["group", "donor", "gsm", "age_num", "sex"]].to_dict(orient="records"))
    (C.REF / "panel_summary.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: v for k, v in info.items() if k != "loyfer_profiles"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
