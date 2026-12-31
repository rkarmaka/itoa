"""Stage p02: four CpG panels, cell-type-specific matched non-identity controls, lock and analysis plan.

Written before any age-dependent statistic. Matching uses only age-slope-blind features:
  q_loyfer_own   Loyfer reference methylation of the cell type (q_Monocyte or q_CD4_total; base reference table)
  young_mean     mean beta of the matched-cohort donors with recorded age 45-54 (cell type c)
  young_log_sd   natural log of their SD (ddof 1) (baseline variability)
  exact strata   Infinium probe type (I/II) x CpG-island class (Island/Shore/Shelf/OpenSea)
Non-identity pool: base 360,284-probe universe with |q_Mono - q_CD4_total| <= NONID_MAX_DIFF and
|q_Mono - q_subtype| <= NONID_MAX_SUBTYPE_DIFF for every CD4 subtype, excluding every base identity set, every
Table S12 blood marker and the earlier monocyte panels.

Outputs (reference/): panels.json, panel_definitions.csv, matched_controls.csv, lock.json, analysis_plan.md
         (results/): matching_balance.csv, matching_strata.csv, panel_overlap.csv
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

from itoa.statistics import panel_contrast as pc  # noqa: E402

BC, BA = P.BC, P.BA
CELLS = {"Monocyte": ("mono", "q_Monocyte", "q_CD4_total"), "CD4": ("cd4", "q_CD4_total", "q_Monocyte")}


def main() -> int:
    if P.LOCK_FILE.exists():
        raise SystemExit("lock exists: panels are frozen (write a new dated analysis to change them)")
    BC.verify_lock()
    ver = pd.read_csv(P.REF / "published_markers_verified.csv")
    refall = pd.read_csv(BC.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    base_p = BA.panels()
    universe = refall.index.to_numpy()
    an = ver[ver.analysed]
    prim = an[an.primary_panel_member]
    panels = {
        "published_all": prim.probe_id.tolist(),
        "published_mono": prim.probe_id[prim.group == "Blood-Mono+Macro"].tolist(),
        "published_T": prim.probe_id[prim.group == "Blood-T"].tolist(),
        "published_discriminating": prim.probe_id[prim.mono_vs_cd4_discriminating.astype(bool)].tolist(),
        "published_all50_technical_sensitivity": an.probe_id.tolist(),
        "locked_8577": list(base_p["identity_primary"]),
        "all_eligible": list(universe),
    }
    # ---- non-identity pool
    sub = ["q_CD4_naive", "q_CD4_central_memory", "q_CD4_effector_memory"]
    d_tot = (refall.q_Monocyte - refall.q_CD4_total).abs()
    d_sub = np.max(np.abs(refall[sub].to_numpy() - refall.q_Monocyte.to_numpy()[:, None]), axis=1)
    excluded = set(base_p["identity_primary"]) | set(refall.index[refall.lineage_identity | refall.subtype_variable_identity]) \
        | set(ver.probe_id) | set(base_p.get("existing_locked_monocyte_panel", [])) \
        | set(base_p.get("identity_total_cd4_only_rule", []))
    pool_mask = (d_tot <= P.NONID_MAX_DIFF).to_numpy() & (d_sub <= P.NONID_MAX_SUBTYPE_DIFF) & ~refall.index.isin(excluded)
    pool_ids = refall.index[pool_mask].to_numpy()
    print("non-identity pool:", len(pool_ids), flush=True)

    # ---- age-slope-blind matching features from the younger matched band
    pairs = BA.matched()
    young = pairs[(pairs.age >= P.YOUNG_BAND[0]) & (pairs.age <= P.YOUNG_BAND[1])]
    need = np.unique(np.concatenate([pool_ids, panels["published_all"], panels["locked_8577"]]))
    feats = {}
    for cell, (key, qown, qoth) in CELLS.items():
        b = BA.betas(key, young.participant, need)
        f = pd.DataFrame(index=pd.Index(need, name="probe_id"))
        f["q_loyfer_own"] = refall.loc[need, qown].to_numpy()
        f["q_loyfer_other"] = refall.loc[need, qoth].to_numpy()
        f["young_mean"] = b.mean(axis=0)
        f["young_log_sd"] = np.log(b.std(axis=0, ddof=1))
        feats[cell] = f
    ctx = refall.loc[need, ["type", "cgi_relation"]].copy()
    ctx["stratum"] = ctx["type"].astype(str) + "|" + ctx.cgi_relation.map(P.CGI_CLASS).astype(str)

    rng = np.random.default_rng(P.MATCH_SEED)
    match_rows, bal_rows, strata_rows = [], [], []
    for target, k in (("published_all", P.K_PUBLISHED), ("locked_8577", P.K_LOCKED)):
        tid = np.array(panels[target])
        for cell in CELLS:
            F = feats[cell]
            m = pc.knn_match(F.loc[tid, P.MATCH_FEATURES].to_numpy(), F.loc[pool_ids, P.MATCH_FEATURES].to_numpy(),
                             ctx.loc[tid, "stratum"].to_numpy(), ctx.loc[pool_ids, "stratum"].to_numpy(), k,
                             np.array(P.MATCH_CALIPERS), rng)
            for i, t in enumerate(tid):
                for r in range(k):
                    if m[i, r] >= 0:
                        match_rows.append(dict(target_panel=target, cell_type=cell, identity_cpg=t, round=r + 1,
                                               control_cpg=pool_ids[m[i, r]]))
            ok = m >= 0
            ctl = pool_ids[m[ok]]
            tw = np.repeat(np.arange(len(tid)), ok.sum(axis=1))         # identity row of each control
            w = 1.0 / ok.sum(axis=1)[tw]                                 # each matched set weighs equally
            names = P.MATCH_FEATURES + ["q_loyfer_other"]
            for row in pc.balance_table(F.loc[tid, names].to_numpy(), F.loc[ctl, names].to_numpy(), names, w):
                bal_rows.append(dict(target_panel=target, cell_type=cell, n_identity=len(tid),
                                     n_identity_fully_matched=int(ok.all(axis=1).sum()),
                                     n_identity_unmatched=int((~ok).all(axis=1).sum()), n_controls=int(ok.sum()),
                                     controls_per_identity=k, matched_on=row["feature"] in P.MATCH_FEATURES, **row))
            # exact-strata check and composition
            assert np.all(ctx.loc[ctl, "stratum"].to_numpy() == ctx.loc[tid[tw], "stratum"].to_numpy())
            for s, n in ctx.loc[tid, "stratum"].value_counts().items():
                strata_rows.append(dict(target_panel=target, cell_type=cell, stratum=s, n_identity=int(n),
                                        n_controls=int((ctx.loc[ctl, "stratum"] == s).sum()),
                                        n_pool=int((ctx.loc[pool_ids, "stratum"] == s).sum())))
            panels[f"bg_{target.split('_')[0]}_{cell.lower()}"] = list(ctl)
    mc = pd.DataFrame(match_rows)
    for target in ("published", "locked"):
        panels[f"bg_{target}_joint"] = panels[f"bg_{target}_monocyte"] + panels[f"bg_{target}_cd4"]
    bal = pd.DataFrame(bal_rows); bal.to_csv(P.RES / "matching_balance.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(P.RES / "matching_strata.csv", index=False)
    print(bal[["target_panel", "cell_type", "feature", "treated_mean", "control_mean", "smd", "variance_ratio", "ks",
               "n_identity_fully_matched", "n_controls"]].round(4).to_string(), flush=True)
    # features of every matched CpG (for the record)
    for cell in CELLS:
        f = feats[cell]
        for c in ["q_loyfer_own", "q_loyfer_other", "young_mean", "young_log_sd"]:
            mc.loc[mc.cell_type == cell, f"control_{c}"] = f.loc[mc.control_cpg[mc.cell_type == cell], c].to_numpy()
            mc.loc[mc.cell_type == cell, f"identity_{c}"] = f.loc[mc.identity_cpg[mc.cell_type == cell], c].to_numpy()
    mc.to_csv(P.REF / "matched_controls.csv", index=False)

    # ---- overlaps and definitions
    ov = []
    names = [n for n in panels if not n.startswith("bg_") or n.endswith("joint")]
    for a in names:
        for b in names:
            ov.append(dict(panel_a=a, panel_b=b, n_a=len(set(panels[a])), n_b=len(set(panels[b])),
                           n_shared=len(set(panels[a]) & set(panels[b]))))
    pd.DataFrame(ov).to_csv(P.RES / "panel_overlap.csv", index=False)
    defs = []
    for name, lst in panels.items():
        defs.append(dict(panel=name, n_cpgs=len(lst), n_unique=len(set(lst)),
                         sha256=hashlib.sha256("\n".join(sorted(lst)).encode()).hexdigest()))
    pd.DataFrame(defs).to_csv(P.REF / "panel_definitions.csv", index=False)
    (P.REF / "panels.json").write_text(json.dumps(panels))
    print(pd.DataFrame(defs).to_string(), flush=True)

    # ---- lock and plan (before any age statistic)
    lock = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                constants=P.constants(), constants_sha256=P.constants_hash(),
                files_sha256={rel: P.sha256(P.ROOT / rel) for rel in P.LOCKED_FILES},
                base_lock_sha256=P.sha256(BC.LOCK_FILE), base_lock_written=json.loads(BC.LOCK_FILE.read_text())["written_utc"],
                panel_sizes={d["panel"]: d["n_cpgs"] for d in defs}, non_identity_pool=int(len(pool_ids)),
                primary=P.PRIMARY)
    P.LOCK_FILE.write_text(json.dumps(lock, indent=2, default=str))
    plan = PLAN.format(written=lock["written_utc"], n_pub=len(panels["published_all"]), n_mono=len(panels["published_mono"]),
                       n_T=len(panels["published_T"]), n_disc=len(panels["published_discriminating"]),
                       n_pool=len(pool_ids), n_univ=len(universe), primary=P.PRIMARY, K=P.K_PUBLISHED, KL=P.K_LOCKED,
                       cal=P.MATCH_CALIPERS)
    (P.REF / "analysis_plan.md").write_text(plan)
    P.log_run("p02_panels", dict(lock_constants=lock["constants_sha256"], pool=int(len(pool_ids))))
    return 0


PLAN = """# Analysis plan: Loyfer published 450K biomarkers in MESA (locked {written})

Written before any age-dependent statistic of this extension. Constants: `scripts/pmcommon.py` (hash in `lock.json`).
Base analysis (`analyses/aging/mesa_loyfer_identity`) lock verified and hashed; its cohort tables, preprocessing,
probe harmonization, Loyfer references and age definitions are reused unchanged.

## Cohort and ages
211 genotype-verified matched participants (monocyte GSE56046 + CD4 GSE56581 arrays). Age = GEO recorded age (MESA
Exam 1 age; cells collected at Exam 5). Younger reference band 45-54; older display band 65+. Models are centred at
50 and scaled per decade. Unit of resampling: participant (both profiles resampled together).

## Panels
1. `published_all`: Loyfer Table S12 Blood-Mono+Macro and Blood-T markers that pass the base technical
   harmonization (n = {n_pub}: {n_mono} Mono+Macro, {n_T} broad T). Subpanels `published_mono`, `published_T`.
   Blood-T markers are broad T-cell markers (pooled T-cell atlas group); they are not CD4-specific.
2. `locked_8577`: base locked lineage-identity panel.
3. Matched non-identity controls, cell-type-specific: for every identity CpG and cell type c, {K} (published) or
   {KL} (locked) controls from the non-identity pool (n = {n_pool}), nearest-first without replacement within exact
   probe type x CpG-island class strata, box calipers {cal} on Loyfer reference methylation of c, younger-band MESA
   mean and log SD in c. Monocyte metrics use monocyte-matched controls; CD4 metrics use CD4-matched controls;
   two-lineage metrics (MI, paired JSD, cross-lineage BCE) use the union of both control sets.
4. `all_eligible`: all {n_univ} harmonized CpGs (includes the identity CpGs).
Sensitivity panels (labelled, never primary): `published_discriminating` (n = {n_disc}; Loyfer single-CpG monocyte-vs-CD4
margin >= 0.30 in every paired donor and against every CD4 subtype; Loyfer-only), `published_all50_technical_sensitivity`
(all 50 published markers regardless of Zhou mask or Loyfer coverage).

## Metrics (per participant, cell type, panel; bits/CpG unless stated)
* BCE vs fixed Loyfer reference: mean_j CE(q_c,j, beta_ij) = H(q_c) + KL(q_c || beta_i).
* Excess BCE vs younger MESA reference: mean_j KL(m_c,j || beta_ij), m_c = mean of 45-54 matched donors of c
  (leave-one-out for donors in the band). Monocyte sensitivity: m from 45-54 monocyte arrays of participants
  outside the matched cohort (fully independent donors).
* Cross-lineage BCE: mean_j CE(q_c',j, beta_ij), c' = the other lineage; lineage margin
  = cross minus own = mean_j (q_c - q_c') logit2(beta_ij).
* Identity MI: population I_id(a) from per-CpG fitted type means (base s04 estimand) at 50 and 75 and on the
  45-75 grid; and the donor-level paired JSD between a participant's monocyte and CD4 profiles.
* Methylation entropy H_i = mean_j h(beta_ij).
* Residual dispersion L_N (dB): N_i = mean_j r_ij^2, leave-one-out residuals of beta ~ age + sex per CpG within
  cell type; L_N = 10 log10(N_i / mean N of 45-54 donors). Between-participant dispersion, not intracellular noise.
* Per-CpG age effect b_jc (beta per decade; OLS beta ~ 1 + (age-50)/10 + sex), HC3 SE; summaries |b|, signed b,
  drift toward the other lineage s_j b_jc (s_j = sign(q_c' - q_c); a matched control inherits its identity CpG's s_j).

## Estimation and inference
Donor-level metrics: OLS metric ~ (age-50)/10 + sex; HC3 and paired donor-bootstrap intervals. Per-CpG summaries and
MI: models refitted in every bootstrap replicate. One shared set of B = 2000 paired donor resamples (seed 11; the same
draws as base s04) is used for every panel and metric, so all panel contrasts are paired. Raw-intensity betas
(M/(M+U+100), no normalization) repeat every metric with the same panels (sensitivity).

## Central hypothesis and primary test
{primary}
Generalization interval: each bootstrap replicate also resamples the published markers' matched sets (marker plus its
controls) with replacement. Within-matched-set label permutation (2000) gives a CpG-level p-value.
Secondary (reported with intervals, no multiplicity correction, labelled secondary): per-cell-type |b| contrasts;
signed toward-other-lineage drift contrast; slopes of excess BCE, BCE, cross-lineage BCE, L_N and entropy, identity minus
matched background; the same for locked_8577 vs its matched background; published vs locked; each vs all_eligible;
Delta I(75 - 50) for the published panels vs locked.

## Interpretation rules
A non-significant slope or contrast is not evidence of conservation; resistance needs a contrast interval below zero.
MI on matched non-identity CpGs is near zero by construction and is not used for resistance claims.
Measured lineage information (marginal methylation distinguishability) is not functional identity.
"""


if __name__ == "__main__":
    raise SystemExit(main())
