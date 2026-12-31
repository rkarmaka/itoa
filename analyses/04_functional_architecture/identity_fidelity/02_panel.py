"""Identity-fidelity study, stage 02: freeze the marker and matched-control panels.

Uses the Loyfer atlas (18 core blood profiles) and age-blind MESA quantities only: probe QC over
all eligible donors (finite values, detection failures) and the mean and SD of the frozen
45-49 reference donors. No evaluation-donor methylation value enters this stage.

Writes to results/identity_fidelity/02_panel/:
  probe_filter_steps.csv     sites remaining after each harmonization / QC step
  tau_counts.csv             atlas-only marker counts at alternative margins (information; TAU is fixed)
  lodo_retention.csv         marker direction retained in each held-out atlas donor
  identity_panel.csv         locked identity sites (matched in the primary draw)
  control_panel.csv          locked primary matched controls (one per identity site)
  control_draws.csv          all matched-control draws (draw 0 = primary)
  balance.csv                matching balance per draw
  lineage_markers.csv        markers of every atlas lineage (same rule), for the Roy fingerprint check
  mesa_reference_transfer.csv  MESA reference mean vs atlas monocyte/comparator values at identity sites
  panel_manifest.json, summary.md
Site-level atlas values are written to data/GSE186458/derived/blood_panel_v1/ (regenerable).
Usage: .venv/bin/python -I analyses/identity_fidelity/02_panel.py [--overwrite]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itoa.io.geo import read_annotation_table  # noqa: E402
from itoa.io.loyfer import CpGIndex, read_beta  # noqa: E402
from itoa.io.mesa import load_beta_cache  # noqa: E402
from itoa.statistics import marker_fidelity as mf  # noqa: E402

SNP_MASKS = {"M_SNPcommon_1pt", "M_2extBase_SNPcommon_1pt"}
AUTOSOMES = [f"chr{i}" for i in range(1, 23)]


def masked(path: Path) -> set[str]:
    m = pd.read_csv(path, sep="\t", usecols=["Probe_ID", "maskUniq", "M_general"], dtype=str)
    snp = m.maskUniq.fillna("").str.split(",").apply(lambda xs: bool(SNP_MASKS & set(xs)))
    return set(m.Probe_ID[(m.M_general == "TRUE") | snp])


def manifest(path: Path) -> pd.DataFrame:
    a = pd.read_csv(path, sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID", "type"], dtype={"CpG_chrm": str})
    a = a[a.Probe_ID.str.startswith("cg", na=False) & a.CpG_chrm.isin(AUTOSOMES) & a.CpG_beg.notna()]
    a["pos"] = a.CpG_beg.astype(np.int64) + 1          # 0-based CpG start -> 1-based C position
    return a.drop_duplicates("Probe_ID").set_index("Probe_ID")


def cgi_relation() -> pd.DataFrame:
    a = read_annotation_table(C.HM450_ILLUMINA, {"probe_id": ("IlmnID",), "relation": ("Relation_to_UCSC_CpG_Island",),
                                                 "chrom19": ("CHR",), "pos19": ("MAPINFO",)})
    rel = a.relation.replace({"": "OpenSea", "N_Shore": "Shore", "S_Shore": "Shore", "N_Shelf": "Shelf", "S_Shelf": "Shelf"})
    return pd.DataFrame({"cgi": rel.to_numpy(), "chrom19": a.chrom19.to_numpy(), "pos19": pd.to_numeric(a.pos19).to_numpy()},
                        index=a.probe_id.to_numpy())


def e029_state(chrom19: np.ndarray, pos19: np.ndarray) -> np.ndarray:
    """Roadmap E029 (monocyte, hg19) 15-state label at each 1-based hg19 position (descriptive only)."""
    bed = pd.read_csv(C.E029, sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chrom", "start", "end", "state"])
    out = np.full(len(pos19), "", dtype=object)
    for c, g in bed.groupby("chrom"):
        sel = np.flatnonzero(chrom19 == c.replace("chr", ""))
        if not len(sel):
            continue
        g = g.sort_values("start"); st = g.start.to_numpy(); en = g.end.to_numpy()
        p0 = pos19[sel] - 1; i = np.searchsorted(st, p0, side="right") - 1
        ok = (i >= 0) & (p0 < en[np.maximum(i, 0)])
        out[sel[ok]] = g.state.to_numpy()[i[ok]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    out = C.prepare(C.PANEL, a.overwrite)
    steps = []
    def step(label, n, rule):
        steps.append(dict(step=len(steps) + 1, label=label, sites=int(n), rule=rule)); print(label, n, flush=True)

    # ---------------- probe universe
    cache = load_beta_cache(C.MESA_CACHE)
    ids = cache["probe_ids"]; samples = cache["samples"]
    step("MESA 450K matrix rows", len(ids), "GSE56046 normalized matrix")
    hm = manifest(C.HM450_HG38)
    u = pd.DataFrame(index=pd.Index(ids, name="probe_id")); u["row"] = np.arange(len(ids))
    u = u[u.index.str.startswith("cg")]; step("cg probes", len(u), "probe id starts with cg")
    u = u.join(hm[["CpG_chrm", "pos", "type"]], how="inner")
    step("autosomal hg38 coordinate", len(u), "Zhou HM450.hg38 manifest, chr1-22")
    idx = CpGIndex(C.CPG_INDEX)
    u["cpg_index"] = 0
    for c, g in u.groupby("CpG_chrm"):
        u.loc[g.index, "cpg_index"] = idx.lookup(c, g.pos.to_numpy())
    u = u[u.cpg_index > 0]; step("hg38 position is a reference CpG (wgbstools index)", len(u), "C at CpG_beg+1 followed by G")
    m450 = masked(C.REPO / "data/annotations/infinium/HM450.hg38.mask.tsv.gz")
    u = u[~u.index.isin(m450)]; step("HM450 mask pass", len(u), "not M_general and no common-SNP mask")
    ep = manifest(C.EPIC_HG38); mep = masked(C.REPO / "data/annotations/infinium/EPIC.hg38.mask.tsv.gz")
    same = u.index.isin(ep.index)
    same[same] = (ep.loc[u.index[same], "CpG_chrm"].to_numpy() == u.CpG_chrm[same].to_numpy()) & \
                 (ep.loc[u.index[same], "pos"].to_numpy() == u.pos[same].to_numpy())
    u = u[same & ~u.index.isin(mep)]; step("on EPIC at the same hg38 CpG and EPIC mask pass", len(u), "Roy transfer platform")

    # ---------------- atlas extraction (all sites so far)
    core = pd.read_csv(C.AUDIT / "loyfer_core_samples.csv", dtype=str)
    donors = sorted(core.donor.unique()); core = core.set_index(["lineage", "donor"])
    nL, nD, nS = len(C.LINEAGES), len(donors), len(u)
    M = np.zeros((nL, nD, nS), np.uint8); N = np.zeros((nL, nD, nS), np.uint8)
    for li, lin in enumerate(C.LINEAGES):
        for di, d in enumerate(donors):
            r = core.loc[(lin, d)]
            f = next(C.LOYFER_RAW.glob(f"{r.gsm}_*.hg38.beta"))
            M[li, di], N[li, di] = read_beta(f, u.cpg_index.to_numpy(), n_cpg=idx.total)
    C.LOYFER_DERIVED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.LOYFER_DERIVED / "counts.npz", meth=M, cov=N, probe_ids=u.index.to_numpy(),
                        cpg_index=u.cpg_index.to_numpy(), lineages=np.array(C.LINEAGES), donors=np.array(donors))
    covered = (N >= C.MIN_COV).all(axis=(0, 1))
    u = u[covered]; M, N = M[:, :, covered], N[:, :, covered]
    step(f"atlas coverage >= {C.MIN_COV} reads in all 18 core profiles", len(u), "Loyfer hg38 .beta")
    P = mf.fractions(M, N, C.MIN_COV)

    # ---------------- MESA QC and reference statistics (age-blind)
    split = pd.read_csv(C.MESA_SPLIT, dtype={"DonorID": str})
    col = {s: i for i, s in enumerate(samples)}
    elig = np.array([col[d] for d in split.DonorID]); refc = np.array([col[d] for d in split.DonorID[split.Role == "reference"]])
    rows = u.row.to_numpy(); order = np.argsort(rows)
    finite = np.zeros(len(rows), bool); q = np.zeros(len(rows)); sd = np.zeros(len(rows))
    B = cache["beta"]
    for k in range(0, len(rows), 20000):
        sel = order[k:k + 20000]; blk = np.asarray(B[rows[sel]], dtype=np.float64)
        finite[sel] = np.isfinite(blk[:, elig]).all(axis=1)
        q[sel] = blk[:, refc].mean(axis=1); sd[sel] = blk[:, refc].std(axis=1, ddof=1)
    detok = cache["det_fail"][rows] <= C.MESA_MAX_DET_FAIL_FRAC * len(samples)
    keep = finite & detok & (sd > 0)
    u = u[keep]; P = P[:, :, keep]; q = q[keep]; sd = sd[keep]
    step("MESA QC: finite in all 1,200 eligible donors and detection P > 0.01 in <= 1% of samples", len(u),
         "GSE56046 detection P columns")
    u["q_ref"] = q; u["sd_ref"] = sd
    ann = cgi_relation(); u = u.join(ann, how="left"); u["cgi"] = u.cgi.fillna("OpenSea")
    u["e029"] = e029_state(u.chrom19.fillna("").astype(str).to_numpy(), u.pos19.fillna(0).to_numpy(np.int64))
    mu = mf.lineage_means(P)
    for li, lin in enumerate(C.LINEAGES):
        u[f"atlas_{lin}"] = mu[li]
    t = C.LINEAGES.index(C.TARGET); comp = [C.LINEAGES.index(x) for x in C.COMPARATORS]
    u["atlas_contrast"] = mf.atlas_contrast(P, t, comp)
    u["atlas_range"] = mf.lineage_range(P)
    u["atlas_comparator_mean"] = mu[comp].mean(axis=0)

    # ---------------- markers
    tau_rows = []
    for tau in (0.2, 0.3, 0.4):
        d, _ = mf.classify_markers(P, t, comp, tau)
        tau_rows.append(dict(tau=tau, hyper=int((d == 1).sum()), hypo=int((d == -1).sum())))
    pd.DataFrame(tau_rows).to_csv(out / "tau_counts.csv", index=False)
    lodo = []
    for lin in C.LINEAGES:
        li = C.LINEAGES.index(lin); others = [k for k in range(nL) if k != li]
        d, m = mf.classify_markers(P, li, others, C.TAU)
        u[f"dir_{lin}"] = d; u[f"margin_{lin}"] = m
        for r in mf.lodo_retention(P, li, others, C.TAU):
            lodo.append(dict(lineage=lin, held_out_donor=donors[r.pop("held_out")], **r))
    lodo = pd.DataFrame(lodo); lodo.to_csv(out / "lodo_retention.csv", index=False)
    lm = u[[f"dir_{x}" for x in C.LINEAGES]]
    lm[(lm != 0).any(axis=1)].to_csv(out / "lineage_markers.csv")

    # ---------------- controls and matching
    def strata(df):
        return (df["type"].astype(str) + "|" + df.cgi.astype(str)).to_numpy()
    tau_used = C.TAU
    ident = u[u[f"dir_{C.TARGET}"] != 0].copy()
    pool = u[(u[f"dir_{C.TARGET}"] == 0) & (u.atlas_range <= C.CONTROL_MAX_RANGE)].copy()
    feats = lambda df: np.column_stack([df.q_ref.to_numpy(), np.log(df.sd_ref.to_numpy())])
    cal = [C.CALIPER_Q, C.CALIPER_LOGSD]
    def match(draw, ident_df):
        rng = np.random.default_rng(C.MATCH_SEED + draw)
        return mf.caliper_match(feats(ident_df), feats(pool), strata(ident_df), strata(pool), cal, rng, mode="random")
    m0 = match(0, ident)
    if (m0 >= 0).sum() < C.MIN_MATCHED_TOTAL:
        tau_used = C.TAU_FALLBACK
        d, mg = mf.classify_markers(P, t, comp, tau_used)
        u[f"dir_{C.TARGET}"] = d; u[f"margin_{C.TARGET}"] = mg
        ident = u[d != 0].copy()
        pool = u[(d == 0) & (u.atlas_range <= C.CONTROL_MAX_RANGE)].copy()
        m0 = match(0, ident)
    n_ident_all = len(ident)
    ident["control_probe"] = np.where(m0 >= 0, pool.index.to_numpy()[np.maximum(m0, 0)], "")
    locked = ident[m0 >= 0].copy()
    locked["direction"] = np.where(locked[f"dir_{C.TARGET}"] == 1, "hyper", "hypo")
    locked["sign"] = locked[f"dir_{C.TARGET}"].astype(int)
    locked["margin"] = locked[f"margin_{C.TARGET}"]
    keep_cols = ["CpG_chrm", "pos", "cpg_index", "type", "cgi", "e029", "direction", "sign", "margin", "atlas_contrast",
                 "atlas_comparator_mean"] + [f"atlas_{x}" for x in C.LINEAGES] + ["atlas_range", "q_ref", "sd_ref", "control_probe"]
    locked[keep_cols].to_csv(out / "identity_panel.csv")
    ctrl = pool.loc[locked.control_probe].copy()
    ctrl["partner"] = locked.index.to_numpy(); ctrl["partner_sign"] = locked.sign.to_numpy()
    ctrl[["CpG_chrm", "pos", "cpg_index", "type", "cgi", "e029", "partner", "partner_sign", "atlas_contrast"]
         + [f"atlas_{x}" for x in C.LINEAGES] + ["atlas_range", "q_ref", "sd_ref"]].to_csv(out / "control_panel.csv")
    draws, bal = [], []
    for draw in range(C.N_CONTROL_DRAWS):
        mk = m0 if draw == 0 else match(draw, locked)
        idf = ident if draw == 0 else locked
        ok = mk >= 0
        ii = idf[ok]; cc = pool.iloc[mk[ok]]
        draws.append(pd.DataFrame({"draw": draw, "identity_probe": ii.index, "control_probe": cc.index,
                                   "sign": np.where(ii[f"dir_{C.TARGET}"] == 1, 1, -1)}))
        bal.append(dict(draw=draw, n_matched=int(ok.sum()),
                        smd_q=mf.standardized_mean_difference(ii.q_ref, cc.q_ref),
                        smd_logsd=mf.standardized_mean_difference(np.log(ii.sd_ref), np.log(cc.sd_ref)),
                        mean_q_identity=float(ii.q_ref.mean()), mean_q_control=float(cc.q_ref.mean()),
                        mean_sd_identity=float(ii.sd_ref.mean()), mean_sd_control=float(cc.sd_ref.mean()),
                        smd_atlas_monocyte=mf.standardized_mean_difference(ii[f"atlas_{C.TARGET}"], cc[f"atlas_{C.TARGET}"]),
                        exact_strata_identical=bool((np.sort(strata(ii)) == np.sort(strata(cc))).all())))
    # prespecified sensitivity: controls also matched exactly on E029 chromatin state group
    def chrom_group(df):
        g = df.e029.astype(str).str.split("_").str[0]
        return g.map({"6": "Enh", "7": "Enh", "12": "Enh", "1": "TSS", "2": "TSS", "3": "TSS", "4": "Tx", "5": "Tx"}).fillna("Other")
    rng = np.random.default_rng(C.MATCH_SEED + 1000)
    mc = mf.caliper_match(feats(locked), feats(pool), strata(locked) + "|" + chrom_group(locked).to_numpy(),
                          strata(pool) + "|" + chrom_group(pool).to_numpy(), cal, rng, mode="random")
    ok = mc >= 0; ii = locked[ok]; cc = pool.iloc[mc[ok]]
    draws.append(pd.DataFrame({"draw": "chromatin", "identity_probe": ii.index, "control_probe": cc.index,
                               "sign": np.where(ii[f"dir_{C.TARGET}"] == 1, 1, -1)}))
    bal = pd.concat([pd.DataFrame(bal), pd.DataFrame([dict(draw="chromatin", n_matched=int(ok.sum()),
        smd_q=mf.standardized_mean_difference(ii.q_ref, cc.q_ref),
        smd_logsd=mf.standardized_mean_difference(np.log(ii.sd_ref), np.log(cc.sd_ref)),
        mean_q_identity=float(ii.q_ref.mean()), mean_q_control=float(cc.q_ref.mean()),
        mean_sd_identity=float(ii.sd_ref.mean()), mean_sd_control=float(cc.sd_ref.mean()),
        smd_atlas_monocyte=mf.standardized_mean_difference(ii[f"atlas_{C.TARGET}"], cc[f"atlas_{C.TARGET}"]),
        exact_strata_identical=True)])], ignore_index=True)
    bal.to_csv(out / "balance.csv", index=False)
    pd.crosstab(pd.concat([chrom_group(ii).rename("g").to_frame().assign(panel="identity"),
                           chrom_group(cc).rename("g").to_frame().assign(panel="control")]).g,
                pd.concat([pd.Series("identity", index=ii.index), pd.Series("control", index=cc.index)]).to_numpy()
                ).to_csv(out / "context_chromatin_matched.csv")
    pd.concat(draws).to_csv(out / "control_draws.csv", index=False)
    bal = pd.DataFrame(bal)
    # descriptive context balance (not matched): E029 state and CGI in the locked primary panels
    ctx = pd.concat([locked.assign(panel="identity"), ctrl.assign(panel="control")])
    pd.crosstab(ctx.e029.replace("", "unmapped"), ctx.panel).to_csv(out / "context_e029.csv")
    pd.crosstab(ctx["type"].astype(str) + "|" + ctx.cgi, ctx.panel).to_csv(out / "context_strata.csv")

    # ---------------- MESA reference transfer (age-blind): is q closer to the atlas monocyte value?
    closer = (np.abs(locked.q_ref - locked[f"atlas_{C.TARGET}"]) < np.abs(locked.q_ref - locked.atlas_comparator_mean))
    def transfer_row(g):
        return dict(n=len(g), closer_to_atlas_monocyte=float(closer[g.index].mean()), mean_q=float(g.q_ref.mean()),
                    mean_atlas_monocyte=float(g[f"atlas_{C.TARGET}"].mean()),
                    mean_atlas_comparators=float(g.atlas_comparator_mean.mean()),
                    r_q_vs_atlas_monocyte=float(np.corrcoef(g.q_ref, g[f"atlas_{C.TARGET}"])[0, 1]))
    tr = pd.DataFrame({k: transfer_row(g) for k, g in locked.groupby("direction")} | {"all": transfer_row(locked)}).T
    tr.to_csv(out / "mesa_reference_transfer.csv")
    u.drop(columns=["row"]).to_parquet(C.LOYFER_DERIVED / "site_universe.parquet")
    pd.DataFrame(steps).to_csv(out / "probe_filter_steps.csv", index=False)

    mon = lodo[lodo.lineage == C.TARGET]
    retention = float(mon.n_retained.sum() / max(mon.n_selected.sum(), 1))
    man = dict(tau_used=tau_used, n_identity_candidates=int(n_ident_all), n_identity_locked=len(locked),
               n_unmatched=int(n_ident_all - len(locked)),
               by_direction=locked.direction.value_counts().to_dict(), n_control_pool=len(pool),
               lodo_retention_monocyte=retention, lodo_by_donor=mon.to_dict("records"),
               mesa_closer_to_atlas_monocyte=float(closer.mean()),
               balance_primary=bal.iloc[0].to_dict(), smd_q_range=[float(bal.smd_q[:C.N_CONTROL_DRAWS].min()), float(bal.smd_q[:C.N_CONTROL_DRAWS].max())],
               smd_logsd_range=[float(bal.smd_logsd[:C.N_CONTROL_DRAWS].min()), float(bal.smd_logsd[:C.N_CONTROL_DRAWS].max())],
               matched_per_draw=[int(x) for x in bal.n_matched[bal.draw != "chromatin"]],
               chromatin_matched=bal[bal.draw == "chromatin"].iloc[0].to_dict(), atlas_donors=donors,
               constants_sha256=C.constants_hash(),
               files={f: C.sha256(out / f) for f in ["identity_panel.csv", "control_panel.csv", "control_draws.csv"]})
    (out / "panel_manifest.json").write_text(json.dumps(man, indent=2, default=str))
    write_summary(out, man, pd.DataFrame(steps), pd.DataFrame(tau_rows), tr, bal, lodo)
    print(json.dumps({k: v for k, v in man.items() if k not in ("lodo_by_donor", "files")}, indent=1, default=str))
    return 0


def write_summary(out, man, steps, taus, tr, bal, lodo):
    mon = lodo[lodo.lineage == C.TARGET]
    L = ["# Identity-fidelity study — stage 02 marker and control panels", "",
         "Inputs: Loyfer core blood profiles (3 donors x 6 lineages) and age-blind MESA quantities "
         "(probe QC over all eligible donors; mean and SD of the 94 frozen 45–49 reference donors). "
         "No evaluation-donor methylation value was read.", "",
         "## Sites retained at each step", "",
         C.md_table(["step", "filter", "sites", "rule"], steps[["step", "label", "sites", "rule"]].values.tolist()), "",
         "## Monocyte markers (atlas only)", "",
         f"Rule: in every atlas donor, the monocyte fraction differs from each of the five comparator lineages "
         f"(granulocyte, B, NK, CD4 T, CD8 T; equal weights) by at least tau, in one direction. Prespecified tau = {C.TAU}; "
         f"used tau = {man['tau_used']}. Counts at other tau, for information only:", "",
         C.md_table(["tau", "hyper", "hypo"], taus.values.tolist()), "",
         f"- Identity candidates: {man['n_identity_candidates']}; matched and locked: {man['n_identity_locked']} "
         f"({man['by_direction']}); unmatched and dropped: {man['n_unmatched']}.",
         f"- Leave-one-atlas-donor-out: of markers selected on two donors, {100 * man['lodo_retention_monocyte']:.1f}% keep the "
         "monocyte beyond every comparator in the held-out donor.", "",
         C.md_table(["held-out donor", "direction", "selected", "retained", "sign retained"],
                    mon[["held_out_donor", "direction", "n_selected", "n_retained", "n_sign_retained"]].values.tolist()), "",
         "## Matched controls", "",
         f"Pool: non-marker sites with all six atlas lineage means within {C.CONTROL_MAX_RANGE} ({man['n_control_pool']:,} sites). "
         f"Exact strata: Infinium design type x CpG-island relation. Calipers: |Δ reference mean| <= {C.CALIPER_Q}, "
         f"|Δ log reference SD| <= {C.CALIPER_LOGSD}. Random draw among eligible candidates, without replacement; "
         f"{C.N_CONTROL_DRAWS} independent draws (draw 0 is primary).", "",
         f"- Primary draw: SMD(reference mean) = {man['balance_primary']['smd_q']:+.3f}, SMD(log SD) = "
         f"{man['balance_primary']['smd_logsd']:+.3f}; across draws SMD(mean) {man['smd_q_range'][0]:+.3f} to {man['smd_q_range'][1]:+.3f}, "
         f"SMD(log SD) {man['smd_logsd_range'][0]:+.3f} to {man['smd_logsd_range'][1]:+.3f}; matched per draw "
         f"{min(man['matched_per_draw'])}–{max(man['matched_per_draw'])}.",
         "- ChromHMM (E029 monocyte, hg19) states of identity and control sites are tabulated in `context_e029.csv`; "
         "they were not matched in the primary panels: identity sites sit mostly in monocyte enhancer states, controls mostly outside them.",
         f"- Prespecified chromatin-matched sensitivity panel (exact match also on E029 state group: enhancer, TSS/flank, transcribed, other): "
         f"{man['chromatin_matched']['n_matched']} of {man['n_identity_locked']} identity sites matched; SMD(mean) "
         f"{man['chromatin_matched']['smd_q']:+.3f}, SMD(log SD) {man['chromatin_matched']['smd_logsd']:+.3f}.", "",
         "## Platform transfer to the MESA reference (age-blind)", "",
         C.md_table(["panel"] + list(tr.columns), [[i] + [float(x) for x in r] for i, r in zip(tr.index, tr.values)]), "",
         "`closer_to_atlas_monocyte`: share of identity sites whose MESA 45–49 reference mean is closer to the atlas monocyte "
         "value than to the atlas comparator mean."]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
