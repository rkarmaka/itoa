"""Identity-fidelity study, stage 07: deconvolution panel and the composition sensitivity lock.

Age- and outcome-blind. The panel holds atlas markers of the five non-monocyte lineages (same
rule as the identity panel), minus every scoring CpG (identity candidates, controls of all draws,
chromatin-matched controls) and minus every site within +/- WINDOW_BP of one. The lock fixes the
estimator, validation criteria, models, bootstrap and interpretation before stage 08 runs.
Writes results/identity_fidelity/07_composition_lock/{deconvolution_panel.csv, lock.json, lock.md}.
Usage: .venv/bin/python -I analyses/identity_fidelity/07_composition_lock.py [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import sensitivity_common as S  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def near_any(sites: pd.DataFrame, anchors: pd.DataFrame, window: int) -> np.ndarray:
    out = np.zeros(len(sites), bool)
    pos = sites.pos.to_numpy(); chrom = sites.CpG_chrm.to_numpy()
    for c in np.unique(chrom):
        sel = np.flatnonzero(chrom == c)
        a = np.sort(anchors.pos[anchors.CpG_chrm == c].to_numpy())
        if not len(a):
            continue
        i = np.searchsorted(a, pos[sel])
        for j in (i - 1, i):
            ok = (j >= 0) & (j < len(a))
            out[sel[ok]] |= np.abs(a[j[ok]] - pos[sel][ok]) <= window
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    if (S.COMP_SENS / "results.json").exists():
        raise SystemExit("Sensitivity results already exist; a lock written now would not precede them.")
    out = C.prepare(S.COMP_LOCK, a.overwrite)
    u = pd.read_parquet(C.LOYFER_DERIVED / "site_universe.parquet")
    draws = pd.read_csv(C.PANEL / "control_draws.csv")
    scoring = pd.Index(sorted(set(draws.identity_probe) | set(draws.control_probe) | set(u.index[u[f"dir_{C.TARGET}"] != 0])))
    anchors = u.loc[scoring, ["CpG_chrm", "pos"]]
    marker = (u[[f"dir_{x}" for x in S.DECONV_LINEAGES]] != 0).any(axis=1)
    steps = [dict(step="non-monocyte lineage markers (tau 0.30, all 3 atlas donors)", sites=int(marker.sum()))]
    m = u[marker & ~u.index.isin(scoring)]
    steps.append(dict(step="minus scoring CpGs", sites=len(m)))
    m = m[~near_any(m, anchors, S.WINDOW_BP)]
    steps.append(dict(step=f"minus sites within {S.WINDOW_BP} bp of a scoring CpG", sites=len(m)))
    cols = ["CpG_chrm", "pos", "cpg_index", "type", "cgi", f"atlas_{C.TARGET}"] + [f"atlas_{x}" for x in S.DECONV_LINEAGES] \
        + [f"dir_{x}" for x in S.DECONV_LINEAGES]
    panel = m[cols].copy()
    for x in S.DECONV_LINEAGES:
        panel[f"contrast_{x}"] = panel[f"atlas_{x}"] - panel[f"atlas_{C.TARGET}"]
    panel.to_csv(out / "deconvolution_panel.csv")
    A = panel[[f"contrast_{x}" for x in S.DECONV_LINEAGES]].to_numpy()
    per_lineage = {x: int((panel[f"dir_{x}"] != 0).sum()) for x in S.DECONV_LINEAGES}
    hashed = [out / "deconvolution_panel.csv", C.LOCK / "lock.json", C.AGE / "donor_outcomes.csv",
              C.AGE / "posthoc_outlier_donors.csv", C.AUDIT / "mesa_donors.csv", C.MESA_SPLIT,
              Path(__file__).resolve().parent / "sensitivity_common.py"]
    lock = dict(
        written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        purpose="sensitivity of the signed atlas-contrast slope to an estimated non-monocyte contribution; original lock unchanged",
        original_lock_written=json.loads((C.LOCK / "lock.json").read_text())["written_utc"],
        panel=dict(steps=steps, sites=len(panel), per_lineage_markers=per_lineage, contrast_condition_number=float(np.linalg.cond(A)),
                   scoring_cpgs_excluded=len(scoring), window_bp=S.WINDOW_BP),
        constants=S.constants(), constants_sha256=S.constants_hash(),
        order=["08 validation: simulated mixtures (Roy EPIC, Loyfer held-out donor) and MESA score agreement; no age, no outcome "
               "except the descriptive check of the 38 unusual profiles",
               "09 sensitivity fits only if every validation gate passes"],
        files={str(p.relative_to(C.REPO)): C.sha256(p) for p in hashed})
    (out / "lock.json").write_text(json.dumps(lock, indent=2, default=str))
    L = ["# Composition sensitivity lock (stage 07)", "",
         f"Written {lock['written_utc']}, before composition was estimated in any MESA donor. The original lock "
         f"({lock['original_lock_written']}) and the primary results are unchanged.", "",
         "## Deconvolution panel", "",
         C.md_table(["step", "sites"], [[s["step"], s["sites"]] for s in steps]), "",
         f"Markers per lineage: {per_lineage}; condition number of the contrast matrix {lock['panel']['contrast_condition_number']:.2f}.", "",
         f"## Estimator\n\n{S.ESTIMATOR}.", "",
         "## Validation gates (all must pass before adjustment)", "",
         f"1. Simulated mixtures of a donor's own monocyte profile with its naive B, naive CD4 T or NK profile (Roy EPIC; "
         f"reference = other donors' monocytes) at fractions {S.SIM_FRACTIONS}: pooled Spearman(T, f) >= {S.VALID['sim_spearman_min']}, "
         f"recovery slope >= {S.VALID['sim_slope_min']}, mean T increasing over the grid for every mixing lineage.",
         "2. Same, within the Loyfer atlas with one donor held out (estimator from the other two; adds granulocyte and CD8 T).",
         f"3. MESA evaluation donors: Spearman rho >= {S.VALID['score_rho_min']} between estimate and expression score in at least "
         f"{S.VALID['score_pairs_min']} of 4 pairs (B-bcell, CD4+CD8 T-tcell, NK-nkcell, granulocyte-neutro).",
         "Descriptive, not a gate: where the 38 donors with D_id > 3x the median fall in the distribution of T.", "",
         "## Models (same 1,106 donors; recorded age per decade; racegendersite and chip fixed effects in all)", "",
         "- no composition adjustment; original expression scores (= primary); estimated contributions (5 lineages) instead of scores.",
         f"- Outcomes: S_id (focus), S_diff, S_control. Paired donor bootstrap, {S.N_BOOT} replicates, seed {S.BOOT_SEED}: the same "
         "resampled donors for every model; intervals for each slope and for each change in slope. The 38 unusual donors stay in.", "",
         "## Interpretation, fixed in advance", ""] + [f"- **{k}**: {v}" for k, v in S.INTERPRETATION.items()]
    (out / "lock.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
