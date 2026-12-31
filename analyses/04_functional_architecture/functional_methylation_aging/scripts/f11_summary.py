"""Stage f11: verdict matrix, sensitivity summary, key numbers (machine-readable sources for the reports).

Outputs (results/): verdict_matrix.csv, sensitivity_summary.csv, alternative_specifications.csv, exclusive_subsets.csv,
secondary_categories.csv, key_numbers.json, dataset_inventory.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

TAGP, TAGM = "paired_normalized_primary", "monocyte_normalized_primary"
METS = {"S2": "S2", "signed_slope": "signed", "L_N_dB": "L_N", "kl_young": "KL"}


def main() -> int:
    F.verify_lock()
    defs = pd.read_csv(F.REF / "category_definitions.csv")
    prim = defs.category[defs.tier == "primary"].tolist()
    T = pd.read_csv(F.RES / "statistical_tests.csv")
    # ---- verdict matrix
    rows = []
    for cat in prim:
        row = dict(category=cat)
        for lab, tag, cell in (("Mono", TAGP, "Monocyte"), ("CD4", TAGP, "CD4"), ("Mono-1003", TAGM, "Monocyte")):
            for met, short in METS.items():
                fam = {"S2": "F1_S2", "L_N_dB": "F2_L_N", "signed_slope": "F3_signed", "kl_young": "F4_KL"}[met]
                t = T[(T.family == f"{fam}|{tag}") & (T.category == cat) & (T.cell_type == cell)]
                if t.empty:
                    row[f"{lab} {short}"] = "n/a"; continue
                r = t.iloc[0]
                row[f"{lab} {short}"] = ("higher" if r.estimate > 0 else "lower") if r.resolved else "unresolved"
        rows.append(row)
    V = pd.DataFrame(rows); V.to_csv(F.RES / "verdict_matrix.csv", index=False)
    # ---- sensitivity reruns
    sens = []
    prim_con = {t: pd.read_csv(F.RES / t / "contrasts.csv") for t in (TAGP, TAGM)}
    for p in sorted(F.RES.glob("*/contrasts.csv")):
        tag = p.parent.name
        if tag in (TAGP, TAGM) or tag.startswith("replication"):
            continue
        cohort = tag.split("_")[0]
        base = prim_con[TAGP if cohort == "paired" else TAGM]
        c = pd.read_csv(p)
        spec = "samesample" if tag.endswith("samesample") else "primary"
        c = c[(c.spec == spec) & c.category.isin(prim) & c.metric.isin(METS)]
        m = c.merge(base[(base.spec == "primary")][["cell_type", "category", "metric", "estimate", "ci_lo", "ci_hi"]],
                    on=["cell_type", "category", "metric"], suffixes=("", "_primary"))
        m["analysis"] = tag
        sens.append(m)
    S = pd.concat(sens, ignore_index=True) if sens else pd.DataFrame()
    if len(S):
        S["excludes0"] = (S.ci_lo > 0) | (S.ci_hi < 0)
        S["primary_excludes0"] = (S.ci_lo_primary > 0) | (S.ci_hi_primary < 0)
        S["same_sign"] = np.sign(S.estimate) == np.sign(S.estimate_primary)
        S["ratio_to_primary"] = S.estimate / S.estimate_primary
        S.to_csv(F.RES / "sensitivity_summary.csv", index=False)
    # ---- alternative matching specifications, alternative annotations, exclusive subsets, secondary categories
    alt, excl, sec = [], [], []
    for tag, c in prim_con.items():
        c = c.copy(); c["analysis"] = tag
        alt.append(c[c.category.isin(prim) & c.spec.isin(["minimal", "context", "tight"]) & c.metric.isin(METS)])
        excl.append(c[c.category.str.startswith(("EXCL_", "ALT")) & (c.spec == "primary") & c.metric.isin(METS)])
        sec.append(c[~c.category.isin(prim) & ~c.category.str.startswith(("EXCL_", "ALT")) & (c.spec == "primary") &
                     c.metric.isin(list(METS) + ["toward_other_lineage", "rel_dispersion_slope", "jensen_gap_slope"])])
    pd.concat(alt).to_csv(F.RES / "alternative_specifications.csv", index=False)
    pd.concat(excl).to_csv(F.RES / "exclusive_and_alternative_annotation.csv", index=False)
    pd.concat(sec).to_csv(F.RES / "secondary_categories.csv", index=False)
    # ---- key numbers
    K = {}
    for tag in (TAGP, TAGM):
        info = json.loads((F.RES / tag / "info.json").read_text())
        K[tag] = dict(n_outcome=info["n_outcome"], n_reference=info["n_reference"], n_boot=info["n_boot"])
        cs = pd.read_csv(F.RES / tag / "categories.csv")
        K[tag]["category_stats"] = cs[cs.category.isin(prim + ["ALL"])].round(8).to_dict(orient="records")
    K["tests_resolved"] = T[T.resolved][["family", "cell_type", "category", "metric", "estimate", "ci_lo", "ci_hi", "p_holm"]] \
        .round(8).to_dict(orient="records")
    mi = pd.read_csv(F.RES / TAGP / "identity_mi.csv")
    K["identity_mi"] = mi[mi.category.isin(["ID_published", "ID_locked", "ID_LI_top5", "ALL"])].round(6).to_dict(orient="records")
    K["synthetic_validation_passed"] = bool(pd.read_csv(F.RES / "synthetic_validation.csv").passed.all())
    (F.RES / "key_numbers.json").write_text(json.dumps(K, indent=1, default=str))
    # ---- markdown tables of the primary contrasts (source for the reports)
    lab = dict(zip(defs.category, defs.category))
    scales = {"S2": (1e6, "S2, 10⁻⁶ (β/decade)²"), "signed_slope": (1e3, "signed slope, 10⁻³ β/decade"),
              "L_N_dB": (1, "L_N slope, dB/decade"), "kl_young": (1e3, "excess-BCE slope, 10⁻³ bits/CpG/decade")}
    md = []
    for met, (sc, unit) in scales.items():
        md.append(f"\n### {unit}: category − matched controls (95% donor CI; * Holm-resolved)\n")
        md.append("| Category | Paired monocyte | Paired CD4 | Monocyte cohort |")
        md.append("|---|---|---|---|")
        fam = {"S2": "F1_S2", "L_N_dB": "F2_L_N", "signed_slope": "F3_signed", "kl_young": "F4_KL"}[met]
        for cat in prim:
            cells = []
            for tag, cell in ((TAGP, "Monocyte"), (TAGP, "CD4"), (TAGM, "Monocyte")):
                t = T[(T.family == f"{fam}|{tag}") & (T.category == cat) & (T.cell_type == cell)]
                if t.empty:
                    cells.append("n/a"); continue
                r = t.iloc[0]
                d = 2 if met == "L_N_dB" else (1 if met == "S2" else 2)
                cells.append(f"{r.estimate * sc:+.{d}f} ({r.ci_lo * sc:+.{d}f}, {r.ci_hi * sc:+.{d}f}){'*' if r.resolved else ''}")
            md.append(f"| {lab[cat]} | " + " | ".join(cells) + " |")
    (F.RES / "primary_contrast_tables.md").write_text("\n".join(md) + "\n")
    # ---- dataset inventory
    inv = pd.read_csv(F.REF / "annotation_inventory.csv")
    inv.to_csv(F.RES / "dataset_inventory.csv", index=False)
    print(V.to_string())
    F.log_run("f11_summary", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
