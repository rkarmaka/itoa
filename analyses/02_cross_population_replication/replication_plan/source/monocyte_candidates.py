"""Power for monocyte cohorts outside tier A, from the sample metadata in their GEO series-matrix headers.

Planning only: reads metadata (age, group, sex), never methylation values, and writes aggregates (no per-sample
rows). The power mathematics is imported from build_replication_plan.py in this folder, so the numbers are on the
same scale as power.csv.

The headers are not kept in the repository (they list per-sample ages). To reproduce, stream each header into a
folder outside the repository, stopping where the data table begins, for example:

    curl -s https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201752/matrix/GSE201752_series_matrix.txt.gz \
        | gzip -dc | sed '/^!series_matrix_table_begin/q' > HEADERS/GSE201752_header.txt

for GSE120610, GSE134429, GSE201752, GSE270223, GSE273166 and GSE324619, then run

    .venv/bin/python -I docs/replication_plan/source/monocyte_candidates.py --headers HEADERS \
        --plan docs/replication_plan --out docs/replication_plan
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("brp", HERE / "build_replication_plan.py")
brp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(brp)

REF_FREE = ("dir_rate", "spread", "spread_prc2")


def read_header(path: Path) -> list[dict]:
    """Per-sample characteristics from a series-matrix header (I/O only)."""
    rows: dict[str, list[list[str]]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = line.rstrip("\n").split("\t")
                rows.setdefault(parts[0], []).append([v.strip('"') for v in parts[1:]])
    titles = rows["!Sample_title"][0]
    samples = [dict(title=t) for t in titles]
    for vals in rows.get("!Sample_characteristics_ch1", []):
        for s, v in zip(samples, vals):
            if ":" in v:
                k, x = v.split(":", 1)
                s[k.strip().lower()] = x.strip()
    return samples


def age(s: dict) -> float | None:
    x = s.get("age", "")
    return float(x) if re.fullmatch(r"\d+(\.\d+)?", x) else None


def first_per_donor(samples: list[dict]) -> list[dict]:
    """GSE134429 repeats some RA donors as '<id>.2' (a later visit); keep the first sample of each donor."""
    keep: dict[str, dict] = {}
    for s in samples:
        donor = re.sub(r"\.\d+$", "", s["title"])
        if donor not in keep or not s["title"].endswith(".2"):
            keep[donor] = s
    return list(keep.values())


def designs(headers: Path):
    h = {acc: read_header(headers / f"{acc}_header.txt") for acc in
         ("GSE120610", "GSE134429", "GSE201752", "GSE270223", "GSE273166", "GSE324619")}
    gse134429 = first_per_donor(h["GSE134429"])
    return [
        ("GSE120610", "all (men aged 20-50)", h["GSE120610"]),
        ("GSE324619", "all (men aged 20-51; WGBS matrices)", h["GSE324619"]),
        ("GSE273166", "non-diabetic", [s for s in h["GSE273166"] if s["sample_group"] == "non-diabetic"]),
        ("GSE273166", "all (diabetes status as covariate)", h["GSE273166"]),
        ("GSE134429", "healthy donors", [s for s in gse134429 if s["donor"] == "HD"]),
        ("GSE134429", "all donors (RA as covariate)", gse134429),
        ("GSE201752", "healthy donors", [s for s in h["GSE201752"] if s["classification"] == "HD"]),
        ("GSE201752", "all (GCA status as covariate)", h["GSE201752"]),
        ("GSE270223", "all", h["GSE270223"]),
    ]


def z_needed(df: int) -> float:
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if brp.power_t(mid, df) < brp.TARGET_POWER else (lo, mid)
    return hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headers", type=Path, required=True, help="folder of <accession>_header.txt files")
    ap.add_argument("--plan", type=Path, required=True, help="docs/replication_plan (estimands.csv, power.csv)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    est = list(csv.DictReader(open(args.plan / "estimands.csv", newline="")))
    basis = {r["basis"]: float(r["basis_information"]) for r in est}

    design_rows, power_rows = [], []
    for ds, grp, samples in designs(args.headers):
        ages = sorted(a for a in (age(s) for s in samples) if a is not None)
        row = dict(dataset=ds, group=grp, n_samples=len(samples), n_with_age=len(ages))
        if len(ages) < 2:
            design_rows.append(dict(row, note="no age in the GEO characteristics"))
            continue
        ref, ev = brp.split_reference([(i, a) for i, a in enumerate(ages)])
        window = [a for a in ages if a >= brp.MESA_WINDOW_MIN]
        info_ev = brp.information(ev)
        dev = ((np.asarray(ev, dtype=np.float64) - np.mean(ev)) / 10.0) ** 2
        old = np.asarray(ev, dtype=np.float64) >= 45
        row.update(age_min=ages[0], age_median=float(np.median(ages)), age_max=ages[-1],
                   n_lt45=sum(a < 45 for a in ages), n_45_54=sum(45 <= a < 55 for a in ages),
                   n_55_64=sum(55 <= a < 65 for a in ages), n_65_74=sum(65 <= a < 75 for a in ages),
                   n_75plus=sum(a >= 75 for a in ages), n_ref=len(ref), ref_age_max=max(ref) if ref else "",
                   n_eval=len(ev), R_reference_based=round(info_ev / basis["mesa_mono_band"], 4),
                   share_info_from_eval_45plus=round(float(dev[old].sum() / dev.sum()), 2) if dev.sum() else "",
                   n_55plus=len(window),
                   R_reference_free=round(brp.information(window) / basis["mesa_women_slope"], 4)
                   if len(window) >= 10 else "", note="")
        design_rows.append(row)
        for e in est:
            rf = e["estimand"] in REF_FREE
            used = window if rf else ev
            if (rf and len(window) < 10) or len(used) < 6:
                continue
            ratio = brp.information(used) / basis[e["basis"]]
            df = len(used) - brp.DESIGN_PARAMS
            z = abs(float(e["z_mesa"]))
            out = dict(dataset=ds, group=grp, estimand=e["estimand"], claim=e["claim"],
                       reference_free=rf, n_used=len(used), info_ratio=round(ratio, 4))
            for k in brp.KAPPAS:
                out[f"power_k{k}"] = round(brp.power_t(z * math.sqrt(ratio) / k, df), 3)
                out[f"mde_ratio_k{k}"] = round(brp.mde_ratio(ratio, z, k, df), 2)
            power_rows.append(out)

    # Pooled reference-free (MESA-window) information, fixed-effect: each cohort keeps its own intercept and
    # covariates, and disease enters as a covariate where present. Tier A members come from power.csv.
    tier_a = {(r["design"], r["estimand"]): r for r in csv.DictReader(open(args.plan / "power.csv", newline=""))}
    pm = {(r["dataset"], r["group"], r["estimand"]): r for r in power_rows}
    gse131989 = "GSE131989|CD14 monocytes|"
    pools = {
        "GSE201752 + GSE134429 (neither used before)": [("GSE201752", "all (GCA status as covariate)"),
                                                         ("GSE134429", "all donors (RA as covariate)")],
        "GSE201752 + GSE134429 + GSE131989 CD14": [("GSE201752", "all (GCA status as covariate)"),
                                                   ("GSE134429", "all donors (RA as covariate)"),
                                                   ("tier A", gse131989 + "all (RA as covariate)")],
        "healthy donors only: GSE201752 + GSE131989 controls": [("GSE201752", "healthy donors"),
                                                                ("tier A", gse131989 + "controls only")],
    }
    pool_rows = []
    for name, members in pools.items():
        for e in REF_FREE:
            rows = [tier_a.get((g, e)) if d == "tier A" else pm.get((d, g, e)) for d, g in members]
            R = sum(float(r["info_ratio"]) for r in rows)
            n = sum(int(r["n_used"]) for r in rows)
            z = abs(float(next(r["z_mesa"] for r in est if r["estimand"] == e)))
            zn = z_needed(n - brp.DESIGN_PARAMS * len(members))
            pool_rows.append(dict(pool=name, estimand=e, n_55plus=n, info_ratio=round(R, 4),
                                  mde_ratio_k1=round(zn / (z * math.sqrt(R)), 2),
                                  mde_ratio_k1_5=round(1.5 * zn / (z * math.sqrt(R)), 2)))

    for path, rows in (("monocyte_designs.csv", design_rows), ("monocyte_power.csv", power_rows),
                       ("monocyte_pooled_window.csv", pool_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(args.out / path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    for r in pool_rows:
        print(r)


if __name__ == "__main__":
    main()
