#!/usr/bin/env python3
"""Stage 1g: Download official published clock coefficient tables & deconvolution panels from biolearn,
and check candidate platform-matched EPIC youthful reference cohorts (whole blood & saliva).
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLK = ROOT / "data" / "clinical_validation" / "clocks" / "biolearn"
META = ROOT / "data" / "clinical_validation" / "discovery" / "candidate_meta"
CLK.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "ITOA-Clinical-Validation/1.0"}
BASE = "https://raw.githubusercontent.com/bio-learn/biolearn/master/"


def fetch(url: str, dest: Path, timeout: int = 30) -> tuple[bool, int, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, dest.stat().st_size, "cached"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True, len(data), str(resp.status)
    except Exception as e:
        return False, 0, str(e)


def main() -> None:
    biolearn_files = [
        "biolearn/data/Horvath1.csv",
        "biolearn/data/Hannum.csv",
        "biolearn/data/Horvath2.csv",
        "biolearn/data/PhenoAge.csv",
        "biolearn/data/GrimAgeV1.csv",
        "biolearn/data/GrimAgeV2.csv",
        "biolearn/data/DunedinPACE.csv",
        "biolearn/data/DunedinPACE_Gold_Means.csv",
        "biolearn/data/DunedinPoAm38.csv",
        "biolearn/data/DNAmTL.csv",
        "biolearn/data/Zhang2019.csv",
        "biolearn/data/EpiTOC2.csv",
        "biolearn/data/YingCausAge.csv",
        "biolearn/data/YingDamAge.csv",
        "biolearn/data/YingAdaptAge.csv",
        "biolearn/data/StocH.csv",
        "biolearn/data/StocP.csv",
        "biolearn/data/StocZ.csv",
        "biolearn/data/EPIC_salas_18_reference.csv",
        "biolearn/data/450K_reinius_12_reference.csv",
        "biolearn/data/twelve_cell_deconv.csv",
        "biolearn/data/biolearn_averages_450k.csv",
        "biolearn/data/sesame_450k_median.csv",
        "biolearn/dunedin_pace.py",
        "biolearn/model.py",
        "biolearn/model_gallery.py",
        "biolearn/test/data/example_metadata.csv",
        "biolearn/test/data/example_methylation_part0.csv",
        "biolearn/test/data/expected_model_outputs/Horvathv1.csv",
        "biolearn/test/data/expected_model_outputs/Hannum.csv",
        "biolearn/test/data/expected_model_outputs/Horvathv2.csv",
        "biolearn/test/data/expected_model_outputs/PhenoAge.csv",
        "biolearn/test/data/expected_model_outputs/GrimAgeV1.csv",
        "biolearn/test/data/expected_model_outputs/GrimAgeV2.csv",
        "biolearn/test/data/expected_model_outputs/DunedinPACE.csv",
        "biolearn/test/data/expected_model_outputs/DeconvoluteBloodEPIC.csv",
        "biolearn/test/data/expected_model_outputs/DeconvoluteBlood450K.csv",
    ]
    for rel in biolearn_files:
        ok, n, st = fetch(BASE + rel, CLK / rel)
        print(f"BIOLEARN {Path(rel).name:35s} -> {st} ({n} B)", flush=True)

    # Check candidate platform-matched EPIC youthful reference cohorts (whole blood & saliva)
    ref_candidates = [
        # EPIC whole blood candidates
        "GSE147740", "GSE149318", "GSE152026", "GSE246337", "GSE132203", "GSE157131",
        # EPIC saliva candidates
        "GSE111223", "GSE130153", "GSE150643", "GSE214901",
    ]
    print("\n=== CANDIDATE EPIC REFERENCE COHORTS ===", flush=True)
    for acc in ref_candidates:
        ps = META / f"ref_{acc}_self.txt"
        pg = META / f"ref_{acc}_gsm.txt"
        ok1, _, _ = fetch(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=brief", ps, 18)
        ok2, _, _ = fetch(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=gsm&form=text&view=brief", pg, 22)
        if not ok1:
            print(f"  {acc}: fetch failed", flush=True)
            continue
        ts = ps.read_text(errors="ignore")
        tg = pg.read_text(errors="ignore") if pg.exists() else ""
        title = re.findall(r"^!Series_title = (.+)$", ts, re.M)
        gpl = re.findall(r"^!Series_platform_id = (.+)$", ts, re.M)
        supp = [Path(u.strip()).name for u in re.findall(r"^!Series_supplementary_file = (.+)$", ts, re.M)]
        samples = tg.split("^SAMPLE = ")[1:]
        ckeys = Counter()
        ages = []
        for s in samples:
            for c in re.findall(r"^!Sample_characteristics_ch1 = (.+)$", s, re.M):
                if ":" in c:
                    k, v = c.split(":", 1)
                    ckeys[k.strip()] += 1
                    if "age" in k.lower():
                        m = re.search(r"(\d+(?:\.\d+)?)", v)
                        if m:
                            ages.append(float(m.group(1)))
        age_s = f"[{min(ages):.0f}-{max(ages):.0f}, n<=35={sum(a<=35 for a in ages)}]" if ages else "no-age"
        print(f"  {acc:10s} | n={len(samples):4d} | GPL={';'.join(g.strip() for g in gpl):10s} | age={age_s:22s} | supp={supp[:2]} | {title[0].strip()[:60] if title else ''}", flush=True)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
