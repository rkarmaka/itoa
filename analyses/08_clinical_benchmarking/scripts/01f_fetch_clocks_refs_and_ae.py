#!/usr/bin/env python3
"""Stage 1f: Fetch E-MTAB-8956/3161 SDRFs, biolearn & methylCIPHER clock coefficient catalogs,
and search GEO for platform-matched EPIC whole-blood & saliva youthful reference cohorts.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "clinical_validation" / "discovery"
META = D / "candidate_meta"
CLK = ROOT / "data" / "clinical_validation" / "clocks"
CLK.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "ITOA-Clinical-Validation/1.0 (mailto:research@itoa.local)"}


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
    urls = [
        # BioStudies SDRFs (correct HTTPS API path)
        (META / "E-MTAB-8956_sdrf.txt", "https://www.ebi.ac.uk/biostudies/files/E-MTAB-8956/E-MTAB-8956.sdrf.txt"),
        (META / "E-MTAB-3161_sdrf.txt", "https://www.ebi.ac.uk/biostudies/files/E-MTAB-3161/E-MTAB-3161.sdrf.txt"),
        (META / "E-MTAB-12527_filelist.json", "https://www.ebi.ac.uk/biostudies/files/E-MTAB-12527/raw-data_filelist.json"),

        # Biolearn pure-Python clock repository tree & DunedinPACE tree
        (CLK / "biolearn_tree.json", "https://api.github.com/repos/bio-learn/biolearn/git/trees/master?recursive=1"),
        (CLK / "biolearn_main_tree.json", "https://api.github.com/repos/bio-learn/biolearn/git/trees/main?recursive=1"),
        (CLK / "dunedinpace_tree.json", "https://api.github.com/repos/danbelsky/DunedinPACE/git/trees/main?recursive=1"),
        (CLK / "dunedinpace_master.json", "https://api.github.com/repos/danbelsky/DunedinPACE/git/trees/master?recursive=1"),

        # methylCIPHER published plain-text clock CSVs & R code for exact formula verification
        (CLK / "mc_Horvath1_MOESM23.csv", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/data-raw/13059_2013_3156_MOESM23_ESM.csv"),
        (CLK / "mc_Horvath2_SkinBlood.csv", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/data-raw/datSkinClockRecalibratedApril2018.csv"),
        (CLK / "mc_Levine_PhenoAge.csv", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/data-raw/Clock_Levine_513_CpG.csv"),
        (CLK / "mc_YingCausAge.csv", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/data-raw/CausalityAge/YingCausAge.csv"),
        (CLK / "mc_YingDamAge.csv", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/data-raw/CausalityAge/YingDamAge.csv"),
        (CLK / "mc_YingAdaptAge.csv", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/data-raw/CausalityAge/YingAdaptAge.csv"),
        (CLK / "mc_calcHorvath1.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcHorvath1.R"),
        (CLK / "mc_calcHorvath2.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcHorvath2.R"),
        (CLK / "mc_calcHannum.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcHannum.R"),
        (CLK / "mc_calcPhenoAge.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcPhenoAge.R"),
        (CLK / "mc_calcGrimAgeV1.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcGrimAgeV1.R"),
        (CLK / "mc_calcGrimAgeV2.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcGrimAgeV2.R"),
        (CLK / "mc_calcDunedinPoAm38.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcDunedinPoAm38.R"),
        (CLK / "mc_calcZhang2019.R", "https://raw.githubusercontent.com/HigginsChenLab/methylCIPHER/main/R/calcZhang2019.R"),
    ]
    for dest, url in urls:
        ok, n, st = fetch(url, dest)
        print(f"{dest.name:40s} -> {st} ({n} B)", flush=True)

    # Parse E-MTAB-8956 & E-MTAB-3161 SDRFs right away
    for acc in ["E-MTAB-8956", "E-MTAB-3161"]:
        p = META / f"{acc}_sdrf.txt"
        if p.exists() and p.stat().st_size > 100:
            lines = [l for l in p.read_text(errors="ignore").splitlines() if l.strip()]
            hdr = lines[0].split("\t")
            rows = [l.split("\t") for l in lines[1:]]
            seen = {r[0]: r for r in rows}
            print(f"\n=== {acc} SDRF (unique={len(seen)}, rows={len(rows)}) ===", flush=True)
            for i, h in enumerate(hdr):
                if any(h.startswith(px) for px in ("Characteristics[", "Factor Value[")):
                    vals = [r[i] for r in seen.values() if i < len(r)]
                    u = Counter(vals)
                    print(f"  [{i:02d}] {h}: {dict(u.most_common(6)) if len(u)<=8 else f'n_uniq={len(u)} sample={vals[:4]}'}", flush=True)

    # Search GEO for healthy young adult EPIC whole blood & saliva reference cohorts
    ref_queries = {
        "ref_epic_blood": '("Methylation profiling by genome tiling array"[DataSet Type]) AND "Homo sapiens"[Organism] AND "GPL21145"[All Fields] AND "whole blood"[All Fields] AND "healthy"[All Fields] AND "age"[All Fields] AND ("normal"[All Fields] OR "control"[All Fields])',
        "ref_epic_saliva": '("Methylation profiling by genome tiling array"[DataSet Type]) AND "Homo sapiens"[Organism] AND "GPL21145"[All Fields] AND "saliva"[All Fields] AND "age"[All Fields] AND ("healthy"[All Fields] OR "control"[All Fields] OR "normal"[All Fields])',
    }
    for name, q in ref_queries.items():
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "gds", "term": q, "retmax": 40, "retmode": "json"}
        )
        dest = META / f"{name}.json"
        fetch(url, dest)
        j = json.loads(dest.read_text())
        ids = j.get("esearchresult", {}).get("idlist", [])
        print(f"\n=== {name}: total={j.get('esearchresult', {}).get('count')}, fetched={len(ids)} ===", flush=True)
        if ids:
            surl = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode(
                {"db": "gds", "id": ",".join(ids), "retmode": "json"}
            )
            sdest = META / f"{name}_summary.json"
            fetch(surl, sdest)
            sj = json.loads(sdest.read_text()).get("result", {})
            for uid in ids:
                rec = sj.get(uid, {})
                acc = rec.get("accession", "")
                if acc.startswith("GSE"):
                    print(f"  {acc:10s} | n={str(rec.get('n_samples','')):4s} | {rec.get('title','')[:95]}", flush=True)
        time.sleep(0.35)


if __name__ == "__main__":
    main()
