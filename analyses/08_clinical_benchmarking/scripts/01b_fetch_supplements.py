#!/usr/bin/env python3
"""Stage 1b: Fetch TranslAGE supplementary Excel catalogs, Yi et al. 2026 full text,
CALERIE Dryad file listing, Fitzgerald & DIRECT PLUS papers, and expanded GEO search
(including 'Methylation profiling by genome tiling array').
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "clinical_validation" / "discovery"
OUT.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "*/*",
}


def fetch(url: str, dest: Path, timeout: int = 45) -> dict:
    if dest.exists() and dest.stat().st_size > 0:
        return {"url": url, "dest": str(dest), "status": "cached", "bytes": dest.stat().st_size}
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return {"url": url, "dest": str(dest), "status": resp.status, "bytes": len(data)}
    except urllib.error.HTTPError as e:
        return {"url": url, "dest": str(dest), "status": f"HTTP {e.code}", "error": str(e)}
    except Exception as e:
        return {"url": url, "dest": str(dest), "status": "ERROR", "error": str(e)}


def main() -> None:
    targets = [
        # TranslAGE supplementary tables
        ("translage_MOESM3_glossary.xlsx",
         "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04562-9/MediaObjects/41591_2026_4562_MOESM3_ESM.xlsx"),
        ("translage_MOESM4_supp_table1_catalog.xlsx",
         "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04562-9/MediaObjects/41591_2026_4562_MOESM4_ESM.xlsx"),
        ("translage_MOESM7_supp_table4_responses.xlsx",
         "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04562-9/MediaObjects/41591_2026_4562_MOESM7_ESM.xlsx"),
        ("translage_MOESM16_supp_table13_covariates.xlsx",
         "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04562-9/MediaObjects/41591_2026_4562_MOESM16_ESM.xlsx"),

        # Yi et al. 2026 (try Europe PMC fulltext XML, ScienceDirect HTML, Elsevier TDM, PMC)
        ("yi2026_epmc_fulltext.xml",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/42926120/fullTextXML"),
        ("yi2026_epmc_doi.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:%2210.1016/j.exger.2026.113367%22&resultType=core&format=json"),
        ("yi2026_unpaywall.json",
         "https://api.unpaywall.org/v2/10.1016/j.exger.2026.113367?email=research@itoa.local"),

        # CALERIE Dryad files list + GitHub README
        ("calerie_dryad_files.json",
         "https://datadryad.org/api/v2/versions/325654/files"),
        ("calerie_github_readme.md",
         "https://raw.githubusercontent.com/CPRyan/CALERIE_Genomic_Data_Resource/main/README.md"),

        # Fitzgerald second paper (PMID 42694151) + first paper PMC XML
        ("fitzgerald_pmid42694151.xml",
         "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=42694151&retmode=xml"),
        ("fitzgerald_pmid33844651_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:33844651&resultType=core&format=json"),
        ("fitzgerald_pmid42694151_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42694151&resultType=core&format=json"),

        # DIRECT PLUS papers (search Europe PMC for E-MTAB-12527 and DIRECT PLUS DNA methylation)
        ("directplus_epmc_search.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22E-MTAB-12527%22+OR+%28%22DIRECT+PLUS%22+AND+%22methylation%22%29&resultType=core&format=json"),

        # E-MTAB-12527 BioStudies files table
        ("emtab12527_files_json.json",
         "https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-12527/info"),
    ]

    for fname, url in targets:
        res = fetch(url, OUT / fname)
        print(f"{fname:48s} -> {res['status']} ({res.get('bytes', 0)} B)")
        time.sleep(0.25)

    # Expanded GEO search using correct DataSet Type for 450K/EPIC arrays!
    dtype = '("Methylation profiling by genome tiling array"[DataSet Type] OR "Methylation profiling by array"[DataSet Type]) AND "Homo sapiens"[Organism]'
    geo_queries = {
        "geo2_rct_lifestyle": f'{dtype} AND ("randomized"[All Fields] OR "clinical trial"[All Fields] OR "intervention"[All Fields]) AND ("diet"[All Fields] OR "exercise"[All Fields] OR "caloric restriction"[All Fields] OR "weight loss"[All Fields] OR "lifestyle"[All Fields] OR "Mediterranean"[All Fields] OR "fasting"[All Fields])',
        "geo2_drugs_suppl": f'{dtype} AND ("randomized"[All Fields] OR "clinical trial"[All Fields] OR "intervention"[All Fields] OR "placebo"[All Fields]) AND ("metformin"[All Fields] OR "rapamycin"[All Fields] OR "vitamin D"[All Fields] OR "omega-3"[All Fields] OR "folic acid"[All Fields] OR "resveratrol"[All Fields] OR "senolytic"[All Fields] OR "statin"[All Fields] OR "polyphenol"[All Fields])',
        "geo2_bariatric_surgery": f'{dtype} AND ("bariatric"[All Fields] OR "gastric bypass"[All Fields] OR "sleeve gastrectomy"[All Fields] OR "Roux-en-Y"[All Fields])',
        "geo2_epigenetic_clock_trial": f'{dtype} AND ("epigenetic clock"[All Fields] OR "epigenetic age"[All Fields] OR "biological age"[All Fields] OR "Horvath"[All Fields] OR "GrimAge"[All Fields] OR "DunedinPACE"[All Fields]) AND ("intervention"[All Fields] OR "trial"[All Fields] OR "randomized"[All Fields] OR "treatment"[All Fields] OR "exercise"[All Fields] OR "diet"[All Fields])',
        "geo2_longitudinal_clinical": f'{dtype} AND ("longitudinal"[All Fields] OR "baseline"[All Fields]) AND ("follow-up"[All Fields] OR "post-intervention"[All Fields] OR "weeks"[All Fields] OR "months"[All Fields]) AND ("BMI"[All Fields] OR "insulin"[All Fields] OR "glucose"[All Fields] OR "HbA1c"[All Fields] OR "cholesterol"[All Fields] OR "blood pressure"[All Fields] OR "HOMA-IR"[All Fields])',
    }

    all_ids: list[str] = []
    for name, q in geo_queries.items():
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "gds", "term": q, "retmax": 250, "retmode": "json"})
        )
        dest = OUT / f"{name}.json"
        res = fetch(url, dest)
        if dest.exists():
            j = json.loads(dest.read_text())
            ids = j.get("esearchresult", {}).get("idlist", [])
            print(f"{name:35s} -> total={j.get('esearchresult', {}).get('count', 0)}, fetched={len(ids)}")
            all_ids.extend(ids)
        time.sleep(0.35)

    uniq_ids = sorted(set(all_ids))
    print(f"Total unique expanded GEO IDs: {len(uniq_ids)}")
    summaries = {}
    for i in range(0, len(uniq_ids), 100):
        batch = uniq_ids[i : i + 100]
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
            + urllib.parse.urlencode({"db": "gds", "id": ",".join(batch), "retmode": "json"})
        )
        dest = OUT / f"geo2_esummary_{i}.json"
        fetch(url, dest)
        if dest.exists():
            j = json.loads(dest.read_text()).get("result", {})
            for uid in batch:
                if uid in j:
                    summaries[uid] = j[uid]
        time.sleep(0.35)
    (OUT / "geo2_summaries_merged.json").write_text(json.dumps(summaries, indent=2))
    print(f"Saved {len(summaries)} expanded GEO summaries.")


if __name__ == "__main__":
    main()
