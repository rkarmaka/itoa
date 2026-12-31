#!/usr/bin/env python3
"""Stage 1: Automated discovery & verification of clinical intervention DNA methylation datasets.

Queries NCBI E-utilities (PubMed, PMC, GEO/GDS), Europe PMC, OpenAlex, CrossRef,
EBI BioStudies/ArrayExpress, Dryad, and GitHub APIs, saving all raw API responses
for full provenance under data/clinical_validation/discovery/.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "clinical_validation" / "discovery"
OUT.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "ITOA-Clinical-Validation/1.0 (mailto:research@itoa.local)",
    "Accept": "*/*",
}


def fetch(url: str, dest: Path, timeout: int = 30) -> dict:
    """Download URL to dest if not cached, returning status dict."""
    if dest.exists() and dest.stat().st_size > 0:
        return {"url": url, "dest": str(dest), "status": "cached", "bytes": dest.stat().st_size}
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return {
                "url": url,
                "final_url": resp.geturl(),
                "dest": str(dest),
                "status": resp.status,
                "bytes": len(data),
            }
    except urllib.error.HTTPError as e:
        return {"url": url, "dest": str(dest), "status": f"HTTP {e.code}", "error": str(e)}
    except Exception as e:
        return {"url": url, "dest": str(dest), "status": "ERROR", "error": str(e)}


def main() -> None:
    log: list[dict] = []

    targets = [
        # A. TranslAGE (Nature Medicine 2026)
        ("translage_pmc_xml.xml",
         "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC13577923&retmode=xml"),
        ("translage_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC13577923&resultType=core&format=json"),
        ("translage_nature.html",
         "https://www.nature.com/articles/s41591-026-04562-9"),
        ("translage_io.html",
         "https://www.translage.io/"),
        ("methylcipher_repo.json",
         "https://api.github.com/repos/HigginsChenLab/methylCIPHER/git/trees/main?recursive=1"),
        ("methylcipher_master.json",
         "https://api.github.com/repos/HigginsChenLab/methylCIPHER/git/trees/master?recursive=1"),
        ("methylcipher_v2_repo.json",
         "https://api.github.com/repos/HigginsChenLab/methylCIPHERv2/git/trees/main?recursive=1"),

        # B. Systematic review (Yi et al. 2026, Exp Gerontol)
        ("yi2026_pubmed.xml",
         "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=42926120&retmode=xml"),
        ("yi2026_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42926120&resultType=core&format=json"),
        ("yi2026_crossref.json",
         "https://api.crossref.org/works/10.1016/j.exger.2026.113367"),
        ("yi2026_openalex.json",
         "https://api.openalex.org/works/https://doi.org/10.1016/j.exger.2026.113367"),

        # C. CALERIE
        ("calerie_github.json",
         "https://api.github.com/repos/CPRyan/CALERIE_Genomic_Data_Resource/git/trees/main?recursive=1"),
        ("calerie_dryad.json",
         "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.pzgmsbcxh"),
        ("calerie_2025_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:%2210.1038/s43587-024-00775-0%22&resultType=core&format=json"),
        ("calerie_2023_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:%2210.1038/s43587-022-00357-y%22&resultType=core&format=json"),

        # D. DIRECT PLUS (E-MTAB-12527)
        ("emtab12527_study.json",
         "https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-12527"),
        ("emtab12527_info.json",
         "https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-12527/info"),
        ("emtab12527_sdrf.txt",
         "https://www.ebi.ac.uk/biostudies/files/E-MTAB-12527/E-MTAB-12527.sdrf.txt"),
        ("emtab12527_idf.txt",
         "https://www.ebi.ac.uk/biostudies/files/E-MTAB-12527/E-MTAB-12527.idf.txt"),

        # E. Fitzgerald (GSE149747)
        ("gse149747_soft.txt",
         "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149747&targ=all&form=text&view=quick"),
        ("fitzgerald_epmc.json",
         "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:%2210.18632/aging.202913%22&resultType=core&format=json"),

        # F. BioStudies & GEO targeted searches for human longitudinal/RCT methylation interventions
        ("biostudies_meth_interventions.json",
         "https://www.ebi.ac.uk/biostudies/api/v1/search?query=%22DNA+methylation%22+%28randomized+OR+intervention+OR+exercise+OR+diet+OR+bariatric+OR+metformin+OR+rapamycin+OR+%22weight+loss%22%29+%22Homo+sapiens%22&pageSize=100"),
    ]

    for fname, url in targets:
        res = fetch(url, OUT / fname)
        log.append(res)
        print(f"{fname:40s} -> {res['status']} ({res.get('bytes', 0)} B)")
        time.sleep(0.25)

    # GEO GDS searches via NCBI E-utilities
    geo_queries = {
        "geo_rct_diet_exercise": '("methylation profiling by array"[DataSet Type] AND "Homo sapiens"[Organism]) AND ("randomized"[All Fields] OR "intervention"[All Fields] OR "clinical trial"[All Fields]) AND ("diet"[All Fields] OR "exercise"[All Fields] OR "caloric restriction"[All Fields] OR "weight loss"[All Fields] OR "lifestyle"[All Fields] OR "Mediterranean"[All Fields])',
        "geo_drugs_supplements": '("methylation profiling by array"[DataSet Type] AND "Homo sapiens"[Organism]) AND ("metformin"[All Fields] OR "rapamycin"[All Fields] OR "sirolimus"[All Fields] OR "vitamin D"[All Fields] OR "omega-3"[All Fields] OR "folic acid"[All Fields] OR "resveratrol"[All Fields] OR "NMN"[All Fields] OR "nicotinamide"[All Fields] OR "senolytic"[All Fields] OR "dasatinib"[All Fields] OR "quercetin"[All Fields])',
        "geo_bariatric_metabolic": '("methylation profiling by array"[DataSet Type] AND "Homo sapiens"[Organism]) AND ("bariatric"[All Fields] OR "gastric bypass"[All Fields] OR "sleeve gastrectomy"[All Fields] OR "hyperbaric"[All Fields] OR "fasting"[All Fields] OR "ketogenic"[All Fields])',
        "geo_clock_interventions": '("methylation profiling by array"[DataSet Type] AND "Homo sapiens"[Organism]) AND ("epigenetic clock"[All Fields] OR "epigenetic age"[All Fields] OR "biological age"[All Fields] OR "Horvath"[All Fields] OR "GrimAge"[All Fields] OR "DunedinPACE"[All Fields]) AND ("baseline"[All Fields] OR "longitudinal"[All Fields] OR "follow-up"[All Fields] OR "intervention"[All Fields])',
    }

    all_gds_ids: list[str] = []
    for name, q in geo_queries.items():
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "gds", "term": q, "retmax": 200, "retmode": "json"})
        )
        res = fetch(url, OUT / f"{name}.json")
        log.append(res)
        print(f"{name:40s} -> {res['status']}")
        if (OUT / f"{name}.json").exists():
            j = json.loads((OUT / f"{name}.json").read_text())
            ids = j.get("esearchresult", {}).get("idlist", [])
            print(f"   found {j.get('esearchresult', {}).get('count', 0)} total, fetched {len(ids)} IDs")
            all_gds_ids.extend(ids)
        time.sleep(0.35)

    # Deduplicate and fetch GDS summaries in batches of 100
    uniq_ids = sorted(set(all_gds_ids))
    print(f"Total unique GEO GDS/GSE IDs to summarize: {len(uniq_ids)}")
    summaries = {}
    for i in range(0, len(uniq_ids), 100):
        batch = uniq_ids[i : i + 100]
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
            + urllib.parse.urlencode({"db": "gds", "id": ",".join(batch), "retmode": "json"})
        )
        dest = OUT / f"geo_esummary_{i}.json"
        res = fetch(url, dest)
        log.append(res)
        if dest.exists():
            j = json.loads(dest.read_text()).get("result", {})
            for uid in batch:
                if uid in j:
                    summaries[uid] = j[uid]
        time.sleep(0.35)

    (OUT / "geo_summaries_merged.json").write_text(json.dumps(summaries, indent=2))
    (OUT / "fetch_log.json").write_text(json.dumps(log, indent=2))
    print(f"Saved {len(summaries)} GEO summaries to {OUT / 'geo_summaries_merged.json'}")


if __name__ == "__main__":
    main()
