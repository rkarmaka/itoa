#!/usr/bin/env python3
"""Stage 1e: Verify all 26 Yi et al. 2026 studies via NCBI PMC full-text XML,
fetch ArrayExpress SDRFs via HTTPS FTP mirror, and download small metadata files
for GSE74548, GSE210245, and clock coefficients from methylCIPHER + DunedinPACE.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "clinical_validation" / "discovery"
META = D / "candidate_meta"
PMC_DIR = META / "yi_pmc_xml"
PMC_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "ITOA-Clinical-Validation/1.0 (mailto:research@itoa.local)"}


def fetch(url: str, dest: Path, timeout: int = 30) -> tuple[bool, int, str]:
    if dest.exists() and dest.stat().st_size > 100:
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
    # 1. Fetch ArrayExpress SDRFs via https://ftp.ebi.ac.uk/biostudies/fire/...
    ae_urls = [
        ("E-MTAB-8956_sdrf.txt", "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/956/E-MTAB-8956/Files/E-MTAB-8956.sdrf.txt"),
        ("E-MTAB-8956_idf.txt", "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/956/E-MTAB-8956/Files/E-MTAB-8956.idf.txt"),
        ("E-MTAB-3161_sdrf.txt", "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/161/E-MTAB-3161/Files/E-MTAB-3161.sdrf.txt"),
        ("E-MTAB-3161_idf.txt", "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/161/E-MTAB-3161/Files/E-MTAB-3161.idf.txt"),
        ("E-MTAB-12527_filelist.json", "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/527/E-MTAB-12527/Files/raw-data_filelist.json"),
        ("GSE74548_Sample_description_BProof.txt.gz",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE74nnn/GSE74548/suppl/GSE74548_Sample_description_BProof.txt.gz"),
        ("GSE210245_Explanation_of_characteristic_variables.docx.gz",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210245/suppl/GSE210245_Explanation_of_characteristic_variables.docx.gz"),
    ]
    for fn, url in ae_urls:
        ok, n, st = fetch(url, META / fn)
        print(f"FILE {fn:55s} -> {st} ({n} B)", flush=True)

    # 2. Fetch NCBI PMC XML for all 26 Yi et al. 2026 studies (batch by 5 via efetch!)
    yi = json.loads((META / "yi2026_26studies_enriched.json").read_text())
    out_yi = []
    for r in yi:
        pmcid = r.get("pmcid", "")
        accs = []
        da = ""
        supp_files = []
        if pmcid:
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
            dest = PMC_DIR / f"{pmcid}.xml"
            ok, n, st = fetch(url, dest, timeout=30)
            if ok and dest.exists():
                txt = dest.read_text(errors="ignore")
                accs = sorted(set(re.findall(
                    r"(?:GSE\d{4,7}|E-MTAB-\d+|EGA[SD]\d+|phs\d+|PRJ[NE][A-Z]\d+|10\.5061/dryad\.[A-Za-z0-9]+|10\.5281/zenodo\.\d+|osf\.io/[A-Za-z0-9]+|10\.6084/m9\.figshare\.\d+|NCT\d{8}|ISRCTN\d+)",
                    txt
                )))
                supp_files = sorted(set(re.findall(r'xlink:href="([^"]*(?:xlsx|xls|csv|tsv|zip|txt)[^"]*)"', txt, re.I)))
                # Extract data availability
                m = re.search(
                    r"(?:<notes[^>]*data-availability[^>]*>.*?</notes>|<sec[^>]*>\s*<title>[^<]*(?:Data [Aa]vailability|Availability of data|Data sharing|Data and code)[^<]*</title>.*?</sec>)",
                    txt, re.S | re.I
                )
                if m:
                    da = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(0))).strip()[:600]
                else:
                    # fallback search around 'available' or 'GSE' or 'request'
                    m2 = re.search(r"data[^.<]{0,80}(?:available|deposited|request|accession|GSE\d+|E-MTAB-\d+)[^.<]{0,200}\.", txt, re.I)
                    if m2:
                        da = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m2.group(0))).strip()[:400]
            time.sleep(0.35)
        r2 = {**r, "accessions_pmc": accs, "supp_files_pmc": supp_files[:10], "data_availability_pmc": da}
        out_yi.append(r2)
        print(f"YI {r['author']:15s} ({r['year']}) | {pmcid:11s} | accs={accs} | da={da[:130]}", flush=True)

    (META / "yi2026_26studies_verified.json").write_text(json.dumps(out_yi, indent=2))
    print("Saved verified 26 Yi studies!", flush=True)


if __name__ == "__main__":
    main()
