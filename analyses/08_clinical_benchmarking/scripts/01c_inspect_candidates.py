#!/usr/bin/env python3
"""Stage 1c: Inspect sample-level metadata (clinical outcomes, participant IDs, arms, timepoints,
data files) across ALL TranslAGE public datasets, Yi et al. 2026 26 studies, and GEO candidates.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "clinical_validation" / "discovery"
META = D / "candidate_meta"
META.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "ITOA-Clinical-Validation/1.0 (mailto:research@itoa.local)",
    "Accept": "*/*",
}


def fetch_text(url: str, dest: Path, timeout: int = 35) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_text(errors="ignore")
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            dest.write_bytes(data)
            return data.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"__ERROR__: {e}"


def parse_geo_soft(acc: str, txt: str) -> dict:
    if txt.startswith("__ERROR__"):
        return {"accession": acc, "error": txt}
    title = re.findall(r"^!Series_title = (.+)$", txt, re.M)
    gpl = re.findall(r"^!Series_platform_id = (.+)$", txt, re.M)
    pmid = re.findall(r"^!Series_pubmed_id = (.+)$", txt, re.M)
    summary = " ".join(re.findall(r"^!Series_summary = (.+)$", txt, re.M))
    design = " ".join(re.findall(r"^!Series_overall_design = (.+)$", txt, re.M))
    supp = re.findall(r"^!Series_supplementary_file = (.+)$", txt, re.M)
    samples = txt.split("^SAMPLE = ")[1:]
    ckeys = Counter()
    sample_examples = []
    sample_supp = 0
    for idx, s in enumerate(samples):
        if re.search(r"^!Sample_supplementary_file = (?!NONE)", s, re.M):
            sample_supp += 1
        chars = re.findall(r"^!Sample_characteristics_ch1 = (.+)$", s, re.M)
        for c in chars:
            k = c.split(":", 1)[0].strip() if ":" in c else c.strip()[:40]
            ckeys[k] += 1
        if idx < 2:
            st = re.findall(r"^!Sample_title = (.+)$", s, re.M)
            src = re.findall(r"^!Sample_source_name_ch1 = (.+)$", s, re.M)
            sample_examples.append({"title": st[:1], "source": src[:1], "chars": chars[:15]})
    return {
        "accession": acc,
        "title": title[0] if title else "",
        "gpl": ";".join(gpl),
        "pmid": ";".join(pmid),
        "n_samples": len(samples),
        "n_samples_with_supp": sample_supp,
        "series_supp": [Path(u).name for u in supp],
        "characteristic_keys": dict(ckeys),
        "sample_examples": sample_examples,
        "summary": summary[:400],
        "design": design[:400],
    }


def inspect_biostudies(acc: str) -> dict:
    study_txt = fetch_text(f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}", META / f"{acc}_study.json")
    sdrf_txt = fetch_text(f"https://www.ebi.ac.uk/biostudies/files/{acc}/{acc}.sdrf.txt", META / f"{acc}_sdrf.txt")
    info_txt = fetch_text(f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}/info", META / f"{acc}_info.json")
    out = {"accession": acc, "sdrf_cols": [], "n_sdrf_rows": 0, "files_summary": [], "sample_rows": []}
    if not sdrf_txt.startswith("__ERROR__") and sdrf_txt.strip():
        lines = [l for l in sdrf_txt.splitlines() if l.strip()]
        out["sdrf_cols"] = lines[0].split("\t")
        out["n_sdrf_rows"] = len(lines) - 1
        out["sample_rows"] = [l.split("\t") for l in lines[1:3]]
    if not info_txt.startswith("__ERROR__") and info_txt.strip():
        try:
            info = json.loads(info_txt)
            out["ftp_link"] = info.get("ftpLink", "")
            out["file_count"] = info.get("files", 0)
        except Exception:
            pass
    if not study_txt.startswith("__ERROR__") and study_txt.strip():
        try:
            st = json.loads(study_txt)
            # Extract title and file names
            for a in st.get("section", {}).get("attributes", []):
                if a.get("name") in ("Title", "Description"):
                    out[a["name"].lower()] = str(a.get("value", ""))[:400]
            # Find any files JSON link or files list
            def walk(o, acc_files):
                if isinstance(o, dict):
                    if "path" in o and o.get("type") in ("file", "directory", None):
                        acc_files.append(o.get("path"))
                    for v in o.values():
                        walk(v, acc_files)
                elif isinstance(o, list):
                    for v in o:
                        walk(v, acc_files)
            af = []
            walk(st, af)
            non_idat = [f for f in af if f and not str(f).lower().endswith(".idat")]
            out["n_idat"] = sum(1 for f in af if f and str(f).lower().endswith(".idat"))
            out["non_idat_files"] = non_idat[:25]
        except Exception:
            pass
    return out


def main() -> None:
    # 1. All public GEO intervention candidates from TranslAGE + expanded search
    geo_candidates = [
        # TranslAGE Public
        "GSE176168", "GSE191297", "GSE199700", "GSE201532", "GSE210245",
        "GSE217633", "GSE240184", "GSE54643", "GSE63499", "GSE74548", "GSE98056",
        # Fitzgerald
        "GSE149747",
        # Expanded GEO clinical/lifestyle/bariatric/exercise/diet interventions
        "GSE103768", "GSE107205", "GSE135066", "GSE140038", "GSE151407",
        "GSE171140", "GSE172208", "GSE193730", "GSE213029", "GSE213363",
        "GSE219217", "GSE244359", "GSE270856", "GSE272137", "GSE319777",
        "GSE327270", "GSE328810", "GSE336176", "GSE341192", "GSE60655",
        "GSE76503", "GSE48325", "GSE58622",
    ]

    geo_results = []
    for acc in geo_candidates:
        url_self = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=brief"
        url_gsm = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=gsm&form=text&view=brief"
        txt_s = fetch_text(url_self, META / f"{acc}_self.txt")
        txt_g = fetch_text(url_gsm, META / f"{acc}_gsm.txt")
        rec = parse_geo_soft(acc, txt_s + "\n" + txt_g)
        geo_results.append(rec)
        ck = list(rec.get("characteristic_keys", {}).keys())
        print(f"GEO {acc:10s} | n={rec.get('n_samples',0):4} | GPL={rec.get('gpl',''):10s} | supp={rec.get('series_supp',[])[:2]} | chars={ck[:10]}", flush=True)
        time.sleep(0.15)

    (META / "geo_candidates_parsed.json").write_text(json.dumps(geo_results, indent=2))

    # 2. ArrayExpress / BioStudies public candidates
    ae_candidates = ["E-MTAB-12527", "E-MTAB-8956", "E-MTAB-3161", "E-MTAB-4931"]
    ae_results = []
    for acc in ae_candidates:
        rec = inspect_biostudies(acc)
        ae_results.append(rec)
        print(f"AE  {acc:12s} | rows={rec['n_sdrf_rows']:4} | files={rec.get('file_count',0)} | idat={rec.get('n_idat',0)} | cols={rec['sdrf_cols'][:12]}")
        time.sleep(0.25)
    (META / "ae_candidates_parsed.json").write_text(json.dumps(ae_results, indent=2))

    # 3. Check CALERIE Dryad README.md
    cf = json.loads((D / "calerie_dryad_files.json").read_text())
    for x in cf.get("_embedded", {}).get("stash:files", []):
        if x.get("path") == "README.md":
            dl = x.get("_links", {}).get("stash:download", {}).get("href", "")
            if dl:
                txt = fetch_text("https://datadryad.org" + dl, META / "calerie_dryad_README.md")
                print(f"CALERIE Dryad README.md fetched: {len(txt)} chars")

    # 4. Query Europe PMC for ALL 26 Yi et al. 2026 intervention studies to locate DOIs, PMCIDs, & accessions!
    cr = json.loads((D / "yi2026_crossref.json").read_text())["message"]
    yi_study_authors = {
        "Borsky", "Campisi", "Carreras-Gallo", "Clement", "Corley", "Dawson",
        "Fahy", "Fitzgerald", "Fraszczyk", "Kou", "Li", "Loh", "Marcelo-Calvo",
        "McGee", "Neytchev", "Orr", "Ortega", "Petersen", "Rigamonti",
        "Robinson", "Stanfield", "Talukdar", "Van Damme", "Wang", "Waziry", "Yaskolka Meir",
    }
    yi_refs = []
    for ref in cr.get("reference", []):
        auth = ref.get("author", "")
        year = ref.get("year", "")
        title = ref.get("article-title") or ref.get("unstructured", "")
        doi = ref.get("DOI", "")
        if any(a.lower() in auth.lower() for a in yi_study_authors) and year in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
            # Skip non-intervention review/method papers
            if any(w in title.lower() for w in ("biomarkers of aging", "revising", "guidelines", "consensus")):
                continue
            yi_refs.append({"author": auth, "year": year, "title": title, "doi": doi})

    yi_enriched = []
    for r in yi_refs:
        q = f'DOI:"{r["doi"]}"' if r["doi"] else f'TITLE:"{r["title"][:80]}"'
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": q, "resultType": "core", "format": "json"}
        )
        safe = re.sub(r"[^A-Za-z0-9]+", "_", f"{r['author']}_{r['year']}")
        txt = fetch_text(url, META / f"yi_study_{safe}.json")
        pmcid = ""
        pmid = ""
        is_oa = ""
        acc_found = []
        if not txt.startswith("__ERROR__"):
            try:
                j = json.loads(txt)
                res = j.get("resultList", {}).get("result", [])
                if res:
                    hit = res[0]
                    pmcid = hit.get("pmcid", "")
                    pmid = hit.get("pmid", "")
                    is_oa = hit.get("isOpenAccess", "")
                    # If PMC full text is open access, fetch XML to search for GSE/E-MTAB/Dryad/OSF/Zenodo/clinical data!
                    if pmcid:
                        ft = fetch_text(
                            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                            META / f"yi_ft_{pmcid}.xml",
                        )
                        if not ft.startswith("__ERROR__"):
                            acc_found = sorted(set(re.findall(
                                r"(?:GSE\d{4,7}|E-MTAB-\d+|EGA[SD]\d+|phs\d+|PRJ[NE][A-Z]\d+|10\.5061/dryad\.[A-Za-z0-9]+|10\.5281/zenodo\.\d+|osf\.io/[A-Za-z0-9]+|10\.6084/m9\.figshare\.\d+|NCT\d{8})",
                                ft
                            )))
            except Exception:
                pass
        r.update({"pmid": pmid, "pmcid": pmcid, "is_oa": is_oa, "accessions_in_fulltext": acc_found})
        yi_enriched.append(r)
        print(f"YI  {r['author']:15s} ({r['year']}) | PMCID={pmcid:11s} | accs={acc_found[:6]}")
        time.sleep(0.2)

    (META / "yi2026_26studies_enriched.json").write_text(json.dumps(yi_enriched, indent=2))
    print("Done inspecting all candidates!")


if __name__ == "__main__":
    main()
