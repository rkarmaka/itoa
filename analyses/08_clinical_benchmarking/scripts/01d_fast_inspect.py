#!/usr/bin/env python3
"""Stage 1d: Fast inspection of ArrayExpress/BioStudies cohorts, CALERIE Dryad README,
all 26 Yi et al. 2026 intervention trials, and remaining GEO candidates via FTP/HTTP.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "clinical_validation" / "discovery"
META = D / "candidate_meta"
META.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "ITOA-Clinical-Validation/1.0 (mailto:research@itoa.local)"}


def fetch_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_text(url: str, dest: Path, timeout: int = 20) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_text(errors="ignore")
    try:
        data = fetch_bytes(url, timeout=timeout)
        dest.write_bytes(data)
        return data.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"__ERROR__: {e}"


def inspect_ae(acc: str) -> dict:
    study_txt = fetch_text(f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}", META / f"{acc}_study.json")
    sdrf_txt = fetch_text(f"https://www.ebi.ac.uk/biostudies/files/{acc}/{acc}.sdrf.txt", META / f"{acc}_sdrf.txt")
    info_txt = fetch_text(f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}/info", META / f"{acc}_info.json")
    out = {"accession": acc, "sdrf_cols": [], "n_sdrf_rows": 0, "n_unique_sources": 0, "factors": {}, "char_cols": []}
    if not sdrf_txt.startswith("__ERROR__") and sdrf_txt.strip():
        lines = [l for l in sdrf_txt.splitlines() if l.strip()]
        hdr = lines[0].split("\t")
        rows = [l.split("\t") for l in lines[1:]]
        seen = {r[0]: r for r in rows if r}
        out["sdrf_cols"] = hdr
        out["n_sdrf_rows"] = len(rows)
        out["n_unique_sources"] = len(seen)
        for i, h in enumerate(hdr):
            if h.startswith(("Characteristics[", "Factor Value[", "Comment[")):
                vals = [r[i] for r in seen.values() if i < len(r)]
                u = Counter(vals)
                out["factors"][h] = dict(u.most_common(6)) if len(u) <= 8 else {"n_unique": len(u), "sample": vals[:4]}
    if not info_txt.startswith("__ERROR__"):
        try:
            info = json.loads(info_txt)
            out["ftp_link"] = info.get("ftpLink", "")
            out["file_count"] = info.get("files", 0)
        except Exception:
            pass
    if not study_txt.startswith("__ERROR__"):
        try:
            st = json.loads(study_txt)
            for a in st.get("section", {}).get("attributes", []):
                if a.get("name") in ("Title", "Description"):
                    out[a["name"].lower()] = str(a.get("value", ""))[:400]
        except Exception:
            pass
    return out


def fetch_geo_one(acc: str) -> dict:
    p_s = META / f"{acc}_self.txt"
    p_g = META / f"{acc}_gsm.txt"
    txt_s = fetch_text(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=brief", p_s, timeout=18)
    txt_g = fetch_text(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=gsm&form=text&view=brief", p_g, timeout=25)
    txt = txt_s + "\n" + txt_g
    title = re.findall(r"^!Series_title = (.+)$", txt, re.M)
    gpl = re.findall(r"^!Series_platform_id = (.+)$", txt, re.M)
    pmid = re.findall(r"^!Series_pubmed_id = (.+)$", txt, re.M)
    supp = [Path(u.strip()).name for u in re.findall(r"^!Series_supplementary_file = (.+)$", txt, re.M)]
    samples = txt.split("^SAMPLE = ")[1:]
    ckeys = Counter()
    for s in samples:
        for c in re.findall(r"^!Sample_characteristics_ch1 = (.+)$", s, re.M):
            k = c.split(":", 1)[0].strip() if ":" in c else c.strip()[:40]
            ckeys[k] += 1
    return {
        "accession": acc,
        "title": title[0].strip() if title else "",
        "gpl": ";".join(g.strip() for g in gpl),
        "pmid": ";".join(p.strip() for p in pmid),
        "n_samples": len(samples),
        "series_supp": supp,
        "characteristic_keys": dict(ckeys),
    }


def main() -> None:
    print("=== 1. ARRAYEXPRESS / BIOSTUDIES COHORTS ===", flush=True)
    ae_results = []
    for acc in ["E-MTAB-12527", "E-MTAB-8956", "E-MTAB-3161", "E-MTAB-4931"]:
        rec = inspect_ae(acc)
        ae_results.append(rec)
        print(f"AE {acc:12s} | unique_samples={rec['n_unique_sources']:4d} | files={rec.get('file_count',0)} | factors={list(rec['factors'].keys())}", flush=True)
        for k, v in rec["factors"].items():
            if any(w in k.lower() for w in ("diet", "exercise", "time", "treat", "bmi", "weight", "age", "sex", "disease", "dialysis", "transplant", "group", "response", "outcome", "glucose", "insulin", "fat", "waist", "clinical")):
                print(f"     {k}: {v}", flush=True)
    (META / "ae_candidates_parsed.json").write_text(json.dumps(ae_results, indent=2))

    print("\n=== 2. CALERIE DRYAD README ===", flush=True)
    cf = json.loads((D / "calerie_dryad_files.json").read_text())
    for x in cf.get("_embedded", {}).get("stash:files", []):
        if x.get("path") == "README.md":
            dl = x.get("_links", {}).get("stash:download", {}).get("href", "")
            if dl:
                txt = fetch_text("https://datadryad.org" + dl, META / "calerie_dryad_README.md")
                print(txt[:1800], flush=True)

    print("\n=== 3. ALL 26 YI ET AL. 2026 STUDIES VIA EUROPE PMC ===", flush=True)
    cr = json.loads((D / "yi2026_crossref.json").read_text())["message"]
    yi_study_authors = [
        "Borsky", "Campisi", "Carreras-Gallo", "Clement", "Corley", "Dawson",
        "Fahy", "Fitzgerald", "Fraszczyk", "Kou", "Li", "Loh", "Marcelo-Calvo",
        "McGee", "Neytchev", "Orr", "Ortega", "Petersen", "Rigamonti",
        "Robinson", "Stanfield", "Talukdar", "Van Damme", "Wang", "Waziry", "Yaskolka Meir",
    ]
    yi_refs = []
    for ref in cr.get("reference", []):
        auth = ref.get("author", "")
        year = ref.get("year", "")
        title = ref.get("article-title") or ref.get("unstructured", "")
        doi = ref.get("DOI", "")
        if any(a.lower() in auth.lower() for a in yi_study_authors) and year in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
            if any(w in title.lower() for w in ("biomarkers of aging", "revising", "guidelines", "consensus", "clock")):
                # keep intervention papers with "clock" or "aging" in title! Only drop reviews/methodology
                if any(w in title.lower() for w in ("systematic review", "challenges and recommendations", "expert consensus", "framework for selection", "do we actually need", "bolstering reliability", "contextualizing", "misalignment", "comprehensive list")):
                    continue
            yi_refs.append({"author": auth, "year": year, "title": title, "doi": doi})

    def enrich_yi(r):
        q = f'DOI:"{r["doi"]}"' if r["doi"] else f'TITLE:"{r["title"][:75]}"'
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": q, "resultType": "core", "format": "json"}
        )
        safe = re.sub(r"[^A-Za-z0-9]+", "_", f"{r['author']}_{r['year']}")
        txt = fetch_text(url, META / f"yi_study_{safe}.json")
        pmcid = pmid = is_oa = ""
        acc_found = []
        data_avail = ""
        if not txt.startswith("__ERROR__"):
            try:
                res = json.loads(txt).get("resultList", {}).get("result", [])
                if res:
                    hit = res[0]
                    pmcid = hit.get("pmcid", "")
                    pmid = hit.get("pmid", "")
                    is_oa = hit.get("isOpenAccess", "")
                    if pmcid:
                        ft = fetch_text(
                            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                            META / f"yi_ft_{pmcid}.xml",
                            timeout=25,
                        )
                        if not ft.startswith("__ERROR__"):
                            acc_found = sorted(set(re.findall(
                                r"(?:GSE\d{4,7}|E-MTAB-\d+|EGA[SD]\d+|phs\d+|PRJ[NE][A-Z]\d+|10\.5061/dryad\.[A-Za-z0-9]+|10\.5281/zenodo\.\d+|osf\.io/[A-Za-z0-9]+|10\.6084/m9\.figshare\.\d+|NCT\d{8})",
                                ft
                            )))
                            m = re.search(r"<[^>]*data-availability[^>]*>.*?</notes>|<sec[^>]*>\s*<title>[^<]*(?:Data [Aa]vailability|Availability of data)[^<]*</title>.*?</sec>", ft, re.S | re.I)
                            if m:
                                data_avail = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(0))).strip()[:450]
            except Exception:
                pass
        return {**r, "pmid": pmid, "pmcid": pmcid, "is_oa": is_oa, "accessions": acc_found, "data_availability": data_avail}

    yi_enriched = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(enrich_yi, yi_refs):
            yi_enriched.append(res)
            print(f"YI {res['author']:15s} ({res['year']}) | {res['pmcid']:11s} | accs={res['accessions']} | {res['data_availability'][:110]}", flush=True)
    (META / "yi2026_26studies_enriched.json").write_text(json.dumps(yi_enriched, indent=2))

    print("\n=== 4. REMAINING EXPANDED GEO CANDIDATES ===", flush=True)
    rem_geo = [
        "GSE140038", "GSE151407", "GSE171140", "GSE172208", "GSE193730",
        "GSE213029", "GSE213363", "GSE219217", "GSE244359", "GSE270856",
        "GSE272137", "GSE319777", "GSE327270", "GSE328810", "GSE336176",
        "GSE341192", "GSE60655", "GSE76503", "GSE48325", "GSE58622",
    ]
    geo_extra = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for rec in ex.map(fetch_geo_one, rem_geo):
            geo_extra.append(rec)
            print(f"GEO {rec['accession']:10s} | n={rec['n_samples']:4d} | GPL={rec['gpl']:12s} | supp={rec['series_supp'][:2]} | chars={list(rec['characteristic_keys'].keys())[:10]}", flush=True)
    (META / "geo_extra_parsed.json").write_text(json.dumps(geo_extra, indent=2))
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
