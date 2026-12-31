"""Stage f00: fetch (if missing) and inventory every external annotation used to define CpG categories (I/O only).

Writes reference/annotation_inventory.csv: file, source URL, provider, assay/description, genome build, coordinate
convention, bytes, SHA-256, retrieval date. Files live under data/annotations/functional_methylation_aging/ (read-only
afterwards). The Roadmap server (egg2.wustl.edu) did not answer on 2026-12-07; Roadmap chromatin states are therefore
taken from the per-probe Zhou-lab table (InfiniumAnnotationV1), which lists the Roadmap 15-state core-model state of
every 450K probe in all 127 epigenomes, and cross-checked against the local E029 BED.
"""
from __future__ import annotations

import datetime
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402

ZHOU = "https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/HM450/"
KYCG = "https://github.com/zhou-lab/KYCG_knowledgebase_HM450/raw/main/"
BIOLEARN = "https://raw.githubusercontent.com/bio-learn/biolearn/master/biolearn/data/"
ENC = "https://www.encodeproject.org/files/{a}/@@download/{a}.bed.gz"
HORVATH = ("https://static-content.springer.com/esm/art%3A10.1186%2Fgb-2013-14-10-r115/MediaObjects/"
           "13059_2013_3156_MOESM3_ESM.csv")

ITEMS = [
    ("zhou_infinium/HM450.hg19.REMC.chromHMM.tsv.gz", ZHOU + "HM450.hg19.REMC.chromHMM.tsv.gz", "Zhou lab InfiniumAnnotationV1",
     "Roadmap Epigenomics 15-state core ChromHMM state per HM450 probe, 127 epigenomes", "hg19", "per-probe"),
    ("zhou_infinium/HM450.hg19.ENCODE.chromHMM.tsv.gz", ZHOU + "HM450.hg19.ENCODE.chromHMM.tsv.gz", "Zhou lab InfiniumAnnotationV1",
     "ENCODE (Broad) ChromHMM per HM450 probe (not used in primary definitions)", "hg19", "per-probe"),
]
for f in ["hg38/PMD.20220911.gz", "hg38/ABCompartment.20220911.gz", "hg38/nFlankCG.20220321.gz", "hg38/CTCFbind.20220911.gz",
          "hg38/HM.20221013.gz", "Technical/ProbeType.gz", "Technical/InfiniumChemistry.gz",
          "Studies/HM450_HannumClock.20230203.gz", "Studies/HM450_Horvath2Clock.20230203.gz",
          "Studies/HM27_Horvath1Clock.20230203.gz", "Studies/HM27_PhenoAge.20230203.gz",
          "Studies/HM450_DunedinPACEClock.20230203.gz", "Studies/HM450_EpiTOC.20230329.gz"]:
    ITEMS.append(("kycg_hm450/" + Path(f).name, KYCG + f, "Zhou lab KYCG_knowledgebase_HM450",
                  "probe feature set (Probe_ID, Knowledgebase)", "hg38" if f.startswith("hg38") else "probe ID", "per-probe"))
for f in sorted(set(F.CLOCKS_PRIMARY.values()) | set(F.CLOCKS_SECONDARY.values())):
    ITEMS.append((f"clocks_biolearn/{f}.csv", BIOLEARN + f + ".csv", "biolearn (bio-learn/biolearn)",
                  "clock CpG list and coefficients (CpGmarker, CoefficientTraining)", "probe ID", "per-probe"))
ITEMS.append(("clocks_biolearn/library.yaml", BIOLEARN + "library.yaml", "biolearn", "clock citations", "", ""))
ITEMS.append(("clocks_original/horvath2013_AF3.csv", HORVATH, "Genome Biology (publisher)",
              "Horvath 2013 Additional file 3: 353 CpGs + intercept", "probe ID", "per-probe"))
for acc, (mark, cell) in F.ENCODE_FILES.items():
    ITEMS.append((f"encode/{acc}.bed.gz", ENC.format(a=acc), "ENCODE portal",
                  f"{mark} {cell} ({'ChromHMM 18-state EpiMap' if mark == 'EpiMap18' else 'ChIP-seq peaks'})", "GRCh38",
                  "BED 0-based half-open"))


def main() -> int:
    rows = []
    for rel, url, provider, desc, build, conv in ITEMS:
        path = F.ANNO / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        fetched = "existing"
        if not path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(req, timeout=600).read()); fetched = "downloaded"
        rows.append(dict(file=f"data/annotations/functional_methylation_aging/{rel}", url=url, provider=provider,
                         description=desc, genome_build=build, coordinates=conv, bytes=path.stat().st_size,
                         sha256=F.sha256(path), file_mtime_utc=datetime.datetime.fromtimestamp(
                             path.stat().st_mtime, datetime.timezone.utc).isoformat(timespec="seconds"), status=fetched))
    for extra, desc in [(F.ILLUMINA_MANIFEST, "Illumina GPL13534 manifest v1.1 (hg19 MAPINFO 1-based, probe design)"),
                        (F.E029_BED_LOCAL, "Roadmap E029 15-state BED (hg19; local copy, cross-check only)"),
                        (F.GSE59065 / "derived/cd4_v1/beta.npy", "GSE59065 CD4 betas (stream-extracted by f00b)")]:
        rows.append(dict(file=str(extra.relative_to(F.REPO)), url="local", provider="", description=desc, genome_build="",
                         coordinates="", bytes=extra.stat().st_size, sha256=F.sha256(extra), file_mtime_utc="", status="existing"))
    inv = pd.DataFrame(rows)
    F.REF.mkdir(exist_ok=True)
    inv.to_csv(F.REF / "annotation_inventory.csv", index=False)
    print(inv[["file", "bytes", "status"]].to_string())
    F.log_run("f00_fetch_annotations", dict(n_files=len(inv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
