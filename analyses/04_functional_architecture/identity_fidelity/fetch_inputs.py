"""Identity-fidelity study: fetch the public inputs that are not yet on disk.

Downloads (skips a file that already exists with nonzero size):
  * Loyfer GSE186458 hg38 .beta files for the six core blood lineages
    (monocyte, granulocyte, B, NK, CD4+ T, CD8+ T; 3 donors each) into
    ${ITOA_LOYFER_DIR:-data/raw/loyfer}/blood_hg38_beta/
  * Zhou-lab InfiniumAnnotationV1 hg38 manifests and probe-mask tables (HM450, EPIC)
    into data/annotations/infinium/
  * GSE56581 (MESA CD4+ T cells) series matrix, metadata only, into
    data/GSE56581/metadata/

Writes a SHA-256 inventory (fetch_inventory.csv) beside each destination.
Usage: python analyses/04_functional_architecture/identity_fidelity/fetch_inputs.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[3]
LOYFER_RAW = Path(os.environ.get("ITOA_LOYFER_DIR", str(REPO / "data/raw/loyfer"))) / "blood_hg38_beta"
SOFT = REPO / "data/GSE186458/metadata/GSE186458_family.soft.gz"
# Core blood lineages from the three Hadassah donors (Table S1 PatientIDs 49, 51, 54).
BLOOD_GSMS = {
    "GSM5652279", "GSM5652280", "GSM5652281",  # Blood-T-CD4
    "GSM5652282", "GSM5652283", "GSM5652284",  # Blood-T-CD8
    "GSM5652299", "GSM5652300", "GSM5652301",  # Blood-NK
    "GSM5652302", "GSM5652303", "GSM5652304",  # Blood-Monocytes
    "GSM5652313", "GSM5652314", "GSM5652315",  # Blood-Granulocytes
    "GSM5652316", "GSM5652317", "GSM5652318",  # Blood-B
}
OTHER = [
    ("https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/HM450/HM450.hg38.manifest.tsv.gz",
     REPO / "data/annotations/infinium/HM450.hg38.manifest.tsv.gz"),
    ("https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/EPIC/EPIC.hg38.manifest.tsv.gz",
     REPO / "data/annotations/infinium/EPIC.hg38.manifest.tsv.gz"),
    ("https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/HM450/HM450.hg38.mask.tsv.gz",
     REPO / "data/annotations/infinium/HM450.hg38.mask.tsv.gz"),
    ("https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/EPIC/EPIC.hg38.mask.tsv.gz",
     REPO / "data/annotations/infinium/EPIC.hg38.mask.tsv.gz"),
    ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE56nnn/GSE56581/matrix/GSE56581_series_matrix.txt.gz",
     REPO / "data/GSE56581/metadata/GSE56581_series_matrix.txt.gz"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print("Downloading", url, flush=True)
    with urlopen(Request(url, headers={"User-Agent": "itoa-analysis/1.0"}), timeout=300) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def loyfer_urls() -> list[tuple[str, str]]:
    out, gsm = [], None
    with gzip.open(SOFT, "rt") as f:
        for line in f:
            if line.startswith("^SAMPLE = "):
                gsm = line.split("=", 1)[1].strip()
            elif gsm in BLOOD_GSMS and line.startswith("!Sample_supplementary_file") and line.rstrip().endswith(".hg38.beta"):
                out.append((gsm, line.split("=", 1)[1].strip().replace("ftp://", "https://")))
    if {g for g, _ in out} != BLOOD_GSMS:
        raise ValueError(f"Missing hg38 .beta URLs for {sorted(BLOOD_GSMS - {g for g, _ in out})}")
    return out


def main() -> int:
    inventory: dict[Path, list[dict]] = {}
    jobs = [(url, LOYFER_RAW / url.rsplit("/", 1)[1]) for _, url in loyfer_urls()] + OTHER
    for url, dest in jobs:
        fetch(url, dest)
        if dest.suffix == ".beta" and dest.stat().st_size % 2:
            raise ValueError(f"{dest} is not a uint8 pair array")
        inventory.setdefault(dest.parent, []).append(
            {"file": dest.name, "url": url, "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    for folder, rows in inventory.items():
        with (folder / "fetch_inventory.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"{folder}: {len(rows)} files", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
