"""Download approved mm10 ENCODE4 replicated peaks, GENCODE vM25 GTF, and UCSC mm10.2bit.

Verifies ENCODE JSON metadata (assembly == mm10, experiment accession, MD5 checksum) for each peak file,
computes SHA-256 hashes for all downloaded assets, and writes ``fetch_inventory.csv``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

from itoa.provenance import sha256_file

ASSETS = [
    {
        "file": "ENCFF266LHB.bed.gz",
        "accession": "ENCFF266LHB",
        "experiment": "ENCSR059MBO",
        "biosample": "E14TG2a.4",
        "mark": "H3K27me3",
        "genome_build": "mm10",
        "url": "https://www.encodeproject.org/files/ENCFF266LHB/@@download/ENCFF266LHB.bed.gz",
        "encode_meta_url": "https://www.encodeproject.org/files/ENCFF266LHB/?format=json",
    },
    {
        "file": "ENCFF187DLC.bed.gz",
        "accession": "ENCFF187DLC",
        "experiment": "ENCSR212KGS",
        "biosample": "E14TG2a.4",
        "mark": "H3K4me3",
        "genome_build": "mm10",
        "url": "https://www.encodeproject.org/files/ENCFF187DLC/@@download/ENCFF187DLC.bed.gz",
        "encode_meta_url": "https://www.encodeproject.org/files/ENCFF187DLC/?format=json",
    },
    {
        "file": "ENCFF105NKG.bed.gz",
        "accession": "ENCFF105NKG",
        "experiment": "ENCSR000CFN",
        "biosample": "ES-Bruce4",
        "mark": "H3K27me3",
        "genome_build": "mm10",
        "url": "https://www.encodeproject.org/files/ENCFF105NKG/@@download/ENCFF105NKG.bed.gz",
        "encode_meta_url": "https://www.encodeproject.org/files/ENCFF105NKG/?format=json",
    },
    {
        "file": "ENCFF331RHM.bed.gz",
        "accession": "ENCFF331RHM",
        "experiment": "ENCSR000CBG",
        "biosample": "ES-Bruce4",
        "mark": "H3K4me3",
        "genome_build": "mm10",
        "url": "https://www.encodeproject.org/files/ENCFF331RHM/@@download/ENCFF331RHM.bed.gz",
        "encode_meta_url": "https://www.encodeproject.org/files/ENCFF331RHM/?format=json",
    },
    {
        "file": "gencode.vM25.annotation.gtf.gz",
        "accession": "GENCODE_vM25",
        "experiment": "GENCODE_vM25",
        "biosample": "Mus_musculus",
        "mark": "protein_coding_TSS",
        "genome_build": "mm10",
        "url": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz",
        "fallback_urls": [
            "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz",
            "ftp://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz",
        ],
        "encode_meta_url": None,
    },
    {
        "file": "mm10.2bit",
        "accession": "UCSC_mm10_2bit",
        "experiment": "UCSC_mm10",
        "biosample": "Mus_musculus",
        "mark": "reference_sequence",
        "genome_build": "mm10",
        "url": "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit",
        "ucsc_md5_url": "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/md5sum.txt",
        "encode_meta_url": None,
    },
]


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(
        ["curl", "-fSL", "--retry", "3", "-o", str(tmp), url],
        check=True,
    )
    tmp.replace(dest)


def _fetch_text(url: str) -> str:
    out = subprocess.run(
        ["curl", "-fsSL", "--retry", "3", url],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout


def _download_with_fallbacks(urls: list[str], dest: Path) -> str:
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"Downloading {dest.name} from {url} ...", flush=True)
            _download(url, dest)
            return url
        except Exception as exc:
            last_err = exc
            print(f"  failed ({url}): {exc}", flush=True)
    raise RuntimeError(f"All download URLs failed for {dest.name}: {last_err}")


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "itoa-research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_all(dest_dir: Path, *, force: bool = False) -> list[dict]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for asset in ASSETS:
        dest = dest_dir / asset["file"]
        meta_verified = "not_applicable"
        expected_md5 = None
        output_type = ""
        if asset["encode_meta_url"]:
            meta = _fetch_json(asset["encode_meta_url"])
            assembly = meta.get("assembly")
            dataset = meta.get("dataset", "")
            expected_md5 = meta.get("md5sum")
            output_type = str(meta.get("output_type", ""))
            if assembly != "mm10":
                raise ValueError(f"{asset['accession']}: expected assembly mm10, got {assembly!r}")
            if asset["experiment"] not in str(dataset):
                raise ValueError(f"{asset['accession']}: expected dataset {asset['experiment']}, got {dataset!r}")
            print(
                f"Verified ENCODE metadata: {asset['accession']} ({asset['experiment']}, "
                f"{assembly}, {output_type})",
                flush=True,
            )

        if asset.get("ucsc_md5_url"):
            md5_text = _fetch_text(asset["ucsc_md5_url"])
            for line in md5_text.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("./") == asset["file"]:
                    expected_md5 = parts[0]
                    break
            if expected_md5 is None:
                raise ValueError(f"Could not find {asset['file']} in {asset['ucsc_md5_url']}")

        used_url = asset["url"]
        if force or not dest.exists() or dest.stat().st_size == 0:
            urls = [asset["url"]] + list(asset.get("fallback_urls", []))
            used_url = _download_with_fallbacks(urls, dest)
        else:
            print(f"Using existing {dest} ({dest.stat().st_size:,} bytes)", flush=True)

        if expected_md5:
            obs_md5 = _md5_file(dest)
            if obs_md5 != expected_md5:
                raise ValueError(f"{asset['file']}: MD5 mismatch (got {obs_md5}, expected {expected_md5})")
            meta_verified = f"md5_match:{obs_md5}"

        sha = sha256_file(dest)
        size = dest.stat().st_size
        print(f"  -> {asset['file']}: {size:,} bytes, sha256={sha}", flush=True)
        rows.append({
            "file": asset["file"],
            "accession": asset["accession"],
            "experiment": asset["experiment"],
            "biosample": asset["biosample"],
            "mark": asset["mark"],
            "output_type": output_type,
            "genome_build": asset["genome_build"],
            "url": used_url,
            "bytes": size,
            "sha256": sha,
            "md5_verified": meta_verified,
        })

    inv_path = dest_dir / "fetch_inventory.csv"
    fieldnames = [
        "file", "accession", "experiment", "biosample", "mark", "output_type",
        "genome_build", "url", "bytes", "sha256", "md5_verified",
    ]
    with inv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {inv_path}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch mm10 ENCODE4 peaks, GENCODE vM25, and UCSC mm10.2bit.")
    parser.add_argument("--dest", type=Path, default=Path("data/annotations/mm10_encode4"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    fetch_all(args.dest, force=args.force)


if __name__ == "__main__":
    main()
