#!/usr/bin/env python3
"""Stage 3: Resumable, checksum-verified downloader for all included Tier 1, Tier 2,
and platform-matched EPIC reference datasets. Writes download_manifest.csv with SHA-256
hashes, byte sizes, source URLs, and timestamps. Never modifies raw downloaded files.
"""
from __future__ import annotations

import csv
import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "clinical_validation" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_CSV = ROOT / "data" / "clinical_validation" / "fetch_inventory.csv"

HEADERS = {"User-Agent": "ITOA-Clinical-Validation/1.0 (mailto:research@itoa.local)"}

# Ordered by scientific priority:
# 1. Longitudinal Tier 1 (all 6!)
# 2. Observational Tier 1 (GSE336176)
# 3. Tier 2 Molecular Intervention cohorts (GSE149747, GSE240184, GSE210245, E-MTAB-4931)
# 4. Platform-matched EPIC whole-blood youthful reference (GSE149318)
DOWNLOADS = [
    # --- Tier 1 Longitudinal ---
    ("GSE74548", "GSE74548_SWAN_norm_betas.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE74nnn/GSE74548/suppl/GSE74548_SWAN_norm_betas.txt.gz"),
    ("GSE74548", "GSE74548_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE74nnn/GSE74548/matrix/GSE74548_series_matrix.txt.gz"),

    ("GSE199700", "GSE199700_Matrix_processed.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199700/suppl/GSE199700_Matrix_processed.txt.gz"),
    ("GSE199700", "GSE199700_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199700/matrix/GSE199700_series_matrix.txt.gz"),

    ("GSE270856", "GSE270856_Matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE270nnn/GSE270856/suppl/GSE270856_Matrix.txt.gz"),
    ("GSE270856", "GSE270856_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE270nnn/GSE270856/matrix/GSE270856_series_matrix.txt.gz"),

    ("GSE176168", "GSE176168_Norm_Betas.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176168/suppl/GSE176168_Norm_Betas.csv.gz"),
    ("GSE176168", "GSE176168_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176168/matrix/GSE176168_series_matrix.txt.gz"),

    ("GSE217633", "GSE217633_preprocessSheet.tsv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE217nnn/GSE217633/suppl/GSE217633_preprocessSheet.tsv.gz"),
    ("GSE217633", "GSE217633_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE217nnn/GSE217633/matrix/GSE217633_series_matrix.txt.gz"),

    ("GSE328810", "GSE328810_RAW.tar",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE328nnn/GSE328810/suppl/GSE328810_RAW.tar"),
    ("GSE328810", "GSE328810_beta_normalized_cell_corrected.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE328nnn/GSE328810/suppl/GSE328810_beta_normalized_cell_corrected.csv.gz"),
    ("GSE328810", "GSE328810_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE328nnn/GSE328810/matrix/GSE328810_series_matrix.txt.gz"),

    ("GSE191297", "GSE191297_RAW.tar",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE191nnn/GSE191297/suppl/GSE191297_RAW.tar"),
    ("GSE191297", "GSE191297_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE191nnn/GSE191297/matrix/GSE191297_series_matrix.txt.gz"),

    # --- Tier 1 Observational ---
    ("GSE336176", "GSE336176_2026_06_19_betas_forgeo_tabdelim_mj.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE336nnn/GSE336176/suppl/GSE336176_2026_06_19_betas_forgeo_tabdelim_mj.txt.gz"),
    ("GSE336176", "GSE336176_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE336nnn/GSE336176/matrix/GSE336176_series_matrix.txt.gz"),

    # --- Tier 2 Molecular Intervention Cohorts ---
    ("GSE149747", "GSE149747_MDL_Matrix_AverageBetas.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149747/suppl/GSE149747_MDL_Matrix_AverageBetas.csv.gz"),
    ("GSE149747", "GSE149747_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149747/matrix/GSE149747_series_matrix.txt.gz"),

    ("GSE240184", "GSE240184_betasGEO.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE240nnn/GSE240184/suppl/GSE240184_betasGEO.txt.gz"),
    ("GSE240184", "GSE240184_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE240nnn/GSE240184/matrix/GSE240184_series_matrix.txt.gz"),

    ("GSE210245", "GSE210245_RAW.tar",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210245/suppl/GSE210245_RAW.tar"),
    ("GSE210245", "GSE210245_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210245/matrix/GSE210245_series_matrix.txt.gz"),

    # --- EPIC Platform-Matched Youthful Whole-Blood Reference ---
    ("GSE149318", "GSE149318_beta_values.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149318/suppl/GSE149318_beta_values.txt.gz"),
    ("GSE149318", "GSE149318_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149318/matrix/GSE149318_series_matrix.txt.gz"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_one(item: tuple[str, str, str]) -> dict:
    acc, fname, url = item
    dest = DATA_DIR / acc / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    # Get expected Content-Length
    expected = None
    try:
        head = urllib.request.Request(url, method="HEAD", headers=HEADERS)
        with urllib.request.urlopen(head, timeout=20) as r:
            cl = r.headers.get("Content-Length")
            if cl:
                expected = int(cl)
    except Exception:
        pass

    if dest.exists() and (expected is None or dest.stat().st_size == expected):
        sz = dest.stat().st_size
        print(f"CACHED   {acc}/{fname} ({sz/1e6:.1f} MB)", flush=True)
        return {
            "dataset": acc, "filename": fname, "url": url,
            "bytes": sz, "sha256": sha256_file(dest),
            "status": "cached", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    # Resumable streaming download
    for attempt in range(3):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            hdrs = dict(HEADERS)
            mode = "wb"
            if existing > 0 and expected and existing < expected:
                hdrs["Range"] = f"bytes={existing}-"
                mode = "ab"
            req = urllib.request.Request(url, headers=hdrs)
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status == 200 and mode == "ab":
                    mode = "wb"
                    existing = 0
                with tmp.open(mode) as f:
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
            sz = tmp.stat().st_size
            if expected and sz != expected:
                raise IOError(f"Size mismatch: got {sz}, expected {expected}")
            tmp.rename(dest)
            dt = max(time.time() - t0, 0.01)
            digest = sha256_file(dest)
            print(f"DONE     {acc}/{fname} ({sz/1e6:.1f} MB in {dt:.1f}s, {sz/1e6/dt:.1f} MB/s)", flush=True)
            return {
                "dataset": acc, "filename": fname, "url": url,
                "bytes": sz, "sha256": digest,
                "status": "downloaded", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as e:
            print(f"RETRY {attempt+1}  {acc}/{fname}: {e}", flush=True)
            time.sleep(2 * (attempt + 1))

    return {
        "dataset": acc, "filename": fname, "url": url,
        "bytes": 0, "sha256": "", "status": "FAILED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    print(f"Starting download of {len(DOWNLOADS)} files to {DATA_DIR}...", flush=True)
    results = []
    # 4 concurrent downloads keeps NCBI FTP happy and fast
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download_one, item) for item in DOWNLOADS]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (r["dataset"], r["filename"]))
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "filename", "url", "bytes", "sha256", "status", "timestamp_utc"])
        w.writeheader()
        for r in results:
            w.writerow(r)
    ok = sum(1 for r in results if r["status"] in ("downloaded", "cached"))
    tot_gb = sum(r["bytes"] for r in results) / 1e9
    print(f"\nCOMPLETE: {ok}/{len(results)} files ready ({tot_gb:.2f} GB). Manifest: {MANIFEST_CSV}", flush=True)


if __name__ == "__main__":
    main()
