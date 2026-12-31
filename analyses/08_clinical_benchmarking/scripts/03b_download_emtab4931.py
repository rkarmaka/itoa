#!/usr/bin/env python3
"""Download E-MTAB-4931 (Kidney Transplant vs Dialysis + Healthy Controls, 450K IDATs)
and append checksums to data/clinical_validation/fetch_inventory.csv.
"""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "data" / "clinical_validation" / "discovery" / "candidate_meta"
DEST = ROOT / "data" / "clinical_validation" / "raw" / "E-MTAB-4931"
DEST.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "data" / "clinical_validation" / "fetch_inventory.csv"
HEADERS = {"User-Agent": "ITOA-Clinical-Validation/1.0"}


def dl(fn: str) -> dict:
    url = f"http://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/931/E-MTAB-4931/Files/{fn}"
    out = DEST / fn
    if not out.exists() or out.stat().st_size < 1_000_000:
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                if len(data) > 1_000_000:
                    out.write_bytes(data)
                    break
            except Exception:
                import time
                time.sleep(2 * (attempt + 1))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    return {
        "dataset": "E-MTAB-4931", "filename": fn, "url": url,
        "bytes": out.stat().st_size, "sha256": h, "status": "downloaded",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    sdrf = (META / "E-MTAB-4931_sdrf.txt").read_text(errors="ignore").splitlines()
    hdr = sdrf[0].split("\t")
    col = hdr.index("Array Data File")
    files = sorted({l.split("\t")[col].strip() for l in sdrf[1:] if l.strip() and len(l.split("\t")) > col})
    print(f"Downloading {len(files)} 450K IDATs for E-MTAB-4931...", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(dl, files):
            rows.append(r)
    # Copy SDRF too
    (DEST / "E-MTAB-4931.sdrf.txt").write_text((META / "E-MTAB-4931_sdrf.txt").read_text())
    # Append to fetch_inventory.csv
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "filename", "url", "bytes", "sha256", "status", "timestamp_utc"])
        for r in rows:
            w.writerow(r)
    tot = sum(r["bytes"] for r in rows) / 1e6
    print(f"DONE E-MTAB-4931: {len(rows)} files ({tot:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
