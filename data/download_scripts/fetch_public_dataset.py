#!/usr/bin/env python3
"""Portable public dataset downloader for ITOA (manifest-driven, SHA-256 verified, non-destructive).

- Reads public dataset manifests from config/manifests/<DATASET>.yaml or
  data/annotations/inventories/clinical_validation_fetch_inventory.csv.
- Explicitly refuses to download private collaborator datasets (UNPUBLISHED_MOUSE_OSK_RRBS)
  or controlled-access clinical trials (CALERIE, DIRECT PLUS).
- Never overwrites existing files; supports --dry-run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = REPO_ROOT / "config" / "manifests"
CLIN_INV = REPO_ROOT / "data" / "annotations" / "inventories" / "clinical_validation_fetch_inventory.csv"

RESTRICTED_IDS = {
    "UNPUBLISHED_MOUSE_OSK_RRBS": "Private collaborator dataset (Sinclair laboratory). Cannot be downloaded publicly; see data/README.md.",
    "CALERIE": "Controlled-access clinical trial requiring NIA/Duke DAC approval; see data/README.md.",
    "DIRECT_PLUS": "Controlled-access clinical trial requiring collaborator approval; see data/README.md.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_urls(dataset_id: str) -> list[dict]:
    items: list[dict] = []
    ym = MANIFEST_DIR / f"{dataset_id}.yaml"
    if ym.is_file():
        m = yaml.safe_load(ym.read_text(encoding="utf-8"))
        for entry in m.get("files") or []:
            if isinstance(entry, dict) and (entry.get("source_url") or entry.get("url")) and entry.get("path"):
                items.append({
                    "filename": entry["path"],
                    "url": entry.get("source_url") or entry.get("url"),
                    "sha256": entry.get("sha256"),
                    "source": str(ym.relative_to(REPO_ROOT)),
                })
    if not items and CLIN_INV.is_file():
        with CLIN_INV.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["dataset"] == dataset_id:
                    items.append({
                        "filename": row["filename"],
                        "url": row["url"],
                        "sha256": row.get("sha256"),
                        "source": str(CLIN_INV.relative_to(REPO_ROOT)),
                    })
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="Public dataset accession (e.g., GSE56046, GSE87640, GSE74548) or 'list'.")
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("ITOA_DATA_ROOT", str(REPO_ROOT / "data" / "raw"))))
    ap.add_argument("--dry-run", action="store_true", help="Print URLs and destinations without downloading.")
    args = ap.parse_args()

    if args.dataset == "list":
        ids = sorted({p.stem for p in MANIFEST_DIR.glob("*.yaml")})
        if CLIN_INV.is_file():
            with CLIN_INV.open(encoding="utf-8") as f:
                ids = sorted(set(ids) | {r["dataset"] for r in csv.DictReader(f)})
        print("Public datasets with recorded download specifications:")
        for i in ids:
            print(f"  - {i}")
        print("\nManual/restricted datasets (cannot auto-download):")
        for k, v in RESTRICTED_IDS.items():
            print(f"  - {k}: {v}")
        return 0

    if args.dataset in RESTRICTED_IDS:
        print(f"BLOCKED [{args.dataset}]: {RESTRICTED_IDS[args.dataset]}", file=sys.stderr)
        return 2

    items = collect_urls(args.dataset)
    if not items:
        print(
            f"No direct file URLs recorded for '{args.dataset}'. Check config/manifests/{args.dataset}.yaml "
            f"or GEO portal https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={args.dataset}",
            file=sys.stderr,
        )
        return 1

    dest_dir = args.data_root / args.dataset
    print(f"Dataset: {args.dataset} ({len(items)} file(s)) -> {dest_dir}")
    for item in items:
        dest = dest_dir / item["filename"]
        if args.dry_run:
            status = "EXISTS" if dest.exists() else "WOULD_DOWNLOAD"
            print(f"  [DRY-RUN] {status}: {item['url']} -> {dest} (sha256={item['sha256'] or 'unrecorded'})")
            continue
        if dest.exists():
            print(f"  [SKIP] Already exists (never overwrite): {dest}")
            if item["sha256"]:
                actual = sha256_file(dest)
                if actual != item["sha256"]:
                    print(f"  [ERROR] Checksum mismatch for {dest}: expected {item['sha256']}, got {actual}", file=sys.stderr)
                    return 3
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [GET] {item['url']} -> {dest}")
        urllib.request.urlretrieve(item["url"], dest)
        if item["sha256"]:
            actual = sha256_file(dest)
            if actual != item["sha256"]:
                dest.unlink(missing_ok=True)
                print(f"  [ERROR] SHA-256 mismatch (removed corrupt file): expected {item['sha256']}, got {actual}", file=sys.stderr)
                return 3
            print(f"  [OK] SHA-256 verified: {actual[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
