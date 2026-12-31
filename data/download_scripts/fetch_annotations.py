#!/usr/bin/env python3
"""Download and SHA-256 verify public biological annotations listed in config/references/assets.yaml."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_YAML = REPO_ROOT / "config" / "references" / "assets.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("ITOA_DATA_ROOT", str(REPO_ROOT / "data" / "raw"))))
    ap.add_argument("--asset", default=None, help="Single asset ID from config/references/assets.yaml (default: all non-optional remote data assets).")
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(ASSETS_YAML.read_text(encoding="utf-8"))
    assets = cfg.get("assets", {})
    selected = [args.asset] if args.asset else list(assets.keys())

    for aid in selected:
        if aid not in assets:
            print(f"Unknown asset ID: {aid}", file=sys.stderr)
            return 1
        spec = assets[aid]
        if spec.get("optional") and not args.include_optional and not args.asset:
            continue
        if spec.get("root") != "data" or not spec.get("source_url"):
            print(f"  [LOCAL/REPO] {aid}: {spec.get('path')} (already bundled in repo or local-only)")
            continue
        dest = args.data_root / spec["path"]
        if args.dry_run:
            st = "EXISTS" if dest.exists() else "WOULD_DOWNLOAD"
            print(f"  [DRY-RUN] {st} {aid}: {spec['source_url']} -> {dest} (sha256={spec.get('sha256', 'none')[:16]}...)")
            continue
        if dest.exists():
            actual = sha256_file(dest)
            ok = (not spec.get("sha256")) or (actual == spec["sha256"])
            print(f"  [SKIP] {aid} exists at {dest} (sha256_ok={ok})")
            if not ok:
                return 3
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [GET] {aid}: {spec['source_url']} -> {dest}")
        urllib.request.urlretrieve(spec["source_url"], dest)
        if spec.get("sha256"):
            actual = sha256_file(dest)
            if actual != spec["sha256"]:
                dest.unlink(missing_ok=True)
                print(f"  [ERROR] SHA-256 mismatch for {aid}: expected {spec['sha256']}, got {actual}", file=sys.stderr)
                return 3
            print(f"  [OK] {aid} verified ({actual[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
