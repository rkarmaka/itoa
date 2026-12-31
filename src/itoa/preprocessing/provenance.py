"""Content fingerprints bind preprocessing caches to inputs and settings."""
import hashlib
import json
from pathlib import Path


def file_identity(path):
    path=Path(path).resolve(); h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):h.update(block)
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':h.hexdigest()}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str,allow_nan=False).encode()).hexdigest()


def check_cache(record, identity):
    if record.get('identity')!=identity:
        raise ValueError('Cached results do not match inputs/configuration; use a fresh output directory')
