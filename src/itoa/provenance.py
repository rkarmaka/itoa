"""Streaming input checksums and software provenance."""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

INPUT_PATH_KEYS = {'matrix', 'metadata', 'annotation', 'intervals', 'samples', 'features'}


def sanitize_json(obj):
    """Recursively convert non-finite floats (NaN/Inf), numpy scalars, and Paths into strict RFC 8259 JSON values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return obj


def write_json_strict(path: str | Path, payload, *, indent: int = 2) -> Path:
    """Write strict RFC 8259 JSON (NaN/Inf sanitized to null, ``allow_nan=False``)."""
    target = Path(path)
    target.write_text(json.dumps(sanitize_json(payload), indent=indent, allow_nan=False) + '\n', encoding='utf-8')
    return target


def sha256_file(path) -> str:
    """Hex SHA-256 of a file, read in 8 MiB blocks (the one file-checksum helper of the package)."""
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def _known_roots():
    """Configured (label, Path) roots for turning machine-local paths into portable records."""
    from .paths import ConfigError, load_paths
    try:
        paths = load_paths()
    except ConfigError:
        return [('', Path(__file__).resolve().parents[2])]
    roots = [('', paths.repo_root), ('<results_root>', paths.results_root), ('<data_root>', paths.data_root)]
    if paths.external_root is not None:
        roots.append(('<external_root>', paths.external_root))
    return roots


def portable_path(value, roots=None) -> str:
    """Path relative to the repository or configured data root, or basename if outside both (never a home path)."""
    p = Path(value)
    if not p.is_absolute():
        return p.as_posix()
    resolved = p.resolve()
    for label, base in (_known_roots() if roots is None else roots):
        try:
            rel = resolved.relative_to(Path(base).resolve()).as_posix()
            return f'{label}/{rel}' if label else rel
        except ValueError:
            continue
    return resolved.name


def portable_config(config, roots=None):
    """Deep copy of a run configuration with input file paths made portable for export."""
    out = copy.deepcopy(config)
    roots = _known_roots() if roots is None else roots
    if isinstance(out, dict) and isinstance(out.get('input'), dict):
        for key in INPUT_PATH_KEYS:
            if key in out['input'] and isinstance(out['input'][key], (str, Path)):
                out['input'][key] = portable_path(out['input'][key], roots)
    return out


def manifest_environment(config):
    roots = _known_roots()
    files={}
    for key,value in config.get('input',{}).items():
        if key in INPUT_PATH_KEYS and Path(value).is_file():
            files[key]={'path':portable_path(value, roots),'sha256':sha256_file(value),'bytes':Path(value).stat().st_size}
    git_root = roots[0][1] if roots else Path(__file__).resolve().parents[2]
    try:
        commit=subprocess.check_output(['git','-C',str(git_root),'rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
        dirty=bool(subprocess.check_output(['git','-C',str(git_root),'status','--porcelain'],stderr=subprocess.DEVNULL,text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        commit,dirty=None,None
    try: version=importlib.metadata.version('itoa')
    except importlib.metadata.PackageNotFoundError: version='0.1.0'
    return {'package_version':version,'python':sys.version,'git_commit':commit,'git_dirty':dirty,'input_files':files,
            'dependencies':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','statsmodels','matplotlib','PyYAML']}}
