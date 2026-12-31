"""Portable path configuration (I/O only; no scientific logic).

One configuration system for where things live. Four roots:

- ``repo_root``     the checkout being worked in (default: nearest ancestor of the working directory that holds
                    ``pyproject.toml``, ``itoa.local.yaml`` or ``.git``);
- ``data_root``     raw and processed datasets (default ``<repo_root>/data``);
- ``results_root``  generated outputs (default ``<repo_root>/results``);
- ``external_root`` reference data kept outside the repository (default: unset).

Plus per-dataset directory overrides (``datasets: {GSE56046: /some/dir}``).

Precedence, lowest to highest: built-in defaults < local file < environment < explicit arguments.

- Local file: ``<repo_root>/itoa.local.yaml`` or the file named by ``ITOA_CONFIG``. It is git-ignored (``*.local.yaml``)
  and may contain machine-specific paths. Relative paths in it are resolved against the file's own directory.
- Environment: ``ITOA_REPO_ROOT``, ``ITOA_DATA_ROOT``, ``ITOA_RESULTS_ROOT``, ``ITOA_EXTERNAL_ROOT``.

Loading never touches the file system beyond reading the configuration file; ``validate()`` reports problems.
Analysis parameters stay in the per-dataset analysis configurations (``config/datasets/*/config.yaml``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import yaml

LOCAL_CONFIG_NAME = 'itoa.local.yaml'
ROOTS = ('repo_root', 'data_root', 'results_root', 'external_root')
ENV_VARS = {'repo_root': 'ITOA_REPO_ROOT', 'data_root': 'ITOA_DATA_ROOT', 'results_root': 'ITOA_RESULTS_ROOT',
            'external_root': 'ITOA_EXTERNAL_ROOT'}
CONFIG_ENV = 'ITOA_CONFIG'
ALLOWED_KEYS = {'data_root', 'results_root', 'external_root', 'datasets', 'repo_root'}
ROOT_ALIASES = {'repo': 'repo_root', 'data': 'data_root', 'results': 'results_root', 'external': 'external_root'}
MARKERS = ('pyproject.toml', LOCAL_CONFIG_NAME, '.git')


class ConfigError(ValueError):
    """An invalid path configuration (unknown key, wrong type, unreadable file, unset root)."""


@dataclass(frozen=True)
class PathConfig:
    repo_root: Path
    data_root: Path
    results_root: Path
    external_root: Path | None = None
    datasets: Mapping[str, Path] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)
    config_file: Path | None = None

    def root(self, name: str) -> Path:
        """Root by short or full name: repo, data, results, external."""
        key = ROOT_ALIASES.get(name, name)
        if key not in ROOTS:
            raise ConfigError(f'unknown root {name!r}; expected one of {sorted(ROOT_ALIASES)}')
        value = getattr(self, key)
        if value is None:
            raise ConfigError(f'{key} is not configured; set {ENV_VARS[key]} or {key} in {LOCAL_CONFIG_NAME}')
        return value

    def resolve(self, root: str, relpath: str | os.PathLike = '') -> Path:
        """Join a root-relative path. Absolute, home-relative and parent-escaping paths are rejected."""
        rel = Path(relpath)
        if rel.is_absolute() or str(rel).startswith('~') or '..' in rel.parts:
            raise ConfigError(f'path {str(relpath)!r} must be relative to a root, without ".." or "~"')
        return self.root(root) / rel

    def dataset_dir(self, dataset_id: str, default_subdir: str | None = None) -> Path:
        """Directory of a dataset: the local override if given, else ``data_root / default_subdir``."""
        if dataset_id in self.datasets:
            return self.datasets[dataset_id]
        return self.resolve('data', default_subdir or dataset_id)

    def as_dict(self) -> dict:
        return {'repo_root': str(self.repo_root), 'data_root': str(self.data_root), 'results_root': str(self.results_root),
                'external_root': None if self.external_root is None else str(self.external_root),
                'datasets': {k: str(v) for k, v in self.datasets.items()}, 'sources': dict(self.sources),
                'config_file': None if self.config_file is None else str(self.config_file)}

    def validate(self) -> list[str]:
        """Problems that would stop analyses from finding inputs; empty when the configuration is usable.

        A configured root (local file, environment or argument) must exist and be a directory. A default root that does
        not exist yet is not a configuration problem: output folders are created when analyses run, and missing inputs
        are reported by the preflight check of each study.
        """
        problems = []
        for key in ROOTS:
            value = getattr(self, key)
            if value is None:
                continue
            if not value.exists():
                if self.sources.get(key) not in ('default', 'discovered'):
                    problems.append(f'{key} does not exist: {value} (from {self.sources.get(key, "?")})')
            elif not value.is_dir():
                problems.append(f'{key} is not a directory: {value} (from {self.sources.get(key, "?")})')
        for ds, value in self.datasets.items():
            if not value.is_dir():
                problems.append(f'dataset directory for {ds} does not exist or is not a directory: {value}')
        return problems


def find_repo_root(start: str | os.PathLike | None = None) -> Path:
    """Nearest ancestor (inclusive) of ``start`` (default: working directory) containing a project marker."""
    here = Path(start or os.getcwd()).resolve()
    for candidate in (here, *here.parents):
        if any((candidate / m).exists() for m in MARKERS):
            return candidate
    raise ConfigError(f'no project root found above {here}; set {ENV_VARS["repo_root"]}')


def _as_path(value, base: Path, key: str) -> Path:
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ConfigError(f'{key} must be a non-empty path string, got {value!r}')
    p = Path(os.path.expanduser(str(value)))
    return (p if p.is_absolute() else base / p).resolve()


def _read_local(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f'cannot read {path}: {e}') from e
    if not isinstance(data, dict):
        raise ConfigError(f'{path} must contain a mapping of settings')
    unknown = set(data) - ALLOWED_KEYS
    if unknown:
        raise ConfigError(f'{path}: unknown setting(s) {sorted(unknown)}; allowed: {sorted(ALLOWED_KEYS)}')
    if 'datasets' in data and not isinstance(data['datasets'] or {}, dict):
        raise ConfigError(f'{path}: "datasets" must map dataset identifiers to directories')
    return data


def load_paths(repo_root: str | os.PathLike | None = None, config_file: str | os.PathLike | None = None,
               environ: Mapping[str, str] | None = None, **overrides) -> PathConfig:
    """Resolve the four roots and dataset overrides (defaults < local file < environment < arguments)."""
    env = os.environ if environ is None else environ
    unknown = set(overrides) - set(ROOTS) - {'datasets'}
    if unknown:
        raise ConfigError(f'unknown override(s) {sorted(unknown)}')
    sources = {}
    if repo_root is not None:
        repo, sources['repo_root'] = Path(repo_root).resolve(), 'argument'
    elif env.get(ENV_VARS['repo_root']):
        repo, sources['repo_root'] = Path(os.path.expanduser(env[ENV_VARS['repo_root']])).resolve(), 'environment'
    else:
        repo, sources['repo_root'] = find_repo_root(), 'discovered'
    values = {'data_root': repo / 'data', 'results_root': repo / 'results', 'external_root': None}
    for k in values:
        sources[k] = 'default'
    datasets = {}
    cfg_path = Path(config_file) if config_file else Path(env[CONFIG_ENV]) if env.get(CONFIG_ENV) else repo / LOCAL_CONFIG_NAME
    used_cfg = None
    if config_file or env.get(CONFIG_ENV) or cfg_path.exists():
        if not cfg_path.exists():
            raise ConfigError(f'configuration file not found: {cfg_path}')
        data, base, used_cfg = _read_local(cfg_path), cfg_path.resolve().parent, cfg_path.resolve()
        if 'repo_root' in data:
            raise ConfigError(f'{cfg_path}: repo_root cannot be set in the local file; use {ENV_VARS["repo_root"]}')
        for k in ('data_root', 'results_root', 'external_root'):
            if data.get(k) is not None:
                values[k], sources[k] = _as_path(data[k], base, k), f'local file {cfg_path.name}'
        for ds, d in (data.get('datasets') or {}).items():
            datasets[str(ds)] = _as_path(d, base, f'datasets.{ds}')
    for k in ('data_root', 'results_root', 'external_root'):
        if env.get(ENV_VARS[k]):
            values[k], sources[k] = Path(os.path.expanduser(env[ENV_VARS[k]])).resolve(), 'environment'
        if overrides.get(k) is not None:
            values[k], sources[k] = Path(overrides[k]).resolve(), 'argument'
    for ds, d in (overrides.get('datasets') or {}).items():
        datasets[str(ds)] = Path(d).resolve()
    return PathConfig(repo_root=repo, data_root=values['data_root'], results_root=values['results_root'],
                      external_root=values['external_root'], datasets=datasets, sources=sources, config_file=used_cfg)
