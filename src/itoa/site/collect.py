"""What the dataset site shows, gathered from records and from disk (I/O only; nothing is computed or interpreted).

- Datasets: the manifests in ``config/manifests``, plus each dataset's tracked README under the data root.
- Studies and experiments: the entries of ``analyses/studies.yaml`` whose ``datasets`` name a manifest.
- Figures: image and PDF files found under the registered ``locations`` of those entries. A file belongs to the entry
  with the longest matching location (``itoa.registry.owner_of``), so a figure is listed once, under the most specific
  study or experiment. Formats of one figure (``Fig1.png``, ``Fig1.pdf``) are grouped by file stem.
- Legends: Markdown files with "legend" in the name. ``<stem>_legend.md`` is attached to figure ``<stem>`` in the same
  folder; any other legend file is shown with its study.
- Reports: the Markdown files a study lists under ``documentation`` or ``results.primary``.

Registry paths are repository-relative. ``results/...`` is read from the configured results root, anything else from
the repository root; extra checkouts (for example the research checkout, which holds outputs this one does not) are
searched afterwards, and the first copy of a path wins.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..manifests import load_manifests
from ..paths import PathConfig
from ..preflight import MANIFESTS_REL, REGISTRY_REL, _locate
from ..registry import entities, load_registry, load_yaml_unique, location_index, owner_of

IMAGE_EXTS = ('.png', '.svg', '.jpg', '.jpeg', '.webp', '.gif')
FIGURE_EXTS = IMAGE_EXTS + ('.pdf',)          # display preference, best first
SKIP_DIRS = {'__pycache__', '_cache', 'cell_checkpoints', 'node_modules', '.venv', '.git', '.ipynb_checkpoints'}
SCANNED_ROLES = ('code', 'outputs', 'historical')   # third_party locations are not searched
RESULT_TAGS = ('primary', 'sensitivity', 'replication', 'historical', 'staged')
CLAIMS_REGISTER = 'results/claims_consolidation/CLAIMS_REGISTER_PART_I_SANITIZED.md'
REPLICATION_LEDGER = 'results/studies/REPLICATION_LEDGER.md'
STUDIES_CFG_REL = Path('config/studies')
CONSOLIDATION_PREFIXES = ('SYNTH-', 'XC-')
_PLAIN_PATH = re.compile(r'^[A-Za-z0-9_.\-/]+$')


def is_consolidation_id(eid: str) -> bool:
    """Layer 2 cross-study comparison/consolidation studies live on consolidation.html, not per-dataset pages."""
    return str(eid).startswith(CONSOLIDATION_PREFIXES)


def plain_path(p) -> bool:
    """A registry entry that is a usable relative path (not prose, a glob or a brace pattern)."""
    return isinstance(p, str) and bool(_PLAIN_PATH.match(p)) and not p.startswith('/') and '..' not in p.split('/')


@dataclass
class Figure:
    folder: str                              # registry-style folder, e.g. results/aging/GSE56046/figures
    stem: str
    files: dict = field(default_factory=dict)    # extension -> absolute path
    legend: str | None = None                # registry-style path of <stem>_legend.md
    tags: set = field(default_factory=set)   # result roles from the registry (primary, sensitivity, ...)

    @property
    def display_ext(self) -> str:
        return next(x for x in FIGURE_EXTS if x in self.files)

    @property
    def rel(self) -> str:
        return f'{self.folder}/{self.stem}{self.display_ext}'


@dataclass
class Entity:
    id: str
    section: str                             # 'studies' or 'experiments'
    entry: dict
    datasets: list = field(default_factory=list)
    layer: str = 'dataset'                   # 'dataset' (Layer 1) or 'consolidation' (Layer 2)
    roots: list = field(default_factory=list)     # (registry path, role, found)
    figures: list = field(default_factory=list)
    legends: list = field(default_factory=list)   # legend files not attached to a figure (registry-style paths)
    docs: list = field(default_factory=list)      # (registry-style path, found)


@dataclass
class DatasetInfo:
    id: str
    manifest: dict
    entities: list = field(default_factory=list)                # Layer 1 entity ids, studies first
    readme: Path | None = None
    consolidation_entities: list = field(default_factory=list)  # Layer 2 consolidation study ids referencing this dataset


@dataclass
class DeclarativeStudy:
    id: str
    title: str
    standing: str
    dataset: str
    populations: list = field(default_factory=list)
    config_rel: str = ''
    report_rel: str | None = None
    audit_rel: str | None = None


@dataclass
class PairedStudySiteInfo:
    id: str
    title: str
    standing: str
    dataset_a: str
    population_a: str
    dataset_b: str
    population_b: str
    report_rel: str | None = None
    c3b_rows: list = field(default_factory=list)


@dataclass
class DevelopmentalStudySiteInfo:
    id: str
    title: str
    standing: str
    dataset: str
    population: str
    report_rel: str | None = None
    audit_rel: str | None = None


@dataclass
class SequencingStudySiteInfo:
    id: str
    title: str
    kind: str
    standing: str
    dataset: str
    population: str
    assembly: str
    report_rel: str | None = None


@dataclass
class SiteData:
    datasets: dict
    entities: dict
    files: dict                  # registry-style path -> absolute path, for every figure, legend and report found
    claims_register: str | None
    bases: list                  # (label, repository root, results root) searched, in order
    manifests_dir: Path
    registry_path: Path
    declarative_studies: list = field(default_factory=list)
    replication_ledger: str | None = None
    paired_studies: list = field(default_factory=list)
    developmental_studies: list = field(default_factory=list)
    sequencing_studies: list = field(default_factory=list)
    xc_report: str | None = None


class Locator:
    """Absolute candidates for a registry-style path: this checkout first, then the extra checkouts in order."""

    def __init__(self, paths: PathConfig, extra_roots=()):
        self.bases = [('this checkout', paths.repo_root, paths.results_root)]
        self.bases += [(str(r), Path(r), Path(r) / 'results') for r in extra_roots]

    def candidates(self, rel: str):
        head, _, rest = rel.partition('/')
        for _, repo, results in self.bases:
            yield (results / rest if rest else results) if head == 'results' else repo / rel

    def find(self, rel: str) -> Path | None:
        return next((c for c in self.candidates(rel) if c.exists()), None)


def _walk(root: Path):
    """Files under ``root`` as relative POSIX paths, following symbolic links but never a directory twice."""
    seen = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith('.'))
        base = Path(dirpath).relative_to(root)
        for f in sorted(filenames):
            if not f.startswith('.'):
                yield (base / f).as_posix(), Path(dirpath) / f


def is_figure(rel: str) -> bool:
    return rel.lower().endswith(FIGURE_EXTS)


def is_legend(rel: str) -> bool:
    name = rel.rsplit('/', 1)[-1].lower()
    return name.endswith('.md') and 'legend' in name


def _under(rel: str, prefix: str) -> bool:
    prefix = prefix.rstrip('/')
    return rel == prefix or rel.startswith(prefix + '/')


def _readme(paths: PathConfig, m: dict) -> Path | None:
    try:
        d = paths.dataset_dir(m['id'], m['local']['default_dir'])
    except Exception:
        return None
    if not d.is_dir():
        return None
    found = sorted(p for p in d.iterdir() if p.is_file() and p.name.lower().startswith('readme'))
    return next((p for p in found if p.suffix.lower() == '.md'), found[0] if found else None)


def collect(paths: PathConfig, extra_roots=()) -> SiteData:
    manifests_dir = _locate(paths.repo_root, MANIFESTS_REL)
    registry_path = _locate(paths.repo_root, REGISTRY_REL)
    manifests = load_manifests(manifests_dir)
    reg = load_registry(registry_path)
    index = location_index(reg)
    locator = Locator(paths, extra_roots)

    ents: dict[str, Entity] = {}
    for eid, (section, v) in entities(reg).items():
        if v.get('kind') == 'tooling':
            continue
        ds = [d for d in (v.get('datasets') or []) if d in manifests]
        if ds:
            layer = 'consolidation' if is_consolidation_id(eid) else 'dataset'
            ents[eid] = Entity(eid, section, v, datasets=ds, layer=layer)

    files: dict[str, Path] = {}
    found: dict[str, Path] = {}          # figures and legends, registry-style path -> absolute path
    for e in ents.values():
        for role, plist in (e.entry.get('locations') or {}).items():
            if role not in SCANNED_ROLES:
                continue
            for p in plist or []:
                p = p.rstrip('/')
                if not plain_path(p):
                    continue
                hits = [c for c in locator.candidates(p) if c.exists()]
                e.roots.append((p, role, bool(hits)))
                for c in hits:
                    items = [(p, c)] if c.is_file() else ((f'{p}/{r}', a) for r, a in _walk(c))
                    for rel, absolute in items:
                        if is_figure(rel) or is_legend(rel):
                            found.setdefault(rel, absolute)

    figures: dict[tuple, Figure] = {}
    legends: dict[str, list] = defaultdict(list)
    for rel, absolute in sorted(found.items()):
        own = owner_of(index, rel)
        if not own or own[0] not in ents:
            continue
        e, role = ents[own[0]], own[1]
        folder, name = rel.rsplit('/', 1) if '/' in rel else ('', rel)
        files[rel] = absolute
        if is_legend(rel):
            legends[e.id].append(rel)
            continue
        stem, ext = os.path.splitext(name)
        key = (e.id, folder, stem)
        if key not in figures:
            figures[key] = Figure(folder, stem)
            e.figures.append(figures[key])
            if role == 'historical':
                figures[key].tags.add('historical')
            results = e.entry.get('results') or {}
            for tag in RESULT_TAGS:
                if any(plain_path(p) and _under(rel, p) for p in results.get(tag) or []):
                    figures[key].tags.add(tag)
        figures[key].files[ext.lower()] = absolute

    for eid, rels in legends.items():
        for rel in rels:
            folder, name = rel.rsplit('/', 1) if '/' in rel else ('', rel)
            fig = figures.get((eid, folder, name[:-len('_legend.md')])) if name.lower().endswith('_legend.md') else None
            if fig is not None and fig.legend is None:
                fig.legend = rel
            else:
                ents[eid].legends.append(rel)

    for e in ents.values():
        e.figures.sort(key=lambda f: (f.folder, f.stem))
        results = e.entry.get('results') or {}
        wanted = list(e.entry.get('documentation') or []) + [p for p in results.get('primary') or [] if str(p).endswith('.md')]
        for rel in dict.fromkeys(wanted):
            if not plain_path(rel):
                continue
            hit = locator.find(rel)
            e.docs.append((rel, hit is not None))
            if hit is not None and rel.endswith('.md'):
                files[rel] = hit

    claims = locator.find(CLAIMS_REGISTER)
    if claims is not None:
        files[CLAIMS_REGISTER] = claims

    # Discover declarative Study Configs (config/studies/*.yaml) and their saved reports / audits / Replication Ledger
    decl_studies: list[DeclarativeStudy] = []
    studies_cfg_dir = paths.repo_root / STUDIES_CFG_REL
    if studies_cfg_dir.is_dir():
        for sp in sorted(studies_cfg_dir.glob('*.yaml')):
            try:
                scfg = load_yaml_unique(sp)
            except Exception:
                continue
            if not isinstance(scfg, dict) or scfg.get('schema') != 'itoa-study-config/1':
                continue
            sid = str(scfg.get('id') or sp.stem)
            ds_id = str(scfg.get('dataset') or '')
            pops = [str(p) for p in (scfg.get('populations') or ([scfg['population']] if scfg.get('population') else []))]
            out_rel = str(scfg.get('output') or f'studies/{sid}').lstrip('/')
            if not out_rel.startswith('results/'):
                out_rel = f'results/{out_rel}'
            rep_rel = f'{out_rel}/STUDY_REPORT.md'
            rep_hit = locator.find(rep_rel)
            if rep_hit is not None:
                files[rep_rel] = rep_hit
            audit_rel = f'results/audits/{ds_id}/AUDIT.md' if ds_id else None
            audit_hit = locator.find(audit_rel) if audit_rel else None
            if audit_hit is not None and audit_rel is not None:
                files[audit_rel] = audit_hit
            decl_studies.append(DeclarativeStudy(
                id=sid,
                title=str(scfg.get('title') or sid),
                standing=str(scfg.get('standing') or 'unknown'),
                dataset=ds_id,
                populations=pops,
                config_rel=f'config/studies/{sp.name}',
                report_rel=rep_rel if rep_hit is not None else None,
                audit_rel=audit_rel if audit_hit is not None else None,
            ))
    decl_studies.sort(key=lambda d: (d.standing != 'prespecified_replication', d.id))

    ledger_hit = locator.find(REPLICATION_LEDGER)
    if ledger_hit is not None:
        files[REPLICATION_LEDGER] = ledger_hit

    # Discover Paired Cross-Lineage Studies (config/paired/*.yaml) and their reports
    paired_list: list[PairedStudySiteInfo] = []
    paired_cfg_dir = paths.repo_root / 'config' / 'paired'
    if paired_cfg_dir.is_dir():
        for pp in sorted(paired_cfg_dir.glob('*.yaml')):
            try:
                pcfg = load_yaml_unique(pp)
            except Exception:
                continue
            if not isinstance(pcfg, dict) or pcfg.get('schema') != 'itoa-paired-study/1':
                continue
            pid = str(pcfg.get('id') or pp.stem)
            out_rel = str(pcfg.get('output') or f'paired/{pid}').lstrip('/')
            if not out_rel.startswith('results/'):
                out_rel = f'results/{out_rel}'
            rep_rel = f'{out_rel}/PAIRED_REPORT.md'
            rep_hit = locator.find(rep_rel)
            if rep_hit is not None:
                files[rep_rel] = rep_hit
            c3b_rows: list[dict] = []
            c3b_csv = locator.find(f'{out_rel}/c3b_paired_category_contrasts.csv')
            if c3b_csv is not None:
                try:
                    with c3b_csv.open('r', encoding='utf-8', newline='') as fh:
                        for row in csv.DictReader(fh):
                            fam = str(row.get('family', ''))
                            met = str(row.get('metric', ''))
                            if not ((fam == 'polycomb' and met == 'delta_s2') or (fam == 'clock' and met == 'delta_Bc')):
                                continue
                            def _f1e5(key):
                                v = row.get(key)
                                try:
                                    x = float(v)
                                    return round(x * 1e5, 2) if x == x else None
                                except (TypeError, ValueError):
                                    return None
                            c3b_rows.append({
                                'category': str(row.get('category', '')),
                                'family': fam,
                                'metric': met,
                                'excess_a_1e5': _f1e5('excess_a'),
                                'excess_a_ci_low_1e5': _f1e5('excess_a_ci_low'),
                                'excess_a_ci_high_1e5': _f1e5('excess_a_ci_high'),
                                'excess_b_1e5': _f1e5('excess_b'),
                                'excess_b_ci_low_1e5': _f1e5('excess_b_ci_low'),
                                'excess_b_ci_high_1e5': _f1e5('excess_b_ci_high'),
                                'diff_1e5': _f1e5('diff_a_minus_b'),
                                'diff_ci_low_1e5': _f1e5('diff_ci_low'),
                                'diff_ci_high_1e5': _f1e5('diff_ci_high'),
                            })
                except Exception:
                    c3b_rows = []
            if not c3b_rows:
                pm_hit = locator.find(f'{out_rel}/paired_manifest.json') or locator.find(f'results/replication/paired/{pid}_manifest.json')
                if pm_hit is not None:
                    try:
                        pm = json.loads(pm_hit.read_text(encoding='utf-8'))
                        c3b_rows = list(pm.get('c3b_summary') or [])
                    except Exception:
                        c3b_rows = []
            paired_list.append(PairedStudySiteInfo(
                id=pid,
                title=str(pcfg.get('title') or pid),
                standing=str(pcfg.get('standing') or 'unknown'),
                dataset_a=str(pcfg.get('dataset_a') or ''),
                population_a=str(pcfg.get('population_a') or ''),
                dataset_b=str(pcfg.get('dataset_b') or ''),
                population_b=str(pcfg.get('population_b') or ''),
                report_rel=rep_rel if rep_hit is not None else None,
                c3b_rows=c3b_rows,
            ))
    paired_list.sort(key=lambda x: (x.standing != 'prespecified_replication', x.id))

    # Discover Developmental Remodeling Studies (config/developmental/*.yaml; Claim V1)
    dev_list: list[DevelopmentalStudySiteInfo] = []
    dev_cfg_dir = paths.repo_root / 'config' / 'developmental'
    if dev_cfg_dir.is_dir():
        for dp in sorted(dev_cfg_dir.glob('*.yaml')):
            try:
                dcfg = load_yaml_unique(dp)
            except Exception:
                continue
            if not isinstance(dcfg, dict) or dcfg.get('schema') != 'itoa-developmental-study/1':
                continue
            did = str(dcfg.get('id') or dp.stem)
            ds_id = str(dcfg.get('dataset') or '')
            out_rel = str(dcfg.get('output') or f'developmental/{did}').lstrip('/')
            if not out_rel.startswith('results/'):
                out_rel = f'results/{out_rel}'
            rep_rel = f'{out_rel}/DEVELOPMENTAL_REPORT.md'
            rep_hit = locator.find(rep_rel)
            if rep_hit is not None:
                files[rep_rel] = rep_hit
            audit_rel = f'results/audits/{ds_id}/AUDIT.md' if ds_id else None
            audit_hit = locator.find(audit_rel) if audit_rel else None
            if audit_hit is not None and audit_rel is not None:
                files[audit_rel] = audit_hit
            dev_list.append(DevelopmentalStudySiteInfo(
                id=did,
                title=str(dcfg.get('title') or did),
                standing=str(dcfg.get('standing') or 'unknown'),
                dataset=ds_id,
                population=str(dcfg.get('population') or ''),
                report_rel=rep_rel if rep_hit is not None else None,
                audit_rel=audit_rel if audit_hit is not None else None,
            ))
    dev_list.sort(key=lambda x: (x.standing != 'prespecified_replication', x.id))

    xc_rel = 'results/xc/XC_REPORT.md'
    xc_hit = locator.find(xc_rel)
    if xc_hit is not None:
        files[xc_rel] = xc_hit

    # Discover Wave 4 Sequencing & Single-Cell Studies (config/sequencing/*.yaml)
    seq_list: list[SequencingStudySiteInfo] = []
    seq_cfg_dir = paths.repo_root / 'config' / 'sequencing'
    if seq_cfg_dir.is_dir():
        for sp in sorted(seq_cfg_dir.glob('*.yaml')):
            try:
                scfg = load_yaml_unique(sp)
            except Exception:
                continue
            if not isinstance(scfg, dict) or scfg.get('schema') != 'itoa-sequencing-study/1':
                continue
            sid = str(scfg.get('id') or sp.stem)
            out_rel = str(scfg.get('output') or f'sequencing/{sid}').lstrip('/')
            if not out_rel.startswith('results/'):
                out_rel = f'results/{out_rel}'
            rep_rel = f'{out_rel}/SEQUENCING_REPORT.md'
            rep_hit = locator.find(rep_rel)
            if rep_hit is not None:
                files[rep_rel] = rep_hit
            seq_list.append(SequencingStudySiteInfo(
                id=sid,
                title=str(scfg.get('title') or sid),
                kind=str(scfg.get('kind') or ''),
                standing=str(scfg.get('standing') or 'unknown'),
                dataset=str(scfg.get('dataset') or ''),
                population=str(scfg.get('population') or ''),
                assembly=str(scfg.get('assembly') or ''),
                report_rel=rep_rel if rep_hit is not None else None,
            ))
    seq_list.sort(key=lambda x: x.id)

    status_rank = {s: i for i, s in enumerate(['Locked', 'Validated', 'Active', 'Exploratory', 'Unresolved',
                                               'Deferred', 'Superseded'])}
    datasets = {}
    for ds, m in sorted(manifests.items()):
        users = sorted((e for e in ents.values() if e.layer == 'dataset' and ds in e.datasets),
                       key=lambda e: (e.section != 'studies', status_rank.get(e.entry.get('research_status'), 99), e.id))
        cons = sorted((e for e in ents.values() if e.layer == 'consolidation' and ds in e.datasets),
                      key=lambda e: (status_rank.get(e.entry.get('research_status'), 99), e.id))
        datasets[ds] = DatasetInfo(ds, m, [e.id for e in users], _readme(paths, m), [e.id for e in cons])
    return SiteData(
        datasets, ents, files, CLAIMS_REGISTER if claims is not None else None, locator.bases,
        manifests_dir, registry_path,
        declarative_studies=decl_studies,
        replication_ledger=REPLICATION_LEDGER if ledger_hit is not None else None,
        paired_studies=paired_list,
        developmental_studies=dev_list,
        sequencing_studies=seq_list,
        xc_report=xc_rel if xc_hit is not None else None,
    )
