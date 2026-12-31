#!/usr/bin/env python3
"""Static inventory of input dependencies, path construction and software requirements.

For every Python file the script evaluates how paths are built (``Path(__file__).parents[n]``, ``Path.home()``,
working-directory-relative literals, absolute literals, environment variables, argparse defaults, ``/`` and
``os.path.join`` chains, and constants imported from sibling helper modules). It records each resolved path at the call
that loads it, and classifies it. R and shell scripts contribute package and command-line requirements. Nothing is
executed or imported from the analysed code.

Deterministic generation. The input is exactly the set of files tracked by git (``git ls-files``) in the checkout
given by ``--root`` (default: this repository); untracked and ignored files are never read. The output depends only on
that content and on the Python minor version (its standard-library module list). It records nothing about the machine:
no installed package versions (see config/environment/constraints-*.txt), no home-directory or workstation existence checks
(run ``itoa preflight`` for that). Regenerating from the same commit gives byte-identical files.

Usage:
    python -I -B tools/dependency_inventory.py --out docs/dependencies/dependency_inventory.json
    python -I -B tools/dependency_inventory.py --out docs/dependencies/dependency_inventory.json --check   # stale?

Static detection is not exhaustive; see the limitations section of the generated README.
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRACKED: set = set()          # repository-relative paths of tracked files and symlinks (filled by main)
TRACKED_DIRS: set = set()     # every directory that contains a tracked entry
SYMLINKS: dict = {}           # tracked symlink -> target text
LOADERS = {'open', 'read_csv', 'read_table', 'read_parquet', 'read_excel', 'read_json', 'read_feather', 'read_pickle',
           'load', 'loadtxt', 'genfromtxt', 'memmap', 'fromfile', 'read_text', 'read_bytes', 'ZipFile', 'scan_csv',
           'scan_parquet', 'read_ndjson', 'File', 'safe_load', 'read_sample_sheet', 'load_sites', 'load_counts',
           'from_config', 'loadmat', 'read_series_matrix', 'parquet_file', 'read_schema', 'listdir', 'glob', 'rglob',
           'iterdir', 'exists', 'is_file', 'is_dir', 'stat'}
WRITERS = {'to_csv', 'to_parquet', 'savefig', 'save', 'savez', 'savez_compressed', 'write_text', 'write_bytes', 'dump',
           'mkdir', 'to_json', 'export', 'to_excel'}
TOOLS = {'curl', 'wget', 'git', 'pdftoppm', 'pdfunite', 'pdffonts', 'pdfimages', 'Rscript', 'tar', 'gzip', 'bismark',
         'samtools', 'bowtie2', 'trim_galore', 'bedtools', 'wgbstools', 'tectonic', 'pdflatex', 'diskutil', 'awk',
         'zcat', 'gunzip', 'sort', 'cut', 'fastqc', 'methylDackel', 'MACS2', 'macs2', 'picard', 'deeptools'}
DIST = {'yaml': 'PyYAML', 'sklearn': 'scikit-learn', 'PIL': 'Pillow', 'py2bit': 'py2bit', 'pyarrow': 'pyarrow'}
PATHY = re.compile(r'(^|/)(data|results|analyses|archive|datasets|docs|src|scripts|design|reference|figures|tables|'
                   r'metadata|logs|_cache)(/|$)|\.(csv|tsv|txt|gz|npy|npz|parquet|json|yaml|yml|xlsx|bed|tar|zip|pdf|'
                   r'png|svg|soft|beta|md|rds|mat|2bit|py|R|sh)$')


class P:
    """A symbolic path: anchor + parts. anchor in repo, home, cwd, abs, env:<NAME>, arg:<name>, unknown."""

    def __init__(self, anchor, parts=(), note=''):
        self.anchor, self.parts, self.note = anchor, tuple(parts), note

    def join(self, *more):
        out = list(self.parts)
        for m in more:
            if m is None:
                return P('unknown', out, self.note + ' (dynamic component)')
            for x in str(m).split('/'):
                if x in ('', '.'):
                    continue
                if x == '..':
                    if not out:
                        return P('outside-repo', [], self.note)
                    out.pop()
                else:
                    out.append(x)
        return P(self.anchor, out, self.note)

    def up(self, n):
        parts = list(self.parts)
        for _ in range(n):
            if parts:
                parts.pop()
            else:
                return P('outside-repo', [], self.note)
        return P(self.anchor, parts, self.note)

    def text(self):
        rel = '/'.join(self.parts)
        return {'repo': rel or '.', 'home': '~/' + rel, 'cwd': './' + rel, 'abs': '/' + rel}.get(
            self.anchor, f'<{self.anchor}>/' + rel)


class Module:
    def __init__(self, path):
        self.path = path
        self.rel = path.relative_to(REPO)
        self.tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'), str(path))
        self.env = {}
        self.imports = {}            # local alias -> module Path (sibling helpers)
        self.import_names = {}       # name -> (module Path, attr)
        self.third_party = set()
        self.sys_path = []
        self.findings = []
        self.guarded = set()


MODCACHE = {}


def local_module(base_dir, name, extra_dirs):
    for d in [base_dir] + extra_dirs:
        f = d / (name.replace('.', '/') + '.py')
        if REPO in f.resolve().parents and str(f.resolve().relative_to(REPO)) in TRACKED:
            return f
    return None


def evaluate(node, mod, depth=0):
    """Return P, str, int or None for an expression."""
    if depth > 30:
        return None
    ev = lambda n: evaluate(n, mod, depth + 1)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == '__file__':
            return P('repo', mod.rel.parts)
        if node.id in mod.env:
            return mod.env[node.id]
        if node.id in mod.import_names:
            f, attr = mod.import_names[node.id]
            return analyse(f).env.get(attr)
        return None
    if isinstance(node, ast.JoinedStr):
        vals = [v.value if isinstance(v, ast.Constant) else None for v in node.values]
        return None if None in vals else ''.join(vals)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left, right = ev(node.left), ev(node.right)
        if isinstance(left, P):
            return left.join(right if isinstance(right, (str, P)) and not isinstance(right, P) else None)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = ev(node.left), ev(node.right)
        return a + b if isinstance(a, str) and isinstance(b, str) else None
    if isinstance(node, ast.Subscript):
        base = node.value
        if isinstance(base, ast.Name) and isinstance(node.slice, ast.Constant) and f'{base.id}[{node.slice.value}]' in mod.env:
            return mod.env[f'{base.id}[{node.slice.value}]']
        if isinstance(base, ast.Attribute) and base.attr == 'parents':
            p, i = ev(base.value), ev(node.slice)
            if isinstance(p, P) and isinstance(i, int):
                return p.up(i + 1)
        if isinstance(base, ast.Attribute) and base.attr == 'environ' or (
                isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id == 'os'):
            k = ev(node.slice)
            return P(f'env:{k}') if isinstance(k, str) else None
        return None
    if isinstance(node, ast.Attribute):
        if node.attr in ('parent',):
            p = ev(node.value)
            return p.up(1) if isinstance(p, P) else None
        if isinstance(node.value, ast.Name) and node.value.id in mod.imports:
            return analyse(mod.imports[node.value.id]).env.get(node.attr)
        return None
    if isinstance(node, ast.Call):
        f = node.func
        fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ''
        args = node.args
        if fname in ('resolve', 'absolute', 'expanduser') and isinstance(f, ast.Attribute):
            p = ev(f.value)
            if isinstance(p, str) and p.startswith('~'):
                return P('home', p[1:].strip('/').split('/'))
            return p if isinstance(p, P) else None
        if fname == 'home' and isinstance(f, ast.Attribute):
            return P('home')
        if fname in ('cwd', 'getcwd'):
            return P('cwd')
        if fname in ('Path', 'PurePath', 'PosixPath') and args:
            v = ev(args[0])
            out = to_path(v)
            for a in args[1:]:
                out = out.join(ev(a)) if isinstance(out, P) else None
            return out
        if fname == 'joinpath' and isinstance(f, ast.Attribute):
            p = ev(f.value)
            for a in args:
                p = p.join(ev(a)) if isinstance(p, P) else None
            return p
        if fname == 'join' and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute) and f.value.attr == 'path':
            vals = [ev(a) for a in args]
            base = to_path(vals[0]) if vals else None
            for v in vals[1:]:
                base = base.join(v if isinstance(v, str) else None) if isinstance(base, P) else None
            return base
        if fname in ('dirname',) and args:
            p = to_path(ev(args[0]))
            return p.up(1) if isinstance(p, P) else None
        if fname in ('abspath', 'realpath', 'str', 'fspath', 'normpath') and args:
            return ev(args[0])
        if fname == 'with_name' and isinstance(f, ast.Attribute) and args:
            p, n = ev(f.value), ev(args[0])
            return p.up(1).join(n) if isinstance(p, P) and isinstance(n, str) else None
        if fname == 'get' and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute) and f.value.attr == 'environ':
            k = ev(args[0]) if args else None
            return P(f'env:{k}', note='default ' + str(ev(args[1])) if len(args) > 1 else '')
        if fname == 'getenv' and args:
            return P(f'env:{ev(args[0])}')
    return None


def to_path(v):
    if isinstance(v, P):
        return v
    if isinstance(v, str):
        if v.startswith('~'):
            return P('home', v[1:].strip('/').split('/'))
        if v.startswith('/'):
            return P('abs', v.strip('/').split('/'))
        return P('cwd', [x for x in v.split('/') if x and x != '.'])
    return None


def analyse(path):
    path = Path(path).resolve()
    if path in MODCACHE:
        return MODCACHE[path]
    mod = Module(path)
    MODCACHE[path] = mod
    here = path.parent
    extra = []
    stdlib = set(sys.stdlib_module_names)
    unresolved_imports = set()
    for _ in range(4):                      # iterate: assignments -> sys.path -> imports, until nothing new
        before = (len(mod.env), len(mod.imports), len(mod.import_names), len(extra))
        assignments(mod)
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ('insert', 'append') \
                    and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == 'path' and node.args:
                p = evaluate(node.args[-1], mod)
                if isinstance(p, P) and p.anchor == 'repo':
                    d = REPO.joinpath(*p.parts)
                    if d not in extra:
                        extra.append(d)
                        mod.sys_path.append(p.text())
        unresolved_imports = set()
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    f = local_module(here, a.name, extra)
                    if f:
                        mod.imports[a.asname or a.name] = f
                    elif a.name.split('.')[0] not in stdlib and a.name.split('.')[0] != 'itoa':
                        unresolved_imports.add(a.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                f = local_module(here, node.module, extra)
                top = node.module.split('.')[0]
                if f:
                    for a in node.names:
                        mod.import_names[a.asname or a.name] = (f, a.name)
                    continue
                resolved_any = False                    # from <package dir> import <module> [as alias]
                for a in node.names:
                    sub = local_module(here, f'{node.module}.{a.name}', extra)
                    if sub:
                        mod.imports[a.asname or a.name] = sub
                        resolved_any = True
                if not resolved_any and top not in stdlib and top != 'itoa':
                    unresolved_imports.add(top)
        if (len(mod.env), len(mod.imports), len(mod.import_names), len(extra)) == before:
            break
    mod.third_party = unresolved_imports
    return mod


def assignments(mod):
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name) \
                        and node.value.value.id in mod.imports:          # U = M.U (re-exported module)
                    other = analyse(mod.imports[node.value.value.id])
                    if node.value.attr in other.imports:
                        mod.imports.setdefault(t.id, other.imports[node.value.attr])
                        continue
                if isinstance(t, ast.Tuple) and isinstance(node.value, (ast.GeneratorExp, ast.ListComp)) \
                        and len(node.value.generators) == 1 and isinstance(node.value.generators[0].iter, ast.Tuple) \
                        and isinstance(node.value.generators[0].target, ast.Name):
                    var = node.value.generators[0].target.id
                    consts = [evaluate(e, mod) for e in node.value.generators[0].iter.elts]
                    saved = mod.env.get(var)
                    for tt, c in zip(t.elts, consts):
                        mod.env[var] = c
                        v = evaluate(node.value.elt, mod)
                        if isinstance(tt, ast.Name) and isinstance(v, (P, str)):
                            mod.env.setdefault(tt.id, v)
                    mod.env.pop(var, None) if saved is None else mod.env.__setitem__(var, saved)
                    continue
                if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(t.elts) == len(node.value.elts):
                    for tt, vv in zip(t.elts, node.value.elts):
                        v = evaluate(vv, mod)
                        if isinstance(tt, ast.Name) and isinstance(v, (P, str)):
                            mod.env.setdefault(tt.id, v)
                    continue
                if isinstance(t, ast.Name) and isinstance(node.value, ast.Dict):   # NAME = {"key": <path>, ...}
                    for k, vv in zip(node.value.keys, node.value.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            v = evaluate(vv, mod)
                            if isinstance(v, (P, str)):
                                mod.env.setdefault(f'{t.id}[{k.value}]', v)
                    continue
                v = evaluate(node.value, mod)
                if isinstance(t, ast.Name) and isinstance(v, (P, str)):
                    mod.env.setdefault(t.id, v)
        if isinstance(node, ast.If):               # existence-guarded paths are optional
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ('exists', 'is_file', 'is_dir'):
                    p = evaluate(sub.func.value, mod)
                    if isinstance(p, P):
                        mod.guarded.add(p.text())


def classify_target(text):
    if text.startswith('~/'):
        return 'external (home directory)'
    if text.startswith('/'):
        return 'absolute path'
    t = text.lstrip('./')
    if t.startswith('data/annotations') or re.search(r'data/(E0\d\d|GPL\d+)', t):
        return 'reference annotation'
    if t.startswith('data/'):
        return 'dataset input'
    if t.startswith('results/') or re.match(r'analyses/.+/(results|reference|metadata)/', t):
        return 'generated result'
    if t.startswith(('src/', 'analyses/', 'experiments/', 'config/', 'scripts/', 'design', 'docs/')) or t.endswith(('.py', '.R', '.sh', '.mplstyle')):
        return 'code or configuration'
    return 'other'


def scan_python(path, findings, software):
    mod = analyse(path)
    rel = str(mod.rel)
    for tp in mod.third_party:
        software['python'][tp].add(rel)
    for name, v in sorted(mod.env.items()):          # path constants anchored outside the repository
        if isinstance(v, P) and (v.anchor in ('home', 'abs') or v.anchor.startswith('env:')) and v.parts:
            findings.append(dict(file=rel, line=None, kind='path constant', anchor=v.anchor.split(':')[0],
                                 construction=name, target=v.text(), loader='constant'))
    for sp in mod.sys_path:
        findings.append(dict(file=rel, line=None, kind='sys.path mutation', construction=sp, anchor=sp.split('/')[0]))
    for node in ast.walk(mod.tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ''
        if fname in ('run', 'Popen', 'check_output', 'check_call') and node.args:
            a0 = node.args[0]
            first = a0.elts[0] if isinstance(a0, (ast.List, ast.Tuple)) and a0.elts else a0
            v = evaluate(first, mod)
            if isinstance(v, str) and v.split()[0] in TOOLS:
                software['cli'][v.split()[0]].add(rel)
        if fname == 'add_argument':
            for kw in node.keywords:
                if kw.arg == 'default':
                    v = evaluate(kw.value, mod)
                    p = v if isinstance(v, P) else to_path(v) if isinstance(v, str) and PATHY.search(v) else None
                    if p:
                        findings.append(dict(file=rel, line=node.lineno, kind='argparse default', anchor=p.anchor.split(':')[0],
                                             construction=ast.unparse(kw.value)[:160], target=p.text(), loader='argument'))
            continue
        role = 'input' if fname in LOADERS else 'output' if fname in WRITERS else None
        if role is None:
            continue
        cand = node.args[0] if node.args else (f.value if isinstance(f, ast.Attribute) else None)
        if fname in ('read_text', 'read_bytes', 'exists', 'is_file', 'is_dir', 'iterdir', 'glob', 'rglob', 'stat', 'mkdir',
                     'write_text', 'write_bytes') and isinstance(f, ast.Attribute):
            cand = f.value
        if cand is None:
            continue
        v = evaluate(cand, mod)
        p = v if isinstance(v, P) else to_path(v) if isinstance(v, str) and PATHY.search(v) else None
        if p is None:
            if isinstance(cand, (ast.Name, ast.Attribute, ast.BinOp, ast.Call, ast.Subscript, ast.JoinedStr)) and role == 'input' \
                    and fname not in ('exists', 'is_file', 'is_dir', 'stat', 'load', 'safe_load', 'File'):
                kind = 'input via parameter or runtime value' if isinstance(cand, ast.Name) and cand.id not in mod.env \
                    else 'input (unresolved expression)'
                findings.append(dict(file=rel, line=node.lineno, kind=kind, anchor='unknown',
                                     construction=ast.unparse(cand)[:160], target=None, loader=fname))
            continue
        findings.append(dict(file=rel, line=node.lineno, kind=role, anchor=p.anchor.split(':')[0],
                             construction=ast.unparse(cand)[:160], target=p.text(), loader=fname,
                             guarded=p.text() in mod.guarded or fname in ('exists', 'is_file', 'is_dir')))


def scan_other(path, software):
    rel = str(path.relative_to(REPO))
    text = path.read_text(encoding='utf-8', errors='replace')
    if path.suffix in ('.R', '.r'):
        for m in re.finditer(r'(?:library|require|requireNamespace)\(\s*["\']?([A-Za-z0-9.]+)', text):
            software['r'][m.group(1)].add(rel)
        for m in re.finditer(r'\b([A-Za-z][A-Za-z0-9.]+)::', text):
            software['r'][m.group(1)].add(rel)
    for tool in TOOLS:
        if re.search(rf'(^|[\s;|&(]){re.escape(tool)}\b', text, re.M) and (path.suffix == '.sh' or tool in ('Rscript',)):
            software['cli'][tool].add(rel)


INACTIVE = {'Superseded', 'Deferred', 'historical', 'third-party reference (not executed)'}
_INDEX: list = []                   # registry location index (prefix, entity, role), longest prefix first


def load_attribution(root):
    """Study attribution comes from the registry (analyses/studies.yaml), not from a list kept here."""
    registry = Path(root) / 'analyses' / 'studies.yaml'
    if not registry.exists():
        _INDEX.clear()
        return {}
    sys.path.insert(0, str(Path(root) / 'src'))
    from itoa.registry import entities, load_registry, location_index
    reg = load_registry(registry)
    _INDEX[:] = location_index(reg)
    return entities(reg)


def study_of(rel, ents=None):
    """(entity id, status): research_status for studies and experiments, 'package' for tooling, or a location role."""
    for prefix, eid, role in _INDEX:
        if rel == prefix or rel.startswith(prefix + '/'):
            if role == 'third_party':
                return eid, 'third-party reference (not executed)'
            if role == 'historical':
                return eid, 'historical'
            section, entry = (ents or {}).get(eid, ('studies', {}))
            if entry.get('kind') == 'tooling':
                return eid, 'package'
            return eid, entry.get('research_status', 'unknown')
    return 'unattributed', 'unattributed'


def summary_text(inv):
    rows = inv['dependencies']
    live = [r for r in rows if r['study_status'] not in INACTIVE]
    L = ['# Dependency inventory (generated: do not edit)', '',
         'Generated by `tools/dependency_inventory.py` from static analysis of the Python, R and shell files tracked by',
         'git. The full machine-readable record is `dependency_inventory.json` (one row per path construction or I/O call).',
         'Both files are generated output, distinct from the manually maintained records (the study registry',
         '`analyses/studies.yaml`, the dataset manifests and the documentation). Do not edit them; regenerate them.', '',
         '## Generation procedure', '',
         '```sh',
         'python -I -B tools/dependency_inventory.py --out docs/dependencies/dependency_inventory.json          # regenerate',
         'python -I -B tools/dependency_inventory.py --out docs/dependencies/dependency_inventory.json --check  # stale?',
         '```', '',
         '- **Input.** Exactly the files tracked by git; untracked and ignored files are never read.',
         f"- **Deterministic.** Same commit and Python minor version ({inv['generation']['python_minor']}; it fixes the",
         '  standard-library module list) give byte-identical output.',
         '- **Machine-independent.** No installed versions (see `config/environment/`), no home-directory or workstation checks.',
         '  `exists_in_fresh_clone` is computed from the tracked tree, following tracked symlinks. Whether an input exists',
         '  on a given machine is answered by `itoa preflight`, not here.', '',
         f"Files scanned: {inv['files_scanned']}. Parse errors: {len(inv['parse_errors'])}.", '',
         '## Limitations: this inventory is not exhaustive', '',
         '- **What is evaluated.** Paths built from `__file__`, the working directory, the home directory, environment',
         '  variables, argparse defaults, `/` and `os.path.join` chains (including `..`), dictionaries and constants imported',
         '  from sibling helper modules.',
         '- **What is flagged, not resolved.** Paths built at run time (loops, f-strings, arguments) and paths passed to',
         '  package readers through function parameters.',
         '- **What is not seen at all.**',
         '  - Notebooks (`.ipynb`), YAML/JSON configuration files (for example `config/datasets/*/config.yaml`) and Markdown',
         '    instructions; scripts started by other scripts (`subprocess`, shell pipelines) are linked only when a shell',
         '    script names the tool.',
         '  - Dynamic imports (`importlib`), `eval`, data read inside third-party libraries, and network downloads whose',
         '    URLs are assembled at run time.',
         '  - R package dependencies loaded indirectly, and command-line tools called from Python through `subprocess`',
         '    (only shell and R scripts are scanned for tools).',
         '  - Files that are absent from git (withheld or local-only material) and code outside the repository.',
         '- **Study attribution** comes from the `locations` of the study registry (longest matching prefix).',
         '- **Authority.** The study registry (`analyses/studies.yaml`) is the curated statement of each study\'s inputs;',
         '  this inventory is evidence for curating it, not a substitute.', '',
         '## Rows by classification', '', '| Classification | Rows |', '|---|---:|']
    L += [f'| {k} | {v} |' for k, v in inv['summary_by_classification'].items()]
    def table(title, sel, cols):
        L.extend(['', f'## {title}', ''])
        if not sel:
            L.append('None.'); return
        L.append('| ' + ' | '.join(c for c, _ in cols) + ' |'); L.append('|' + '---|' * len(cols))
        for r in sel:
            L.append('| ' + ' | '.join(str(f(r)).replace('|', '/') for _, f in cols) + ' |')
    anchors = defaultdict(lambda: defaultdict(int))
    for r in live:
        if r['kind'] in ('input', 'argparse default') and r.get('target'):
            anchors[r['study']][r['anchor']] += 1
    table('How active studies anchor their input paths (input rows)', sorted(anchors.items()),
          [('Study', lambda x: x[0]), ('repo (__file__-relative)', lambda x: x[1].get('repo', 0)),
           ('working directory', lambda x: x[1].get('cwd', 0)), ('home directory', lambda x: x[1].get('home', 0)),
           ('absolute', lambda x: x[1].get('abs', 0)), ('environment', lambda x: x[1].get('env', 0))])
    ext = {}
    for r in live:
        if r.get('target', '') and r['anchor'] == 'home':
            ext.setdefault((r['target'], r['classification']), set()).add(r['study'])
    table('Inputs outside the repository (home directory)', sorted(ext.items()),
          [('Path', lambda x: f'`{x[0][0]}`'), ('Classification', lambda x: x[0][1]), ('Studies', lambda x: ', '.join(sorted(x[1])))])
    cross = {}
    for r in live:
        t = r.get('target') or ''
        if r['kind'] == 'input' and r['anchor'] == 'repo' and r['target_class'] == 'generated result':
            owner = 'results' if t.startswith('results/') else '/'.join(t.split('/')[:3])
            if not r['file'].startswith(owner):
                cross.setdefault((r['study'], '/'.join(t.split('/')[:3])), set()).add(r['file'])
    table('Dependencies on results generated by another study', sorted(cross.items()),
          [('Study', lambda x: x[0][0]), ('Reads from', lambda x: f'`{x[0][1]}`'), ('Files', lambda x: len(x[1]))])
    miss = defaultdict(set)
    for r in live:
        if r['classification'] == 'required' and r['anchor'] == 'repo' and r['exists_in_fresh_clone'] is False:
            miss[r['study']].add('/'.join(r['target'].split('/')[:3]))
    table('Required inputs absent from a fresh clone (by study and top folder)', sorted(miss.items()),
          [('Study', lambda x: x[0]), ('Folders', lambda x: ', '.join(f'`{f}`' for f in sorted(x[1])[:8]) + (' ...' if len(x[1]) > 8 else ''))])
    unres = [r for r in live if r['classification'].startswith('unresolved')]
    by = defaultdict(list)
    for r in unres:
        by[(r['study'], r['classification'])].append(f"{r['file']}:{r['line']}")
    table('Unresolved dependencies (active code)', sorted(by.items()),
          [('Study', lambda x: x[0][0]), ('Kind', lambda x: x[0][1]), ('Rows', lambda x: len(x[1])), ('Examples', lambda x: ', '.join(x[1][:3]))])
    sw = inv['software']
    table('Python packages imported', sorted(sw['python'].items()),
          [('Module', lambda x: x[0]), ('Distribution', lambda x: x[1].get('distribution')), ('Installed', lambda x: x[1].get('installed_version')),
           ('Files', lambda x: len(x[1]['used_by']))])
    own_cli = {k: [f for f in v if 'reference_code' not in f] for k, v in sw['cli'].items()}
    own_cli = {k: v for k, v in own_cli.items() if v}
    table('Command-line tools used by our code', sorted(own_cli.items()),
          [('Tool', lambda x: x[0]), ('Files', lambda x: ', '.join(x[1][:4]) + (' ...' if len(x[1]) > 4 else ''))])
    L.extend(['', 'Tools used only by the third-party reference code (not executed): '
              + ', '.join(sorted(k for k in sw['cli'] if k not in own_cli)) + '.'])
    own_r = {k: v for k, v in sw['r'].items() if any('reference_code' not in f for f in v)}
    table('R packages used outside the third-party reference code', sorted(own_r.items()), [('Package', lambda x: x[0]), ('Files', lambda x: ', '.join(x[1]))])
    L.extend(['', f"R packages referenced only by the third-party reference code (not executed): {len(sw['r']) - len(own_r)}.", ''])
    broken = [s for s in inv['symlinks'] if not s['resolves_in_fresh_clone']]
    table('Symlinks that do not resolve in a fresh clone', broken, [('Link', lambda x: f"`{x['path']}`"), ('Target', lambda x: f"`{x['target']}`")])
    return '\n'.join(L) + '\n'


def git_tracked(root):
    """(files, symlinks) tracked by git under root, as repository-relative strings."""
    out = subprocess.run(['git', '-C', str(root), 'ls-files', '-s', '-z'], capture_output=True, check=True).stdout
    files, links = [], {}
    for rec in out.decode().split('\0'):
        if not rec:
            continue
        meta, rel = rec.split('\t', 1)
        if meta.split()[0] == '120000':
            links[rel] = os.readlink(root / rel)
        files.append(rel)
    return sorted(files), links


def tracked_exists(rel, depth=0):
    """Would ``rel`` exist in a fresh clone? Follows tracked symlinks textually; never looks at the working tree."""
    rel = os.path.normpath(rel)
    if rel in ('.', ''):
        return True
    if rel in TRACKED or rel in TRACKED_DIRS:
        if rel in SYMLINKS and depth < 8:
            return tracked_exists(os.path.join(os.path.dirname(rel), SYMLINKS[rel]), depth + 1)
        return True
    parts = rel.split('/')
    for i in range(1, len(parts)):
        head = '/'.join(parts[:i])
        if head in SYMLINKS and depth < 8:
            return tracked_exists(os.path.join(os.path.dirname(head), SYMLINKS[head], *parts[i:]), depth + 1)
    return False


def build(root):
    global REPO
    REPO = Path(root).resolve()
    MODCACHE.clear()
    files_all, links = git_tracked(REPO)
    TRACKED.clear(); TRACKED.update(files_all)
    SYMLINKS.clear(); SYMLINKS.update(links)
    TRACKED_DIRS.clear()
    for rel in files_all:
        parts = rel.split('/')
        TRACKED_DIRS.update('/'.join(parts[:i]) for i in range(1, len(parts)))
    files = [REPO / rel for rel in files_all if rel not in links and Path(rel).suffix in ('.py', '.R', '.r', '.sh')]
    ents = load_attribution(REPO)
    findings, software = [], {'python': defaultdict(set), 'r': defaultdict(set), 'cli': defaultdict(set)}
    errors = []
    for f in files:
        try:
            if f.suffix == '.py':
                scan_python(f, findings, software)
            scan_other(f, software)
        except SyntaxError as e:
            errors.append(dict(file=str(f.relative_to(REPO)), error=str(e)))
    rows = []
    for d in findings:
        sid, status = study_of(d['file'], ents)
        t = d.get('target')
        cls_target = classify_target(t) if t else 'unresolved'
        exists_clone = None
        if t and d['anchor'] == 'repo':
            exists_clone = tracked_exists(t)
        elif t and d['anchor'] in ('home', 'abs'):
            exists_clone = False
        # classification
        if d['kind'] == 'sys.path mutation':
            cls = 'required (import path)'
        elif d['kind'] == 'output':
            cls = 'output'
        elif 'z.read(' in d.get('construction', '') or '.open(' in d.get('construction', '') and 'zip' in d.get('construction', '').lower():
            cls = 'archive member (inherits the archive dependency)'
        elif status in INACTIVE:
            cls = 'inactive (superseded, deferred, historical copy or third-party)'
        elif 'args.' in d.get('construction', '') or d.get('construction', '').startswith('args'):
            cls = 'command-line argument'
        elif not t and (d['kind'] == 'input via parameter or runtime value' or status == 'package'):
            cls = 'parameter (path supplied by caller)'
        elif d['anchor'] == 'unknown' and t:
            cls = 'unresolved (runtime path; not determinable statically)'
        elif not t or d['anchor'] in ('unknown', 'outside-repo'):
            cls = 'unresolved'
        elif t.startswith('~/Downloads'):
            cls = 'restricted (private input outside the repository)'
        elif d.get('guarded'):
            cls = 'optional'
        else:
            cls = 'required'
        rows.append(dict(d, study=sid, study_status=status, target_class=cls_target, classification=cls,
                         exists_in_fresh_clone=exists_clone))
    local_names = {Path(f).stem for f in files_all if f.endswith('.py')}
    local_runtime = {k: sorted(v) for k, v in sorted(software["python"].items()) if k in local_names}
    for k in local_runtime:
        software['python'].pop(k)
    summary = defaultdict(int)
    for r in rows:
        summary[r['classification']] += 1
    out = dict(
        schema='itoa-dependency-inventory/2',
        generated_by='tools/dependency_inventory.py',
        generation=dict(command='python -I -B tools/dependency_inventory.py --out docs/dependencies/dependency_inventory.json',
                        input='files tracked by git (git ls-files); untracked and ignored files are not read',
                        python_minor=f'{sys.version_info.major}.{sys.version_info.minor}',
                        machine_independent=True, exhaustive=False),
        files_scanned=len(files), parse_errors=errors,
        summary_by_classification=dict(sorted(summary.items())),
        dependencies=rows,
        software=dict(
            python={k: dict(distribution=DIST.get(k, k), used_by=sorted(v)) for k, v in sorted(software['python'].items())},
            python_local_modules_on_runtime_path=local_runtime,
            r={k: sorted(v) for k, v in sorted(software['r'].items())},
            cli={k: sorted(v) for k, v in sorted(software['cli'].items())}),
        symlinks=[dict(path=rel, target=tgt, resolves_in_fresh_clone=tracked_exists(os.path.join(os.path.dirname(rel), tgt)))
                  for rel, tgt in sorted(links.items())])
    return out


def main():
    ap = argparse.ArgumentParser(description='Static dependency inventory (deterministic; tracked files only).')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=REPO, help='git checkout to scan (default: this repository)')
    ap.add_argument('--check', action='store_true', help='do not write; exit 1 if the files at --out are stale')
    args = ap.parse_args()
    inv = build(args.root)
    text = json.dumps(inv, indent=1, default=str) + '\n'
    md = summary_text(inv)
    if args.check:
        readme = args.out.with_name('README.md')
        stale = [str(p) for p, t in ((args.out, text), (readme, md)) if not p.exists() or p.read_text() != t]
        print('stale: ' + ', '.join(stale) if stale else 'up to date')
        sys.exit(1 if stale else 0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    args.out.with_name('README.md').write_text(md)
    print(json.dumps(dict(files=inv['files_scanned'], findings=len(inv['dependencies']),
                          parse_errors=len(inv['parse_errors']), summary=inv['summary_by_classification']), indent=1))


if __name__ == '__main__':
    main()
