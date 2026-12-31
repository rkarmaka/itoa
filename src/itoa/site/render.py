"""HTML pages of the dataset site, and the build entry point (I/O only).

Every value on a page is copied from a manifest, from ``analyses/studies.yaml`` or from a file found on disk; nothing
here computes, ranks or interprets a result. Pages link to figures where they are (or to copies, with
``copy_figures``) and open from disk without a server.
"""
from __future__ import annotations

import html
import os
import re
import shutil
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import quote, unquote

from ..paths import PathConfig
from .assets import CSS, JS
from .collect import FIGURE_EXTS, IMAGE_EXTS, DatasetInfo, Entity, Figure, SiteData, collect
from .markdown import _UNSAFE_SCHEME, to_html

MARKER = '.itoa-site'
STATUS_ORDER = ('Locked', 'Validated', 'Active', 'Exploratory', 'Unresolved', 'Deferred', 'Superseded')
NO_INTERPRETATION = ('Every value here is copied from the dataset manifests, the study registry or files found on '
                     'disk. Statuses, limitations and legends are the recorded ones; this site adds no interpretation.')


class SiteError(ValueError):
    """The site cannot be written (for example, the output folder holds files the site did not make)."""


def _e(x) -> str:
    return html.escape('' if x is None else str(x))


def _url(target, page_dir: Path) -> str:
    return quote(Path(os.path.relpath(target, page_dir)).as_posix())


def _size(n) -> str:
    if isinstance(n, bool) or not isinstance(n, int):
        return ''
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or unit == 'TB':
            return f'{n:,} B' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024


def _v(v) -> str:
    """A manifest or registry value as HTML."""
    if v is None:
        return '<span class="muted">not recorded</span>'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, int):
        return f'{v:,}'
    if isinstance(v, str):
        return '<span class="unknown">unknown</span>' if v.strip().lower() == 'unknown' else _e(v)
    if isinstance(v, list):
        if not v:
            return '<span class="muted">none</span>'
        if len(v) == 1:
            return _v(v[0])
        if all(isinstance(x, (str, int, float)) for x in v) and sum(len(str(x)) for x in v) < 90:
            return ', '.join(_v(x) for x in v)
        return '<ul>' + ''.join(f'<li>{_v(x)}</li>' for x in v) + '</ul>'
    if isinstance(v, dict):
        return '<dl class="kv">' + ''.join(f'<dt>{_e(k)}</dt><dd>{_v(x)}</dd>' for k, x in v.items()) + '</dl>'
    return _e(v)


def _facts(rows) -> str:
    body = ''.join(f'<dt>{_e(k)}</dt><dd>{v}</dd>' for k, v in rows if v not in (None, ''))
    return f'<dl class="facts">{body}</dl>' if body else ''


def _status_badge(status, href=None, label=None, title=None) -> str:
    cls = f'badge st-{status}' if status in STATUS_ORDER else 'badge'
    text = _e(label if label is not None else (status or 'no status'))
    t = f' title="{_e(title)}"' if title else ''
    return f'<a class="{cls}" href="{href}"{t}>{text}</a>' if href else f'<span class="{cls}"{t}>{text}</span>'


def _clip(text, n) -> str:
    """Shortened text as HTML, with the full text in a tooltip when it was shortened."""
    full = ' '.join(str(text or '').split())
    short = _short(full, n)
    return _e(short) if short == full else f'<span title="{_e(full)}">{_e(short)}</span>'


def _short(text, n=90) -> str:
    text = ' '.join(str(text or '').split())
    return text if len(text) <= n else text[:n - 1].rstrip() + '…'


class Site:
    def __init__(self, data: SiteData, out: Path, copy_figures: bool = False):
        self.data, self.out, self.copy = data, out, copy_figures
        self.copied: dict[str, Path] = {}
        self.today = date.today().isoformat()
        self.docs = {rel: p for rel, p in data.files.items() if rel.lower().endswith('.md')}
        self.doc_by_abs = {os.path.abspath(p): rel for rel, p in self.docs.items()}
        self.file_by_abs = {os.path.abspath(p): rel for rel, p in data.files.items()}
        self.home = {
            eid: (f'consolidation.html#a-{eid}' if e.layer == 'consolidation' else f'datasets/{e.datasets[0]}.html#a-{eid}')
            for eid, e in data.entities.items()
        }
        self.has_consolidation = any(e.layer == 'consolidation' for e in data.entities.values()) or bool(data.replication_ledger or data.xc_report)
        self.used_by = defaultdict(set)
        for eid, e in data.entities.items():
            for rel in [r for r, ok in e.docs if ok] + e.legends + [f.legend for f in e.figures if f.legend]:
                self.used_by[rel].add(eid)

    # ----------------------------------------------------------------------------------------------- locations
    def dataset_page(self, ds: str) -> Path:
        return self.out / 'datasets' / f'{ds}.html'

    def doc_page(self, rel: str) -> Path:
        return self.out / 'docs' / f'{rel}.html'

    def file_url(self, rel: str, absolute: Path, page_dir: Path) -> str:
        target = absolute
        if self.copy:
            if rel not in self.copied:
                dest = self.out / 'files' / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(absolute, dest)
                self.copied[rel] = dest
            target = self.copied[rel]
        return _url(target, page_dir)

    def in_site(self, href: str, page_dir: Path) -> str:
        """URL of a site-relative path (``datasets/X.html#a``) from a page directory."""
        path, _, frag = href.partition('#')
        return _url(self.out / path, page_dir) + (f'#{frag}' if frag else '')

    def _rel_to_base(self, path: Path) -> str | None:
        rp = path.resolve()
        for _, repo, results in self.data.bases:
            try:
                return 'results/' + rp.relative_to(results.resolve()).as_posix()
            except ValueError:
                pass
            try:
                return rp.relative_to(repo.resolve()).as_posix()
            except ValueError:
                pass
        return None

    def markdown(self, source: Path, page_dir: Path) -> str:
        def link(target: str):
            if re.match(r'^[a-z][a-z0-9+.-]*:', target, re.I) or target.startswith('#'):
                return target
            path, _, frag = target.partition('#')
            frag = f'#{frag}' if frag else ''
            p = os.path.abspath(os.path.join(source.parent, unquote(path)))
            if p in self.doc_by_abs:
                return _url(self.doc_page(self.doc_by_abs[p]), page_dir) + frag
            if p in self.file_by_abs:
                return self.file_url(self.file_by_abs[p], Path(p), page_dir) + frag
            if os.path.exists(p):
                if self.copy and os.path.isfile(p):
                    rel = self._rel_to_base(Path(p))
                    if rel is not None:
                        return self.file_url(rel, Path(p), page_dir) + frag
                return _url(p, page_dir) + frag
            return None
        try:
            text = Path(source).read_text(encoding='utf-8', errors='replace')
        except OSError as e:
            return f'<p class="muted">Cannot read {_e(source.name)}: {_e(e)}</p>'
        if source.suffix.lower() != '.md':
            return f'<pre>{_e(text)}</pre>'
        return to_html(text, link)

    # ----------------------------------------------------------------------------------------------- layout
    def page(self, title: str, body: str, page_dir: Path, crumbs: str = '', pager: str = '', active_nav: str = '') -> str:
        css, js = _url(self.out / 'assets' / 'site.css', page_dir), _url(self.out / 'assets' / 'site.js', page_dir)
        index = _url(self.out / 'index.html', page_dir)
        cons_link = ''
        if self.has_consolidation:
            cons = _url(self.out / 'consolidation.html', page_dir)
            cls_l1 = ' class="active"' if active_nav == 'datasets' else ''
            cls_l2 = ' class="active"' if active_nav == 'consolidation' else ''
            cons_link = (f'<nav class="nav"><a href="{index}"{cls_l1}>Layer 1: Datasets</a>'
                         f'<a href="{cons}"{cls_l2}>Layer 2: Consolidation</a></nav>')
        bases = ', '.join(_e(label) for label, _, _ in self.data.bases)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)} · ITOA datasets</title>
<link rel="stylesheet" href="{css}">
</head>
<body>
<header class="top"><a class="brand" href="{index}">ITOA datasets</a>{cons_link}<span class="crumbs">{crumbs}</span>{pager}</header>
<main>
{body}
</main>
<footer>Built {self.today} with <code>python -m itoa.cli site</code> from <code>config/manifests</code> and
<code>analyses/studies.yaml</code>; figures searched in: {bases}. {_e(NO_INTERPRETATION)}</footer>
<script src="{js}"></script>
</body>
</html>
"""

    # ----------------------------------------------------------------------------------------------- index
    def figure_count(self, info: DatasetInfo) -> int:
        return sum(len(self.data.entities[eid].figures) for eid in info.entities)

    def index(self) -> str:
        page_dir = self.out
        ds_all = self.data.datasets
        used = sum(1 for d in ds_all.values() if d.entities)
        n_fig = sum(len(e.figures) for e in self.data.entities.values())
        options = defaultdict(set)
        rows = []
        for ds, info in ds_all.items():
            m = info.manifest
            org = (m.get('organism') or {}).get('name') or ''
            design = (m.get('design') or {}).get('type') or ''
            mod = m.get('modality') or {}
            assay = mod.get('assay') or mod.get('type') or ''
            bio = m.get('biosample') or {}
            for k, val in (('organism', org), ('design', design), ('assay', assay)):
                options[k].add(val)
            n = (m.get('design') or {}).get('n_samples')
            chips = ''.join(_status_badge(self.data.entities[eid].entry.get('research_status'),
                                          href=self.in_site(f'datasets/{ds}.html#a-{eid}', page_dir), label=eid,
                                          title=self.data.entities[eid].entry.get('title'))
                            for eid in info.entities)
            figs = self.figure_count(info)
            text = ' '.join(str(x) for x in (ds, m.get('title'), org, bio.get('tissue'), bio.get('cell_type'), assay,
                                             mod.get('platform'), design, ' '.join(info.entities))).lower()
            rows.append(
                f'<tr data-organism="{_e(org)}" data-design="{_e(design)}" data-assay="{_e(assay)}" '
                f'data-used="{int(bool(info.entities))}" data-text="{_e(text)}">'
                f'<td class="id"><a href="datasets/{quote(ds)}.html">{_e(ds)}</a></td>'
                f'<td>{_e(m.get("title"))}</td>'
                f'<td>{_clip(bio.get("tissue"), 48)}<div class="sub">{_clip(bio.get("cell_type"), 70)}</div></td>'
                f'<td>{_clip(assay, 60)}<div class="sub">{_e(org)}</div></td>'
                f'<td>{_e(design)}</td>'
                f'<td class="num" data-v="{n if isinstance(n, int) and not isinstance(n, bool) else ""}">{_v(n) if n is not None else ""}</td>'
                f'<td><div class="chips">{chips}</div></td>'
                f'<td class="num" data-v="{figs}">{figs or ""}</td></tr>')

        def select(key, label):
            opts = ''.join(f'<option value="{_e(o)}">{_e(o)}</option>' for o in sorted(options[key]) if o)
            return (f'<select data-filter="{key}" aria-label="{label}"><option value="">{label}: all</option>'
                    f'{opts}</select>')

        l1_ents = sorted((e for e in self.data.entities.values() if e.layer == 'dataset'),
                         key=lambda e: (e.section != 'studies', STATUS_ORDER.index(e.entry['research_status'])
                                        if e.entry.get('research_status') in STATUS_ORDER else 99, e.id))
        l2_ents = sorted((e for e in self.data.entities.values() if e.layer == 'consolidation'),
                         key=lambda e: (STATUS_ORDER.index(e.entry['research_status'])
                                        if e.entry.get('research_status') in STATUS_ORDER else 99, e.id))
        n_fig_l1 = sum(len(e.figures) for e in l1_ents)
        n_fig_l2 = sum(len(e.figures) for e in l2_ents)

        def ds_links(e):
            if e.layer == 'consolidation':
                return f'{len(e.datasets)} datasets'
            return ', '.join(f'<a href="datasets/{quote(d)}.html#a-{quote(e.id)}">{_e(d)}</a>' for d in e.datasets)

        erows = ''.join(
            f'<tr><td class="id"><a href="{self.in_site(self.home[e.id], page_dir)}">{_e(e.id)}</a></td>'
            f'<td>{_e(e.entry.get("title"))}</td><td>{"study" if e.section == "studies" else "experiment"}</td>'
            f'<td data-v="{_e(e.entry.get("research_status"))}">{_status_badge(e.entry.get("research_status"))}</td>'
            f'<td>{ds_links(e)}</td>'
            f'<td class="num" data-v="{len(e.figures)}">{len(e.figures) or ""}</td></tr>' for e in l1_ents)

        layer_cards = ''
        if self.has_consolidation:
            layer_cards = (
                f'<div class="layer-grid">'
                f'<div class="layer-card"><h3>Layer 1 · Individual Datasets</h3>'
                f'<p>Each dataset page below shows only that dataset\'s own standardized analyses, reports, and '
                f'dataset-specific figures ({used} analyzed datasets · {len(l1_ents)} studies/experiments · {n_fig_l1} figures).</p></div>'
                f'<div class="layer-card"><h3><a href="consolidation.html">Layer 2 · Cross-Study Comparison &amp; Consolidation →</a></h3>'
                f'<p>Cross-cohort comparisons (<code>XC</code>), master Replication Ledger, and synthesis figures '
                f'({len(l2_ents)} consolidation studies · {n_fig_l2} synthesis figures) kept separate from individual dataset pages.</p></div>'
                f'</div>'
            )

        l2_summary_block = ''
        if l2_ents:
            l2_rows = ''.join(
                f'<tr><td class="id"><a href="{self.in_site(self.home[e.id], page_dir)}">{_e(e.id)}</a></td>'
                f'<td>{_e(e.entry.get("title"))}</td>'
                f'<td data-v="{_e(e.entry.get("research_status"))}">{_status_badge(e.entry.get("research_status"))}</td>'
                f'<td>{len(e.datasets)} datasets</td>'
                f'<td class="num" data-v="{len(e.figures)}">{len(e.figures) or ""}</td></tr>' for e in l2_ents)
            l2_summary_block = (
                f'<h2 id="consolidation">Layer 2: Comparison &amp; Consolidation <span class="count">{len(l2_ents)}</span></h2>'
                f'<p class="note">Cross-study synthesis and concordance live on <a href="consolidation.html"><code>consolidation.html</code></a> '
                f'so individual dataset pages stay dedicated to Layer 1 analyses.</p>'
                f'<div class="table-wrap"><table class="sortable"><thead><tr><th data-sort="text">Id</th>'
                f'<th data-sort="text">Title</th><th data-sort="text">Research status</th><th>Scope</th>'
                f'<th data-sort="num">Figures</th></tr></thead><tbody>{l2_rows}</tbody></table></div>'
            )

        no_fig = ('' if n_fig else
                  '<p class="callout warn">No figure files were found in the registered output folders. Figures are '
                  'not tracked by git; build with <code>--figures-root &lt;research checkout&gt;</code> to include a '
                  'checkout that holds them.</p>')
        decl_block = ''
        if self.data.declarative_studies or self.data.replication_ledger:
            ledger_note = ''
            if self.data.replication_ledger:
                lurl = _url(self.doc_page(self.data.replication_ledger), page_dir)
                ledger_note = (f'<p class="callout"><strong>Cross-study Replication Ledger:</strong> '
                               f'<a href="{lurl}"><code>{_e(self.data.replication_ledger)}</code></a> '
                               f'(generated by <code>python -m itoa.cli synthesis</code>; separates '
                               f'<code>prespecified_replication</code> from <code>exploratory</code>).</p>')
            drows = []
            for ds_study in self.data.declarative_studies:
                rep_cell = (f'<a href="{_url(self.doc_page(ds_study.report_rel), page_dir)}">STUDY_REPORT.md</a>'
                            if ds_study.report_rel else '<span class="muted">not run</span>')
                ds_cell = (f'<a href="datasets/{quote(ds_study.dataset)}.html">{_e(ds_study.dataset)}</a>'
                           if ds_study.dataset in self.data.datasets else _e(ds_study.dataset))
                st_badge = f'<span class="badge">{_e(ds_study.standing)}</span>'
                drows.append(
                    f'<tr><td class="id"><code>{_e(ds_study.id)}</code></td><td>{_e(ds_study.title)}</td>'
                    f'<td>{st_badge}</td><td>{ds_cell}</td><td>{_e(", ".join(ds_study.populations))}</td>'
                    f'<td>{rep_cell}</td></tr>'
                )
            dtable = (f'<div class="table-wrap"><table class="sortable"><thead><tr><th data-sort="text">Study ID</th>'
                      f'<th data-sort="text">Title</th><th data-sort="text">Study Standing</th>'
                      f'<th data-sort="text">Dataset</th><th>Populations</th><th>Report</th></tr></thead>'
                      f'<tbody>{"".join(drows)}</tbody></table></div>') if drows else ''
            paired_block = ''
            if self.data.paired_studies:
                def _fmt_excess(val, lo=None, hi=None):
                    if val is None:
                        return '<span class="muted">n/a</span>'
                    if lo is not None and hi is not None:
                        return f'{val:+.2f} [{lo:+.2f}, {hi:+.2f}]'
                    return f'{val:+.2f}'

                prows = []
                for ps in self.data.paired_studies:
                    rep_cell = (f'<a href="{_url(self.doc_page(ps.report_rel), page_dir)}">PAIRED_REPORT.md</a>'
                                if ps.report_rel else '<span class="muted">not run</span>')
                    prc = next(
                        (r for r in (ps.c3b_rows or []) if r.get('category') == 'PC_PRC2_ESC' and r.get('metric') == 'delta_s2'),
                        None,
                    )
                    if prc:
                        pop_a_cell = (f'<code>{_e(ps.population_a)}</code>: '
                                      f'{_fmt_excess(prc.get("excess_a_1e5"), prc.get("excess_a_ci_low_1e5"), prc.get("excess_a_ci_high_1e5"))}')
                        pop_b_cell = (f'<code>{_e(ps.population_b)}</code>: '
                                      f'{_fmt_excess(prc.get("excess_b_1e5"), prc.get("excess_b_ci_low_1e5"), prc.get("excess_b_ci_high_1e5"))}')
                        diff_cell = _fmt_excess(prc.get('diff_1e5'), prc.get('diff_ci_low_1e5'), prc.get('diff_ci_high_1e5'))
                    else:
                        pop_a_cell = pop_b_cell = diff_cell = '<span class="muted">n/a</span>'
                    prows.append(
                        f'<tr><td class="id"><code>{_e(ps.id)}</code></td><td>{_e(ps.title)}</td>'
                        f'<td><span class="badge">{_e(ps.standing)}</span></td>'
                        f'<td><code>{_e(ps.dataset_a)}:{_e(ps.population_a)}</code> vs. '
                        f'<code>{_e(ps.dataset_b)}:{_e(ps.population_b)}</code></td>'
                        f'<td class="mono">{pop_a_cell}</td><td class="mono">{pop_b_cell}</td>'
                        f'<td class="mono">{diff_cell}</td><td>{rep_cell}</td></tr>'
                    )
                paired_block = (f'<h3 id="paired-studies">Paired Cross-Lineage Studies (C3b, I1, C8 &amp; I5) '
                                f'<span class="count">{len(self.data.paired_studies)}</span></h3>'
                                f'<p class="note">Per-population <code>PC_PRC2_ESC</code> <code>Δs²</code> excesses '
                                f'(10⁻⁵ β², 95% CI) shown alongside the paired difference (<code>PopA − PopB</code>).</p>'
                                f'<div class="table-wrap"><table class="sortable"><thead><tr><th data-sort="text">Paired Study ID</th>'
                                f'<th data-sort="text">Title</th><th data-sort="text">Study Standing</th>'
                                f'<th>Contrast</th><th>PopA Excess (10⁻⁵ β²)</th><th>PopB Excess (10⁻⁵ β²)</th>'
                                f'<th>Diff (PopA − PopB)</th><th>Report</th></tr></thead>'
                                f'<tbody>{"".join(prows)}</tbody></table></div>')
            dev_block = ''
            if self.data.developmental_studies:
                vrows = []
                for dv in self.data.developmental_studies:
                    rep_cell = (f'<a href="{_url(self.doc_page(dv.report_rel), page_dir)}">DEVELOPMENTAL_REPORT.md</a>'
                                if dv.report_rel else '<span class="muted">not run</span>')
                    ds_cell = (f'<a href="datasets/{quote(dv.dataset)}.html">{_e(dv.dataset)}</a>'
                               if dv.dataset in self.data.datasets else _e(dv.dataset))
                    vrows.append(
                        f'<tr><td class="id"><code>{_e(dv.id)}</code></td><td>{_e(dv.title)}</td>'
                        f'<td><span class="badge">{_e(dv.standing)}</span></td>'
                        f'<td>{ds_cell} / <code>{_e(dv.population)}</code></td><td>{rep_cell}</td></tr>'
                    )
                dev_block = (f'<h3 id="developmental-studies">Developmental Remodeling Benchmarks (Claim V1 — Isolated per Guardrail #8) '
                             f'<span class="count">{len(self.data.developmental_studies)}</span></h3>'
                             f'<div class="table-wrap"><table class="sortable"><thead><tr><th data-sort="text">Study ID</th>'
                             f'<th data-sort="text">Title</th><th data-sort="text">Study Standing</th>'
                             f'<th>Dataset / Population</th><th>Report</th></tr></thead>'
                             f'<tbody>{"".join(vrows)}</tbody></table></div>')
            xc_block = ''
            if self.data.xc_report:
                xurl = _url(self.doc_page(self.data.xc_report), page_dir)
                xc_block = (f'<p class="callout"><strong>Cross-Cohort Matched-Slope Concordance (Claim XC, ages 55+):</strong> '
                            f'<a href="{xurl}"><code>{_e(self.data.xc_report)}</code></a> '
                            f'(generated by <code>python -m itoa.cli xc</code>).</p>')
            seq_block = ''
            if self.data.sequencing_studies:
                srows = []
                for sq in self.data.sequencing_studies:
                    rep_cell = (f'<a href="{_url(self.doc_page(sq.report_rel), page_dir)}">SEQUENCING_REPORT.md</a>'
                                if sq.report_rel else '<span class="muted">not run</span>')
                    ds_cell = (f'<a href="datasets/{quote(sq.dataset)}.html">{_e(sq.dataset)}</a>'
                               if sq.dataset in self.data.datasets else _e(sq.dataset))
                    srows.append(
                        f'<tr><td class="id"><code>{_e(sq.id)}</code></td><td>{_e(sq.title)}</td>'
                        f'<td><code>{_e(sq.kind)}</code></td>'
                        f'<td>{ds_cell} / <code>{_e(sq.population)}</code> ({_e(sq.assembly)})</td><td>{rep_cell}</td></tr>'
                    )
                seq_block = (f'<h3 id="sequencing-studies">Wave 4 Sequencing &amp; Single-Cell Studies (R1/R2, Longitudinal WGBS, Count-Preserving Sequencing) '
                             f'<span class="count">{len(self.data.sequencing_studies)}</span></h3>'
                             f'<div class="table-wrap"><table class="sortable"><thead><tr><th data-sort="text">Study ID</th>'
                             f'<th data-sort="text">Title</th><th data-sort="text">Kind</th>'
                             f'<th>Dataset / Population</th><th>Report</th></tr></thead>'
                             f'<tbody>{"".join(srows)}</tbody></table></div>')
            decl_block = (f'<h2 id="declarative-studies">Declarative replication studies '
                          f'<span class="count">{len(self.data.declarative_studies)}</span></h2>'
                          f'<p class="note">Study Configs under <code>config/studies/</code> (schema '
                          f'<code>itoa-study-config/1</code>) and their saved reports copied verbatim from disk. '
                          f'Synthesis figures render inside the registered <code>SYNTH-replication-ledger</code> '
                          f'analysis section alongside its recorded status, limitations, and legends.</p>'
                          f'{ledger_note}{dtable}{paired_block}{dev_block}{xc_block}{seq_block}')

        body = f"""<h1>Datasets</h1>
<p class="lede">{len(ds_all)} dataset manifests · {used} used by a Layer 1 analysis · {n_fig} figures found ({n_fig_l1} per-dataset, {n_fig_l2} consolidation) ·
built {self.today}</p>
<p class="note">{_e(NO_INTERPRETATION)}</p>
{layer_cards}
{no_fig}
<div class="filters">
<input id="q" type="search" placeholder="Search id, title, tissue, cell type, assay, study…" aria-label="Search">
{select('organism', 'Organism')}{select('assay', 'Assay')}{select('design', 'Design')}
<label class="check"><input id="used" type="checkbox"> used by an analysis</label>
<span id="count" class="count"></span>
</div>
<div class="table-wrap"><table class="datasets sortable">
<thead><tr><th data-sort="text">Dataset</th><th data-sort="text">Title</th><th data-sort="text">Tissue / cell type</th>
<th data-sort="text">Assay / organism</th><th data-sort="text">Design</th><th data-sort="num">Samples</th>
<th>Layer 1 studies &amp; experiments</th><th data-sort="num">Figures</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<h2 id="analyses">Layer 1: Individual dataset studies &amp; experiments <span class="count">{len(l1_ents)}</span></h2>
<p class="note">Entries of <code>analyses/studies.yaml</code> analyzed per dataset. Each links to its dataset page.</p>
<div class="table-wrap"><table class="sortable">
<thead><tr><th data-sort="text">Id</th><th data-sort="text">Title</th><th data-sort="text">Kind</th>
<th data-sort="text">Research status</th><th>Datasets</th><th data-sort="num">Figures</th></tr></thead>
<tbody>{erows}</tbody></table></div>
{l2_summary_block}
{decl_block}"""
        return self.page('Datasets', body, page_dir, active_nav='datasets')

    # ----------------------------------------------------------------------------------------------- dataset page
    def figure_card(self, f: Figure, page_dir: Path) -> str:
        ext = f.display_ext
        url = self.file_url(f'{f.folder}/{f.stem}{ext}', f.files[ext], page_dir)
        formats = [ext[1:]] + [f'<a href="{self.file_url(f"{f.folder}/{f.stem}{x}", f.files[x], page_dir)}">{x[1:]}</a>'
                               for x in FIGURE_EXTS if x in f.files and x != ext]
        caption = f'{f.folder}/{f.stem}'
        if ext in IMAGE_EXTS:
            media = (f'<a class="thumb fig-open" href="{url}" data-caption="{_e(caption)}">'
                     f'<img loading="lazy" src="{url}" alt="{_e(f.stem)}"></a>')
        else:
            media = (f'<div class="pdf-thumb"><a href="{url}" target="_blank" rel="noopener">Open PDF</a>'
                     f'<button type="button" class="pdf-preview" data-src="{url}">Preview</button></div>'
                     f'<div class="pdf-holder"></div>')
        tags = ''.join(f' <span class="badge">{_e(t)}</span>' for t in sorted(f.tags))
        legend = ''
        if f.legend:
            legend = (f'<details class="legend"><summary>Legend</summary><div class="md">'
                      f'{self.markdown(self.data.files[f.legend], page_dir)}</div></details>')
        return (f'<figure class="fig">{media}<figcaption><span class="fig-name">{_e(f.stem)}</span>'
                f'<span class="formats">{" · ".join(formats)}</span>{tags}'
                f'<div class="fig-folder mono">{_e(f.folder)}</div>{legend}</figcaption></figure>')

    def path_item(self, rel: str, page_dir: Path) -> str:
        if rel in self.docs:
            return f'<li><a href="{_url(self.doc_page(rel), page_dir)}"><code>{_e(rel)}</code></a></li>'
        return f'<li><code>{_e(rel)}</code></li>'

    def entity_card(self, e: Entity, ds: str | None, page_dir: Path) -> str:
        v = e.entry
        status = v.get('research_status')
        badges = [_status_badge(status, title='research_status in analyses/studies.yaml')]
        if v.get('status_review') == 'unreviewed':
            badges.append('<span class="badge flag" title="The recorded status awaits the author\'s review">'
                          'status unreviewed</span>')
        badges.append(f'<span class="badge">{"study" if e.section == "studies" else "experiment"}</span>')
        if v.get('lock'):
            badges.append(f'<span class="badge" title="{_e(v["lock"])}">design lock</span>')

        def ds_links(ids):
            return ', '.join(f'<a href="{_url(self.dataset_page(d), page_dir)}">{_e(d)}</a>' for d in ids) or None

        def ent_links(ids):
            out = []
            for i in ids or []:
                out.append(f'<a href="{self.in_site(self.home[i], page_dir)}">{_e(i)}</a>' if i in self.home else _e(i))
            return ', '.join(out) or None

        rep = v.get('reproducibility') or {}
        claims = None
        if v.get('claims'):
            if self.data.claims_register:
                reg_url = _url(self.doc_page(self.data.claims_register), page_dir)
                claims = ', '.join(f'<a href="{reg_url}#{quote(str(c))}">{_e(c)}</a>' for c in v['claims'])
            else:
                claims = _v(v['claims'])
        sharing = v.get('sharing') or {}
        facts = _facts([
            ('Purpose certainty', _v(v['purpose_certainty']) if v.get('purpose_certainty') not in (None, 'recorded') else None),
            ('Status basis', _v(v.get('status_basis')) if v.get('status_basis') else None),
            ('Reproducibility', (f'<strong>{_e(rep.get("level"))}</strong>' +
                                 (f' — {_e(rep.get("evidence"))}' if rep.get('evidence') else '')) if rep else None),
            ('Data availability', _v(v.get('data_availability')) if v.get('data_availability') else None),
            ('Finding', (_e(v.get('finding')) + (f' — {_e(v.get("finding_note"))}' if v.get('finding_note') else ''))
             if v.get('finding') else None),
            ('Recommendation', _v(v.get('recommendation')) if v.get('recommendation') else None),
            ('Datasets' if ds is None else 'Other datasets',
             ds_links(e.datasets if ds is None else [d for d in e.datasets if d != ds])),
            ('Depends on', ent_links(v.get('depends_on'))),
            ('Part of', ent_links([v['part_of']] if isinstance(v.get('part_of'), str) else v.get('part_of'))),
            ('Parent studies', ent_links(v.get('studies')) if e.section == 'experiments' else None),
            ('Claims', claims),
            ('Sharing', (_e(sharing.get('suitable')) + (f' — {_e(sharing.get("notes"))}' if sharing.get('notes') else ''))
             if sharing else None),
            ('Notes', _v(v.get('notes')) if v.get('notes') else None),
        ])
        parts = [f'<header><h3><span class="eid">{_e(e.id)}</span>{_e(v.get("title"))}</h3>'
                 f'<div class="badges">{"".join(badges)}</div></header>']
        if v.get('question'):
            parts.append(f'<p><span class="label">Question.</span> {_e(v["question"])}</p>')
        if v.get('purpose'):
            parts.append(f'<p><span class="label">Purpose.</span> {_e(v["purpose"])}</p>')
        parts.append(facts)
        if v.get('limitations'):
            parts.append('<h4>Recorded limitations</h4><ul class="limits">' +
                         ''.join(f'<li>{_e(x)}</li>' for x in v['limitations']) + '</ul>')

        searched = ''.join(f'<li><code>{_e(p)}</code> <span class="muted">({role}{"" if ok else ", not found"})</span></li>'
                           for p, role, ok in e.roots)
        if e.figures:
            parts.append(f'<h4>Figures ({len(e.figures)})</h4><div class="figs">' +
                         ''.join(self.figure_card(f, page_dir) for f in e.figures) + '</div>')
            parts.append(f'<details><summary>Folders searched for figures</summary><ul class="paths">{searched}</ul></details>')
        else:
            parts.append('<p class="empty">No figure files found in the registered folders'
                         + (':' if searched else ' (none registered).') + '</p>'
                         + (f'<ul class="paths">{searched}</ul>' if searched else ''))
        if e.legends:
            parts.append(f'<h4>Figure legends ({len(e.legends)})</h4>' + ''.join(
                f'<details class="legend-doc"><summary><code>{_e(rel)}</code></summary><div class="md">'
                f'{self.markdown(self.data.files[rel], page_dir)}</div></details>' for rel in e.legends))
        docs = [rel for rel, ok in e.docs]
        if docs:
            items = []
            for rel, ok in e.docs:
                if rel in self.docs:
                    items.append(self.path_item(rel, page_dir))
                else:
                    items.append(f'<li><code>{_e(rel)}</code> <span class="muted">'
                                 f'({"present, not Markdown" if ok else "not in this checkout"})</span></li>')
            parts.append(f'<h4>Reports</h4><ul class="paths">{"".join(items)}</ul>')

        methods = _facts([('Methods', _v(v.get('methods')) if v.get('methods') else None),
                          ('Inputs', _v(v.get('input_summary') or v.get('inputs')) if (v.get('input_summary') or
                                                                                      (e.section == 'experiments' and v.get('inputs'))) else None),
                          ('Entry points', _v(v.get('entrypoints')) if v.get('entrypoints') else None)])
        if methods:
            parts.append(f'<details><summary>Methods and inputs</summary>{methods}</details>')
        res = v.get('results') or {}
        record = _facts([(k, _v(res.get(k))) for k in ('status', 'primary', 'sensitivity', 'replication', 'historical',
                                                        'staged', 'conflicts', 'notes') if res.get(k)] +
                        [(f'location: {k}', _v(p)) for k, p in (v.get('locations') or {}).items() if p] +
                        ([('outputs', _v(v.get('outputs')))] if e.section == 'experiments' and v.get('outputs') else []))
        if record:
            parts.append(f'<details><summary>Results record and locations</summary>{record}</details>')
        return f'<section class="entity" id="a-{_e(e.id)}">{"".join(parts)}</section>'

    def dataset(self, info: DatasetInfo, prev: str | None, nxt: str | None) -> str:
        page_dir = self.dataset_page(info.id).parent
        m = info.manifest
        org, bio, design = m.get('organism') or {}, m.get('biosample') or {}, m.get('design') or {}
        mod = m.get('modality') or {}
        meas = mod.get('measurement') or {}
        src, access, ref = m.get('source') or {}, m.get('access') or {}, m.get('reference') or {}
        samples, processing = m.get('samples') or {}, m.get('processing') or {}

        badges = [f'<span class="badge strong">{_e(mod.get("assay") or mod.get("type"))}</span>',
                  f'<span class="badge">{_e(org.get("name"))}</span>',
                  f'<span class="badge">design: {_e(design.get("type"))}</span>']
        if isinstance(design.get('n_samples'), int) and not isinstance(design.get('n_samples'), bool):
            badges.append(f'<span class="badge">{design["n_samples"]:,} samples</span>')
        badges.append(f'<span class="badge">access: {_e(access.get("class"))}</span>')

        acc = []
        for a in m.get('accessions') or []:
            url = a.get('url')
            if not url and re.match(r'^(GSE|GPL|GSM)\d+$', str(a.get('id', ''))):
                url = f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={a["id"]}'
            if url and _UNSAFE_SCHEME.match(str(url)):
                url = None
            label = f'{_e(a.get("repository"))} <strong>{_e(a.get("id"))}</strong>'
            acc.append(f'<a href="{_e(url)}" target="_blank" rel="noopener">{label}</a>' if url else f'<span>{label}</span>')
        doi = src.get('doi')
        left = _facts([
            ('Organism', _e(org.get('name')) + (f' <span class="muted">(taxon {_e(org.get("taxon_id"))})</span>'
                                                if org.get('taxon_id') else '')),
            ('Tissue', _v(bio.get('tissue'))), ('Cell type', _v(bio.get('cell_type'))),
            ('Preparation', _v(bio.get('preparation')) if 'preparation' in bio else None),
            ('Biosample notes', _v(bio.get('notes')) if 'notes' in bio else None),
            ('Design', _v(design.get('type'))), ('Description', _v(design.get('description'))),
            ('Samples', _v(design.get('n_samples'))), ('Donors', _v(design.get('n_donors'))),
            ('Variables', _v(design.get('variables')) if design.get('variables') else None),
        ])
        right = _facts([
            ('Modality', _v(mod.get('type'))), ('Assay', _v(mod.get('assay'))),
            ('Platform', _v(mod.get('platform')) if 'platform' in mod else None),
            ('Feature', _v(meas.get('feature'))), ('Values', _v(meas.get('values'))),
            ('Scale', _v(meas.get('scale')) if 'scale' in meas else None),
            ('Genome build', _v(ref.get('genome_build'))),
            ('Annotations', _v([a.get('name') if isinstance(a, dict) else a for a in ref.get('annotations') or []])
             if ref.get('annotations') else None),
            ('Source', _v(src.get('provider'))), ('Citation', _v(src.get('citation'))),
            ('DOI', f'<a href="https://doi.org/{_e(doi)}" target="_blank" rel="noopener">{_e(doi)}</a>' if doi else None),
            ('Retrieved', _v(src.get('retrieved'))), ('Terms', _v(src.get('terms')) if src.get('terms') else None),
            ('Access', _v(access.get('class')) + (f' — {_e(access.get("notes"))}' if access.get('notes') else '')),
        ])
        sp = _facts([('Metadata file', _v(samples.get('metadata_file')) if samples.get('metadata_file') else None),
                     ('Sample key', _v(samples.get('key')) if samples.get('key') else None),
                     ('Fields', _v(samples.get('fields')) if samples.get('fields') else None),
                     ('Sample notes', _v(samples.get('notes')) if samples.get('notes') else None),
                     ('Requirements', _v(processing.get('requirements')) if processing.get('requirements') else None),
                     ('Processing steps', _v(processing.get('steps')) if processing.get('steps') else None),
                     ('Local directory', f'<code>{_e((m.get("local") or {}).get("default_dir"))}</code> under the data root')])

        ents = [self.data.entities[eid] for eid in info.entities]
        if ents:
            jump = ''.join(_status_badge(e.entry.get('research_status'), href=f'#a-{quote(e.id)}', label=e.id,
                                         title=e.entry.get('title')) for e in ents)
            analyses = (f'<div class="badges jump">{jump}</div>' +
                        ''.join(self.entity_card(e, info.id, page_dir) for e in ents))
        else:
            analyses = ('<p class="empty">No study or experiment in <code>analyses/studies.yaml</code> uses this dataset '
                        'yet.</p>')

        if info.consolidation_entities:
            c_links = ', '.join(
                f'<a href="{self.in_site(self.home[cid], page_dir)}"><strong>{_e(cid)}</strong></a>'
                for cid in info.consolidation_entities
            )
            analyses += (f'<p class="callout"><strong>Layer 2 Comparison &amp; Consolidation:</strong> '
                         f'This dataset is included in cross-study synthesis ({c_links}). Cross-study figures and '
                         f'comparative tables live on the <a href="{_url(self.out / "consolidation.html", page_dir)}">'
                         f'Consolidation page</a>.</p>')

        decl_for_ds = [d for d in self.data.declarative_studies if d.dataset == info.id]
        if decl_for_ds:
            ds_items = []
            for d in decl_for_ds:
                rep_a = (f'<a href="{_url(self.doc_page(d.report_rel), page_dir)}">STUDY_REPORT.md</a>'
                         if d.report_rel else '<span class="muted">report not found</span>')
                aud_a = (f' · <a href="{_url(self.doc_page(d.audit_rel), page_dir)}">AUDIT.md</a>'
                         if d.audit_rel else '')
                ds_items.append(
                    f'<li><code>{_e(d.id)}</code> <span class="badge">{_e(d.standing)}</span> '
                    f'({_e(", ".join(d.populations))}): {rep_a}{aud_a}</li>'
                )
            analyses += (f'<h3>Declarative Study Configs</h3><ul>{"".join(ds_items)}</ul>')

        paired_for_ds = [
            ps for ps in self.data.paired_studies
            if ps.dataset_a == info.id or ps.dataset_b == info.id
        ]
        if paired_for_ds:
            def _fmt_ex(val, lo=None, hi=None):
                if val is None:
                    return '<span class="muted">n/a</span>'
                if lo is not None and hi is not None:
                    return f'{val:+.2f} [{lo:+.2f}, {hi:+.2f}]'
                return f'{val:+.2f}'

            pblocks = []
            for ps in paired_for_ds:
                rep_a = (f'<a href="{_url(self.doc_page(ps.report_rel), page_dir)}">PAIRED_REPORT.md</a>'
                         if ps.report_rel else '<span class="muted">report not found</span>')
                if ps.c3b_rows:
                    crows = ''.join(
                        f'<tr><td><code>{_e(r.get("category"))}</code></td><td><code>{_e(r.get("metric"))}</code></td>'
                        f'<td class="mono">{_fmt_ex(r.get("excess_a_1e5"), r.get("excess_a_ci_low_1e5"), r.get("excess_a_ci_high_1e5"))}</td>'
                        f'<td class="mono">{_fmt_ex(r.get("excess_b_1e5"), r.get("excess_b_ci_low_1e5"), r.get("excess_b_ci_high_1e5"))}</td>'
                        f'<td class="mono">{_fmt_ex(r.get("diff_1e5"), r.get("diff_ci_low_1e5"), r.get("diff_ci_high_1e5"))}</td></tr>'
                        for r in ps.c3b_rows
                    )
                    ctable = (f'<div class="table-wrap"><table><thead><tr><th>Category</th><th>Metric</th>'
                              f'<th><code>{_e(ps.population_a)}</code> Excess (10⁻⁵ β², 95% CI)</th>'
                              f'<th><code>{_e(ps.population_b)}</code> Excess (10⁻⁵ β², 95% CI)</th>'
                              f'<th>Diff (<code>{_e(ps.population_a)} − {_e(ps.population_b)}</code>, 95% CI)</th></tr></thead>'
                              f'<tbody>{crows}</tbody></table></div>')
                else:
                    ctable = ''
                pblocks.append(
                    f'<p><code>{_e(ps.id)}</code> <span class="badge">{_e(ps.standing)}</span> — '
                    f'<code>{_e(ps.dataset_a)}:{_e(ps.population_a)}</code> vs. '
                    f'<code>{_e(ps.dataset_b)}:{_e(ps.population_b)}</code> · {rep_a}</p>{ctable}'
                )
            analyses += f'<h3>Paired Cross-Lineage Category Excesses (C3b)</h3>{"".join(pblocks)}'

        readme = ''
        if info.readme is not None:
            readme = (f'<h2 id="notes">Dataset notes</h2><p class="source-line">From <code>{_e(info.readme.name)}</code> '
                      f'in the dataset folder.</p><div class="md">{self.markdown(info.readme, page_dir)}</div>')

        frows = []
        for f in m.get('files') or []:
            sha = f.get('sha256')
            check = (f'<span class="mono" title="{_e(sha)} (from {_e(f.get("checksum_source"))})">{_e(sha[:12])}…</span>'
                     if sha else f'<span class="muted">{_e(f.get("checksum_status"))}</span>')
            desc = f'<div class="sub muted">{_e(f.get("description"))}</div>' if f.get('description') else ''
            frows.append(f'<tr><td><code>{_e(f.get("id"))}</code>{desc}</td><td>{_e(f.get("role"))}</td>'
                         f'<td><span class="muted">{_e(f.get("root"))}:</span> <code>{_e(f.get("path"))}</code></td>'
                         f'<td class="num">{_size(f.get("bytes"))}</td><td>{check}</td></tr>')
        files = (f'<div class="table-wrap"><table><thead><tr><th>File</th><th>Role</th><th>Location</th><th>Size</th>'
                 f'<th>SHA-256</th></tr></thead><tbody>{"".join(frows)}</tbody></table></div>')
        unknowns = m.get('unknowns') or []
        unk = ('<div class="table-wrap"><table><thead><tr><th>Field</th><th>Reason</th></tr></thead><tbody>' +
               ''.join(f'<tr><td><code>{_e(u.get("field"))}</code></td><td>{_e(u.get("reason"))}</td></tr>' for u in unknowns)
               + '</tbody></table></div>') if unknowns else '<p class="muted">None declared.</p>'
        prov = m.get('provenance') or []
        prv = ('<div class="table-wrap"><table><thead><tr><th>Fact</th><th>Source</th></tr></thead><tbody>' +
               ''.join(f'<tr><td>{_e(p.get("fact"))}</td><td>{_e(p.get("source"))}</td></tr>' for p in prov) +
               '</tbody></table></div>') if prov else '<p class="muted">None recorded.</p>'

        toc = [('overview', 'Overview'), ('analyses', f'Analyses ({len(ents)})')]
        if readme:
            toc.append(('notes', 'Dataset notes'))
        toc += [('files', f'Files ({len(m.get("files") or [])})'), ('unknowns', f'Unknowns ({len(unknowns)})'),
                ('provenance', f'Provenance ({len(prov)})')]
        manifest_rel = f'config/manifests/{info.id}.yaml'
        body = f"""<h1><span class="dsid">{_e(info.id)}</span>{_e(m.get('title'))}</h1>
<div class="badges">{''.join(badges)}</div>
<nav class="toc">{''.join(f'<a href="#{k}">{_e(t)}</a>' for k, t in toc)}</nav>
<h2 id="overview">Overview</h2>
<div class="grid2"><div>{left}</div><div>{right}</div></div>
<p class="callout"><strong>Comparability.</strong> {_v(meas.get('comparability'))}</p>
{f'<div class="accessions">{"".join(acc)}</div>' if acc else ''}
<details><summary>Samples and processing</summary>{sp}</details>
<h2 id="analyses">Analyses using this dataset <span class="count">{len(ents)}</span></h2>
{analyses}
{readme}
<h2 id="files">Files <span class="count">{len(m.get('files') or [])}</span></h2>
{files}
<h2 id="unknowns">Declared unknowns <span class="count">{len(unknowns)}</span></h2>
{unk}
<h2 id="provenance">Provenance <span class="count">{len(prov)}</span></h2>
{prv}
<p class="source-line">Manifest: <code>{_e(manifest_rel)}</code></p>"""
        pager = '<nav class="pager">'
        pager += f'<a href="{quote(prev)}.html">← {_e(prev)}</a>' if prev else ''
        pager += f'<a href="{quote(nxt)}.html">{_e(nxt)} →</a>' if nxt else ''
        pager += '</nav>'
        crumbs = f'› {_e(info.id)}'
        return self.page(f'{info.id} {_short(m.get("title"), 60)}', body, page_dir, crumbs, pager, active_nav='datasets')

    # ----------------------------------------------------------------------------------------------- Layer 2 consolidation
    def consolidation(self) -> str:
        page_dir = self.out
        l2_ents = sorted((e for e in self.data.entities.values() if e.layer == 'consolidation'),
                         key=lambda e: (STATUS_ORDER.index(e.entry['research_status'])
                                        if e.entry.get('research_status') in STATUS_ORDER else 99, e.id))
        n_fig = sum(len(e.figures) for e in l2_ents)
        jump = ''.join(_status_badge(e.entry.get('research_status'), href=f'#a-{quote(e.id)}', label=e.id,
                                     title=e.entry.get('title')) for e in l2_ents)
        cards = ''.join(self.entity_card(e, None, page_dir) for e in l2_ents)
        if not cards:
            cards = '<p class="empty">No Layer 2 consolidation studies are registered in <code>analyses/studies.yaml</code>.</p>'
        body = f"""<h1>Layer 2: Cross-Study Comparison &amp; Consolidation</h1>
<p class="lede">{len(l2_ents)} consolidation studies · {n_fig} cross-study synthesis figures · built {self.today}</p>
<p class="note">Layer 2 aggregates completed Layer 1 individual dataset analyses into cross-cohort comparisons
(<code>XC</code>), the master Replication Ledger, and synthesis figures. Individual per-dataset results and figures live
on their own <a href="index.html">Layer 1 dataset pages</a>. {_e(NO_INTERPRETATION)}</p>
<div class="badges jump">{jump}</div>
{cards}"""
        return self.page('Consolidation (Layer 2)', body, page_dir, '› Consolidation', active_nav='consolidation')

    # ----------------------------------------------------------------------------------------------- documents
    def document(self, rel: str) -> str:
        page_dir = self.doc_page(rel).parent
        users = sorted(self.used_by.get(rel, ()))
        used = ', '.join(f'<a href="{self.in_site(self.home[u], page_dir)}">{_e(u)}</a>' for u in users if u in self.home)
        body = (f'<p class="source-line">Rendered from <code>{_e(rel)}</code>'
                f'{f" · used by {used}" if used else ""}.</p>'
                f'<article class="md">{self.markdown(self.docs[rel], page_dir)}</article>')
        return self.page(rel.rsplit('/', 1)[-1], body, page_dir, f'› <code>{_e(rel)}</code>')

    # ----------------------------------------------------------------------------------------------- write
    def write(self) -> dict:
        def put(path: Path, text: str):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')

        put(self.out / 'assets' / 'site.css', CSS.lstrip())
        put(self.out / 'assets' / 'site.js', JS.lstrip())
        ids = list(self.data.datasets)
        for i, ds in enumerate(ids):
            put(self.dataset_page(ds), self.dataset(self.data.datasets[ds], ids[i - 1] if i else None,
                                                    ids[i + 1] if i + 1 < len(ids) else None))
        for rel in self.docs:
            put(self.doc_page(rel), self.document(rel))
        if self.has_consolidation:
            put(self.out / 'consolidation.html', self.consolidation())
        put(self.out / 'index.html', self.index())
        figures = [f for e in self.data.entities.values() for f in e.figures]
        return dict(index=str(self.out / 'index.html'), datasets=len(ids), analyses=len(self.data.entities),
                    consolidation_analyses=sum(1 for e in self.data.entities.values() if e.layer == 'consolidation'),
                    datasets_with_analyses=sum(1 for d in self.data.datasets.values() if d.entities),
                    declarative_studies=len(self.data.declarative_studies),
                    replication_ledger=self.data.replication_ledger,
                    figures=len(figures), figure_files=sum(len(f.files) for f in figures),
                    documents=len(self.docs), copied_files=len(self.copied),
                    searched=[label for label, _, _ in self.data.bases])


def _prepare(out: Path):
    """Empty a folder this command made before, or create a new one; never touch a folder it did not make."""
    if out.exists():
        if not out.is_dir():
            raise SiteError(f'{out} exists and is not a folder')
        if (out / MARKER).is_file():
            shutil.rmtree(out)
        elif any(out.iterdir()):
            raise SiteError(f'{out} is not empty and was not made by this command; choose another --out')
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text('Made by `python -m itoa.cli site`. The whole folder is replaced on every build.\n')


def build_site(paths: PathConfig, out=None, figure_roots=(), copy_figures: bool = False) -> dict:
    """Write the site to ``out`` (default ``<repo>/site``) and return a summary of what it contains.

    ``figure_roots`` are extra checkouts searched for registered outputs after this one (for example the research
    checkout, whose generated figures this checkout does not hold). ``copy_figures`` copies the figure files into the
    site, so the folder can be moved as a whole; by default pages link to the files where they are.
    """
    out = Path(os.path.abspath(os.path.expanduser(str(out)))) if out else Path(os.path.abspath(paths.repo_root / 'site'))
    roots = []
    for r in figure_roots:
        r = Path(os.path.abspath(os.path.expanduser(str(r))))
        if not r.is_dir():
            raise SiteError(f'figure root {r} is not a folder')
        roots.append(r)
    data = collect(paths, roots)
    _prepare(out)
    return Site(data, out, copy_figures).write()
