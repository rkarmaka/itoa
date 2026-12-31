"""The static dataset site (itoa.site): Markdown rendering, figure discovery and ownership, page content, safety."""
import re
from pathlib import Path

import pytest
import yaml

from itoa.manifests import load_manifests
from itoa.paths import load_paths
from itoa.site import SiteError, build_site, collect
from itoa.site.markdown import inline, to_html

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------- Markdown
def test_markdown_escapes_raw_html_and_unsafe_links():
    out = to_html('Text <script>alert(1)</script> and [x](javascript:alert(1)) and [ok](https://example.org).')
    assert '<script>' not in out and '&lt;script&gt;' in out
    assert 'javascript:' not in out and '<a href="https://example.org">ok</a>' in out


def test_markdown_blocks():
    text = ('# Title\n\nPara with **bold**, *it*, `a_b*c` and snake_case_name.\n\n'
            '- one\n- two\n  - nested\n- three\n\n1. first\n2. second\n\n'
            '| a | b |\n|---|---|\n| 1 | 2 |\n\n```\n<raw> **not bold**\n```\n\n> quoted\n\n---\n')
    out = to_html(text)
    assert '<h1 id="title">Title</h1>' in out
    assert '<strong>bold</strong>' in out and '<em>it</em>' in out and '<code>a_b*c</code>' in out
    assert 'snake_case_name' in out and '<em>case</em>' not in out
    assert re.search(r'<ul><li>one</li><li>two<ul><li>nested</li></ul></li><li>three</li></ul>', out)
    assert '<ol><li>first</li><li>second</li></ol>' in out
    assert '<th>a</th>' in out and '<td>2</td>' in out
    assert '<pre><code>&lt;raw&gt; **not bold**</code></pre>' in out
    assert '<blockquote><p>quoted</p></blockquote>' in out and '<hr>' in out


def test_markdown_claim_anchor_and_link_callback():
    out = to_html('**C2 (BIO).** Clock CpGs.\n\nSee [the legend](figs/a_legend.md#x).', link=lambda t: 'mapped/' + t)
    assert '<p id="C2">' in out and 'href="mapped/figs/a_legend.md#x"' in out
    assert inline('[gone](missing.md)', link=lambda t: None) == 'gone'


# ------------------------------------------------------------------------------------------------- synthetic checkout
def _manifest(ds, title='t'):
    return dict(schema='itoa-dataset-manifest/1', id=ds, title=title,
                accessions=[dict(repository='GEO', id='GSE1')], organism=dict(name='Homo sapiens', taxon_id=9606),
                biosample=dict(tissue='blood', cell_type='monocytes'), design=dict(type='cross-sectional', n_samples=12),
                source=dict(provider='lab'),
                modality=dict(type='dna_methylation', assay='450K', platform='GPL13534',
                              measurement=dict(feature='CpG probe', values='beta', comparability='not counts')),
                access={'class': 'public'}, local=dict(default_dir=ds), reference=dict(genome_build='hg19'),
                files=[dict(id='m', role='processed', root='dataset', path='m.txt', kind='file', bytes=2048,
                            sha256=None, checksum_status='not recorded')],
                samples=dict(), processing=dict(), studies=[], unknowns=[], provenance=[dict(fact='f', source='s')])


def _write(path, text=''):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text)


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'pyproject.toml').parent.mkdir(parents=True)
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    for ds, title in (('TEST1', 'Monocytes <b>bold</b>'), ('TEST2', 'Unused dataset')):
        _write(repo / 'config' / 'manifests' / f'{ds}.yaml', yaml.safe_dump(_manifest(ds, title)))
    reg = {'schema': 'itoa-study-registry/2', 'studies': {
        'S1': dict(title='Study one', kind='study', question='Does it?', datasets=['TEST1'],
                   locations={'code': ['analyses/s1'], 'outputs': ['results/s1']}, research_status='Exploratory',
                   status_review='unreviewed', limitations=['Cross-sectional.'], claims=['C2'],
                   reproducibility={'level': 'not-assessed'}, documentation=['results/s1/REPORT.md', 'docs/missing.md'],
                   results={'primary': ['results/s1/figures']})},
        'experiments': {
        'E1': dict(title='Experiment one', datasets=['TEST1'], locations={'outputs': ['results/s1/sub']},
                   purpose='Look', research_status='Exploratory', studies=['S1'], outputs=['results/s1/sub'])}}
    _write(repo / 'analyses' / 'studies.yaml', yaml.safe_dump(reg))
    png = b'\x89PNG\r\n\x1a\n'
    _write(repo / 'results' / 's1' / 'figures' / 'Fig_a.png', png)
    _write(repo / 'results' / 's1' / 'figures' / 'Fig_a.pdf', b'%PDF-1.4')
    _write(repo / 'results' / 's1' / 'figures' / 'Fig_a_legend.md', '**(A)** Slopes per decade.')
    _write(repo / 'results' / 's1' / 'figures' / 'data.csv', 'x\n1\n')
    _write(repo / 'results' / 's1' / 'FIGURE_LEGENDS.md', '# Legends\n\n**Figure 1 | Overview.**')
    _write(repo / 'results' / 's1' / 'only.pdf', b'%PDF-1.4')
    _write(repo / 'results' / 's1' / 'sub' / 'Fig_b.svg', '<svg xmlns="http://www.w3.org/2000/svg"/>')
    _write(repo / 'results' / 's1' / 'REPORT.md', 'Report <script>x</script>, see [figure](figures/Fig_a.png).')
    _write(repo / 'results' / 'claims_consolidation' / 'CLAIMS_REGISTER_PART_I_SANITIZED.md', '**C2 (BIO).** A claim.')
    _write(repo / 'data' / 'TEST1' / 'README.md', '# TEST1\n\nDownloaded on a date.')
    return repo


def _section(page: str, ident: str) -> str:
    start = page.index(f'id="a-{ident}"')
    end = page.find('<section class="entity"', start + 1)
    return page[start:end if end > 0 else len(page)]


def test_collect_assigns_each_figure_to_the_most_specific_owner(checkout):
    data = collect(load_paths(repo_root=checkout, environ={}))
    s1, e1 = data.entities['S1'], data.entities['E1']
    assert {f.stem for f in s1.figures} == {'Fig_a', 'only'} and {f.stem for f in e1.figures} == {'Fig_b'}
    fig_a = next(f for f in s1.figures if f.stem == 'Fig_a')
    assert set(fig_a.files) == {'.png', '.pdf'} and fig_a.display_ext == '.png'
    assert fig_a.legend == 'results/s1/figures/Fig_a_legend.md' and 'primary' in fig_a.tags
    assert s1.legends == ['results/s1/FIGURE_LEGENDS.md']
    assert ('docs/missing.md', False) in s1.docs and ('results/s1/REPORT.md', True) in s1.docs
    assert data.datasets['TEST1'].entities == ['S1', 'E1'] and data.datasets['TEST2'].entities == []


def test_build_writes_index_and_dataset_pages(checkout):
    out = checkout / 'site'
    summary = build_site(load_paths(repo_root=checkout, environ={}))
    assert summary['datasets'] == 2 and summary['figures'] == 3 and summary['analyses'] == 2
    index = (out / 'index.html').read_text()
    assert 'datasets/TEST1.html' in index and 'datasets/TEST2.html' in index
    assert 'Monocytes &lt;b&gt;bold&lt;/b&gt;' in index and '<b>bold</b>' not in index
    # Per docs/SITE.md, figures appear only inside their owning analysis section, never in a standalone index gallery
    assert 'id="synthesis-figures"' not in index and '<div class="figs">' not in index

    page = (out / 'datasets' / 'TEST1.html').read_text()
    s1, e1 = _section(page, 'S1'), _section(page, 'E1')
    assert 'src="../../results/s1/figures/Fig_a.png"' in s1 and 'href="../../results/s1/figures/Fig_a.pdf"' in s1
    assert '<strong>(A)</strong> Slopes per decade.' in s1 and 'results/s1/FIGURE_LEGENDS.md' in s1
    assert 'pdf-preview' in s1 and 'Fig_b' not in s1 and 'Fig_b.svg' in e1
    assert 'status unreviewed' in s1 and 'Cross-sectional.' in s1 and 'not in this checkout' in s1
    assert '../docs/results/claims_consolidation/CLAIMS_REGISTER_PART_I_SANITIZED.md.html#C2' in s1
    assert 'Downloaded on a date.' in page and 'Comparability.' in page
    assert 'href="TEST2.html"' in page

    unused = (out / 'datasets' / 'TEST2.html').read_text()
    assert 'uses this dataset' in unused and 'fig-open' not in unused

    report = (out / 'docs' / 'results' / 's1' / 'REPORT.md.html').read_text()
    assert '&lt;script&gt;x&lt;/script&gt;' in report and '<script>x' not in report
    assert 'href="../../../../results/s1/figures/Fig_a.png"' in report


def test_extra_checkout_and_copied_figures(checkout, tmp_path):
    research = tmp_path / 'research'
    _write(research / 'results' / 's1' / 'figures' / 'Fig_c.png', b'\x89PNG\r\n\x1a\n')
    out = tmp_path / 'shared_site'
    summary = build_site(load_paths(repo_root=checkout, environ={}), out=out, figure_roots=[research], copy_figures=True)
    assert summary['figures'] == 4 and str(research) in summary['searched']
    page = (out / 'datasets' / 'TEST1.html').read_text()
    assert 'src="../files/results/s1/figures/Fig_c.png"' in page
    assert (out / 'files' / 'results' / 's1' / 'figures' / 'Fig_c.png').is_file()
    report = (out / 'docs' / 'results' / 's1' / 'REPORT.md.html').read_text()
    assert 'files/results/s1/figures/Fig_a.png' in report and (out / 'files' / 'results' / 's1' / 'figures' / 'Fig_a.png').is_file()
    with pytest.raises(SiteError, match='not a folder'):
        build_site(load_paths(repo_root=checkout, environ={}), out=out, figure_roots=[tmp_path / 'nowhere'])


def test_unsafe_accession_url_and_bool_size_are_neutralised(checkout, tmp_path):
    from itoa.site.render import _size
    assert _size(True) == '' and _size(False) == '' and _size(1024) == '1.0 KB'
    m = _manifest('TEST1', 'Monocytes')
    m['accessions'] = [dict(repository='GEO', id='GSE1', url='javascript:alert(1)')]
    _write(checkout / 'config' / 'manifests' / 'TEST1.yaml', yaml.safe_dump(m))
    out = tmp_path / 'site'
    build_site(load_paths(repo_root=checkout, environ={}), out=out)
    page = (out / 'datasets' / 'TEST1.html').read_text()
    assert 'javascript:' not in page and '<strong>GSE1</strong>' in page


def test_output_folder_is_replaced_only_if_the_site_made_it(checkout, tmp_path):
    paths = load_paths(repo_root=checkout, environ={})
    foreign = tmp_path / 'foreign'
    _write(foreign / 'notes.txt', 'keep me')
    with pytest.raises(SiteError, match='not made by this command'):
        build_site(paths, out=foreign)
    assert (foreign / 'notes.txt').read_text() == 'keep me'
    out = tmp_path / 'site'
    build_site(paths, out=out)
    _write(out / 'datasets' / 'STALE.html', 'old')
    build_site(paths, out=out)
    assert not (out / 'datasets' / 'STALE.html').exists() and (out / 'index.html').is_file()


def test_layer1_and_layer2_split_in_synthetic_checkout(checkout):
    reg_p = checkout / 'analyses' / 'studies.yaml'
    reg = yaml.safe_load(reg_p.read_text())
    reg['studies']['SYNTH-summary'] = dict(
        title='Cross-study synthesis', kind='study', question='Across cohorts?',
        datasets=['TEST1'], locations={'outputs': ['results/synth']},
        research_status='Exploratory', status_review='unreviewed',
        reproducibility={'level': 'not-assessed'},
        documentation=['results/synth/SUMMARY.md'],
        results={'primary': ['results/synth/figures']},
    )
    reg_p.write_text(yaml.safe_dump(reg))
    _write(checkout / 'results' / 'synth' / 'figures' / 'Synth_fig1.png', b'\x89PNG\r\n\x1a\n')
    _write(checkout / 'results' / 'synth' / 'SUMMARY.md', '# Cross-study summary\n')

    paths = load_paths(repo_root=checkout, environ={})
    data = collect(paths)
    assert data.entities['S1'].layer == 'dataset'
    assert data.entities['SYNTH-summary'].layer == 'consolidation'
    assert data.datasets['TEST1'].entities == ['S1', 'E1']
    assert data.datasets['TEST1'].consolidation_entities == ['SYNTH-summary']

    out = checkout / 'site'
    summary = build_site(paths, out=out)
    assert summary['consolidation_analyses'] == 1
    assert (out / 'consolidation.html').is_file()

    index = (out / 'index.html').read_text()
    assert 'consolidation.html' in index

    ds_page = (out / 'datasets' / 'TEST1.html').read_text()
    assert 'Fig_a.png' in ds_page
    assert 'Synth_fig1.png' not in ds_page
    assert 'id="a-SYNTH-summary"' not in ds_page
    assert '../consolidation.html#a-SYNTH-summary' in ds_page

    cons_page = (out / 'consolidation.html').read_text()
    assert 'id="a-SYNTH-summary"' in cons_page
    assert 'Synth_fig1.png' in cons_page


# ------------------------------------------------------------------------------------------------- this checkout
def test_site_of_this_checkout_has_one_page_per_manifest(tmp_path):
    out = tmp_path / 'site'
    summary = build_site(load_paths(repo_root=ROOT, environ={}), out=out)
    manifests = load_manifests(ROOT / 'config' / 'manifests')
    pages = {p.stem for p in (out / 'datasets').glob('*.html')}
    assert pages == set(manifests) and summary['datasets'] == len(manifests)
    assert (out / 'consolidation.html').is_file()
    index = (out / 'index.html').read_text()
    assert 'consolidation.html' in index
    for ds in manifests:
        assert f'datasets/{ds}.html' in index
    for p in (out / 'datasets').glob('*.html'):
        text = p.read_text()
        assert '>None<' not in text and 'Comparability.' in text, p.name
    # Verify Layer 1 vs Layer 2 separation on the real repository checkout
    cons = (out / 'consolidation.html').read_text()
    assert 'id="a-SYNTH-replication-ledger"' in cons
    assert 'id="a-XC-concordance"' in cons
    gse279 = (out / 'datasets' / 'GSE279509.html').read_text()
    assert 'id="a-SYNTH-replication-ledger"' not in gse279
    assert 'fig1_tier1_forest' not in gse279
    assert '../consolidation.html#a-SYNTH-replication-ledger' in gse279
    # Verify per-population paired C3b excesses appear on both index.html and paired dataset pages
    assert 'PopA Excess' in index and 'PopB Excess' in index
    gse87640 = (out / 'datasets' / 'GSE87640.html').read_text()
    assert 'Paired Cross-Lineage Category Excesses (C3b)' in gse87640
    paired_manifest = ROOT / 'results' / 'replication' / 'paired' / 'gse87640_cd14_vs_cd4_manifest.json'
    if paired_manifest.is_file():
        assert 'PC_PRC2_ESC' in gse87640 and '+8.09 [' in gse87640 and '+6.12 [' in gse87640
