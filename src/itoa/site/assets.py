"""Style sheet and script of the dataset site (static text; no network access, no external libraries)."""

CSS = r"""
:root {
  --bg: #f7f7f5; --fg: #1c1c1e; --muted: #67676d; --line: #e2e2de; --card: #ffffff; --soft: #f0f0ec;
  --accent: #2b5797; --accent-soft: #e7edf7; --code: #f1f1ee; --warn: #7d5200; --warn-soft: #fbf2df;
  --figure-bg: #ffffff;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #151517; --fg: #e7e7ea; --muted: #9b9ba3; --line: #2d2d33; --card: #1d1d21; --soft: #24242a;
    --accent: #8fb4ec; --accent-soft: #1f2c42; --code: #26262c; --warn: #f0c674; --warn-soft: #352b17;
  }
}
* { box-sizing: border-box; }
html { scroll-padding-top: 64px; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .mono { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 0.86em; }
code { background: var(--code); padding: 1px 4px; border-radius: 4px; }
pre { background: var(--code); padding: 10px 12px; border-radius: 8px; overflow-x: auto; }
pre code { background: none; padding: 0; }

header.top { position: sticky; top: 0; z-index: 10; display: flex; gap: 18px; align-items: baseline;
  padding: 11px 28px; border-bottom: 1px solid var(--line);
  background: color-mix(in srgb, var(--bg) 90%, transparent); backdrop-filter: blur(8px); }
header.top .brand { font-weight: 650; color: var(--fg); }
header.top .nav { display: flex; gap: 12px; font-size: 13.5px; }
header.top .nav a { color: var(--muted); padding: 2px 8px; border-radius: 6px; }
header.top .nav a:hover { color: var(--fg); background: var(--soft); text-decoration: none; }
header.top .nav a.active { color: var(--accent); background: var(--accent-soft); font-weight: 600; }
header.top .crumbs { color: var(--muted); font-size: 14px; }
header.top .crumbs a { color: var(--muted); }
header.top .pager { margin-left: auto; font-size: 14px; display: flex; gap: 14px; }
.layer-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 14px 0 18px; }
@media (max-width: 780px) { .layer-grid { grid-template-columns: 1fr; } }
.layer-card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 13px 16px; }
.layer-card h3 { font-size: 15px; margin: 0 0 4px; }
.layer-card p { margin: 0; font-size: 13.5px; color: var(--muted); }
main { max-width: 1240px; margin: 0 auto; padding: 22px 28px 60px; }
footer { max-width: 1240px; margin: 0 auto; padding: 18px 28px 40px; color: var(--muted); font-size: 13px;
  border-top: 1px solid var(--line); }

h1 { font-size: 26px; line-height: 1.25; margin: 6px 0 8px; font-weight: 650; }
h1 .dsid { color: var(--muted); font-weight: 600; margin-right: 8px; }
h2 { font-size: 19px; margin: 38px 0 14px; padding-bottom: 6px; border-bottom: 1px solid var(--line); font-weight: 620; }
h2 .count { color: var(--muted); font-weight: 500; font-size: 15px; margin-left: 4px; }
h3 { font-size: 17px; margin: 0; font-weight: 620; }
h4 { font-size: 13px; margin: 18px 0 8px; color: var(--muted); font-weight: 600; }
.lede { color: var(--muted); margin: 0 0 6px; }
.note { color: var(--muted); font-size: 13.5px; max-width: 900px; }
.muted { color: var(--muted); }
.unknown { color: var(--warn); font-style: italic; }

.badges { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 4px; }
.badge { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 12px; line-height: 1.6;
  border: 1px solid var(--line); background: var(--card); color: var(--muted); white-space: nowrap; }
.badge.strong { color: var(--fg); }
.badge.flag { background: var(--warn-soft); color: var(--warn); border-color: transparent; }
.st-Locked { background: #ebe7f8; color: #44328f; border-color: transparent; }
.st-Validated { background: #e2f1e7; color: #1f6a3b; border-color: transparent; }
.st-Active { background: #e4edfa; color: #24508f; border-color: transparent; }
.st-Exploratory { background: #faf0db; color: #7a5200; border-color: transparent; }
.st-Unresolved { background: #f7e5e5; color: #8b2e2e; border-color: transparent; }
.st-Deferred, .st-Superseded { background: var(--soft); color: var(--muted); border-color: transparent; }
@media (prefers-color-scheme: dark) {
  .st-Locked { background: #2b2546; color: #c4b8f5; }
  .st-Validated { background: #1d3426; color: #9fdab3; }
  .st-Active { background: #1f2c42; color: #a9c6f2; }
  .st-Exploratory { background: #352b17; color: #f0c674; }
  .st-Unresolved { background: #3a2222; color: #f0a8a8; }
}

nav.toc { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 14px; margin: 14px 0 0; padding: 8px 0;
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
nav.toc a { color: var(--muted); }
nav.toc a:hover { color: var(--accent); }

/* Index */
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 18px 0 12px; }
.filters input[type=search], .filters select { font: inherit; font-size: 14px; padding: 6px 10px;
  border: 1px solid var(--line); border-radius: 8px; background: var(--card); color: var(--fg); }
.filters input[type=search] { min-width: 280px; flex: 1 1 280px; max-width: 420px; }
.filters select { max-width: 260px; }
.filters label.check { font-size: 14px; display: flex; gap: 6px; align-items: center; color: var(--muted); }
.filters .count { margin-left: auto; color: var(--muted); font-size: 13px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; vertical-align: top; padding: 7px 10px; border-bottom: 1px solid var(--line); }
th { font-weight: 600; font-size: 12.5px; color: var(--muted); white-space: nowrap; }
table.sortable th[data-sort] { cursor: pointer; user-select: none; }
table.sortable th[data-sort]::after { content: " \2195"; opacity: .35; }
table.sortable th[aria-sort=ascending]::after { content: " \2191"; opacity: .9; }
table.sortable th[aria-sort=descending]::after { content: " \2193"; opacity: .9; }
table.datasets { background: var(--card); border: 1px solid var(--line); }
table.datasets tbody tr:hover { background: var(--soft); }
table.datasets td.id a { font-weight: 600; white-space: nowrap; }
table.datasets td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.datasets td .sub { color: var(--muted); font-size: 12.5px; }
table.datasets .chips { display: flex; flex-wrap: wrap; gap: 4px; }

/* Dataset page */
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 0 32px; }
@media (max-width: 860px) { .grid2 { grid-template-columns: 1fr; } }
dl.facts { display: grid; grid-template-columns: 150px 1fr; gap: 6px 14px; margin: 0; font-size: 14.5px; }
dl.facts dt { color: var(--muted); font-size: 13px; padding-top: 1px; }
dl.facts dd { margin: 0; }
dl.facts ul { margin: 0; padding-left: 18px; }
dl.kv { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; margin: 0; }
dl.kv dt { color: var(--muted); }
dl.kv dd { margin: 0; }
.callout { margin: 18px 0 0; padding: 11px 14px; border-radius: 8px; background: var(--accent-soft); font-size: 14.5px; }
.callout.warn { background: var(--warn-soft); }
.accessions { margin: 12px 0 0; font-size: 14px; display: flex; flex-wrap: wrap; gap: 6px 18px; }
details { margin: 8px 0; }
details > summary { cursor: pointer; color: var(--muted); font-size: 14px; }
details > summary:hover { color: var(--fg); }
details[open] > summary { margin-bottom: 8px; }

.entity { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px 12px;
  margin: 0 0 18px; }
.entity > header { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: baseline; }
.entity > header .eid { color: var(--muted); font-weight: 600; margin-right: 6px; }
.entity p { margin: 8px 0; max-width: 980px; }
.entity .label { font-weight: 600; }
.entity dl.facts { margin-top: 10px; grid-template-columns: 170px 1fr; }
.entity ul.limits { margin: 4px 0 8px; padding-left: 20px; max-width: 980px; }
.entity .paths { list-style: none; padding: 0; margin: 4px 0; font-size: 13.5px; }
.entity .paths li { margin: 2px 0; }
.entity .empty { color: var(--muted); font-size: 14px; margin: 12px 0 4px; }

.figs { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
.fig { margin: 0; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--card);
  display: flex; flex-direction: column; }
.fig .thumb { display: block; background: var(--figure-bg); }
.fig .thumb img { display: block; width: 100%; height: 230px; object-fit: contain; padding: 6px; }
.fig .pdf-thumb { height: 120px; display: flex; gap: 12px; align-items: center; justify-content: center;
  background: var(--soft); font-size: 14px; }
.fig .pdf-holder iframe { width: 100%; height: 460px; border: 0; background: #fff; display: block; }
.fig figcaption { padding: 8px 11px 9px; font-size: 13px; border-top: 1px solid var(--line); }
.fig .fig-name { font-weight: 600; word-break: break-word; }
.fig .formats { color: var(--muted); margin-left: 4px; }
.fig .formats a { margin-left: 4px; }
.fig .fig-folder { color: var(--muted); font-size: 11.5px; margin-top: 2px; word-break: break-all; }
.fig details.legend { margin: 6px 0 0; }
.fig details.legend .md { font-size: 13px; }
button { font: inherit; font-size: 13px; padding: 3px 10px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--card); color: var(--fg); cursor: pointer; }
button:hover { border-color: var(--accent); }

.md { max-width: 900px; }
.md h1 { font-size: 24px; } .md h2 { font-size: 19px; } .md h3 { font-size: 16px; margin: 18px 0 6px; }
.md h4 { font-size: 14px; color: var(--fg); }
.md table { font-size: 13.5px; margin: 10px 0; }
.md blockquote { margin: 10px 0; padding: 2px 14px; border-left: 3px solid var(--line); color: var(--muted); }
.md :target { background: var(--warn-soft); border-radius: 4px; }
.entity .md, details .md { max-width: none; }
.entity .md h1, details .md h1, #notes + .source-line + .md h1 { font-size: 17px; margin: 10px 0 6px; }
.entity .md h2, details .md h2 { font-size: 15.5px; margin: 16px 0 6px; padding-bottom: 3px; }
.entity .md h3, details .md h3 { font-size: 14.5px; }
.badges.jump { margin: 0 0 14px; }
table.datasets td:nth-child(2) { min-width: 220px; }
article.md { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 8px 26px 18px; max-width: 980px; }
.source-line { color: var(--muted); font-size: 13.5px; margin: 0 0 14px; }

.lightbox { position: fixed; inset: 0; z-index: 50; display: none; flex-direction: column; align-items: center;
  justify-content: center; background: rgba(12, 12, 14, .88); padding: 24px; }
.lightbox.open { display: flex; }
.lightbox img { max-width: 94vw; max-height: 84vh; background: #fff; border-radius: 6px; padding: 8px; }
.lightbox .lb-cap { color: #ddd; font-size: 14px; margin: 10px 0 0; text-align: center; }
.lightbox .lb-close { position: absolute; top: 14px; right: 18px; font-size: 22px; line-height: 1; background: none;
  color: #eee; border: 0; }
"""

JS = r"""
(function () {
  // Index: text search, select filters and the "used by an analysis" switch.
  var table = document.querySelector('table.datasets');
  if (table) {
    var rows = Array.prototype.slice.call(table.tBodies[0].rows);
    var q = document.getElementById('q'), used = document.getElementById('used'), count = document.getElementById('count');
    var selects = Array.prototype.slice.call(document.querySelectorAll('select[data-filter]'));
    var apply = function () {
      var text = q.value.trim().toLowerCase(), shown = 0;
      rows.forEach(function (r) {
        var ok = !text || r.dataset.text.indexOf(text) >= 0;
        selects.forEach(function (s) { if (ok && s.value && r.dataset[s.dataset.filter] !== s.value) ok = false; });
        if (ok && used.checked && r.dataset.used !== '1') ok = false;
        r.hidden = !ok; if (ok) shown++;
      });
      count.textContent = shown + ' of ' + rows.length + ' datasets';
    };
    [q, used].concat(selects).forEach(function (el) { el.addEventListener('input', apply); });
    apply();
  }

  // Sortable tables.
  document.querySelectorAll('table.sortable th[data-sort]').forEach(function (th) {
    th.addEventListener('click', function () {
      var body = th.closest('table').tBodies[0], idx = Array.prototype.indexOf.call(th.parentNode.children, th);
      var numeric = th.dataset.sort === 'num', dir = th.getAttribute('aria-sort') === 'ascending' ? -1 : 1;
      th.parentNode.querySelectorAll('th').forEach(function (h) { h.removeAttribute('aria-sort'); });
      th.setAttribute('aria-sort', dir === 1 ? 'ascending' : 'descending');
      var key = function (r) {
        var c = r.cells[idx], v = c.dataset.v !== undefined ? c.dataset.v : c.textContent.trim();
        if (!numeric) return v.toLowerCase();
        var x = parseFloat(v); return isNaN(x) ? -Infinity : x;
      };
      Array.prototype.slice.call(body.rows)
        .sort(function (a, b) { var x = key(a), y = key(b); return (x > y ? 1 : x < y ? -1 : 0) * dir; })
        .forEach(function (r) { body.appendChild(r); });
    });
  });

  // Figure viewer: click a figure to enlarge; arrow keys step through the figures of the page; Escape closes.
  var links = Array.prototype.slice.call(document.querySelectorAll('a.fig-open'));
  if (links.length) {
    var box = document.createElement('div');
    box.className = 'lightbox';
    box.innerHTML = '<button class="lb-close" aria-label="Close">×</button><img alt=""><p class="lb-cap"></p>';
    document.body.appendChild(box);
    var img = box.querySelector('img'), cap = box.querySelector('.lb-cap'), cur = -1;
    var show = function (i) {
      cur = (i + links.length) % links.length;
      img.src = links[cur].href; img.alt = links[cur].dataset.caption || '';
      cap.textContent = (links[cur].dataset.caption || '') + '  (' + (cur + 1) + ' / ' + links.length + ')';
      box.classList.add('open');
    };
    var hide = function () { box.classList.remove('open'); img.removeAttribute('src'); cur = -1; };
    links.forEach(function (a, i) {
      a.addEventListener('click', function (ev) {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
        ev.preventDefault(); show(i);
      });
    });
    box.addEventListener('click', function (ev) {
      if (ev.target === box || ev.target.classList.contains('lb-close')) hide();
    });
    document.addEventListener('keydown', function (ev) {
      if (cur < 0) return;
      if (ev.key === 'Escape') hide();
      else if (ev.key === 'ArrowRight') show(cur + 1);
      else if (ev.key === 'ArrowLeft') show(cur - 1);
    });
  }

  // PDF-only figures: load an inline preview on request.
  document.querySelectorAll('button.pdf-preview').forEach(function (b) {
    b.addEventListener('click', function () {
      var holder = b.closest('.fig').querySelector('.pdf-holder');
      if (holder.firstChild) { holder.innerHTML = ''; b.textContent = 'Preview'; return; }
      var f = document.createElement('iframe'); f.src = b.dataset.src; f.title = 'PDF preview';
      holder.appendChild(f); b.textContent = 'Hide preview';
    });
  });
})();
"""
