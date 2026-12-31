"""A small Markdown-to-HTML converter for the project's own reports and figure legends (I/O only).

It supports the subset those files use: ATX headings, paragraphs, bold and italic, inline and fenced code, links, block
quotes, nested bullet and numbered lists, pipe tables and horizontal rules. All source text is HTML-escaped before any
markup is added, so raw HTML in a file is shown as text and never executed. Links go through an optional ``link``
callback, which returns the URL to use or ``None`` to show the label as plain text.
"""
from __future__ import annotations

import html
import re
from typing import Callable

LinkFn = Callable[[str], 'str | None']

_HEADING = re.compile(r'^(#{1,6})\s+(.*?)\s*#*\s*$')
_FENCE = re.compile(r'^\s*(```|~~~)')
_HR = re.compile(r'^\s*([-*_])(\s*\1){2,}\s*$')
_LIST = re.compile(r'^(\s*)([-*+]|\d+[.)])\s+(.*)$')
_TABLE_SEP = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$')
_QUOTE = re.compile(r'^\s*>\s?(.*)$')
# A paragraph that opens with a bold identifier such as "**C2 (BIO).**" gets that identifier as its anchor, so that
# claim ids can be linked to (results/claims_consolidation uses this layout).
_ANCHOR_ID = re.compile(r'^\*\*([A-Z]{1,4}\d+[a-z]?)\b')
_UNSAFE_SCHEME = re.compile(r'^\s*(javascript|data|vbscript):', re.I)


def _slug(text: str, used: set) -> str:
    base = re.sub(r'[^a-z0-9]+', '-', re.sub(r'<[^>]+>', '', text).lower()).strip('-') or 'section'
    slug, k = base, 2
    while slug in used:
        slug, k = f'{base}-{k}', k + 1
    used.add(slug)
    return slug


def inline(text: str, link: LinkFn | None = None) -> str:
    """Inline markup of one line or paragraph: code, links, bold, italic. Returns safe HTML."""
    kept: list[str] = []

    def keep(fragment: str) -> str:
        kept.append(fragment)
        return f'\x00{len(kept) - 1}\x00'

    text = re.sub(r'`([^`]+)`', lambda m: keep('<code>' + html.escape(m.group(1)) + '</code>'), text.replace('\x00', ''))
    text = html.escape(text, quote=False)

    def anchor(label: str, target: str) -> str:
        href = link(target) if link else target
        if href is None or _UNSAFE_SCHEME.match(href):
            return label
        return keep(f'<a href="{html.escape(href, quote=True)}">') + label + keep('</a>')

    text = re.sub(r'\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)', lambda m: anchor(m.group(1), html.unescape(m.group(2))), text)
    text = re.sub(r'&lt;(https?://[^\s&]+)&gt;', lambda m: anchor(m.group(1), m.group(1)), text)
    text = re.sub(r'\*\*(?=\S)(.+?)(?<=\S)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])', r'<em>\1</em>', text)
    text = re.sub(r'(?<![\w\\])_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)', r'<em>\1</em>', text)
    return re.sub('\x00(\\d+)\x00', lambda m: kept[int(m.group(1))], text)


def _cells(row: str) -> list[str]:
    row = row.strip()
    if row.startswith('|'):
        row = row[1:]
    if row.endswith('|') and not row.endswith('\\|'):
        row = row[:-1]
    return [c.strip().replace('\\|', '|') for c in re.split(r'(?<!\\)\|', row)]


def _table(header: str, rows: list[str], link) -> str:
    head = ''.join(f'<th>{inline(c, link)}</th>' for c in _cells(header))
    body = ''.join('<tr>' + ''.join(f'<td>{inline(c, link)}</td>' for c in _cells(r)) + '</tr>' for r in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _list(lines: list[str], link) -> str:
    items = []   # [indent, ordered, number, [text lines]]
    for line in lines:
        m = _LIST.match(line)
        if m:
            marker = m.group(2)
            items.append([len(m.group(1)), marker[0].isdigit(), marker[:-1] if marker[0].isdigit() else '', [m.group(3)]])
        elif items:
            items[-1][3].append(line.strip())
    out, stack = [], []   # stack of (indent, tag)
    for indent, ordered, number, text in items:
        tag = 'ol' if ordered else 'ul'
        while stack and indent < stack[-1][0]:
            out.append(f'</li></{stack.pop()[1]}>')
        if stack and indent == stack[-1][0] and stack[-1][1] == tag:
            out.append('</li>')
        else:
            if stack and indent == stack[-1][0]:
                out.append(f'</li></{stack.pop()[1]}>')
            start = f' start="{int(number)}"' if ordered and number and int(number) != 1 else ''
            out.append(f'<{tag}{start}>')
            stack.append((indent, tag))
        out.append('<li>' + inline(' '.join(t for t in text if t), link))
    while stack:
        out.append(f'</li></{stack.pop()[1]}>')
    return ''.join(out)


def _block_start(line: str) -> bool:
    return bool(_HEADING.match(line) or _FENCE.match(line) or _HR.match(line) or _QUOTE.match(line)
                or line.lstrip().startswith('|'))


def to_html(text: str, link: LinkFn | None = None, _used: set | None = None) -> str:
    """Convert Markdown text to safe HTML."""
    used = set() if _used is None else _used
    lines = text.replace('\r\n', '\n').replace('\t', '    ').split('\n')
    out: list[str] = []
    para: list[str] = []

    def flush():
        if para:
            m = _ANCHOR_ID.match(para[0])
            ident = ''
            if m and m.group(1) not in used:
                used.add(m.group(1))
                ident = f' id="{m.group(1)}"'
            out.append(f'<p{ident}>' + inline(' '.join(para), link) + '</p>')
            para.clear()

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            flush(); i += 1; continue
        fence = _FENCE.match(line)
        if fence:
            flush()
            mark, code = fence.group(1), []
            i += 1
            while i < n and not lines[i].strip().startswith(mark):
                code.append(lines[i]); i += 1
            out.append('<pre><code>' + html.escape('\n'.join(code)) + '</code></pre>')
            i += 1; continue
        m = _HEADING.match(line)
        if m:
            flush()
            level, content = len(m.group(1)), inline(m.group(2), link)
            out.append(f'<h{level} id="{_slug(content, used)}">{content}</h{level}>')
            i += 1; continue
        if _HR.match(line):
            flush(); out.append('<hr>'); i += 1; continue
        if line.lstrip().startswith('|') and i + 1 < n and _TABLE_SEP.match(lines[i + 1]):
            flush()
            header, rows = line, []
            i += 2
            while i < n and lines[i].lstrip().startswith('|'):
                rows.append(lines[i]); i += 1
            out.append(_table(header, rows, link)); continue
        if _QUOTE.match(line):
            flush()
            quoted = []
            while i < n and _QUOTE.match(lines[i]):
                quoted.append(_QUOTE.match(lines[i]).group(1)); i += 1
            out.append('<blockquote>' + to_html('\n'.join(quoted), link, used) + '</blockquote>'); continue
        if _LIST.match(line):
            flush()
            block = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and (_LIST.match(lines[j]) or lines[j].startswith('  ')):
                        i = j; continue
                    break
                if not _LIST.match(cur) and not cur.startswith(' ') and _block_start(cur):
                    break
                block.append(cur); i += 1
            out.append(_list(block, link)); continue
        para.append(line.strip()); i += 1
    flush()
    return '\n'.join(out)
