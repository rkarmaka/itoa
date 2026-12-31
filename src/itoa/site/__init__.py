"""Dataset site: one static HTML page per dataset manifest, plus an index (I/O only; nothing is computed).

Build it with ``python -m itoa.cli site``; open ``site/index.html`` in a browser (no server needed). Each dataset page
shows its manifest, the studies and experiments of ``analyses/studies.yaml`` that use it (with their recorded status,
reproducibility and limitations), the figure files found in their registered folders with any legends, and their
Markdown reports. See ``docs/SITE.md``.
"""
from .collect import SiteData, collect
from .render import SiteError, build_site

__all__ = ['SiteData', 'SiteError', 'build_site', 'collect']
