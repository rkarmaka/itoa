#!/usr/bin/env python3
"""Step 3 of docs/ADDING_A_DATASET.md: apply existing ITOA methods to a registered dataset.

Inputs are found through the manifest and itoa.paths (never by fixed paths); the analysis uses the package API
unchanged: an independent reference fitted on the youngest donors, per-sample and per-region decompositions, HC3 age
regressions, and the standard export with its own validation. Outputs go to <results_root>/<--out> and an existing
non-empty output folder is never overwritten.

Run from the repository root after prepare_inputs.py:
    python docs/examples/new_dataset/run_analysis.py [--out example_synthetic] [--plots]

The example data are synthetic: the results exercise the workflow and carry no biological meaning.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from itoa import Analysis, Dataset, Reference
from itoa.manifests import file_entry, load_manifest, resolve_file
from itoa.paths import load_paths

MANIFEST = Path(__file__).resolve().with_name('EXAMPLE-SYNTHETIC.yaml')


def load_dataset(manifest: dict, paths) -> Dataset:
    """Read the three tables named in the manifest; Dataset.from_frame checks labels and order exactly."""
    read = lambda fid: pd.read_csv(resolve_file(manifest, file_entry(manifest, fid), paths), index_col=0)
    return Dataset.from_frame(read('beta'), read('samples'), read('features'),
                              provenance={'dataset': manifest['id']})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='example_synthetic', help='output folder under the results root')
    ap.add_argument('--plots', action='store_true', help='also export the standard figures')
    args = ap.parse_args(argv)
    manifest, paths = load_manifest(MANIFEST), load_paths()
    data = load_dataset(manifest, paths)
    reference = Reference.fit(data, baseline=(25, 34), seed=42)                # donors aged 25-34 form the reference
    results = Analysis(data, reference).run(group_by='region')
    results.regression()
    out = paths.resolve('results', args.out)
    results.export(out)
    if args.plots:
        from itoa.plotting import Plotter
        Plotter(results).export_all()
    print(json.dumps({'output': str(out), 'validation': results.manifest['validation']}, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
