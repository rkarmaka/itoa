#!/usr/bin/env python3
"""Step 2 of docs/ADDING_A_DATASET.md: put a dataset's inputs where its manifest says they live.

The manifest (EXAMPLE-SYNTHETIC.yaml) names the files and their dataset folder; itoa.paths turns that into a location
under the configured data root (default <repository>/data; see docs/PATHS.md). This example SIMULATES the three
tables, so the workflow can be run anywhere. For a real dataset, replace simulate() with the download or the
format conversion (or write an adapter, see docs/DATASET_CONTRACT.md) and record the SHA-256 of each file in the
manifest.

Run from the repository root:
    python docs/examples/new_dataset/prepare_inputs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from itoa.manifests import file_entry, load_manifest, resolve_file, validate_manifest
from itoa.paths import load_paths

MANIFEST = Path(__file__).resolve().with_name('EXAMPLE-SYNTHETIC.yaml')


def simulate(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """40 donors aged 25-74 and 60 CpGs in two regions: a mostly unmethylated region whose CpGs drift upward with
    age, and a mostly methylated region with age-independent noise. Synthetic: no biological meaning."""
    rng = np.random.default_rng(seed)
    age = np.repeat(np.arange(25, 75, 5), 4).astype(float)                  # 10 age groups x 4 donors
    samples = pd.DataFrame({'time': age, 'replicate_id': [f'donor{i:02d}' for i in range(len(age))]},
                           index=pd.Index([f's{i:02d}' for i in range(len(age))], name='sample_id'))
    features = pd.DataFrame({'region': ['Region_A'] * 30 + ['Region_B'] * 30},
                            index=pd.Index([f'cg{i:04d}' for i in range(60)], name='cpg_id'))
    low = 0.03 + 0.0015 * (age[:, None] - 25) + rng.normal(0, 0.01, (len(age), 30))
    high = 0.95 + rng.normal(0, 0.01, (len(age), 30))
    beta = pd.DataFrame(np.clip(np.hstack([low, high]), 0.0, 1.0), index=samples.index, columns=features.index)
    return beta, samples, features


def main() -> int:
    manifest = load_manifest(MANIFEST)
    problems = validate_manifest(manifest)
    if problems:
        print('Manifest problems:', *problems, sep='\n  ', file=sys.stderr)
        return 1
    paths = load_paths()
    targets = {fid: resolve_file(manifest, file_entry(manifest, fid), paths) for fid in ('beta', 'samples', 'features')}
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing:
        print('Inputs already present, nothing written:', *existing, sep='\n  ')
        return 0
    beta, samples, features = simulate()
    targets['beta'].parent.mkdir(parents=True, exist_ok=True)
    beta.to_csv(targets['beta'], float_format='%.6f')
    samples.to_csv(targets['samples'])
    features.to_csv(targets['features'])
    for fid, p in targets.items():
        print(f'wrote {fid:8s} {p}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
