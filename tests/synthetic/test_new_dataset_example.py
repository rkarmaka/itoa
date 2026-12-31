"""The documented new-dataset workflow (docs/ADDING_A_DATASET.md) runs end to end on its synthetic fixture."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from itoa.manifests import load_manifest, validate_manifest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'docs' / 'examples' / 'new_dataset'


def _run(script, env, *args):
    return subprocess.run([sys.executable, '-B', str(EXAMPLE / script), *args], cwd=ROOT, env=env,
                          capture_output=True, text=True)


def test_example_manifest_is_valid_and_named_after_its_id():
    path = EXAMPLE / 'EXAMPLE-SYNTHETIC.yaml'
    m = load_manifest(path)
    assert validate_manifest(m) == [] and path.stem == m['id']


def test_register_prepare_and_analyse_a_new_dataset(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), MPLBACKEND='Agg', MPLCONFIGDIR=str(tmp_path / 'mpl'),
               ITOA_DATA_ROOT=str(tmp_path / 'data'), ITOA_RESULTS_ROOT=str(tmp_path / 'results'))
    env.pop('ITOA_CONFIG', None)
    which = subprocess.run([sys.executable, '-c', 'import itoa; print(itoa.__file__)'], cwd=ROOT, env=env,
                           capture_output=True, text=True)
    assert Path(which.stdout.strip()).resolve().is_relative_to(ROOT / 'src'), which.stdout   # this checkout's package
    prep = _run('prepare_inputs.py', env)
    assert prep.returncode == 0, prep.stderr
    folder = tmp_path / 'data' / 'example_synthetic'                       # <data_root>/<manifest local.default_dir>
    assert sorted(p.name for p in folder.iterdir()) == ['beta.csv', 'features.csv', 'samples.csv']
    assert 'nothing written' in _run('prepare_inputs.py', env).stdout       # never overwrites inputs

    run = _run('run_analysis.py', env)
    assert run.returncode == 0, run.stderr
    out = tmp_path / 'results' / 'example_synthetic'
    assert '"cohort": true' in run.stdout and (out / 'run_manifest.json').exists()
    reg = pd.read_csv(out / 'regression_results.csv')
    slope = reg[(reg.outcome == 'mean_mismatch') & (reg.term == 'time')].set_index('region')
    # The fixture drifts Region_A by 0.0015 per year and leaves Region_B flat: the existing methods recover both.
    assert slope.loc['Region_A', 'ci_low'] < 0.0015 < slope.loc['Region_A', 'ci_high']
    assert slope.loc['Region_B', 'ci_low'] < 0 < slope.loc['Region_B', 'ci_high']

    again = _run('run_analysis.py', env)
    assert again.returncode != 0 and 'Refusing to overwrite' in again.stderr
