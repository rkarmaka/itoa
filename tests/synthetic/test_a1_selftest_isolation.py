"""A1 self-tests write their synthetic outputs only to an isolated temporary folder, never over real A1 outputs.

Before the fix, `mesa_itoa.py --self-test` wrote synthetic tables, figures and run_manifest.json into --out, whose
default (results/aging/GSE56046/regional) holds the real A1 outputs, including donor_manifest.csv, which the A6
locks hash. These tests plant sentinel "real" outputs at the default and at an explicit --out and check that both
self-tests leave every byte, timestamp and folder listing unchanged and leave nothing behind in the temporary folder.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
A1 = ROOT / 'analyses' / '01_mesa_discovery' / 'legacy_a1'
SENTINELS = {
    'results/aging/GSE56046/regional': ['donor_manifest.csv', 'run_manifest.json', 'donor_metrics.csv',
                                        '01_conserved_trajectories.png', '01_conserved_trajectories.svg'],
    'results/aging/GSE56046/followup': ['followup_manifest.json', 'binary_metrics_by_state.csv', 'age_regression_HC3.csv'],
    'real_outputs': ['run_manifest.json', 'followup_manifest.json', 'binary_metrics_by_state.csv', 'figure.png'],
}


def _plant(base: Path) -> dict:
    snapshot = {}
    for folder, names in SENTINELS.items():
        (base / folder).mkdir(parents=True)
        for n in names:
            p = base / folder / n
            p.write_bytes(f'REAL A1 OUTPUT {folder}/{n}\n'.encode())
            os.utime(p, (1_000_000_000, 1_000_000_000))
    for folder in SENTINELS:
        for p in sorted((base / folder).iterdir()):
            snapshot[str(p.relative_to(base))] = (p.read_bytes(), p.stat().st_mtime_ns)
    return snapshot


def _state(base: Path) -> dict:
    return {str(p.relative_to(base)): (p.read_bytes(), p.stat().st_mtime_ns)
            for folder in SENTINELS for p in sorted((base / folder).iterdir())}


@pytest.mark.parametrize('script,args', [('mesa_itoa.py', []),                                    # default --out
                                          ('mesa_itoa_followup.py', ['--out', 'real_outputs'])])  # explicit --out
def test_a1_self_test_cannot_overwrite_real_outputs(tmp_path, script, args):
    work, tmpdir = tmp_path / 'checkout', tmp_path / 'tmp'
    work.mkdir(); tmpdir.mkdir()
    before = _plant(work)
    env = dict(os.environ, TMPDIR=str(tmpdir), MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    run = subprocess.run([sys.executable, '-B', str(A1 / script), '--self-test', *args], cwd=work, env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    assert _state(work) == before                                   # real outputs: same bytes, timestamps and listing
    assert sorted(p.name for p in work.iterdir()) == ['real_outputs', 'results']   # nothing new in the working folder
    assert list(tmpdir.iterdir()) == []                             # the isolated synthetic folder was removed
