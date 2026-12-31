"""The dependency inventory is generated deterministically from tracked files only (tools/dependency_inventory.py)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / 'tools' / 'dependency_inventory.py'


def _git(repo, *args):
    subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    if subprocess.run(['git', '--version'], capture_output=True).returncode != 0:
        pytest.skip('git not available')
    r = tmp_path / 'r'
    (r / 'analyses' / 'x').mkdir(parents=True)
    (r / 'analyses' / 'x' / 'run.py').write_text(
        'from pathlib import Path\nimport pandas as pd\nREPO = Path(__file__).resolve().parents[2]\n'
        "df = pd.read_csv(REPO / 'data' / 'in.csv')\nother = pd.read_csv(REPO / 'results' / 'linked' / 't.csv')\n")
    (r / 'results' / 'real').mkdir(parents=True)
    (r / 'results' / 'real' / 't.csv').write_text('a\n1\n')
    (r / 'results' / 'linked').symlink_to('real')
    _git(r, 'init', '-q')
    _git(r, 'add', '-A')
    return r


def _run(repo, out, *extra, seed=None):
    if seed is None:
        cmd, env = [sys.executable, '-I', '-B'], None
    else:                                            # -I would ignore PYTHONHASHSEED; set order must not leak into output
        cmd, env = [sys.executable, '-B'], {'PYTHONHASHSEED': str(seed), 'PATH': '/usr/bin:/bin'}
    return subprocess.run([*cmd, str(TOOL), '--root', str(repo), '--out', str(out), *extra], capture_output=True, text=True,
                          env=env)


def test_output_is_deterministic_and_reads_tracked_files_only(repo, tmp_path):
    a, b = tmp_path / 'a' / 'inv.json', tmp_path / 'b' / 'inv.json'
    assert _run(repo, a).returncode == 0
    (repo / 'untracked.py').write_text("open('/etc/hosts')\n")                 # never tracked: must not appear
    (repo / 'data').mkdir()
    (repo / 'data' / 'in.csv').write_text('x\n')                               # untracked data: "absent in a fresh clone"
    assert _run(repo, b, seed=12345).returncode == 0
    assert a.read_bytes() == b.read_bytes() and a.with_name('README.md').read_bytes() == b.with_name('README.md').read_bytes()
    inv = json.loads(a.read_text())
    assert inv['files_scanned'] == 1 and inv['generation']['machine_independent'] is True
    rows = {r['target']: r for r in inv['dependencies'] if r.get('target')}
    assert rows['data/in.csv']['exists_in_fresh_clone'] is False
    assert rows['results/linked/t.csv']['exists_in_fresh_clone'] is True       # followed through the tracked symlink
    assert 'installed_version' not in json.dumps(inv) and 'workstation' not in json.dumps(inv)


def test_check_mode_detects_stale_output(repo, tmp_path):
    out = tmp_path / 'o' / 'inv.json'
    _run(repo, out)
    assert _run(repo, out, '--check').returncode == 0
    (repo / 'analyses' / 'x' / 'more.py').write_text("open('results/new.csv')\n")
    _git(repo, 'add', '-A')
    r = _run(repo, out, '--check')
    assert r.returncode == 1 and 'stale' in r.stdout


def test_repository_dependency_inventory_is_current():
    root = Path(__file__).resolve().parents[2]
    if not (root / '.git').exists():
        pytest.skip('not a git checkout')
    out = root / 'docs' / 'dependencies' / 'dependency_inventory.json'
    if not out.exists():
        pytest.skip('Legacy dependency_inventory.json not used in consolidated itoa')
    r = _run(root, out, '--check')
    assert r.returncode == 0, f'{r.stdout}{r.stderr}\nRegenerate with: python -I -B tools/dependency_inventory.py --out docs/dependencies/dependency_inventory.json'
