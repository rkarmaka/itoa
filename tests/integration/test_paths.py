from pathlib import Path

import pytest

from itoa.paths import ConfigError, find_repo_root, load_paths


def _repo(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'data').mkdir(parents=True)
    (repo / 'results').mkdir()
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    return repo


def test_defaults_are_repository_relative(tmp_path):
    repo = _repo(tmp_path)
    p = load_paths(repo_root=repo, environ={})
    assert p.data_root == repo / 'data' and p.results_root == repo / 'results' and p.external_root is None
    assert p.sources['data_root'] == 'default' and p.validate() == []
    with pytest.raises(ConfigError, match='external_root is not configured'):
        p.root('external')


def test_precedence_default_file_environment_argument(tmp_path):
    repo = _repo(tmp_path)
    for d in ('from_file', 'from_env', 'from_arg', 'ext'):
        (tmp_path / d).mkdir()
    (repo / 'itoa.local.yaml').write_text('data_root: ../from_file\nexternal_root: ../ext\nresults_root: ../from_file\n')
    p = load_paths(repo_root=repo, environ={})
    assert p.data_root == (tmp_path / 'from_file').resolve() and p.sources['data_root'] == 'local file itoa.local.yaml'
    assert p.external_root == (tmp_path / 'ext').resolve()
    p = load_paths(repo_root=repo, environ={'ITOA_DATA_ROOT': str(tmp_path / 'from_env')})
    assert p.data_root == (tmp_path / 'from_env').resolve() and p.sources['data_root'] == 'environment'
    assert p.results_root == (tmp_path / 'from_file').resolve()
    p = load_paths(repo_root=repo, environ={'ITOA_DATA_ROOT': str(tmp_path / 'from_env')}, data_root=tmp_path / 'from_arg')
    assert p.data_root == (tmp_path / 'from_arg').resolve() and p.sources['data_root'] == 'argument'


def test_relative_paths_in_local_file_resolve_against_the_file(tmp_path):
    repo = _repo(tmp_path)
    cfg_dir = tmp_path / 'elsewhere'
    (cfg_dir / 'd').mkdir(parents=True)
    cfg = cfg_dir / 'my.local.yaml'
    cfg.write_text('data_root: d\ndatasets:\n  GSEX: d/sub\n')
    p = load_paths(repo_root=repo, environ={'ITOA_CONFIG': str(cfg)})
    assert p.data_root == (cfg_dir / 'd').resolve() and p.config_file == cfg.resolve()
    assert p.dataset_dir('GSEX') == (cfg_dir / 'd' / 'sub').resolve()
    assert p.dataset_dir('OTHER', 'other_dir') == p.data_root / 'other_dir'
    assert any('dataset directory for GSEX' in x for x in p.validate())


@pytest.mark.parametrize('text, message', [('data_rot: /x\n', 'unknown setting'), ('- a\n- b\n', 'mapping'),
                                           ('repo_root: /x\n', 'repo_root cannot be set'), ('datasets: [a]\n', 'datasets'),
                                           ('data_root: 3\n', 'non-empty path'), ('data_root: [unclosed\n', 'cannot read')])
def test_invalid_local_files_raise_config_errors(tmp_path, text, message):
    repo = _repo(tmp_path)
    (repo / 'itoa.local.yaml').write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_paths(repo_root=repo, environ={})


def test_named_config_must_exist_and_overrides_are_checked(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(ConfigError, match='not found'):
        load_paths(repo_root=repo, environ={'ITOA_CONFIG': str(tmp_path / 'missing.yaml')})
    with pytest.raises(ConfigError, match='unknown override'):
        load_paths(repo_root=repo, environ={}, data_dir=tmp_path)


def test_resolve_rejects_escaping_paths_and_validate_reports_problems(tmp_path):
    repo = _repo(tmp_path)
    (tmp_path / 'afile').write_text('x')
    p = load_paths(repo_root=repo, environ={'ITOA_RESULTS_ROOT': str(tmp_path / 'afile'), 'ITOA_EXTERNAL_ROOT': str(tmp_path / 'nope')})
    assert p.resolve('data', 'a/b.csv') == repo / 'data' / 'a' / 'b.csv'
    for bad in ('/abs/path', '~/x', '../x', 'a/../../x'):
        with pytest.raises(ConfigError):
            p.resolve('data', bad)
    with pytest.raises(ConfigError, match='unknown root'):
        p.root('cache')
    problems = p.validate()
    assert any('results_root is not a directory' in x for x in problems)
    assert any('external_root does not exist' in x for x in problems)


def test_repo_root_discovery(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    (repo / 'a' / 'b').mkdir(parents=True)
    assert find_repo_root(repo / 'a' / 'b') == repo.resolve()
    monkeypatch.chdir(repo / 'a')
    assert load_paths(environ={}).repo_root == repo.resolve()
    assert load_paths(environ={'ITOA_REPO_ROOT': str(tmp_path)}).sources['repo_root'] == 'environment'


def test_example_configuration_loads_and_contains_no_personal_paths():
    example = Path(__file__).resolve().parents[2] / 'config' / 'itoa.local.example.yaml'
    text = example.read_text()
    assert '/'.join(['', 'Users', '']) not in text and '/'.join(['', 'home', '']) not in text
    p = load_paths(repo_root=example.parents[1], config_file=example, environ={})
    assert str(p.data_root) == '/path/to/itoa-data' and 'GSE309680' in p.datasets
