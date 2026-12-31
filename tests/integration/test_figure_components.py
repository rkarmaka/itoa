import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from itoa.plotting.figure_components import (coefficient_column, decomposition_changes,
                                             series_label, style)


def _ax():
    fig, ax = plt.subplots()
    return fig, ax


def test_decomposition_requires_additive_components():
    x = np.array([45., 50., 55.])
    drift = (np.array([0, .1, .2]), np.array([0, 0, .1]), np.array([0, .2, .3]))
    disp = (np.array([0, .4, .8]), np.array([0, .2, .5]), np.array([0, .6, 1.]))
    total = tuple(a + b for a, b in zip(drift, disp))
    with style():
        fig, ax = _ax()
        res = decomposition_changes(ax, x, {'drift': drift, 'dispersion': disp, 'total': total}, unit='donor', dodge=.5)
        assert set(res['handles']) == {'drift', 'dispersion', 'total'}
        corrected = (drift[0] - .05, drift[1], drift[2])  # a corrected drift is not additive
        with pytest.raises(ValueError, match='additively'):
            decomposition_changes(ax, x, {'drift': corrected, 'dispersion': disp, 'total': total}, unit='donor')
        plt.close(fig)


def test_dispersion_label_names_the_sampling_unit():
    assert series_label('dispersion', 'donor') == 'Raw between-donor dispersion'
    assert series_label('dispersion', 'unit') == 'Raw between-unit dispersion'
    with pytest.raises(ValueError):
        series_label('dispersion')


def test_coefficient_column_refuses_to_clip_intervals():
    rows = [('a', 1., .5, 1.5), ('b', 0., -.5, .5)]
    with style():
        fig, ax = _ax()
        coefficient_column(ax, rows, 'kl_forward', xlim=(-1, 2), highlight='b')
        with pytest.raises(ValueError, match='outside shared limits'):
            coefficient_column(ax, rows, 'kl_forward', xlim=(0, 2))
        plt.close(fig)


def test_share_bar_labels_every_part_and_checks_additivity():
    from itoa.plotting.figure_components import share_bar
    with style():
        fig, ax = _ax()
        shares = share_bar(ax, [('drift', .278), ('dispersion', .002)], .280, {'drift': 'shift', 'dispersion': 'disp'})
        assert np.isclose(sum(shares), 1) and shares[1] < .01
        assert {t.get_text() for t in ax.texts} == {'shift', 'disp'}  # sliver still labelled
        with pytest.raises(ValueError, match='sum to the total'):
            share_bar(ax, [('drift', .278), ('dispersion', .002)], .3, {'drift': 'a', 'dispersion': 'b'})
        plt.close(fig)


def test_assignment_dots_draw_no_error_bars():
    from itoa.plotting.figure_components import assignment_dots
    with style():
        fig, ax = _ax()
        means = assignment_dots(ax, [('a', [1., 2., 3., 4.]), ('b', [5., 6., 7., 8.])], xlim=(0, 10), mean_text=str)
        assert means == [2.5, 6.5] and not ax.collections  # no errorbar/band artists
        plt.close(fig)


def test_range_trajectory_and_stage_label():
    from itoa.plotting.figure_components import range_trajectory
    assert series_label('reference_early', stage='E4.5') == 'E4.5 reference'
    with pytest.raises(ValueError):
        series_label('reference_early')
    with style():
        fig, ax = _ax()
        range_trajectory(ax, [0, 1], [1, 2], [.5, 1.5], [1.5, 2.5], 'reference_early', label='x')
        with pytest.raises(ValueError):
            range_trajectory(ax, [0, 1], [1, 3], [.5, 1.5], [1.5, 2.5], 'reference_early', label='x')
        plt.close(fig)


def test_save_figure_writes_every_format_and_never_overwrites(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from itoa.plotting.figure_components import save_figure
    fig, ax = plt.subplots()
    paths = save_figure(fig, tmp_path / 'figs', 'a', formats=('png', 'svg'), dpi=50)
    assert [p.rsplit('/', 1)[1] for p in paths] == ['a.png', 'a.svg'] and all((tmp_path / 'figs' / n).exists() for n in ('a.png', 'a.svg'))
    assert not plt.fignum_exists(fig.number)                                   # closed after saving
    (tmp_path / 'figs' / 'b.svg').write_text('keep')
    fig2, _ = plt.subplots()
    with pytest.raises(FileExistsError, match='refusing to overwrite'):
        save_figure(fig2, tmp_path / 'figs', 'b', formats=('png', 'svg'))
    assert not (tmp_path / 'figs' / 'b.png').exists()                          # nothing written when any target exists
    assert (tmp_path / 'figs' / 'b.svg').read_text() == 'keep'
    plt.close(fig2)
