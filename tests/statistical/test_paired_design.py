import gzip
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from itoa.analysis.paired_design import paired_contrast, paired_effects, interaction_effects, pair_differences
from itoa.analysis.rejuvenation_validation import contrast as welch_contrast
from itoa.io.bismark_zip import load_counts, read_sample_sheet


def test_paired_contrast_matches_scipy_paired_t_interval():
    control = np.array([.31, .28, .40, .35])
    treated = np.array([.29, .25, .39, .30])
    delta, low, high, n = paired_contrast(control, treated)
    ci = stats.ttest_rel(treated, control).confidence_interval(.95)
    assert n == 4
    np.testing.assert_allclose([delta, low, high], [(treated - control).mean(), ci.low, ci.high], rtol=1e-12)


def test_paired_contrast_boundaries():
    assert np.isnan(paired_contrast([.1], [.2])[1])                 # one pair: no interval
    delta, low, high, _ = paired_contrast([.1, .2], [.15, .25])      # constant difference: no interval
    assert delta == pytest.approx(.05) and np.isnan(low) and np.isnan(high)
    with pytest.raises(ValueError):
        paired_contrast([.1, .2], [.1])


def test_paired_effect_equals_group_mean_difference_for_complete_pairs():
    frame = pd.DataFrame({'sample_id': ['c1', 'c2', 'c3', 't1', 't2', 't3'], 'MSE': [.3, .5, .4, .2, .45, .41]})
    pairs = pd.DataFrame({'subject': [1, 2, 3], 'control_id': ['c1', 'c2', 'c3'], 'treated_id': ['t1', 't2', 't3']})
    fx = paired_effects(frame, pairs, ['MSE']).iloc[0]
    assert fx.delta_treatment == pytest.approx(np.mean([.2, .45, .41]) - np.mean([.3, .5, .4]))
    assert (fx.n_pairs_decreased, fx.n_pairs_increased) == (2, 1)
    d = pair_differences(frame, pairs, ['MSE'])
    np.testing.assert_allclose(d.difference, [-.1, -.05, .01], atol=1e-15)


def test_interaction_is_welch_on_within_subject_differences():
    frame = pd.DataFrame({'sample_id': list('abcdefghij'), 'x': [1, 3, 2, 5, 4, 0, 1, 2, 1, 4.]})
    old = pd.DataFrame({'subject': ['o1', 'o2', 'o3'], 'control_id': list('abc'), 'treated_id': list('def')})
    young = pd.DataFrame({'subject': ['y1', 'y2'], 'control_id': list('gh'), 'treated_id': list('ij')})
    r = interaction_effects(frame, old, young, ['x']).iloc[0]
    expected = welch_contrast(np.array([0., 2.]), np.array([4., 1., -2.]))
    np.testing.assert_allclose([r.interaction, r.ci_low, r.ci_high], expected)
    assert r.interaction == pytest.approx(1 - 1)
    with pytest.raises(ValueError):
        interaction_effects(frame, old, old, ['x'])


def _cov(rows):
    return gzip.compress(''.join('\t'.join(map(str, r)) + '\n' for r in rows).encode())


def _archive(tmp_path, files, sheet_rows):
    zpath = tmp_path / 'counts.zip'
    with zipfile.ZipFile(zpath, 'w') as z:
        for name, rows in files.items():
            z.writestr(f'RRBS_Bismark/{name}', _cov(rows))
        z.writestr('__MACOSX/RRBS_Bismark/._a.cov.gz', b'resource fork')
    sheet = tmp_path / 'sheet.csv'
    pd.DataFrame(sheet_rows, columns=['sample_id', 'condition', 'age_group', 'animal_id', 'file']).to_csv(sheet, index=False)
    return zpath, read_sample_sheet(sheet)


def test_zip_loader_common_autosomal_universe(tmp_path):
    a = [('chr1', 10, 10, 50, 5, 5), ('chr1', 11, 11, 100, 12, 0), ('chrX', 5, 5, 0, 0, 20), ('chr2', 7, 7, 25, 3, 9)]
    b = [('chr1', 10, 10, 20, 2, 8), ('chr2', 7, 7, 0, 0, 30), ('chr1', 11, 11, 100, 3, 0), ('chrM', 1, 1, 0, 0, 40)]
    zpath, sheet = _archive(tmp_path, {'a.cov.gz': a, 'b.cov.gz': b},
                            [['A', 'Untreated', 'Old', '1', 'a.cov.gz'], ['B', 'OSK-treated', 'Old', '1', 'b.cov.gz']])
    m, n, pos, qc = load_counts(zpath, sheet, tmp_path / 'cache.npz', min_coverage=10)
    assert pos.to_dict('list') == {'chrom': ['chr1', 'chr2'], 'pos': [10, 7]}
    np.testing.assert_array_equal(m, [[5, 3], [2, 0]])
    np.testing.assert_array_equal(n, [[10, 12], [10, 30]])
    assert qc[0]['non_autosomal'] == 1 and qc[1]['below_coverage_autosomal'] == 1
    m2, n2, pos2, _ = load_counts(zpath, sheet, tmp_path / 'cache.npz', min_coverage=10)   # cache hit
    np.testing.assert_array_equal(m2, m)
    assert pos2.equals(pos)


@pytest.mark.parametrize('bad', [
    [('chr1', 10, 10, 40, 5, 5)],                                  # percentage inconsistent with counts
    [('chr1', 10, 10, 50, 5, 5), ('chr1', 10, 10, 50, 5, 5)],     # duplicate coordinate
    [('chr1', 10, 11, 50, 5, 5)],                                  # start != end
])
def test_zip_loader_rejects_invalid_rows(tmp_path, bad):
    zpath, sheet = _archive(tmp_path, {'a.cov.gz': bad}, [['A', 'Untreated', 'Old', '1', 'a.cov.gz']])
    with pytest.raises(ValueError):
        load_counts(zpath, sheet, tmp_path / 'cache.npz', min_coverage=2)
