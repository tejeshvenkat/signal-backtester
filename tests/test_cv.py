import numpy as np
import pytest

from backtester.cv import PurgedKFoldCV, WalkForwardCV


def test_walkforward_no_overlap_and_forward():
    cv = WalkForwardCV(n_splits=5, gap=2)
    splits = list(cv.split(300))
    assert len(splits) == 5
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0
        assert train.max() < test.min()
        assert test.min() - train.max() - 1 >= 2  # gap respected
    test_mins = [t.min() for _, t in splits]
    assert test_mins == sorted(test_mins)  # folds move forward in time


def test_walkforward_expanding_grows():
    cv = WalkForwardCV(n_splits=4, expanding=True, gap=0)
    sizes = [len(tr) for tr, _ in cv.split(400)]
    assert sizes == sorted(sizes)
    assert sizes[0] < sizes[-1]


def test_walkforward_rolling_is_capped():
    cv = WalkForwardCV(n_splits=4, expanding=False, max_train_size=50, gap=0)
    for train, _ in cv.split(400):
        assert len(train) <= 50


def test_purged_kfold_no_label_leakage():
    h, n = 5, 600
    cv = PurgedKFoldCV(n_splits=6, horizon=h, embargo=3)
    all_test = []
    for train, test in cv.split(n):
        all_test.append(test)
        assert len(np.intersect1d(train, test)) == 0
        # KEY PROPERTY: no train label span [i, i+h] overlaps the test label span.
        t_lo, t_hi = test.min(), test.max() + h
        overlap = ~((train + h < t_lo) | (train > t_hi))
        assert not overlap.any()
    # coverage: every index appears in exactly one test fold
    covered = np.sort(np.concatenate(all_test))
    assert np.array_equal(covered, np.arange(n))


def test_purged_kfold_embargo_applied():
    embargo, n = 10, 500
    cv = PurgedKFoldCV(n_splits=5, horizon=1, embargo=embargo)
    for train, test in cv.split(n):
        last = int(test.max())
        embargoed = np.arange(last + 1, min(n, last + 1 + embargo))
        assert len(np.intersect1d(train, embargoed)) == 0


def test_purged_kfold_requires_two_splits():
    with pytest.raises(ValueError):
        list(PurgedKFoldCV(n_splits=1).split(100))
