"""Leakage-free cross-validation splitters for time-series / financial ML.

Standard k-fold leaks information in financial data because (a) folds are
shuffled across time and (b) labels span multiple periods, so a training label
can overlap the test window. These splitters prevent both.

* :class:`WalkForwardCV` -- sequential expanding / rolling train -> test with a
  gap so labels realise before the test window begins.
* :class:`PurgedKFoldCV` -- Lopez de Prado purged k-fold with embargo; drops any
  training sample whose label span overlaps the test label span.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass
class WalkForwardCV:
    """Expanding or rolling walk-forward splits.

    Test folds tile the most recent ``n_splits * test_size`` samples; training
    always precedes the test fold, separated by ``gap`` samples (set ``gap`` to
    your label horizon to prevent lookahead).
    """

    n_splits: int = 5
    test_size: int | None = None
    gap: int = 0
    expanding: bool = True
    max_train_size: int | None = None

    def split(self, n_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if self.n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        indices = np.arange(n_samples)
        test_size = self.test_size or (n_samples // (self.n_splits + 1))
        if test_size < 1:
            raise ValueError("test_size resolved to < 1; not enough samples")

        first_test_start = n_samples - self.n_splits * test_size
        if first_test_start - self.gap < 1:
            raise ValueError("not enough samples for the requested splits/gap")

        for k in range(self.n_splits):
            test_start = first_test_start + k * test_size
            test_end = test_start + test_size  # exclusive
            test_idx = indices[test_start:test_end]
            train_end = test_start - self.gap
            if self.expanding:
                train_start = 0
            else:
                window = self.max_train_size or train_end
                train_start = max(0, train_end - window)
            train_idx = indices[train_start:train_end]
            if len(train_idx) == 0:
                continue
            yield train_idx, test_idx


@dataclass
class PurgedKFoldCV:
    """Purged k-fold with embargo (Lopez de Prado).

    Each sample ``i`` is assumed to carry a label spanning ``[i, i + horizon]``.
    For each contiguous test fold, any training sample whose label span overlaps
    the test fold's label span is *purged*; an additional ``embargo`` samples
    immediately after the test fold are dropped to absorb serial correlation.
    """

    n_splits: int = 5
    horizon: int = 1
    embargo: int = 0

    def split(self, n_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        indices = np.arange(n_samples)
        folds = np.array_split(indices, self.n_splits)
        label_lo = indices
        label_hi = indices + self.horizon

        for fold in folds:
            if len(fold) == 0:
                continue
            test_first = int(fold[0])
            test_last = int(fold[-1])
            test_idx = np.arange(test_first, test_last + 1)

            # Test fold's label span (folds are contiguous, so this is the union
            # of the individual sample label spans).
            t_lo = test_first
            t_hi = test_last + self.horizon

            overlap = ~((label_hi < t_lo) | (label_lo > t_hi))
            keep = ~overlap
            keep[test_first:test_last + 1] = False  # exclude the test fold itself
            embargo_end = min(n_samples, test_last + 1 + self.embargo)
            keep[test_last + 1:embargo_end] = False  # embargo after the fold

            train_idx = indices[keep]
            yield train_idx, test_idx
