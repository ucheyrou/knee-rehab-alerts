"""Train / validation / test splits. The one rule: a subject is never on both sides.

Why: repetitions of the same person are near-duplicates (same body, same sensor placement,
same habits). If they appear in training and in test, the model can score well by
recognising the *person* instead of the *error*, and the score says nothing about a new
patient. ``random_split`` exists only to demonstrate that effect; never use it to report.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray  # example indices
    val: np.ndarray  # used for early stopping, calibration and thresholds
    test: np.ndarray  # touched once, at the end

    def check(self, subjects: np.ndarray) -> None:
        assert_disjoint_subjects(subjects, self.train, self.val, self.test)


def assert_disjoint_subjects(subjects: np.ndarray, *index_sets: np.ndarray) -> None:
    """Raise if any subject appears in two of the index sets."""
    seen: dict[int, int] = {}
    for k, idx in enumerate(index_sets):
        for s in np.unique(subjects[idx]):
            if seen.setdefault(int(s), k) != k:
                raise AssertionError(f"subject {s} appears in split {seen[int(s)]} and {k}")


def loso(subjects: np.ndarray, n_val_subjects: int = 4, seed: int = 0) -> Iterator[Fold]:
    """Leave-one-subject-out: each subject is the test set once.

    Inside each fold, ``n_val_subjects`` *training* subjects are held out as validation,
    so that early stopping and threshold tuning never see the test subject: tuning on the
    test set is a quieter form of leakage.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(subjects)
    for test_subject in unique:
        others = unique[unique != test_subject]
        val_subjects = rng.choice(others, size=n_val_subjects, replace=False)
        is_test = subjects == test_subject
        is_val = np.isin(subjects, val_subjects)
        fold = Fold(
            name=f"S{int(test_subject):02d}",
            train=np.flatnonzero(~is_test & ~is_val),
            val=np.flatnonzero(is_val),
            test=np.flatnonzero(is_test),
        )
        fold.check(subjects)
        yield fold


def group_kfold(
    subjects: np.ndarray, k: int = 5, n_val_subjects: int = 4, seed: int = 0
) -> Iterator[Fold]:
    """Faster subject-wise k-fold, for development. Final numbers use :func:`loso`."""
    rng = np.random.default_rng(seed)
    unique = rng.permutation(np.unique(subjects))
    for i, test_subjects in enumerate(np.array_split(unique, k)):
        others = np.setdiff1d(unique, test_subjects)
        val_subjects = rng.choice(others, size=n_val_subjects, replace=False)
        is_test = np.isin(subjects, test_subjects)
        is_val = np.isin(subjects, val_subjects)
        fold = Fold(
            name=f"fold{i}",
            train=np.flatnonzero(~is_test & ~is_val),
            val=np.flatnonzero(is_val),
            test=np.flatnonzero(is_test),
        )
        fold.check(subjects)
        yield fold


def random_split(n: int, test_frac: float = 0.2, val_frac: float = 0.1, seed: int = 0) -> Fold:
    """Shuffle examples regardless of subject. FOR THE LEAKAGE DEMONSTRATION ONLY."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    return Fold(
        name="random",
        train=perm[n_test + n_val :],
        val=perm[n_test : n_test + n_val],
        test=perm[:n_test],
    )
