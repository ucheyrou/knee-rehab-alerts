import numpy as np
import pytest

from knee_rehab_alerts.splits import assert_disjoint_subjects, group_kfold, loso, random_split


@pytest.fixture
def subjects():
    rng = np.random.default_rng(0)
    return rng.integers(1, 32, size=2000)  # 31 subjects, uneven counts, like KneE-PAD


def test_loso_never_shares_a_subject(subjects):
    folds = list(loso(subjects))
    assert len(folds) == len(np.unique(subjects))
    for f in folds:
        assert_disjoint_subjects(subjects, f.train, f.val, f.test)
        assert np.unique(subjects[f.test]).size == 1
        assert np.unique(subjects[f.val]).size == 4
        # every example is used exactly once per fold
        all_idx = np.concatenate([f.train, f.val, f.test])
        assert np.array_equal(np.sort(all_idx), np.arange(subjects.size))


def test_each_subject_is_tested_exactly_once(subjects):
    tested = np.concatenate([np.unique(subjects[f.test]) for f in loso(subjects)])
    assert np.array_equal(np.sort(tested), np.unique(subjects))


def test_group_kfold_never_shares_a_subject(subjects):
    for f in group_kfold(subjects, k=5):
        assert_disjoint_subjects(subjects, f.train, f.val, f.test)


def test_random_split_leaks_and_the_check_catches_it(subjects):
    """The point of the demo: a random split puts the same people on both sides."""
    f = random_split(subjects.size)
    with pytest.raises(AssertionError):
        assert_disjoint_subjects(subjects, f.train, f.test)
