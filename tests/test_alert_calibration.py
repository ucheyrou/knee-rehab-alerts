import numpy as np

from knee_rehab_alerts.alert import CUES, AlertPolicy
from knee_rehab_alerts.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    threshold_for_precision,
    threshold_for_specificity,
)
from knee_rehab_alerts.evaluate import mask_to_exercise, p_error


def _squat(p_correct: float, p_shift: float) -> np.ndarray:
    p = np.zeros(9)
    p[0], p[1], p[2] = p_correct, p_shift, 1 - p_correct - p_shift
    return p


def test_clear_error_fires_immediately_with_its_cue():
    policy = AlertPolicy({0: 0.7, 1: 0.7, 2: 0.7})
    d = policy.step(_squat(0.1, 0.8), exercise=0)
    assert d.alert and d.label == 1 and d.cue == CUES[1]


def test_grey_zone_needs_two_consecutive_repetitions():
    policy = AlertPolicy({0: 0.7, 1: 0.7, 2: 0.7}, grey=0.15)
    first = policy.step(_squat(0.38, 0.5), exercise=0)  # p_error 0.62: suspicious
    second = policy.step(_squat(0.38, 0.5), exercise=0)
    assert not first.alert and second.alert and second.label == 1


def test_grey_zone_resets_on_a_clean_repetition():
    policy = AlertPolicy({0: 0.7, 1: 0.7, 2: 0.7}, grey=0.15)
    policy.step(_squat(0.38, 0.5), exercise=0)
    policy.step(_squat(0.9, 0.05), exercise=0)  # clean
    assert not policy.step(_squat(0.38, 0.5), exercise=0).alert


def test_correct_repetition_is_silent():
    d = AlertPolicy({0: 0.7, 1: 0.7, 2: 0.7}).step(_squat(0.9, 0.05), exercise=0)
    assert not d.alert and d.cue is None and d.label == 0


def test_mask_and_p_error():
    proba = np.full((2, 9), 1 / 9)
    q = mask_to_exercise(proba, np.array([0, 2]))
    np.testing.assert_allclose(q.sum(1), 1.0)
    assert (q[0, 3:] == 0).all() and (q[1, :6] == 0).all()
    np.testing.assert_allclose(p_error(proba, np.array([0, 2])), 2 / 3)


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    n = 3000
    y = rng.integers(0, 3, n)
    # An overconfident model: right 60 % of the time but always ~97 % sure.
    pred = np.where(rng.random(n) < 0.6, y, (y + rng.integers(1, 3, n)) % 3)
    proba = np.full((n, 9), 0.0)
    proba[:, :3] = 0.015
    proba[np.arange(n), pred] = 0.97
    t = fit_temperature(proba, y)
    assert t > 1.5
    assert expected_calibration_error(apply_temperature(proba, t), y) < 0.05
    assert expected_calibration_error(proba, y) > 0.3
    # temperature never changes the winner
    assert (apply_temperature(proba, t).argmax(1) == proba.argmax(1)).all()


def test_threshold_for_precision():
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99])
    err = np.array([0, 0, 1, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
    t = threshold_for_precision(p, err, target=0.9)
    assert t == 0.7  # from 0.7 up, every alert is a real error
    assert threshold_for_precision(p, np.zeros(10, bool), target=0.9, default=0.5) == 0.5


def test_threshold_for_specificity_ignores_error_prevalence():
    rng = np.random.default_rng(0)
    correct = rng.beta(2, 5, 1000)  # p_error on good repetitions
    for n_errors in (10, 5000):  # few or many errors in the validation set
        p = np.concatenate([correct, rng.beta(5, 2, n_errors)])
        err = np.r_[np.zeros(1000, bool), np.ones(n_errors, bool)]
        t = threshold_for_specificity(p, err, target=0.9, floor=0.0)
        assert abs((correct >= t).mean() - 0.10) < 0.01  # 10 % false alerts either way


def test_threshold_floor_never_alerts_on_likely_correct():
    p = np.r_[np.full(30, 0.05), np.full(10, 0.9)]
    err = np.r_[np.zeros(30, bool), np.ones(10, bool)]
    assert threshold_for_specificity(p, err, target=0.9) == 0.5  # quantile 0.05 -> floor
    assert threshold_for_specificity(p, err, target=0.9, floor=0.0) < 0.1
