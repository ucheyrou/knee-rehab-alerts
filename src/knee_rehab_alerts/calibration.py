"""From scores to trustworthy alerts: temperature scaling and threshold selection.

A classifier's probabilities are rarely honest: neural networks in particular tend to say
"95 %" when they are right 80 % of the time. Before turning probabilities into alerts we
fix that with **temperature scaling** (Guo et al., 2017): divide the log-probabilities by one
number ``T`` fitted on the validation subjects. ``T > 1`` softens overconfident outputs.
It never changes which class wins, only how sure the model claims to be.

Both ``T`` and the alert threshold are fitted on the *validation* subjects of each fold,
never on the test subject: choosing a threshold while looking at the test results is the
most common way to report numbers that will not hold in practice.

Everything here works on probabilities already restricted to the known exercise
(:func:`knee_rehab_alerts.evaluate.mask_to_exercise`), because that is what the app uses.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-9


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities: softmax(log(p) / T), zeros (masked labels) stay zero."""
    logp = np.log(np.clip(proba, EPS, 1.0)) / temperature
    logp = np.where(proba > 0, logp, -np.inf)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray) -> float:
    """The T in [0.05, 20] that minimises the validation negative log-likelihood."""

    def nll(log_t: float) -> float:
        p = apply_temperature(proba, float(np.exp(log_t)))
        return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0)).mean())

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE: average gap between confidence and accuracy, over 10 confidence bins.

    0 means "when the model says 70 %, it is right 70 % of the time".
    """
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def threshold_for_specificity(
    p_error: np.ndarray,
    is_error: np.ndarray,
    target: float = 0.9,
    default: float = 0.5,
    floor: float = 0.5,
) -> float:
    """Threshold that leaves at least ``target`` of the *correct* repetitions alert-free.

    This is the threshold we use. "At most 10 % of good repetitions get a false alert" is a
    property of the correct repetitions alone, so it transfers from the validation subjects
    to a new patient whatever their mix of errors. Precision does not: it depends on how
    often errors occur. Tuned for 90 % precision on validation subjects whose gait was mostly
    wrong, the gait threshold fell to 0.18, which on a patient walking well would alert on
    almost every window.

    ``floor``: a product rule fixed in advance, never alert when the calibrated model finds
    the repetition more likely correct than wrong. It matters when the validation subjects
    have few correct repetitions of an exercise that the model finds easy: their 90th
    percentile can then fall very low (0.14 for gait), and a new patient walking well would
    get alert after alert.
    """
    correct = p_error[~is_error]
    if correct.size < 5:
        return max(default, floor)
    return float(max(np.quantile(correct, target), floor))


def threshold_for_precision(
    p_error: np.ndarray, is_error: np.ndarray, target: float = 0.9, default: float = 0.5
) -> float:
    """Lowest threshold whose alerts are right at least ``target`` of the time.

    Lowest, because among the thresholds that keep false alerts rare enough we want the one
    that still catches the most errors. If no threshold reaches the target on the
    validation subjects, we fall back to ``default`` rather than inventing precision.
    """
    for t in np.unique(np.round(p_error, 4)):
        alert = p_error >= t
        if alert.sum() >= 5 and is_error[alert].mean() >= target:
            return float(t)
    return default
