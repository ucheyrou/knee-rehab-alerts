"""Metrics, computed from out-of-fold predictions.

Every model outputs probabilities over the 9 KneE-PAD labels. Two readings follow:

- **Known exercise** (the realistic one, and the headline). The app always knows which
  exercise it is guiding, so we keep only the 3 labels of that exercise and renormalise
  (:func:`mask_to_exercise`). The question becomes: "correct, error A or error B?".
- **Alert** (what the patient experiences). ``p_error = 1 - p(correct | exercise)``; an alert
  fires when it crosses a threshold. Reported as sensitivity (errors caught), specificity
  (correct repetitions left alone) and precision (alerts that were justified).

Why macro-F1 rather than accuracy: accuracy is dominated by the largest classes (530
correct squats versus 178 correct gait windows). Macro-F1 averages the F1 of each class, so
missing a rare error costs as much as missing a frequent one.

Pooled versus per subject: the pooled metrics concatenate the predictions of every fold,
which is stable even when a subject lacks some classes. The per-subject balanced accuracy
shows how uneven the model is from one patient to another, which a mean hides.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

N_LABELS = 9
CORRECT_OF_EXERCISE = np.array([0, 3, 6])


def mask_to_exercise(proba: np.ndarray, exercise: np.ndarray) -> np.ndarray:
    """Keep the 3 labels of each example's exercise and renormalise to sum to 1."""
    mask = np.zeros_like(proba, dtype=bool)
    for e in range(3):
        mask[exercise == e, 3 * e : 3 * e + 3] = True
    out = np.where(mask, proba, 0.0)
    total = out.sum(axis=1, keepdims=True)
    uniform = mask / 3.0
    return np.where(total > 0, out / np.maximum(total, 1e-12), uniform)


def p_error(proba: np.ndarray, exercise: np.ndarray) -> np.ndarray:
    masked = mask_to_exercise(proba, exercise)
    return 1.0 - masked[np.arange(len(exercise)), CORRECT_OF_EXERCISE[exercise]]


def summarize(
    y: np.ndarray,
    proba: np.ndarray,
    subject: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """All headline metrics for one set of out-of-fold predictions."""
    exercise = y // 3
    labels = np.arange(N_LABELS)
    pred_free = proba.argmax(axis=1)
    pred = mask_to_exercise(proba, exercise).argmax(axis=1)

    is_error = ~np.isin(y, CORRECT_OF_EXERCISE)
    pe = p_error(proba, exercise)
    alert = pe >= threshold

    # Alert metrics are computed within each exercise, then averaged. A pooled AUROC would
    # reward a model for merely knowing that gait windows are more often errors than squats
    # (the constant B0 model scores 0.61 pooled for exactly that reason, 0.50 per exercise).
    alert_by_ex = {}
    for e, name in enumerate(("squat", "extension", "gait")):
        m = exercise == e
        alert_by_ex[name] = {
            "sensitivity": float(recall_score(is_error[m], alert[m], zero_division=0)),
            "specificity": float(recall_score(~is_error[m], ~alert[m], zero_division=0)),
            "precision": float(precision_score(is_error[m], alert[m], zero_division=0)),
            "auroc": float(roc_auc_score(is_error[m], pe[m])),
        }
    alert_mean = {
        k: float(np.mean([v[k] for v in alert_by_ex.values()]))
        for k in ("sensitivity", "specificity", "precision", "auroc")
    }

    per_exercise = {
        name: float(f1_score(y[exercise == e], pred[exercise == e], average="macro"))
        for e, name in enumerate(("squat", "extension", "gait"))
    }
    per_subject = {
        int(s): float(balanced_accuracy_score(y[subject == s], pred[subject == s]))
        for s in np.unique(subject)
    }
    bacc = np.array(list(per_subject.values()))
    return {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro")),
        "macro_f1_per_exercise": per_exercise,
        "macro_f1_exercise_unknown": float(f1_score(y, pred_free, labels=labels, average="macro")),
        "alert": {"threshold": threshold, **alert_mean, "by_exercise": alert_by_ex},
        "per_subject_balanced_accuracy": {
            "median": float(np.median(bacc)),
            "q25": float(np.percentile(bacc, 25)),
            "q75": float(np.percentile(bacc, 75)),
            "min": float(bacc.min()),
            "by_subject": per_subject,
        },
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def one_line(summary: dict) -> str:
    a = summary["alert"]
    ex = summary["macro_f1_per_exercise"]
    ps = summary["per_subject_balanced_accuracy"]
    return (
        f"macro-F1 {summary['macro_f1']:.3f} "
        f"(squat {ex['squat']:.2f} · ext {ex['extension']:.2f} · gait {ex['gait']:.2f}) | "
        f"alert AUROC {a['auroc']:.3f} sens {a['sensitivity']:.2f} spec {a['specificity']:.2f} | "
        f"per-subject bal.acc median {ps['median']:.2f} [min {ps['min']:.2f}]"
    )
